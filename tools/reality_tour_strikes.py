"""Reality Tour (Knights of the Round) cast on FF7's disc and on a build, one contact sheet per
strike, FF7 above ours (T146; docs/SUMMONS.md "Where the strikes' colours come from").

    uv run python tools/reality_tour_strikes.py [--build out/<branch>/final-seinfeld-7-disc1.cue] [--out DIR]

Boots each image headless (one core, `Machine.load`), casts it in battle 324
(`summons.begin_cast`) and records every 4th frame for 85 s. Per run it also logs when each
KNIGHTS.BIN backdrop record starts, the hit sparks (the resident effect sheet's rows 0-2 in the
GPU packets in RAM) and the backdrop quads' modulation colours (KNIGHT1.LZS, CLUT row 1 at
(128, 481)). A build's cast runs about 1.6 s ahead of the base disc's, so each run is aligned
on its own hit sparks; times on the sheets are on the storyboard's clock
(mod/concept/briefs/CA-61-reality-tour-storyboard.md). Writes stopNN-KNIGHTn.png (13 strikes),
overview.png (each strike 0.6 s before its hit), segments.png (backdrops A-E at full hold) and
report.json (offsets, backdrop starts, spark onsets, the colours read at each segment's hold).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fs7 import config, summons
from fs7.emu.boot import Machine

FRAMES = 5100                     # 85 s after the confirm
EVERY = 4                         # battle effects tick every 4th vsync
TASKS = 0x162978                  # the battle's effect task table, 32-byte entries (+4: a backdrop's record)
SPARK_CLUTS = {((480 + r) << 6) | (112 >> 4): r for r in (0, 1, 2)}   # resident effect sheet rows 0-2
BACKDROP_CLUT = (481 << 6) | (128 >> 4)                               # KNIGHT1.LZS row 1
TEXTURED = (0x24, 0x2C, 0x64, 0x74, 0x7C)                           # GPU codes & 0xFC with a CLUT at +14
# stop, guest, knight, window start, end, hit: the storyboard's clock
STOPS = [(1, "the maitre d'", 2, 13.5, 20.5, 18.0), (2, "the Low Talker", 3, 20.5, 22.0, 21.5),
         (3, "the Close Talker", 4, 22.5, 27.5, 25.5), (4, "the Sidler", 5, 28.0, 29.5, 28.5),
         (5, "the Double Dipper", 6, 30.0, 32.0, 32.0), (6, "the Re-Gifter", 7, 33.0, 34.5, 34.0),
         (7, "Bubble Boy", 8, 35.0, 39.5, 39.0), (8, "the Rye Lady", 9, 40.0, 42.0, 42.0),
         (9, "the rabbi", 10, 42.5, 50.0, 49.5), (10, "Babu", 11, 50.5, 55.0, 54.0),
         (11, "Bania", 12, 55.5, 59.0, 59.0), (12, "Mickey", 13, 59.5, 64.0, 63.0),
         (13, "Poppie", 14, 66.5, 75.0, 74.5)]
# the hit sparks' onsets on the storyboard clock (FF7, measured): stops 1 2 4 5 6 8 10 11 12 13
SPARKS = [18.05, 21.68, 28.68, 31.82, 33.85, 41.78, 54.08, 58.85, 62.92, 74.42]
SEGMENTS = {"A (stop 1)": 19.3, "B (stops 2-3)": 24.8, "C (stops 4-6)": 31.3, "D (stops 7-8)": 39.2,
            "E (stops 8-10)": 46.0}


def _u(ram, a: int, n: int, signed: bool = False) -> int:
    return int.from_bytes(ram[a:a + n].tobytes(), "little", signed=signed)


def cast(m: Machine, image: Path) -> dict:
    m.load(image)
    m.new_game()
    m.wait_field(116, 15000)
    m.run(60)
    hp0 = summons.begin_cast(m, summons.find("knights"))
    frames, sparks, backdrop, started = [], [], {}, {}
    for f in range(FRAMES):
        m.run(1)
        ram = m.ram()
        if f % EVERY == 0:
            frames.append(np.array(m.frame, copy=True))
        for i in range(96):
            b = TASKS + 32 * i
            ptr = _u(ram, b + 4, 4)
            rec, off = divmod(ptr - summons.KOTR_BACKDROPS, summons.KOTR_BACKDROP)
            if 0 <= rec < 8 and not off and _u(ram, b, 2, True) != -1 and _u(ram, b + 2, 2, True) == 1:
                started.setdefault(rec, f)
        if f % 2:
            continue
        r16 = ram.view("<u2")
        row = {}
        for cid, r in SPARK_CLUTS.items():
            idx = np.nonzero(r16 == cid)[0]
            n = int(np.isin(ram[(2 * idx - 7).clip(0)] & 0xFC, TEXTURED).sum()) if len(idx) else 0
            if n:
                row[r] = n
        sparks.append((f, row))
        p = 2 * np.nonzero(r16 == BACKDROP_CLUT)[0] - 14
        p = p[(p >= 0) & np.isin(ram[(p + 7).clip(0)] & 0xFC, TEXTURED)]
        if len(p):
            backdrop[f] = Counter(zip(*(ram[p + k].tolist() for k in (4, 5, 6)))).most_common(4)
    onsets = {}
    for r in (0, 1, 2):
        prev, onsets[r] = False, []
        for f, row in sparks:
            if row.get(r) and not prev:
                onsets[r].append(f / 60)
            prev = bool(row.get(r))
    hits = [t for t in onsets[2] if t > 15]
    off = float(np.median([min(hits, key=lambda h: abs(h - s - 1.55)) - s for s in SPARKS])) if hits else 0.0
    return {"frames": frames, "onsets": onsets, "backdrop": backdrop, "started": started, "off": off,
            "hp": (hp0, m.u16(summons.ENEMY_HP))}


def frame_at(run: dict, t: float) -> Image.Image:
    k = int(round((t + run["off"]) * 60 / EVERY))
    return Image.fromarray(run["frames"][max(0, min(k, len(run["frames"]) - 1))])


def label(im: Image.Image, text: str) -> Image.Image:
    out = Image.new("RGB", (im.width, im.height + 14), (16, 16, 16))
    out.paste(im, (0, 14))
    ImageDraw.Draw(out).text((3, 1), text, fill=(235, 235, 235))
    return out


def grid(rows: list[list[Image.Image]], title: str) -> Image.Image:
    w, h = rows[0][0].size
    out = Image.new("RGB", (w * max(len(r) for r in rows), h * len(rows) + 18))
    ImageDraw.Draw(out).text((4, 3), title, fill=(255, 220, 120))
    for j, r in enumerate(rows):
        for i, im in enumerate(r):
            out.paste(im, (i * w, 18 + j * h))
    return out


def main() -> None:
    from fs7.tasks import channel
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ff7", default=str(config.base_bin(1).with_suffix(".cue")))
    ap.add_argument("--build", default=str(config.OUT / channel() / "final-seinfeld-7-disc1.cue"))
    ap.add_argument("--out", default=str(config.OUT / channel() / "reality-tour"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Machine(a.ff7) as m:
        runs = {"FF7": cast(m, Path(a.ff7)), "ours": cast(m, Path(a.build))}
    report = {}
    for k, run in runs.items():
        cols = {}
        for seg, t in SEGMENTS.items():
            f = int(round((t + run["off"]) * 60))
            near = min(run["backdrop"], key=lambda x: abs(x - f), default=None)
            cols[seg] = [["#%02x%02x%02x" % c, n] for c, n in run["backdrop"].get(near, [])]
        report[k] = {"image": a.ff7 if k == "FF7" else a.build, "offset_s": round(run["off"], 3),
                     "enemy_hp": run["hp"],
                     "backdrop_started_s": {r: round(f / 60 - run["off"], 2) for r, f in sorted(run["started"].items())},
                     "spark_onsets_s": {r: [round(t - run["off"], 2) for t in v] for r, v in run["onsets"].items()},
                     "backdrop_colours_at_hold": cols}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    over = {k: [] for k in runs}
    for stop, guest, knight, t0, t1, hit in STOPS:
        times = sorted({round(float(x), 2) for x in np.linspace(t0, t1, 7)} | {hit})
        rows = [[label(frame_at(run, t), f"{k} {t:.2f}s{' hit' if t == hit else ''}") for t in times]
                for k, run in runs.items()]
        grid(rows, f"Reality Tour stop {stop}: {guest} (KNIGHT{knight}), {t0}-{t1} s, hit ~{hit} s; "
                   "FF7 above, ours below (T146)").save(out / f"stop{stop:02d}-KNIGHT{knight}.png")
        t = max(t0, hit - 0.6)                         # before the hit's white flash
        for k, run in runs.items():
            over[k].append(label(frame_at(run, t), f"{k} stop {stop} {t:.1f}s"))
    half = (len(STOPS) + 1) // 2
    grid([over["FF7"][:half], over["ours"][:half], over["FF7"][half:], over["ours"][half:]],
         "Reality Tour: every strike 0.6 s before its hit, FF7 above ours (T146)").save(out / "overview.png")
    grid([[label(frame_at(run, t), f"{k} {name} {t}s") for name, t in SEGMENTS.items()] for k, run in runs.items()],
         "Reality Tour backdrop segments at full hold, FF7 above ours (T146)").save(out / "segments.png")
    print(json.dumps(report, indent=1))
    print(f"sheets in {out}")


if __name__ == "__main__":
    main()

"""Loading times in frames (T490): the same transitions with the accurate CD drive and with
the fast CD of our core (`pcsx_rearmed_fs7_fastcd`, tools/pcsx_rearmed/fs7-fastcd.patch).

    uv run python -m fs7.emu.loadbench work/disc/ff7-disc1.cue --json out/<branch>/loadbench/retail.json
    uv run python -m fs7.emu.loadbench out/<branch>/final-seinfeld-7-disc1.cue --modes accurate,fast,fast16

One emulator per run (one image), every mode from the same base states: the
core reads its options again when they change, so a mode is a `set_option` away. Transitions
(frames, 60 a second; the game decides when a load starts, so each is measured from the input
or request a player would make):

* field: a map jump (the request a gateway makes) -> the new map's field loop runs
  (`control`: the player can walk) and, the docs' metric (map-loads, T185),
  the request clearing -> the loop (`load`); plus a hash of the map's DAT in RAM, which must
  match between modes (a fast drive that lost a sector would change it).
* battle-in: a battle request on an idle field -> the battle lit (brightness back over 10
  after the black).
* battle-out: the enemies killed -> the field loop again, Circle every 8 frames through the
  spoils (the same presses in every mode).
* world-in: a jump to world-map entry 1 (outside Kalm) -> the leader on the map; world-out:
  walking Up from there into Kalm, from the frame the world map hands over -> Kalm's field
  loop.
* menu: Triangle -> the menu request, and -> the menu faded in (FF7's menu reads nothing from
  the disc: a control).
* continue: FILE 01 picked on the Continue screen -> the save's field loop (a card saved on
  the image itself, at MD1_1).
* movie: New Game (the field id set) -> the opening movie's first frame (its counter moving),
  and while it plays, the sectors read fast (must be 0: movies keep real-time timing).
* boot: power-on -> the title picture lit (brightness 50), no presses.
* av (asked for): the opening movie recorded in the first two modes from its first frame,
  aligned on the sound: the share of identical samples and the offsets of the picture's frame
  changes (fast loading must leave the movie's sound and picture as they were).

The core's counters (`fs7_cd_stats`) give, per transition, the sectors read fast / in real time,
holds (a sector waited for the game) and real-time sectors forced by retries (must be 0).
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import sys
import time
from pathlib import Path

from . import ram as R

FAST = "8"     # the release default (docs/PLAY.md "Fast loading"): reads 8x the drive, seeks instant
MODES = {
    "accurate": {"pcsx_rearmed_fs7_fastcd": "disabled", "pcsx_rearmed_psxclock": "auto"},
    "fast": {"pcsx_rearmed_fs7_fastcd": FAST, "pcsx_rearmed_psxclock": "auto"},
}
MAPS = ["MD1_2", "NRTHMK", "ELM", "MDS7", "MDS7ST1", "MKT_W", "SHPIN_2", "CHRIN_1A", "JUNON",
        "COS_BTM", "GONJUN1", "NIV_W", "KURO_1", "YOUGAN", "HYOU1", "UUTAI1"]
BATTLES = [300, 308, 324]
PARTY = [0, 1, 2]     # FF7's slots: Cloud, Barret, Tifa (Jerry, George, Elaine); --party 3,4,6 for Aeris, Red XIII,
                      # Cait Sith (Susan, Lil' Jerry, Peterman: RED13.LZS and KETCY.LZS are moved files, T482/T492)
CIRCLE_EVERY = 8
PHASE = 0      # extra frames on the settled field before each request (and in battle before the kill): --phase,
               # to sample a transition at several start phases (the drive's and the game's own cycles)


def mode_options(spec: str) -> dict[str, str]:
    """'accurate' | 'fast' | 'fast16' | 'fast8+clock100' -> core options."""
    if spec in MODES:
        return dict(MODES[spec])
    opts = dict(MODES["accurate"])
    for part in spec.split("+"):
        if part.startswith("fast"):
            opts["pcsx_rearmed_fs7_fastcd"] = part[4:] or FAST
        elif part.startswith("clock"):
            opts["pcsx_rearmed_psxclock"] = part[5:]
        elif part != "accurate":
            raise ValueError(f"unknown mode part {part!r}")
    return opts


class Stats:
    """The core's fs7_cd_stats (absent on a core without the patch)."""

    NAMES = ["fast", "realtime", "holds", "fast_seeks", "mode", "retry", "mdec", "stream"]

    def __init__(self, m):
        try:
            self.arr = (C.c_uint * 8).in_dll(m.core.lib, "fs7_cd_stats")
        except ValueError:
            self.arr = None
        self.mark()

    def mark(self) -> None:
        self.base = list(self.arr) if self.arr is not None else [0] * 8

    def delta(self) -> dict:
        if self.arr is None:
            return {}
        now = list(self.arr)
        d = {k: now[i] - self.base[i] for i, k in enumerate(self.NAMES) if k != "mode"}
        d["mode"] = now[4]
        return d


def _set_mode(m, opts: dict) -> None:
    for k, v in opts.items():
        m.core.set_option(k, v)
    m.run(1)


def _field_loop_after(m, limit: int = 3000) -> None:
    """Until a field is loaded, idle, and its loop makes a pass (the pad works)."""
    start = m.frames
    while not (m.u8(R.MODULE) == 7 and R.field_loaded(m) and m.u8(R.REQUEST) == 0):
        if m.frames - start > limit:
            raise TimeoutError(f"no field after {limit} frames ({R.snapshot(m)})")
        m.run(1)
    m.field_loop()


def _dat_hash(m) -> str:
    return hashlib.sha1(m.read(R.FIELD_DAT, 77776)).hexdigest()[:12]


def field(m, base: bytes, name: str, st: Stats) -> dict:
    from ..scenario import warp_entry
    entry = warp_entry(name)
    m.load_state(base)
    m.run(2 + PHASE)
    st.mark()
    t0 = m.frames
    for a, d in R.jump_request(*entry):
        m.poke(a, d)
    m.run(1)
    m.wait_field(entry[0], 1200)
    cleared = m.frames
    m.field_loop()
    return {"control": m.frames - t0, "load": m.frames - cleared, "dat": _dat_hash(m), **st.delta()}


def battle_in(m, base: bytes, bid: int, st: Stats) -> tuple[dict, bytes]:
    from . import battle as B
    m.load_state(base)
    m.run(2 + PHASE)
    st.mark()
    t0 = m.frames
    for a, d in R.battle_request(bid):
        m.poke(a, d)
    dark = False
    while True:
        m.run(1)
        if m.frames - t0 > 2000:
            raise TimeoutError(f"battle {bid} never lit ({R.snapshot(m)})")
        b = m.brightness()
        if B.loaded(m) and b < 1:
            dark = True
        if dark and b >= 10:
            break
    lit = m.frames - t0
    out = {"lit": lit, **st.delta()}
    m.poke(R.REQUEST, b"\x00")     # as fs7.emu.battle does: left set, the field restarts the battle
    # "atb": the battle running, the leader's ATB first moving (FF7 lights the battle before it
    # has read the party's battle models; T482/T492)
    atb_at = B.ui_addr(0) + B.U_ATB
    atb0, atb = m.u16(atb_at), None
    for i in range(600):
        if i == 120:
            state = m.save_state()
        m.run(1)
        if atb is None and m.u16(atb_at) != atb0:
            atb = m.frames - t0
        if atb is not None and i >= 120:
            break
    out["atb"] = atb
    return out, state


def battle_out(m, state: bytes, st: Stats) -> dict:
    from . import battle as B
    m.load_state(state)
    m.run(PHASE)
    b = B.Battle(m)
    b.kill()
    st.mark()
    t0 = m.frames
    i = 0
    # until the field's loop runs, Circle all along: with fast loading FF7 has the next map's
    # files in RAM while its spoils screen still waits for a press (the field id, module and
    # map data already read as the field's)
    # "faded": the battle scene black for the first time (the battle over: what the battle shows after the kill,
    # an enemy's last line included, is before it; the spoils screens and the field's reload after it)
    tick, faded = m.u8(R.FIELD_TICK), None
    while not (m.u8(R.MODULE) == 7 and R.field_loaded(m) and m.u8(R.REQUEST) == 0
               and m.u8(R.FIELD_TICK) != tick):
        if m.frames - t0 > 6000:
            raise TimeoutError(f"no field after the battle ({R.snapshot(m)})")
        if not R.field_loaded(m):
            tick = m.u8(R.FIELD_TICK)
        m.run(1, "circle" if i % CIRCLE_EVERY == 0 else None)
        i += 1
        if faded is None and m.brightness() < 1:
            faded = m.frames - t0
    return {"to_field": m.frames - t0, "faded": faded, **st.delta()}


def world(m, base: bytes, st: Stats, entry: int, walk: str, frames: int) -> dict:
    from . import world as WM
    m.load_state(base)
    m.run(2 + PHASE)
    st.mark()
    t0 = m.frames
    for a, d in R.jump_request(entry, 0, 0, 0, 0):
        m.poke(a, d)
    m.run_until(lambda: WM.on_map(m), 3000, what="the world map")
    out = {"in": m.frames - t0, **{f"in_{k}": v for k, v in st.delta().items()}}
    m.run(120)
    from . import field as F
    for _ in range(6):                 # the first visit's tutorial window
        if not F.windows(m):
            break
        m.tap("circle", 6, 30)
    m.run(30)
    t1 = m.frames
    while WM.on_map(m):                # walk until the town's gateway starts the jump
        if m.frames - t1 > frames:
            out["out_error"] = f"no field after walking {walk} for {frames} frames"
            return out
        m.run(1, walk)
    st.mark()
    t1 = m.frames
    _field_loop_after(m)
    out.update({"out": m.frames - t1, **{f"out_{k}": v for k, v in st.delta().items()}})
    return out


def menu(m, base: bytes, st: Stats) -> dict:
    m.load_state(base)
    m.run(2 + PHASE)
    st.mark()
    t0 = m.frames
    m.run(1, "triangle")
    m.run_until(lambda: m.u8(R.REQUEST) == 9, 300, buttons="triangle", what="the menu")
    req = m.frames - t0
    dark, last, same = False, -1.0, 0
    while same < 10 and m.frames - t0 < 600:   # faded out, then in: the brightness settles
        m.run(1)
        b = m.brightness()
        dark = dark or b < 1
        same = same + 1 if dark and b >= 10 and b == last else 0
        last = b
    return {"request": req, "drawn": m.frames - t0 - 10, **st.delta()}


def make_card(m, base: bytes) -> bytes:
    from .. import demo
    m.load_state(base)
    m.run(2)
    return demo.save_to_card(m)


def continue_(m, card: bytes, st: Stats) -> dict:
    """Title -> Continue -> SLOT 1 -> FILE 01 (timed from this press) -> the field loop."""
    from ..demo import TITLE_HAND
    from .boot import TITLE_FRAMES
    m.load(m.image)
    ram = m.core.save_ram()
    ram[:] = bytearray(card)
    m.run(TITLE_FRAMES)
    # past the logos and the intro (with a real BIOS's logo first, as Beetle PSX shows it)
    m.run_until(lambda: m.u8(TITLE_HAND) in (99, 111), 6000, buttons="circle", on=6, off=54,
                what="the title menu")
    m.run(120)
    for _ in range(4):
        if m.u8(TITLE_HAND) == 111:
            break
        m.run(20, "down")
        m.run(60)
    m.tap("circle", 8, 150)        # Continue?
    m.tap("circle", 8, 150)        # SLOT 1
    st.mark()
    t0 = m.frames
    m.run(8, "circle")             # FILE 01
    _field_loop_after(m)
    return {"to_field": m.frames - t0, "field": m.field_id(), **st.delta()}


def boot_and_movie(m, st: Stats) -> dict:
    """Power-on -> the title picture lit (no presses: past the logos); New Game (the field id set) -> the opening
    movie's first frame; then 600 frames of it."""
    m.load(m.image)
    ram = m.core.save_ram()
    ram[:] = bytearray(len(ram))       # no card: the hand on NEW GAME
    st.mark()
    t0 = m.frames
    m.run_until(lambda: m.brightness() >= 50, 6000, what="the title picture")
    out = {"boot": m.frames - t0}
    m.new_game()
    st.mark()
    t1 = m.frames
    m.run_until(lambda: m.u16(0x8006E114) > 0, 4000, what="the opening movie")
    out["movie_start"] = m.frames - t1
    out.update({f"start_{k}": v for k, v in st.delta().items()})
    st.mark()
    m.run(600)
    out.update({f"during_{k}": v for k, v in st.delta().items()})
    return out


def movie_av(m, frames: int = 3000) -> dict:
    """New Game, then `frames` frames of the opening movie from its counter's first move: the
    counter per frame and the PCM (for av_compare)."""
    import numpy as np
    m.load(m.image)
    ram = m.core.save_ram()
    ram[:] = bytearray(len(ram))
    m.new_game()
    m.run_until(lambda: m.u16(0x8006E114) > 0, 4000, what="the opening movie")
    counts = []
    m.record()
    for _ in range(frames):
        m.run(1)
        counts.append(m.u16(0x8006E114))
    return {"counts": counts, "pcm": np.asarray(m.recorded(), dtype=np.int32)}


def av_compare(a: dict, b: dict, search: int = 1470) -> dict:
    """The movie in two modes, aligned on the sound (best lag within +-search samples): how many
    samples are identical, and how far apart (frames) the picture's frame changes fall."""
    import numpy as np
    pa, pb = a["pcm"], b["pcm"]
    probe = slice(20000, 200000)
    best = min(range(-search, search + 1),
               key=lambda lag: np.abs(pa[probe.start + max(lag, 0):probe.stop + max(lag, 0)]
                                      - pb[probe.start + max(-lag, 0):probe.stop + max(-lag, 0)]).mean())
    x, y = pa[max(best, 0):], pb[max(-best, 0):]
    n = min(len(x), len(y))
    same = (np.abs(x[:n] - y[:n]).max(axis=1) == 0)
    first = int(np.argmin(same)) if not same.all() else n
    ca, cb = a["counts"], b["counts"]
    ta = [i for i in range(1, len(ca)) if ca[i] != ca[i - 1]]
    tb = [i for i in range(1, len(cb)) if cb[i] != cb[i - 1]]
    offs = sorted({i - j for i, j in zip(ta, tb)})
    return {"audio_lag_samples": best, "identical_samples": round(float(same.mean()), 4),
            "identical_until_s": round(first / 44100, 1), "frame_change_offsets": offs,
            "movie_frames": [ca[-1], cb[-1]]}


def run(image: Path, modes: list[str], groups: list[str], maps: list[str], battles: list[int],
        log=lambda s: print(s, flush=True), party: list[int] | None = None) -> dict:
    from .. import scenario as S
    from .boot import Machine
    party = list(party if party is not None else PARTY)
    res: dict = {"image": str(image), "modes": {k: mode_options(k) for k in modes}, "party": party, "phase": PHASE,
                 "results": {}}
    with Machine(image) as m:
        st = Stats(m)
        if st.arr is None:     # another core (Beetle PSX for make accurate-check): its own start states
            S.CACHE = S.CACHE.parent / f"scenario-cache-{Path(m.core.path).stem}"
        _set_mode(m, mode_options("accurate"))
        sc = S.from_data("loadbench", {"start": {"from": "opening", "warp": "MD1_1"},
                                       "setup": {"party": party}})
        S.prepare(m, Path(image), sc, {}, Path("/tmp/none"), S._LazyNames(Path(image)), log=lambda *_: None)
        m.run(240)
        base = m.save_state()
        card = make_card(m, base) if "continue" in groups else None
        for mode in modes:
            _set_mode(m, mode_options(mode))
            r = res["results"][mode] = {}
            if "field" in groups:
                r["field"] = {}
                for name in maps:
                    try:
                        r["field"][name] = field(m, base, name, st)
                    except Exception as e:     # noqa: BLE001 (a map that fails is reported, the rest go on)
                        r["field"][name] = {"error": str(e)[:200]}
                    log(f"{image.name} {mode} field {name}: {r['field'][name]}")
            if "battle" in groups:
                r["battle"] = {}
                for bid in battles:
                    b = r["battle"][str(bid)] = {}
                    try:
                        b["in"], state = battle_in(m, base, bid, st)
                        b["out"] = battle_out(m, state, st)
                    except Exception as e:     # noqa: BLE001
                        b["error"] = str(e)[:200]
                    log(f"{image.name} {mode} battle {bid}: {r['battle'][str(bid)]}")
            if "world" in groups:
                try:
                    r["world"] = world(m, base, st, 1, "up", 1500)
                except Exception as e:         # noqa: BLE001
                    r["world"] = {"error": str(e)[:200]}
                log(f"{image.name} {mode} world: {r['world']}")
            if "menu" in groups:
                r["menu"] = menu(m, base, st)
                log(f"{image.name} {mode} menu: {r['menu']}")
            if "continue" in groups:
                try:
                    r["continue"] = continue_(m, card, st)
                except Exception as e:         # noqa: BLE001
                    r["continue"] = {"error": str(e)[:200]}
                log(f"{image.name} {mode} continue: {r['continue']}")
            if "movie" in groups:
                try:
                    r["movie"] = boot_and_movie(m, st)
                except Exception as e:         # noqa: BLE001
                    r["movie"] = {"error": str(e)[:200]}
                log(f"{image.name} {mode} boot/movie: {r['movie']}")
        if "av" in groups and len(modes) > 1:
            took = {}
            for mode in modes[:2]:
                _set_mode(m, mode_options(mode))
                took[mode] = movie_av(m)
            res["av"] = av_compare(*took.values())
            log(f"{image.name} A/V {modes[0]} vs {modes[1]}: {res['av']}")
    return res


def rows(res: dict) -> dict[str, dict[str, int | None]]:
    """{transition: {mode: frames}} from one run()."""
    out: dict[str, dict] = {}

    def put(key, mode, v):
        out.setdefault(key, {})[mode] = v

    for mode, r in res["results"].items():
        for name, f in r.get("field", {}).items():
            put(f"field -> {name}", mode, f.get("control"))
        for bid, b in r.get("battle", {}).items():
            put(f"field -> battle {bid}", mode, b.get("in", {}).get("lit"))
            put(f"field -> battle {bid} ATB running", mode, b.get("in", {}).get("atb"))
            put(f"battle {bid} -> field", mode, b.get("out", {}).get("to_field"))
            o = b.get("out", {})
            put(f"battle {bid} faded -> field", mode,
                o["to_field"] - o["faded"] if o.get("faded") is not None and "to_field" in o else None)
        w = r.get("world", {})
        put("field -> world map", mode, w.get("in"))
        put("world map -> field", mode, w.get("out"))
        put("menu (faded in)", mode, r.get("menu", {}).get("drawn"))
        put("Continue (FILE 01 -> field)", mode, r.get("continue", {}).get("to_field"))
        mv = r.get("movie", {})
        put("New Game -> opening FMV", mode, mv.get("movie_start"))
        put("power-on -> title", mode, mv.get("boot"))
    return out


def table(paths: list[Path]) -> str:
    """Markdown: one row per transition, a column per image and mode."""
    runs = [(Path(p).stem, json.loads(Path(p).read_text())) for p in paths]
    cols, data = [], {}
    for label, res in runs:
        for key, per in rows(res).items():
            for mode, v in per.items():
                col = f"{label} {mode}"
                if col not in cols:
                    cols.append(col)
                data.setdefault(key, {})[col] = v
    lines = ["| transition | " + " | ".join(cols) + " |", "| --- |" + " ---: |" * len(cols)]
    for key, per in data.items():
        lines.append(f"| {key} | " + " | ".join("" if per.get(c) is None else str(per[c]) for c in cols) + " |")
    return "\n".join(lines)


def problems(res: dict) -> list[str]:
    """What went wrong in a run (for --check): errors, a movie that never started or read
    sectors fast while it played, a Continue that did not land, maps whose data differ
    between modes, reads the game had to retry in fast loading."""
    out = []
    for mode, r in res["results"].items():
        for group, v in r.items():
            items = v.items() if group in ("field", "battle") else [(group, v)]
            for name, x in items:
                if not isinstance(x, dict):
                    continue
                if "error" in x:
                    out.append(f"{mode} {group} {name}: {x['error']}")
                for k in ("out_error",):
                    if k in x:
                        out.append(f"{mode} {group} {name}: {x[k]}")
        mv = r.get("movie", {})
        if mv.get("during_fast"):
            out.append(f"{mode}: {mv['during_fast']} movie sectors read fast")
        if r.get("continue") and not r["continue"].get("field") and "error" not in r["continue"]:
            out.append(f"{mode}: Continue loaded no field")
    modes = list(res["results"])
    for name, f in res["results"][modes[0]].get("field", {}).items():
        dats = {res["results"][m].get("field", {}).get(name, {}).get("dat") for m in modes}
        if len(dats) > 1:
            out.append(f"field {name}: the map's data differ between modes {dats}")
    for mode, r in res["results"].items():
        if mode != "accurate":
            n = sum(x.get("retry", 0) for x in r.get("field", {}).values())
            if n:
                out.append(f"{mode}: {n} sectors read while FF7 retried")
    return out


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "table":       # python -m fs7.emu.loadbench table a.json b.json
        print(table([Path(p) for p in argv[1:]]))
        return 0
    from ..scenario import default_image
    ap = argparse.ArgumentParser(prog="python -m fs7.emu.loadbench", description=__doc__.split("\n\n")[0])
    ap.add_argument("image", type=Path, nargs="?", help="a disc 1 .cue (default: this branch's build)")
    ap.add_argument("--modes", default="accurate,fast")
    ap.add_argument("--groups", default="field,battle,world,menu,continue,movie")
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--battles", default=",".join(map(str, BATTLES)))
    ap.add_argument("--party", default=",".join(map(str, PARTY)), help="FF7 character ids (0-8) for every transition")
    ap.add_argument("--phase", type=int, default=0, help="frames to wait before each request (sample start phases)")
    ap.add_argument("--json", type=Path, help="default: out/<branch>/loadbench/<image>-<core>.json")
    ap.add_argument("--check", action="store_true", help="exit 1 on any problem (errors, fast movie sectors, ...)")
    a = ap.parse_args(argv)
    image = a.image or default_image()
    global PHASE
    PHASE = a.phase
    t = time.time()
    out = run(image, a.modes.split(","), a.groups.split(","), a.maps.split(","),
              [int(b) for b in a.battles.split(",")], party=[int(c) for c in a.party.split(",")])
    from .boot import core_path
    out["core"] = str(core_path())
    if a.json is None:
        a.json = default_image().parent / "loadbench" / f"{image.stem}-{Path(out['core']).stem}.json"
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1))
    print(table([a.json]))
    bad = problems(out)
    for b in bad:
        print("PROBLEM:", b)
    print(f"done in {time.time() - t:.0f} s -> {a.json}")
    return 1 if a.check and bad else 0


if __name__ == "__main__":
    sys.exit(main())

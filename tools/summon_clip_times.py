"""When a summon's creature plays which frame of which clip (T243).

    uv run python tools/summon_clip_times.py shiva [--frames 1500] [--image BUILD.cue] [--json OUT]
    uv run python tools/summon_clip_times.py odin --battle 300            # the sword (ODIN2.BIN)
    uv run python tools/summon_clip_times.py odin --file ODIN1.BIN        # the Gunge Lance, in battle 324

A creature's performance is its clips (docs/SUMMONS.md "What a creature's performance can
change"); the effect's code decides when each one plays and its camera cuts regardless. To
write a new performance against the effect's shots one needs the clock: which clip frame is
on screen at which moment of the cast.

The battle engine decodes a model's clip one frame per screen update (every 4 vsyncs) and
keeps the bit position it has reached in the clip's stream (BATTLE.X 0x800D376C returns it,
docs/FORMATS.md). This casts the summon headless on FF7's disc (battle 324, as `fs7 summons
cast`), samples RAM every 2 frames and looks for the word that walks through the bit
positions FF7's clips have after each of their frames. It prints each run of a clip: from
when to when (seconds after the confirm) and which frames, and whether it played once,
looped or held.

Seen 2026-11-11 (the first three): the engine's word is 0x80153C2C; 0x801FFDA4 holds a copy that
lingers after the creature has gone.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIVE = "0x80153c2c"            # where the battle engine keeps the summon creature's clip position (seen for Shiva, Ifrit, Ramuh)
sys.path.insert(0, str(ROOT / "src"))


def bit_positions(model) -> dict[int, list[int]]:
    """{clip slot: the stream's bit position after each frame}."""
    from fs7 import battlemodel as bm
    tracks = len(model.skeleton.bones)
    out = {}
    for slot, (sec, _) in model.clips()[0].items():
        data = model.sections[sec]
        count, size, key = struct.unpack_from("<HHB", data, 0)
        b = bm._Bits(bytes(data[5:5 + size]))
        for _ in range(3):
            b.get(16)
        for _ in range(3 * tracks):
            b.get(12 - key)
        pos = [b.pos]
        for _ in range(count - 1):
            for _ in range(3):
                b.offset()
            for _ in range(3 * tracks):
                b.delta(key)
            pos.append(b.pos)
        out[slot] = pos
    return out


def runs(values: list[int], clips: dict[int, list[int]], every: int) -> list[dict]:
    """The word's history as runs of one clip: [{clip, from, to (seconds), first, last (frames), samples}]."""
    index = {slot: {p: i for i, p in enumerate(pos)} for slot, pos in clips.items()}
    out: list[dict] = []
    for t, v in enumerate(values):
        hits = {slot: ix[v] for slot, ix in index.items() if v in ix}
        if not hits:
            continue
        sec = round(t * every / 60, 2)
        cur = out[-1] if out else None
        if cur is not None and cur["clip"] in hits and hits[cur["clip"]] >= cur["last"] and sec - cur["to"] < 1.0:
            cur["last"], cur["to"], cur["samples"] = hits[cur["clip"]], sec, cur["samples"] + 1
            cur["maybe"] &= set(hits)
            continue
        slot = min(hits, key=lambda s: hits[s])
        out.append({"clip": slot, "from": sec, "to": sec, "first": hits[slot], "last": hits[slot], "samples": 1,
                    "maybe": set(hits)})
    # a run that could be several clips (their first frames share a bit position): the one it went on in
    for r in out:
        r["clip"] = min(r.pop("maybe") or {r["clip"]})
    return out


def trace(name: str, frames: int = 1500, image: Path | None = None, every: int = 2, log=print, file: str | None = None, battle: int | None = None) -> dict:
    from fs7 import config, summons
    from fs7.disc import Disc
    from fs7.emu.boot import Machine
    from fs7.preview import ingame
    s = summons.find(int(name) if name.isdigit() else name)
    file = file.upper() if file else next(f for f in s.files if f in summons.MODEL_AT)
    disc = Disc.open(config.base_bin(1))
    try:
        blob = disc.read(f"MAGIC/{file}")
    finally:
        disc.close()
    model = summons.load_model(summons.model_slot(file, blob), blob)
    clips = bit_positions(model)
    wanted = np.array(sorted({p for v in clips.values() for p in v}), np.uint32)
    cue = Path(image) if image else ingame.local_copy(config.base_bin(1)).with_suffix(".cue")
    hist = []
    with Machine(cue) as m:
        m.new_game()
        m.wait_field(116, 15000)
        m.run(60)
        summons.begin_cast(m, s, battle=battle or summons.BATTLE)
        for _ in range(0, frames, every):
            m.run(every)
            hist.append(np.frombuffer(m.ram().tobytes(), "<u4").copy())
    hist = np.array(hist)
    hits = np.isin(hist, wanted)
    count = hits.sum(0)
    ok = np.nonzero(count >= 8)[0]
    distinct = np.array([len(set(hist[hits[:, c], c].tolist())) for c in ok])
    best = ok[np.argsort(-distinct)[:4]]
    out = {"summon": s.key, "file": file, "clips": {str(k): len(v) for k, v in clips.items()}, "words": []}
    for c in best:
        n = len(set(hist[hits[:, c], c].tolist()))
        if n < 6:
            continue
        rs = runs([int(v) for v in hist[:, c]], clips, every)
        out["words"].append({"address": f"{0x80000000 + 4 * int(c):#x}", "positions_seen": n, "runs": rs})
    # the engine's own word first (the others are copies that outlive the creature)
    out["words"].sort(key=lambda w: (w["address"] != LIVE, -w["positions_seen"]))
    for w in out["words"][:2]:
        log(f"{s.ff7} ({file}): clip position at {w['address']} ({w['positions_seen']} positions seen)")
        for r in w["runs"]:
            n = r["last"] - r["first"] + 1
            rate = n / max(r["to"] - r["from"], 1e-9) if n > 1 else 0
            log(f"  {r['from']:6.2f} - {r['to']:6.2f} s  clip {r['clip']} frames {r['first']}-{r['last']} of "
                f"{out['clips'][str(r['clip'])]}" + (f"  ({rate:.1f} a second)" if n > 1 else "  (held)"))
    if not out["words"]:
        log(f"{s.ff7} ({file}): no word in RAM walks through the clips' bit positions")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--image", type=Path, help="a .cue to cast on (default FF7's disc)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--file", help="which of the summon's creatures to follow (ODIN1.BIN, DEBUCHO.BIN; default the first)")
    ap.add_argument("--battle", type=int, help="the formation to cast in (default 324; 300 = two MPs: Odin's sword, as fs7 summons record)")
    a = ap.parse_args()
    out = trace(a.name, a.frames, a.image, file=a.file, battle=a.battle)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Kramer's battle stance, moving (T236).

    uv run python mod/graphics/source/models/kramer_idle.py            # YUFI's anim00 in place

Mikola, 2026-11-11: "kramer is not animating". The stance clip authored for Kramer's rig
(anim00 of YUFI.glb, 30 keys, 1.9 s, looped by the battle engine while he waits) held one
pose: no rotation key differed from the first by more than 0.006. Jerry, George and Frank
shift their weight and breathe in theirs (FF7's own clips).

This writes a small loop over those 30 keys, on top of the authored pose: the hips and chest
sway and lean two or three degrees, the head tips and nods up to five and a beat behind (he
is never quite still), the upper arms give with the chest. Each bone's key is its authored
rotation turned by a small angle about its own axes, a whole number of cycles over the clip,
so the last key meets the first. Legs and feet are not touched: they stay planted. The thing
in his hand is keyed in the model's space and stays where it was; the hands move under it by
about a centimetre.

A model that already has `fs7_kramer_idle` is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_pass as fp  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL, CLIP = "YUFI", "anim00"
# bone -> turns about its own x, y, z: (degrees, cycles over the clip, phase in cycles)
SWAY = {
    "bone01": ((0.0, 1, 0.0), (0.0, 1, 0.0), (1.8, 1, 0.00)),                    # hips: side to side
    "bone02": ((3.0, 1, 0.10), (0.0, 1, 0.0), (2.2, 1, 0.20)),                   # chest: breathes, leans
    "bone03": ((4.0, 2, 0.30), (3.0, 1, 0.55), (5.0, 1, 0.35)),                  # head: nods twice, turns, tips
    "bone09": ((3.0, 1, 0.25), (0.0, 1, 0.0), (0.0, 1, 0.0)),                    # upper arms give with the chest
    "bone17": ((3.0, 1, 0.25), (0.0, 1, 0.0), (0.0, 1, 0.0)),
}


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion products a * b, (n, 4) each, x y z w."""
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], 1)


def _turn(axis: int, degrees: np.ndarray) -> np.ndarray:
    h = np.radians(degrees) / 2
    q = np.zeros((len(h), 4))
    q[:, axis], q[:, 3] = np.sin(h), np.cos(h)
    return q


def enliven(src: Path, out: Path) -> dict:
    g = fp.Glb(src)
    d = g.doc
    if "fs7_kramer_idle" in d.get("extras", {}):
        raise ValueError(f"{src.name} already has its moving stance: start from the model before it")
    index = {n.get("name"): i for i, n in enumerate(d["nodes"])}
    anim = next(a for a in d["animations"] if a.get("name") == CLIP)
    report = {"recipe": "mod/graphics/source/models/kramer_idle.py", "source_sha256": g.sha, "clip": CLIP, "bones": {}}
    for ch in anim["channels"]:
        name = d["nodes"][ch["target"]["node"]].get("name")
        if ch["target"]["path"] != "rotation" or name not in SWAY:
            continue
        acc = anim["samplers"][ch["sampler"]]["output"]
        q = g._acc(acc).astype(float)
        n = len(q)
        phase = np.arange(n) / (n - 1)
        new = q.copy()
        for axis, (deg, cycles, shift) in enumerate(SWAY[name]):
            if deg:
                new = _mul(new, _turn(axis, deg * np.sin(2 * np.pi * (cycles * phase + shift)) - deg * np.sin(2 * np.pi * shift)))
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        a = d["accessors"][acc]
        bv = d["bufferViews"][a["bufferView"]]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        g.bin[o:o + new.size * 4] = new.astype("<f4").tobytes()
        report["bones"][name] = {"keys": n, "largest_change": round(float(np.abs(new - q).max()), 4),
                                 "first_to_last": round(float(np.abs(new[0] - new[-1]).max()), 6)}
    d.setdefault("extras", {})["fs7_kramer_idle"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="the result (default: over the installed model)")
    a = ap.parse_args()
    src = BATTLE / MODEL / f"{MODEL}.glb"
    print(json.dumps(enliven(src, a.out or src)))


if __name__ == "__main__":
    main()

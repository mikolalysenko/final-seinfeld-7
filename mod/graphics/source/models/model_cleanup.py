"""Stray polygons and wrong colours on installed models, fixed in place (T218).

    uv run python mod/graphics/source/models/model_cleanup.py uncle-leo-field
    uv run python mod/graphics/source/models/model_cleanup.py uncle-leo-battle
    uv run python mod/graphics/source/models/model_cleanup.py uncle-leo-battle-hair
    uv run python mod/graphics/source/models/model_cleanup.py uncle-leo-field-neck

Mikola, 2026-11-11: "uncle leo has a lot of glitchy polygons". Each entry of CLEANUPS
names the files and a list of operations on one mesh node; nothing else in the file
changes (face_pass.Glb). Operations:

    ("drop", node, colour, tolerance)            delete the triangles of that colour
    ("drop-small", node, max_area_cm2, colour, tolerance)   only those below an area
    ("paint", node, colour, tolerance, new)      repaint them, keeping each corner's shading
    ("white", node, material)                    textured polygons back to neutral white
    ("move", node, (dx, dy, dz), (sx, sy, sz))   scale about the node's centre, then shift
    ("tone", node, factor)                       every colour of the node brighter or darker
    ("remove", node)                             battle only: the bone keeps no mesh at all

Colours are sRGB triangle means. `extras.fs7_cleanup` records each clean-up by name; a model
refuses the one it already has.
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
from fs7 import intake  # noqa: E402

MODELS = ROOT / "mod" / "models"
COAT = (51, 32, 24)

CLEANUPS: dict[str, tuple[tuple[str, ...], list[tuple]]] = {
    # the kit recolour of Vincent: what was left of his look reads as glitches on Leo
    "uncle-leo-field": (("field/VINCENT.glb",), [
        ("drop", "part03", (70, 66, 62), 12),            # sculpted brows under the engine's (doubled, two-sided)
        ("drop-small", "part03", 2.0, (80, 76, 72), 14),  # slivers at the nose tip
        ("drop", "part03", (140, 66, 56), 14),            # sculpted lips under the mouth panel
        ("white", "part03", "eye"),                       # two eye polygons were tinted pink: red eyes in the game
        ("paint", "part11", (176, 40, 38), 30, (83, 52, 40)),   # Vincent's red claw cuff on one forearm only
        ("move", "part05", (0.0, 0.0, 0.085), (1.25, 1.0, 0.7)),   # the cape tail floated 20 cm behind the back
    ]),
    # Mikola: "uncle leo has a bunch of glitchy polygons and noise around his neck". Vincent's long
    # hair is five chains of bones hanging from the head; recoloured coat brown on a bald man they
    # were dark strips across his face, collar and chest, swinging with every move
    "uncle-leo-battle-hair": (("battle/VINSENT/VINSENT.glb", "battle/VINSENT2/VINSENT2.glb", "battle/VINSENT3/VINSENT3.glb"), [
        ("remove", "bone04_mesh"), ("remove", "bone05_mesh"), ("remove", "bone06_mesh"), ("remove", "bone08_mesh"),
        ("remove", "bone09_mesh"),
    ]),
    # the same hair on the field model is one strip down the back (a part cannot be emptied there):
    # in the mantle's red and flat against the back it is the mantle's fold, not a tail from the neck
    "uncle-leo-field-neck": (("field/VINCENT.glb",), [
        ("paint", "part05", COAT, 40, (88, 20, 19)),
        ("move", "part05", (0.0, 0.0, 0.03), (1.15, 1.0, 0.6)),
    ]),
    # the first segment of each of the four cape chains kept Vincent's red: red spikes down a brown cape
    "uncle-leo-battle": (("battle/VINSENT/VINSENT.glb", "battle/VINSENT2/VINSENT2.glb", "battle/VINSENT3/VINSENT3.glb"), [
        ("paint", "bone12_mesh", (76, 24, 21), 60, COAT), ("paint", "bone16_mesh", (76, 24, 21), 60, COAT),
        ("paint", "bone20_mesh", (76, 24, 21), 60, COAT), ("paint", "bone24_mesh", (76, 24, 21), 60, COAT),
    ]),
}


def _is(s: fp.Soup, colour, tol) -> np.ndarray:
    return np.isin(s.mat, fp.PLAIN) & (np.abs(s.srgb.mean(1) - np.asarray(colour, float)).max(1) <= tol)


def cleanup(src: Path, out: Path, ops: list[tuple], name: str = "") -> dict:
    g = fp.Glb(src)
    had = g.doc.get("extras", {}).get("fs7_cleanup", {})
    if "operations" in had:                    # the first clean-ups recorded one report without a name
        had = {"first": had}
    if name in had:
        raise ValueError(f"{src.name} already has the clean-up {name}: start from the model before it")
    report = {"recipe": "mod/graphics/source/models/model_cleanup.py", "source_sha256": g.sha, "operations": []}
    for op in ops:
        kind, node = op[0], op[1]
        if kind == "remove":
            g.node(node).pop("mesh")
            report["operations"].append({"op": kind, "node": node})
            continue
        s = g.soup(node)
        n = 0
        if kind == "drop":
            sel = _is(s, op[2], op[3])
            n, s = int(sel.sum()), s.take(~sel)
        elif kind == "drop-small":
            area = np.linalg.norm(np.cross(s.pos[:, 1] - s.pos[:, 0], s.pos[:, 2] - s.pos[:, 0]), axis=1) / 2 * 1e4
            sel = _is(s, op[3], op[4]) & (area <= op[2])
            n, s = int(sel.sum()), s.take(~sel)
        elif kind == "paint":
            sel = _is(s, op[2], op[3])
            n = int(sel.sum())
            if n:                              # each corner keeps its brightness relative to the old colour
                was = intake.linear_to_srgb(s.col[sel]) * 255
                shade = (was.sum(-1, keepdims=True) / max(sum(op[2]), 1)).clip(.3, 2.5)
                new = (np.asarray(op[4], float) * shade).clip(0, 255) / 255
                s.col[sel] = np.where(new <= .04045, new / 12.92, ((new + .055) / 1.055) ** 2.4)
        elif kind == "white":
            sel = s.mat == op[2]
            n = int((np.abs(s.col[sel] - 1).max((1, 2)) > 1e-3).sum())
            s.col[sel] = 1.0
        elif kind == "tone":
            srgb = (intake.linear_to_srgb(s.col) * op[2]).clip(0, 1)
            s.col = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
            n = len(s)
        elif kind == "move":
            p = s.pos.reshape(-1, 3)
            centre = (p.min(0) + p.max(0)) / 2
            s.pos = (s.pos - centre) * op[3] + centre + op[2]
            n = len(s)
        else:
            raise ValueError(f"unknown operation {kind}")
        g.set_soup(node, s, plain=fp.PLAIN)
        report["operations"].append({"op": kind, "node": node, "triangles": n})
    g.doc.setdefault("extras", {})["fs7_cleanup"] = {**had, name: report}
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", choices=sorted(CLEANUPS))
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    files, ops = CLEANUPS[a.name]
    for f in files:
        src = MODELS / f
        if not src.exists():
            print(f, "missing")
            continue
        dst = (a.out / Path(f).name) if a.out else src
        print(f, json.dumps(cleanup(src, dst, ops, a.name)["operations"]))


if __name__ == "__main__":
    main()

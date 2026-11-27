"""George's field head built on Jerry's field head (T228).

    uv run python mod/graphics/source/models/george_field_head.py            # BALLET.glb in place
    uv run python mod/graphics/source/models/george_field_head.py --out FILE

Mikola, 2026-11-11: "check each model side by side using jerry as a reference for proportions …
do a test in engine with the painted anime faces and eye polygon animations … remove painted
eyes on elaine and george and make sure the anime eyes work with glasses".

The engine test (each of the four as leader on MKT_IA, 300 frames, the head enlarged) showed
Jerry's field head right: both eyes with their brows, the blink, the smirk. George's was not:
a head 1.18 times Jerry's on a shorter body (2.1 heads tall where Jerry is 2.8), one eye and
stray dark bits behind the rims (72 eye polygons cut round lens shapes), hair shards across
the scalp.

So George's head (BALLET.glb, part03) is Jerry's field head as installed (mod/models/field/
CLOUD.glb, part03: the face's skin, ears and nose, and the eye and mouth polygons the field
engine draws from FIELD.TDB), made George's:

* Jerry's hair is laid onto a smooth skull and painted: skin over the top (bald), the dark
  fringe at the sides and round the back;
* wire rims stand in front of the eye polygons, six-sided, with a bridge and arms to the
  ears. No lenses: the engine's eyes show through and blink;
* the head sits on George's shoulders at Jerry's size.

The eyes, brows and mouth are George's own face sheet (mod/models/field/faces/george.png):
the engine picks the sheet by the model's face id, which stays George's. His body stays the
installed one.

A model that already has `fs7_george_field_head` is rebuilt the same from Jerry's head: the old
George head is not read.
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
import jerry_ff7 as jf  # noqa: E402

FIELD = ROOT / "mod" / "models" / "field"
MODEL, SOURCE, PART = "BALLET", "CLOUD", "part03"
PLAIN = "vertex colour"

SKULL = np.array([0.0, 1.56, -0.05])            # the middle of Jerry's head (his model's frame)
DOME = (0.200, 0.245, 0.300, 0.185, 0.200)      # the bald skull: half sizes across, up, down, to the front, to the back
FRINGE_TOP = 1.64                               # the fringe reaches this high (Jerry's frame)
FRINGE_FRONT = 0.09                             # and this far forward: just in front of the ears
FRINGE_DARK, FRINGE_LIGHT = (30, 20, 15), (86, 62, 46)
RIM = (150, 118, 52)
LENS = (0.086, 1.538)                           # a lens's middle, right side (Jerry's frame): the eye in the eye polygons
LENS_R, RIM_W, RIM_OFF, RIM_SIDES = 0.056, 0.016, 0.016, 6
SEAT = 0.037                                    # how far the head's underside sits below the top of the chest (Jerry's does)
FORWARD = 0.052                                 # Jerry's neck is behind his model's middle, George's is on it


def _is_hair(s: fp.Soup) -> np.ndarray:
    c = s.srgb.mean(1)
    plain = np.array([str(m) == PLAIN for m in s.mat])
    return plain & (c.mean(1) < 110) & (c[:, 0] > c[:, 1] * 1.25)


def bald(head: fp.Soup) -> tuple[fp.Soup, dict]:
    """Jerry's hair as George's scalp: in to the skull, skin on top, the fringe at the sides and back."""
    hair = _is_hair(head)
    skin_col = head.srgb[~hair & np.array([str(m) == PLAIN for m in head.mat])]
    flat = skin_col.reshape(-1, 3)
    base = flat[flat.mean(1) >= np.median(flat.mean(1))].mean(0)       # the lit skin of the forehead, not the neck's shadow
    other = {fp._key(v) for t in head.pos[~hair] for v in t}
    moved = set()
    for k in np.flatnonzero(hair):
        for c in range(3):
            key = fp._key(head.pos[k, c])
            if key in other:
                continue                                    # the hairline: shared with the face
            d = head.pos[k, c] - SKULL
            d = d / max(float(np.linalg.norm(d)), 1e-9)
            r = np.array([DOME[0], DOME[1] if d[1] > 0 else DOME[2], DOME[3] if d[2] > 0 else DOME[4]])
            head.pos[k, c] = SKULL + d / np.sqrt(((d / r) ** 2).sum())      # onto the skull: no curls left
            moved.add(key)
    cen = head.pos.mean(1)
    fringe = hair & (cen[:, 1] < FRINGE_TOP) & (cen[:, 2] < FRINGE_FRONT)
    scalp = hair & ~fringe
    # the scalp: plain skin, lighter towards the top, no trace of the hair's quilting
    p = head.pos[scalp]
    shade = np.clip(1.0 + (p[..., 1] - 1.70) * .30, .96, 1.05) * np.clip(1.0 + p[..., 2] * .25, .92, 1.04)      # lighter on top and in front
    head.col[scalp] = jf.linear(np.clip(base * shade[..., None], 0, 255))
    q = head.pos[fringe]
    lit = np.clip(.35 + (q[..., 1] - 1.42) * 2.4, 0, 1)
    head.col[fringe] = jf.linear(np.asarray(FRINGE_DARK, float) + (np.asarray(FRINGE_LIGHT, float) - FRINGE_DARK) * lit[..., None])
    return head, {"hair_vertices_pulled_in": len(moved), "scalp_triangles": int(scalp.sum()), "fringe_triangles": int(fringe.sum())}


def _face_z(head: fp.Soup) -> callable:
    """How far forward the face is at the eyes' height, by x: from the eye polygons."""
    eyes = head.pos[np.array([str(m) == "eye" for m in head.mat])].reshape(-1, 3)
    x, z = np.abs(eyes[:, 0]), eyes[:, 2]
    order = np.argsort(x)
    xs, zs = x[order], np.maximum.accumulate(z[order][::-1])[::-1]     # the front-most at or beyond each x
    return lambda at: float(np.interp(abs(at), xs, zs))


def glasses(head: fp.Soup) -> fp.Soup:
    """Wire rims in front of the eye polygons, a bridge, arms to the ears. No lenses."""
    face_z = _face_z(head)
    tris = []
    for sign in (1, -1):
        cx, cy = LENS[0] * sign, LENS[1]
        ring = []
        for k in range(RIM_SIDES):
            a = 2 * np.pi * k / RIM_SIDES
            pts = []
            for r in (LENS_R - RIM_W / 2, LENS_R + RIM_W / 2):
                x, y = cx + r * np.cos(a), cy + r * np.sin(a)
                pts.append(np.array([x, y, face_z(x) + RIM_OFF]))
            ring.append(pts)
        for k in range(RIM_SIDES):
            (i0, o0), (i1, o1) = ring[k], ring[(k + 1) % RIM_SIDES]
            tris += [(i0, o0, o1), (i0, o1, i1)]
        x = cx + sign * LENS_R
        front = np.array([x, cy + RIM_W / 2, face_z(x) + RIM_OFF])
        ear = np.array([.205 * sign, cy + .01, -.03])
        tris += [(front, front - [0, RIM_W, 0], ear), (front - [0, RIM_W, 0], ear - [0, RIM_W, 0], ear)]
    x = LENS[0] - LENS_R
    z = face_z(x) + RIM_OFF
    top, low = LENS[1] + RIM_W, LENS[1]
    tris += [(np.array([-x, top, z]), np.array([x, top, z]), np.array([x, low, z])),
             (np.array([-x, top, z]), np.array([x, low, z]), np.array([-x, low, z]))]
    pos = np.array(tris)
    cols = np.empty_like(pos)
    cols[:] = RIM
    cols *= np.where(pos[..., 1:2] > LENS[1], 1.15, .85)
    out = jf.facets(tris, cols, SKULL)
    out.mat[:] = PLAIN
    return out


def build(container: Path, out: Path, source: Path | None = None) -> dict:
    g = fp.Glb(container)
    jerry = fp.Glb(source or FIELD / f"{SOURCE}.glb")
    head = jerry.soup(PART)
    report = {"recipe": "mod/graphics/source/models/george_field_head.py", "head_from": f"mod/models/field/{SOURCE}.glb",
              "head_from_sha256": jerry.sha, "container_sha256": g.sha, "triangles_before": len(g.soup(PART))}
    head, r = bald(head)
    report.update(r)
    rims = glasses(head)
    head = fp.Soup.join([head, rims])
    # onto George's shoulders: the underside of the head as far into his chest as Jerry's is into Jerry's
    chest_top = float(g.soup("part02").pos[..., 1].max())
    lift = chest_top - SEAT - float(head.pos[..., 1].min())
    head.pos = head.pos + [0.0, lift, FORWARD]
    report.update({"glasses_triangles": len(rims), "moved": [0.0, round(lift, 4), FORWARD], "triangles": len(head),
                   "vertices": fp.vertices(head)})
    if report["vertices"] > fp.LIMIT:
        raise ValueError(f"the head has {report['vertices']} vertices; a field part holds {fp.LIMIT}")
    g.set_soup(PART, head, plain=(PLAIN,))
    extras = g.doc.setdefault("extras", {})
    # the face pass's record now describes this head: Jerry's passed head under George's sheet
    # (face_pass.py refuses a model that has one, and the faces check reads the sheet from it)
    extras["fs7_face_pass"] = {"recipe": "mod/graphics/source/models/george_field_head.py", "part": PART, "sheet": "george",
                               "passed_head_from": f"mod/models/field/{SOURCE}.glb", "vertices": report["vertices"],
                               "triangles_after": report["triangles"]}
    extras["fs7_george_field_head"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="the result (default: over the installed model)")
    ap.add_argument("--source", type=Path, help="Jerry's field model to take the head from (default: the installed one)")
    a = ap.parse_args()
    src = FIELD / f"{MODEL}.glb"
    print(json.dumps(build(src, a.out or src, a.source)))


if __name__ == "__main__":
    main()

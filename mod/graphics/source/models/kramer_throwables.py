"""Kramer's weapons: whatever is to hand (T236).

    uv run python mod/graphics/source/models/kramer_throwables.py            # YUFI's sixteen weapon slots in place

Mikola, 2026-11-11: "also fix kramers weapons. they dont have to be books, he can just throw
random bullshit". The books (kramer_books.py, T156) were four designs in four tiers: an open
book a third of a metre across held in front of his belly, a red square in every pose.

Each of the sixteen slots (Yuffie's shuriken slots: the equipped weapon picks one) is now a
different thing a man might grab and throw: a mug, a banana, a baseball, a loafer, a melon, a
frying pan, a box of mints, a wrench, a sausage, a telephone handset, a cereal box, a bucket,
cigars, a paperback, a bowling pin, a plunger. Small solids of 12 to 60 triangles, light baked
in per corner as FF7 bakes it.

Where they sit (T246; Mikola: "can you check the artachment bones for kramers weapons"). A
battle weapon is posed by its own clip, about its own origin: FF7 keeps that origin, the pivot,
at one place in the hand (bone19, 12 mm, 0, 77 mm in its frame: PALM) in every clip and turns
the shuriken about it by up to 74 degrees, about the weapon's x. So a thing is built ON the
pivot: held there (a handle or its near end passes through the fist), its length out along the
weapon's +z (the way out of the fist), its flat faces square to x (it turns in its own plane,
as the shuriken does). The first sixteen were built 11 cm to one side of the pivot (where the
book's spine had been) and swung round the hand as the weapon turned. `seat` then rewrites the
weapon track of the clips this file carries so the pivot is at PALM in each key (the clips
authored for the book had it at the wrist; the moving stance let the hand slide under it).

The weapons' names in the game's text are not changed here.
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

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL = "YUFI"
PLAIN = jf.PLAIN
HAND = "bone19"                                 # the hand FF7's clips keep the weapon in
PALM = np.array([0.012, 0.0, 0.077])            # where FF7's clips keep the weapon's pivot, in that hand's frame (metres)
REACH = 0.5                                     # a key with the weapon further than this from the hand is not a held one
LIGHT = np.array([0.5, 0.8, 0.3]) / np.linalg.norm([0.5, 0.8, 0.3])
AXIS = np.array([0.0, 0.0, 1.0])                # a thing's length: out of the fist, the weapon's +z


def _frame(axis):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    u = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < .9 else [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    return a, u, np.cross(a, u)


def at(along: float, across: float = 0.0, thick: float = 0.0, axis=AXIS) -> np.ndarray:
    """A place in a thing's own frame (along its axis, across, through) as a point."""
    a, u, v = _frame(axis)
    return a * along + u * across + v * thick


def lathe(profile, sides: int = 6, axis=AXIS, at=(0, 0, 0)) -> tuple[list, list]:
    """A solid of revolution about `axis`: `profile` is (distance along the axis, radius, colour) from one end to
    the other; ends closed with fans."""
    a, u, v = _frame(axis)
    rings = []
    for h, r, col in profile:
        rings.append([(np.asarray(at, float) + a * h + (u * np.cos(2 * np.pi * k / sides) + v * np.sin(2 * np.pi * k / sides)) * r, col)
                      for k in range(sides)])
    tris, cols = [], []
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(sides):
            n = (k + 1) % sides
            for t in ((r0[k], r0[n], r1[n]), (r0[k], r1[n], r1[k])):
                tris.append([p for p, _ in t])
                cols.append([c for _, c in t])
    for ring, h in ((rings[0], profile[0][0]), (rings[-1], profile[-1][0])):
        centre = np.asarray(at, float) + a * h
        for k in range(sides):
            n = (k + 1) % sides
            tris.append([ring[k][0], ring[n][0], centre])
            cols.append([ring[k][1], ring[n][1], ring[k][1]])
    return tris, cols


def box(size, col, at=(0, 0, 0), axis=AXIS, faces: dict | None = None) -> tuple[list, list]:
    """A box `size` (along the axis, across, thick) centred at `at`; `faces`: other colours for 'front', 'back',
    'ends', 'sides'."""
    a, u, v = _frame(axis)
    hx, hy, hz = (s / 2 for s in size)
    c = np.asarray(at, float)
    corner = lambda i, j, k: c + a * hx * i + u * hy * j + v * hz * k  # noqa: E731
    quads = {"front": [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], "back": [(-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)],
             "ends": [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], "ends2": [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)],
             "sides": [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)], "sides2": [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]}
    tris, cols = [], []
    for name, q in quads.items():
        colour = (faces or {}).get(name.rstrip("2"), col)
        p = [corner(*ijk) for ijk in q]
        for t in ((0, 1, 2), (0, 2, 3)):
            tris.append([p[i] for i in t])
            cols.append([colour] * 3)
    return tris, cols


def solid(parts, out: float = 0.0) -> fp.Soup:
    """Parts ((triangles, colours) lists) as one soup, facing out, light baked in per corner. The parts are
    drawn about the thing's own middle; `out` is how far along +z that middle sits from the weapon's pivot."""
    tris = [t for part in parts for t in part[0]]
    cols = [c for part in parts for c in part[1]]
    pos = np.array(tris, float)
    col = np.array(cols, float)
    centre = pos.reshape(-1, 3).mean(0)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    flip = (nrm * (pos.mean(1) - centre)).sum(1) < 0
    pos[flip], col[flip] = pos[flip][:, [0, 2, 1]], col[flip][:, [0, 2, 1]]
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-9)
    d = pos - centre
    d = d / np.linalg.norm(d, axis=2, keepdims=True).clip(1e-9)
    lit = np.clip(.62 + .28 * (nrm @ LIGHT)[:, None] + .18 * (d @ LIGHT), .4, 1.1)
    col = np.clip(col * lit[..., None], 0, 255)
    pos = pos + AXIS * out
    return fp.Soup(pos, np.repeat(nrm[:, None], 3, 1), jf.linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


WHITE, CREAM, STEEL, DARK = (206, 204, 196), (200, 186, 150), (120, 124, 132), (30, 30, 34)
WOOD, BROWN, RED, GREEN, BLUE, YELLOW = (136, 96, 56), (84, 50, 30), (150, 36, 30), (40, 110, 60), (44, 70, 150), (204, 172, 48)
FLAT = (1.0, 0.0, 0.0)                          # the axis of a disc that lies in the weapon's plane (the shuriken's own normal)


def things() -> dict[str, fp.Soup]:
    """The sixteen, by slot. Each is drawn about its own middle with its length along +z and its flat faces
    square to x, then set `out` along +z so the pivot is where the hand has it: inside the near end of a
    bulky thing (a few centimetres of it sunk in the fist), on the handle of a long one."""
    out = {}
    out["mug"] = solid([lathe([(-.045, .042, WHITE), (.045, .046, WHITE)], 6), box((.05, .03, .014), WHITE, at(0, .058))], .075)
    out["banana"] = solid([box((.075, .032, .032), YELLOW, (0, .012, -.062), (0, -.35, 1)), box((.08, .034, .034), YELLOW),
                           box((.075, .032, .032), YELLOW, (0, .012, .062), (0, .35, 1)), box((.02, .018, .018), BROWN, (0, .03, .105), (0, .6, 1))],
                          .075)
    out["baseball"] = solid([lathe([(-.042, .018, WHITE), (-.024, .038, WHITE), (0, .044, RED), (.024, .038, WHITE), (.042, .018, WHITE)], 6)], .09)
    out["loafer"] = solid([box((.22, .075, .05), BROWN, at(0, 0, -.012), faces={"back": DARK}), box((.09, .07, .05), BROWN, at(-.062, 0, .03))], .085)
    melon = (176, 152, 96)
    out["melon"] = solid([lathe([(-.085, .035, melon), (-.05, .075, GREEN), (0, .09, melon), (.05, .075, GREEN), (.085, .035, melon)], 8)], .115)
    out["frying pan"] = solid([lathe([(-.012, .105, DARK), (.012, .11, STEEL)], 8, FLAT, at(.19)), box((.17, .026, .018), DARK)], .055)
    out["mints"] = solid([box((.15, .085, .028), WHITE, faces={"front": GREEN, "back": GREEN})], .06)
    out["wrench"] = solid([box((.2, .026, .014), STEEL), box((.05, .06, .016), STEEL, at(.115)), box((.04, .05, .016), STEEL, at(-.11))], .085)
    out["sausage"] = solid([lathe([(-.15, .012, BROWN), (-.13, .03, RED), (.13, .03, RED), (.15, .012, BROWN)], 6)], .12)
    out["handset"] = solid([box((.2, .03, .028), DARK), box((.05, .05, .04), DARK, at(.09, 0, .022)), box((.05, .05, .04), DARK, at(-.09, 0, .022))], .075)
    out["cereal"] = solid([box((.22, .16, .055), BLUE, faces={"front": YELLOW, "ends": CREAM})], .09)
    out["bucket"] = solid([lathe([(-.07, .062, RED), (-.02, .072, WHITE), (.03, .082, RED), (.075, .09, WHITE)], 8)], .1)
    out["cigars"] = solid([lathe([(-.085, .014, BROWN), (-.01, .016, BROWN), (.0, .017, YELLOW), (.085, .013, BROWN)], 5, at=at(0, k * .034)) for k in (-1, 0, 1)],
                          .06)
    out["paperback"] = solid([box((.19, .13, .034), (110, 30, 40), faces={"ends": CREAM, "sides": CREAM})], .08)
    # held by the neck, the fat end out: the pin is drawn head first
    out["bowling pin"] = solid([lathe([(-.15, .018, WHITE), (-.12, .032, WHITE), (-.08, .02, WHITE), (-.05, .022, RED), (.02, .05, WHITE),
                                       (.09, .055, WHITE), (.15, .03, WHITE)], 6)], .08)
    out["plunger"] = solid([lathe([(-.19, .012, WOOD), (.07, .012, WOOD)], 5), lathe([(.07, .03, RED), (.11, .07, RED), (.15, .085, (110, 26, 22))], 8)], .13)
    return out


def _matrix(t, q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = t
    return m


def seat(g: fp.Glb) -> dict:
    """In every clip the file carries, key the weapon's place so its pivot is at PALM in the hand's frame, as FF7's
    clips have it. Its turning is left as keyed, and so are the keys where it is not in the hand (REACH). Returns, per clip changed, how far the pivot was from PALM (metres)."""
    d = g.doc
    nodes = d["nodes"]
    index = {n.get("name"): i for i, n in enumerate(nodes)}
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    chain = [index[HAND]]
    while chain[-1] in parent:
        chain.append(parent[chain[-1]])
    weapons = {i for name, i in index.items() if name and name.startswith("weapon") and not name.endswith("_mesh")}
    used: dict[int, int] = {}
    for a in d.get("animations", []):
        for smp in a["samplers"]:
            used[smp["output"]] = used.get(smp["output"], 0) + 1
    moved = {}
    for a in d.get("animations", []):
        keys = {(c["target"]["node"], c["target"]["path"]): a["samplers"][c["sampler"]]["output"] for c in a["channels"]}
        for w in sorted(weapons):
            if (w, "translation") not in keys:
                continue
            acc = keys[(w, "translation")]
            old = g._acc(acc).astype(float)
            tracks = {k: g._acc(v).astype(float) for k, v in keys.items() if k[0] in chain}
            new = np.empty_like(old)
            for f in range(len(old)):
                m = np.eye(4)
                for n in chain:                                     # the hand, then up to the root
                    t = tracks[(n, "translation")] if (n, "translation") in tracks else None
                    q = tracks[(n, "rotation")] if (n, "rotation") in tracks else None
                    m = _matrix(t[min(f, len(t) - 1)] if t is not None else nodes[n].get("translation", [0, 0, 0]),
                                q[min(f, len(q) - 1)] if q is not None else nodes[n].get("rotation", [0, 0, 0, 1])) @ m
                new[f] = m[:3, :3] @ PALM + m[:3, 3]
            away = np.linalg.norm(new - old, axis=1) > REACH       # thrown, or put out of sight: FF7's keys stand
            new[away] = old[away]
            off = float(np.linalg.norm(new - old, axis=1).max())
            if off < 5e-4:
                continue
            if used[acc] > 1:                                       # keys shared with another clip: this clip gets its own
                smp = next(a["samplers"][c["sampler"]] for c in a["channels"] if c["target"]["node"] == w and c["target"]["path"] == "translation")
                used[acc] -= 1
                smp["output"] = g._new(new, "VEC3", 5126, target=None)
            else:
                acs = d["accessors"][acc]
                bv = d["bufferViews"][acs["bufferView"]]
                o = bv.get("byteOffset", 0) + acs.get("byteOffset", 0)
                g.bin[o:o + new.size * 4] = new.astype("<f4").tobytes()
                for key, v in (("min", new.min(0)), ("max", new.max(0))):
                    if key in acs:
                        acs[key] = [float(x) for x in v]
            moved[a.get("name")] = round(off, 3)
    return moved


def install(src: Path, out: Path) -> dict:
    g = fp.Glb(src)
    made = things()
    slots = []
    for slot, (name, s) in enumerate(made.items()):
        g.set_soup(f"weapon{slot:02d}_mesh", s, plain=(PLAIN,))
        slots.append({"slot": slot, "thing": name, "triangles": len(s)})
    extras = g.doc.setdefault("extras", {})
    extras.pop("fs7_kramer_books", None)
    seated = seat(g)
    extras["fs7_kramer_throwables"] = {"recipe": "mod/graphics/source/models/kramer_throwables.py", "slots": slots,
                                       "hand": HAND, "palm": [float(v) for v in PALM]}
    g.save(out)
    print(f"weapon track seated in {len(seated)} clips: {seated}", file=sys.stderr)
    return extras["fs7_kramer_throwables"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="the result (default: over the installed model)")
    a = ap.parse_args()
    src = BATTLE / MODEL / f"{MODEL}.glb"
    print(json.dumps(install(src, a.out or src)))


if __name__ == "__main__":
    main()

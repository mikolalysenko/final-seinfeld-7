"""Elaine's Nibelheim flashback field models, rebuilt next to the main model (T220).

    uv run python mod/graphics/source/models/elaine_nibel.py                 # all 25, in place
    uv run python mod/graphics/source/models/elaine_nibel.py MTNVL2-04 --out DIR

Mikola: "some of the elaine models still look terrible. the current field model
is fine but the nibel stuff sucks." The 25 map models that replace FF7's young
Tifa (the Mt. Nibel guide, the guide with the letter opener, the girl) were a
block head under a pile of cubes on a box body. They are now the same Elaine as
`mod/models/field/TIFA.glb`, younger:

* **the head is the main model's head**: `TIFA.glb`'s part03 as the T217 face
  pass left it (the only head Mikola approved; eye panels over band and
  forehead, a mouth panel, nothing painted or sculpted), scaled about the head
  joint and set on the target's. The eyes, brows and lips are the engine's
  (FIELD.TDB face 3, `faces/elaine.png`), exactly as on the main model. The
  girl loses the hoops and gets the ribbon of her concept sheet;
* **the body is built the way the main model's is** (`elaine_full_character`:
  a six-sided tailored shell, lofted limbs, a closed skirt half on each thigh,
  prints cut into the cloth instead of floating on it), in the outfit of
  CA-12-elaine-young / CA-12-elaine-child: denim jacket open over a yellow
  daisy sundress, sleeves rolled to the elbow, bare legs, white sneakers, the
  brown bag on its strap.

One recipe, three looks (`LOOKS`), 25 files (`FAMILIES`). Everything is
authored once on the main model's rest skeleton, which the guide's 17 files
share joint for joint; the girl's eight are that skeleton at 0.82, so her parts
are scaled about their joints onto it. Each file keeps its own starter:
skeleton, clips and face binding are the map's.

The last step decides the PS1 quads (`engine_quads`): the engine culls a quad
by its first three corners, and the importer's own pairing put slivers and
folded pairs there, which showed in the emulator as holes in the forehead and
notches in the hair and skirt. `small_first` reads the result back through the
importer; the script stops if a quad of that kind is left.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fs7 import intake, templates  # noqa: E402
from fs7.fieldmodel.scene import FACE_FLAG  # noqa: E402

from face_pass import LIMIT, Glb, Soup, vertices  # noqa: E402

FIELD = ROOT / "mod" / "models" / "field"
MASTER = FIELD / "TIFA.glb"
RECIPE = "mod/graphics/source/models/elaine_nibel.py"
HEAD, PONYTAIL = 3, 5                 # the head part; the bone FF7 hangs young Tifa's hair on (kept empty)
ARMS = ((8, 10, 11, 1), (14, 15, 16, -1))            # upper arm, forearm, hand, side (+x is her left)
LEGS = ((18, 19, 20, 1), (22, 23, 24, -1))           # thigh, shin, foot, side

FAMILIES = {
    "guide": ("MTNVL2-04 BLACKBG4-04 BLACKBG4-12 BLACKBG4-13 MTNVL3-04 MTNVL4-04 MTNVL5-04 MTNVL6B-04 "
              "NIVGATE2-07 NIVL-02 NVDUN2-04 NVDUN3-04 NVDUN31-04 NVMKIN1-04 NVMKIN21-04 NVMKIN22-04").split(),
    "sword": ["NVMKIN21-05"],
    "kid": "MTNVL2-08 MTNVL3-08 NIVL_E1-03 NIVL_E2-03 NIV_TI3-03 NIV_TI4-04 WHITEBG1-04 WHITEBG3-04".split(),
}
ASSET = {"guide": "elaine/field/TIFA-GUIDE", "sword": "elaine/field/TIFA-GUIDE-SWORD", "kid": "elaine/field/TIFA-KID"}

SKIN = np.array([228., 174., 136.])                  # the main head's face skin, before its shading
GOLD = np.array([196., 148., 68.])                   # its hoops
HAIR = np.array([56., 31., 21.])
BAG, STRAP, CLASP = np.array([116., 70., 44.]), np.array([88., 52., 32.]), np.array([196., 150., 72.])
BRASS, STEEL = np.array([176., 128., 63.]), np.array([180., 180., 171.])

GUIDE = dict(
    concept="CA-12-elaine-young", head=0.95, body=1.0, girth=1.0, hoops=True, bow=False, opener=False,
    denim=(72., 97., 136.), placket=(98., 125., 162.), cuff=(118., 145., 178.),
    dress=(238., 202., 112.), daisy=(250., 243., 224.), eye_of_daisy=(236., 190., 96.),
    shoe=(236., 232., 224.), sole=(188., 184., 178.), sock=None,
    hem=0.405, flare=(0.262, 0.192), sole_depth=0.105, strap="shoulder",
)
LOOKS = {
    "guide": GUIDE,
    "sword": dict(GUIDE, opener=True),                 # the same guide, the letter opener in her right hand
    "kid": dict(GUIDE, concept="CA-12-elaine-child", head=0.90, body=0.82, girth=1.07, hoops=False, bow=True,
                denim=(100., 131., 170.), placket=(126., 154., 188.), cuff=(146., 171., 199.),
                dress=(243., 198., 88.), sock=(240., 236., 228.),
                hem=0.43, flare=(0.285, 0.208), sole_depth=0.128, strap="cross"),
}


def family_of(name: str) -> str:
    for fam, names in FAMILIES.items():
        if name.upper() in names:
            return fam
    raise KeyError(f"{name}: not one of Elaine's Nibelheim models")


# -- triangles ----------------------------------------------------------------------------------------

def part(bone: int, tris, colour) -> intake.Part:
    """A vertex-coloured part from (T, 3, 3) corners; degenerate triangles dropped."""
    pos = np.asarray(tris, float).reshape(-1, 3, 3)
    pos = pos[np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1) > 1e-10]
    col = np.broadcast_to(np.asarray(colour, float), pos.shape).copy()
    return intake.Part(bone, pos, col, None, "vertex colour")


def join(bone: int, ps: list[intake.Part]) -> intake.Part:
    return intake.Part(bone, np.concatenate([p.pos for p in ps]), np.concatenate([p.col for p in ps]), None,
                       "vertex colour")


def outward(p: intake.Part, centre=None, axis=None) -> intake.Part:
    """Wind every triangle away from `centre` (or from the line through it along `axis`)."""
    c = p.pos.mean(1) - (p.pos.reshape(-1, 3).mean(0) if centre is None else np.asarray(centre, float))
    if axis is not None:
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        c = c - (c @ a)[:, None] * a
    n = np.cross(p.pos[:, 1] - p.pos[:, 0], p.pos[:, 2] - p.pos[:, 0])
    flip = np.einsum("ij,ij->i", n, c) < 0
    p.pos[flip] = p.pos[flip][:, [0, 2, 1]]
    p.col[flip] = p.col[flip][:, [0, 2, 1]]
    return p


def rings(bone: int, loops, colour, caps=(True, True)) -> intake.Part:
    """A closed tube through loops of n points each, wound outward; fan caps on the ends asked for."""
    loops = [np.asarray(r, float) for r in loops]
    n = len(loops[0])
    tris = []
    for a, b in zip(loops, loops[1:]):
        for i in range(n):
            j = (i + 1) % n
            tris += [[a[i], a[j], b[j]], [a[i], b[j], b[i]]]
    for end, on in ((0, caps[0]), (-1, caps[1])):
        if on:
            tris += [[loops[end][0], loops[end][i], loops[end][i + 1]] for i in range(1, n - 1)]
    p = part(bone, tris, colour)
    if len(p.pos) != len(tris):
        raise ValueError("a ring has coincident points")
    side = len(loops) - 1
    body = np.arange(len(p.pos)) < 2 * n * side
    axis = np.repeat([(a.mean(0) + b.mean(0)) / 2 for a, b in zip(loops, loops[1:])], 2 * n, axis=0)
    nrm = np.cross(p.pos[body, 1] - p.pos[body, 0], p.pos[body, 2] - p.pos[body, 0])
    if np.einsum("ij,ij->", nrm, p.pos[body].mean(1) - axis) < 0:
        p.pos[body] = p.pos[body][:, [0, 2, 1]]
    # each cap faces away from the tube's other end
    at = 2 * n * side
    for end, on in ((0, caps[0]), (-1, caps[1])):
        if not on:
            continue
        sel = np.arange(at, at + n - 2)
        away = loops[end].mean(0) - loops[-1 if end == 0 else 0].mean(0)
        nrm = np.cross(p.pos[sel, 1] - p.pos[sel, 0], p.pos[sel, 2] - p.pos[sel, 0])
        bad = sel[nrm @ away < 0]
        p.pos[bad] = p.pos[bad][:, [0, 2, 1]]
        at += n - 2
    return p


def tube(bone: int, centres, radii, colour, n=6, axes=None, caps=(True, True)) -> intake.Part:
    """`rings` round a centre line: elliptical sections (rx, rz) across it."""
    cs = np.asarray(centres, float)
    if axes is None:
        d = cs[-1] - cs[0]
        d /= np.linalg.norm(d)
        u = np.cross(d, [0, 0, 1.])
        if np.linalg.norm(u) < .01:
            u = np.cross(d, [0, 1., 0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
    else:
        u, v = (np.asarray(a, float) for a in axes)
    ang = np.arange(n) * 2 * np.pi / n
    return rings(bone, [c + np.cos(ang)[:, None] * rx * u + np.sin(ang)[:, None] * rz * v
                        for c, (rx, rz) in zip(cs, radii)], colour, caps)


def _clip(poly, point, normal) -> tuple[list, list]:
    """A convex polygon of rows (x, y, z, r, g, b) split by a plane: (inside, outside); inside is
    n.(p - point) <= 0."""
    d = [float((v[:3] - point) @ normal) for v in poly]
    inside, outside = [], []
    for i, v in enumerate(poly):
        w, dv, dw = poly[(i + 1) % len(poly)], d[i], d[(i + 1) % len(poly)]
        if dv <= 1e-9:
            inside.append(v)
        if dv >= -1e-9:
            outside.append(v)
        if (dv < -1e-9 and dw > 1e-9) or (dv > 1e-9 and dw < -1e-9):
            # cut from the lower endpoint, so both polygons on an edge get the same point
            a, b, da, db = (v, w, dv, dw) if tuple(v[:3]) < tuple(w[:3]) else (w, v, dw, dv)
            x = a + (b - a) * (da / (da - db))
            inside.append(x)
            outside.append(x)
    return (inside if len(inside) >= 3 else []), (outside if len(outside) >= 3 else [])


def cut_polys(polys: list, planes, colour, where=None) -> tuple[list, int]:
    """Paint the region inside every plane (point, normal; inside is behind the normal) into a
    surface of convex polygons (rows x, y, z, r, g, b): the polygons are split along the planes,
    nothing is laid on top. `where` (one bool per polygon) limits it. Returns the new polygons
    and how many were painted. Cutting whole cells before they become triangles keeps the count
    down: a strap across a quad is three quads, across its two triangles it is ten triangles."""
    colour = np.asarray(colour, float)
    planes = [(np.asarray(a, float), np.asarray(n, float) / np.linalg.norm(n)) for a, n in planes]
    out, painted = [], 0
    for i, poly in enumerate(polys):
        poly = np.asarray(poly, float)
        d = np.array([[(v[:3] - a) @ n for a, n in planes] for v in poly])
        if (where is not None and not where[i]) or (d > -1e-9).all(0).any():      # wholly outside one plane
            out.append(poly)
            continue
        inside = list(poly)
        for a, n in planes:
            inside, rest = _clip(inside, a, n)
            if rest:
                out.append(np.array(rest))
            if not inside:
                break
        if inside:
            inside = np.array(inside)
            inside[:, 3:] = colour
            out.append(inside)
            painted += 1
    return out, painted


def fan(bone: int, polys: list) -> intake.Part:
    """Convex polygons (rows x, y, z, r, g, b) as a part, each a fan from its first corner."""
    pos, col = [], []
    for poly in polys:
        for k in range(1, len(poly) - 1):
            t = np.array([poly[0], poly[k], poly[k + 1]])
            if np.linalg.norm(np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3])) > 1e-10:
                pos.append(t[:, :3])
                col.append(t[:, 3:])
    return intake.Part(bone, np.array(pos), np.array(col), None, "vertex colour")


def polys_of(p: intake.Part) -> list:
    return [np.c_[t, c] for t, c in zip(p.pos, p.col)]


def cut(p: intake.Part, planes, colour, where=None) -> int:
    """`cut_polys` on a part's triangles, in place."""
    polys, painted = cut_polys(polys_of(p), planes, colour, where)
    q = fan(p.bone, polys)
    p.pos, p.col = q.pos, q.col
    return painted


def band_planes(point, normal, half: float) -> list:
    """The two planes of a strap or stripe: `half` either side of the plane through `point`."""
    point, normal = np.asarray(point, float), np.asarray(normal, float) / np.linalg.norm(normal)
    return [(point + normal * half, normal), (point - normal * half, -normal)]


def inset(quad, loop, cloth, fill) -> list:
    """A cloth cell (4 corners) with a convex shape set into it: the ring of cloth between the
    cell and `loop` (points in the cell's plane, any order), then the shape as a fan round its
    centre: `fill` is (rim colour, centre colour). The cell's own edges keep their two
    endpoints, so its neighbours need no extra vertices. Returns polygons (x, y, z, r, g, b)."""
    q, inner = np.asarray(quad, float), np.asarray(loop, float)
    cloth, rim, heart = (np.asarray(k, float) for k in (cloth, *fill))
    c = inner.mean(0)
    nrm = np.cross(q[1] - q[0], q[3] - q[0])
    nrm /= np.linalg.norm(nrm)
    u = q[1] - q[0]
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)

    def by_angle(pts):
        a = np.arctan2((pts - c) @ v, (pts - c) @ u) % (2 * np.pi)
        o = np.argsort(a)
        return pts[o], a[o]

    q, qa = by_angle(q)
    inner, ia = by_angle(inner)
    m, n = len(q), len(inner)
    start = int(np.searchsorted(ia, qa[0])) % n
    inner, ia = np.roll(inner, -start, axis=0), np.roll(ia, -start)
    ia = np.where(ia < qa[0], ia + 2 * np.pi, ia)
    qa2, ia2 = np.r_[qa, qa[0] + 2 * np.pi], np.r_[ia, ia[0] + 2 * np.pi]
    polys = []
    i = j = 0
    while i < m or j < n:                 # walk both loops by angle, advancing whichever comes first
        if j == n or (i < m and qa2[i + 1] <= ia2[j + 1]):
            t = [q[i], q[(i + 1) % m], inner[j % n]]
            i += 1
        else:
            t = [q[i % m], inner[(j + 1) % n], inner[j]]
            j += 1
        polys.append(np.c_[np.array(t), np.tile(cloth, (3, 1))])
    for k in range(n):
        polys.append(np.c_[np.array([c, inner[k], inner[(k + 1) % n]]), np.array([heart, rim, rim])])
    for k, poly in enumerate(polys):      # all facing the way the cell does
        if np.cross(poly[1, :3] - poly[0, :3], poly[2, :3] - poly[0, :3]) @ nrm < 0:
            polys[k] = poly[[0, 2, 1]]
    return polys


def daisy(quad, size: float, petals: int = 6) -> np.ndarray:
    """A regular loop of `petals` points in the middle of a cell, `size` across its radius."""
    q = np.asarray(quad, float)
    c = q.mean(0)
    u = q[1] + q[2] - q[0] - q[3]
    u /= np.linalg.norm(u)
    nrm = np.cross(q[1] - q[0], q[3] - q[0])
    v = np.cross(nrm / np.linalg.norm(nrm), u)
    ang = (np.arange(petals) + .5) * 2 * np.pi / petals
    return c + size * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)


# -- the outfit, on the main model's rest skeleton --------------------------------------------------

def jacket(look: dict, g: float) -> intake.Part:
    """The denim jacket: `elaine_full_character.tailor`'s six-sided shell (flat front and back, the
    front in five strips), open over the dress, cropped at the waist, with a hem band, two chest
    pocket flaps and the bag's strap cut into the cloth."""
    denim, placket, dress = (np.array(look[k]) for k in ("denim", "placket", "dress"))
    rows = [(.805, .178 * g, .131 * g, .050), (.838, .179 * g, .131 * g, .049), (1.030, .186 * g, .132 * g, .040),
            (1.105, .193 * g, .118 * g, .050), (1.159, .078 * g, .066 * g, .044)]
    loops, fronts = [], []
    for y, rx, rz, opening in rows:
        w, z = rx * .64, rz * .87
        inner = min(opening, w * .90)
        outer = min(inner + .030, w * .98)
        fronts.append(np.array([[x, y, z] for x in (-w, -outer, -inner, inner, outer, w)]))
        loops.append(np.array([[rx, y, 0], [w, y, z], [-w, y, z], [-rx, y, 0], [-w, y, -z], [w, y, -z]]))

    def quad(a, b, c, d, colour, centre):
        """Corners in order, wound away from the body's axis."""
        pts = np.array([a, b, c, d])
        out = pts.mean(0) - centre
        out[1] = 0
        if np.cross(pts[1] - pts[0], pts[3] - pts[0]) @ out < 0:
            pts = pts[::-1]
        return np.c_[pts, np.tile(colour, (4, 1))]

    cells, top = [], len(rows) - 2
    for r in range(len(rows) - 1):
        cloth = placket * .97 if r == 0 else denim                    # row 0 is the hem band
        mid = np.array([0, rows[r][0], 0])
        for cell in range(5):
            a, b = fronts[r][cell:cell + 2]
            c, d = fronts[r + 1][cell:cell + 2]
            # the strip down the middle is the dress, bare skin above its neckline
            colour = (SKIN if r == top else dress) if cell == 2 else placket if cell in (1, 3) else cloth
            q = quad(a, b, d, c, colour, mid - [0, 0, 1])
            if r == 1 and cell in (0, 4):                             # a pocket flap on each side of the chest
                x0, x1 = sorted((a[0], b[0]))
                flap = np.array([[x0 + .007, .962, a[2]], [x1 - .006, .962, a[2]], [x1 - .006, .998, a[2]],
                                 [x0 + .007, .998, a[2]]])
                cells += inset(q[:, :3], flap, colour, (placket * 1.05, placket * 1.05))
            else:
                cells.append(q)
        for edge in (0, 2, 3, 4, 5):
            nxt = (edge + 1) % 6
            cells.append(quad(loops[r][edge], loops[r][nxt], loops[r + 1][nxt], loops[r + 1][edge], cloth, mid))
    if look["strap"] == "shoulder":           # over her left shoulder, straight down to the bag
        cells, _ = cut_polys(cells, band_planes([.150, 1.0, 0], [1, .10, 0], .013), STRAP,
                             [c[:, 0].min() > .02 for c in cells])
    elif look["strap"] == "cross":            # from her right shoulder across the chest to her left hip
        cells, _ = cut_polys(cells, band_planes([.04, .935, 0], [.41, .34, 0], .013), STRAP)
    for r, colour, up in ((0, denim * .55, -1), (len(rows) - 1, SKIN, 1)):
        edge = np.concatenate([loops[r][:1], fronts[r][::-1], loops[r][3:]])
        centre = np.array([0, rows[r][0], 0])
        for a, b in zip(edge, np.roll(edge, -1, axis=0)):
            t = np.array([centre, a, b])
            if np.cross(t[1] - t[0], t[2] - t[0])[1] * up < 0:
                t = t[[0, 2, 1]]
            cells.append(np.c_[t, np.tile(colour, (3, 1))])
    p = fan(2, cells)
    # worn denim: darker down the sides and under the collar
    blue = p.col[..., 2] > p.col[..., 0] + 20
    side = np.clip(np.abs(p.pos[..., 0]) / rows[2][1], 0, 1)
    shade = 1 - .16 * side ** 2 - .10 * np.exp(-((p.pos[..., 1] - 1.15) / .03) ** 2)
    p.col[blue] *= shade[blue][:, None]
    return p


def satchel(look: dict) -> list[intake.Part]:
    """The brown bag at her left hip, where its strap comes down off the jacket; rigid with the pelvis."""
    yaw = np.deg2rad(32)
    ax = np.array([np.cos(yaw), 0, -np.sin(yaw)])           # along the bag, round the hip
    az = np.array([np.sin(yaw), 0, np.cos(yaw)])            # out of its face
    c = np.array([.205, .655, .088])
    w, h, t = .078, .072, .036
    loops = []
    for k, (dy, s) in enumerate(((-h, .86), (h * .1, 1.0), (h, .94))):
        loops.append(np.array([c + ax * sx * w * s + az * sz * t * (1 if k else .8) + [0, dy, 0]
                               for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    bag = rings(1, loops, BAG)
    y = bag.pos[..., 1]
    bag.col *= (1 - .22 * np.clip((c[1] - y) / h, 0, 1))[..., None]
    front = face_of(bag, az)
    bag.col[front & (bag.pos[..., 1].mean(1) > c[1] + h * .1)] *= 1.22                   # the flap
    cut(bag, [(c + ax * .015, ax), (c - ax * .015, -ax), ([0, c[1] + h * .1 - .032, 0], [0, -1, 0])], CLASP,
        front & (bag.pos[..., 1].mean(1) < c[1] + h * .1))
    return [bag]


def face_of(p: intake.Part, direction) -> np.ndarray:
    n = np.cross(p.pos[:, 1] - p.pos[:, 0], p.pos[:, 2] - p.pos[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n @ np.asarray(direction, float) > .7


def skirt(bone: int, sign: int, look: dict, g: float) -> intake.Part:
    """A closed half of the sundress skirt on a thigh (the main model's construction: the halves
    overlap behind the centre line and each has its own hidden seam and hem cap)."""
    dress, daisy_, eye = (np.array(look[k]) for k in ("dress", "daisy", "eye_of_daisy"))
    top, bottom = np.array([0, .73, 0]), np.array([0, look["hem"], .012])
    r0, r1 = np.array([.183, .137]) * g, np.array(look["flare"]) * g
    ang = np.linspace(-np.pi / 2 - .14, np.pi / 2 + .14, 7)
    loops = []
    for t in (0, .5, 1):
        c = top + (bottom - top) * t
        rx, rz = r0 * (1 - t) + r1 * t
        loops.append(np.array([c + [sign * np.cos(a) * rx, 0, np.sin(a) * rz] for a in ang]))
    axis_c = (top + bottom) / 2
    # daisies: staggered so the two halves do not mirror each other
    flowers = {1: {(1, 5), (0, 4), (1, 2), (0, 1)}, -1: {(0, 5), (1, 4), (0, 2), (1, 1)}}[sign]
    ps = []
    for row in range(2):
        for cell in range(len(ang) - 1):
            q = np.array([loops[row][cell], loops[row][cell + 1], loops[row + 1][cell + 1], loops[row + 1][cell]])
            if (row, cell) in flowers:
                size = .37 * min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]), np.linalg.norm(q[3] - q[0]))
                cellp = fan(bone, inset(q, daisy(q, size), dress, (daisy_, eye)))
            else:
                cellp = part(bone, [[q[0], q[1], q[2]], [q[0], q[2], q[3]]], dress)
            ps.append(outward(cellp, axis_c, [0, 1, 0]))
    cloth = join(bone, ps)
    d = cloth.pos - top
    pleat = .5 + .5 * np.cos(6 * np.arctan2(d[..., 2] / r1[1], d[..., 0] / r1[0]) + .3)
    hem = np.clip((top[1] - cloth.pos[..., 1]) / (top[1] - bottom[1]), 0, 1)
    plain = (np.abs(cloth.col - dress).max(-1) < 1)
    cloth.col[plain] *= (1 - .13 * pleat - .10 * hem ** 5)[plain][:, None]
    ps = [cloth]
    # the hidden inner seam, in short spans (a long one sorts in front of the cloth on the PS1)
    for row in range(2):
        q = np.array([loops[row][0], loops[row][-1], loops[row + 1][-1], loops[row + 1][0]])
        for i in range(2):
            a, b = i / 2, (i + 1) / 2
            cell = [q[0] * (1 - a) + q[1] * a, q[0] * (1 - b) + q[1] * b, q[3] * (1 - b) + q[2] * b,
                    q[3] * (1 - a) + q[2] * a]
            seam = part(bone, [[cell[0], cell[1], cell[2]], [cell[0], cell[2], cell[3]]], dress * .72)
            n = np.cross(seam.pos[:, 1] - seam.pos[:, 0], seam.pos[:, 2] - seam.pos[:, 0])
            flip = n[:, 0] * sign > 0
            seam.pos[flip] = seam.pos[flip][:, [0, 2, 1]]
            ps.append(seam)
    # the hem is closed dark from below; the top is cloth: it is her lap when she sits (the half lies with the thigh)
    for row, up, shade in ((0, 1, .93), (2, -1, .60)):
        centre = loops[row].mean(0)
        cap = part(bone, [[centre, loops[row][i], loops[row][(i + 1) % len(ang)]] for i in range(len(ang))],
                   dress * shade)
        flip = np.cross(cap.pos[:, 1] - cap.pos[:, 0], cap.pos[:, 2] - cap.pos[:, 0])[:, 1] * up < 0
        cap.pos[flip] = cap.pos[flip][:, [0, 2, 1]]
        ps.append(cap)
    return join(bone, ps)


def sneaker(bone: int, c: np.ndarray, look: dict, g: float) -> intake.Part:
    """A chunky white canvas shoe: a sole band, a low upper that rises to the heel, a sloped toe."""
    shoe, sole = np.array(look["shoe"]), np.array(look["sole"])
    out = np.array([[-.072, -.068], [-.090, .070], [-.066, .168], [.066, .168], [.090, .070], [.072, -.068]])
    out[:, 0] *= g
    depth = look["sole_depth"]
    ankle = np.array([[-.040, -.058], [-.047, -.004], [-.030, .046], [.030, .046], [.047, -.004], [.040, -.058]])
    loops = [np.array([c + [x, -depth, z] for x, z in out]),
             np.array([c + [x, -depth + .032, z] for x, z in out]),
             np.array([c + [x * .90, -depth + (.085 if z < 0 else .066), z * (.93 if z > .1 else 1)] for x, z in out]),
             np.array([c + [x * g, .026, z] for x, z in ankle])]
    p = rings(bone, loops, shoe)
    y = p.pos[..., 1].mean(1)
    band_ = y < c[1] - depth + .030
    p.col[band_] = sole
    p.col[y < c[1] - depth + .001] = sole * .74                     # the tread
    p.col[(p.pos[..., 2].min(1) > c[2] + .06) & ~band_] *= .95        # the toe cap
    return p


def opener(c: np.ndarray) -> list[intake.Part]:
    """Newman's letter opener in her right hand (CA-20): a brass leaf grip with a real opening,
    a brass collar and a long diamond-section blade along the hand's forward axis."""
    centre, n = c + [0, 0, -.05], 6
    ang = np.arange(n) * 2 * np.pi / n
    outer = np.array([centre + [np.cos(t) * .065, 0, np.sin(t) * .19] for t in ang])
    inner = np.array([centre + [np.cos(t) * .035, 0, np.sin(t) * .145] for t in ang])
    grip = []
    for i in range(n):
        j = (i + 1) % n
        for t in ([outer[i], outer[j], inner[j]], [outer[i], inner[j], inner[i]]):
            grip += [t, t[::-1]]                                           # both faces: it is a flat frame
    z0, z1 = c[2] + .18, c[2] + 1.83
    v = np.array([[c[0] - .08, c[1], z0], [c[0], c[1] + .055, z0], [c[0] + .08, c[1], z0], [c[0], c[1] - .055, z0],
                  [c[0], c[1], z1]])
    blade = part(16, [v[[0, 1, 4]], v[[1, 2, 4]], v[[2, 3, 4]], v[[3, 0, 4]], v[[0, 3, 2]], v[[0, 2, 1]]], STEEL)
    blade.col[blade.pos[..., 1] < c[1] - .01] *= .82
    collar = tube(16, [c + [0, -.03, .175], c + [0, .03, .175]], [(.075, .035), (.075, .035)], BRASS, 4,
                  ([1, 0, 0], [0, 0, 1]))
    return [part(16, grip, BRASS), outward(blade), collar]


def body(look: dict, J) -> list[intake.Part]:
    """Every part but the head, in the main model's rest pose (`J(bone)` is a joint there)."""
    g = look["girth"]
    denim, cuff, dress = (np.array(look[k]) for k in ("denim", "cuff", "dress"))
    parts: list[intake.Part] = []
    # the jacket rides the chest. The dress under it, from the hips to just inside the jacket's hem, and
    # the bag at the hip ride the pelvis, as FF7 splits the trunk at the chest joint (y 0.895): what
    # hangs below that joint on the chest bone swings out of the skirt when she bends. The dress stops
    # at the hem: yellow polygons up inside the jacket sort in front of it from three-quarter views
    parts.append(jacket(look, g))
    waist = tube(1, [[0, .61, 0], [0, .735, 0], [0, .812, 0]],
                 [(.205 * g, .148 * g), (.170 * g, .124 * g), (.152 * g, .110 * g)], dress, 6,
                 ([1, 0, 0], [0, 0, 1]))
    waist.col *= (1 - .16 * np.clip((waist.pos[..., 1] - .76) / .05, 0, 1))[..., None]       # under the jacket hem
    parts.append(waist)
    if look["strap"]:
        parts += satchel(look)
    for upper, fore, hand, sign in ARMS:
        a, b, c = J(upper), J(fore), J(hand)
        d = b - a
        sleeve = tube(upper, [a - d * .10, b + d * .03], [(.090 * g, .084 * g), (.077 * g, .072 * g)], denim, 6)
        t = (sleeve.pos - a) @ d / (d @ d)
        sleeve.col *= (1 - .14 * np.exp(-((t - .95) / .10) ** 2))[..., None]
        parts.append(sleeve)
        d = c - b
        parts.append(tube(fore, [b - d * .09, b + d * .20], [(.082 * g, .077 * g), (.080 * g, .075 * g)], cuff, 6,
                          caps=(False, True)))
        arm = tube(fore, [b + d * .10, c + d * .05], [(.057 * g, .053 * g), (.046 * g, .043 * g)], SKIN, 5,
                   caps=(False, True))
        parts.append(arm)
        d = d / np.linalg.norm(d)
        u = np.cross(d, [0, 0, 1.])
        u /= np.linalg.norm(u)
        parts.append(tube(hand, [c - d * .015, c + d * .085], [(.050 * g, .043 * g), (.044 * g, .036 * g)], SKIN, 5,
                          (u, np.cross(d, u))))
        if look["opener"] and sign < 0:
            parts += opener(c)
    for thigh, shin, foot, sign in LEGS:
        a, b, c = J(thigh), J(shin), J(foot)
        d = b - a
        parts.append(tube(thigh, [a - d * .07, b + d * .06], [(.072 * g, .072 * g), (.057 * g, .057 * g)], SKIN, 5))
        d = c - b
        cs, rs = [b - d * .08, b + d * .34, c + d * .05], [.056, .059, .044]
        if look["sock"]:
            cs.insert(2, b + d * .70)
            rs.insert(2, .050)
        calf = tube(shin, cs, [(r * g, r * g) for r in rs], SKIN, 5)
        if look["sock"]:
            calf.col[(calf.pos.mean(1) - b) @ d / (d @ d) > .70] = look["sock"]
        parts.append(calf)
        parts.append(skirt(thigh, sign, look, g))
        parts.append(sneaker(foot, c, look, g))
    return parts


# -- the head ---------------------------------------------------------------------------------------

def bow(surface: Soup, colour=(236., 224., 196.)) -> Soup:
    """The girl's ribbon: two closed loops from a knot set into the hair, up on her left."""
    centre, ray = np.array([0, 1.47, -.06]), np.array([.62, .66, .40])
    ray /= np.linalg.norm(ray)
    hit = 0.
    for t in surface.pos:                                    # where the ray leaves the hair
        e1, e2 = t[1] - t[0], t[2] - t[0]
        h = np.cross(ray, e2)
        det = e1 @ h
        if abs(det) < 1e-12:
            continue
        s = centre - t[0]
        u = (s @ h) / det
        q = np.cross(s, e1)
        v = (ray @ q) / det
        if u >= 0 and v >= 0 and u + v <= 1:
            hit = max(hit, (e2 @ q) / det)
    knot = centre + ray * (hit - .020)
    side = np.cross([0, 1., 0], ray)
    side /= np.linalg.norm(side)
    up = np.cross(ray, side)
    tris, cols = [], []
    colour = np.asarray(colour, float)
    for s in (-1, 1):
        tip = knot + side * s * .140 + up * .020 + ray * .030
        base = [tip + up * .080 + ray * .004, tip - up * .070 - ray * .012, tip + ray * .050 - side * s * .030]
        solid = [[knot, base[0], base[1]], [knot, base[1], base[2]], [knot, base[2], base[0]], base]
        mid = (knot + sum(base)) / 4
        for t in solid:
            t = np.array(t)
            if np.cross(t[1] - t[0], t[2] - t[0]) @ (t.mean(0) - mid) < 0:
                t = t[[0, 2, 1]]
            tris.append(t)
            cols.append([colour * (.80 if np.allclose(v, knot) else 1.0) for v in t])
    pos = np.array(tris)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    col = intake.srgb_to_linear(np.array(cols) / 255)
    return Soup(pos, np.repeat(nrm[:, None], 3, 1), col, np.zeros((len(pos), 3, 2)), np.full(len(pos), "vertex colour", object))


def head(master: Glb, look: dict, pivot: np.ndarray, to: np.ndarray) -> tuple[Soup, dict]:
    """The main model's head for this look: its part03 scaled about its head joint (`pivot`) onto the
    target's (`to`). Polygons, colours, normals and face UVs are the main model's."""
    s = master.soup(f"part{HEAD:02d}")
    report = {"triangles_master": len(s), "vertices_master": vertices(s), "scale": look["head"]}
    if not look["hoops"]:
        c = s.srgb.mean(1)
        hoops = (np.abs(c - GOLD).max(1) < 40) & (np.abs(s.pos[..., 0]).min(1) > .15) & (s.mat == "vertex colour")
        s = s.take(~hoops)
        report["hoop_triangles_removed"] = int(hoops.sum())
    dark = (s.mat == "vertex colour") & (s.srgb.mean(1)[:, 0] < 88)
    if look["bow"]:
        hair = s.take(dark)
        b = bow(hair)
        s = Soup.join([s, b])
        report["bow_triangles"] = len(b)
    s.pos = (s.pos - pivot) * look["head"] + to
    report.update(triangles=len(s), vertices=vertices(s),
                  eye_triangles=int((s.mat == "eye").sum()), mouth_triangles=int((s.mat == "mouth").sum()))
    if report["vertices"] > LIMIT:
        raise ValueError(f"head has {report['vertices']} vertices; a part holds {LIMIT}")
    return s, report


# -- what the engine does with a quad ---------------------------------------------------------------

SMALL = 300.0          # square units (1/512 m): about one screen pixel of a field model
FLAT = 12.0            # degrees between two triangles that may share a quad


def engine_quads(s: Soup, flat: float = FLAT) -> tuple[Soup, dict]:
    """Decide which triangles the build's importer joins into PS1 quads, instead of leaving it to
    the order it meets them in.

    The field engine culls a quad by its first three corners alone. The importer joins any two
    triangles that share an edge and agree on that edge's corners (colour, normal, texcoord),
    first come first served, so it made quads

    * whose first triangle is a sliver (the face pass leaves 1-unit strips between its panels, a
      strap cut leaves corners): its integer screen area is zero and the whole quad goes, the big
      half too. Holes in the forehead at ordinary camera distances (seen in the emulator on
      NVMKIN21 and BLACKBG4; not on MKT_IA, where the models are large);
    * folded over a corner of the hair or across two panels of the skirt: on the silhouette the
      first half faces away and takes the visible half with it (notches).

    Here only triangles within `flat` degrees of each other are matched, each to one mate. A group
    (a pair or a lone triangle) is then marked in the lowest bit of its corners' red, green and
    blue, differently from every neighbour it could have joined, so the importer can only make the
    quads chosen: a colour step of 1/255, nothing else changes. The triangles go out smallest
    first: the importer makes the later one of a pair the quad's first three corners."""
    n = len(s)
    key = np.round(s.pos * 4096).astype(np.int64)
    byte = np.clip(np.round(intake.linear_to_srgb(s.col) * 255), 0, 255).astype(int)
    face = s.normal
    area = np.linalg.norm(np.cross(s.pos[:, 1] - s.pos[:, 0], s.pos[:, 2] - s.pos[:, 0]), axis=1) / 2
    edges: dict[tuple, list[tuple[int, int]]] = {}
    for i in range(n):
        for r in range(3):
            a, b = tuple(key[i, r]), tuple(key[i, (r + 1) % 3])
            edges.setdefault((s.mat[i], min(a, b), max(a, b)), []).append((i, r))

    def agree(i, r, j, q, tol, normals):
        """Do triangles i (edge r) and j (edge q) run the edge in opposite directions with the same corners?"""
        for ci, cj in ((r, (q + 1) % 3), ((r + 1) % 3, q)):
            if tuple(key[i, ci]) != tuple(key[j, cj]) or np.abs(byte[i, ci] - byte[j, cj]).max() > tol or \
                    np.abs(s.uv[i, ci] - s.uv[j, cj]).max() > 1e-6:
                return False
            if normals and s.nrm[i, ci] @ s.nrm[j, cj] < .9995:
                return False
        return True

    could, wanted = [], []
    for users in edges.values():
        for x in range(len(users)):
            for y in range(x + 1, len(users)):
                (i, r), (j, q) = users[x], users[y]
                # what the importer might join: after the marking below a colour step of 1 is no difference, and
                # two normals a crease apart can still round to one entry of the engine's normal table
                if agree(i, r, j, q, 1, False):
                    could.append((i, j))
                    angle = float(np.degrees(np.arccos(np.clip(face[i] @ face[j], -1, 1))))
                    if angle <= flat and agree(i, r, j, q, 0, True):
                        wanted.append((round(angle, 1), -(area[i] + area[j]), i, j))
    group = np.arange(n)
    mated = np.zeros(n, bool)
    for _, _, i, j in sorted(wanted):
        if not mated[i] and not mated[j]:
            mated[[i, j]] = True
            group[j] = group[i]
    near: dict[int, set[int]] = {}
    for i, j in could:
        if group[i] != group[j]:
            near.setdefault(int(group[i]), set()).add(int(group[j]))
            near.setdefault(int(group[j]), set()).add(int(group[i]))
    mark: dict[int, int] = {}
    for g in sorted(near, key=lambda g: -len(near[g])):
        taken = {mark[h] for h in near[g] if h in mark}
        mark[g] = next(m for m in range(8) if m not in taken)        # 7 neighbours at most: a triangle pair has 4 edges
    m = np.array([mark.get(int(g), 0) for g in group])
    byte = (byte & ~1) | np.stack([(m >> 2) & 1, (m >> 1) & 1, m & 1], -1)[:, None, :]
    out = Soup(s.pos, s.nrm, intake.srgb_to_linear(byte / 255.0), s.uv, s.mat)
    order = np.argsort(area, kind="stable")
    return out.take(order), {"triangles": n, "pairs": int(mated.sum() // 2), "marks": int(m.max()) + 1 if n else 0}


def small_first(glb: Path, name: str) -> dict:
    """The model as the build's importer packs it (base disc 1): its polygons, and the quads whose
    first triangle is under SMALL and under half of a second one big enough to miss (the engine
    drops those whole) or that fold by well over FLAT (it nibbles those on the silhouette)."""
    from fs7 import config, lzss
    from fs7.disc import Disc
    from fs7.fieldmodel import Library
    from fs7.fieldmodel.importer import import_all
    from fs7.fieldmodel.psx import KINDS, ModelFile
    from fs7.preview.sources import named_as

    map_name, index = name.upper().rsplit("-", 1)
    disc = Disc.open(config.base_bin(1))
    try:
        with named_as(Path(glb), name.upper()) as src:
            raw = import_all(Library(disc), [src]).files[f"FIELD/{map_name}.BSX"]
    finally:
        disc.close()
    try:
        mf = ModelFile.parse(raw)
    except ValueError:
        mf = ModelFile.parse(lzss.decompress(raw))
    out = {"polygons": 0, "quads": 0, "small_first": [], "folded": []}
    for part_ in mf.models[int(index)].parts:
        mesh = mf.meshes[part_.mesh]
        v = np.array([x[:3] for x in mesh.vertices], float)
        for q in mesh.polys:
            out["polygons"] += 1
            if KINDS[q.kind].corners != 4:
                continue
            out["quads"] += 1
            c = v[list(q.v)]
            first = np.linalg.norm(np.cross(c[1] - c[0], c[2] - c[0])) / 2
            second = np.linalg.norm(np.cross(c[3] - c[1], c[2] - c[1])) / 2
            if first < SMALL and first < second / 2 and second > SMALL / 3:
                out["small_first"].append({"bone": part_.bone, "kind": KINDS[q.kind].name,
                                           "first": round(float(first), 1), "second": round(float(second), 1)})
            n1, n2 = np.cross(c[1] - c[0], c[2] - c[0]), np.cross(c[3] - c[1], c[2] - c[1])
            if first > 4 and second > 4:
                fold = float(np.degrees(np.arccos(np.clip(n1 @ n2 / (4 * first * second), -1, 1))))
                if fold > FLAT + 8 and min(first, second) > SMALL / 3:       # whole units move a small triangle's plane
                    out["folded"].append({"bone": part_.bone, "kind": KINDS[q.kind].name, "degrees": round(fold),
                                          "first": round(float(first), 1), "second": round(float(second), 1)})
    return out


# -- one file ---------------------------------------------------------------------------------------

def _png(g: Glb, material: str) -> bytes:
    m = next(m for m in g.doc["materials"] if m["name"] == material)
    im = g.doc["images"][g.doc["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    bv = g.doc["bufferViews"][im["bufferView"]]
    o = bv.get("byteOffset", 0)
    return bytes(g.bin[o:o + bv["byteLength"]])


def fitted(parts: list[intake.Part], canon, target, scale: float) -> list[intake.Part]:
    """Parts authored on `canon`'s joints, each scaled about its own joint onto `target`'s (the two
    rest poses turn every bone the same way: checked)."""
    for b in {p.bone for p in parts}:
        if not np.allclose(canon.bones[b][:3, :3], target.bones[b][:3, :3], atol=1e-6):
            raise ValueError(f"bone{b:02d} rests differently on {target.target.name}: this recipe scales, it does not turn")
    out = []
    for p in parts:
        pos = (p.pos - canon.joint(p.bone)) * scale + target.joint(p.bone)
        out.append(intake.Part(p.bone, pos, p.col, p.uv, p.material))
    return out


def build(name: str, out: Path, master: Path = MASTER, log=lambda *a: None) -> dict:
    from npc_native_faces import conform_edges
    from surface_finish import finish
    from vertex_ambient import build as ambient
    from fs7.preview.rigs import tetra

    name = name.upper()
    fam = family_of(name)
    look = LOOKS[fam]
    canon = intake.load_reference(intake.resolve("field-TIFA"), log=log)
    target = intake.load_reference(intake.resolve("field-" + name), log=log)
    parts = fitted(body(look, canon.joint), canon, target, look["body"])
    # FF7 hangs young Tifa's hair on its own bone; a part must stay there, so it is a 2-unit speck in the neck
    speck = np.asarray(tetra(target.joint(PONYTAIL), .002)).reshape(-1, 3, 3)
    parts.append(part(PONYTAIL, speck, HAIR))
    missing = target.meshed - {p.bone for p in parts} - {HEAD}
    extra = {p.bone for p in parts} - target.meshed
    if missing or extra:
        raise ValueError(f"{name}: parts for bones {sorted(extra)} it has none for; none for {sorted(missing)}")
    joined = []
    for b in sorted({p.bone for p in parts}):
        p = join(b, [q for q in parts if q.bone == b])
        conform_edges(p)
        joined.append(p)
    # a stand-in head keeps the starter's eye material; the real one goes in below, exactly
    j = target.joint(HEAD)
    tri = np.array([[j, j + [.01, 0, 0], j + [0, .01, 0]]])
    joined.append(intake.Part(HEAD, tri, np.full((1, 3, 3), 255.), np.zeros((1, 3, 2)), "eye"))
    m = Glb(master)
    soup, head_report = head(m, look, canon.joint(HEAD), target.joint(HEAD))
    info = {"recipe": RECIPE, "family": fam, "asset": ASSET[fam], "concept": look["concept"],
            "master": "mod/models/field/TIFA.glb", "master_sha256": m.sha, "native_template": name}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw, lit, amb = (out.with_suffix(f".{k}.glb") for k in ("raw", "lit", "amb"))
    try:
        intake.write_gltf(target, joined, raw, None, info)
        finish(raw, lit)
        ambient(lit, amb, strength=.50, radius=.12)
        g = Glb(amb)
        g.material("eye", FACE_FLAG, _png(m, "eye"))
        g.material("mouth", FACE_FLAG | 1, _png(m, "mouth"))
        g.set_soup(f"part{HEAD:02d}", soup)
        counts = {}
        for n in g.doc["nodes"]:
            if "mesh" in n:
                s, pairing = engine_quads(g.soup(n["name"]))
                g.set_soup(n["name"], s)
                counts[n["name"]] = {"triangles": len(s), "vertices": vertices(s), "quads": pairing["pairs"]}
        over = {k: v for k, v in counts.items() if v["vertices"] > LIMIT}
        if over:
            raise ValueError(f"{name}: over {LIMIT} vertices: {over}")
        ex = g.doc.setdefault("extras", {})
        ex.pop("fs7_vertex_ambient", None)                    # its per-mesh table is the old head's too
        ex["elaine_nibel"] = dict(info, head=head_report, parts=counts,
                                  triangles=sum(v["triangles"] for v in counts.values()),
                                  ambient={"strength": .5, "radius": .12, "head": "the master's own"})
        g.save(out)
    finally:
        for p in (raw, lit, amb):
            p.unlink(missing_ok=True)
    doc, _ = templates._read_glb(out)
    return doc["extras"]["elaine_nibel"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="models or families (guide, sword, kid); default: all 25")
    ap.add_argument("--out", type=Path, help="folder (default: mod/models/field, in place)")
    a = ap.parse_args()
    names = []
    for n in a.names or list(FAMILIES):
        names += FAMILIES.get(n.lower(), [n.upper()])
    for n in names:
        rep = build(n, (a.out or FIELD) / f"{n}.glb")
        packed = small_first((a.out or FIELD) / f"{n}.glb", n)
        if packed["small_first"] or packed["folded"]:
            raise SystemExit(f"{n}: quads the engine would drop or nibble: {packed['small_first'][:6]} {packed['folded'][:6]}")
        print(json.dumps({"model": n, "family": rep["family"], "triangles": rep["triangles"],
                          "polygons": packed["polygons"], "head_vertices": rep["head"]["vertices"],
                          "sha256": hashlib.sha256(((a.out or FIELD) / f"{n}.glb").read_bytes()).hexdigest()[:16]}))


if __name__ == "__main__":
    main()

"""Peterman's battle model rebuilt on FF7's own models: Cait Sith and his moogle, Cid's head (T235).

    uv run python mod/graphics/source/models/peterman_ff7.py            # KETCY in place
    uv run python mod/graphics/source/models/peterman_ff7.py --out DIR

Mikola, 2026-11-11, after George's rebuild (george_ff7.py): "we need to give the same treatment
to all the player character models". Earlier, and still binding: "the game engine draws eyes
and faces so dont paint those on the models", "its ok to have a smirk but wide teeth grin is too
much", "check each model side by side using jerry as a reference for proportions".

The model before was the kit's: FF7's moogle limbs in flat orange round a narrow barrel that
was not FF7's, a ball of a head with polygon eyes, stripes only down the back; on top a doll
with a flat face, Cait Sith's closed-eye picture for eyes, and a nose and mouth laid on as
polygons.

References: the show stills in $FS7_WORK/art-ref/peterman (NAS, never in git), the concept
sheet mod/graphics/concept/CA-16-peterman.png, the rig decision in docs/RIGS.md (the rider on
Cait Sith's bones, the stuffed tiger rearing on the moogle's), and FF7's KETCY and CID, read
from the base disc when this runs. What makes him Peterman: thick silver hair swept up and
back, dark heavy brows low over deep-set eyes, a long face with a square jaw, a grave closed
mouth, chin up; the catalogue's safari jacket, neckerchief, jodhpurs and riding boots; a
stuffed tiger for a mount.

The tiger is FF7's stuffed moogle, polygon for polygon, in a tiger's coat: body, legs, arms,
face and the mouth with its fangs keep FF7's shapes and FF7's light-to-dark shading; the bat
wings come off; the coat is orange with a cream belly, muzzle and paws, and the stripes are
cut into FF7's polygons along planes (a polygon a stripe crosses is split there, so a stripe
has an edge and costs no overlay). Built here, as a character's own hair is: two round ears, a
nose, and the eyes, which are textured polygons with an eye picture, the way FF7 draws eyes
(the moogle's own are two plain slits). The wheeled plinths under the feet are the
container's.

The rider is FF7's Cait Sith, part by part on the same bones (nothing on this skeleton
changed length), a little stouter, repainted as jacket, neckerchief (Cait's bow), jodhpurs
and boots; his cape and tail are gone (their bones keep a mesh with no triangles). His head is FF7's adult
face, Cid's, as jerry_ff7.cid_face leaves it (goggles, cigarette, pack, stubble and hair
off), with the forehead, silver sideburns, the hair built as a faceted shell swept up and
back from the hairline, FF7's eye and mouth polygons with Peterman's brows in the eye cell and
a closed, level mouth in the mouth cell.

The installed file is the container: skeleton, clips, the megaphone weapons and extras stay.

Nothing is stored from the disc but the model this writes.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import battle_face_pass as bp  # noqa: E402
import face_pass as fp  # noqa: E402
import jerry_ff7 as jf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL = "KETCY"
SOURCE = "KETCY"
HEAD_SOURCE = "CID"
PLAIN = jf.PLAIN
AX = jf.AX
TEX = "ff7_tex_pal0"

# stored colours, sRGB (the battle engine's light lifts them)
ORANGE = (168, 84, 20)
CREAM = (150, 134, 100)
STRIPE = .16                                    # a stripe is the coat this much darker: FF7's shading stays in it
NOSE = (120, 62, 60)
MOUTH = (96, 20, 16)
FANG = (190, 180, 150)
KHAKI = (128, 108, 70)
KHAKI_LIGHT = (150, 130, 88)
NECKERCHIEF = (124, 50, 24)
JODHPUR = (156, 140, 104)
BOOT = (44, 26, 16)
WOOD = (104, 66, 36)
HAIR_DARK, HAIR_LIGHT = (70, 74, 84), (168, 172, 184)
BROW = (38, 34, 36, 255)

# -- the rider's head (Cid's face frame, metres, before HEAD_SCALE) ----------------------------
HEAD_SCALE = 1.0                                # Cid's own size: Jerry's is 1.10 on a body four times this one
HEAD_AT = (0.0, 0.006, 0.006)
JAW = -.05                                      # a square jaw, a little wider at the chin than Cid's
NOSE_TIP = (.004, .002)
HAIR_C = np.array([0.0, 0.162, 0.004])
HAIR_RX, HAIR_UP, HAIR_DOWN, HAIR_FRONT, HAIR_BACK = .124, .116, .135, .150, .124
HAIR_SQUARE = 2.4                               # 2 is a ball; more makes the top flatter and the sides fuller
HAIR_STANDS = (.40, .40, .40, .32, .24, .28, .34, .34, .34)     # how far off the head the hair starts, per hairline point
HAIR_ROWS = (0.0, .30, .58)
SWEEP = ((.014, .012), (.036, .012), (.034, -.002))             # the front of it, per row: up, and forward or back
SWEEP_ACROSS = (1.0, .92, .66, .28)                             # how much of that from the middle of the forehead outwards
EYE_TONES = {(0, 8, 33): (10, 14, 22), (0, 33, 90): (26, 38, 54), (8, 66, 148): (50, 70, 94), (16, 82, 181): (70, 92, 118),
             (173, 148, 115): (176, 164, 148), (189, 173, 115): (200, 190, 172), (123, 99, 74): (140, 122, 106)}


# -- cutting FF7's polygons along a plane -----------------------------------------------------

def _polygons(s: fp.Soup) -> list[tuple[np.ndarray, object]]:
    """The soup as polygons: two triangles that share an edge (corners equal in place and colour) and lie
    nearly in one plane are taken as the quad the importer will store them as, corners in order round it;
    anything else is a triangle. Rows: position, normal, colour, UV."""
    rows = np.concatenate([s.pos, s.nrm, s.col, s.uv], axis=2)
    key = np.round(np.concatenate([s.pos * 4096, s.col * 1024, s.uv * 1024], axis=2)).astype(np.int64)
    key = [[tuple(c) for c in t] for t in key]
    flat = s.normal
    edges: dict[tuple, list[tuple[int, int]]] = {}
    for k in range(len(s)):
        for r in range(3):
            edges.setdefault((s.mat[k], key[k][r], key[k][(r + 1) % 3]), []).append((k, r))
    used = np.zeros(len(s), bool)
    out = []
    for k in range(len(s)):
        if used[k]:
            continue
        best = None
        for r in range(3):                                  # the edge b -> c of this one is c -> b of its mate
            ib, ic = (r + 1) % 3, (r + 2) % 3
            for j, q in edges.get((s.mat[k], key[k][ic], key[k][ib]), ()):
                if j == k or used[j]:
                    continue
                score = float(flat[k] @ flat[j]) + (.5 if j == k + 1 else 0)     # FF7's own pairs first
                if score > .6 and (best is None or score > best[0]):
                    best = (score, r, j, (q + 2) % 3)
        used[k] = True
        if best is None:
            out.append((rows[k], s.mat[k]))
            continue
        _, r, j, jd = best
        used[j] = True
        out.append((np.array([rows[k, r], rows[k, (r + 1) % 3], rows[j, jd], rows[k, (r + 2) % 3]]), s.mat[k]))
    return out


def _soup(polys: list[tuple[np.ndarray, object]]) -> fp.Soup:
    """Polygons back as triangles: a quad as two in a row (the importer stores them as one quad again), five
    corners as a quad and a triangle."""
    tris, mats = [], []
    for v, mat in polys:
        for t in [(0, 1, 2), (0, 2, 3), (0, 3, 4)][:len(v) - 2]:
            tris.append(v[list(t)])
            mats.append(mat)
    if not tris:
        z = np.zeros((0, 3, 3))
        return fp.Soup(z, z.copy(), z.copy(), np.zeros((0, 3, 2)), np.zeros(0, object))
    v = np.array(tris)
    return fp.Soup(v[..., 0:3], v[..., 3:6], v[..., 6:9], v[..., 9:11], np.array(mats, object))


def split(s: fp.Soup, normal, offset: float) -> tuple[fp.Soup, fp.Soup]:
    """`s` cut by the plane normal . p = offset: the polygons (and pieces of polygons) below it and those above
    it. FF7's quads are cut as quads, so a stripe across one makes three quads of it, not six pieces. Corners
    made by the cut take position, colour, normal and UV from along the edge they are on."""
    normal = np.asarray(normal, float)
    eps = 1e-6
    sides: tuple[list, list] = ([], [])
    for v, mat in _polygons(s):
        d = v[:, :3] @ normal - offset
        if (d <= eps).all():
            sides[0].append((v, mat))
            continue
        if (d >= -eps).all():
            sides[1].append((v, mat))
            continue
        if len(v) == 4 and sum((d[i] < -eps) != (d[(i + 1) % 4] < -eps) for i in range(4)) > 2:
            parts = [(v[[0, 1, 2]], mat), (v[[0, 2, 3]], mat)]            # a saddle: cut its two triangles
        else:
            parts = [(v, mat)]
        for w, mat in parts:
            d = w[:, :3] @ normal - offset
            piece: tuple[list, list] = ([], [])
            n = len(w)
            for i in range(n):
                a, b, da, db = w[i], w[(i + 1) % n], d[i], d[(i + 1) % n]
                if da <= eps:
                    piece[0].append(a)
                if da >= -eps:
                    piece[1].append(a)
                if (da < -eps and db > eps) or (da > eps and db < -eps):
                    m = a + (b - a) * (da / (da - db))
                    piece[0].append(m)
                    piece[1].append(m)
            for side in (0, 1):
                if len(piece[side]) >= 3:
                    sides[side].append((np.array(piece[side]), mat))
    return _soup(sides[0]), _soup(sides[1])


def band(s: fp.Soup, normal, lo: float, hi: float, sel: np.ndarray | None = None) -> tuple[fp.Soup, np.ndarray]:
    """`s` with the slab lo < normal . p < hi cut out of its polygons, and which triangles of the result are in
    the slab. `sel`: only these triangles are cut (a stripe that stops at the belly)."""
    if sel is not None:
        cut, inside = band(s.take(sel), normal, lo, hi)
        rest = s.take(~sel)
        return fp.Soup.join([rest, cut]), np.concatenate([np.zeros(len(rest), bool), inside])
    under, rest = split(s, normal, lo)
    mid, over = split(rest, normal, hi)
    return fp.Soup.join([under, mid, over]), np.concatenate([np.zeros(len(under), bool), np.ones(len(mid), bool),
                                                             np.zeros(len(over), bool)])


def darken(s: fp.Soup, sel: np.ndarray, factor: float = STRIPE) -> None:
    s.col[sel] = jf.linear(s.srgb[sel] * factor)


def faces(s: fp.Soup, turn: np.ndarray, which: str) -> np.ndarray:
    """The triangles that look forward, sideways or up as he stands in his stance ("seen": where the battle
    camera is), backward ("back"), or all of them. `turn`: the part's frame in the model's (+z the front)."""
    if which == "all":
        return np.ones(len(s), bool)
    front = (s.normal @ turn.T)[:, 2]
    return front > -.2 if which == "seen" else front < .2


def frames(g: fp.Glb) -> dict[str, np.ndarray]:
    """Each node's frame in the model's, at rest (the stance): 4 x 4."""
    nodes = g.doc["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}

    def local(n):
        m = np.eye(4)
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, 3] = n.get("translation", [0, 0, 0])
        return m

    out = {}
    for i, n in enumerate(nodes):
        m, j = local(n), i
        while j in parent:
            j = parent[j]
            m = local(nodes[j]) @ m
        out[n.get("name", str(i))] = m
    return out


def stance(g: fp.Glb) -> dict[str, np.ndarray]:
    """Each mesh node's turn in the model's frame, at rest: 3 x 3."""
    return {name: m[:3, :3] for name, m in frames(g).items() if name.endswith("_mesh")}


def tint(s: fp.Soup, colour, weight: np.ndarray, keep: float = .6) -> None:
    """Corners take `colour` by `weight` (0..1, per corner, from where the corner is: polygons that share a
    corner still meet in one colour), as much lighter or darker as FF7 shaded them."""
    was = s.srgb
    lum = was.mean(-1)
    mid = max(float(np.median(lum)), 1.0)
    f = np.clip((np.maximum(lum, 1) / mid) ** keep, .6, 1.4)
    new = np.asarray(colour, float) * f[..., None]
    s.col = jf.linear(np.clip(was + (new - was) * np.clip(weight, 0, 1)[..., None], 0, 255))


def ramp(v, lo, hi):
    t = np.clip((np.asarray(v, float) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# -- the rider's head --------------------------------------------------------------------------

def hair() -> fp.Soup:
    """Peterman's hair: thick and silver, standing up from the forehead and swept back over the crown, full at
    the sides, to the collar behind. A closed shell of 112 facets on the hairline, combed in streaks."""
    n = 16
    edge = []
    for i in range(n):
        x, y, z = jf.HAIRLINE[i if i <= 8 else 16 - i]
        edge.append(np.array([x if i <= 8 else -x, y, z]))
    up = np.array([0.0, 1.0, -0.10])

    def outer(d):
        d = d / np.linalg.norm(d)
        r = np.array([HAIR_RX, HAIR_UP if d[1] > 0 else HAIR_DOWN, HAIR_FRONT if d[2] > 0 else HAIR_BACK])
        return HAIR_C + d / (np.abs(d / r) ** HAIR_SQUARE).sum() ** (1 / HAIR_SQUARE)

    rows = [edge]
    for j, f in enumerate(HAIR_ROWS):
        ring = []
        for i, e in enumerate(edge):
            k = min(i, n - i)                               # 0 in front .. 8 behind
            d0 = (e - HAIR_C) / np.linalg.norm(e - HAIR_C)
            p = outer((1 - f) * d0 + f * up)
            if j == 0:                                      # the lip: the hair standing off the head where it starts
                p = e + (p - e) * HAIR_STANDS[k]
            if k <= 3:                                      # the sweep: up off the forehead, then back
                p = p + np.array([0, SWEEP[j][0], SWEEP[j][1]]) * SWEEP_ACROSS[k]
            ring.append(p)
        rows.append(ring)
    crown = outer(up)
    tris, cols = [], []
    light = np.array([.25, .80, .55])
    light /= np.linalg.norm(light)

    def shade(p, i):
        d = (p - HAIR_C) / np.linalg.norm(p - HAIR_C)
        t = np.clip(.5 + .5 * (d @ light), 0, 1) ** 1.3
        t = np.clip(t + (.14 if i % 2 else -.14), 0, 1)     # combed: every other strand lighter
        return np.asarray(HAIR_DARK, float) + (np.asarray(HAIR_LIGHT, float) - HAIR_DARK) * t

    for a, b in zip(rows, rows[1:]):
        for i in range(n):
            k = (i + 1) % n
            for t in ((a[i], a[k], b[k]), (a[i], b[k], b[i])):
                tris.append(t)
                cols.append([shade(p, i) for p in t])
    for i in range(n):
        t = (rows[-1][i], rows[-1][(i + 1) % n], crown)
        tris.append(t)
        cols.append([shade(p, i) for p in t])
    return jf.facets(tris, cols, HAIR_C)


def eye_cell(ff7: Image.Image) -> Image.Image:
    """Peterman's eye cell (one eye, the nose at the left edge): a grey-blue iris, and a dark, heavy brow, level
    and low over the eye, a little lower at the nose: grave, not cross."""
    img = jf.eye_base(ff7, EYE_TONES)
    d = ImageDraw.Draw(img)
    brow = [(7, 17), (16, 14), (28, 13), (40, 13), (50, 15), (56, 18)]
    d.line(brow, fill=BROW, width=5)
    d.line([(x, y + 3) for x, y in brow[:4]], fill=BROW, width=2)
    d.line([(x, y - 3) for x, y in brow[1:5]], fill=jf.LASH, width=1)
    return img


def mouth_cell() -> Image.Image:
    """A closed, level mouth with firm corners."""
    img = Image.new("RGBA", (jf.CELL, jf.CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.line([(12, 23), (20, 24), (32, 24), (44, 24), (52, 23)], fill=jf.BROW_DARK, width=1)
    d.line([(20, 25), (32, 25), (44, 25)], fill=jf.BROW_DARK, width=1)
    d.line([(10, 21), (10, 25)], fill=jf.LINE_SOFT, width=1)                             # the corners
    d.line([(54, 21), (54, 25)], fill=jf.LINE_SOFT, width=1)
    d.line([(24, 31), (40, 31)], fill=jf.LINE_SOFT, width=1)                             # under the lower lip
    return img


def tiger_eye_cell() -> Image.Image:
    """The stuffed tiger's eye: an amber glass eye with a round black pupil and a glint, a dark rim."""
    img = Image.new("RGBA", (jf.CELL, jf.CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([8, 12, 55, 51], fill=(24, 14, 8, 255))
    d.ellipse([12, 16, 51, 47], fill=(150, 104, 24, 255))
    d.ellipse([15, 19, 48, 44], fill=(176, 130, 36, 255))
    d.ellipse([23, 22, 40, 41], fill=(12, 8, 6, 255))
    d.ellipse([34, 21, 40, 27], fill=(214, 206, 180, 255))
    return img


def head(cid: fp.Glb):
    """Peterman's head from Cid's: the soup (face frame, scaled), its eye and mouth polygons separately, a report."""
    skin, eyes, mouth, base, k = jf.cid_face(cid, jaw=JAW, nose=NOSE_TIP, strap=HAIR_DARK)
    burns = jf.sideburns(np.asarray(HAIR_DARK, float) * .9)
    locks = hair()
    plain = fp.Soup.join([skin, jf.forehead(base), burns, locks])
    for part in (plain, eyes, mouth):
        part.pos = part.pos * HEAD_SCALE + HEAD_AT
    report = {"head_source": HEAD_SOURCE, "head_scale": HEAD_SCALE, "face_triangles": len(skin) + 30,
              "hair_triangles": len(locks) + len(burns),
              "removed": {name: int(v.sum()) for name, v in k.items() if name not in ("eyes", "mouth")}}
    return plain, eyes, mouth, report, base


# -- the rider's body --------------------------------------------------------------------------

RIDER = {       # bone -> how much stouter across (FF7's cat is a doll: the jacket wants shoulders)
    "bone14": 1.30,
    "bone18": 1.20, "bone23": 1.20, "bone19": 1.20, "bone24": 1.20, "bone20": 1.0, "bone25": 1.0,
    "bone29": 1.20, "bone37": 1.20, "bone30": 1.15, "bone38": 1.15, "bone31": .90, "bone39": .90,
}
HIDDEN = ("bone27", "bone33", "bone34", "bone35")      # Cait's cape and tail: a mesh with no triangles (a bone without one keeps FF7's)


def rider(ff7: fp.Glb, skin) -> dict[str, fp.Soup]:
    out = {}
    for bone, stout in RIDER.items():
        s = jf.read(ff7, bone + "_mesh")
        s = s.take(s.mat == PLAIN)
        s.pos = s.pos * [stout, stout, 1.0]
        out[bone + "_mesh"] = s
    every = lambda s: np.ones(len(s), bool)  # noqa: E731
    torso = out["bone14_mesh"]
    c = torso.srgb.mean(1)
    bow = (c[:, 0] > c[:, 1] * 2) & (c[:, 0] > 40)
    front = ~bow & (c.mean(1) > 70)                                   # the cat's white front: the jacket's placket
    jf.repaint(torso, ~bow & ~front, KHAKI, keep=.5)
    jf.repaint(torso, front, KHAKI_LIGHT, keep=.35, lo=.75, hi=1.2)
    jf.repaint(torso, bow, NECKERCHIEF, keep=.6)
    for arm in ("bone18_mesh", "bone23_mesh", "bone19_mesh", "bone24_mesh"):
        jf.repaint(out[arm], every(out[arm]), KHAKI, keep=.5)
    for hand in ("bone20_mesh", "bone25_mesh"):
        jf.repaint(out[hand], every(out[hand]), skin, keep=.5)
    for thigh in ("bone29_mesh", "bone37_mesh"):
        jf.repaint(out[thigh], every(out[thigh]), JODHPUR, keep=.5)
    for boot in ("bone30_mesh", "bone38_mesh", "bone31_mesh", "bone39_mesh"):
        jf.repaint(out[boot], every(out[boot]), BOOT, keep=.5)
    return out


# -- the tiger ---------------------------------------------------------------------------------
# The moogle's frames, as FF7 has them: body (bone07) x across, -y the belly, z up the spine; face (bone40)
# -x forward, y across, z up; limbs z along the bone.

def _coat(s: fp.Soup, keep: float = .7) -> None:
    jf.repaint(s, np.ones(len(s), bool), ORANGE, keep=keep, lo=.5, hi=1.4)


# Stripes: part -> (across what, in the part's frame; where; how wide; which faces: see `faces`; which side of
# the part, by the sign of x, 0 both; how far from the part's middle it reaches, 0 all the way). Every stripe
# costs polygons (each one it crosses becomes three), and the body has room for about twenty (it must fit the
# party slot, as FF7's does with 1,300 bytes to spare): they are where the battle camera looks, on the flanks,
# the legs, the arms and the brow, and three bars across the spine.
STRIPES = {
    "bone07": [((0, 0, 1), -.12, .10, "seen", 1, 0), ((0, 0, 1), -.12, .10, "seen", -1, 0),
               ((0, 0, 1), .12, .10, "seen", 1, 0), ((0, 0, 1), .12, .10, "seen", -1, 0),
               ((0, 0, 1), -.22, .10, "back", 0, .45), ((0, 0, 1), .14, .10, "back", 0, .45),
               ((0, 0, 1), .50, .10, "back", 0, .45)],
    "bone02": [((0, 0, 1), -.08, .10, "seen", 0, 0), ((0, 0, 1), .20, .11, "seen", 0, 0)],         # legs
    "bone05": [((0, 0, 1), -.08, .10, "seen", 0, 0), ((0, 0, 1), .20, .11, "seen", 0, 0)],
    "bone10": [((0, 0, 1), .28, .09, "seen", 0, 0)],                                    # upper arms
    "bone45": [((0, 0, 1), .28, .09, "seen", 0, 0)],
    "bone11": [((0, 0, 1), .24, .10, "seen", 0, 0)],                                    # forearms
    "bone46": [((0, 0, 1), .24, .10, "seen", 0, 0)],
}


def _belly(p: np.ndarray) -> np.ndarray:
    """How much a point of the body is belly: the cream front."""
    return ramp(-p[..., 1], .36, .58) * ramp(.50 - np.abs(p[..., 0]), 0, .2) * ramp(p[..., 2], -.34, -.18) * (1 - ramp(p[..., 2], .42, .62))


def striped(s: fp.Soup, name: str, turn: np.ndarray, keep=None) -> fp.Soup:
    """`s` in the coat with its stripes cut in. `keep(soup)`: triangles no stripe may cross."""
    _coat(s)
    for normal, at, width, which, side, reach in STRIPES.get(name, ()):
        sel = faces(s, turn, which)
        x = s.pos[..., 0].mean(1)
        if side:
            sel &= x * side > 0
        if reach:
            sel &= np.abs(x) < reach
        if keep is not None:
            sel &= ~keep(s)
        s, inside = band(s, normal, at - width / 2, at + width / 2, sel)
        darken(s, inside)
    return s


def tiger_body(ff7: fp.Glb, turn: np.ndarray) -> tuple[fp.Soup, int]:
    s = jf.read(ff7, "bone07_mesh")
    c, cen = s.srgb.mean(1), s.pos.mean(1)
    lum = c.mean(1)
    back_dark = (lum < 50) & (cen[:, 1] > .40)
    zipper = back_dark & (np.abs(cen[:, 0]) < .12) & (cen[:, 2] < .66)
    wings = (back_dark & ~zipper) | ((cen[:, 2] > .78) & (cen[:, 1] > .40)) | (s.pos[..., 2].max(1) > .86)
    s = s.take(~wings & ~zipper)                       # the zipper's polygons lie on the back: nothing opens
    s = striped(s, "bone07", turn, lambda t: _belly(t.pos).mean(1) > .45)
    tint(s, CREAM, _belly(s.pos))
    darken(s, (s.pos[..., 1] > .86).any(1), .3)        # the moogle's pointed tail: a dark tip
    return s, int(wings.sum() + zipper.sum())


PLINTH = (-.15, .15, -.06, .26, .08)             # under the ball of the foot: x from, to; y from, to; how thick


def plinth(foot: fp.Soup) -> fp.Soup:
    """A wooden block under a foot (docs/RIGS.md: the tiger is mounted on plinths): five sides."""
    x0, x1, y0, y1, thick = PLINTH
    z0 = float(foot.pos[..., 2].max()) - .004
    z1 = z0 + thick
    c = [np.array(v) for v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    tris, cols = [], []
    wood = np.asarray(WOOD, float)
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        q = [np.array([*a, z0]), np.array([*b, z0]), np.array([*b, z1]), np.array([*a, z1])]
        shade = (1.0, .8, .65, .8)[i]
        tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        cols += [[wood * shade, wood * shade, wood * shade * .7], [wood * shade, wood * shade * .7, wood * shade * .7]]
    q = [np.array([*v, z1]) for v in c]
    tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    cols += [[wood * .6] * 3, [wood * .6] * 3]
    return jf.facets(tris, cols, np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]))


def limb(ff7: fp.Glb, name: str, turn: np.ndarray, paw: float | None = None) -> fp.Soup:
    s = striped(jf.read(ff7, name), name[:6], turn)
    if paw is not None:                                # cream towards the end of the limb
        tint(s, CREAM, ramp(s.pos[..., 2], paw, paw + .18))
    return s


def tiger_face(ff7: fp.Glb) -> tuple[fp.Soup, fp.Soup]:
    """The moogle's face in the coat: its two slit eyes closed over, its ear spikes drawn in as cream cheek
    ruffs, a cream muzzle round the mouth, stripes on the brow; ears, nose and the textured eyes are built."""
    s = jf.read(ff7, "bone40_mesh")
    c, cen = s.srgb.mean(1), s.pos.mean(1)
    slits = (c.mean(1) < 70) & (cen[:, 0] < -.15) & (cen[:, 2] > .2)          # the moogle's eyes: plain dark polygons
    light = s.srgb[~slits].reshape(-1, 3).max(0)
    s.col[slits] = jf.linear(light * .9)
    p = s.pos
    tip = np.abs(p[..., 1]) > .40                                             # the spikes at the sides: shorter
    p[..., 1] = np.where(tip, np.sign(p[..., 1]) * (.40 + (np.abs(p[..., 1]) - .40) * .45), p[..., 1])
    _coat(s)
    for y in FACE_STRIPES:
        cen = s.pos.mean(1)
        s, inside = band(s, (0, 1, 0), y - FACE_STRIPE / 2, y + FACE_STRIPE / 2, (cen[:, 2] > .30) & (cen[:, 0] < .10))
        darken(s, inside)
    p = s.pos
    muzzle = ramp(-p[..., 0], .12, .22) * (1 - ramp(p[..., 2], .19, .29)) * ramp(.34 - np.abs(p[..., 1]), 0, .12)
    ruff = ramp(np.abs(p[..., 1]), .30, .40)
    tint(s, CREAM, np.maximum(muzzle, ruff))
    return s, built_face()


FACE_STRIPES, FACE_STRIPE = (-.17, 0.0, .17), .06
EAR_AT, EAR_R = (0.0, .29, .355), .125
EYE_AT, EYE_R, EYE_LIFT = (-.245, .135, .280), .064, .016
NOSE_AT = (-.288, 0.0, .205)


def _face_x(y: float, z: float) -> float:
    """Roughly where the moogle's face is in front (its -x), at y across and z up."""
    return -.27 + .55 * max(abs(y) - .10, 0.0) ** 1.2 + 1.2 * max(z - .30, 0.0) ** 1.3


def built_face() -> fp.Soup:
    """Round ears (a fan of facets each, dark behind, cream inside), the nose, and the two eyes as textured
    quads standing a little off the face."""
    tris, cols = [], []
    centre = np.array([0.05, 0.0, .15])
    for sign in (1, -1):
        c = np.array([EAR_AT[0], EAR_AT[1] * sign, EAR_AT[2]])
        rim = []
        for k in range(5):
            a = np.pi * k / 4
            rim.append(c + np.array([0, np.cos(a) * EAR_R * sign, np.sin(a) * EAR_R * 1.25 - .02]))
        front, back = c + np.array([-.035, 0, .0]), c + np.array([.05, 0, .0])
        for k in range(4):
            tris.append((front, rim[k], rim[k + 1]))
            cols.append([np.asarray(CREAM) * .8, np.asarray(ORANGE) * 1.1, np.asarray(ORANGE) * 1.1])
            tris.append((back, rim[k + 1], rim[k]))
            cols.append([np.asarray(ORANGE) * .5, np.asarray(ORANGE) * .22, np.asarray(ORANGE) * .22])
    n = np.array(NOSE_AT)
    nose = [n + [0, -.06, .03], n + [0, .06, .03], n + [-.02, 0, -.04], n + [.03, 0, .045]]
    for t in ((0, 1, 2), (3, 1, 0)):
        tris.append(tuple(nose[i] for i in t))
        cols.append([np.asarray(NOSE, float) * (1.15 if i == 3 else .9) for i in t])
    plain = jf.facets(tris, cols, centre)
    eyes = []
    for sign in (1, -1):
        y, z = EYE_AT[1] * sign, EYE_AT[2]
        q = []
        for dy, dz, u, v in ((-1, 1, 0, 0), (1, 1, 1, 0), (1, -1, 1, 1), (-1, -1, 0, 1)):
            yy, zz = y + dy * EYE_R, z + dz * EYE_R
            q.append((np.array([_face_x(yy, zz) - EYE_LIFT, yy, zz]), (u if sign > 0 else 1 - u, v)))
        for t in ((0, 1, 2), (0, 2, 3)):
            pos = np.array([[q[i][0] for i in t]])
            uv = np.array([[q[i][1] for i in t]], float)
            eyes.append(fp.Soup(pos, np.zeros_like(pos), np.ones_like(pos), uv, np.full(1, TEX, object)))
    eyes = fp.Soup.join(eyes)
    nrm = np.cross(eyes.pos[:, 1] - eyes.pos[:, 0], eyes.pos[:, 2] - eyes.pos[:, 0])
    flip = nrm[:, 0] > 0                                               # facing forward: the face looks down -x
    eyes.pos[flip], eyes.uv[flip] = eyes.pos[flip][:, [0, 2, 1]], eyes.uv[flip][:, [0, 2, 1]]
    eyes.nrm = np.repeat(eyes.normal[:, None], 3, 1)
    return fp.Soup.join([plain, eyes])


def tiger_mouth(ff7: fp.Glb) -> fp.Soup:
    """The moogle's mouth as it is, fangs and all: a dark red inside, cream teeth, a cream lip."""
    s = jf.read(ff7, "bone42_mesh")
    c = s.srgb.mean(1)
    red = (c[:, 0] > c[:, 1] * 1.6) | (c.mean(1) < 40)
    fang = ~red & (c[:, 0] > c[:, 2] * 1.25)
    jf.repaint(s, red, MOUTH, keep=.6)
    jf.repaint(s, fang, FANG, keep=.4)
    jf.repaint(s, ~red & ~fang, CREAM, keep=.6)
    return s


def tiger(ff7: fp.Glb, turns: dict[str, np.ndarray]) -> tuple[dict[str, fp.Soup], dict]:
    out = {}
    body, off = tiger_body(ff7, turns["bone07_mesh"])
    out["bone07_mesh"] = body
    for leg in ("bone02_mesh", "bone05_mesh"):
        out[leg] = limb(ff7, leg, turns[leg])
    for foot in ("bone03_mesh", "bone06_mesh"):
        s = jf.read(ff7, foot)
        _coat(s)
        tint(s, CREAM, ramp(s.pos[..., 1], .50, .78))                  # the toes
        out[foot] = fp.Soup.join([s, plinth(s)])
    for arm in ("bone10_mesh", "bone45_mesh"):
        out[arm] = limb(ff7, arm, turns[arm])
    for arm in ("bone11_mesh", "bone46_mesh"):
        out[arm] = limb(ff7, arm, turns[arm], paw=.66)
    face, extra = tiger_face(ff7)
    out["bone40_mesh"] = fp.Soup.join([face, extra])
    out["bone42_mesh"] = tiger_mouth(ff7)
    return out, {"wings_and_zipper_removed": off, "tiger_eye_polygons": int((extra.mat == TEX).sum())}


# -- the model ---------------------------------------------------------------------------------

def texture(cid: fp.Glb, eyes: fp.Soup, mouth: fp.Soup, size) -> bytes:
    """The container's one 16-colour page: Peterman's eye cell at its left, his mouth cell next to it (as in
    Cid's own), the tiger's eye cell under the eye cell. Cid's polygons are pointed at their cells."""
    was = np.array(cid.image("ff7_tex_pal1").size, float)
    for part in (eyes, mouth):
        part.uv = part.uv * was / size
        part.mat[:] = TEX
    art = Image.new("RGBA", size, (0, 0, 0, 0))
    art.paste(eye_cell(jf.eye_source(cid)), (0, 0))
    art.paste(mouth_cell(), (jf.CELL, 0))
    art.paste(tiger_eye_cell(), (0, jf.CELL))
    return bp.indexed(art, 16)


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    size = g.image(TEX).size
    with tempfile.TemporaryDirectory() as tmp:
        ff7 = jf.ff7_model(Path(tmp), SOURCE)
        cid = jf.ff7_model(Path(tmp), HEAD_SOURCE)
        plain, eyes, mouth, report, skin = head(cid)
        png = texture(cid, eyes, mouth, size)
        parts = rider(ff7, skin)
        beast, more = tiger(ff7, stance(g))
    parts.update(beast)
    cell = np.array([jf.CELL / size[0], jf.CELL / size[1]])
    face = parts["bone40_mesh"]
    t = face.mat == TEX
    face.uv[t] = face.uv[t] * cell + [0, cell[1]]                      # the tiger's eye cell
    report = {"recipe": "mod/graphics/source/models/peterman_ff7.py", "ff7_source": SOURCE, "container_sha256": g.sha,
              **report, **more, "textured_polygons": len(eyes) + len(mouth), "parts": {}}
    for name, s in parts.items():
        g.set_soup(name, s, plain=(PLAIN,))
        report["parts"][name] = len(s)
    for bone in HIDDEN:
        g.doc["meshes"][g.node(bone + "_mesh")["mesh"]]["primitives"] = []
    g.material(TEX, None, png)
    g.set_soup("bone15_mesh", fp.Soup.join([plain, eyes, mouth]), AX, plain=(PLAIN,))
    report["parts"]["bone15_mesh"] = len(plain) + len(eyes) + len(mouth)
    report["triangles"] = sum(report["parts"].values())
    g.doc.setdefault("extras", {})["fs7_peterman_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: over the installed model)")
    a = ap.parse_args()
    src = BATTLE / MODEL / f"{MODEL}.glb"
    print(MODEL, json.dumps(build(src, (a.out / f"{MODEL}.glb") if a.out else src)))


if __name__ == "__main__":
    main()

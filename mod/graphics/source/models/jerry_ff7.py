"""Jerry's battle model rebuilt on FF7's own models: Cloud's body, Cid's head (T223, T225).

    uv run python mod/graphics/source/models/jerry_ff7.py            # CLOUD and HICLOUD in place
    uv run python mod/graphics/source/models/jerry_ff7.py --out DIR

Mikola, 2026-11-11: "jerry's legs are too fat now and his head is too big. focus on just
getting that one model right, get refs of jerry seinfeld and cloud, figure it out. you have
full permission to rework that model, just get it to look amazing and recognizably jerry
in ff7". Earlier: "combat proportions for jerry still look weird … arms/legs are all weird",
"we should use the eye polygons not painted eyes to keep with the anime aesthetic". And on
the T223 model, whose head was Cloud's face under new hair: "its better proportioned but it
does not look like him".

References: the show stills in $FS7_WORK/art-ref/jerry (NAS, never in git) and the battle
models as FF7 ships them, read from the base disc when this runs. What the stills say makes
him Jerry: a man in his late thirties; thick dark hair that stands in a wave over a high
forehead, full over the crown and down to the collar behind; dark arched brows; a long face
with a straight prominent nose and a closed smirk; a slim, ordinary build; a blue
button-down tucked into dark jeans, white sneakers. What makes a battle model FF7: the
proportions and the faceted, gradient-shaded limbs, hair as one large shape, anime eyes on
textured polygons.

So the body is Cloud's, polygon for polygon, not a new one: his torso, legs, feet, hands and
his left arm mirrored to the right (the right one wears the pauldron), a little slimmer where
Cloud is a soldier in baggy trousers, repainted as shirt, jeans and sneakers with FF7's own
light-to-dark gradients kept.

The head is not Cloud's: his face is a teenager's (a small chin, no nose to speak of, eyes
a third of the face), and no hair on it makes it a man of thirty-eight. FF7's adult face is
Cid's, on the same skeleton joint: a jaw, a nose with a bridge, smaller eyes under a brow,
and FF7's own eye and mouth polygons. Cid's head becomes Jerry's:

* off come the goggles, the cigarette, the pack in the strap and the stubble polygons;
* the forehead the goggles hid is built, brow to hairline, lit the way FF7 lights a face;
* the eye cell is recoloured (brown iris, a clear white) and Cid's scowl, a brow slanting
  down to a crease by the nose, is replaced by a dark, full, arched brow;
* the mouth cell gets the closed smirk, one corner up (Mikola: "its ok to have a smirk but
  wide teeth grin is too much");
* the square jaw narrows to the chin and the nose is a little longer;
* the hair is built here as a faceted shell from Cid's hairline: the wave over the forehead
  (higher on his left), round over the crown, down to the collar, sideburns where Cid's
  strap ran.

The installed file is the container: its skeleton (the same as Cloud's), clips, weapons (the
microphone stands) and extras stay. HICLOUD, the final duel's model, gets the same head.

Nothing is stored from the disc but the model this writes, as with every other model.
"""
from __future__ import annotations

import argparse
import io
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
from fs7 import intake  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
AX = bp.AXES
PLAIN = "ff7_color"

# stored colours, sRGB (FF7's battle colours are dark; the engine's light lifts them)
SHIRT = (66, 100, 142)
JEANS = (60, 78, 100)                           # T312: the field model's faded denim, not navy
JACKET = (40, 31, 38)                           # T312: the field model's sport coat, a dark aubergine charcoal
LAPEL = (60, 55, 60)                            # its lapels and collar, a greyer shade of it
SNEAKER = (196, 196, 190)
SKIN = (150, 98, 76)
HAIR_DARK, HAIR_LIGHT = (12, 8, 8), (58, 40, 31)
BELT = (24, 16, 12)


# -- reading FF7's models --------------------------------------------------------------------

def ff7_model(tmp: Path, name: str) -> fp.Glb:
    from fs7 import battlemodel as bm, config
    from fs7.disc import Disc
    disc = Disc.open(config.base_bin(1))
    try:
        return fp.Glb(bm.export(bm.load(disc, name), tmp, glb=True, animations=False))
    finally:
        disc.close()


def read(g: fp.Glb, name: str, axes=None) -> fp.Soup:
    """A node's triangles; FF7's textured primitives carry no colours or normals."""
    parts = []
    for p in g.doc["meshes"][g.node(name)["mesh"]]["primitives"]:
        at = p["attributes"]
        idx = g._acc(p["indices"]).reshape(-1, 3).astype(int)
        pos = g._acc(at["POSITION"]).astype(float)
        nrm = g._acc(at["NORMAL"]).astype(float) if "NORMAL" in at else np.zeros_like(pos)
        col = g._acc(at["COLOR_0"])[:, :3].astype(float) if "COLOR_0" in at else np.ones_like(pos)
        uv = g._acc(at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else np.zeros((len(pos), 2))
        if axes is not None:
            pos, nrm = pos @ axes.T, nrm @ axes.T
        mat = np.full(len(idx), g.doc["materials"][p["material"]]["name"], object)
        parts.append(fp.Soup(pos[idx], nrm[idx], col[idx], uv[idx], mat))
    s = fp.Soup.join(parts)
    s.nrm = np.repeat(s.normal[:, None], 3, 1)
    return s


# -- colour ---------------------------------------------------------------------------------

def linear(srgb: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(srgb, float) / 255, 0, 1)
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def repaint(s: fp.Soup, sel: np.ndarray, colour, keep: float = .75, lo: float = .55, hi: float = 1.45) -> None:
    """Triangles `sel` in `colour`, each corner as much lighter or darker than the part's middle as
    FF7 shaded it (`keep` = how much of that gradient stays)."""
    if not sel.any():
        return
    was = intake.linear_to_srgb(s.col[sel]) * 255
    lum = was.mean(-1)
    mid = max(float(np.median(lum)), 1.0)
    f = np.clip((np.maximum(lum, 1) / mid) ** keep, lo, hi)
    s.col[sel] = linear(np.asarray(colour, float) * f[..., None])


def mirror(s: fp.Soup) -> fp.Soup:
    """The part for the other side of the body: x negated, winding turned."""
    pos, nrm = s.pos * [-1, 1, 1], s.nrm * [-1, 1, 1]
    order = [0, 2, 1]
    return fp.Soup(pos[:, order], nrm[:, order], s.col[:, order], s.uv[:, order], s.mat.copy())


def slim(s: fp.Soup, x: float, y: float) -> None:
    """Across the bone only (a battle mesh's z runs along its bone)."""
    s.pos = s.pos * [x, y, 1.0]


# -- the head --------------------------------------------------------------------------------

# Cid's head, face frame (x across, y up, z out of the face), metres, before HEAD_SCALE.
HEAD_SOURCE = "CID"
HEAD_SCALE = 1.10                               # Cid's head on Cloud's body: Cloud's own is taller (his hair)
HEAD_AT = (0.0, -0.004, 0.0)                    # and where its neck sits on Cloud's joint
SKULL = np.array([0.0, 0.15, 0.02])
EYE_EASE = .8                                   # how much of the shadow round Cid's eyes goes
JAW = .14                                       # how much narrower the face gets towards the chin
# the forehead Cid's goggles hid, right half (x >= 0), rows from the brow up to the hairline
BROW = [(0.000, 0.137, 0.158), (0.031, 0.131, 0.158), (0.061, 0.121, 0.148), (0.084, 0.121, 0.131)]
MID = [(0.000, 0.166, 0.163), (0.036, 0.164, 0.159), (0.068, 0.158, 0.143), (0.090, 0.150, 0.114)]
LINE = [(0.000, 0.188, 0.147), (0.043, 0.192, 0.138), (0.084, 0.188, 0.108), (0.096, 0.170, 0.084)]      # lower than Cid's: Jerry's hair comes down over it
TEMPLE = (0.094, 0.137, 0.094)
CHEEK_TOP = (0.090, 0.125, 0.096)               # the corner of Cid's cheek under the temple
ROW_SHADE = (.92, 1.04, .86)                    # the brow, the round of the forehead, under the hair
SIDE_LIGHT = 1.3                                # FF7 lights Cid's face from his left: per metre across
# the hair: where it meets the head, right half, from the middle of the forehead round to the nape
HAIR_C = np.array([0.0, 0.165, 0.020])          # the middle of the hair mass
HAIR_RX, HAIR_UP, HAIR_DOWN, HAIR_FRONT, HAIR_BACK = .136, .140, .135, .160, .128
HAIRLINE = [*LINE, (0.117, 0.137, 0.037),
            (0.094, 0.109, -0.010), (0.090, 0.086, 0.000), (0.047, 0.039, -0.045), (0.000, 0.036, -0.052)]
HAIR_STANDS = (.45, .50, .42, .30, .22, .28, .36, .36, .36)      # how far off the head the hair starts, per hairline point
HAIR_ROWS = (0.0, .30, .56, .80)
# in front of the ear, where Cid's strap ran: a sideburn (right side)
SIDEBURN = [((.096, .170, .084), (.094, .137, .094), (.117, .137, .037)), ((.094, .137, .094), (.090, .125, .096), (.107, .113, .057)),
            ((.094, .137, .094), (.107, .113, .057), (.117, .137, .037)), ((.107, .113, .057), (.096, .111, .049), (.117, .137, .037))]


def classes(s: fp.Soup) -> dict[str, np.ndarray]:
    """What each triangle of Cid's head is."""
    c = s.srgb.mean(1)
    rg, gb, lum = c[:, 0] / np.maximum(c[:, 1], 1), c[:, 1] / np.maximum(c[:, 2], 1), c.mean(1)
    cen = s.pos.mean(1)
    plain = s.mat == PLAIN
    hair_ = plain & (rg < 1.34) & (gb > 1.65)                                              # blond
    skinlike = (gb > 1.12) & (gb < 1.75) & (rg > 1.25) & (rg < 1.75)
    cigarette = plain & ~hair_ & (cen[:, 0] < -.018) & (cen[:, 0] > -.07) & (cen[:, 1] > .010) & (cen[:, 1] < .026) & \
        (cen[:, 2] > .115) & ~(skinlike & (lum > 80))
    # goggles: everything in front above the brow (there is no forehead under them), their dark straps at the
    # temples, the lens corners that stand out beside the brow
    goggles = plain & ~hair_ & (cen[:, 2] > .09) & ((cen[:, 1] > .14) | ((cen[:, 1] > .128) & ~skinlike) |
                                                   ((cen[:, 1] > .128) & (np.abs(cen[:, 0]) > .085) & (lum < 60)))
    goggles |= plain & ~hair_ & (s.pos[..., 2].max(1) > .165) & (cen[:, 1] > .11)
    goggles &= ~cigarette
    pack = plain & ~hair_ & ~goggles & (cen[:, 0] > .085) & (cen[:, 1] > .12) & (cen[:, 2] > -.01) & ~(skinlike & (lum > 70))
    return {"hair": hair_, "cigarette": cigarette, "goggles": goggles, "pack": pack, "eyes": s.mat == "ff7_tex_pal0",
            "mouth": s.mat == "ff7_tex_pal1", "stubble": s.mat == "ff7_tex_pal2"}


def facets(tris, cols, centre) -> fp.Soup:
    """Flat triangles with per-corner sRGB colours, turned to face away from `centre`."""
    pos, col = np.array(tris, float), np.array(cols, float)
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    flip = (n * (pos.mean(1) - centre)).sum(1) < 0
    pos[flip], col[flip] = pos[flip][:, [0, 2, 1]], col[flip][:, [0, 2, 1]]
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    return fp.Soup(pos, np.repeat(n[:, None], 3, 1), linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


def forehead(base) -> fp.Soup:
    """Brow to hairline: 30 triangles, darker at the brow and under the hair, one side lighter as on FF7's faces."""
    rows = [BROW, MID, LINE]
    tris, cols = [], []

    def colour(p, k):
        return np.clip(np.asarray(base, float) * ROW_SHADE[k] * (1 + SIDE_LIGHT * p[0]), 0, 255)

    for sign in (1, -1):
        def m(p):
            return (p[0] * sign, p[1], p[2])
        for k in range(2):
            a, b = rows[k], rows[k + 1]
            for i in range(3):
                q = [(m(a[i]), k), (m(a[i + 1]), k), (m(b[i + 1]), k + 1), (m(b[i]), k + 1)]
                for t in ((0, 1, 2), (0, 2, 3)):
                    tris.append([q[j][0] for j in t])
                    cols.append([colour(*q[j]) for j in t])
        t = m(TEMPLE)
        for a, ka, b, kb in ((BROW[3], 0, MID[3], 1), (MID[3], 1, LINE[3], 2), (BROW[3], 0, CHEEK_TOP, 0)):
            tris.append([m(a), t, m(b)])
            cols.append([colour(m(a), ka), colour(t, 0) * .9, colour(m(b), kb) * (.9 if b is CHEEK_TOP else 1)])
    return facets(tris, cols, SKULL)


def sideburns(colour=HAIR_DARK) -> fp.Soup:
    tris = [[(x * sign, y, z) for x, y, z in t] for sign in (1, -1) for t in SIDEBURN]
    cols = [[np.asarray(colour, float) * (1.6 if v[1] > .13 else 1.1) for v in t] for t in tris]
    return facets(tris, cols, SKULL)


def hair() -> fp.Soup:
    """Jerry's hair: a full, dark head of it, a wave standing over the forehead (higher on his left), round over
    the crown, down to the collar behind. A closed shell of 144 facets on the hairline."""
    n = 16
    edge = []
    for i in range(n):
        x, y, z = HAIRLINE[i if i <= 8 else 16 - i]
        edge.append(np.array([x if i <= 8 else -x, y, z]))
    up = np.array([0.0, 1.0, -0.06])

    def outer(d):
        d = d / np.linalg.norm(d)
        r = np.array([HAIR_RX, HAIR_UP if d[1] > 0 else HAIR_DOWN, HAIR_FRONT if d[2] > 0 else HAIR_BACK])
        return HAIR_C + d / np.sqrt(((d / r) ** 2).sum())

    rows = [edge]
    for j, f in enumerate(HAIR_ROWS):
        ring = []
        for i, e in enumerate(edge):
            k = min(i, n - i)                               # 0 in front .. 8 behind
            d0 = (e - HAIR_C) / np.linalg.norm(e - HAIR_C)
            p = outer((1 - f) * d0 + f * up)
            if j == 0:                                      # the lip: the hair standing off the head where it starts
                p = e + (p - e) * HAIR_STANDS[k]
            if k <= 2:                                      # the wave over the forehead
                lift = (1.0, .85, .35)[k] * (1.15 if i <= 8 else .85)
                p = p + np.array([0, .026, .030]) * lift * (1 - .5 * f)
            lock = .008 * (1 if (i + j) % 2 else -1) * (0 if j == 0 and k <= 3 else 1)      # locks: every other point out
            ring.append(p + (p - HAIR_C) / np.linalg.norm(p - HAIR_C) * lock)
        rows.append(ring)
    crown = HAIR_C + np.array([0, HAIR_UP - .006, -.012])           # a round crown, not a point
    tris = []
    for a, b in zip(rows, rows[1:]):
        for i in range(n):
            k = (i + 1) % n
            tris += [(a[i], a[k], b[k]), (a[i], b[k], b[i])]
    for i in range(n):
        tris.append((rows[-1][i], rows[-1][(i + 1) % n], crown))
    pos = np.array(tris)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    out = (nrm * (pos.mean(1) - HAIR_C)).sum(1) < 0
    pos[out] = pos[out][:, [0, 2, 1]]
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-9)
    light = np.array([.25, .80, .55])
    light /= np.linalg.norm(light)
    d = pos - HAIR_C
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    shade = np.clip(.35 * (d @ light) + .65 * (nrm @ light)[:, None], 0, 1) ** 1.5       # baked, as FF7's hair is
    col = np.asarray(HAIR_DARK, float) + (np.asarray(HAIR_LIGHT, float) - HAIR_DARK) * shade[..., None]
    return fp.Soup(pos, np.repeat(nrm[:, None], 3, 1), linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


# Cid's eye cell, its colours as FF7 stores them -> Jerry's
EYE_TONES = {(0, 8, 33): (22, 11, 6), (0, 33, 90): (48, 26, 12), (8, 66, 148): (78, 44, 20), (16, 82, 181): (98, 58, 26),   # iris
             (173, 148, 115): (176, 164, 148), (189, 173, 115): (200, 190, 172), (123, 99, 74): (140, 122, 106)}             # the white
BROW_TAN = ((107, 74, 24), (148, 115, 57))
LASH, BROW_DARK, LINE_SOFT = (16, 8, 0, 255), (49, 24, 16, 255), (107, 82, 74, 255)       # colours the cell already has
CELL = 64


def eye_base(ff7: Image.Image, tones: dict | None = None) -> Image.Image:
    """Cid's eye cell (one eye, the nose at the left edge) without Cid's scowl: the tan brow, its outline and the
    crease by the nose are gone, the iris and the white take `tones` (EYE_TONES: brown), and the part of the
    upper lid the brow covered is drawn in. The character's own brow goes on top (eye_cell, george_ff7...)."""
    a = np.asarray(ff7.convert("RGBA")).copy()
    rgb = a[..., :3].astype(int)
    seen = a[..., 3] > 0
    for tan in BROW_TAN:
        a[(np.abs(rgb - tan).sum(-1) < 12) & seen] = 0
    line = seen & (rgb.sum(-1) < 110)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    a[line & ((yy <= 18) | ((xx <= 12) & (yy <= 23)))] = 0        # the old brow's outline; the scowl's crease by the nose
    for src, dst in (tones or EYE_TONES).items():
        a[(np.abs(rgb - src).sum(-1) < 10) & (a[..., 3] > 0), :3] = dst
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    d.line([(24, 22), (19, 24), (16, 26), (14, 27), (13, 29)], fill=LASH, width=1)       # the lid the old brow covered
    d.line([(23, 23), (19, 25), (16, 27)], fill=LASH, width=1)
    return img


def eye_cell(ff7: Image.Image) -> Image.Image:
    """Jerry's eye cell: brown iris, a clear white, and a dark, full, arched brow for Cid's scowl."""
    img = eye_base(ff7)
    d = ImageDraw.Draw(img)
    arch = [(8, 15), (14, 12), (22, 10), (34, 9), (45, 11), (53, 15)]
    d.line(arch, fill=BROW_DARK, width=4)
    d.line([(x, y + 2) for x, y in arch[:5]], fill=BROW_DARK, width=2)
    d.line([(x, y - 2) for x, y in arch[1:4]], fill=LASH, width=1)
    return img


def mouth_cell() -> Image.Image:
    """The closed smirk, one corner up, for Cid's six mouth polygons."""
    img = Image.new("RGBA", (CELL, CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.line([(11, 22), (18, 24), (32, 25), (43, 23), (50, 19)], fill=BROW_DARK, width=1)
    d.line([(19, 25), (32, 26), (42, 24)], fill=BROW_DARK, width=1)
    d.line([(51, 16), (53, 19), (52, 22)], fill=LINE_SOFT, width=1)                      # the crease at the raised corner
    d.line([(10, 20), (10, 23)], fill=LINE_SOFT, width=1)
    d.line([(25, 31), (38, 31)], fill=LINE_SOFT, width=1)                                # under the lower lip
    return img


def cid_face(cid: fp.Glb, jaw: float = JAW, nose: tuple[float, float] = (.006, .003), strap=HAIR_DARK):
    """Cid's head without what is Cid's (goggles, cigarette, pack, stubble, his hair): the skin, his eye
    polygons, his mouth polygons, the face's mean skin colour, and what each of his triangles was.
    `jaw`: how much narrower (or, negative, wider) the face gets towards the chin; `nose`: how far the tip
    moves forward and down; `strap`: the colour of the strap round the back of his head (under hair now)."""
    s = read(cid, "bone03_mesh", AX)
    k = classes(s)
    gone = np.zeros(len(s), bool)
    for name in k:
        gone |= k[name]
    skin = s.take(~gone)
    cen = skin.pos.mean(1)
    base = skin.srgb[(cen[:, 2] > .1) & (cen[:, 1] < .08)].reshape(-1, 3).mean(0) * 1.06
    # the shadow Cid's goggles and scowl threw round the eyes, eased
    # (per corner, by where the corner is, so polygons that share a corner still meet in one colour)
    q = skin.pos

    def ramp(v, lo, hi):
        t = np.clip((v - lo) / (hi - lo), 0, 1)
        return t * t * (3 - 2 * t)

    w = EYE_EASE * ramp(q[..., 1], .070, .095) * (1 - ramp(q[..., 1], .140, .158)) * ramp(q[..., 2], .095, .125)
    c = skin.srgb
    skin.col = linear(c + (base * (1 + SIDE_LIGHT * q[..., 0:1]) * .95 - c) * w[..., None])
    # the strap round the back of Cid's head: under the hair now
    strap_at = (skin.srgb.mean((1, 2)) < 40) & (cen[:, 2] < 0) & (cen[:, 1] > .05)
    repaint(skin, strap_at, strap, keep=.3)
    p = skin.pos
    tip = (np.abs(p[..., 0]) < .012) & (p[..., 2] > .15) & (p[..., 1] < .06)              # a longer nose
    p[..., 2] = np.where(tip, p[..., 2] + nose[0], p[..., 2])
    p[..., 1] = np.where(tip, p[..., 1] - nose[1], p[..., 1])
    eyes, mouth = s.take(k["eyes"]), s.take(k["mouth"])
    for part in (skin, eyes, mouth):                                                     # the jaw, narrower to the chin
        q = part.pos
        q[..., 0] *= 1 - jaw * np.clip((.07 - q[..., 1]) / .10, 0, 1) * np.clip(q[..., 2] / .06, 0, 1)
    return skin, eyes, mouth, base, k


def face_texture(cid: fp.Glb, eyes: fp.Soup, mouth: fp.Soup, eye: Image.Image, lips: Image.Image, size, bank, tex: str,
                 colours: int) -> bytes:
    """Cid's eye and mouth polygons pointed at a texture of `size` (the container's) with the eye cell at its
    left and the mouth cell next to it, as in Cid's own; the texture, indexed."""
    was = np.array(cid.image("ff7_tex_pal1").size, float)
    for part in (eyes, mouth):
        part.uv = part.uv * was / size + bank
        part.mat[:] = tex
    art = Image.new("RGBA", size, (0, 0, 0, 0))
    art.paste(eye, (0, 0))
    art.paste(lips, (CELL, 0))
    return bp.indexed(art, colours)


def eye_source(cid: fp.Glb) -> Image.Image:
    return cid.image("ff7_tex_pal1").convert("RGBA").crop((0, 0, CELL, CELL))


def head(cid: fp.Glb, size: tuple[int, int], bank=(0.0, 0.0), tex: str = "ff7_tex_pal1", colours: int = 16):
    """Jerry's head from Cid's, its texture (`size`, the container's) and a report."""
    skin, eyes, mouth, base, k = cid_face(cid)
    texture = face_texture(cid, eyes, mouth, eye_cell(eye_source(cid)), mouth_cell(), size, bank, tex, colours)
    parts = [skin, forehead(base), sideburns(), eyes, mouth, hair()]
    out = fp.Soup.join(parts)
    out.pos = out.pos * HEAD_SCALE + HEAD_AT
    report = {"head_source": HEAD_SOURCE, "head_scale": HEAD_SCALE, "face_triangles": len(skin) + 30,
              "textured_polygons": len(eyes) + len(mouth), "hair_triangles": len(parts[-1]) + len(parts[2]),
              "removed": {name: int(v.sum()) for name, v in k.items() if name not in ("eyes", "mouth")},
              "uv_bank": [float(v) for v in bank]}
    return out, texture, report


# -- the jacket (T312) ------------------------------------------------------------------------
#
# Mikola, 2026-11-14: "the big problem is he isn't wearing a jacket in combat. the face and other elements look
# fine, but the clothes don't match" (his field model). The field Jerry wears an open sport coat, a dark aubergine
# charcoal, over the blue shirt: the shirt shows as a narrow strip down the front that opens into a V at the
# collar, greyer lapels either side of the V, sleeves to the wrist, the coat ending a hand below the belt, faded
# jeans and pale sneakers under it. Here that is Cloud's own chest and arms repainted (the opening and the lapels
# cut into the chest's front polygons along planes), and a short coat skirt built on the pelvis bone.
#
# Chest frame (the glTF node's): x across, -y forward (FWD), z up the spine from the chest joint. Pelvis frame:
# the same axes, z from the hip joints' level.

OPENING = ((-.05, .016), (.16, .022), (.33, .078))     # the shirt between the coat's fronts: half-width by height
LAPEL_LINE = ((.085, .022), (.33, .132))                # the lapels' outer edge (above where it meets the opening)
COLLAR_Z = .305                                         # above this, behind the neck: the coat's collar, a thin band
CHEST_SLIM, UPPER_SLEEVE, FORE_SLEEVE = .97, .95, .92   # the coat a little fuller than the shirt was (.94, .90)
SKIRT_RINGS = ((.060, 1.00), (.005, 1.10), (-.062, 1.15))   # pelvis z, and how far outside the hips' outline
# T406 (Mikola: "jerry's shirt has z-fighting issues with his pants"): the chest's lowest corners sit at pelvis
# z .045 in the stance. Everything of the pelvis above that is under the chest, so the PS1's per-polygon sort
# swapped the shirt strip with the belt and jeans behind it, and the chest's coat with the skirt's top ring, frame
# by frame. The skirt now starts at .060 and the jeans/belt seen through the coat's opening stop at WAIST_TOP:
# about a centimetre of overlap left for the spine to bend, no wide coplanar band.
WAIST_TOP = .056
# CLOUD's chest (148 triangles) already has a narrow strip down the sternum and a V at the neck in FF7's
# polygons: coloured whole they read as the opening and the lapels, at no cost in the party's shared GPU buffer
# (cuts there cost +3.7 KB of packets). HICLOUD's (536, fine and irregular) comes out jagged uncut; it is alone
# with Newman in the final duel and has the file room, so its front is cut.
CUT_CHEST = {"CLOUD": False, "HICLOUD": True}
CUT_SNAP = .004                                          # a corner this near a cut moves onto it: no slivers
SKIRT_SEGMENTS = 12                                      # round the body, front to front
SKIRT_GAP = .020                                         # half the opening between the coat's fronts at the hem
FWD = -1.0                                               # a battle part's glTF frame faces -y
SKIRT_LIGHT = np.array([.25, .55 * FWD, .80]) / np.linalg.norm([.25, .55, .80])     # from above, in front


def cut(s: fp.Soup, normal, offset: float, sel: np.ndarray | None = None, snap: float = 0.0,
        near: np.ndarray | None = None) -> fp.Soup:
    """`s` with the triangles `sel` cut along the plane normal . p = offset into pieces on either side (a
    triangle the plane crosses becomes three); new corners take position, normal, colour and UV from along
    the edge they are on, so FF7's shading carries over the cut. `snap`: corners closer to the plane than
    this (along x; `near`: only these corners) are first moved onto it, every copy of a corner alike, so the
    plane runs through them instead of leaving a sliver beside them (`normal` must have an x part)."""
    normal = np.asarray(normal, float)
    if sel is None:
        sel = np.ones(len(s), bool)
    d = s.pos @ normal - offset                                          # (T, 3)
    if snap:
        move = (np.abs(d) < snap * abs(normal[0])) & (np.ones_like(d, bool) if near is None else near)
        s = fp.Soup(s.pos.copy(), s.nrm, s.col, s.uv, s.mat)
        s.pos[..., 0] -= np.where(move, d / normal[0], 0.0)
        d = np.where(move, 0.0, d)
    eps = 1e-7
    crossing = sel & (d.max(1) > eps) & (d.min(1) < -eps)
    keep = s.take(~crossing)
    pieces = {k: [] for k in ("pos", "nrm", "col", "uv", "mat")}
    for t in np.nonzero(crossing)[0]:
        corners = [{"pos": s.pos[t, i], "nrm": s.nrm[t, i], "col": s.col[t, i], "uv": s.uv[t, i]} for i in range(3)]
        dist = d[t]
        lo, hi = [], []
        for i in range(3):
            j = (i + 1) % 3
            a, b, da, db = corners[i], corners[j], dist[i], dist[j]
            if da <= eps:
                lo.append(a)
            if da >= -eps:
                hi.append(a)
            if (da < -eps and db > eps) or (da > eps and db < -eps):
                f = da / (da - db)
                m = {k: a[k] + (b[k] - a[k]) * f for k in a}
                lo.append(m)
                hi.append(m)
        for poly in (lo, hi):
            for k in range(1, len(poly) - 1):                             # a fan keeps the winding
                tri = (poly[0], poly[k], poly[k + 1])
                for key in ("pos", "nrm", "col", "uv"):
                    pieces[key].append(np.array([c[key] for c in tri]))
                pieces["mat"].append(s.mat[t])
    if not pieces["pos"]:
        return keep
    new = fp.Soup(*(np.array(pieces[k]) for k in ("pos", "nrm", "col", "uv")), np.array(pieces["mat"], object))
    area = np.linalg.norm(np.cross(new.pos[:, 1] - new.pos[:, 0], new.pos[:, 2] - new.pos[:, 0]), axis=1)
    return fp.Soup.join([keep, new.take(area > 1e-9)])


def _edge(line, z):
    """Half-width of a polyline of (z, half-width) points at heights z (held level past its ends)."""
    zs, ws = np.array(line).T
    return np.interp(z, zs, ws)


def jacket_chest(chest: fp.Soup, cuts: bool) -> tuple[fp.Soup, dict]:
    """Cloud's chest as the coat's body: the shirt between its open fronts, the lapels, the collar behind.
    `cuts`: cut the chest's front polygons along the opening and the lapels (CUT_CHEST) before colouring; without,
    each polygon takes the colour of where its middle is."""
    front = lambda s: (FWD * s.pos[..., 1].mean(1) > 0) & (FWD * s.normal[:, 1] > .05)       # noqa: E731
    for line in (OPENING, LAPEL_LINE) if cuts else ():
        for (z0, w0), (z1, w1) in zip(line, line[1:]):
            k = (w1 - w0) / (z1 - z0)
            for side in (1, -1):
                span = (chest.pos[..., 2].max(1) >= z0 - .02) & (chest.pos[..., 2].min(1) <= z1 + .02)
                near = (chest.pos[..., 2] > z0 - .02) & (chest.pos[..., 2] < z1 + .02) & (FWD * chest.pos[..., 1] > 0)
                chest = cut(chest, (side, 0, -k), w0 - k * z0, front(chest) & span, snap=CUT_SNAP, near=near)
    cen = chest.pos.mean(1)
    ax, z = np.abs(cen[:, 0]), cen[:, 2]
    f = front(chest)
    shirt = f & (ax < _edge(OPENING, z))
    lapel = f & ~shirt & (ax < _edge(LAPEL_LINE, z)) & (z > LAPEL_LINE[0][0])
    collar = ~f & (z > COLLAR_Z) & (FWD * cen[:, 1] < .03)
    coat = ~(shirt | lapel | collar)
    back = coat & (FWD * cen[:, 1] < 0)
    repaint(chest, coat & ~back, JACKET, keep=.42, lo=.6, hi=1.35)
    repaint(chest, back, JACKET, keep=.15, lo=.95, hi=1.1)      # nearly flat: Cloud's harness straps stood out as lines
    repaint(chest, shirt, SHIRT, keep=.3, hi=1.2)
    repaint(chest, lapel | collar, LAPEL, keep=.35, lo=.7, hi=1.25)
    return chest, {"shirt": int(shirt.sum()), "lapels": int(lapel.sum()), "collar": int(collar.sum()),
                   "coat": int(coat.sum())}


def _support(pts: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """How far the points reach in each direction round the z axis (0 = forward)."""
    d = np.stack([np.sin(angles), FWD * np.cos(angles)], 1)
    return (pts[:, :2] @ d.T).max(0)


def coat_skirt(hips: fp.Soup) -> tuple[fp.Soup, fp.Soup]:
    """The coat below the chest: a short skirt round the pelvis from inside the chest's hem to a hand below the
    belt, hanging straight from the hips and a little out at the hem, open at the front where the shirt strip
    runs. Rides the pelvis, so the legs swing under it. Returns the skirt and the visible jeans and belt."""
    p = hips.pos.reshape(-1, 3)
    radius = np.hypot(p[:, 0], p[:, 1]).max()
    gap = 2 * np.arcsin(SKIRT_GAP / radius)
    ang = np.linspace(gap, 2 * np.pi - gap, SKIRT_SEGMENTS + 1)
    below = p[p[:, 2] < SKIRT_RINGS[0][0] - .02]
    widest = _support(below, ang)
    rings = []
    for z, out in SKIRT_RINGS:
        near = p[np.abs(p[:, 2] - z) < .03]
        r = _support(near, ang) if z > SKIRT_RINGS[1][0] else widest
        r = r * out
        rings.append(np.stack([np.sin(ang) * r, FWD * np.cos(ang) * r, np.full_like(ang, z)], 1))
    tris = []
    for a, b in zip(rings, rings[1:]):
        for i in range(SKIRT_SEGMENTS):
            tris += [(a[i], b[i], b[i + 1]), (a[i], b[i + 1], a[i + 1])]
    pos = np.array(tris)
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    c = pos.mean(1)
    flip = (n[:, :2] * c[:, :2]).sum(1) < 0                                   # face out from the body
    pos[flip] = pos[flip][:, [0, 2, 1]]
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    # FF7's gradient baked per corner: light from above and in front, the hem in its own shadow
    radial = pos.copy()
    radial[..., 2] = 0
    radial = radial / np.linalg.norm(radial, axis=2, keepdims=True).clip(1e-9) * .8 + n[:, None] * .2
    lit = np.clip(radial @ SKIRT_LIGHT, 0, 1)
    hem = np.clip((pos[..., 2] - SKIRT_RINGS[-1][0]) / (SKIRT_RINGS[0][0] - SKIRT_RINGS[-1][0]), 0, 1)
    shade = (.92 + .26 * lit) * (.90 + .10 * hem)      # as light as the coat above it, behind too
    col = np.clip(np.asarray(JACKET, float) * shade[..., None], 0, 255)
    skirt = fp.Soup(pos, np.repeat(n[:, None], 3, 1), linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))
    # A large jeans polygon inside the coat can still win the PSX depth
    # sort over the hem. Keep only what shows below the hem or through the
    # opening. Split at the two sides of the opening and the actual hem.
    hem_z = SKIRT_RINGS[-1][0]
    trimmed = cut(hips, (0, 0, 1), hem_z)
    front = trimmed.pos[..., 1].mean(1) * FWD > 0
    above = trimmed.pos[..., 2].mean(1) > hem_z
    bottom = trimmed.take(~above)
    opening = trimmed.take(above & front)
    opening = cut(opening, (0, 0, 1), WAIST_TOP)
    opening = opening.take(opening.pos[..., 2].mean(1) < WAIST_TOP)
    for side in (-1, 1):
        # The coat's edges are radial planes through the pelvis axis.
        opening = cut(opening, (side, -FWD * np.tan(gap), 0), 0)
        c = opening.pos.mean(1)
        opening = opening.take(side * c[:, 0] <= FWD * c[:, 1] * np.tan(gap) + 1e-7)
    return skirt, fp.Soup.join([bottom, opening])


# -- the body --------------------------------------------------------------------------------

def body(cloud: fp.Glb, report: dict | None = None, source: str = "CLOUD") -> dict[str, fp.Soup]:
    out = {}
    report = {} if report is None else report
    hips = read(cloud, "bone01_mesh")
    repaint(hips, np.ones(len(hips), bool), JEANS)
    top = hips.pos[..., 2].mean(1) > np.percentile(hips.pos[..., 2], 82)        # the waistband: a belt
    repaint(hips, top, BELT, keep=.4)
    slim(hips, .94, .94)
    skirt, visible = coat_skirt(hips)
    out["bone01_mesh"] = fp.Soup.join([visible, skirt])
    chest = read(cloud, "bone02_mesh")
    chest = chest.take(chest.mat == PLAIN)                        # HICLOUD: the emblem on the strap is textured
    slim(chest, CHEST_SLIM, CHEST_SLIM)
    chest, regions = jacket_chest(chest, CUT_CHEST[source])
    out["bone02_mesh"] = chest
    # arms: Cloud's bare left arm, as the coat's sleeves, on both sides (his right wears the pauldron and a bracer)
    for (left, right), fat in ((("bone11_mesh", "bone06_mesh"), UPPER_SLEEVE), (("bone12_mesh", "bone07_mesh"), FORE_SLEEVE)):
        arm = read(cloud, left)
        repaint(arm, np.ones(len(arm), bool), JACKET, keep=.5, lo=.6, hi=1.35)
        slim(arm, fat, fat)
        out[left] = arm
        out[right] = mirror(arm)
    report["jacket"] = {"chest": regions, "skirt_triangles": len(skirt), "visible_hips": len(visible)}
    for hand in ("bone13_mesh", "bone08_mesh"):
        h = read(cloud, hand)
        repaint(h, np.ones(len(h), bool), SKIN, keep=.6)
        out[hand] = h
    for thigh, shin, foot, toe in (("bone15_mesh", "bone16_mesh", "bone17_mesh", "bone18_mesh"),
                                  ("bone20_mesh", "bone21_mesh", "bone22_mesh", "bone23_mesh")):
        t, sh = read(cloud, thigh), read(cloud, shin)
        repaint(t, np.ones(len(t), bool), JEANS)
        repaint(sh, np.ones(len(sh), bool), JEANS)
        slim(t, .86, .86)
        # At the hip the thigh pivots under the coat. Give that joint a
        # short packet of its own so the depth of the knee cannot put a
        # long blue triangle in front of the hem in the casting pose.
        cuff = 41 / 512  # HICLOUD already has a complete ring here
        t = cut(t, (0, 0, 1), cuff)
        tuck = .65 + .35 * np.clip(t.pos[..., 2] / cuff, 0, 1)
        t.pos[..., :2] *= tuck[..., None]
        slim(sh, .82, .82)
        out[thigh], out[shin] = t, sh
        for part in (foot, toe):
            f = read(cloud, part)
            repaint(f, np.ones(len(f), bool), SNEAKER, keep=.5, lo=.7, hi=1.2)
            out[part] = f
    return out


def build(container: Path, out: Path, source: str = "CLOUD") -> dict:
    g = fp.Glb(container)
    with tempfile.TemporaryDirectory() as tmp:
        cloud = ff7_model(Path(tmp), source)
        dress: dict = {}
        parts = body(cloud, dress, source)
        # the container's texture is Cloud's: its size, its material, the 256-colour one's U+1 page bank
        was = read(cloud, "bone03_mesh", AX)
        hi = "ff7_tex_pal1" not in set(was.mat)
        tex = "ff7_tex_pal0" if hi else "ff7_tex_pal1"
        bank = np.floor(was.uv[was.mat == tex].reshape(-1, 2).min(0))
        head_soup, texture, report = head(ff7_model(Path(tmp), HEAD_SOURCE), cloud.image(tex).size, bank, tex, 256 if hi else 16)
    report = {"recipe": "mod/graphics/source/models/jerry_ff7.py", "ff7_source": source, "container_sha256": g.sha,
              **report, **dress, "parts": {}}
    for name, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(name, s, plain=(PLAIN,))
        report["parts"][name] = len(s)
    g.material(tex, None, texture)
    g.set_soup("bone03_mesh", head_soup, AX, plain=(PLAIN,))
    report["parts"]["bone03_mesh"] = len(head_soup)
    report["triangles"] = sum(report["parts"].values())
    extras = g.doc.setdefault("extras", {})
    for stale in ("fs7_battle_face_pass", "fs7_battle_likeness", "fs7_battle_proportions", "fs7_cleanup"):
        extras.pop(stale, None)                    # passes on the body this replaces
    extras["fs7_jerry_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="*", default=["CLOUD", "HICLOUD"])
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    for m in a.models:
        src = BATTLE / m / f"{m}.glb"
        print(m, json.dumps(build(src, (a.out / f"{m}.glb") if a.out else src, m)))


if __name__ == "__main__":
    main()

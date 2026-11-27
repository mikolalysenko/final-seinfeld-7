"""Uncle Leo's battle models rebuilt on FF7's own models: Hojo's body, Cid's head (T233).

    uv run python mod/graphics/source/models/uncle_leo_ff7.py            # VINSENT, VINSENT2, VINSENT3 in place
    uv run python mod/graphics/source/models/uncle_leo_ff7.py --out DIR

Mikola, 2026-11-11: "george looks great, but kramer and elaine seem the same, no changes to
battle model … we need to give the same treatment to all the player character models and
all the transformations for uncle leo." Earlier, on this model: "uncle leo has a lot of
glitchy polygons", "a bunch of glitchy polygons and noise around his neck".

The model before was the kit's (T168): Vincent's own polygons recoloured, his mantle collar
as a scarf, the four cape chains as a brown cloak that trailed behind him, his claw and his
pointed boots, and a sculpted head with Vincent's red eye picture on it.

References: the show stills in $FS7_WORK/art-ref/uncle-leo (NAS, never in git), the concept
sheet mod/graphics/concept/CA-17-uncle-leo.png, and FF7's models read from the base disc when
this runs. What makes him Uncle Leo: a man near seventy; bald on top with grey hair standing
out at the sides and round the back; heavy brows, a big nose, a moustache; a long dark
overcoat with a red scarf, brown trousers, dark shoes.

Body: FF7's Hojo (battle model ENEMY305), polygon for polygon. Of the bodies FF7 has, his is
the one that is already Leo's silhouette: an older man in a long coat with lapels that falls
below the knee, straight trousers and plain shoes. (Vincent's own body is a slim gunman under
a mantle, with a claw and pointed boots; Cid's is a pilot's short jacket, baggy trousers and
boots.) Every part goes on the bone of Leo's skeleton that plays the same role and is scaled
along the bone to the length that skeleton gives it; the chest is fitted to where Leo's
shoulder joints are. FF7 hangs Hojo's coat in three places: panels that ride the thighs and
shins, and two tails behind on bones of their own. Vincent's skeleton has no such bones, so
the tails ride the hips here, as long as the panels. Repainted with FF7's light-to-dark
gradients kept: the coat dark brown, the tie and the shirt at the collar as the red scarf, a
roll of scarf round the neck (built: 16 facets), brown trousers, dark shoes, the hands in
the face's skin.

What was Vincent's goes: the twelve cape strips (the hair chains went in T222). Those bones
carry nothing now.

Head: Cid's face as jerry_ff7.cid_face leaves it (the game's adult face: goggles, cigarette,
pack, stubble and hair off), a longer nose, a jaw that stays broad, a little ruddier; a bald
dome on the hairline in the face's skin; grey hair standing out over the ears and round the
back as facets; FF7's eye polygons with a brown-eyed cell, Leo's heavy grey brows and the
bags under his eyes drawn into it; a closed, friendly mouth in the mouth cell; and his
moustache as eight grey facets over the lip. No painted or polygon eyes, brows or mouths.

The installed files are the containers: skeleton (Vincent's, as the kit shortened it), clips,
weapons and extras stay. All three (one body, three clip and weapon families) get the same
body and head.

Nothing is stored from the disc but the models this writes.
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
import face_pass as fp  # noqa: E402
import jerry_ff7 as jf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODELS = ("VINSENT", "VINSENT2", "VINSENT3")
SOURCE = "ENEMY305"                             # Hojo
HEAD_SOURCE = "CID"
PLAIN = jf.PLAIN
AX = jf.AX

# stored colours, sRGB (the battle engine's light lifts them)
COAT = (58, 40, 34)
SCARF = (146, 28, 26)
TROUSERS = (80, 54, 36)
SHOES = (28, 22, 20)
HAIR_DARK, HAIR_LIGHT = (70, 68, 72), (150, 148, 154)
TACHE_DARK, TACHE_LIGHT = (40, 38, 40), (98, 94, 96)

# Leo's bone -> (Hojo's part, Leo's bone whose offset is the part's length, Hojo's, how much stouter across)
LIMBS = {
    "bone40": ("bone08", "bone41", "bone09", 1.00),          # upper arms
    "bone45": ("bone13", "bone46", "bone14", 1.00),
    "bone41": ("bone09", "bone42", "bone10", 1.00),          # forearms
    "bone46": ("bone14", "bone47", "bone15", 1.00),
    "bone29": ("bone17", "bone30", "bone18", 1.00),          # thighs under the coat's panels
    "bone34": ("bone22", "bone35", "bone23", 1.00),
    "bone30": ("bone18", "bone31", "bone19", 1.00),          # shins: the coat's hem, the trousers
    "bone35": ("bone23", "bone36", "bone24", 1.00),
}
HANDS = {"bone42": "bone10", "bone47": "bone15"}
HAND_SCALE = 0.92
FEET = {"bone31": ("bone19", "bone32", "bone20"), "bone36": ("bone24", "bone37", "bone25")}     # foot: (Hojo's foot, Leo's toe, Hojo's toe)
FOOT_SCALE = 0.82
CHEST, HIPS, HEAD = ("bone01", "bone02"), ("bone27", "bone01"), "bone02"       # (Leo's bone, Hojo's part)
SHOULDERS = (("bone40", "bone45"), ("bone08", "bone13"))                      # upper-arm joints, Leo's and Hojo's
TAILS = ("bone27", "bone28")                    # Hojo's coat tails
CHEST_DEPTH = 1.10
HIP_WIDTH = 1.06
CAPE = tuple(f"bone{i:02d}" for i in (12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26))     # Vincent's cape: nothing rides these now
HAIR_CHAINS = ("bone04", "bone05", "bone06", "bone08", "bone09")              # empty since T222

# -- the head (Cid's face frame, metres, before HEAD_SCALE) ------------------------------------
HEAD_SCALE = jf.HEAD_SCALE                      # Jerry's: the two faces are the same size
NECK = 0.050                                    # Vincent's head joint is level with his shoulders: the head sits this much above it,
COLLAR = 0.012                                  # the coat's collar ends this much above it, and the scarf shows between the two
CAP = 0.4                                       # how much of a sleeve's cap above its shoulder joint stays (the joints are high)
CAP_TAPER = (0.55, 0.07)                        # and how narrow the sleeve is at the joint, widening to full over this length
JAW = .02                                       # the jaw stays broad (Jerry's narrows by .14, George's widens)
NOSE = (.007, .005)                             # a big nose: the tip further out and lower
TONE = (1.16, 1.10, 1.06)                       # ruddier than Cid
DOME_C = np.array([0.0, 0.160, 0.018])
DOME_RX, DOME_UP, DOME_DOWN, DOME_FRONT, DOME_BACK = .112, .106, .130, .132, .110
DOME_ROWS = (.34, .62, .86)
UP = np.array([0.0, 1.0, -0.04])
TUFT_TOP = {4: .52, 5: .50, 6: .46, 7: .42, 8: .40}   # how far up the skull (hairline 0 .. crown 1) the hair ends, from over the ear round to the nape
TUFT_ROWS = (.30, .70, 1.0)                     # where it bulges, as fractions of that
TUFT_OUT = {4: .030, 5: .036, 6: .032, 7: .026, 8: .024}       # how far it stands off the head, from over the ear round to the nape
TUFT_LOCK = .22                                 # every other point further out: curls, not a roll
TACHE = [  # right half: (top, bottom) from under the nose out past the corner of the mouth
    ((0.000, 0.040, 0.147), (0.000, 0.022, 0.146)),
    ((0.024, 0.039, 0.142), (0.026, 0.015, 0.140)),
    ((0.046, 0.024, 0.124), (0.051, 0.004, 0.119)),
]


def _edge():
    out = []
    for i in range(16):
        x, y, z = jf.HAIRLINE[i if i <= 8 else 16 - i]
        out.append(np.array([x if i <= 8 else -x, y, z]))
    return out


def _outer(d):
    d = d / np.linalg.norm(d)
    r = np.array([DOME_RX, DOME_UP if d[1] > 0 else DOME_DOWN, DOME_FRONT if d[2] > 0 else DOME_BACK])
    return DOME_C + d / np.sqrt(((d / r) ** 2).sum())


def _skull(e, f):
    """The point of the skull a fraction `f` of the way from hairline point `e` to the crown."""
    d0 = (e - DOME_C) / np.linalg.norm(e - DOME_C)
    return _outer((1 - f) * d0 + f * UP)


def dome(base) -> fp.Soup:
    """The bald head: 112 facets in the face's skin from the hairline over the crown, lit from above and from
    his left as FF7 lights the face."""
    edge = _edge()
    rows = [edge] + [[_skull(e, f) for e in edge] for f in DOME_ROWS]
    crown = DOME_C + np.array([0, DOME_UP - .002, -.008])
    n = len(edge)
    tris = []
    for a, b in zip(rows, rows[1:]):
        for i in range(n):
            k = (i + 1) % n
            tris += [(a[i], a[k], b[k]), (a[i], b[k], b[i])]
    for i in range(n):
        tris.append((rows[-1][i], rows[-1][(i + 1) % n], crown))
    pos = np.array(tris)
    d = pos - DOME_C
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    light = np.array([.30, .78, .55])
    light /= np.linalg.norm(light)
    shade = .74 + .36 * np.clip(d @ light, -.4, 1)
    cols = np.clip(np.asarray(base, float) * shade[..., None] * (1 + jf.SIDE_LIGHT * .5 * pos[..., 0:1]), 0, 255)
    return jf.facets(tris, cols, DOME_C)


def _shaded(tris, dark, light_colour, power=1.3, floor=0.0) -> fp.Soup:
    pos = np.array(tris)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-9)
    nrm = nrm * np.sign((nrm * (pos.mean(1) - DOME_C)).sum(1))[:, None]
    light = np.array([.25, .80, .55])
    light /= np.linalg.norm(light)
    d = pos - DOME_C
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    shade = floor + (1 - floor) * np.clip(.35 * (d @ light) + .65 * (nrm @ light)[:, None], 0, 1) ** power
    cols = np.asarray(dark, float) + (np.asarray(light_colour, float) - dark) * shade[..., None]
    return jf.facets(tris, cols, DOME_C)


def tufts() -> fp.Soup:
    """The grey hair: from over one ear round the nape to the other, standing well off the head at the sides
    (it is what one sees of his hair from the front), every other point further out; closed onto the skull above."""
    edge = _edge()
    cols = {}
    for i in range(4, 13):
        k = min(i, 16 - i)
        e = edge[i]
        pts = [e]
        for j, f in enumerate(TUFT_ROWS):
            p = _skull(e, f * TUFT_TOP[k])
            if j < 2:
                out = (p - DOME_C) * [1.0, .25, 1.0]
                lock = TUFT_LOCK * (1 if (i + j) % 2 else -1)
                p = p + out / np.linalg.norm(out) * TUFT_OUT[k] * ((1.0, .8)[j] + lock)
            pts.append(p)
        cols[i] = pts
    tris = []
    for i in range(4, 12):
        a, b = cols[i], cols[i + 1]
        for j in range(3):
            tris += [(a[j], b[j], b[j + 1]), (a[j], b[j + 1], a[j + 1])]
    for i in (4, 12):                                               # the ends over the ears
        p = cols[i]
        tris += [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
    return _shaded(tris, HAIR_DARK, HAIR_LIGHT, power=1.0, floor=.2)


def moustache() -> fp.Soup:
    """Eight facets over the upper lip, from under the nose out and down past the corners of the mouth."""
    tris = []
    for sign in (1, -1):
        rows = [[np.array([x * sign, y, z]) for x, y, z in pair] for pair in TACHE]
        for (t0, b0), (t1, b1) in zip(rows, rows[1:]):
            tris += [(t0, b0, b1), (t0, b1, t1)]
    return _shaded(tris, TACHE_DARK, TACHE_LIGHT, power=1.0)


BROW_GREY, BROW_LIGHT = (58, 54, 56, 255), (104, 100, 102, 255)


def eye_cell(ff7: Image.Image) -> Image.Image:
    """Leo's eye cell: brown iris, a clear white, a heavy grey brow that stays level and bristles at its outer
    end, and the bag under the eye."""
    img = jf.eye_base(ff7)
    d = ImageDraw.Draw(img)
    brow = [(6, 17), (16, 15), (28, 14), (40, 15), (50, 17), (57, 21)]
    d.line(brow, fill=BROW_GREY, width=5)
    d.line([(x, y + 2) for x, y in brow[:4]], fill=BROW_GREY, width=2)
    d.line([(x, y - 3) for x, y in brow[1:5]], fill=BROW_LIGHT, width=1)
    for x, y in ((52, 13), (56, 16), (60, 20), (45, 11)):                                 # bristles
        d.point((x, y), fill=BROW_GREY)
    d.line([(15, 42), (24, 45), (36, 46), (46, 43)], fill=jf.LINE_SOFT, width=1)         # the bag under the eye
    return img


def mouth_cell() -> Image.Image:
    """A closed mouth, the corners a little up (he is pleased to see you), creases beside it."""
    img = Image.new("RGBA", (jf.CELL, jf.CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.line([(16, 24), (23, 27), (32, 28), (41, 27), (48, 24)], fill=jf.BROW_DARK, width=1)
    d.line([(24, 28), (32, 29), (40, 28)], fill=jf.BROW_DARK, width=1)
    d.line([(26, 34), (38, 34)], fill=jf.LINE_SOFT, width=1)                             # under the lower lip
    d.line([(9, 20), (7, 27), (9, 33)], fill=jf.LINE_SOFT, width=1)                      # the creases from the nose down
    d.line([(55, 20), (57, 27), (55, 33)], fill=jf.LINE_SOFT, width=1)
    return img


def head(cid: fp.Glb, size, bank, tex: str, colours: int):
    skin, eyes, mouth, base, k = jf.cid_face(cid, jaw=JAW, nose=NOSE, strap=HAIR_DARK)
    strap = skin.srgb.mean((1, 2)) < 40
    skin.col = np.where(strap[:, None, None], skin.col, jf.linear(np.clip(skin.srgb * TONE, 0, 255)))
    base = np.clip(base * TONE, 0, 255)
    texture = jf.face_texture(cid, eyes, mouth, eye_cell(jf.eye_source(cid)), mouth_cell(), size, bank, tex, colours)
    parts = [skin, jf.forehead(base), jf.sideburns(np.asarray(HAIR_DARK) * 1.1), eyes, mouth, dome(base), tufts(), moustache()]
    out = fp.Soup.join(parts)
    out.pos = out.pos * HEAD_SCALE + (0.0, NECK, 0.0)
    report = {"head_source": HEAD_SOURCE, "head_scale": HEAD_SCALE, "face_triangles": len(skin) + len(parts[1]) + len(parts[5]),
              "textured_polygons": len(eyes) + len(mouth), "hair_triangles": len(parts[6]) + len(parts[2]),
              "moustache_triangles": len(parts[7]), "uv_bank": [float(v) for v in bank]}
    return out, texture, report, base


# -- the body --------------------------------------------------------------------------------

def ff7_model(tmp: Path, name: str) -> tuple[fp.Glb, dict[str, np.ndarray]]:
    """An FF7 battle model from the base disc and its stance (FF7's skeletons have no rest pose: where its
    bones are is what the first frame of its first clip says)."""
    from fs7 import battlemodel as bm, config
    from fs7.disc import Disc
    disc = Disc.open(config.base_bin(1))
    try:
        path = bm.export(bm.load(disc, name), tmp, glb=True, animations=True)
    finally:
        disc.close()
    return fp.Glb(path), stance(path)


def stance(path: Path) -> dict[str, np.ndarray]:
    """Bone name -> its bone-to-model matrix (4 x 4) in the first frame of the first clip, in the file's own axes
    and metres (the frame a part's vertices are stored in)."""
    from fs7.preview import gltfmodel
    g = gltfmodel.load(Path(path), "battle")
    mats = g.model.poses(None)[0]
    c = gltfmodel.C
    out = {}
    for i, b in enumerate(g.bones):
        m = np.eye(4)
        m[:3, :3] = c @ mats[i][:3, :3] @ c
        m[:3, 3] = (c @ mats[i][:3, 3]) / gltfmodel.SCALE
        out[f"bone{int(b):02d}"] = m
    return out


def _offset(g: fp.Glb, bone: str) -> float:
    return float(np.linalg.norm(next(n for n in g.doc["nodes"] if n.get("name") == bone).get("translation", [0, 0, 0])))


def _part(g: fp.Glb, bone: str) -> fp.Soup:
    s = jf.read(g, bone + "_mesh")
    return s.take(s.mat == PLAIN)


def _move(s: fp.Soup, m: np.ndarray) -> None:
    s.pos = s.pos @ m[:3, :3].T + m[:3, 3]
    s.nrm = np.repeat(s.normal[:, None], 3, 1)


def _every(s: fp.Soup) -> np.ndarray:
    return np.ones(len(s), bool)


def chest(hojo: fp.Glb, hf: dict, g: fp.Glb, lf: dict) -> tuple[fp.Soup, dict]:
    """Hojo's chest on Leo's chest bone: as wide as Leo's shoulder joints are apart, as tall as they are high,
    and from there up to where the head sits. The coat brown; the tie, the shirt at the collar and the neck
    are the red scarf."""
    s = _part(hojo, CHEST[1])

    def shoulders(frames, bone, arms):
        inv = np.linalg.inv(frames[bone])
        at = np.array([(inv @ frames[a])[:3, 3] for a in arms])
        return float(np.abs(at[:, 0]).mean()), float(at[:, 2].mean())

    lx, lz = shoulders(lf, CHEST[0], SHOULDERS[0])
    hx, hz = shoulders(hf, CHEST[1], SHOULDERS[1])
    top_l, top_h = _offset(g, HEAD) + COLLAR, _offset(hojo, "bone03")
    c = s.srgb.mean(1)
    tie = (c[:, 0] > c[:, 1] * 1.9) & (c.mean(1) < 40)
    neck = (c[:, 1] > c[:, 2] * 1.2) & (c[:, 1] > c[:, 0] * .9)
    shirt = (c[:, 0] >= c[:, 2] - 2) & ~tie & ~neck
    coat = ~(tie | neck | shirt)
    jf.repaint(s, coat, COAT, keep=.6)
    jf.repaint(s, shirt | neck, SCARF, keep=.5)
    jf.repaint(s, tie, np.asarray(SCARF) * .8, keep=.3)
    z = s.pos[..., 2]
    s.pos[..., 2] = np.where(z <= hz, z * lz / hz, lz + (z - hz) * (top_l - lz) / (top_h - hz))
    s.pos[..., 0] *= lx / hx
    s.pos[..., 1] *= CHEST_DEPTH
    s.nrm = np.repeat(s.normal[:, None], 3, 1)
    return fp.Soup.join([s, scarf(top_l - COLLAR), scarf_end(s, top_l - COLLAR)]), {"width": round(lx / hx, 3), "to_shoulders": round(lz / hz, 3),
                                                    "above": round((top_l - lz) / (top_h - hz), 3)}


def scarf(joint: float) -> fp.Soup:
    """The roll of scarf round the neck, in the chest's frame (z up the spine, -y the front): 16 facets."""
    n = 8
    rings = []
    for z, rx, ry in ((joint - .008, .106, .098), (joint + .050, .086, .080)):
        rings.append([np.array([rx * np.sin(2 * np.pi * (k + .5) / n), -.008 - ry * np.cos(2 * np.pi * (k + .5) / n), z]) for k in range(n)])
    tris, cols = [], []
    for k in range(n):
        a, b, c, d = rings[0][k], rings[0][(k + 1) % n], rings[1][(k + 1) % n], rings[1][k]
        for t in ((a, b, c), (a, c, d)):
            tris.append(t)
            cols.append([np.asarray(SCARF, float) * (.72 + .5 * (p[2] > joint) + .9 * p[0]) * (1.0 if p[1] < .03 else .8) for p in t])
    return jf.facets(tris, np.clip(cols, 0, 255), np.array([0.0, -.008, joint + .02]))


SCARF_END = ((.005, .050), (-.085, .060), (-.175, .068), (-.235, .073), (-.265, .075))      # (height from the head joint, how far left of the middle)
SCARF_HALF = .025


def scarf_end(chest_soup: fp.Soup, joint: float) -> fp.Soup:
    """The end of the scarf that hangs down the front of the coat on his left, to the waist: 8 facets lying on
    the chest, the last pair darker (the fringe)."""
    pts = chest_soup.pos.reshape(-1, 3)

    def front(x, z):
        near = (np.abs(pts[:, 0] - x) < .07) & (np.abs(pts[:, 2] - z) < .06)
        return float(pts[near][:, 1].min()) - .010

    rows = [[np.array([x - SCARF_HALF, front(x, joint + dz), joint + dz]), np.array([x + SCARF_HALF, front(x, joint + dz), joint + dz])]
            for dz, x in SCARF_END]
    tris, cols = [], []
    for k, (a, b) in enumerate(zip(rows, rows[1:])):
        shade = (1.05, .95, .88, .60)[k]
        for t in ((a[0], a[1], b[1]), (a[0], b[1], b[0])):
            tris.append(t)
            cols.append([np.asarray(SCARF, float) * shade * (1 + 1.5 * (q[0] - SCARF_END[0][1])) for q in t])
    return jf.facets(tris, np.clip(cols, 0, 255), np.array([0.0, 0.0, joint - .1]))


def hips(hojo: fp.Glb, hf: dict, g: fp.Glb, legs: float) -> fp.Soup:
    """Hojo's hips and his two coat tails on Leo's hips bone. Hojo's hips bone runs up from the hip joints to the
    waist, Vincent's down from the waist to the hip joints: the part is turned over. The tails (on bones of
    their own in FF7) are taken where Hojo's stance has them and are as long as Leo's legs make the coat."""
    parts = [_part(hojo, HIPS[1])]
    inv = np.linalg.inv(hf[HIPS[1]])
    for tail in TAILS:
        t = _part(hojo, tail)
        _move(t, inv @ hf[tail])
        parts.append(t)
    s = fp.Soup.join(parts)
    jf.repaint(s, _every(s), COAT, keep=.6)
    mine, his = _offset(g, "bone28"), _offset(hojo, "bone02")
    z = s.pos[..., 2]
    s.pos = np.stack([s.pos[..., 0] * HIP_WIDTH, -s.pos[..., 1] * HIP_WIDTH, mine - np.where(z >= 0, z * mine / his, z * legs)], -1)
    s.nrm = np.repeat(s.normal[:, None], 3, 1)
    return s


def body(hojo: fp.Glb, hf: dict, g: fp.Glb, lf: dict, skin) -> tuple[dict[str, fp.Soup], dict]:
    out, scales = {}, {}
    for bone, (src, mine, his, stout) in LIMBS.items():
        s = _part(hojo, src)
        z = _offset(g, mine) / _offset(hojo, his)
        s.pos = s.pos * [stout, stout, z]
        if bone in SHOULDERS[0]:                                     # a sloping shoulder, not a sleeve standing up beside the collar
            s.pos[..., 2] = np.where(s.pos[..., 2] < 0, s.pos[..., 2] * CAP, s.pos[..., 2])
            wide = CAP_TAPER[0] + (1 - CAP_TAPER[0]) * np.clip(s.pos[..., 2:3] / CAP_TAPER[1], 0, 1)
            s.pos[..., :2] *= wide
        out[bone], scales[bone] = s, round(z, 3)
    for bone, src in HANDS.items():
        s = _part(hojo, src)
        s.pos = s.pos * HAND_SCALE
        jf.repaint(s, _every(s), skin, keep=.6)
        out[bone] = s
    for bone, (src, toe, his_toe) in FEET.items():
        # the foot bones of the two skeletons lean differently; the toe bones lie alike: carry the foot over by its toe joint
        f, t = _part(hojo, src), _part(hojo, his_toe)
        _move(f, np.linalg.inv(hf[his_toe]) @ hf[src])               # the foot in the toe's frame (y up from the sole)
        for s in (f, t):
            s.pos = s.pos * FOOT_SCALE
        sole = min(float(f.pos[..., 1].min()), float(t.pos[..., 1].min()))
        for s in (f, t):
            s.pos[..., 1] -= sole                                    # Vincent's sole is level with his toe joint: the animations stand him on it
        _move(f, np.linalg.inv(lf[bone]) @ lf[toe])
        for s in (f, t):
            jf.repaint(s, _every(s), SHOES, keep=.5, lo=.7, hi=1.3)
        out[bone], out[toe] = f, t
    for arm in ("bone40", "bone45", "bone41", "bone46", "bone29", "bone34"):
        jf.repaint(out[arm], _every(out[arm]), COAT, keep=.6)
    for shin in ("bone30", "bone35"):
        s = out[shin]
        was = jf.read(hojo, LIMBS[shin][0] + "_mesh")
        trousers = (was.pos[..., 2].max(1) > .45) | (was.srgb.mean((1, 2)) < 40)
        jf.repaint(s, ~trousers, COAT, keep=.6)
        jf.repaint(s, trousers, TROUSERS, keep=.5)
    out[CHEST[0]], scales["chest"] = chest(hojo, hf, g, lf)
    legs = (_offset(g, "bone30") + _offset(g, "bone31")) / (_offset(hojo, "bone18") + _offset(hojo, "bone19"))
    out[HIPS[0]] = hips(hojo, hf, g, legs)
    scales["legs"] = round(legs, 3)
    return out, scales


def empty(g: fp.Glb, bone: str) -> None:
    """Nothing rides `bone`. The importer keeps FF7's own polygons on a bone the file says nothing about (taking
    the mesh off the node, as T222 did for the hair chains, left Vincent's black hair strands in the game): the
    node gets a mesh without primitives, which the importer reads as "no polygons here"."""
    nodes = g.doc["nodes"]
    node = next((n for n in nodes if n.get("name") == bone + "_mesh"), None)
    if node is None:
        nodes.append({"name": bone + "_mesh"})
        next(n for n in nodes if n.get("name") == bone).setdefault("children", []).append(len(nodes) - 1)
        node = nodes[-1]
    if "mesh" in node and not g.doc["meshes"][node["mesh"]]["primitives"]:
        return
    g.doc["meshes"].append({"name": bone + "_empty", "primitives": []})
    node["mesh"] = len(g.doc["meshes"]) - 1


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    old = jf.read(g, HEAD + "_mesh", AX)
    textured = sorted({str(m) for m in old.mat if str(m).startswith("ff7_tex")})
    tex = textured[0]
    bank = np.floor(old.uv[old.mat == tex].reshape(-1, 2).min(0))
    img = g.image(tex)
    colours = 16 if len(set(img.tobytes())) <= 16 else 256
    with tempfile.TemporaryDirectory() as tmp:
        head_soup, texture, report, skin = head(jf.ff7_model(Path(tmp), HEAD_SOURCE), img.size, bank, tex, colours)
        hojo, hf = ff7_model(Path(tmp), SOURCE)
        parts, scales = body(hojo, hf, g, stance(container), skin)
    report = {"recipe": "mod/graphics/source/models/uncle_leo_ff7.py", "ff7_source": SOURCE, "container_sha256": g.sha,
              **report, "scales": scales, "parts": {}}
    for bone, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(bone + "_mesh", s, plain=(PLAIN,))
        report["parts"][bone + "_mesh"] = len(s)
    for bone in CAPE + HAIR_CHAINS:
        empty(g, bone)                                   # Vincent's cape and hair: these bones carry nothing
    for name in textured:
        g.material(name, None, texture)                  # the palette rows of one texture share its pixels: the same picture in each
    g.set_soup(HEAD + "_mesh", head_soup, AX, plain=(PLAIN,))
    report["parts"][HEAD + "_mesh"] = len(head_soup)
    report["triangles"] = sum(report["parts"].values())
    extras = g.doc.setdefault("extras", {})
    extras.pop("fs7_kit", None)                          # the kit's body is gone ("fs7_cleanup" stays: T222's record of the hair chains)
    extras["fs7_uncle_leo_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    for m in a.models:
        src = BATTLE / m / f"{m}.glb"
        print(m, json.dumps(build(src, (a.out / f"{m}.glb") if a.out else src)))


if __name__ == "__main__":
    main()

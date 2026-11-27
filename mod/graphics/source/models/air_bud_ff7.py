"""Air Bud's battle model on FF7's own Red XIII (T562).

    uv run python mod/graphics/source/models/air_bud_ff7.py            # RED13 in place
    uv run python mod/graphics/source/models/air_bud_ff7.py --out DIR

Mikola, 2026-11-24: "replace lil jerry with airbud ... rewrite the dialog, character models, and
snaps" (docs/AIR_BUD.md). Still binding from earlier rounds: "the game engine draws eyes and faces
so dont paint those on the models", "we should use the eye polygons not painted eyes".

The bible's look: a golden retriever, recognisably the movie dog without copying a still. A
golden-red coat, darker on the ears and back; feathering on the chest, the backs of the legs and
the tail; floppy ears, a broad skull, a black nose, a friendly open mouth; a red collar. Red XIII
is already a quadruped, so the dog is his own body: no re-mapped rig (docs/RIGS.md is the
rooster's), and no bone changes length (RED13 with a head attachment refuses changed proportions,
docs/MODELS.md).

Which part is which:

* FF7's, polygon for polygon, repainted with FF7's light-to-dark shading kept: Red XIII's hips,
  chest and neck, a little stouter (a retriever's deep chest, not a lean cat), his mane lowered
  into a ruff and painted as the lighter neck and chest feathering; his four legs whole (shoulder
  to paw), his gold bangles and tattoos gone into the coat; the first three links of his tail,
  thickened (a retriever's tail is half the length of Red XIII's: the flame and the last three
  links go).
* Built here, faceted with the shading in the corners: the head (a broad skull, the stop, a
  square muzzle, the black nose, the flews), the lower jaw with the tongue on Red XIII's jaw bone
  (so it opens when he bites; built a little more closed than his snarl), a floppy ear on each of
  the two bones that carried his ear ornaments (they swing with them), the red collar on the
  neck, and the feathering: the bib down the chest, the backs of the forelegs, the britches on
  the backs of the thighs and the plume under the tail. A feather is a kite drawn from both sides.
* The eyes: Red XIII's own open-eye polygons (the three of his open eye, with their texture
  coordinates), one set on each side of the head facing forward and out as a dog's do, each on a
  plain twin as FF7 has them, and his eye picture redrawn as a dog's: a round dark-brown eye with
  a black rim and a glint in the gold of the face. Nothing else of his texture is used.
* What he carries in his mouth is the weapon (T157, air_bud_mouth.py): it sits in front of the
  jaw, on the head bone, and the mouth is shaped open round it.
* Every bone Red XIII has a part on gets a mesh, so nothing of his is left: the ones with no use
  (the rest of his ornaments, the end of his tail) get one with no triangles.

The installed file is the container: skeleton (nothing changed length), clips, the sixteen
weapons and extras stay. Nothing is stored from the disc but the model this writes.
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
import peterman_ff7 as pf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL = "RED13"
SOURCE = "RED13"
PLAIN = jf.PLAIN
TEX = "ff7_tex_pal0"
EXTRAS = "fs7_air_bud_ff7"

# stored colours, sRGB (the battle engine's light lifts them: FF7 stores Red XIII darker still)
COAT = (158, 118, 46)                # warm golden retriever honey-gold (T579: not burnt orange)
COAT_DARK = (120, 82, 28)            # the ears and the saddle of the back
FEATHER = (196, 160, 86)             # the feathering: pale sunlit cream-gold
MUZZLE = (176, 138, 64)
NOSE = (22, 16, 14)
LIP = (34, 20, 16)
MOUTH = (96, 28, 26)
TONGUE = (196, 88, 96)
COLLAR = (176, 22, 22)
TAG = (196, 160, 60)

# -- FF7's parts: bone -> (across x, across y): a battle mesh's z runs along its bone -----------
BODY = {"bone01": (1.18, 1.12), "bone03": (1.14, 1.10), "bone04": (1.30, 1.22)}
PAWS = ("bone21", "bone27", "bone33", "bone46")  # sculpted compact retriever paws (replaces Red XIII's cat paws)
LEGS = {b: (1.08, 1.08) for b in ("bone17", "bone18", "bone19", "bone20", "bone23", "bone24", "bone25", "bone26",
                                  "bone29", "bone30", "bone31", "bone32", "bone42", "bone43", "bone44", "bone45")}
LEGS.update({"bone29": (1.15, 1.15), "bone42": (1.15, 1.15)})          # the thighs: a retriever's are heavy
TAIL = {"bone35": (1.35, 1.35), "bone36": (1.25, 1.25)}
MANE_FROM, MANE_KEEP = .215, .12                # the chest's top line (before it is made stouter); how much of the spikes stays
EMPTY = ("bone08", "bone09", "bone12", "bone13", "bone38", "bone39", "bone40")

# -- the head, in the head bone's frame (x across, y up, z forward to the nose; metres) ----------
SKULL_C = np.array([0.0, 0.100, 0.050])
SKULL_R = np.array([0.126, 0.112, 0.132])
SKULL_RINGS = (26, 62, 98, 134, 162)            # smoother 5-ring retriever cranium (T579)
MUZZLE_RINGS = (                                # z, centre y, half width, half height (soft rounded retriever muzzle)
    (0.118, 0.042, 0.084, 0.072),
    (0.185, 0.039, 0.078, 0.064),
    (0.258, 0.038, 0.068, 0.054),
    (0.326, 0.042, 0.054, 0.040),
)
NOSE_C, NOSE_R = np.array([0.0, 0.062, 0.336]), np.array([0.038, 0.028, 0.028])
JAW_RINGS = (                                   # the lower jaw: z, centre y, half width, half height (head frame, at rest)
    (0.130, -0.040, 0.066, 0.032),
    (0.225, -0.056, 0.056, 0.023),
    (0.305, -0.070, 0.042, 0.017),
)
EYE_AT = np.array([0.070, 0.112, 0.148])        # the eye patch's middle, before it is laid on the skull
EYE_TURN = 38.0                                 # degrees from straight ahead: a dog's eyes look forward and out
EYE_SIZE = 0.00105                              # metres a texel
EYE_LIFT = 0.003
EYE_BOX = (4, 107, 54, 155)                     # Red XIII's open eye in his texture: left, top, right, bottom
EAR_ROOT = np.array([0.094, 0.168, 0.020])      # where the ear leaves the skull (x mirrored), head frame
COLLAR_AT, COLLAR_W = .62, .040                 # how far along the neck (towards the head), band height (m)


def lit(colour, normal, lo: float = .55, hi: float = 1.25) -> np.ndarray:
    """`colour` as FF7 would have shaded a face with this normal in the model at rest: light from above
    and a little in front."""
    n = np.asarray(normal, float)
    n = n / max(np.linalg.norm(n), 1e-9)
    t = .5 + .5 * float(n @ LIGHT)
    return np.asarray(colour, float) * (lo + (hi - lo) * t)


LIGHT = np.array([.20, .86, .46]) / np.linalg.norm([.20, .86, .46])


class Stance:
    """The model at rest: points and directions given in the model's frame (x across, his left positive; y up
    from the floor; z forward; metres), taken into a bone's."""

    def __init__(self, g: fp.Glb):
        self.frame = pf.frames(g)

    def turn(self, bone: str) -> np.ndarray:
        return self.frame[bone][:3, :3]

    def at(self, bone: str, p) -> np.ndarray:
        m = self.frame[bone]
        return (np.asarray(p, float) - m[:3, 3]) @ m[:3, :3]

    def along(self, bone: str, d) -> np.ndarray:
        return self.frame[bone][:3, :3].T @ np.asarray(d, float)

    def joint(self, bone: str) -> np.ndarray:
        return self.frame[bone][:3, 3].copy()

    def world(self, bone: str, p) -> np.ndarray:
        m = self.frame[bone]
        return np.asarray(p, float) @ m[:3, :3].T + m[:3, 3]

    def between(self, a: str, b: str, p) -> np.ndarray:
        """Points in bone `a`'s frame, in bone `b`'s."""
        return self.at(b, self.world(a, p))


# -- building blocks ---------------------------------------------------------------------------

def shaded(tris, colour_of, turn: np.ndarray, centre, lo=.55, hi=1.25) -> fp.Soup:
    """Facets turned away from `centre`, each corner `colour_of(point, normal)` lit by the surface's normal there
    (the facets' normals averaged at the corner): gouraud, as FF7 shades, and a corner has one colour in every
    facet that shares it, so the importer packs two triangles into a quad."""
    tris = [np.asarray(t, float) for t in tris]
    centre = np.asarray(centre, float)
    normals = []
    for i, t in enumerate(tris):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if n @ (t.mean(0) - centre) < 0:
            tris[i] = t = t[[0, 2, 1]]
            n = -n
        normals.append(n / max(np.linalg.norm(n), 1e-12))
    acc: dict[tuple, np.ndarray] = {}
    for t, n in zip(tris, normals):
        for p in t:
            k = tuple(np.round(p * 2e4).astype(int))
            acc[k] = acc.get(k, 0) + n
    cols = []
    for t in tris:
        row = []
        for p in t:
            n = acc[tuple(np.round(p * 2e4).astype(int))]
            row.append(lit(colour_of(p, n), turn @ n, lo, hi))
        cols.append(row)
    return jf.facets(tris, cols, centre)


def rings_to_tris(rings: list[list[np.ndarray]], cap_start=None, cap_end=None) -> list:
    """Quads between consecutive rings (same point count), optional fans to cap points at the ends."""
    tris = []
    n = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for k in range(n):
            j = (k + 1) % n
            tris += [(a[k], a[j], b[j]), (a[k], b[j], b[k])]
    if cap_start is not None:
        tris += [(cap_start, rings[0][(k + 1) % n], rings[0][k]) for k in range(n)]
    if cap_end is not None:
        tris += [(cap_end, rings[-1][k], rings[-1][(k + 1) % n]) for k in range(n)]
    return tris


def boxy_ring(z: float, cy: float, hw: float, hh: float, n: int = 8, p: float = .76, cx: float = 0.0) -> list[np.ndarray]:
    """A soft rounded-oval cross-section across z (head frame): smooth retriever bridge and cheeks."""
    out = []
    for k in range(n):
        a = 2 * np.pi * (k + .5) / n
        c, s = np.cos(a), np.sin(a)
        out.append(np.array([cx + hw * np.sign(c) * abs(c) ** p, cy + hh * np.sign(s) * abs(s) ** p, z]))
    return out


def blade(root, tip, width: float, flat, colour, tip_colour=None, turn=np.eye(3), widest: float = .45) -> fp.Soup:
    """A feather from `root` to `tip`, `width` across at `widest` of the way, lying in the plane whose normal is
    `flat`: a kite, drawn from both sides (the engine leaves out back faces)."""
    root, tip, flat = (np.asarray(v, float) for v in (root, tip, flat))
    along = tip - root
    side = np.cross(flat, along)
    side = side / max(np.linalg.norm(side), 1e-9) * width / 2
    mid = root + along * widest
    left, right = mid + side, mid - side
    tip_colour = colour if tip_colour is None else tip_colour
    nrm = np.cross(left - root, tip - root)
    tris, cols = [], []
    for face in (1, -1):
        shade_root = lit(colour, turn @ (nrm * face), .55, 1.2)
        shade_tip = lit(tip_colour, turn @ (nrm * face), .55, 1.2)
        q = (root, left, tip, right) if face > 0 else (root, right, tip, left)
        c = (shade_root, (shade_root + shade_tip) / 2, shade_tip, (shade_root + shade_tip) / 2 * .85)
        tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        cols += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    pos, col = np.array(tris, float), np.array(cols, float)
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    return fp.Soup(pos, np.repeat(n[:, None], 3, 1), jf.linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


def _ellipsoid(c, r, d) -> np.ndarray:
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    return c + d / np.sqrt(((d / r) ** 2).sum())


def on_skull(p, n) -> np.ndarray:
    """Points `p` pushed along `n` onto the skull's ellipsoid (the outer crossing)."""
    p = np.asarray(p, float).reshape(-1, 3) - SKULL_C
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = ((n / SKULL_R) ** 2).sum()
    b = 2 * ((p * n / SKULL_R ** 2).sum(1))
    c = ((p / SKULL_R) ** 2).sum(1) - 1
    t = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return p + SKULL_C + t[:, None] * n


# -- the parts ---------------------------------------------------------------------------------

def ff7_part(ff7: fp.Glb, bone: str, x: float, y: float) -> fp.Soup:
    s = jf.read(ff7, bone + "_mesh")
    s = s.take(s.mat == PLAIN)                         # the tattoos lie on plain twins: nothing opens
    if bone in ("bone03", "bone04"):                   # his mane's fins along the neck and back: thin red blades
        s = s.take(~((np.ptp(s.pos[..., 0], 1) < .036) & (s.srgb.mean(1)[:, 1] < 8)))
    s.pos = s.pos * [x, y, 1.0]
    return s



def _up(st: Stance, bone: str, s: fp.Soup) -> np.ndarray:
    """Each corner's height in the model at rest (m above the floor)."""
    return st.world(bone, s.pos.reshape(-1, 3))[:, 1].reshape(s.pos.shape[:2])


def body(ff7: fp.Glb, st: Stance) -> dict[str, fp.Soup]:
    out = {}
    for bone, (x, y) in BODY.items():
        s = ff7_part(ff7, bone, x, y)
        jf.repaint(s, np.ones(len(s), bool), COAT, keep=.7)
        out[bone + "_mesh"] = s
    chest = out["bone03_mesh"]
    p = chest.pos
    ridge = MANE_FROM * BODY["bone03"][1]               # Red XIII's mane stands in spikes: a ruff, lower
    p[..., 1] = np.where(p[..., 1] > ridge, ridge + (p[..., 1] - ridge) * MANE_KEEP, p[..., 1])
    for bone in BODY:                                   # the saddle of the back darker, the belly and the ruff paler
        s = out[bone + "_mesh"]
        h = _up(st, bone, s)
        top = st.joint(bone)[1]
        pf.tint(s, COAT_DARK, pf.ramp(h, top + .03, top + .11) * .8, keep=.7)
        pf.tint(s, FEATHER, pf.ramp(-h, -(top - .10), -(top - .20)) * .7, keep=.7)
    pf.tint(chest, FEATHER, pf.ramp(p[..., 2], .34, .56) * .75, keep=.7)          # the front of the chest: the ruff
    return out


def _gold(s: fp.Soup) -> np.ndarray:
    c = s.srgb.mean(1)
    return (c[:, 1] > c[:, 0] * .6) & (c[:, 0] > 60) & (c[:, 2] < c[:, 1] * .7)


def retriever_paw(st: Stance, bone: str, hind: bool) -> fp.Soup:
    """A compact, rounded golden retriever paw replacing Red XIII's elongated cat paw (T579):
    broad domed toes sitting flat on the ground, pale feathered pastern behind, dark pad underneath."""
    j = st.joint(bone)
    # Build in world stance frame (x across, y up from floor, z forward), then convert into `bone`'s frame.
    # Ankle pivot sits ~0.03-0.04m above floor; paw extends from heel behind ankle to rounded toe front.
    z_heel = -0.042 if not hind else -0.048
    z_mid = 0.036 if not hind else 0.046
    z_toe = 0.112 if not hind else 0.128
    hw_heel, hw_mid, hw_toe = (0.046, 0.058, 0.046) if not hind else (0.048, 0.060, 0.048)
    # Flat-bottomed, domed-top cross sections along z
    sections = [
        (z_heel, 0.044, hw_heel, 0.040),
        (z_mid, 0.034, hw_mid, 0.034),
        (z_toe, 0.022, hw_toe, 0.022),
    ]
    n = 6
    rings = []
    for dz, cy, hw, hh in sections:
        ring = []
        for k in range(n):
            a = 2 * np.pi * (k + 0.5) / n
            c, s = np.cos(a), np.sin(a)
            py = max(0.002, cy + hh * (s if s >= 0 else s * 0.95))
            ring.append(np.array([j[0] + hw * c, py, j[2] + dz]))
        rings.append(ring)
    back_cap = np.array([j[0], max(0.048, j[1] + 0.015), j[2] + z_heel - 0.018])
    front_cap = np.array([j[0], 0.016, j[2] + z_toe + 0.022])
    tris = rings_to_tris(rings, back_cap, front_cap)
    centre = np.array([j[0], 0.032, j[2] + z_mid])
    local_tris = [[st.at(bone, p) for p in t] for t in tris]
    local_centre = st.at(bone, centre)
    turn = st.turn(bone)

    def colour(p, nrm):
        w = st.world(bone, p)
        wn = turn @ nrm
        wn /= max(np.linalg.norm(wn), 1e-9)
        if wn[1] < -0.55:
            return np.asarray(LIP, float)                    # dark paw pads underneath
        if w[2] > j[2] + z_toe - 0.01 and w[1] < 0.022:
            return np.asarray(COAT_DARK, float)              # subtle toe/claw edge
        if w[2] < j[2] + 0.005:
            return np.asarray(FEATHER, float)                # pale feathered heel/pastern
        return np.asarray(MUZZLE, float)                     # warm pale-gold retriever paws

    return shaded(local_tris, colour, turn, local_centre, .58, 1.24)


def legs(ff7: fp.Glb, st: Stance) -> dict[str, fp.Soup]:
    out = {}
    for bone, (x, y) in LEGS.items():
        s = ff7_part(ff7, bone, x, y)
        bangle = _gold(s)
        jf.repaint(s, ~bangle, COAT, keep=.6)
        jf.repaint(s, bangle, COAT, keep=.3)           # his bangles: coat, a little flatter
        out[bone + "_mesh"] = s
    for bone in PAWS:
        out[bone + "_mesh"] = retriever_paw(st, bone, hind=bone in ("bone33", "bone46"))
    # the feathering on the backs of the forelegs: a soft kite down the back of each forearm
    for side, (arm, wrist) in ((1, ("bone19", "bone20")), (-1, ("bone25", "bone26"))):
        elbow, low = st.joint(arm), st.joint(wrist)
        parts = [out[arm + "_mesh"]]
        for k, t in enumerate((.35,)):
            root = elbow + (low - elbow) * t + np.array([0, .01, .02])
            tip = root + np.array([side * .012, -.075 + .012 * k, .085 - .01 * k])
            parts.append(blade(st.at(arm, root), st.at(arm, tip), .055, st.along(arm, (1, 0, 0)), COAT, FEATHER, st.turn(arm)))
        out[arm + "_mesh"] = fp.Soup.join(parts)
    # the britches: the feathering on the backs of the thighs
    for side, (thigh, hock) in ((1, ("bone29", "bone30")), (-1, ("bone42", "bone43"))):
        hip, knee = st.joint(thigh), st.joint(hock)
        parts = [out[thigh + "_mesh"]]
        for k, t in enumerate((.35, .80)):
            root = hip + (knee - hip) * t + np.array([side * .03, 0, -.03])
            tip = root + np.array([side * .02, -.09, -.08 + .015 * k])
            parts.append(blade(st.at(thigh, root), st.at(thigh, tip), .075, st.along(thigh, (1, 0, 0)), COAT, FEATHER, st.turn(thigh)))
        out[thigh + "_mesh"] = fp.Soup.join(parts)
    return out


def tail(ff7: fp.Glb, st: Stance) -> dict[str, fp.Soup]:
    """The first two links of Red XIII's tail, thicker, a pair of soft kites hanging under each, and on the third
    link (no polygons of his) the plume that ends it."""
    out = {}
    links = list(TAIL) + ["bone37", "bone38"]
    for k, (bone, (x, y)) in enumerate(TAIL.items()):
        s = ff7_part(ff7, bone, x, y)
        jf.repaint(s, np.ones(len(s), bool), COAT if k == 0 else MUZZLE, keep=.6)
        parts = [s]
        a, b = st.joint(bone), st.joint(links[k + 1])
        root = a + (b - a) * .35
        tip = root + (b - a) * .70 + np.array([0, -.07 - .03 * k, 0])
        for side in ((1, -1) if k else ()):
            parts.append(blade(st.at(bone, root + [side * .012, -.01, 0]), st.at(bone, tip + [side * .022, 0, 0]), .075,
                               st.along(bone, (side, .2, 0)), COAT if k == 0 else FEATHER, FEATHER, st.turn(bone), widest=.4))
        out[bone + "_mesh"] = fp.Soup.join(parts)
    bone = "bone37"                                     # the plume: three kites fanned from the end of the second link
    a, b = st.joint("bone37"), st.joint("bone38")
    parts = []
    for side, drop in ((1, .05), (-1, .05), (0, .00)):
        root = a - (b - a) * .15 + np.array([side * .01, -.005, 0])
        tip = b + (b - a) * .45 + np.array([side * .035, -drop, 0])
        flat = (side, .4, 0) if side else (1, 0, 0)
        parts.append(blade(st.at(bone, root), st.at(bone, tip), .085, st.along(bone, flat), MUZZLE, FEATHER, st.turn(bone), widest=.45))
    out[bone + "_mesh"] = fp.Soup.join(parts)
    return out


def collar(ff7_neck: fp.Soup, st: Stance) -> fp.Soup:
    """A red band round the neck, just behind the head, and a gold tag under the throat."""
    bone = "bone04"
    a, b = st.joint("bone04"), st.joint("bone05")
    axis = (b - a) / np.linalg.norm(b - a)
    centre = a + (b - a) * COLLAR_AT
    v = st.world(bone, ff7_neck.pos.reshape(-1, 3))
    off = v - centre
    along = off @ axis
    near = np.abs(along) < .05
    radial = off[near] - along[near][:, None] * axis
    u = np.cross(axis, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    n = 6
    rings = []
    for h in (-COLLAR_W / 2, COLLAR_W / 2):
        ring = []
        for k in range(n):
            ang = 2 * np.pi * k / n
            d = np.cos(ang) * u + np.sin(ang) * w
            r = float(np.max(radial @ d)) if near.any() else .07
            ring.append(centre + axis * h + d * (r + .010))
        rings.append(ring)
    tris = rings_to_tris(rings)
    turn = st.turn(bone)
    band = shaded([[st.at(bone, p) for p in t] for t in tris], lambda p, nn: COLLAR, turn, st.at(bone, centre), .6, 1.3)
    # the tag: a small gold diamond hanging under the throat
    down = np.array([0, -1.0, 0])
    low = min(rings[0], key=lambda p: p[1])
    top = low + down * .008 + axis * .004
    tag = [top, top + down * .03 + np.cross(axis, down) * .016, top + down * .06, top + down * .03 - np.cross(axis, down) * .016]
    tag_soup = []
    for face in (1, -1):
        q = tag if face > 0 else tag[::-1]
        tag_soup.append(blade_quad([st.at(bone, p) for p in q], TAG, turn))
    return fp.Soup.join([band, *tag_soup])


def blade_quad(q, colour, turn) -> fp.Soup:
    q = [np.asarray(p, float) for p in q]
    tris = [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    n = np.cross(q[1] - q[0], q[2] - q[0])
    c = lit(colour, turn @ n, .6, 1.3)
    pos = np.array(tris, float)
    col = np.array([[c, c, c * .85], [c, c * .85, c]])
    nn = n / max(np.linalg.norm(n), 1e-9)
    return fp.Soup(pos, np.repeat(np.repeat(nn[None, None], 3, 1), 2, 0), jf.linear(col), np.zeros((2, 3, 2)), np.full(2, PLAIN, object))


# -- the head ----------------------------------------------------------------------------------

def _head_colour(p, n) -> np.ndarray:
    """The gold of the head: paler on the muzzle and under the chin, darker towards the crown's back."""
    z, y = p[2], p[1]
    pale = pf.ramp(z, .16, .30) * .7
    back = pf.ramp(-z, .00, .10) * pf.ramp(y, .08, .16) * .5
    base = np.asarray(COAT, float) * (1 - pale) + np.asarray(MUZZLE, float) * pale
    return base * (1 - back) + np.asarray(COAT_DARK, float) * back


def skull(turn: np.ndarray) -> fp.Soup:
    """A broad round retriever skull: 10 facets round, 5 rings, shaded as it stands in the stance."""
    n = 10
    rings = []
    for deg in SKULL_RINGS:
        a = np.radians(deg)
        rings.append([_ellipsoid(SKULL_C, SKULL_R, [np.sin(a) * np.sin(2 * np.pi * (k + .5) / n), np.sin(a) * np.cos(2 * np.pi * (k + .5) / n),
                                                    np.cos(a)]) for k in range(n)])
    tris = rings_to_tris(rings, None, _ellipsoid(SKULL_C, SKULL_R, [0, 0, -1]))     # the front is inside the muzzle: no cap
    return shaded(tris, _head_colour, turn, SKULL_C)


def muzzle(turn: np.ndarray) -> fp.Soup:
    """The muzzle: a soft rounded retriever snout from the stop to the nose, dark lip line, palate underneath."""
    rings = [boxy_ring(z, cy, hw, hh, n=8, p=.76) for z, cy, hw, hh in MUZZLE_RINGS]
    front = np.array([0, MUZZLE_RINGS[-1][1], MUZZLE_RINGS[-1][0] + .016])
    tris = rings_to_tris(rings, None, front)
    centre = np.array([0, .035, .24])

    def colour(p, nrm):
        base = _head_colour(p, nrm)
        lip = pf.ramp(-(p[1] - centre[1]), .030, .046)               # the lower edge of the flews: the black lip line
        mouth = 1.0 if nrm[1] < -.6 * np.linalg.norm(nrm) and p[2] > .15 else 0.0
        c = base * (1 - lip) + np.asarray(LIP, float) * lip
        return c * (1 - mouth) + np.asarray(MOUTH, float) * mouth
    return shaded(tris, colour, turn, centre)


def nose(turn: np.ndarray) -> fp.Soup:
    """The black nose: a smooth domed pad at the end of the muzzle."""
    n = 6
    rings = []
    for deg in (38, 76):
        a = np.radians(deg)
        rings.append([_ellipsoid(NOSE_C, NOSE_R, [np.sin(a) * np.cos(2 * np.pi * k / n), np.sin(a) * np.sin(2 * np.pi * k / n), np.cos(a)])
                      for k in range(n)])
    tris = rings_to_tris(rings, _ellipsoid(NOSE_C, NOSE_R, [0, 0, 1]), None)
    return shaded(tris, lambda p, nn: NOSE, turn, NOSE_C, .7, 1.6)


def jaw_soup(st: Stance) -> fp.Soup:
    """The lower jaw, built in the head's frame where it stands at rest, carried on Red XIII's jaw bone: the
    tongue on top, the chin paler, the lip line dark."""
    rings = [boxy_ring(z, cy, hw, hh, n=6, p=.6) for z, cy, hw, hh in JAW_RINGS]
    tip = np.array([0, JAW_RINGS[-1][1] - .004, JAW_RINGS[-1][0] + .016])
    back = np.array([0, JAW_RINGS[0][1], JAW_RINGS[0][0] - .02])
    tris = rings_to_tris(rings, back, tip)
    centre = np.array([0, -.055, .23])

    def colour(p, nrm):
        up = nrm[1] / max(np.linalg.norm(nrm), 1e-9)
        if up > .55:
            return np.asarray(TONGUE, float)
        lip = pf.ramp(up, .0, .3)
        return np.asarray(MUZZLE, float) * (1 - lip) + np.asarray(LIP, float) * lip
    soup = shaded(tris, colour, st.turn("bone05"), centre)
    # the tongue, a little past the front teeth and lolling: two faces
    t0 = np.array([0.0, JAW_RINGS[-1][1] + .014, JAW_RINGS[-1][0] - .04])
    tongue = blade(t0, t0 + np.array([.012, -.035, .06]), .05, (0, 1, -.3), TONGUE, np.asarray(TONGUE) * .85, st.turn("bone05"), widest=.6)
    soup = fp.Soup.join([soup, tongue])
    soup.pos = st.between("bone05", "bone15", soup.pos.reshape(-1, 3)).reshape(soup.pos.shape)
    soup.nrm = np.repeat(soup.normal[:, None], 3, 1)
    return soup


def eye_patches(ff7: fp.Glb, size) -> tuple[fp.Soup, fp.Soup]:
    """Red XIII's open-eye polygons, once on each side of the head, laid on the skull facing forward and out
    with his texture coordinates kept; and a plain twin under each in the gold of the face, as FF7 has."""
    s = jf.read(ff7, "bone05_mesh")
    uv = s.uv * size
    x0, y0, x1, y1 = EYE_BOX
    inside = (uv[..., 0] >= x0 - 1).all(1) & (uv[..., 0] <= x1 + 1).all(1) & (uv[..., 1] >= y0 - 1).all(1) & (uv[..., 1] <= y1 + 1).all(1)
    eye = s.take((s.mat == TEX) & inside)
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    out, twins = [], []
    a = np.radians(EYE_TURN)
    for sign in (1, -1):
        n = np.array([sign * np.sin(a), .12, np.cos(a)])
        n /= np.linalg.norm(n)
        toward_nose = np.array([-sign * np.cos(a), 0, np.sin(a)])      # in the patch's plane, towards the midline and the nose
        down = np.cross(n, toward_nose) * sign
        down = down if down[1] < 0 else -down
        centre = on_skull(EYE_AT * [sign, 1, 1], n)[0]
        px = eye.uv * size - mid                                        # texels from the middle of the eye picture
        flat = centre + (-px[..., :1] * toward_nose + px[..., 1:] * down) * EYE_SIZE
        pos = on_skull(flat.reshape(-1, 3), n).reshape(flat.shape) + n * EYE_LIFT
        t = fp.Soup(pos, np.zeros_like(pos), np.ones_like(pos), eye.uv.copy(), eye.mat.copy())
        flip = (t.normal @ n) < 0
        t.pos[flip], t.uv[flip] = t.pos[flip][:, [0, 2, 1]], t.uv[flip][:, [0, 2, 1]]
        t.nrm = np.repeat(t.normal[:, None], 3, 1)
        out.append(t)
        twin = fp.Soup(t.pos.copy(), t.nrm.copy(), np.empty_like(t.pos), np.zeros_like(t.uv), np.full(len(t), PLAIN, object))
        twin.col[:] = jf.linear(np.asarray(COAT, float) * .95)
        twins.append(twin)
    return fp.Soup.join(out), fp.Soup.join(twins)


def ear(st: Stance, bone: str, sign: int) -> fp.Soup:
    """A floppy ear: a soft flap from the top of the skull down over the cheek, drawn from both sides, carried
    on the bone that carried Red XIII's ear ornament (it swings with it)."""
    root = EAR_ROOT * [sign, 1, 1]
    # the flap's outline in the head frame: the top along the skull, hanging down past the jaw line, a little
    # forward over the cheek and out from the face, rounded at the bottom
    top_f, top_b = root + [sign * .004, .004, .040], root + [0, -.006, -.045]
    mid_f, mid_b = root + [sign * .032, -.090, .055], root + [sign * .036, -.098, -.058]
    low_f, low_b = root + [sign * .046, -.170, .035], root + [sign * .048, -.176, -.040]
    tip = root + [sign * .050, -.205, -.004]
    rows = [(top_f, top_b), (mid_f, mid_b), (low_f, low_b)]
    tris = []
    for (a, b), (c, d) in zip(rows, rows[1:]):
        tris += [(a, b, d), (a, d, c)]
    tris += [(low_f, low_b, tip)]
    centre_out = root + [sign * -.05, -.05, 0]                        # the outside faces away from the skull
    turn = st.turn("bone05")

    def colour(p, nrm):
        edge = pf.ramp(-(p[1] - root[1]), .10, .20)
        return np.asarray(COAT_DARK, float) * (1 - edge * .5) + np.asarray(COAT, float) * edge * .5
    outside = shaded(tris, colour, turn, centre_out, .5, 1.25)
    inside = fp.Soup(outside.pos[:, [0, 2, 1]], -outside.nrm, outside.col[:, [0, 2, 1]] * .7, outside.uv.copy(),
                     outside.mat.copy())
    soup = fp.Soup.join([outside, inside])
    soup.pos = st.between("bone05", bone, soup.pos.reshape(-1, 3)).reshape(soup.pos.shape)
    soup.nrm = np.repeat(soup.normal[:, None], 3, 1)
    return soup


def head(ff7: fp.Glb, st: Stance, size) -> tuple[dict[str, fp.Soup], dict]:
    turn = st.turn("bone05")
    eyes, twins = eye_patches(ff7, size)
    out = {"bone05_mesh": fp.Soup.join([skull(turn), muzzle(turn), nose(turn), twins, eyes]),
           "bone15_mesh": jaw_soup(st),
           "bone07_mesh": ear(st, "bone07", 1),
           "bone11_mesh": ear(st, "bone11", -1)}
    return out, {"textured_polygons": len(eyes), "eye_twins": len(twins)}


# -- the eye picture ---------------------------------------------------------------------------

def eye_picture(size) -> Image.Image:
    """Red XIII's texture page with nothing on it but the eye, where his open eye was: the gold of the face, a
    round dark-brown eye with a black rim, a pupil and a glint, and a soft paler brow above it."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = EYE_BOX
    face = tuple(int(v * .95) for v in COAT)
    d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(*face, 255))
    cx, cy = (x0 + x1) // 2 + 1, (y0 + y1) // 2 + 2
    d.ellipse([cx - 19, cy - 15, cx + 19, cy + 15], fill=(*(int(v * .75) for v in COAT_DARK), 255))     # a darker rim of fur
    d.ellipse([cx - 15, cy - 12, cx + 15, cy + 12], fill=(16, 10, 8, 255))                              # the black lid rim
    d.ellipse([cx - 12, cy - 10, cx + 12, cy + 10], fill=(78, 42, 18, 255))                             # the iris: dark brown
    d.ellipse([cx - 8, cy - 7, cx + 8, cy + 7], fill=(52, 26, 12, 255))
    d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(10, 6, 6, 255))                                   # the pupil
    d.rectangle([cx + 3, cy - 7, cx + 6, cy - 4], fill=(232, 224, 204, 255))                            # the glint
    d.arc([cx - 18, cy - 30, cx + 18, cy - 6], 200, 340, fill=(*(int(v * 1.15) for v in FEATHER), 255), width=4)   # the brow
    a = np.asarray(img).copy()
    keep = np.zeros(a.shape[:2], bool)
    keep[y0 - 2:y1 + 3, x0 - 2:x1 + 3] = True
    a[~keep] = 0
    return Image.fromarray(a, "RGBA")


# -- the container -----------------------------------------------------------------------------

def add_texture(g: fp.Glb, name: str, png: bytes) -> None:
    """A container with no textured material: one for palette row 0."""
    g.doc.setdefault("samplers", [{"magFilter": 9728, "minFilter": 9728}])
    g.doc.setdefault("images", []).append({"name": name, "mimeType": "image/png", "bufferView": g._view(png)})
    g.doc.setdefault("textures", []).append({"sampler": 0, "source": len(g.doc["images"]) - 1})
    g.doc["materials"].append({"name": name, "doubleSided": False, "alphaMode": "MASK",
                               "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0,
                                                        "baseColorTexture": {"index": len(g.doc["textures"]) - 1}}})


def mesh_of(g: fp.Glb, name: str) -> dict:
    """The mesh of a bone's mesh node; node and mesh are made if the container has none there."""
    try:
        return g.doc["meshes"][g.node(name)["mesh"]]
    except StopIteration:
        g.doc["meshes"].append({"primitives": []})
        bone = next(n for n in g.doc["nodes"] if n.get("name") == name[:6])
        g.doc["nodes"].append({"name": name, "mesh": len(g.doc["meshes"]) - 1})
        bone.setdefault("children", []).append(len(g.doc["nodes"]) - 1)
        return g.doc["meshes"][-1]


def set_part(g: fp.Glb, name: str, s: fp.Soup) -> None:
    """A part on its bone."""
    mesh = mesh_of(g, name)
    if not mesh["primitives"]:                          # set_soup reads the vertex layout off what is there
        mesh["primitives"] = json.loads(json.dumps(g.doc["meshes"][g.node("bone01_mesh")["mesh"]]["primitives"][:1]))
    g.set_soup(name, s, plain=(PLAIN,))


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    st = Stance(g)
    with tempfile.TemporaryDirectory() as tmp:
        ff7 = jf.ff7_model(Path(tmp), SOURCE)
        size = ff7.image(TEX).size
        parts = body(ff7, st)
        parts.update(legs(ff7, st))
        parts.update(tail(ff7, st))
        top, report = head(ff7, st, size)
        parts.update(top)
    parts["bone04_mesh"] = fp.Soup.join([parts["bone04_mesh"], collar(parts["bone04_mesh"], st)])
    if not any(m["name"] == TEX for m in g.doc["materials"]):
        add_texture(g, TEX, bp.indexed(eye_picture(size), 16))
    else:
        g.material(TEX, None, bp.indexed(eye_picture(size), 16))
    report = {"recipe": "mod/graphics/source/models/air_bud_ff7.py", "ff7_source": SOURCE, "container_sha256": g.sha, **report,
              "ff7_parts": sorted([*BODY, *LEGS, *TAIL]), "parts": {}}
    for name, s in sorted(parts.items()):
        set_part(g, name, s)
        report["parts"][name] = len(s)
    for bone in EMPTY:                                  # a mesh with no triangles: a bone without one keeps FF7's part
        mesh_of(g, bone + "_mesh")["primitives"] = []
    report["triangles"] = sum(report["parts"].values())
    extras = g.doc.setdefault("extras", {})
    extras.pop("fs7_lil_jerry_ff7", None)
    extras[EXTRAS] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: over the installed model)")
    ap.add_argument("--container", type=Path, help="the container to build on (default: the installed model)")
    a = ap.parse_args()
    src = BATTLE / MODEL / f"{MODEL}.glb"
    print(MODEL, json.dumps(build(a.container or src, (a.out / f"{MODEL}.glb") if a.out else src)))


if __name__ == "__main__":
    main()

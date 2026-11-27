"""Lil Jerry's battle model rebuilt on FF7's own Red XIII (T235).

    uv run python mod/graphics/source/models/lil_jerry_ff7.py            # RED13 in place
    uv run python mod/graphics/source/models/lil_jerry_ff7.py --out DIR

Mikola, 2026-11-11, after George's rebuild (george_ff7.py): "we need to give the same treatment
to all the player character models". Earlier, and still binding: "the game engine draws eyes
and faces so dont paint those on the models", "we should use the eye polygons not painted eyes
to keep with the anime aesthetic".

The model before was the kit's: its own flat-shaded shapes on Red XIII's bones, a ball of a
head on a long tube, the eyes two yellow polygons. It also left twelve of Red XIII's parts in
the game, because it had no mesh for them and the import keeps what a file does not replace:
his flame-tipped tail, his jaw and his ear ornaments were drawn on the rooster.

References: the show stills in $FS7_WORK/art-ref/lil-jerry (NAS, never in git), the concept
sheet mod/graphics/concept/CA-15-lil-jerry.png, the rig decision in docs/RIGS.md (option a:
the wings ride Red XIII's front legs, the legs his hind legs) and FF7's RED13, read from the
base disc when this runs. What makes him Lil Jerry: a plump farmyard rooster, rust-mahogany
all over with the hackles a shade more orange, a red face and wattles, a yellow beak and
legs, a short black-green tail, the wings held down like arms.

He is a bird, so there is no FF7 body to take whole, and this says which part is which:

* FF7's, polygon for polygon, repainted with FF7's light-to-dark shading kept: Red XIII's
  hips, chest and neck, made stouter (a round rooster, not a lean cat), his mane the hackles;
  his front legs as the wings' arms, each part broadened into a panel across the wing; his
  hind legs as the legs, the thighs feathered and stout, the shanks thin and yellow, his gold
  bangles the leg bands.
* Built here, as a character's own hair is: the head (a round skull, the beak, the red face),
  the hackle cape that joins it to the body, the wattles (on Red XIII's jaw, so they swing
  when he bites), a hackle tuft on each of the two bones that carried his ear ornaments, the
  flight feathers of each wing and the primaries that lie on the ground where his paws were,
  the toes, the tail's sickle feathers. All of it faceted, with the shading in the corners.
* The eyes: Red XIII's own eye polygons (the three of his open eye, with their texture
  coordinates), one set on each side of the head, each on a plain twin as FF7 has them, and
  his eye picture redrawn as a rooster's: an orange eye in the red of the face under a dark
  brow. Nothing else of his texture is used: the tattoos and the scar go.
* No comb is built: the equipped comb is the weapon (T157, lil_jerry_combs.py), sitting where
  the container puts it, and the head is shaped under it.
* Every bone Red XIII has a part on gets a mesh here, so nothing of his is left: the ones
  with no use (the rest of his ornaments and tail) get one with no triangles.

The installed file is the container: skeleton (nothing changed length), clips, the sixteen
combs and extras stay.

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
import peterman_ff7 as pf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL = "RED13"
SOURCE = "RED13"
PLAIN = jf.PLAIN
TEX = "ff7_tex_pal0"

# stored colours, sRGB (the battle engine's light lifts them: FF7 stores Red XIII about this dark)
RUST = (112, 44, 16)
HACKLE = (156, 78, 22)
WING = (82, 30, 14)
WING_EDGE = (150, 70, 26)
RED = (150, 20, 18)
BEAK = (184, 140, 44)
SHANK = (176, 138, 40)
BANDS = ((132, 132, 136), (150, 24, 20), (190, 186, 172))       # the leg bands of the concept: grey, red, white
TAIL, TAIL_SHEEN = (8, 14, 12), (24, 70, 50)

# -- FF7's parts: bone -> (across x, across y, colour): a battle mesh's z runs along its bone -------
BODY = {
    "bone01": (1.60, 1.48, RUST),                   # hips
    "bone03": (1.55, 1.32, RUST),                   # chest (and the mane: the hackles)
    "bone04": (1.45, 1.35, HACKLE),                 # neck
}
BACK = 1.02                                     # the chest above its bone: Red XIII's shoulders already stand over his head,
#                                                 so the roundness goes into the breast and belly, not the back
WINGS = {       # Red XIII's front legs: the arm of each wing, broadened across the wing (y) where it is a panel
    "bone17": (1.30, 1.30, RUST), "bone23": (1.30, 1.30, RUST),               # shoulders
    "bone18": (1.10, 1.70, WING), "bone24": (1.10, 1.70, WING),               # upper arms
    "bone19": (1.00, 2.10, WING), "bone25": (1.00, 2.10, WING),               # forearms
    "bone20": (1.20, 1.50, WING), "bone26": (1.20, 1.50, WING),               # wrists
}
LEGS = {
    "bone29": (1.35, 1.25, RUST), "bone42": (1.35, 1.25, RUST),               # thighs: feathered
    "bone30": (1.25, 1.25, RUST), "bone43": (1.25, 1.25, RUST),
    "bone31": (.62, .62, SHANK), "bone44": (.62, .62, SHANK),                 # shanks
    "bone32": (.70, .70, SHANK), "bone45": (.70, .70, SHANK),
}
MANE_FROM, MANE_KEEP = .215, .22                 # the chest's top line (before it is made stouter); how much of the spikes stays
COVERT_OUT = .315                               # how far from the middle the wing's face lies: just outside the chest
EMPTY = ("bone08", "bone09", "bone12", "bone13", "bone36", "bone37", "bone38", "bone39", "bone40")

# -- the head, in the head bone's frame (x across, y up, z forward to the beak; metres) ----------
# The combs sit from y = .286 up, over z -.08 .. .13, and the widest reach round the head at |x| = .10.
SKULL_C = np.array([0.0, 0.186, 0.085])
SKULL_R = np.array([0.088, 0.100, 0.108])
SKULL_RINGS = (34, 70, 106, 142)                # degrees from the front of the skull
BEAK_TIP = (0.0, 0.158, 0.300)
EYE_AT = (0.030, 0.045)                         # the eye patch's middle: above and in front of the skull's
EYE_SIZE = 0.0017                               # metres a texel
EYE_LIFT = 0.004
EYE_BOX = (4, 107, 54, 155)                     # Red XIII's open eye in his texture: left, top, right, bottom
CAPE_TOP, CAPE_TOP_R = np.array([0.0, 0.130, 0.040]), 0.082
CAPE_END, CAPE_END_R = np.array([0.0, 0.000, -0.090]), 0.150


def lit(colour, normal, lo: float = .55, hi: float = 1.25) -> np.ndarray:
    """`colour` as FF7 would have shaded a face with this normal in the model at rest: light from above
    and a little in front."""
    n = np.asarray(normal, float)
    n = n / max(np.linalg.norm(n), 1e-9)
    t = .5 + .5 * float(n @ LIGHT)
    return np.asarray(colour, float) * (lo + (hi - lo) * t)


LIGHT = np.array([.20, .86, .46]) / np.linalg.norm([.20, .86, .46])


def _ellipsoid(d) -> np.ndarray:
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    return SKULL_C + d / np.sqrt(((d / SKULL_R) ** 2).sum())


def _face_red(p) -> float:
    """How red the head is at a point: the bare face round the eye and down to the beak."""
    y, z = p[1] - SKULL_C[1], p[2] - SKULL_C[2]
    return float(pf.ramp(z, -.005, .05) * pf.ramp(-abs(y - .012), -.075, -.035))


def skull(turn: np.ndarray) -> fp.Soup:
    """A round head: 64 facets, feathered rust with the red face baked in, shaded as it stands in the stance."""
    n = 8
    rings = []
    for deg in SKULL_RINGS:
        a = np.radians(deg)
        rings.append([_ellipsoid([np.sin(a) * np.sin(2 * np.pi * (k + .5) / n), np.sin(a) * np.cos(2 * np.pi * (k + .5) / n), np.cos(a)])
                      for k in range(n)])
    front, back = _ellipsoid([0, 0, 1]), _ellipsoid([0, 0, -1])

    def colour(p):
        nrm = (p - SKULL_C) / SKULL_R ** 2
        red = _face_red(p)
        base = np.asarray(RUST, float) * (1 - red) + np.asarray(RED, float) * red
        return lit(base, turn @ nrm)

    tris = []
    for a, b in zip(rings, rings[1:]):
        for k in range(n):
            j = (k + 1) % n
            tris += [(a[k], a[j], b[j]), (a[k], b[j], b[k])]
    for k in range(n):
        j = (k + 1) % n
        tris.append((front, rings[0][j], rings[0][k]))
        tris.append((back, rings[-1][k], rings[-1][j]))
    return jf.facets(tris, [[colour(p) for p in t] for t in tris], SKULL_C)


def beak(turn: np.ndarray) -> fp.Soup:
    """The upper beak, four facets to a point that turns down a little, and the lower, three under it."""
    y0, z0 = SKULL_C[1], SKULL_C[2] + SKULL_R[2] * .80
    top, left, right, under = (np.array(v) for v in ((0, y0 + .040, z0), (.036, y0 - .008, z0), (-.036, y0 - .008, z0), (0, y0 - .022, z0 + .01)))
    tip = np.array(BEAK_TIP)
    low_l, low_r, low_u = (np.array(v) for v in ((.028, y0 - .024, z0), (-.028, y0 - .024, z0), (0, y0 - .058, z0 - .004)))
    low_tip = np.array([0, BEAK_TIP[1] - .018, BEAK_TIP[2] - .045])
    tris = [(top, left, tip), (top, tip, right), (left, under, tip), (under, right, tip),
            (low_l, low_u, low_tip), (low_u, low_r, low_tip), (low_r, low_l, low_tip)]
    centre = np.array([0, y0 - .01, z0 + .05])
    cols = []
    for t in tris:
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        if nrm @ (np.mean(t, 0) - centre) < 0:
            nrm = -nrm
        shade = lit(BEAK, turn @ nrm, .6, 1.2)
        cols.append([shade * (.72 if v is tip or v is low_tip else 1.0) for v in t])
    return jf.facets(tris, cols, centre)


def eye_patches(ff7: fp.Glb, size) -> tuple[fp.Soup, fp.Soup]:
    """Red XIII's open-eye polygons, once on each side of the head, flat on the skull's side with his texture
    coordinates kept; and a plain twin under each polygon in the red of the face, as FF7 has under its own."""
    s = jf.read(ff7, "bone05_mesh")
    uv = s.uv * size
    x0, y0, x1, y1 = EYE_BOX
    inside = (uv[..., 0] >= x0 - 1).all(1) & (uv[..., 0] <= x1 + 1).all(1) & (uv[..., 1] >= y0 - 1).all(1) & (uv[..., 1] <= y1 + 1).all(1)
    eye = s.take((s.mat == TEX) & inside)
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    out, twins = [], []
    for sign in (1, -1):
        px = eye.uv * size - mid                                    # texels from the middle of the eye picture
        z = SKULL_C[2] + EYE_AT[1] - px[..., 0] * EYE_SIZE          # the picture's left is towards the beak
        y = SKULL_C[1] + EYE_AT[0] - px[..., 1] * EYE_SIZE
        r = 1 - ((y - SKULL_C[1]) / SKULL_R[1]) ** 2 - ((z - SKULL_C[2]) / SKULL_R[2]) ** 2
        x = sign * (SKULL_R[0] * np.sqrt(np.clip(r, .05, 1)) + EYE_LIFT)
        pos = np.stack([x, y, z], -1)
        t = fp.Soup(pos, np.zeros_like(pos), np.ones_like(pos), eye.uv.copy(), eye.mat.copy())
        flip = t.normal[:, 0] * sign < 0
        t.pos[flip], t.uv[flip] = t.pos[flip][:, [0, 2, 1]], t.uv[flip][:, [0, 2, 1]]
        t.nrm = np.repeat(t.normal[:, None], 3, 1)
        out.append(t)
        twin = fp.Soup(t.pos.copy(), t.nrm.copy(), np.empty_like(t.pos), np.zeros_like(t.uv), np.full(len(t), PLAIN, object))
        twin.col[:] = jf.linear(np.asarray(RED, float) * .9)
        twins.append(twin)
    return fp.Soup.join(out), fp.Soup.join(twins)


def cape(turn: np.ndarray) -> fp.Soup:
    """The hackles from the head down over the neck: a cone of eight feathers with a pointed hem."""
    n = 8
    tris, cols = [], []
    axis = CAPE_END - CAPE_TOP
    axis = axis / np.linalg.norm(axis)
    u = np.cross(axis, [1, 0, 0])
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)

    def ring(c, r, k):
        a = 2 * np.pi * k / n
        return c + r * (np.cos(a) * u + np.sin(a) * v)

    for k in range(n):
        a, b = ring(CAPE_TOP, CAPE_TOP_R, k), ring(CAPE_TOP, CAPE_TOP_R, k + 1)
        c, d = ring(CAPE_END, CAPE_END_R, k), ring(CAPE_END, CAPE_END_R, k + 1)
        point = ring(CAPE_END + axis * .075, CAPE_END_R * 1.12, k + .5)
        for t in ((a, b, d), (a, d, c), (c, d, point)):
            nrm = np.mean(t, 0) - (CAPE_TOP + CAPE_END) / 2
            nrm = nrm - axis * (nrm @ axis)
            shade = lit(HACKLE, turn @ nrm, .5, 1.3)
            tris.append(t)
            cols.append([shade * (1.12 if p is a or p is b else .78 if p is point else .95) for p in t])
    return jf.facets(tris, cols, (CAPE_TOP + CAPE_END) / 2)


# -- feathers: flat blades with two faces ------------------------------------------------------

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
        c = (shade_root, (shade_root + shade_tip) / 2, shade_tip, (shade_root + shade_tip) / 2 * .8)
        tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        cols += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    pos, col = np.array(tris, float), np.array(cols, float)
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    return fp.Soup(pos, np.repeat(n[:, None], 3, 1), jf.linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


def spike(root, tip, width: float, colour, turn=np.eye(3)) -> fp.Soup:
    """A toe: three long facets from a small triangle at `root` to a point."""
    root, tip = np.asarray(root, float), np.asarray(tip, float)
    along = (tip - root) / np.linalg.norm(tip - root)
    a = np.cross(along, [0, 1, 0] if abs(along[1]) < .9 else [1, 0, 0])
    a = a / np.linalg.norm(a)
    b = np.cross(along, a)
    base = [root + (np.cos(t) * a + np.sin(t) * b) * width / 2 for t in (np.pi / 2, np.pi * 7 / 6, np.pi * 11 / 6)]
    tris, cols = [], []
    for k in range(3):
        t = (base[k], base[(k + 1) % 3], tip)
        nrm = np.mean(t, 0) - (root + tip) / 2
        shade = lit(colour, turn @ nrm, .55, 1.2)
        tris.append(t)
        cols.append([shade, shade, shade * .8])
    return jf.facets(tris, cols, (root + tip) / 2)


class Stance:
    """The model at rest: points and directions given in the model's frame (x across, his left positive; y up
    from the floor; z forward; metres), taken into a bone's."""

    def __init__(self, g: fp.Glb):
        self.frame = pf.frames(g)

    def turn(self, bone: str) -> np.ndarray:
        return self.frame[bone][:3, :3]

    def at(self, bone: str, p) -> np.ndarray:
        m = self.frame[bone]
        return m[:3, :3].T @ (np.asarray(p, float) - m[:3, 3])

    def along(self, bone: str, d) -> np.ndarray:
        return self.frame[bone][:3, :3].T @ np.asarray(d, float)

    def joint(self, bone: str) -> np.ndarray:
        return self.frame[bone][:3, 3].copy()

    def between(self, a: str, b: str, p) -> np.ndarray:
        """A point in bone `a`'s frame, in bone `b`'s."""
        q = self.frame[a][:3, :3] @ np.asarray(p, float) + self.frame[a][:3, 3]
        return self.at(b, q)


# -- the parts ---------------------------------------------------------------------------------

def ff7_part(ff7: fp.Glb, bone: str, x: float, y: float) -> fp.Soup:
    s = jf.read(ff7, bone + "_mesh")
    s = s.take(s.mat == PLAIN)                         # the tattoos lie on plain twins: nothing opens
    s.pos = s.pos * [x, y, 1.0]
    return s


def _gold(s: fp.Soup) -> np.ndarray:
    c = s.srgb.mean(1)
    return (c[:, 1] > c[:, 0] * .6) & (c[:, 0] > 60) & (c[:, 2] < c[:, 1] * .7)


def body(ff7: fp.Glb) -> dict[str, fp.Soup]:
    out = {}
    for bone, (x, y, colour) in BODY.items():
        s = ff7_part(ff7, bone, x, y)
        jf.repaint(s, np.ones(len(s), bool), colour, keep=.7)
        out[bone + "_mesh"] = s
    chest = out["bone03_mesh"]
    p = chest.pos
    p[..., 1] = np.where(p[..., 1] > 0, p[..., 1] * BACK / BODY["bone03"][1], p[..., 1])
    ridge = MANE_FROM * BACK                            # Red XIII's mane stands in spikes: a ruff, lower
    p[..., 1] = np.where(p[..., 1] > ridge, ridge + (p[..., 1] - ridge) * MANE_KEEP, p[..., 1])
    # the mane along the top of the chest, and the chest towards the neck: the hackles, a shade more orange
    pf.tint(chest, HACKLE, np.maximum(pf.ramp(p[..., 2], .30, .52), pf.ramp(p[..., 1], .22 * BACK, .30 * BACK)), keep=.7)
    return out


def wings(ff7: fp.Glb, st: Stance) -> dict[str, fp.Soup]:
    out = {}
    for bone, (x, y, colour) in WINGS.items():
        s = ff7_part(ff7, bone, x, y)
        jf.repaint(s, np.ones(len(s), bool), colour, keep=.7)
        if colour is WING:                              # the feathers' pale edges: towards the hind edge of the panel
            back = s.pos @ st.along(bone, (0, -.5, -1))
            lo, hi = np.percentile(back, 35), back.max()
            pf.tint(s, WING_EDGE, pf.ramp(back, lo, hi) * .7, keep=.7)
        out[bone + "_mesh"] = s
    for side, (arm, paw) in ((1, ("bone19", "bone21")), (-1, ("bone25", "bone27"))):
        elbow, wrist = st.joint(arm), st.joint(paw)
        out_dir = np.array([side, 0, 0])
        # the secondaries: four feathers hanging from the forearm, back and down to just off the floor
        parts = [out[arm + "_mesh"]]
        for k, t in enumerate((.05, .35, .65, .95)):
            root = elbow + (wrist - elbow) * t + out_dir * .012
            tip = np.array([root[0] + side * (.05 + .02 * k), .025 + .012 * k, root[2] - (.27 - .035 * k)])
            parts.append(blade(st.at(arm, root), st.at(arm, tip), .105, st.along(arm, out_dir + [0, .25, 0]), WING, WING_EDGE, st.turn(arm)))
        out[arm + "_mesh"] = fp.Soup.join(parts)
        # the primaries: four long feathers on the floor where the paw was, fanned forward and outward
        root = wrist + np.array([0, .01, -.02])
        parts = []
        for k, deg in enumerate((-12, 14, 40, 66)):
            a = np.radians(deg)
            reach = (.30, .31, .28, .22)[k]
            tip = np.array([root[0] + side * np.sin(a) * reach, .012 + .004 * k, root[2] + np.cos(a) * reach])
            parts.append(blade(st.at(paw, root), st.at(paw, tip), .085, st.along(paw, (0, 1, 0)), WING, WING_EDGE, st.turn(paw), widest=.5))
        out[paw + "_mesh"] = fp.Soup.join(parts)
    # the coverts: three broad feathers from each shoulder back along the flank, the folded wing's face
    for side, upper in ((1, "bone18"), (-1, "bone24")):
        shoulder = st.joint(upper)
        parts = [out[upper + "_mesh"]]
        for k in range(3):
            root = shoulder + np.array([side * .085, .085 - .05 * k, .04])
            tip = np.array([side * (COVERT_OUT + .008 * k), .365 - .095 * k, shoulder[2] - .43 + .03 * k])
            parts.append(blade(st.at(upper, root), st.at(upper, tip), .16, st.along(upper, (side, .25, 0)), RUST, WING_EDGE, st.turn(upper),
                               widest=.55))
        out[upper + "_mesh"] = fp.Soup.join(parts)
    return out


def legs(ff7: fp.Glb, st: Stance) -> dict[str, fp.Soup]:
    out = {}
    for bone, (x, y, colour) in LEGS.items():
        s = ff7_part(ff7, bone, x, y)
        bangle = _gold(s)
        jf.repaint(s, ~bangle, colour, keep=.6)
        if colour is SHANK and bangle.any():            # Red XIII's bangle: the leg bands, three colours up the shank
            z = s.pos[..., 2].mean(1)
            order = np.clip(((z - z[bangle].min()) / max(np.ptp(z[bangle]), 1e-6) * 3).astype(int), 0, 2)
            for k, band in enumerate(BANDS):
                jf.repaint(s, bangle & (order == k), band, keep=.4)
        elif bangle.any():
            jf.repaint(s, bangle, colour, keep=.6)
        out[bone + "_mesh"] = s
    for side, toes in ((1, "bone33"), (-1, "bone46")):
        root = st.joint(toes) + np.array([0, .004, .0])
        parts = []
        for deg, reach in ((-28, .15), (4, .18), (36, .15), (180, .08)):
            a = np.radians(deg)
            tip = np.array([root[0] + side * np.sin(a) * reach, .008, root[2] + np.cos(a) * reach])
            parts.append(spike(st.at(toes, root), st.at(toes, tip), .034, SHANK, st.turn(toes)))
        out[toes + "_mesh"] = fp.Soup.join(parts)
    return out


def saddle(st: Stance) -> fp.Soup:
    """The saddle hackles: three feathers a side from the top of the hips, falling over the root of the tail."""
    bone = "bone01"
    hips = st.joint(bone)
    parts = []
    for side in (1, -1):
        for k in range(3):
            root = hips + np.array([side * .03, .075, .02 - .05 * k])
            tip = root + np.array([side * (.15 - .03 * k), -.11 - .02 * k, -.20])
            parts.append(blade(st.at(bone, root), st.at(bone, tip), .10, st.along(bone, (side * .6, 1, 0)), HACKLE, np.asarray(HACKLE) * .7,
                               st.turn(bone)))
    return fp.Soup.join(parts)


def tail(st: Stance) -> fp.Soup:
    """The sickle feathers: three a side, leaning apart like a roof so they show from behind as from the side."""
    bone = "bone35"
    root = st.joint(bone) + np.array([0, .03, .03])
    parts = []
    for side in (1, -1):
        for deg, reach, lean in ((80, .30, .04), (58, .37, .08), (36, .38, .12), (14, .33, .15)):
            a = np.radians(deg)
            tip = root + np.array([side * lean, np.sin(a) * reach, -np.cos(a) * reach])
            flat = np.array([side * 1.0, .35, .25])
            parts.append(blade(st.at(bone, root + [side * .015, 0, 0]), st.at(bone, tip), .13, st.along(bone, flat), TAIL_SHEEN, TAIL,
                               st.turn(bone), widest=.5))
    return fp.Soup.join(parts)


def head(ff7: fp.Glb, st: Stance, size) -> tuple[dict[str, fp.Soup], dict]:
    turn = st.turn("bone05")
    eyes, twins = eye_patches(ff7, size)
    out = {"bone05_mesh": fp.Soup.join([skull(turn), beak(turn), cape(turn), twins, eyes])}
    # the wattles, on Red XIII's jaw: two red lobes under the beak
    lobes = []
    for sign in (1, -1):
        top = np.array([sign * .020, SKULL_C[1] - .050, SKULL_C[2] + SKULL_R[2] * .72])
        end = top + np.array([sign * .012, -.105, -.012])
        lobes.append(blade(st.between("bone05", "bone15", top), st.between("bone05", "bone15", end), .062,
                           st.along("bone15", turn @ np.array([sign * .8, 0, .6])), RED, np.asarray(RED) * .7, st.turn("bone15"), widest=.6))
    out["bone15_mesh"] = fp.Soup.join(lobes)
    # a hackle tuft on each of the two bones that carried his ear ornaments: they hang and swing
    for bone, sign in (("bone07", 1), ("bone11", -1)):
        j = st.joint(bone)
        feathers = []
        for k, (dz, reach) in enumerate(((.02, .17), (-.05, .20), (-.12, .18))):
            root = j + np.array([sign * .01, .02, dz])
            tip = root + np.array([sign * (.05 + .01 * k), -reach, -.06])
            feathers.append(blade(st.at(bone, root), st.at(bone, tip), .075, st.along(bone, (sign, .3, 0)), HACKLE, np.asarray(HACKLE) * .72,
                                  st.turn(bone)))
        out[bone + "_mesh"] = fp.Soup.join(feathers)
    return out, {"textured_polygons": len(eyes), "eye_twins": len(twins)}


# -- the eye picture ---------------------------------------------------------------------------

def eye_picture(size) -> Image.Image:
    """Red XIII's texture page with nothing on it but the eye, where his open eye was: the red of the bare face,
    a round orange eye with a black pupil, and a dark feathered brow slanting down to the beak (the picture's
    left)."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = EYE_BOX
    d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(*(int(v * .9) for v in RED), 255))
    cx, cy = (x0 + x1) // 2 - 1, (y0 + y1) // 2 + 3
    d.ellipse([cx - 15, cy - 14, cx + 15, cy + 14], fill=(46, 10, 8, 255))                # the rim
    d.ellipse([cx - 13, cy - 12, cx + 13, cy + 12], fill=(170, 96, 16, 255))
    d.ellipse([cx - 10, cy - 9, cx + 10, cy + 9], fill=(196, 132, 28, 255))
    d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(10, 6, 6, 255))
    d.rectangle([cx + 3, cy - 6, cx + 5, cy - 4], fill=(214, 206, 184, 255))              # the glint
    d.line([(x0 - 2, cy - 7), (x1 + 2, cy - 19)], fill=(40, 14, 8, 255), width=6)         # the brow
    a = np.asarray(img).copy()
    keep = np.zeros(a.shape[:2], bool)
    keep[y0 - 2:y1 + 3, x0 - 2:x1 + 3] = True
    a[~keep] = 0
    return Image.fromarray(a, "RGBA")


def add_texture(g: fp.Glb, name: str, png: bytes) -> None:
    """The container has no textured material (the kit model had no texture): one for palette row 0."""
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
        parts = body(ff7)
        parts.update(wings(ff7, st))
        parts.update(legs(ff7, st))
        top, report = head(ff7, st, size)
        parts.update(top)
    parts["bone35_mesh"] = tail(st)
    parts["bone01_mesh"] = fp.Soup.join([parts["bone01_mesh"], saddle(st)])
    if not any(m["name"] == TEX for m in g.doc["materials"]):
        add_texture(g, TEX, bp.indexed(eye_picture(size), 16))
    else:
        g.material(TEX, None, bp.indexed(eye_picture(size), 16))
    report = {"recipe": "mod/graphics/source/models/lil_jerry_ff7.py", "ff7_source": SOURCE, "container_sha256": g.sha, **report,
              "ff7_parts": sorted([*BODY, *WINGS, *LEGS]), "parts": {}}
    for name, s in sorted(parts.items()):
        set_part(g, name, s)
        report["parts"][name] = len(s)
    for bone in EMPTY:                                  # a mesh with no triangles: a bone without one keeps FF7's part
        mesh_of(g, bone + "_mesh")["primitives"] = []
    report["triangles"] = sum(report["parts"].values())
    g.doc.setdefault("extras", {})["fs7_lil_jerry_ff7"] = report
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

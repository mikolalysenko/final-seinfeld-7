"""The Wiz: Ramuh's summon re-shot as the electronics store's mascot (T245).

    uv run python mod/graphics/source/models/the_wiz.py            # mod/summons/the-wiz/LAMU.glb
    uv run python mod/graphics/source/models/the_wiz.py --out DIR --sheet
    uv run python mod/graphics/source/models/the_wiz.py --cards    # and the review cards

Mikola, 2026-11-11: "the current summons are just palette swaps, they need actual models";
and on this slot, when the agent pitched another guest: "i think ramuh is the wiz right".

The gag (docs/CAMEO_PITCHES.md): FF7's Ramuh is the old wizard with a staff who calls down
lightning. The show has its own wizard of electricity: the electronics store's mascot, a
grown man in a crown and a cape whose whole act is pointing at the camera: nobody beats him,
because he is the Wiz. The rock that heaves up under the lightning is his commercial's set.
Far off he stands on it with his fists on his hips, cape out behind him; he raises not a
staff but a television remote, and the lightning gathers on it in FF7's long look up at the
staff's tip; in the close shot from below he jabs a finger straight down the lens, twice,
mouth open, while the storm he ordered arrives. The banner reads "Nobody Beats Me!".

References: none on the NAS ($FS7_WORK/art-ref has no folder for him), so the costume is its
basics only: a gold crown and a cape. Their colours (a purple cape edged in gold), what he
wears under them (a shop-floor shirt and tie, grey trousers) and the remote are this
recipe's own. No logo, nothing branded.

Built by cameo_kit.py on Ramuh's skeleton (47 bones, clips of 60 and 20 frames). Ramuh has no
legs (his robe is one bone from the rock to his waist) and his arms are mostly sleeves, so the
figure uses his bones for other things than FF7 did:

* body: Cid's polygons from the base disc stood up straight, scaled and repainted: hips and
  chest as one torso in a white shirt, a tie, grey trousers, black shoes; hands as skin. The
  crown, the cape, the remote and a pointing finger are facets.
* head: Cid's face as jerry_ff7.cid_face leaves it; jerry_ff7's hair shell; eyes and raised
  brows as polygons where FF7's texels were; two mouths on two of Ramuh's ear bones, one
  shown at a time: a closed smirk, and wide open for the slogan.
* skeleton: Ramuh's tree and bone count; lengths within the importer's limits. Bone 1 (the
  robe) is bare and holds him up; his two beard chains run down inside the torso from the
  neck to the hips and their last three bones are the legs; the chain down his back is the
  cape, in two parts that swing; the staff's bone carries the remote. The effect's ball of
  lightning gathers at the end of that bone (seen: with his arm held out to the side the ball
  and the bolts went there with the remote), while FF7's camera tilts up to where the staff's
  tip was, so the remote is held straight up where Ramuh holds the staff.
* clips: clip 0 plays 11.3-15.3 s after the confirm (0-40 fists on his hips, far off; 40-52
  the remote goes up; 54-59 the mouth opens), clip 1 loops from 15.4 s (the remote held
  high, the left arm jabbing at the camera below twice a loop). His feet are planted on the
  rock and his face is kept over where Ramuh's head is.

Nothing is stored from the disc but the model this writes.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
from cameo_kit import BACK, DOWN, FWD, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FILE = "LAMU.BIN"
OUT = ROOT / "mod" / "summons" / "the-wiz" / "LAMU.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "ramuh"
FRAMES = {0: 60, 1: 20}

S = 1.2                                          # Cid's polygons to Ramuh's size: a man as tall as the old wizard
# stored colours, sRGB (the battle engine's light lifts them)
SHIRT, TIE, TROUSERS, SHOE = (196, 196, 190), (150, 24, 28), (86, 88, 98), (26, 22, 22)
CAPE, CAPE_DARK, GOLD, GOLD_DARK = (92, 34, 128), (58, 20, 86), (214, 168, 42), (150, 110, 24)
REMOTE, BUTTON_RED, BUTTON = (26, 26, 30), (206, 34, 30), (150, 152, 158)
WHITE, IRIS, PUPIL, LASH, BROW = (210, 204, 192), (60, 44, 30), (14, 8, 6), (20, 10, 6), (30, 18, 12)
MOUTH, TONGUE, TEETH, LIP = (50, 12, 12), (156, 60, 60), (212, 206, 190), (120, 62, 54)

# -- the figure's measures (units; "base" is the root, on the rock) ------------------------------
THIGH, SHIN, ANKLE = 254.0, 273.0, 89.0
LEG = THIGH + SHIN + ANKLE                        # the hips above the rock
TORSO = 320.0                                    # hips to the bottom of the neck
NECK = 30.0
SHOULDER = (172.0, 262.0, -12.0)                 # the left shoulder from the hips
HIP = (58.0, 0.0, 0.0)
UPPER, FORE, HAND = 128.0, 164.0, 60.0
HEAD_K = 512 * 1.10 * S
PIVOT = (0.0, 30.0, 56.0)                        # inside the skull behind the mouth: where the two mouths turn
CAPE_AT = (0.0, TORSO - 14, -66.0)               # where the cape hangs from: the back of his collar
CAPE_A = 300.0                                   # the cape's upper part; the lower hangs from its end
GRIP = (0.0, -HAND, 30.0)                        # the remote in his right fist, from the wrist

HUMAN = kit.Human({
    "base": Part(None, (0, 0, 0)),
    "torso": Part("base", (0, LEG, 0)),
    "head": Part("torso", (0, TORSO + NECK, 0)),
    "mouth_shut": Part("head", PIVOT),
    "mouth_yell": Part("head", PIVOT),
    "upper_l": Part("torso", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "remote": Part("hand_r", GRIP),
    "thigh_l": Part("torso", HIP),
    "shin_l": Part("thigh_l", (0, -THIGH, 0)),
    "foot_l": Part("shin_l", (0, -SHIN, 0)),
    "thigh_r": Part("torso", (-HIP[0], HIP[1], HIP[2])),
    "shin_r": Part("thigh_r", (0, -THIGH, 0)),
    "foot_r": Part("shin_r", (0, -SHIN, 0)),
    "cape_a": Part("torso", CAPE_AT),
    "cape_b": Part("cape_a", (0, -CAPE_A, 0)),
})

_HEAD_JOINT = (0.0, TORSO + NECK, 0.0)           # from the hips: where Ramuh's beard chains and ear bones start

# Ramuh's bones (docs/RIGS.md "The Wiz on Ramuh")
BIND = kit.Binding(
    carry={
        2: ("torso", UP), 15: ("head", UP), 17: ("mouth_shut", UP), 19: ("mouth_yell", UP),
        7: ("upper_l", DOWN), 9: ("fore_l", DOWN), 12: ("hand_l", DOWN),
        39: ("upper_r", DOWN), 41: ("fore_r", DOWN), 43: ("hand_r", DOWN), 45: ("remote", DOWN),
        23: ("thigh_l", DOWN), 24: ("shin_l", DOWN), 25: ("foot_l", DOWN),
        29: ("thigh_r", DOWN), 30: ("shin_r", DOWN), 31: ("foot_r", DOWN),
        33: ("cape_a", DOWN), 34: ("cape_b", DOWN),
    },
    aim={1: ("torso", (0, 0, 0)),                                    # the robe's bone: bare, from the rock to his hips
         16: ("head", PIVOT), 18: ("head", PIVOT),                   # the ear bones: to where the mouths turn
         32: ("torso", CAPE_AT), 44: ("remote", (0, 0, 0))},
    ik=[((3,), (4, 5), "torso", SHOULDER, (0, 0, -1)),
        ((35,), (36, 37), "torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2]), (0, 0, -1)),
        ((20, 21), (22,), "torso", HIP, (0, 0, -1)),
        ((26, 27), (28,), "torso", (-HIP[0], HIP[1], HIP[2]), (0, 0, -1))],
    lengths={1: -round(LEG), 2: -round(TORSO), 14: -round(NECK),
             3: -150, 4: -60, 5: -70, 35: -150, 36: -60, 37: -70,
             7: -round(UPPER), 9: -100, 11: -round(FORE - 100), 39: -round(UPPER), 41: -100, 42: -round(FORE - 100),
             43: -round(HAND), 44: -round(abs(GRIP[2])),
             16: -round(float(np.linalg.norm(PIVOT))), 18: -round(float(np.linalg.norm(PIVOT))),
             20: -120, 21: -120, 22: -130, 26: -120, 27: -120, 28: -130,
             23: -round(THIGH), 24: -round(SHIN), 29: -round(THIGH), 30: -round(SHIN),
             32: -round(float(np.linalg.norm(np.subtract(CAPE_AT, _HEAD_JOINT)))), 33: -round(CAPE_A)},
)


# -- the parts ---------------------------------------------------------------------------------

def crown() -> Soup:
    """A gold band round the top of his head with six points (the face's frame, metres)."""
    c, r, y0, y1, y2 = np.array([0.0, 0.0, 0.012]), 0.120, 0.190, 0.236, 0.318
    n = 12
    ring = [(c + [r * math.cos(math.tau * k / n), 0, r * 1.08 * math.sin(math.tau * k / n)]) for k in range(n)]
    tris, cols = [], []
    for k in range(n):
        a, b = ring[k], ring[(k + 1) % n]
        tris += kit.quad(a + [0, y0, 0], b + [0, y0, 0], b + [0, y1, 0], a + [0, y1, 0])
        cols += [GOLD_DARK, GOLD]
        if k % 2 == 0:                              # a point over every other panel
            tip = (a + b) / 2 * 1.04 + [0, y2, 0]
            tris.append((a + [0, y1, 0], b + [0, y1, 0], tip))
            cols.append(GOLD)
    return kit.facets(tris, cols, c + [0, y1, 0], lit=(.3, .4))


def cape() -> tuple[Soup, Soup]:
    """The cape in two parts, each hanging from its own joint: from his collar to the small of his back, wider as it
    falls; from there to his calves. Purple outside, the hem and edges gold; a gold clasp band over the shoulders."""
    def panel(w0, w1, length, top_col, low_col, hem=None):
        xs0, xs1 = [-w0, -w0 * .4, w0 * .4, w0], [-w1, -w1 * .4, w1 * .4, w1]
        z0, z1 = [18, -16, -16, 18], [26, -22, -22, 26]
        tris, cols = [], []
        for i in range(3):
            a, b = (xs0[i], 0, z0[i]), (xs0[i + 1], 0, z0[i + 1])
            c, d = (xs1[i + 1], -length, z1[i + 1]), (xs1[i], -length, z1[i])
            tris += kit.quad(a, b, c, d)
            edge = i in (0, 2)
            cols += [[top_col, top_col, low_col], [top_col, low_col, low_col]] if not edge else \
                [[GOLD_DARK, top_col, low_col], [GOLD_DARK, low_col, GOLD_DARK]]
        out = kit.facets(tris, cols, (0, -length / 2, 200))                    # the outside faces back
        inside = kit.facets(tris, np.asarray(CAPE_DARK) * .8, (0, -length / 2, -200))
        parts = [out, inside]
        if hem is not None:
            h = [(xs1[i], -length, z1[i]) for i in range(4)]
            g = [(x, y - 26, z) for x, y, z in h]
            ht = [t for i in range(3) for t in kit.quad(h[i], h[i + 1], g[i + 1], g[i])]
            parts += [kit.facets(ht, hem, (0, -length, 200)), kit.facets(ht, np.asarray(hem) * .7, (0, -length, -200))]
        return Soup.join(parts)

    upper = panel(170, 300, CAPE_A, CAPE, CAPE)
    lower = panel(300, 390, 380, CAPE, CAPE_DARK, GOLD)
    return upper, lower


def remote() -> Soup:
    """A television remote held like a wand: a black slab out past his fist (along -Y, as the hand runs), a red button
    at its far end, rows of grey; the buttons face the way his palm does."""
    slab = kit.box((-28, -170, -13), (28, 44, 13), REMOTE, lit=(.3, .4))
    front = 14.0
    buttons = [kit.box((-10, -160, front - 2), (10, -140, front + 4), BUTTON_RED, lit=(0, 0))]
    for row, y in enumerate((-116, -94, -72, -50)):
        for x in (-14, 0, 14):
            buttons.append(kit.box((x - 5, y - 6, front - 2), (x + 5, y + 6, front + 3), BUTTON, lit=(0, 0)))
    return Soup.join([*buttons, slab])


def body(cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(S * 1.02, S, S * 1.05).paint(TROUSERS, keep=.5)
    belt = hips.centres[:, 1] > np.percentile(hips.pos[..., 1], 84)
    hips.paint(SHOE, belt, keep=.3)
    chest = cid.part(2, UP).scaled(S * .92, S, S * .98).paint(SHIRT, keep=.32, hi=1.18).moved((0, 80 * S, 0))
    front = float(chest.pos[..., 2].max())
    top = TORSO
    tie = kit.facets(kit.quad((-16, top - 30, front * .82 + 8), (16, top - 30, front * .82 + 8), (22, top - 190, front + 8), (-22, top - 190, front + 8))
                     + [((-22, top - 190, front + 8), (22, top - 190, front + 8), (0, top - 222, front + 6))], TIE, (0, top - 100, 0), lit=(.2, .2))
    knot = kit.box((-18, top - 34, front * .8), (18, top - 8, front * .8 + 16), np.asarray(TIE) * .85)
    clasp = kit.tube([(-150, top - 6, 20), (-80, top + 14, -50), (80, top + 14, -50), (150, top - 6, 20)], [(26, 12)] * 4, GOLD, sides=5,
                     caps=False, lit=(.4, .3))
    out["torso"] = Soup.join([tie, knot, clasp, chest, hips])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = ua.scaled(S * .95, UPPER / cid.length(7), S * .95).paint(SHIRT, keep=.4, hi=1.2)
    fa = fa.scaled(S * .9, FORE / cid.length(8), S * .9).paint(SHIRT, keep=.4, hi=1.2)
    hand = hand.scaled(S * .98).paint(skin, keep=.55)
    out["upper_l"], out["fore_l"], out["hand_l"] = ua, fa, Soup.join([hand, finger(hand, skin)])
    out["upper_r"], out["fore_r"], out["hand_r"] = ua.mirrored(), fa.mirrored(), hand.mirrored()
    th, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    out["thigh_l"] = th.scaled(S * .98, THIGH / cid.length(19), S * .98).paint(TROUSERS, keep=.5)
    out["shin_l"] = sh.scaled(S * .92, SHIN / cid.length(20), S * .92).paint(TROUSERS, keep=.5)
    out["foot_l"] = foot.scaled(S * .95, ANKLE / 82.0, S * .9).paint(SHOE, keep=.4)
    for part in ("thigh", "shin", "foot"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    return out


def finger(hand: Soup, skin) -> Soup:
    """The index finger out straight past the fist: the hand that points at you."""
    tip = float(hand.pos[..., 1].min())
    x = float(hand.pos[..., 0].mean())
    return kit.tube([(x + 3, tip + 18, 10), (x + 3, tip - 40, 10)], [10, 7], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))


def open_mouth(face) -> Soup:
    """One painted surface for the lip, teeth and tongue on the yelling mouth bone."""
    outer = np.array([(9, 17), (20, 10), (32, 8), (44, 10), (55, 17),
                      (52, 34), (44, 44), (32, 46.5), (20, 44), (12, 34)])
    centre = np.array([32, 27])
    inner = centre + (outer - centre) * [.91, .89]
    triangles, colours = [], []

    def panel(a, b, c, d, tone):
        triangles.extend(kit.quad(a, b, c, d))
        colours.extend([tone, tone])

    for i in range(len(outer)):
        j = (i + 1) % len(outer)
        panel(outer[i], outer[j], inner[j], inner[i], LIP)
    top, bottom = inner[:5], inner[5:][::-1]
    rows = [top]
    for heights in ([.12, .24, .23, .24, .12], [.84, .67, .57, .67, .84]):
        rows.append(top + np.asarray(heights)[:, None] * (bottom - top))
    rows.append(bottom)
    for upper, lower, tone in zip(rows, rows[1:], (TEETH, MOUTH, TONGUE)):
        for j in range(4):
            panel(upper[j], upper[j+1], lower[j+1], lower[j], tone)

    # A single depth for each shared texel. Sampling the normal independently
    # on the two sides of Cid's donor cell used to fold the lip at its corners.
    points = [[face.at(u, v, cell="mouth")[0] + [0., 0., .009] for u, v in tri] for tri in triangles]
    return kit.facets(points, np.array(colours), face.jf.SKULL)


def head() -> tuple[Soup, Soup, Soup, np.ndarray]:
    """Cid's face, dark hair under a gold crown, polygon eyes and raised brows; his two mouths, each for its own bone."""
    import jerry_ff7 as jf
    face = kit.Face(jaw=.10, nose=(.004, .002), strap=jf.HAIR_DARK, tone=(1.22, 1.22, 1.22))
    base = face.base
    hair = [kit.from_fp(s) for s in (jf.forehead(base), jf.sideburns(), jf.hair())]

    def eye(side: int) -> Soup:
        white = face.shape([(13, 29), (20, 23.5), (29, 21.5), (40, 23.5), (48, 29), (40, 35.5), (29, 37.5), (20, 35.5)], WHITE, .0050, side)
        iris = face.shape([(24, 24.5), (30, 23), (35, 25.5), (36, 30), (33, 35), (27, 36), (23, 32)], IRIS, .0068, side)
        pupil = face.shape([(27.5, 27), (31.5, 27), (32.5, 30.5), (29.5, 32.5), (26.5, 30.5)], PUPIL, .0082, side)
        lid = face.stroke([(13, 30), (19, 24.5), (29, 22), (40, 24), (49, 29)], [1.6, 2.4, 2.8, 2.4, 1.4], LASH, .0086, side)
        brow = face.stroke([(8, 13), (18, 8.5), (31, 6.5), (44, 8.5), (53, 14)], [4.0, 4.8, 5.0, 4.2, 2.6], BROW, .0092, side)     # arched: pleased
        return Soup.join([brow, lid, pupil, iris, white])

    # what lies on the face goes first (within one depth step the engine draws the polygon stored last first)
    parts = [face.both(eye), crown(), face.skin, face.patch(), *hair]
    at = np.asarray(jf.HEAD_AT, float) * 512 * S
    whole = Soup.join(parts).scaled(HEAD_K).moved(at)
    shut = Soup.join([                                                    # the salesman's closed smile: both corners up
        face.stroke([(11, 19), (17, 23), (25, 25), (32, 25.5), (39, 25), (47, 23), (53, 19)], 2.2, np.asarray(MOUTH) * 1.2, .0060, cell="mouth"),
        face.stroke([(26, 31), (38, 31)], 1.3, np.asarray(base) * .62, .0060, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    wide = open_mouth(face).scaled(HEAD_K).moved(at)
    pivot = np.asarray(PIVOT, float)
    return whole, shut.moved(-pivot), wide.moved(-pivot), base


def parts() -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    whole, shut, wide, base = head()
    out = body(cid, np.clip(np.asarray(base) * 1.02, 0, 255))
    out["head"], out["mouth_shut"], out["mouth_yell"] = whole, shut, wide
    out["cape_a"], out["cape_b"] = cape()
    out["remote"] = remote()
    return out, {"ff7_source": "CID", "scale": S, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

SHOWN, HIDDEN = np.eye(3), kit.ry(180)
FEET = {"l": (HIP[0] + 26, ANKLE, 10.0), "r": (-HIP[0] - 26, ANKLE, 10.0)}       # his ankles, planted on the rock


def ff7_head(clip: int) -> list[np.ndarray]:
    """Where Ramuh's head is from his root in each frame of FF7's clip (the figure's frame)."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[15].mesh.vertices, float)
    out = []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[15]
        out.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3] - np.asarray(pos, float)))
    return out


def ff7_root(clip: int) -> list[np.ndarray]:
    model, _ = kit.creature(FILE)
    return [kit.FLIP @ np.asarray(pos, float) for pos, _ in model.clips()[0][clip][1].frames]


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# key poses: part -> (pitch, yaw, roll[, twist]) degrees; the left arm is at +X
# fists on his hips, chest out
AKIMBO = {"torso": (-4, 0, 0), "head": (-4, 0, 0),
          "upper_l": (12, 0, 40, -36), "fore_l": (-100, 0, 0), "hand_l": (0, 0, 0),
          "upper_r": (12, 0, -40, 36), "fore_r": (-100, 0, 0), "hand_r": (0, 0, 0)}
# the remote goes up where the staff does; the left fist stays on his hip
RAISED = {**AKIMBO, "torso": (-6, 0, 0), "head": (-10, 0, 0),
          "upper_r": (-10, 0, -164, 0), "fore_r": (-8, 0, 0), "hand_r": (0, 0, 0)}
# the point: the left arm out at the camera below him (two key poses the jab goes between)
POINT = {**RAISED, "torso": (13, -6, 0), "head": (4, 4, 0),
         "upper_l": (-64, -10, 4, 0), "fore_l": (-2, 0, 0), "hand_l": (0, 0, 0)}
COCKED = {**RAISED, "torso": (-4, 4, 0), "head": (0, 0, 0),
          "upper_l": (-20, 0, 26, 0), "fore_l": (-118, 0, 0), "hand_l": (0, 0, 0)}
KEYS = {0: [(0, AKIMBO), (40, AKIMBO), (52, RAISED), (59, COCKED)],
        1: [(0, COCKED), (3, POINT), (8, POINT), (11, COCKED), (13, POINT), (17, POINT), (19, COCKED)]}
# the face from where Ramuh's head is (left, up, forward): his feet stay on the rock, so only across and forward count
AIM = (0.0, 0.0, 0.0)


def performance(clip: int):
    root, head = ff7_root(clip), ff7_head(clip)

    def at(f: int):
        pose = {}
        for n in AKIMBO:
            v = kit.keyed([(k, (p[n] + (0,) * 4)[:4]) for k, p in KEYS[clip]], f)
            pose[n] = arm(*v) if n.startswith("upper") else turn(*v[:3])
        t = f / FRAMES[clip]
        if clip == 0 and f < 44:                         # far off: he looks his kingdom over, left and right
            pose["head"] = pose["head"] @ turn(0, 30 * math.sin(f / 44 * math.tau), 0)
        # the cape: out behind him, rising and falling (a whole number of beats to a clip, so the loop meets itself)
        beat = math.sin(math.tau * (2 * t if clip == 0 else t))
        pose["cape_a"] = turn(26 + 8 * beat, 0, 0)
        pose["cape_b"] = turn(14 + 12 * math.sin(math.tau * (2 * t if clip == 0 else t) - 1.0), 0, 0)
        yelling = clip == 1 or f >= 54
        pose["mouth_shut"], pose["mouth_yell"] = (HIDDEN, SHOWN) if yelling else (SHOWN, HIDDEN)
        # his feet stay where they are on the rock whatever the torso does
        fig = HUMAN.fk(pose)
        for side in ("l", "r"):
            thigh, shin = kit.reach(fig["thigh_" + side][1], FEET[side], THIGH, SHIN, FWD)
            pose["world:thigh_" + side], pose["world:shin_" + side], pose["world:foot_" + side] = thigh, shin, np.eye(3)
        k = min(f, len(root) - 1)
        r, j = fig["head"]
        face = j + r @ (np.array([0, .09, .15]) * HEAD_K)
        shift = head[k] + np.asarray(AIM, float) - face
        return pose, root[k] + [shift[0], 0.0, shift[2]]
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "torso")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/the_wiz.py", "cameo": "The Wiz", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/the-wiz)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/ramuh/)")
    a = ap.parse_args()
    out = (a.out / "LAMU.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    if a.cards:
        kit.cards(out, CARDS, "the-wiz", "The Wiz (Ramuh's summon, LAMU)", "anim00", 20, [20, 56], (15, 17, 19), [20, 58],
                  more={"anim01": [5, 11]})
    if a.sheet:
        kit.preview(out, out.with_name("LAMU-close.png"), "anim00", [20, 56], yaws=(0, 35, 90, 180), size=(300, 400), close=True,
                    title="The Wiz (LAMU): fists on hips, the remote up")
        kit.preview(out, out.with_name("LAMU-close1.png"), "anim01", [5, 11], yaws=(0, 35, 90, 180), size=(300, 400), close=True,
                    title="The Wiz (LAMU): the point")
        kit.preview(out, out.with_name("LAMU-head.png"), "anim00", [20, 58], yaws=(0, 35, 90, 180), size=(300, 300), only=(15, 17, 19),
                    title="The Wiz (LAMU): the head")


if __name__ == "__main__":
    main()

"""The Junior Mint's patient: Phoenix's summon given a creature of its own (T253).

    uv run python mod/graphics/source/models/the_patient.py            # mod/summons/junior-mint/PHOENIX.glb
    uv run python mod/graphics/source/models/the_patient.py --out DIR --sheet
    uv run python mod/graphics/source/models/the_patient.py --cards    # and the review cards

Mikola, 2026-11-11, on the first three re-shot cameos: "the summons are great. can you go do
the rest of them?"; and before them: "the current summons are just palette swaps, they need
actual models", "the redone cameos need to be really funny".

The gag (docs/CAMEO_PITCHES.md): the Cameo is the Junior Mint, the one that fell into the
patient during the operation, and he got better. FF7's Phoenix opens with a small bright thing
dropping to the floor; fire erupts where it lands. That is the mint going in. What rises out
of the fire, in the bird's place, is the patient off the operating table, cured: a man in a
theatre cap and a hospital gown, arms spread like wings, the mint held up in his fingers like
a relic. Then he turns to fly off, and a hospital gown is open at the back.

References: none on the NAS for the patient ($FS7_WORK/art-ref has no folder for him), and the
show never shows more of him than a draped body on the table. So he is nobody in particular:
a middle-aged man, a mint-green gown and cap of this recipe's own, a chocolate mint with a
white middle. Nothing branded: the mint is a plain dark disc.

Built by cameo_kit.py on Phoenix's skeleton (48 bones, clips of 45, 30 and 30 frames):

* body: Cid's polygons from the base disc stood up straight and repainted: the chest as the
  gown in front and at the sides and bare skin down the middle of the back, short sleeves,
  bare arms and legs, the hips as skin. The gown below the waist is its own part, a bell open
  at the back that hangs plumb and swings; its ties, the cap and the mint are facets.
* head: Cid's face as jerry_ff7.cid_face leaves it under a theatre cap; polygon eyes, raised
  brows, one mouth: a closed, blissful smile.
* skeleton: Phoenix's tree and bone count, lengths within the importer's limits. The bird's
  body bone is his torso, its neck and head his; its wings are his arms (2 / 11 bare to the
  shoulders, 6-8 / 15-17 the arm); its legs his; the bare bone under its tail (22) reaches his
  waist and the middle tail bone (29) carries the gown. Streamers and tail feathers carry
  nothing.
* clips: FF7's frame counts and FF7's root (the effect lifts the creature through the fire
  itself); his face is where the bird's head is.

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
FILE = "PHOENIX.BIN"
OUT = ROOT / "mod" / "summons" / "junior-mint" / "PHOENIX.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "phoenix"
FRAMES = {0: 45, 1: 30, 2: 30}

S = 1.3                                          # Cid's polygons to the bird's size: his face where its head is
# stored colours, sRGB (the battle engine's light lifts them)
GOWN, GOWN_DARK, GOWN_IN, TIE = (150, 200, 176), (112, 160, 138), (96, 136, 118), (206, 226, 214)
CAP, CAP_BAND = (136, 190, 178), (100, 150, 140)
MINT, MINT_EDGE, MINT_WHITE = (54, 30, 22), (34, 18, 14), (222, 226, 216)
WHITE, IRIS, PUPIL, LASH, BROW, LIP = (212, 206, 196), (70, 52, 34), (14, 8, 6), (22, 12, 8), (58, 40, 30), (128, 62, 54)

# -- the figure's measures (units; the pelvis is the root) ---------------------------------------
TORSO = 267.0 * S                                # pelvis to the bottom of the neck
RISE = 200.0 * S                                 # how far up the torso its bone ends: where the bird's neck and wings start
NECK = TORSO - RISE + 26.0 * S                   # from there to where the head turns
SHOULDER = (150.0 * S, 216.0 * S, -10.0 * S)     # the left shoulder from the pelvis
HIP = (62.0 * S, 0.0, 0.0)
UPPER, FORE, HAND = 106.0 * S, 130.0 * S, 52.0 * S
THIGH, SHIN, ANKLE = 189.0 * S, 200.0 * S, 62.0 * S
HEAD_K = 512 * 1.10 * S * 1.12                   # a little larger than life: it is what the close shot is on
EYES = (0.0, 0.09 * HEAD_K, 0.15 * HEAD_K)       # the middle of his face from the head's joint
WAIST = (0.0, 78.0 * S, 0.0)                     # where the gown's bell hangs from
BELL = 268.0 * S                                 # its length: to his knees

HUMAN = kit.Human({
    "pelvis": Part(None, (0, 0, 0)),
    "torso": Part("pelvis", (0, 0, 0)),
    "head": Part("torso", (0, RISE + NECK, 0)),
    "boom": Part("torso", (0, RISE, 0)),          # no polygons: swings the bird's own neck and head bones, bare,
    "focus": Part("boom", (0, NECK, 0)),          # ... whose end FF7's close camera follows (docs/SUMMONS.md)
    "upper_l": Part("torso", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "gown": Part("torso", WAIST),
    "thigh_l": Part("pelvis", HIP),
    "shin_l": Part("thigh_l", (0, -THIGH, 0)),
    "foot_l": Part("shin_l", (0, -SHIN, 0)),
    "thigh_r": Part("pelvis", (-HIP[0], 0, 0)),
    "shin_r": Part("thigh_r", (0, -THIGH, 0)),
    "foot_r": Part("shin_r", (0, -SHIN, 0)),
})


def _len(v: float) -> int:
    return -int(round(v))


_REACH = float(np.linalg.norm(np.subtract(SHOULDER, (0, RISE, 0))))      # the end of the body's bone to a shoulder

# Phoenix's bones (docs/RIGS.md "The patient on Phoenix")
BIND = kit.Binding(
    carry={
        1: ("torso", UP), 5: ("head", UP),
        6: ("upper_l", DOWN), 7: ("fore_l", DOWN), 8: ("hand_l", DOWN),
        15: ("upper_r", DOWN), 16: ("fore_r", DOWN), 17: ("hand_r", DOWN),
        19: ("thigh_l", DOWN), 20: ("shin_l", DOWN), 21: ("foot_l", DOWN),
        45: ("thigh_r", DOWN), 46: ("shin_r", DOWN), 47: ("foot_r", DOWN),
        29: ("gown", DOWN),
    },
    aim={2: ("torso", SHOULDER), 11: ("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
         9: ("focus", (0, 0, 0)),                                      # the bird's neck, bare: what the camera follows is at its end
         18: ("pelvis", HIP), 44: ("pelvis", (-HIP[0], 0, 0)),
         22: ("gown", (0, 0, 0))},
    ik=[((3,), (4,), "head", (0, 0, 0), (0, 0, -1))],                    # his head rides the left streamer, reached from the shoulder
    lengths={1: _len(RISE), 9: _len(NECK), 2: _len(_REACH), 11: _len(_REACH), 3: -200, 4: -170,
             6: _len(UPPER), 7: _len(FORE), 15: _len(UPPER), 16: _len(FORE),
             18: _len(HIP[0]), 44: _len(HIP[0]), 19: _len(THIGH), 20: _len(SHIN), 45: _len(THIGH), 46: _len(SHIN),
             22: _len(WAIST[1])},
)


# -- the parts ---------------------------------------------------------------------------------

def cap() -> Soup:
    """A theatre cap: a soft shell over his whole scalp down to the ears, a band round its edge (the face's frame, metres)."""
    c, r = np.array([0.0, 0.176, 0.012]), np.array([0.118, 0.112, 0.138])
    n, rings = 10, 5
    rnd = np.random.default_rng(11)
    top = c + [0, r[1], 0]
    rows = []
    for i in range(1, rings + 1):
        a = math.radians(100) * i / rings
        rows.append([c + r * (1 + .05 * rnd.uniform(-1, 1)) * np.array([math.sin(a) * math.sin(math.tau * k / n), math.cos(a), math.sin(a) * math.cos(math.tau * k / n)])
                     for k in range(n)])
    tris, cols = [], []
    for k in range(n):
        tris.append((top, rows[0][k], rows[0][(k + 1) % n]))
        cols.append(CAP)
    for i in range(rings - 1):
        for k in range(n):
            tris += kit.quad(rows[i][k], rows[i][(k + 1) % n], rows[i + 1][(k + 1) % n], rows[i + 1][k])
            cols += [CAP_BAND if i == rings - 2 else CAP] * 2
    return kit.facets(tris, cols, c, lit=(.5, .2))


def mint() -> Soup:
    """A chocolate mint held up between finger and thumb: a dark disc on edge to the camera, a bite out of it showing
    the white middle. From the wrist (the hand runs along -Y); the disc faces +Z."""
    c, r, t = np.array([0.0, -HAND - 84.0, 8.0]), 92.0, 14.0
    n = 10
    ring = [c + r * np.array([math.sin(math.tau * k / n), math.cos(math.tau * k / n), 0]) for k in range(n)]
    bite = {1, 2}                                   # the rim's corners that are bitten off
    rim = [p if k not in bite else c + (p - c) * .58 for k, p in enumerate(ring)]
    tris, cols = [], []
    for z, colour in ((t, MINT), (-t, MINT_EDGE)):
        for k in range(n):
            tris.append((c + [0, 0, z], rim[k] + [0, 0, z], rim[(k + 1) % n] + [0, 0, z]))
            cols.append(colour)
    for k in range(n):
        a, b = rim[k], rim[(k + 1) % n]
        tris += kit.quad(a + [0, 0, t], b + [0, 0, t], b + [0, 0, -t], a + [0, 0, -t])
        cols += [MINT_WHITE if (k in bite or (k + 1) % n in bite) else MINT_EDGE] * 2
    return kit.facets(tris, cols, c, lit=(.2, .3))


def bell() -> Soup:
    """The gown below the waist: a bell from the waist to his knees, open at the back (a gap a third of the way round),
    seen from inside too; a tie hanging at each edge. From the waist (along -Y)."""
    n = 9
    gap = math.radians(62)                          # half the opening, at the back
    angles = [gap + (math.tau - 2 * gap) * k / (n - 1) + math.pi for k in range(n)]          # round the front from one edge to the other
    rows = []
    for y, rx_, rz_ in ((0.0, 132 * S, 112 * S), (-70 * S, 150 * S, 126 * S), (-BELL, 176 * S, 150 * S)):
        rows.append([np.array([rx_ * math.sin(a), y, rz_ * math.cos(a)]) for a in angles])
    tris, cols = [], []
    for i in range(2):
        for k in range(n - 1):
            tris += kit.quad(rows[i][k], rows[i][k + 1], rows[i + 1][k + 1], rows[i + 1][k])
            cols += [[GOWN, GOWN, GOWN_DARK if i else GOWN], [GOWN, GOWN_DARK if i else GOWN, GOWN_DARK if i else GOWN]]
    out = kit.facets(tris, cols, (0, -BELL / 2, 0), lit=(.3, .4))
    inside = kit.facets(tris, GOWN_IN, (0, -BELL / 2, 0))
    inside = Soup(inside.pos[:, [0, 2, 1]].copy(), inside.col[:, [0, 2, 1]].copy())
    ties = [kit.tube([rows[0][k] + [0, -8 * S, 0], rows[0][k] * [.55, 1, 1.05] + [0, -44 * S, 0]], [5 * S, 4 * S], TIE, sides=4, lit=(.2, .2))
            for k in (0, n - 1)]
    return Soup.join([*ties, out, inside])


def body(cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(S * 1.04, S, S * 1.06).paint(skin, keep=.5)
    back = float(hips.pos[..., 2].min())
    low, high = float(hips.pos[..., 1].min()), float(hips.pos[..., 1].max())
    cleft = kit.facets(kit.quad((-5 * S, low + 6 * S, back - 3), (5 * S, low + 6 * S, back - 3), (3 * S, high * .5, back - 3), (-3 * S, high * .5, back - 3)),
                       np.asarray(skin) * .52, (0, 0, 0))
    chest = cid.part(2, UP).scaled(S * 1.0, S, S * 1.02).moved((0, 80 * S, 0))
    cen = chest.centres
    bare = (cen[:, 2] < 0) & (np.abs(cen[:, 0]) < 66 * S)                  # the gown gapes down the middle of his back
    chest.paint(GOWN, ~bare, keep=.36, hi=1.2)
    chest.paint(skin, bare, keep=.5)
    zb = float(chest.pos[..., 2].min())
    ties = []
    for y in (TORSO - 22 * S, TORSO - 120 * S):                            # two bows holding it shut, more or less
        ties += [kit.box((-70 * S, y - 7 * S, zb - 8), (70 * S, y + 7 * S, zb - 2), TIE, lit=(.2, .2)),
                 kit.box((-16 * S, y - 16 * S, zb - 14), (16 * S, y + 16 * S, zb - 6), np.asarray(TIE) * .92, lit=(.2, .2))]
    collar = kit.tube([(0, TORSO - 6 * S, 0), (0, TORSO + 12 * S, 0)], [(74 * S, 60 * S), (62 * S, 52 * S)], GOWN_DARK, sides=8, caps=False, lit=(.3, .3))
    out["torso"] = Soup.join([cleft, *ties, collar, chest, hips])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = ua.scaled(S * .98, UPPER / cid.length(7), S * .98)
    sleeve = ua.centres[:, 1] > -UPPER * .55                               # short sleeves
    ua.paint(GOWN, sleeve, keep=.4, hi=1.2)
    ua.paint(skin, ~sleeve, keep=.5)
    fa = fa.scaled(S * .92, FORE / cid.length(8), S * .92).paint(skin, keep=.5)
    hand = hand.scaled(S * .98).paint(skin, keep=.55)
    out["upper_l"], out["fore_l"], out["hand_l"] = ua, fa, hand
    out["upper_r"], out["fore_r"], out["hand_r"] = ua.mirrored(), fa.mirrored(), Soup.join([mint(), hand.mirrored()])
    th, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    out["thigh_l"] = th.scaled(S * .98, THIGH / cid.length(19), S * .98).paint(skin, keep=.5)
    out["shin_l"] = sh.scaled(S * .9, SHIN / cid.length(20), S * .9).paint(skin, keep=.5)
    out["foot_l"] = foot.scaled(S * .92, ANKLE / 82.0, S * .86).paint(GOWN_DARK, keep=.4)        # paper slippers
    for part in ("thigh", "shin", "foot"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    out["gown"] = bell()
    return out


def head() -> tuple[Soup, np.ndarray]:
    """Cid's face under the cap: polygon eyes, raised brows, a closed smile."""
    import jerry_ff7 as jf
    face = kit.Face(jaw=.06, nose=(.004, .002), strap=CAP_BAND, tone=(1.26, 1.24, 1.22))
    base = face.base

    def eye(side: int) -> Soup:
        white = face.shape([(14, 30), (20, 25), (29, 23), (40, 25), (47, 30), (40, 35), (29, 36.5), (20, 35)], WHITE, .0050, side)
        iris = face.shape([(24, 25), (30, 23.5), (35, 26), (36, 30), (33, 34.5), (27, 35.5), (23, 32)], IRIS, .0068, side)
        pupil = face.shape([(27.5, 27), (31.5, 27), (32.5, 30.5), (29.5, 32.5), (26.5, 30.5)], PUPIL, .0082, side)
        lid = face.stroke([(13, 30), (19, 25), (29, 22.5), (40, 24.5), (49, 29.5)], [1.6, 2.4, 2.8, 2.4, 1.4], LASH, .0086, side)
        brow = face.stroke([(8, 12), (18, 7), (31, 5), (44, 7.5), (53, 13)], [3.6, 4.4, 4.6, 4.0, 2.6], BROW, .0092, side)        # up: wonder
        return Soup.join([brow, lid, pupil, iris, white])

    smile = Soup.join([                                                    # closed, both corners well up
        face.stroke([(10, 17), (16, 22.5), (24, 25.5), (32, 26.5), (40, 25.5), (48, 22.5), (54, 17)], [1.8, 2.4, 2.6, 2.6, 2.6, 2.4, 1.8],
                    np.asarray(LIP) * .7, .0062, cell="mouth"),
        face.stroke([(25, 32), (39, 32)], 1.3, np.asarray(base) * .64, .0060, cell="mouth"),
    ])
    # what lies on the face goes first (within one depth step the engine draws the polygon stored last first)
    whole = Soup.join([face.both(eye), smile, face.skin, face.patch(), kit.from_fp(jf.forehead(base)), cap()])
    return whole.scaled(HEAD_K).moved(np.asarray(jf.HEAD_AT, float) * 512 * S), base


def parts() -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    whole, base = head()
    out = body(cid, np.clip(np.asarray(base) * 1.03, 0, 255))
    out["head"] = whole
    return out, {"ff7_source": "CID", "scale": S, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

def ff7_track(clip: int, bone: int = 10) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """FF7's clip: the root's place in each frame, and where the middle of the bird's head is (the figure's frame)."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[bone].mesh.vertices, float)
    roots, mids = [], []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[bone]
        roots.append(kit.FLIP @ np.asarray(pos, float))
        mids.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3]))
    return roots, mids


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    """An upper arm from hanging: `roll` out to the side, `pitch` forward (negative) or back, `yaw` round the body,
    `twist` about its own length (which way the elbow folds)."""
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# key poses: part -> (pitch, yaw, roll[, twist]) degrees; the left arm is at +X. "pelvis" turns the whole of him.
LEGS = {"thigh_l": (-6, 0, 4), "shin_l": (14, 0, 0), "foot_l": (30, 0, 0), "thigh_r": (4, 0, -4), "shin_r": (22, 0, 0), "foot_r": (34, 0, 0)}
# off the table: arms coming up from his sides, the face lifted
WAKING = {"pelvis": (0, 0, 0), "torso": (-8, 0, 0), "head": (-18, 0, 0),
          "upper_l": (0, 0, 28, 0), "fore_l": (-10, 0, 0), "hand_l": (0, 0, 0),
          "upper_r": (0, 0, -28, 0), "fore_r": (-10, 0, 0), "hand_r": (0, 0, 0), **LEGS}
# cured: the arms out like wings, palms up, chest out
RISEN = {"pelvis": (0, 0, 0), "torso": (-10, 0, 0), "head": (-10, 0, 0),
         "upper_l": (0, 0, 96, 0), "fore_l": (0, 0, 10, 0), "hand_l": (0, 0, 0),
         "upper_r": (0, 0, -96, 0), "fore_r": (0, 0, -10, 0), "hand_r": (0, 0, 0), **LEGS}
# the relic: the mint held up in front of his face in his right hand, his eyes on it; the left arm still out
RELIC = {"pelvis": (0, 0, 0), "torso": (-6, 0, 0), "head": (-14, -12, 0),
         "upper_l": (0, 0, 96, 0), "fore_l": (0, 0, 10, 0), "hand_l": (0, 0, 0),
         "upper_r": (-36, 0, -128, 0), "fore_r": (-28, 0, 0), "hand_r": (0, 0, 0), **LEGS}
# away: his back to you, flying off, the arms out, the legs trailing
AWAY = {"pelvis": (18, 180, 0), "torso": (6, 0, 0), "head": (-16, 0, 0),
        "upper_l": (0, 0, 100, 0), "fore_l": (0, 0, 8, 0), "hand_l": (0, 0, 0),
        "upper_r": (0, 0, -100, 0), "fore_r": (0, 0, -8, 0), "hand_r": (0, 0, 0),
        "thigh_l": (10, 0, 6), "shin_l": (26, 0, 0), "foot_l": (40, 0, 0), "thigh_r": (20, 0, -6), "shin_r": (14, 0, 0), "foot_r": (40, 0, 0)}
KEYS = {0: [(0, WAKING), (7, RISEN), (11, RISEN), (16, RELIC), (25, RELIC), (28, AWAY), (44, AWAY)],
        1: [(0, AWAY), (29, AWAY)],
        2: [(0, AWAY), (29, AWAY)]}
# Clip 0 against the cast (frames; 15 a second): 0-20 FF7 shows him whole, small, rising through the fire; 21-35 is FF7's
# one close shot, on the bird's head and breast (a second); 36-40 he is seen once more, far off, past the enemy; then
# the camera goes behind the enemy, which hides him (docs/SUMMONS.md).
# the mint held up: how much (0-1) by frame of clip 0, and where his right hand is then (from the head's joint, in the
# torso's frame: beside his face, inside the close shot)
HELD = [(0, 0.0), (10, 0.0), (16, 1.0), (25, 1.0), (27, 0.0)]
HOLD_AT = (-176.0 * S, 44.0 * S, 110.0 * S)
# FF7's close camera follows the bird's head bone, so that bone is bare and steered: at his face (0) and then, when he
# has turned away, swung down his back to the seat of the gown (1)
SEAT = [(0, 0.0), (25, 0.0), (28, 1.0)]
# and how far above that he is: in the last clip FF7's camera looks over the enemy, and only something well above
# where the bird flew shows over its tail
SWING = 180.0                                    # how far the camera's bone swings from his neck: straight down his back
LIFT = {0: [(0, 0.0), (38, 0.0), (44, 1250.0)], 1: [(0, 1250.0)], 2: [(0, 1250.0)]}


def performance(clip: int):
    roots, heads = ff7_track(clip)
    n = FRAMES[clip]

    def at(f: int):
        pose = {}
        for name in WAKING:
            v = kit.keyed([(k, (p[name] + (0,) * 4)[:4]) for k, p in KEYS[clip]], f)
            pose[name] = arm(*v) if name.startswith("upper") else turn(*v[:3])
        beat = math.sin(math.tau * f / n * (3 if clip == 0 else 2))          # whole beats to a clip: the loops meet
        seat = float(kit.keyed(SEAT, f)) if clip == 0 else 1.0
        for side, sign in (("l", 1), ("r", -1)):                            # the arms beat a little, like wings
            pose["upper_" + side] = pose["upper_" + side] @ turn(0, 0, sign * 7 * beat)
        if seat >= 1:                                                      # flying off: a flutter kick
            kick = 14 * math.sin(math.tau * f / 10)
            pose["thigh_l"] = pose["thigh_l"] @ turn(kick, 0, 0)
            pose["thigh_r"] = pose["thigh_r"] @ turn(-kick, 0, 0)
        pose["boom"] = turn(-SWING * seat, 0, 0)                           # the camera's bone: up his neck, or down his back
        fig = HUMAN.fk(pose)
        focus = fig["focus"][1]
        held = float(kit.keyed(HELD, f)) if clip == 0 else 0.0
        if held > 0:                                                       # the right hand to beside his face, the mint to the camera
            goal = fig["head"][1] + fig["torso"][0] @ np.asarray(HOLD_AT, float)
            goal = fig["hand_r"][1] * (1 - held) + goal * held
            upper, lower = kit.reach(fig["upper_r"][1], goal, UPPER, FORE, (-0.8, -0.6, 0.1))
            pose["world:upper_r"], pose["world:fore_r"], pose["world:hand_r"] = upper, lower, lower
        # the gown's bell hangs plumb from his waist, swings as he rises and streams out behind him once he has turned
        facing = fig["pelvis"][0] @ FWD
        yaw = math.degrees(math.atan2(facing[0], facing[2]))
        pose["world:gown"] = kit.ry(yaw) @ turn(-(6 + 5 * beat) - 26 * seat, 0, 0)
        k = min(f, len(roots) - 1)
        r, j = fig["head"]
        face = j + r @ np.asarray(EYES, float)
        target = heads[k] + np.array([0.0, float(kit.keyed(LIFT[clip], f)), 0.0])
        place = target - (face * (1 - seat) + focus * seat)
        return pose, place
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "torso", "gown")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/the_patient.py", "cameo": "Junior Mint", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/junior-mint)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/phoenix/)")
    a = ap.parse_args()
    out = (a.out / "PHOENIX.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    title = "Junior Mint: the patient (Phoenix's summon, PHOENIX)"
    if a.cards:
        kit.cards(out, CARDS, "junior-mint", title, "anim00", 12, [2, 12, 20, 34], (5,), [20], more={"anim02": [0, 5]})
    if a.sheet:
        kit.preview(out, out.with_name("PHOENIX-close.png"), "anim00", [2, 12, 20, 34], yaws=(0, 35, 90, 180), size=(300, 380), close=True, title=title)
        kit.preview(out, out.with_name("PHOENIX-close1.png"), "anim01", [8, 24], yaws=(0, 35, 90, 180), size=(300, 380), close=True, title=title)
        kit.preview(out, out.with_name("PHOENIX-head.png"), "anim00", [20], yaws=(0, 35, 90, 180), size=(300, 300), only=(5,), title=title + ": the head")


if __name__ == "__main__":
    main()

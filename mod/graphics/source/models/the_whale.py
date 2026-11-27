"""The Whale: Leviathan's summon re-shot as the whale with the golf ball in its blowhole (T261).

    uv run python mod/graphics/source/models/the_whale.py            # mod/summons/the-whale/RIVA.glb
    uv run python mod/graphics/source/models/the_whale.py --out DIR --sheet
    uv run python mod/graphics/source/models/the_whale.py --cards    # and the review cards

Mikola, 2026-11-11: "the summons are great. can you go do the rest of them?"; earlier the same
day: "the current summons are just palette swaps, they need actual models", "for each of them
we will need a custom animation and model … the redone cameos need to be really funny". The
roster's guest for Leviathan was already The Whale; what was on screen was FF7's sea serpent
in grey.

The gag (docs/CAMEO_PITCHES.md): the sea was angry that day. Where FF7's serpent rears out of
the water a great whale comes up instead, and FF7's close shot of the serpent's head is the
top of the whale's: a white golf ball stuck in its blowhole, and a small bald man in glasses
standing next to it, arms out for balance. The whale breaches where the serpent arcs, with
him on it. In FF7's second close-up, built for the serpent's roar, the marine biologist
reaches in, pulls the obstruction out and holds it up, and the spout goes off beside him.
Then FF7's tidal wave. The banner reads "Is That a Titleist?".

References: the show stills in $FS7_WORK/art-ref/george (NAS, never in git: the bald crown,
the dark fringe, round wire glasses, a plaid shirt under a jacket, khakis) and george_ff7.py,
whose head this follows. The whale is a whale: the engraving and photographs credited in
references/animals (a humpback's long flippers, a pale belly, barnacles); the ball is plain
white, unbranded.

Built by cameo_kit.py on Leviathan's skeleton (47 bones, clips of 45, 45 and 30 frames):

* the whale: facets. Five lofted segments nose to tail (head, body, two of tail, flukes) on
  Leviathan's first two neck bones and first three tail bones, slate above and pale below,
  with flippers, a dorsal hump, eyes, the line of the mouth, barnacles. The head's bone runs
  from its joint to the blowhole, so everything that happens there hangs off Leviathan's
  remaining neck bones: the spout (a column of water that lies inside the head until it
  goes off), the man, the ball.
* George: Cid's polygons from the base disc, small (about 0.7 of the party's size, with a
  larger head so he reads), in a red plaid shirt under a brown jacket, khakis, sneakers;
  george_ff7's bald dome, fringe and glasses. He is one rigid part but for his arms: the
  right one is two parts and goes by a target, the left is one part.
* the ball: a faceted white ball as big as his head, on a bone of its own that two bare
  bones take wherever it is: in the blowhole, then in his hand.
* clips: FF7's shots are aimed at the serpent's head, so in every frame the whale's blowhole
  is put where the middle of that head is (tools/summon_clip_times.py: clip 0 plays 8.4-11.4
  s after the confirm, clip 1 11.5-14.3 s, clip 2 from 14.5 s). Clip 0: the whale comes up
  nose first and settles; he rides it, arms out, and points down at the ball in FF7's close
  shot. Clip 1: it rears, where the serpent arcs over; down again, level and broadside (nose
  on, its snout reached past FF7's roar camera and the engine drew none of its head: seen);
  from frame 27 he bends to the blowhole, and from 34 the ball is out, held up beside his
  head, the spout going off behind him. Clip 2: he holds it up; the flukes wave.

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
from frank_titan import Figure, split  # noqa: E402

ROOT = kit.ROOT
FILE = "RIVA.BIN"
OUT = ROOT / "mod" / "summons" / "the-whale" / "RIVA.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "leviathan"
FRAMES = {0: 45, 1: 45, 2: 30}

# stored colours, sRGB (the battle engine's light lifts them)
SLATE, SLATE_DARK, BELLY, BARNACLE = (74, 90, 108), (46, 58, 74), (176, 186, 188), (214, 212, 198)
EYE_WHITE, EYE_DARK, MOUTH_LINE = (206, 204, 194), (14, 12, 14), (30, 36, 46)
BALL, BALL_SHADE = (228, 226, 216), (176, 176, 170)
WATER, WATER_PALE = (150, 196, 226), (222, 236, 244)
JACKET, PLAID, KHAKI, SNEAKER = (92, 60, 36), (150, 34, 30), (150, 126, 86), (200, 198, 190)
WHITE, IRIS, PUPIL, BROW, MOUTH = (214, 208, 196), (70, 44, 26), (14, 10, 10), (40, 26, 18), (60, 18, 16)

# -- the whale's measures (units; its frame: Z to its nose, Y to its back, X to its left) -----------
BODY_LEN = 1300.0                                # the root (where body and tail meet) to the head's joint
HEAD_LEN = 1500.0                                # the head's joint to the tip of the nose
T1, T2, FLUKE = 950.0, 750.0, 520.0
BLOW = (0.0, 760.0, 430.0)                       # the blowhole from the head's joint: on top, behind the eyes
SPOUT = 820.0                                    # how high the spout stands
SPOUT_BONE = 174.0                               # the spout's bone, at its shortest
BALL_R = 112.0                                   # a golf ball as big as his head: it has to read
SEAT = (0.0, 44.0, 0.0)                          # the ball in the blowhole, from the blowhole

# -- George's (units; his part's frame is his own: Y up from his feet, Z his front) ----------------
G = .70                                          # Cid's polygons to his size on the whale
G_WIDE = 1.16                                    # stouter than Cid
THIGH, SHIN, ANKLE = 150 * G, 196 * G, 82 * G
TORSO = 326 * G                                  # hips to the base of his neck
NECK_AT = THIGH + SHIN + ANKLE + TORSO           # the base of his neck above his feet
SHOULDER = (150 * G * G_WIDE * .86, THIGH + SHIN + ANKLE + 262 * G, -8 * G)
UPPER, FORE, HAND = 112 * G, 140 * G, 60 * G
HEAD_K = 512 * 1.10 * G * 1.25                   # a larger head than life: the face's metres to units
STAND = (250.0, 742.0, 330.0)                    # where he stands, from the head's joint: beside the blowhole, to the whale's left
REACH_A = 140.0                                  # Leviathan's bones 7 and 8 run from his neck up and back down to his right shoulder
HOLD = (0.0, -HAND - BALL_R * .7, 24.0)          # the ball in his right hand, from the wrist
CHEST_UP, CHEST_LOW = 330.0, 330.0               # FF7's close shots are centred this far above his feet (the second: a strip of whale under them)

_SHOULDER_R = (-SHOULDER[0], SHOULDER[1], SHOULDER[2])
_A = (0.0, NECK_AT + REACH_A, 0.0)
_REACH_B = float(np.linalg.norm(np.subtract(_SHOULDER_R, _A)))

HUMAN = Figure({
    "body": Part(None, (0, 0, 0)),
    "head": Part("body", (0, 0, BODY_LEN)),
    "tail1": Part("body", (0, 0, 0)),
    "tail2": Part("tail1", (0, 0, -T1)),
    "flukes": Part("tail2", (0, 0, -T2)),
    "spout": Part("head", BLOW),
    "george": Part("head", STAND),
    "g_upper_r": Part("george", _SHOULDER_R),
    "g_fore_r": Part("g_upper_r", (0, -UPPER, 0)),
    "g_arm_l": Part("george", SHOULDER),
    "ball": Part(None, (0, 0, 0)),
})

# Leviathan's bones (docs/RIGS.md "The Whale on Leviathan")
BIND = kit.Binding(
    carry={
        1: ("body", FWD), 2: ("head", kit.unit(BLOW)), 32: ("tail1", BACK), 33: ("tail2", BACK), 34: ("flukes", BACK),
        3: ("spout", UP), 6: ("george", UP), 17: ("g_upper_r", DOWN), 18: ("g_fore_r", DOWN), 25: ("g_arm_l", DOWN), 12: ("ball", UP),
    },
    aim={7: ("george", _A), 8: ("george", _SHOULDER_R), 24: ("george", SHOULDER)},
    ik=[((4,), (5,), "george", (0, 0, 0), (0, 0, -1)),
        ((10,), (11,), "ball", (0, 0, 0), (0, 0, 1))],
    lengths={1: -round(BODY_LEN), 2: -round(float(np.linalg.norm(BLOW))), 3: -round(SPOUT_BONE), 4: -300, 5: -300,
             6: -round(NECK_AT), 7: -round(REACH_A), 8: -round(_REACH_B), 10: -370, 11: -420, 17: -round(UPPER),
             24: -round(float(np.linalg.norm(SHOULDER))), 32: -round(T1), 33: -round(T2)},
)


# -- the whale ---------------------------------------------------------------------------------

def loft(rings, sides: int = 10, caps: bool = False) -> Soup:
    """A segment of the whale along its length: rings (z, half width, half height, how far its middle is lifted), slate
    on its back and pale underneath."""
    pts = [(0, lift, z) for z, _, _, lift in rings]
    s = kit.tube(pts, [(rx, ry) for _, rx, ry, _ in rings], SLATE, sides=sides, caps=caps, lit=(.5, .15))
    z = s.pos[..., 2]
    zs = np.array([r[0] for r in rings], float)
    order = np.argsort(zs)
    ry = np.interp(z, zs[order], np.array([r[2] for r in rings], float)[order])
    lift = np.interp(z, zs[order], np.array([r[3] for r in rings], float)[order])
    under = np.clip((-(s.pos[..., 1] - lift) / np.maximum(ry, 1) - .15) / .45, 0, 1)[..., None]      # 0 on the back, 1 on the belly
    shade = s.col / np.asarray(SLATE, float)
    s.col = np.clip(np.asarray(SLATE, float) * shade * (1 - under) + np.asarray(BELLY, float) * np.maximum(shade, .88) * under, 0, 255)
    return s


def disc(at, normal, r: float, colour, sides: int = 6, off: float = 0.0) -> Soup:
    """A flat disc facing `normal`, `off` proud of `at`."""
    n = kit.unit(normal)
    f = kit.frame_of(n, UP if abs(n[1]) < .9 else FWD)
    c = np.asarray(at, float) + n * off
    rim = [c + r * (f[:, 1] * math.cos(math.tau * k / sides) + f[:, 2] * math.sin(math.tau * k / sides)) for k in range(sides)]
    return kit.facets([(c, rim[k], rim[(k + 1) % sides]) for k in range(sides)], colour, c - n * 100)


def whale_head() -> Soup:
    """From the head's joint to the nose: the blowhole on top, an eye and the line of the mouth on each side, barnacles."""
    rings = [(0, 820, 760, 0), (430, 800, 760, 0), (850, 690, 640, -30), (1180, 500, 450, -70), (1400, 290, 250, -110), (HEAD_LEN, 60, 60, -130)]
    skin = loft(rings, sides=10, caps=True)
    hole = disc(BLOW, UP, 150, SLATE_DARK, sides=8, off=6)
    parts = [hole]
    for sx in (1, -1):
        at = np.array([sx * 742, -40, 700])
        n = np.array([sx, .1, .25])
        parts += [disc(at, n, 34, EYE_DARK, off=20), disc(at, n, 62, EYE_WHITE, off=12)]
        line = [(sx * 815, -230, 60), (sx * 770, -250, 520), (sx * 620, -240, 960), (sx * 380, -220, 1280), (sx * 150, -190, 1440)]
        parts.append(kit.tube(line, [(16, 30)] * len(line), MOUTH_LINE, sides=3, caps=False, lit=(0, 0)))
    rng = np.random.default_rng(3)
    for _ in range(14):                                                    # barnacles on the snout
        z = rng.uniform(900, 1430)
        a = rng.uniform(-1.2, 1.2)
        rx, ry, lift = (np.interp(z, [r[0] for r in rings], [r[k] for r in rings]) for k in (1, 2, 3))
        at = np.array([rx * math.sin(a), lift + ry * math.cos(a), z])
        parts.append(disc(at, [math.sin(a), math.cos(a), .2], rng.uniform(18, 34), BARNACLE, sides=5, off=10))
    return Soup.join([*parts, skin])


def whale_body() -> Soup:
    """From the root to the head's joint, with the long flippers."""
    skin = loft([(0, 760, 700, 0), (650, 830, 760, 0), (BODY_LEN, 820, 760, 0)])
    parts = []
    for sx in (1, -1):                                                     # a humpback's flippers: long, pale underneath, knobbed
        a, b = np.array([sx * 770, -330, 1020]), np.array([sx * 760, -360, 560])
        tip = np.array([sx * 2050, -820, 180])
        mid1, mid2 = np.array([sx * 1500, -560, 820]), np.array([sx * 1450, -640, 330])
        top = kit.facets([(a, mid1, mid2), (a, mid2, b), (mid1, tip, mid2)], SLATE, (sx * 1300, -2000, 500))
        under = kit.facets([(a, mid1, mid2), (a, mid2, b), (mid1, tip, mid2)], BELLY, (sx * 1300, 2000, 500))
        parts += [top, under]
    return Soup.join([*parts, skin])


def whale_tail() -> tuple[Soup, Soup, Soup]:
    """The two tail segments (a small dorsal hump on the first) and the flukes."""
    t1 = loft([(0, 760, 700, 0), (-480, 610, 560, 20), (-T1, 420, 400, 40)])
    hump = kit.facets([((0, 560, -300), (60, 560, -620), (0, 760, -560)), ((0, 560, -300), (0, 760, -560), (-60, 560, -620)),
                       ((60, 560, -620), (-60, 560, -620), (0, 760, -560))], SLATE_DARK, (0, 300, -480))
    t2 = loft([(0, 420, 400, 40), (-400, 280, 270, 50), (-T2, 170, 160, 60)]).moved((0, 0, 0))
    lobes, pale = [], []
    for sx in (1, -1):
        root, notch = np.array([0, 60, 0.0]), np.array([0, 60, -FLUKE * .62])
        tip, lead = np.array([sx * 980, 60, -FLUKE]), np.array([sx * 520, 60, -90])
        tris = [(root, lead, notch), (lead, tip, notch)]
        lobes.append(kit.facets(tris, SLATE, (0, -2000, -300)))
        pale.append(kit.facets(tris, BELLY, (0, 2000, -300)))
    return Soup.join([hump, t1]), t2, Soup.join([*lobes, *pale])


def spout() -> Soup:
    """A column of water from the blowhole, wider as it rises, spray at the top."""
    col = kit.tube([(0, 0, 0), (0, SPOUT * .45, 0), (0, SPOUT * .8, 0), (0, SPOUT, 0)], [58, 92, 170, 250], [WATER, WATER, WATER_PALE, WATER_PALE],
                   sides=5, caps=True, lit=(.2, .2))
    return col


def ball() -> Soup:
    """A golf ball: a white faceted sphere (an octahedron cut once), plain."""
    v = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    tris = []
    for a, b, c in faces:
        p = [v[a], v[b], v[c]]
        m = [kit.unit(p[i] + p[(i + 1) % 3]) for i in range(3)]
        tris += [(p[0], m[0], m[2]), (p[1], m[1], m[0]), (p[2], m[2], m[1]), (m[0], m[1], m[2])]
    pos = np.array(tris, float) * BALL_R
    cols = [BALL if i % 4 != 3 else BALL_SHADE for i in range(len(pos))]
    return kit.facets(pos, np.array(cols, float), (0, 0, 0), lit=(.35, .25))


# -- George -----------------------------------------------------------------------------------

def george_head() -> Soup:
    """Cid's face with george_ff7's jaw, nose, bald dome, fringe and glasses; eyes, raised brows and an open mouth as
    polygons. From his neck."""
    import george_ff7 as gf
    import jerry_ff7 as jf
    face = kit.Face(jaw=gf.JAW, nose=gf.NOSE, tone=gf.TONE)
    base = face.base
    dark = (face.skin.col.mean((1, 2)) < 60) & (face.skin.centres[:, 1] < .075)
    face.skin.col[dark] = np.clip(np.asarray(base) * .7, 0, 255)

    def eye(side: int) -> Soup:
        white = face.shape([(13, 29), (20, 23), (29, 21), (40, 23), (48, 29), (40, 36), (29, 38), (20, 36)], WHITE, .0110, side)
        iris = face.shape([(25, 25), (31, 24), (35, 27), (35, 32), (31, 35), (26, 34), (23, 30)], IRIS, .0128, side)
        brow = face.stroke([(6, 9), (18, 9.5), (32, 12), (46, 16), (54, 20)], [4.4, 4.8, 4.6, 3.8, 2.6], BROW, .0152, side)       # up in the middle: worry
        return Soup.join([brow, iris, white])

    mouth = face.shape([(22, 20), (32, 18.5), (42, 20), (40, 30), (32, 33), (24, 30)], MOUTH, .0200, cell="mouth")
    patch = face.patch()
    parts = [face.both(eye), mouth, kit.from_fp(gf.glasses()), face.skin.without_backing(patch),
             split(patch, 1), kit.from_fp(gf.dome(base)), kit.from_fp(gf.fringe())]
    at = np.asarray(jf.HEAD_AT, float) * 512 * G
    return Soup.join(parts).scaled(HEAD_K).moved(at), base


def george(cid: kit.Source) -> dict[str, Soup]:
    whole, base = george_head()
    skin = np.clip(np.asarray(base) * 1.0, 0, 255)
    w = G * G_WIDE
    hips = cid.part(1, UP).scaled(w * 1.05, G, w * 1.1).paint(KHAKI, keep=.5)
    chest = cid.part(2, UP).scaled(w * .96, G, w * 1.06).paint(JACKET, keep=.4, hi=1.2)
    front = chest.centres[:, 2] > float(chest.pos[..., 2].max()) * .45
    chest.paint(PLAID, front & (np.abs(chest.centres[:, 0]) < 60 * w), keep=.4)          # the plaid shirt in the jacket's opening
    legs = []
    th, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    th = th.scaled(w, THIGH / cid.length(19), w).paint(KHAKI, keep=.5)
    sh = sh.scaled(w * .95, SHIN / cid.length(20), w * .95).paint(KHAKI, keep=.5)
    foot = foot.scaled(w, ANKLE / 82.0, w).paint(SNEAKER, keep=.5, lo=.7, hi=1.2)
    hip_y = THIGH + SHIN + ANKLE
    for sx in (1, -1):
        out = kit.rz(-sx * 7)                                               # feet apart: he is on a whale
        hip = np.array([sx * 58 * w, hip_y, 0])
        knee = hip + out @ np.array([0, -THIGH, 0])
        a, b, c = (p if sx == 1 else p.mirrored() for p in (th, sh, foot))
        legs += [a.turned(out).moved(hip), b.turned(out).moved(knee), c.moved(knee + out @ np.array([0, -SHIN, 0]))]
    body = Soup.join([whole.moved((0, NECK_AT, 0)), chest.moved((0, hip_y + 80 * G, 0)), hips.moved((0, hip_y, 0)), *legs])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = ua.scaled(w, UPPER / cid.length(7), w).paint(JACKET, keep=.4, hi=1.2)
    fa = fa.scaled(w * .95, FORE / cid.length(8), w * .95).paint(JACKET, keep=.4, hi=1.2)
    hand = hand.scaled(w * 1.05).paint(skin, keep=.55)
    lower = Soup.join([fa, hand.moved((0, -FORE, 0))])
    left = Soup.join([ua, lower.moved((0, -UPPER, 0))])
    return {"george": body, "g_upper_r": ua.mirrored(), "g_fore_r": lower.mirrored(), "g_arm_l": left}


def parts() -> tuple[dict[str, Soup], dict]:
    t1, t2, flukes = whale_tail()
    out = {"body": whale_body(), "head": whale_head(), "tail1": t1, "tail2": t2, "flukes": flukes, "spout": spout(), "ball": ball()}
    out |= george(kit.Source.party("CID"))
    return out, {"ff7_source": "CID (George)", "scale": G, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------
#
# The arena's frame: X to the whale's left, Y up, Z forward (the way Leviathan faces). FF7's shots follow the serpent's
# head, so the whale's blowhole is put where the middle of that head is.

SHOWN, STOWED = np.eye(3), kit.rx(180)           # the spout up, or lying down inside the head
BROADSIDE = -100.0                               # after the breach it lies across FF7's roar close-up, the spout behind him: nose on,
                                                 # its snout reached past FF7's camera and the engine dropped the whole head (seen)


def ff7_head(clip: int) -> list[np.ndarray]:
    """The middle of Leviathan's head in each frame of FF7's clip (the arena's frame)."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[8].mesh.vertices, float)
    out = []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[8]
        out.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3]))
    return out


# per clip, as keys (frame -> value, eased between):
#   pitch: the whale's nose up, degrees        nod: its head on its body        wave: the tail's swing (degrees, beats in the clip)
#   top:   the blowhole no higher than this (the serpent's head goes higher than a whale can)
#   hr:    his right wrist, in his own frame (from his feet), or "ball": at the ball in the blowhole, or "up": the ball held up
#   la:    his left arm (out to the side, forward), degrees        spout: 1 = going        held: 1 = the ball is in his hand
_OUT_R, _UP_R, _POINT_R = (-250 * G, 420 * G, 40 * G), (-250 * G, 700 * G, 120 * G), (-110 * G, 300 * G, 250 * G)
_WAVE_R = (-290 * G, 700 * G, 0.0)
CLIPS = {
    # up out of the water nose first, settling; he rides it, arms out, and points down at the ball in FF7's close shot
    0: {"pitch": [(0, 52), (16, 30), (44, 20)], "yaw": [(0, 0)], "aim": [(0, CHEST_UP)], "nod": [(0, 0)], "wave": (9, 1.5), "top": 5000,
        "hr": [(0, _OUT_R), (16, _OUT_R), (21, _POINT_R), (33, _POINT_R), (38, _OUT_R)], "la": [(0, (70, 0)), (44, (62, 0))],
        "spout": [(0, 0)], "held": [(0, 0)], "bob": 1.0, "bend": [(0, 0), (17, 0), (22, 14), (32, 14), (38, 0)]},
    # the breach, where the serpent arcs over; down again, level; he bends to the blowhole, and the ball is out: the spout goes off
    1: {"pitch": [(0, 20), (8, 34), (18, 62), (24, 66), (30, -6), (34, 4), (44, 4)], "yaw": [(0, 0), (22, 0), (31, BROADSIDE), (44, BROADSIDE)], "aim": [(0, CHEST_UP), (28, CHEST_UP), (33, CHEST_LOW)],
        "nod": [(0, 0), (20, -8), (30, 6), (36, 0)], "wave": (14, 2.0),
        "top": 3900, "hr": [(0, _OUT_R), (6, _WAVE_R), (10, _OUT_R), (14, _WAVE_R), (18, _OUT_R), (22, _WAVE_R), (27, _OUT_R), (31, "ball"), (33, "ball"),
                           (37, _UP_R), (44, _UP_R)],
        "la": [(0, (62, 0)), (20, (100, 0)), (30, (50, 30)), (37, (58, 0)), (44, (58, 0))],
        "spout": [(0, 0), (33, 0), (34, 1), (44, 1)], "held": [(0, 0), (33, 0), (34, 1), (44, 1)], "bob": 1.0,
        "bend": [(0, 0), (27, 0), (31, 48), (33, 48), (37, 0)]},
    # he holds it up; the flukes wave
    2: {"pitch": [(0, 4), (29, 4)], "yaw": [(0, BROADSIDE)], "aim": [(0, CHEST_LOW)], "nod": [(0, 0)], "wave": (16, 2.0), "top": 5000,
        "hr": [(0, _UP_R), (29, _UP_R)], "la": [(0, (58, 0)), (29, (58, 0))],
        "spout": [(0, 1), (18, 1), (19, 0), (29, 0)], "held": [(0, 1), (29, 1)], "bob": .5, "bend": [(0, 0)]},
}


def performance(clip: int):
    his = ff7_head(clip)
    keys = CLIPS[clip]
    n = FRAMES[clip]

    def at(f: int):
        k = min(f, len(his) - 1)
        pitch = float(kit.keyed(keys["pitch"], f))
        swing, beats = keys["wave"]
        w = swing * math.sin(math.tau * beats * f / n)
        yaw = float(kit.keyed(keys["yaw"], f))
        pose = {"body": kit.ry(yaw) @ kit.rx(-pitch), "head": kit.rx(-float(kit.keyed(keys["nod"], f))),
                "tail1": kit.rx(-.5 * w), "tail2": kit.rx(-w), "flukes": kit.rx(-1.4 * w * math.cos(math.tau * beats * f / n + .6))}
        going = float(kit.keyed(keys["spout"], f)) > .5
        pose["spout"] = SHOWN if going else STOWED
        # the root: his chest, above where he stands on the whale, where the middle of the serpent's head is
        fig = HUMAN.fk(pose)
        r, j = fig["head"]
        chest = j + r @ np.asarray(STAND, float) + [0, float(kit.keyed(keys["aim"], f)), 0]
        want = his[k].copy()
        want[1] = min(want[1], keys["top"])
        place = want - chest
        # George stands upright whatever the whale does, bobbing a little with it; he bends from the ankles towards the
        # blowhole to reach the ball (he is one part)
        bob = keys["bob"] * 4 * math.sin(math.tau * 3 * f / n)
        fig = HUMAN.fk(pose, place)
        seat = fig["head"][1] + fig["head"][0] @ (np.asarray(BLOW, float) + SEAT)             # the ball in the blowhole
        to_ball = (seat - fig["george"][1]) * [1, 0, 1]
        bend = math.radians(float(kit.keyed(keys["bend"], f)))
        axis = kit.unit(np.cross(UP, kit.unit(to_ball)))
        kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        lean = np.eye(3) + math.sin(bend) * kx + (1 - math.cos(bend)) * kx @ kx                # Rodrigues: about `axis`
        pose["world:george"] = lean @ kit.rx(bob) @ kit.rz(.6 * bob)
        fig = HUMAN.fk(pose, place)
        gr, gj = fig["george"]
        shoulder = fig["g_upper_r"][1]

        def wrist(v):
            if isinstance(v, str):
                target = seat + np.array([0, BALL_R * .9, 0]) if v == "ball" else None
                d = target - shoulder
                reach = UPPER + FORE - 2
                return shoulder + d * min(1.0, reach / float(np.linalg.norm(d)))
            return gj + gr @ np.asarray(v, float)
        target = kit.keyed([(kf, wrist(v)) for kf, v in keys["hr"]], f)
        upper, fore = kit.reach(shoulder, target, UPPER, FORE, gr @ np.array([-.8, -.5, -.3]), gr @ FWD)
        pose["world:g_upper_r"], pose["world:g_fore_r"] = upper, fore
        side, fwd = kit.keyed(keys["la"], f)
        pose["g_arm_l"] = turn(-fwd, 0, -side)                                 # out to his left, a little forward
        fig = HUMAN.fk(pose, place)
        held = float(kit.keyed(keys["held"], f)) > .5
        hand = fig["g_fore_r"][1] + fig["g_fore_r"][0] @ (np.array([0, -FORE, 0]) + np.asarray(HOLD, float))
        pose["at:ball"], pose["place"] = (hand if held else seat), place
        pose["ball"] = fig["head"][0]
        return pose, place
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/the_whale.py", "cameo": "The Whale", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/the-whale)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/leviathan/)")
    a = ap.parse_args()
    out = (a.out / "RIVA.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    if a.cards:
        kit.cards(out, CARDS, "the-whale", "The Whale (Leviathan's summon, RIVA)", "anim00", 28, [4, 28], (6, 12, 17, 18, 25), [28],
                  more={"anim01": [20, 32, 40], "anim02": [10]})
    if a.sheet:
        kit.preview(out, out.with_name("RIVA-clip0.png"), "anim00", [4, 28], yaws=(0, 40, 90, 180), size=(300, 280), close=True,
                    title="The Whale (RIVA) clip 0: up out of the water, the ball in the blowhole")
        kit.preview(out, out.with_name("RIVA-clip1.png"), "anim01", [20, 32, 40], yaws=(0, 40, 90, 180), size=(300, 280), close=True,
                    title="The Whale (RIVA) clip 1: the breach, the reach, the ball held up")
        kit.preview(out, out.with_name("RIVA-george.png"), "anim01", [32, 40], yaws=(0, 35, 90, 180), size=(300, 300), only=(6, 12, 17, 18, 25, 3),
                    title="The Whale (RIVA): the marine biologist")


if __name__ == "__main__":
    main()

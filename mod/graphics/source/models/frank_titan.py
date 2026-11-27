"""Frank: Titan's summon re-shot as Frank Costanza himself, on Festivus (T252).

    uv run python mod/graphics/source/models/frank_titan.py            # mod/summons/frank/TITAN.glb
    uv run python mod/graphics/source/models/frank_titan.py --out DIR --sheet
    uv run python mod/graphics/source/models/frank_titan.py --cards    # and the review cards

Mikola, 2026-11-11: "the summons are great. can you go do the rest of them?"; earlier the same
day, on what was in the game: "the current summons are just palette swaps, they need actual
models", "for each of them we will need a custom animation and model … the redone cameos need
to be really funny". The roster's guest for Titan was already Frank ("Feats of Strength"); what
was on screen was FF7's Titan in rust and cream.

The gag (docs/CAMEO_PITCHES.md): FF7's earth giant bursts out of the ground, flexes, and tears
up the floor the enemy stands on. Here the mound delivers an old man in a maroon cardigan with
the aluminium Festivus pole over his head. He slams the pole upright beside him, jabs a finger
at the enemy (he has a lot of problems with these people), squares up, and shakes both fists at
the sky. FF7's one heroic bust close-up is his red face yelling, fists by his ears; then he gets
his hands under the floor and heaves it over, enemy and all: the Feats of Strength. The banner
stays "Feats of Strength".

References: the show stills in $FS7_WORK/art-ref/frank (NAS, never in git; 01 and 08 are the
cardigan and the pole) and his battle model's recipe, frank_ff7.py, whose look this follows: a
man of seventy; sandy hair going grey, combed up off a high forehead and swept straight back; a
thin trimmed moustache; pale eyes under brows drawn down, bags under them; no glasses; the
maroon button cardigan over a pale shirt with long collar points, khaki trousers, brown shoes.
The pole is bare aluminium, a little taller than he is.

Built by cameo_kit.py on Titan's skeleton (40 bones, clips of 60 and 55 frames):

* body: FF7's Rude (ENEMY128: a plain closed jacket, slacks and shoes), stood up straight,
  scaled and repainted as frank_ff7.py does it: jacket to cardigan, the upper lapels to the
  shirt's collar points, the lower ones and the closing seam to the buttoned band, shirt and
  tie to the shirt in the V, slacks to khakis, black shoes to brown; a row of pale buttons.
  The hands are Cid's, bare; the left one has its index finger out.
* head: Cid's face as jerry_ff7.cid_face leaves it with frank_ff7's jaw, nose, forehead and
  hair shell, redder (he is furious); eyes, scowling brows, bags and the moustache as polygons
  where FF7's texels were; two mouths on two of Titan's topknot bones, one shown at a time: a
  flat closed line, and wide open (the yell is the point of this one).
  Seen in the engine: laid a few millimetres proud of the face, as the first three cameos'
  are, the open mouth was half hidden once his head tipped back in FF7's close-up (the PS1
  draws each polygon by its own depth, and the face's larger polygons came nearer). So the
  mouths and the moustache stand 2 cm off the face (PROUD), the eye parts 11-15 mm, and the
  skin under the eyes is cut small (split).
* skeleton: Titan's tree and bone count; lengths within the importer's limits. Titan's arms
  hang from two bare bones off his spine, which reach each shoulder like an elbow; his
  loincloth's chain reaches the pole wherever it is, in his fist or standing in the floor.
* clips: FF7's Titan keeps his feet where they are and the effect's camera does the travelling,
  so Frank's feet are planted too and his face is put where the giant's head is in every frame
  (FF7's close shots are aimed there): he is in a wrestler's crouch for most of it. His hands
  go by targets: the pole, the floor, the slab's edge where Titan grips it. Frames against the
  cast (tools/summon_clip_times.py: clip 0 plays 5.67-9.6 s after the confirm, clip 1 9.73-13.2 s):
  clip 0: 0-10 up out of the mound, the pole over his head; 10-14 the pole comes down and
  stands; 14-24 the finger, twice (FF7's close shot beside the enemy); 27-39 squaring up;
  40-50 both fists at the sky; 52-59 down, hands on the floor. Clip 1: 0-7 crouched, seen from
  behind his shoulders; 11-16 the bust close-up: up, fists by his ears, the yell; 18-23 his
  hands slam onto the slab's edge; 24-48 straining; 50-54 the heave.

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
FILE = "TITAN.BIN"
OUT = ROOT / "mod" / "summons" / "frank" / "TITAN.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "titan"
FRAMES = {0: 60, 1: 55}

S = 1.8                                          # FF7's party polygons to the summon's size: Frank as a colossus
# stored colours, sRGB (the battle engine's light lifts them)
CARDIGAN, PLACKET, BUTTON = (92, 15, 30), (66, 9, 20), (206, 196, 176)
SHIRT, KHAKI, SHOE = (176, 180, 190), (150, 126, 90), (74, 44, 24)
POLE, POLE_DARK = (176, 182, 192), (104, 110, 122)
WHITE, IRIS, PUPIL, LASH = (214, 208, 196), (84, 108, 136), (14, 10, 10), (40, 26, 18)
BROW, TASH, BAG = (112, 88, 62), (96, 70, 56), (150, 96, 84)
MOUTH, TONGUE, TEETH, LIP = (50, 12, 12), (156, 60, 60), (212, 206, 190), (120, 62, 54)
TONE = (1.40, 1.17, 1.16)                        # Cid's skin, paler and red with fury

# -- the figure's measures (units at S; the root is his waist, where Rude's is) ------------------
WAIST = 70 * S                                   # the root to where the chest bends
NECK_AT = 262 * S - WAIST                        # the chest joint to the bottom of the neck
NECK = 16 * S
SHOULDER = (102 * S, 204 * S - WAIST, -6 * S)    # the left shoulder in the chest's frame
UPPER, FORE, HAND = 150 * S, 150 * S, 60 * S
HIP = (40 * S, -112 * S, 0.0)                    # the left hip joint from the root
THIGH, SHIN, ANKLE = 188 * S, 222 * S, 85 * S    # shorter in the leg than Rude: frank_ff7's skeleton is
HEAD_K = 512 * 1.10 * S                          # the face's metres to units (jerry_ff7.HEAD_SCALE)
PIVOT = (0.0, 25 * S, 47 * S)                    # inside the skull behind the mouth: where the two mouths turn
PROUD = .020                                     # the mouths stand this far off the face (metres): see head()
LIPS = 56.0                                      # the two mouth bones' length
POLE_LEN, POLE_R = 2300.0, 19.0                  # a little taller than he is
POLE_GRIP = .44                                  # where he holds it, from its foot
GRIP = (0.0, -42 * S, 16 * S)                    # the pole in his right fist, from the wrist


class Figure(kit.Human):
    """A Human with free parts: a part whose pose gives "at:<part>" (a place in the arena) is put there, whatever
    the tree says ("place": where the pose puts the root). The pole is one: in his fist, then standing in the floor."""

    def fk(self, pose, place=(0, 0, 0)):
        out = super().fk(pose, place)
        for name in self.parts:
            at = pose.get("at:" + name)
            if at is not None:
                out[name] = (out[name][0], np.asarray(at, float) - np.asarray(pose["place"], float) + np.asarray(place, float))
        return out


HUMAN = Figure({
    "pelvis": Part(None, (0, 0, 0)),
    "chest": Part("pelvis", (0, WAIST, 0)),
    "head": Part("chest", (0, NECK_AT + NECK, 0)),
    "mouth_shut": Part("head", PIVOT),
    "mouth_yell": Part("head", PIVOT),
    "upper_l": Part("chest", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("chest", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "thigh_l": Part("pelvis", HIP),
    "shin_l": Part("thigh_l", (0, -THIGH, 0)),
    "foot_l": Part("shin_l", (0, -SHIN, 0)),
    "thigh_r": Part("pelvis", (-HIP[0], HIP[1], HIP[2])),
    "shin_r": Part("thigh_r", (0, -THIGH, 0)),
    "foot_r": Part("shin_r", (0, -SHIN, 0)),
    "pole": Part(None, (0, 0, 0)),
})

_HIP_LEN = float(np.linalg.norm(HIP))
# Titan's bones (docs/RIGS.md "Frank on Titan")
BIND = kit.Binding(
    carry={
        1: ("pelvis", UP), 2: ("chest", UP), 3: ("head", kit.unit(PIVOT)), 4: ("mouth_shut", UP), 6: ("mouth_yell", UP),
        11: ("upper_l", DOWN), 12: ("fore_l", DOWN), 13: ("hand_l", DOWN),
        24: ("upper_r", DOWN), 25: ("fore_r", DOWN), 26: ("hand_r", DOWN),
        33: ("thigh_l", DOWN), 34: ("shin_l", DOWN), 35: ("foot_l", DOWN),
        37: ("thigh_r", DOWN), 38: ("shin_r", DOWN), 39: ("foot_r", DOWN),
        21: ("pole", UP),
    },
    aim={32: ("pelvis", HIP), 36: ("pelvis", (-HIP[0], HIP[1], HIP[2])),
         5: ("head", PIVOT)},                                           # back from the shut mouth's end to where both turn
    ik=[((9,), (10,), "chest", SHOULDER, (0, 0, -1)),
        ((22,), (23,), "chest", (-SHOULDER[0], SHOULDER[1], SHOULDER[2]), (0, 0, -1)),
        ((19,), (20,), "pole", (0, 0, 0), (0, 0, -1))],
    lengths={1: -round(WAIST), 2: -round(NECK_AT + NECK), 3: -round(float(np.linalg.norm(PIVOT))), 4: -round(LIPS), 5: -round(LIPS),
             9: -250, 10: -200, 22: -250, 23: -200,
             11: -round(UPPER), 12: -round(FORE), 24: -round(UPPER), 25: -round(FORE),
             32: -round(_HIP_LEN), 36: -round(_HIP_LEN), 33: -round(THIGH), 34: -round(SHIN), 37: -round(THIGH), 38: -round(SHIN),
             19: -560, 20: -560},
)


# -- the parts ---------------------------------------------------------------------------------

def disc(at, r: float, colour, sides: int = 6) -> Soup:
    """A flat disc facing forward."""
    at = np.asarray(at, float)
    rim = [at + [r * math.cos(math.tau * k / sides), r * math.sin(math.tau * k / sides), 0] for k in range(sides)]
    return kit.facets([(at, rim[k], rim[(k + 1) % sides]) for k in range(sides)], colour, at - [0, 0, 50])


def torso(rude: kit.Source, skin) -> Soup:
    """Rude's jacket as the cardigan (frank_ff7.torso, in this kit's frame: units from his waist, Y up, Z forward)."""
    s = rude.part(1, UP)
    c, cen = s.col.mean(1), s.centres
    grey = np.ptp(c, axis=1) < 6                                      # the tie, the closing seam
    blue = (c[:, 2] > c[:, 0] * 1.15) & (c[:, 2] > c[:, 1] * 1.15)
    flesh = ~blue & ~grey & (c[:, 0] > c[:, 2] * 1.2)                 # the neck
    pale = ~blue & ~grey & ~flesh                                     # shirt, collar, pocket square
    square = pale & (np.abs(cen[:, 0]) > 61)
    lapel = blue & (c[:, 2] < 48) & (np.abs(cen[:, 0]) < 51) & (cen[:, 2] > 46) & (cen[:, 1] > 102)
    s.paint(CARDIGAN, (blue & ~lapel) | square, keep=.5)
    s.paint(SHIRT, lapel & (cen[:, 1] > 205), keep=.3, lo=.8, hi=1.15)
    s.paint(PLACKET, (lapel & (cen[:, 1] <= 205)) | (grey & (cen[:, 1] <= 128)), keep=.3)
    s.paint(SHIRT, pale & ~square, keep=.45, lo=.7, hi=1.2)
    s.paint(SHIRT, grey & (cen[:, 1] > 128), keep=.2, lo=.85, hi=1.1)       # no tie
    s.paint(skin, flesh, keep=.5)
    front = float(s.pos[..., 2].max())
    buttons = [disc((0, y, front + 3), 7, BUTTON) for y in (22, 62, 102)]
    return Soup.join([*buttons, s]).scaled(S * .98, S, S * 1.04)


def hem(rude: kit.Source) -> Soup:
    """The jacket below the waist, shortened to a cardigan's hem."""
    s = rude.part(3, DOWN)
    seam = np.abs(s.pos[..., 0]).max(1) < 2
    s.paint(CARDIGAN, ~seam, keep=.5)
    s.paint(PLACKET, seam, keep=.3)
    front = float(s.pos[..., 2].max())
    return Soup.join([disc((0, -30, front + 3), 7, BUTTON), s]).scaled(S * 1.0, S * .62, S * 1.06)


def finger(hand: Soup, skin) -> Soup:
    """The index finger out straight past the fist: the one he jabs at people."""
    tip = float(hand.pos[..., 1].min())
    x = float(hand.pos[..., 0].mean())
    return kit.tube([(x + 4, tip + 26, 12), (x + 4, tip - 62, 12)], [14, 9], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))


def body(rude: kit.Source, cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    out["pelvis"] = hem(rude)
    out["chest"] = torso(rude, skin).moved((0, -WAIST, 0))
    ua, fa, _ = rude.limb(18, 19, 20, folds=FWD)
    out["upper_l"] = ua.scaled(S * 1.05, UPPER / rude.length(18), S * 1.05).paint(CARDIGAN, keep=.5)
    out["fore_l"] = fa.scaled(S * 1.05, FORE / rude.length(19), S * 1.05).paint(CARDIGAN, keep=.5)
    _, _, hand = cid.limb(7, 8, 9, folds=FWD)
    hand = hand.scaled(S * .95).paint(skin, keep=.55)
    out["hand_l"] = Soup.join([hand, finger(hand, skin)])
    out["upper_r"], out["fore_r"], out["hand_r"] = out["upper_l"].mirrored(), out["fore_l"].mirrored(), hand.mirrored()
    th, sh, _ = rude.limb(5, 6, 7, folds=BACK)
    foot = rude.part(7, DOWN, hint=rude.direction(9), to=FWD, more=(9,))
    out["thigh_l"] = th.scaled(S * 1.12, THIGH / rude.length(5), S * 1.12).paint(KHAKI, keep=.5)
    out["shin_l"] = sh.scaled(S * 1.08, SHIN / rude.length(6), S * 1.08).paint(KHAKI, keep=.5)
    out["foot_l"] = foot.scaled(S, ANKLE / 68.0, S).paint(SHOE, keep=.45)
    for part in ("thigh", "shin", "foot"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    return out


def pole() -> Soup:
    """The Festivus pole: bare aluminium, no decoration. From its grip (the part's joint) down to its foot and up."""
    lo, hi = -POLE_GRIP * POLE_LEN, (1 - POLE_GRIP) * POLE_LEN
    ys = [lo, lo + 40, 0.0, hi - 40, hi]
    cols = [POLE_DARK, POLE, POLE, POLE, np.asarray(POLE) * 1.1]
    return kit.tube([(0, y, 0) for y in ys], [POLE_R] * len(ys), cols, sides=5, lit=(.2, .5))


def split(s: Soup, times: int = 1) -> Soup:
    """Every triangle into four, its corners' colours going with them. The PS1 has no depth buffer: the engine
    draws polygons in the order of their own depths, so a small polygon laid on a large one (an eye on FF7's eye
    polygon) is lost when the face tips and the large one's middle comes nearer. Small ones under it keep it."""
    for _ in range(times):
        pos, col = [], []
        for p, c in zip(s.pos, s.col):
            mp, mc = [(p[i] + p[(i + 1) % 3]) / 2 for i in range(3)], [(c[i] + c[(i + 1) % 3]) / 2 for i in range(3)]
            for a, b, d in ((0, 0, 2), (1, 1, 0), (2, 2, 1)):
                pos.append([p[a], mp[b], mp[d]])
                col.append([c[a], mc[b], mc[d]])
            pos.append(mp)
            col.append(mc)
        s = Soup(np.array(pos, float), np.array(col, float))
    return s


def head() -> tuple[Soup, Soup, Soup, np.ndarray]:
    """Cid's face with frank_ff7's measures, forehead and hair; polygon eyes, the scowl, the moustache; his two
    mouths, each for its own bone. Returns the head, the shut mouth, the open one, his skin."""
    import frank_ff7 as ff
    import jerry_ff7 as jf
    face = kit.Face(jaw=ff.JAW, nose=ff.NOSE, strap=ff.HAIR_SIDE, tone=TONE)
    base = face.base
    # what is left of Cid's strap and collar on the neck and under the jaw: skin in shadow, not a black band
    dark = (face.skin.col.mean((1, 2)) < 60) & (face.skin.centres[:, 1] < .075)
    face.skin.col[dark] = np.clip(np.asarray(base) * .66, 0, 255)
    hair = [kit.from_fp(s) for s in (ff.forehead(base), jf.sideburns(np.asarray(ff.HAIR_SIDE) * .7), ff.hair())]

    def eye(side: int) -> Soup:
        white = face.shape([(12, 29), (19, 22.5), (29, 20.5), (40, 22.5), (49, 29), (40, 36.5), (29, 38.5), (19, 36.5)], WHITE, .0110, side)
        iris = face.shape([(24, 24.5), (30, 23), (35, 25.5), (36, 30), (33, 35), (27, 36), (23, 32)], IRIS, .0128, side)
        pupil = face.shape([(27.5, 27), (31.5, 27), (32.5, 30.5), (29.5, 32.5), (26.5, 30.5)], PUPIL, .0142, side)
        lid = face.stroke([(13, 30), (19, 23.5), (29, 21), (40, 23), (49, 29)], [1.4, 2.0, 2.4, 2.0, 1.2], LASH, .0146, side)
        brow = face.stroke([(6, 22), (16, 17), (28, 12.5), (40, 9.5), (52, 8.5)], [6.6, 7.2, 6.6, 5.4, 3.6], BROW, .0152, side)   # drawn down to the nose
        bag = face.stroke([(15, 42), (24, 45), (35, 45), (45, 42)], 1.6, BAG, .0110, side)
        return Soup.join([brow, lid, pupil, iris, white, bag])

    # the moustache goes with the mouths (each has its own copy): it stands as far off the face as they do
    tash = face.stroke([(14, 17), (22, 12.5), (32, 11.5), (42, 12.5), (50, 17)], [3.4, 6.4, 7.0, 6.4, 3.4], TASH, PROUD + .0110, cell="mouth")
    # what lies on the face goes first (within one depth step the engine draws the polygon stored last first)
    parts = [face.both(eye), face.skin, split(face.patch(), 2), *hair]
    at = np.asarray(jf.HEAD_AT, float) * 512 * S
    whole = Soup.join(parts).scaled(HEAD_K).moved(at)
    shut = Soup.join([                                                    # closed, flat, the corners down
        tash,
        face.stroke([(15, 26), (22, 23.5), (32, 23), (42, 23.5), (49, 26)], 2.0, np.asarray(MOUTH) * 1.3, PROUD + .0060, cell="mouth"),
        face.stroke([(26, 30.5), (38, 30.5)], 1.3, np.asarray(base) * .62, PROUD + .0060, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    gape = [(11, 21), (21, 18.5), (32, 18), (43, 18.5), (53, 21), (51, 38), (43, 47), (32, 49.5), (21, 47), (13, 38)]
    wide = Soup.join([
        tash,
        face.shape([(15, 21.5), (32, 19.5), (49, 21.5), (47, 26.5), (32, 24.5), (17, 26.5)], TEETH, PROUD + .0100, cell="mouth"),         # upper teeth
        face.shape([(21, 37), (32, 33.5), (43, 37), (41, 43), (32, 45), (23, 43)], TONGUE, PROUD + .0090, cell="mouth"),
        face.shape(gape, MOUTH, PROUD + .0070, cell="mouth"),
        face.stroke(gape + gape[:1], 2.0, LIP, PROUD + .0064, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    pivot = np.asarray(PIVOT, float)
    return whole, shut.moved(-pivot), wide.moved(-pivot), base


def parts() -> tuple[dict[str, Soup], dict]:
    rude, cid = kit.Source.party("ENEMY128"), kit.Source.party("CID")
    whole, shut, wide, base = head()
    out = body(rude, cid, np.clip(np.asarray(base) * 1.0, 0, 255))
    out["head"], out["mouth_shut"], out["mouth_yell"] = whole, shut, wide
    out["pole"] = pole()
    return out, {"ff7_source": "ENEMY128 (body), CID (head, hands)", "scale": S, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------
#
# The arena's frame: X to his left, Y up from the floor, Z forward (towards the enemy). FF7's Titan stands with his
# feet at about z = 50, 500 either side, and leans far over them: his head is 320-740 in front.

SHOWN, HIDDEN = np.eye(3), kit.ry(180)
FEET = {"l": np.array([185.0, ANKLE, 300.0]), "r": np.array([-185.0, ANKLE, 300.0])}       # his ankles: planted
FACE = np.array([0.0, .09, .15]) * HEAD_K            # the middle of his face from the neck joint
PLANT = np.array([-360.0, POLE_GRIP * POLE_LEN, 340.0])      # the pole's grip when it stands in the floor, at his right
TOE_OUT = 14.0


def ff7_head(clip: int) -> list[np.ndarray]:
    """Where Titan's head is in each frame of FF7's clip (the arena's frame): the middle of his head bone's polygons."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[4].mesh.vertices, float)
    out = []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[4]
        out.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3]))
    return out


def C(x, y, z):
    """A hand's place in the chest's frame (from the chest joint; it goes with the chest), in units at S = 1.5."""
    return ("c", (x * S / 1.5, y * S / 1.5, z * S / 1.5))


def W(x, y, z):
    """A hand's place in the arena."""
    return ("w", (x, y, z))


# what each clip is made of, as keys: frame -> value, eased between (kit.keyed)
#   lean:  the pelvis tipped forward, degrees          chest, head: (pitch, yaw, roll) on top of it
#   drop:  the face this far under where Titan's head is (he is a smaller man)       hl, hr: the wrists
#   pole:  1 = in his right fist, 0 = standing in the floor                          tilt: the pole's (pitch, roll) in his fist
_UP_L, _UP_R = C(250, 560, 90), C(-235, 600, 60)                    # fists over his head (the right one has the pole)
_SKY_L, _SKY_R = C(240, 590, 30), C(-240, 590, 30)                  # both fists at the sky
_EARS_L, _EARS_R = C(215, 420, 150), C(-215, 420, 150)              # fists by his ears
_COCK, _JAB = C(215, 450, 170), C(150, 400, 560)                    # the finger: back by his shoulder, out at the enemy
_ON_POLE = W(PLANT[0] + 22, PLANT[1] + 40, PLANT[2] - 16)            # his right fist round the standing pole
_GUARD_L, _GUARD_R = C(250, 190, 380), C(-250, 190, 380)            # squaring up: hands open in front
_GUARD_L2, _GUARD_R2 = C(230, 250, 430), C(-270, 130, 330)
_FLOOR_L, _FLOOR_R = W(300, 84, 800), W(-300, 84, 800)              # hands on the floor in front of him
_EDGE_L, _EDGE_R = W(290, 290, 640), W(-290, 290, 640)              # under the slab's edge (Titan's grip, narrower)
_LIFT_L, _LIFT_R = W(290, 545, 620), W(-290, 545, 620)              # the slab comes up
_HEAVE_L, _HEAVE_R = W(320, 1830, 1000), W(-320, 1830, 1000)          # and over

CLIPS = {
    0: {
        "lean": [(0, 30), (8, 6), (12, 8), (14, 14), (24, 16), (30, 22), (39, 20), (43, 0), (50, -6), (53, 52), (59, 56)],
        "chest": [(0, (10, 0, 0)), (8, (-8, 0, 0)), (14, (4, -8, 0)), (24, (6, -8, 0)), (30, (10, 0, 0)), (39, (10, 0, 0)),
                  (43, (-10, 0, 0)), (50, (-14, 0, 0)), (53, (18, 0, 0)), (59, (18, 0, 0))],
        "head": [(0, (-20, 0, 0)), (8, (-16, 0, 0)), (14, (-4, 6, 0)), (24, (-6, 6, 0)), (30, (-10, 0, 0)), (39, (-10, 0, 0)),
                 (43, (-30, 0, 0)), (50, (-34, 0, 0)), (53, (-40, 0, 0)), (59, (-34, 0, 0))],
        "drop": [(0, 40), (10, 0), (24, 0), (30, 70), (39, 70), (44, 0), (59, 0)],
        "hl": [(0, _UP_L), (10, _UP_L), (14, _COCK), (16, _JAB), (19, _COCK), (21, _JAB), (24, _JAB), (28, _GUARD_L),
               (31, _GUARD_L2), (34, _GUARD_L), (37, _GUARD_L2), (39, _GUARD_L), (43, _SKY_L), (50, _SKY_L), (54, _FLOOR_L), (59, _FLOOR_L)],
        "hr": [(0, _UP_R), (9, _UP_R), (13, _ON_POLE), (25, _ON_POLE), (28, _GUARD_R), (31, _GUARD_R2), (34, _GUARD_R),
               (37, _GUARD_R2), (39, _GUARD_R), (43, _SKY_R), (50, _SKY_R), (54, _FLOOR_R), (59, _FLOOR_R)],
        "pole": [(0, 1), (12, 1), (13, 0), (59, 0)],
        "tilt": [(0, (-6, 0)), (9, (-6, 0)), (13, (0, 0))],
        "yell": [(0, 11), (15, 17), (20, 24), (41, 51)],
    },
    1: {
        "lean": [(0, 44), (6, 44), (11, 16), (16, 8), (19, 26), (24, 30), (30, 24), (40, 42), (48, 46), (51, 14), (54, 0)],
        "chest": [(0, (18, 0, 0)), (6, (18, 0, 0)), (11, (2, 0, 0)), (16, (-6, 0, 0)), (20, (14, 0, 0)), (24, (10, 0, 0)), (30, (4, 0, 0)),
                  (40, (16, 0, 0)), (48, (18, 0, 0)), (51, (0, 0, 0)), (54, (-12, 0, 0))],
        "head": [(0, (-36, 0, 0)), (6, (-36, 0, 0)), (11, (-24, 0, 0)), (16, (-18, 0, 0)), (20, (-20, 0, 0)), (30, (-18, 0, 0)), (40, (-34, 0, 0)),
                 (48, (-34, 0, 0)), (51, (-20, 0, 0)), (54, (-30, 0, 0))],
        "drop": [(0, -230), (6, -230), (10, 0), (16, 0), (22, 200), (30, 200), (40, 0), (54, 0)],
        "hl": [(0, _EDGE_L), (7, _EDGE_L), (11, _EARS_L), (16, _EARS_L), (20, _EDGE_L), (24, _LIFT_L), (48, _LIFT_L), (53, _HEAVE_L), (54, _HEAVE_L)],
        "hr": [(0, _EDGE_R), (7, _EDGE_R), (11, _EARS_R), (16, _EARS_R), (20, _EDGE_R), (24, _LIFT_R), (48, _LIFT_R), (53, _HEAVE_R), (54, _HEAVE_R)],
        "pole": [(0, 0), (54, 0)],
        "tilt": [(0, (0, 0))],
        "yell": [(9, 18), (44, 54)],
    },
}


def _hand(keys, f, chest):
    """A wrist's place in the arena at frame f: each key is in the chest's frame or the arena's."""
    r, j = chest

    def world(v):
        kind, p = v
        return j + r @ np.asarray(p, float) if kind == "c" else np.asarray(p, float)
    return kit.keyed([(k, world(v)) for k, v in keys], f)


def performance(clip: int):
    his = ff7_head(clip)
    keys = CLIPS[clip]
    reach = THIGH + SHIN - 4.0

    def at(f: int):
        k = min(f, len(his) - 1)
        yelling = any(a <= f <= b for a, b in keys["yell"])
        shake = (1 if f % 2 else -1) * (1.0 if yelling else 0.0)             # the head shakes with the yell: every other frame
        strain = (1 if f % 2 else -1) * (1.0 if clip == 1 and 24 <= f <= 48 else 0.0)
        lean = float(kit.keyed(keys["lean"], f))
        c, h = kit.keyed(keys["chest"], f), kit.keyed(keys["head"], f)
        pose = {"pelvis": turn(lean, 0, 0),
                "chest": turn(c[0], c[1] + .8 * shake, c[2] + .6 * strain),
                "head": turn(h[0] + 1.5 * shake, h[1] + 2.5 * shake, 1.5 * shake + 1.0 * strain)}
        pose["mouth_shut"], pose["mouth_yell"] = (HIDDEN, SHOWN) if yelling else (SHOWN, HIDDEN)
        # the root: his face where Titan's head is (less `drop`), as high as his planted feet let his hips go
        fig = HUMAN.fk(pose)
        r, j = fig["head"]
        face = j + r @ FACE
        want = his[k] * [.5, 1, 1] - [0, float(kit.keyed(keys["drop"], f)), 0]
        place = want - face
        for side in ("l", "r"):
            hip = place + fig["thigh_" + side][1]
            flat = float(np.hypot(*(hip - FEET[side])[[0, 2]]))
            top = FEET[side][1] + math.sqrt(max(reach * reach - flat * flat, 1.0))
            place[1] = min(place[1], place[1] + top - hip[1])
        fig = HUMAN.fk(pose, place)
        for side, sx in (("l", 1.0), ("r", -1.0)):
            thigh, shin = kit.reach(fig["thigh_" + side][1], FEET[side], THIGH, SHIN, np.array([.55 * sx, 0, 1.0]), FWD)
            pose["world:thigh_" + side], pose["world:shin_" + side] = thigh, shin
            pose["world:foot_" + side] = kit.ry(TOE_OUT * sx)
        # the arms: each wrist to its place, the elbow out and down
        chest = fig["chest"]
        wrists = {}
        for side, sx in (("l", 1.0), ("r", -1.0)):
            target = _hand(keys["h" + side], f, chest)
            wrists[side] = target
            shoulder = fig["upper_" + side][1]
            elbow = chest[0] @ np.array([.9 * sx, -.5, -.35])
            front = chest[0] @ FWD
            upper, fore = kit.reach(shoulder, target, UPPER, FORE, elbow, front)
            pose["world:upper_" + side], pose["world:fore_" + side], pose["world:hand_" + side] = upper, fore, fore
        # the pole: in his right fist, or standing where he planted it
        held = float(kit.keyed(keys["pole"], f))
        tilt = kit.keyed(keys["tilt"], f)
        fig = HUMAN.fk(pose, place)
        r, j = fig["hand_r"]
        in_fist = j + r @ np.asarray(GRIP, float)
        pose["pole"] = turn(tilt[0] * held, 0, tilt[1] * held)
        pose["at:pole"] = held * in_fist + (1 - held) * PLANT
        pose["place"] = place
        return pose, place
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "pelvis", "chest")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/frank_titan.py", "cameo": "Frank", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/frank)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/titan/)")
    a = ap.parse_args()
    out = (a.out / "TITAN.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    if a.cards:
        kit.cards(out, CARDS, "frank", "Frank (Titan's summon, TITAN)", "anim00", 46, [4, 21, 33, 46, 57], (3, 4, 6), [30, 46],
                  more={"anim01": [3, 13, 30, 53]})
    if a.sheet:
        kit.preview(out, out.with_name("TITAN-clip0.png"), "anim00", [4, 16, 21, 33, 46, 57], yaws=(0, 40, 90, 180), size=(260, 300),
                    title="Frank (TITAN) clip 0: out of the mound, the finger, squaring up, fists at the sky, hands on the floor")
        kit.preview(out, out.with_name("TITAN-clip1.png"), "anim01", [3, 13, 21, 30, 44, 53], yaws=(0, 40, 90, 180), size=(260, 300),
                    title="Frank (TITAN) clip 1: crouched, the yell, the slab's edge, straining, the heave")
        kit.preview(out, out.with_name("TITAN-head.png"), "anim00", [30, 46], yaws=(0, 35, 90, 180), size=(300, 300), only=(3, 4, 6),
                    title="Frank (TITAN): the head, shut and yelling")


if __name__ == "__main__":
    main()

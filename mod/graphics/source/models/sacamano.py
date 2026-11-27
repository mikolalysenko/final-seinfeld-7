"""Sacamano: Kujata's summon re-shot as a guy Kramer knows (T257).

    uv run python mod/graphics/source/models/sacamano.py            # mod/summons/sacamano/KUJATA.glb
    uv run python mod/graphics/source/models/sacamano.py --out DIR --sheet
    uv run python mod/graphics/source/models/sacamano.py --cards    # and the review cards

Mikola, 2026-11-11: "the current summons are just palette swaps, they need actual models";
"the summons are great. can you go do the rest of them?".

The gag (docs/CAMEO_PITCHES.md, the agent's pitch): Bob Sacamano is the friend Kramer is always
quoting and nobody has ever seen. Until now the summon was nothing at all: Kujata hidden. Here
he turns up, as big as the bull, and you still do not see him: he is the guy who can get you
things, so he arrives under a stack of cardboard boxes taller than he is, hat pulled down,
collar up, the boxes in front of his face whichever way FF7's cameras look. He staggers in
where the bull comes out of the light, nearly goes over backwards where the bull rears, slams
the stack down where the bull stomps, and stands there holding it, the top box hanging off the
side, through FF7's long looks at the bull. The banner reads "A Guy I Know".

References: none (he is never seen in the show, and $FS7_WORK/art-ref has no folder for him), so
the whole figure is this recipe's own: a camel overcoat, a red scarf, a fur hat, gloves. No
logo, nothing branded; the boxes carry a "this way up" arrow and tape, no lettering.

Built by cameo_kit.py on Kujata's skeleton (34 bones, one clip of 50 frames that plays once,
19.7-22.9 s after the confirm; the effect then holds its last pose to about 26.5 s, which is
most of what the cameras show). The bull is a quadruped with a six-bone tail; the figure uses
its bones for other things than FF7 did:

* body: Cid's polygons from the base disc stood up straight, scaled to the bull's height and
  repainted: hips and chest as one torso in an overcoat with a skirt of facets, trousers, shoes,
  gloved hands. No face: the head is a fur hat with its flaps down over a turned-up collar and
  a scarf.
* skeleton: Kujata's tree and bone count; lengths within the importer's limits. The root is his
  pelvis. Bone 1 (the bull's hips) is the torso; its bare child and the neck bone carry the
  head; the front legs' bones are his arms; the hind legs' are his legs, each reached from the
  pelvis by the bare bone the bull's haunch had; the tail, six bones in a chain, is the stack of
  six boxes, so it sways the way a tail does.
* the boxes: six, from his waist to well over his head, each a little smaller than the one
  under it; tape down the front, the back
  and over the top, an arrow on the side of three of them (one of them upside down), all drawn
  as cells of the boxes' own faces (kit.tiles), so nothing lies on anything else.
* clip: 0-18 he staggers in, two steps, the stack swaying; 18-33 over backwards, the stack
  curving back over his head; 33-43 forward, a foot comes down (the stomp), the stack whips
  towards the enemy; 43-49 he has it, more or less: the pose the effect holds.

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
FILE = "KUJATA.BIN"
OUT = ROOT / "mod" / "summons" / "sacamano" / "KUJATA.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "kujata"
FRAMES = {0: 50}

K = 4.4                                          # against a man of Cid's size: he is as tall as the bull
S = 1.2 * K                                      # Cid's polygons to that
# stored colours, sRGB (the battle engine's light lifts them)
COAT, COAT_DARK, TROUSERS, SHOE, GLOVE = (132, 100, 62), (96, 70, 42), (50, 52, 62), (26, 22, 22), (44, 36, 30)
HAT, HAT_LIGHT, SCARF, SCARF_DARK = (70, 46, 30), (104, 74, 50), (160, 30, 34), (112, 20, 26)
CARD, CARD_DARK, TAPE, INK = (176, 138, 92), (142, 108, 70), (214, 200, 160), (58, 40, 30)

# -- the figure's measures (units; the root is his pelvis) ---------------------------------------
THIGH, SHIN, ANKLE = 254.0 * K, 273.0 * K, 89.0 * K
HIP = (58.0 * K, -150.0, 0.0)                    # the left hip joint from the pelvis
LEG = THIGH + SHIN + ANKLE - HIP[1]              # the pelvis above the ground, standing straight
TORSO = 320.0 * K                                # the pelvis to the bottom of the neck
NECK = 300.0                                     # the bare bone from there to where the head's bone starts
SHOULDER = (172.0 * K, 262.0 * K, -12.0 * K)     # the left shoulder from the pelvis
UPPER, FORE, HAND = 128.0 * K, 164.0 * K, 60.0 * K
STACK_AT = (0.0, 330.0, 880.0)                   # the bottom box's foot from the pelvis: in his arms, against his chest
# the boxes, bottom to top: (width, height, depth)
BOXES = [(1500, 660, 1300), (1400, 600, 1240), (1440, 640, 1180), (1260, 560, 1120), (1300, 600, 1040), (1060, 520, 940)]
TOP_OFF = (300.0, 0.0, 90.0)                     # the top box sits this far off the middle of the one under it
ARROWS = {0: "up", 2: "down", 4: "up"}           # which boxes carry an arrow on their left side, and which way it points
ARROW = ("00100", "01110", "11111", "00100", "00100", "00100")       # top row first

HUMAN = kit.Human({
    "base": Part(None, (0, 0, 0)),
    "torso": Part("base", (0, 0, 0)),
    "head": Part("torso", (0, TORSO + NECK, 0)),
    "upper_l": Part("torso", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "thigh_l": Part("base", HIP),
    "shin_l": Part("thigh_l", (0, -THIGH, 0)),
    "foot_l": Part("shin_l", (0, -SHIN, 0)),
    "thigh_r": Part("base", (-HIP[0], HIP[1], HIP[2])),
    "shin_r": Part("thigh_r", (0, -THIGH, 0)),
    "foot_r": Part("shin_r", (0, -SHIN, 0)),
    "box0": Part("base", STACK_AT),
    **{f"box{i}": Part(f"box{i - 1}", (0, BOXES[i - 1][1], 0)) for i in range(1, 6)},
})

_NECK_TOP = np.array([0.0, TORSO + NECK, 0.0])
_SHOULDER_BONE = round(float(np.linalg.norm(np.asarray(SHOULDER) - _NECK_TOP)))

# Kujata's bones (docs/RIGS.md "Sacamano on Kujata")
BIND = kit.Binding(
    carry={
        1: ("torso", UP), 3: ("head", UP),
        12: ("upper_l", DOWN), 13: ("fore_l", DOWN), 14: ("hand_l", DOWN),
        16: ("upper_r", DOWN), 17: ("fore_r", DOWN), 18: ("hand_r", DOWN),
        20: ("thigh_l", DOWN), 21: ("shin_l", DOWN), 22: ("foot_l", DOWN),
        31: ("thigh_r", DOWN), 32: ("shin_r", DOWN), 33: ("foot_r", DOWN),
        **{24 + i: (f"box{i}", UP) for i in range(6)},
    },
    aim={2: ("torso", tuple(_NECK_TOP)),                                   # bare: up his neck
         11: ("torso", SHOULDER), 15: ("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
         19: ("base", HIP), 30: ("base", (-HIP[0], HIP[1], HIP[2])),       # the haunches: bare, pelvis to hip
         23: ("base", STACK_AT)},                                          # the tail's root: bare, pelvis to the stack's foot
    lengths={1: -round(TORSO), 2: -round(NECK), 11: -_SHOULDER_BONE, 15: -_SHOULDER_BONE,
             12: -round(UPPER), 13: -round(FORE), 16: -round(UPPER), 17: -round(FORE),
             19: -round(float(np.linalg.norm(HIP))), 30: -round(float(np.linalg.norm(HIP))),
             20: -round(THIGH), 21: -round(SHIN), 31: -round(THIGH), 32: -round(SHIN),
             23: -round(float(np.linalg.norm(STACK_AT))),
             **{24 + i: -BOXES[i][1] for i in range(5)}},
)


# -- the parts ---------------------------------------------------------------------------------

def crate(i: int) -> Soup:
    """Box `i` of the stack, from the middle of its foot: cardboard, tape down the front, over the top and down the
    back, an arrow on its left side if it has one. Every marking is cells of the face it is on."""
    w, h, d = BOXES[i]
    x, z = w / 2, d / 2
    card, dark = np.asarray(CARD) * (1 - .05 * (i % 3)), np.asarray(CARD_DARK) * (1 - .05 * (i % 3))
    mid = (0, h / 2, 0)
    tape = [-x, -w * .07, w * .07, x]
    band = lambda a, b: TAPE if a == 1 else (dark, card)                    # noqa: E731
    parts = [kit.tiles(tape, [0, h], lambda u, v: (u, v, z), band, mid),                      # front
             kit.tiles(tape, [0, h], lambda u, v: (u, v, -z), band, mid),                     # back
             kit.tiles(tape, [-z, z], lambda u, v: (u, h, v), lambda a, b: TAPE if a == 1 else card * 1.08, mid),   # top
             kit.tiles([-x, x], [-z, z], lambda u, v: (u, 0, v), lambda a, b: dark * .8, mid),                      # bottom
             kit.tiles([-z, z], [0, h], lambda u, v: (-x, v, u), lambda a, b: (dark * .9, card * .94), mid)]        # his right
    if i in ARROWS:
        rows = ARROW if ARROWS[i] == "up" else ARROW[::-1]
        n = len(rows)
        us = [-z] + [(-.5 + k / 5) * d * .46 for k in range(6)] + [z]
        vs = [0] + [h * (.14 + .72 * k / n) for k in range(n + 1)] + [h]

        def cell(a, b):
            if 1 <= a <= 5 and 1 <= b <= n and rows[n - b][a - 1] == "1":
                return INK
            return card * (.9 + .08 * b / (n + 1))
        parts.append(kit.tiles(us, vs, lambda u, v: (x, v, u), cell, mid))
    else:
        parts.append(kit.tiles([-z, z], [0, h], lambda u, v: (x, v, u), lambda a, b: (dark * .9, card * .94), mid))
    return Soup.join(parts)


def body(cid: kit.Source) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(S * 1.06, S, S * 1.1).paint(COAT, keep=.5)
    chest = cid.part(2, UP).scaled(S * 1.0, S, S * 1.06).paint(COAT, keep=.4, hi=1.2).moved((0, 80 * S, 0))
    # the coat's skirt: from his waist to above the knee, open at the foot
    w, dz = 78 * K, 62 * K
    skirt = kit.tube([(0, 40 * K, 0), (0, -110 * K, 0), (0, -250 * K, 6 * K)], [(w, dz), (w * 1.12, dz * 1.16), (w * 1.26, dz * 1.3)],
                     [COAT, COAT, COAT_DARK], sides=8, caps=False, lit=(.3, .3))
    belt = kit.tube([(0, 52 * K, 0), (0, 22 * K, 0)], [(w * 1.03, dz * 1.05)] * 2, COAT_DARK, sides=8, caps=False, lit=(.2, .2))
    out["torso"] = Soup.join([belt, skirt, chest, hips])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    out["upper_l"] = ua.scaled(S * 1.08, UPPER / cid.length(7), S * 1.08).paint(COAT, keep=.4, hi=1.2)
    out["fore_l"] = fa.scaled(S * 1.02, FORE / cid.length(8), S * 1.02).paint(COAT, keep=.4, hi=1.2)
    out["hand_l"] = hand.scaled(S * 1.05).paint(GLOVE, keep=.5)
    for part in ("upper", "fore", "hand"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    th, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    out["thigh_l"] = th.scaled(S * .98, THIGH / cid.length(19), S * .98).paint(TROUSERS, keep=.5)
    out["shin_l"] = sh.scaled(S * .94, SHIN / cid.length(20), S * .94).paint(TROUSERS, keep=.5)
    out["foot_l"] = foot.scaled(S * 1.0, ANKLE / 82.0, S * .95).paint(SHOE, keep=.4)        # Cid's foot is 82 units from ankle to sole
    for part in ("thigh", "shin", "foot"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    return out


def head() -> Soup:
    """No face: a fur hat, its flaps down, on a turned-up collar with a scarf round it (from the head bone's start,
    which is NECK above the bottom of his neck)."""
    k = K
    collar = kit.tube([(0, -NECK - 20 * k, 0), (0, -NECK + 60 * k, 4 * k), (0, 10 * k, 8 * k)], [(64 * k, 56 * k), (58 * k, 52 * k), (54 * k, 50 * k)],
                      [COAT_DARK, COAT, COAT], sides=8, caps=False, lit=(.3, .3))
    scarf = kit.tube([(0, -NECK + 40 * k, 4 * k), (0, -NECK + 84 * k, 6 * k)], [(62 * k, 57 * k), (60 * k, 55 * k)], [SCARF_DARK, SCARF], sides=8,
                     caps=False, lit=(.3, .3))
    tail = kit.box((16 * k, -NECK - 70 * k, 50 * k), (44 * k, -NECK + 50 * k, 62 * k), SCARF_DARK, lit=(.2, .3))        # the scarf's end down his front
    crown = kit.tube([(0, -6 * k, 8 * k), (0, 70 * k, 8 * k), (0, 150 * k, 6 * k), (0, 180 * k, 4 * k)],
                     [(74 * k, 76 * k), (84 * k, 86 * k), (80 * k, 82 * k), (52 * k, 54 * k)], [HAT, HAT, HAT_LIGHT, HAT_LIGHT], sides=8, lit=(.4, .3))
    flaps = [kit.box((sx * 74 * k - 10 * k, -56 * k, -40 * k), (sx * 74 * k + 10 * k, 50 * k, 46 * k), np.asarray(HAT) * .9, lit=(.2, .2)) for sx in (1, -1)]
    brim = kit.box((-62 * k, 50 * k, 70 * k), (62 * k, 108 * k, 94 * k), HAT_LIGHT, lit=(.3, .3))                       # the front flap, turned up
    return Soup.join([tail, scarf, brim, *flaps, crown, collar])


def parts() -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    out = body(cid)
    out["head"] = head()
    for i in range(6):
        out[f"box{i}"] = crate(i)
    out["box5"] = out["box5"].moved(TOP_OFF)             # the top box was never put on straight
    return out, {"ff7_source": "CID", "scale": round(S, 2), "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

STAND = (0.0, 1100.0)                            # where he stands in the bull's space: across, forward (the bull's shoulders)
FOOT_X = HIP[0] + 120.0
# keys: frame -> (torso pitch, the stack's lean at its foot, the lean each box adds, how far the pelvis sinks, pelvis forward)
KEYS = [(0, (-8, -7, -1.0, 120, -260)), (9, (-10, -8, -1.5, 200, -130)), (18, (-9, -8, -1.5, 140, 0)),
        (27, (-24, -15, -4.5, 320, -200)), (33, (-22, -13, -4.0, 300, -180)),
        (40, (12, 11, 4.0, 520, 240)), (43, (9, 6, 2.0, 520, 220)), (49, (-6, -5, -0.8, 460, 120))]
# the sideways lean of each box (degrees, bottom to top) in the pose the effect holds, and the top box's turn
REST_ROLL = (2.0, -3.5, 4.5, -5.5, 7.0, 13.0)
REST_YAW = 24.0


def performance(clip: int):
    def at(f: int):
        pitch, lean, curve, sink, fwd = kit.keyed(KEYS, f)
        settle = kit.ease((f - 41) / 8)                                   # 0 while he fights it, 1 in the pose that is held
        sway = math.sin(f * .55) * (1 - settle)
        pose = {"torso": turn(pitch, 0, 2.5 * sway), "head": turn(-pitch * .5 - 6, 0, -3 * sway)}
        for i in range(6):
            lag = math.sin(f * .55 - .5 * (i + 1)) * (1 - settle)        # each box a little behind the one under it
            roll = (4.0 + 1.2 * i) * lag * (1 if i else .6) + REST_ROLL[i] * settle
            pose[f"box{i}"] = turn(lean if i == 0 else curve, REST_YAW * settle if i == 5 else 0, roll)
        # the steps: left at 4-9, right at 11-16, right back at 20-26, left forward and down hard at 36-41 (the stomp)
        def lift(a, b, height):
            return height * math.sin(math.pi * (f - a) / (b - a)) if a < f < b else 0.0
        feet = {"l": np.array([FOOT_X, ANKLE + lift(4, 9, 260) + lift(35, 41, 520), kit.keyed([(0, -160), (4, -160), (9, 60), (35, 60), (41, 420)], f)]),
                "r": np.array([-FOOT_X, ANKLE + lift(11, 16, 260) + lift(20, 26, 300),
                               kit.keyed([(0, 40), (11, 40), (16, 180), (20, 180), (26, -260), (49, -260)], f)])}
        pelvis = np.array([70.0 * sway, LEG - sink, fwd])
        fig = HUMAN.fk(pose)
        for side in ("l", "r"):
            thigh, shin = kit.reach(fig["thigh_" + side][1], feet[side] - pelvis, THIGH, SHIN, FWD)
            pose["world:thigh_" + side], pose["world:shin_" + side], pose["world:foot_" + side] = thigh, shin, np.eye(3)
            # his hands under the bottom box's near corners
            r, j = fig["box0"]
            sx = 1 if side == "l" else -1
            grip = j + r @ np.array([sx * (BOXES[0][0] / 2 - 220), -30.0, -BOXES[0][2] / 2 + 260])
            upper, fore = kit.reach(fig["upper_" + side][1], grip, UPPER, FORE, (sx * .8, -.5, -.4))
            pose["world:upper_" + side], pose["world:fore_" + side] = upper, fore
        return pose, pelvis + [STAND[0], 0.0, STAND[1]]
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    out.parent.mkdir(parents=True, exist_ok=True)
    kit.shade_clothing(meshes, "torso")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/sacamano.py", "cameo": "Sacamano", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/sacamano)")
    ap.add_argument("--sheet", action="store_true", help="also write a preview sheet next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/kujata/)")
    a = ap.parse_args()
    out = (a.out / "KUJATA.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    chk = kit.check(FILE, out)
    print(kit.report_json({k: v for k, v in chk.items() if k != "model"}))
    title = "Sacamano (Kujata's summon, KUJATA)"
    if a.cards:                                        # at most 1600 px each
        kit.preview(out, CARDS / "sacamano-turnaround.png", "anim00", [49], yaws=(0, 45, 90, 135, 180, 225, 270, 315), size=(190, 330),
                    title=f"{title}: all round, the pose the effect holds (frame 49)")
        kit.preview(out, CARDS / "sacamano-clip.png", "anim00", [4, 14, 27, 40, 49], yaws=(0, 40, 90, 180), size=(300, 280),
                    title=f"{title}: staggering in, over backwards, the stomp, the hold")
    if a.sheet:
        kit.preview(out, out.with_name("KUJATA-close.png"), "anim00", [4, 27, 40, 49], yaws=(0, 45, 90, 180, 225), size=(300, 380),
                    title="Sacamano (KUJATA)")


if __name__ == "__main__":
    main()

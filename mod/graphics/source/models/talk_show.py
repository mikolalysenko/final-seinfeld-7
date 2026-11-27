"""Merv Griffin: Hades' summon re-shot as the talk-show set, with its host in the chair (T256).

    uv run python mod/graphics/source/models/talk_show.py            # mod/summons/merv-griffin/HADES.glb
    uv run python mod/graphics/source/models/talk_show.py --out DIR --sheet
    uv run python mod/graphics/source/models/talk_show.py --cards    # and the review cards

Mikola, 2026-11-11: "the summons are great. can you go do the rest of them?"; earlier the same
day: "the current summons are just palette swaps, they need actual models", "for each of them
we will need a custom animation and model … the redone cameos need to be really funny". The
roster's guest for Hades was already the talk-show set ("every condition at once"); what was
on screen was FF7's Hades in other colours.

The gag (docs/CAMEO_PITCHES.md): FF7 spends twenty seconds on black magic: candles, a seal on
the floor, columns, a flash. Then its reveal, a slow close-up built for a hooded skull, is a
man in a sport coat on a 1970s talk-show set, up out of the host's chair for his monologue,
turning from the empty guest chair to the camera with a host's smile and a finger for the
viewer. Where Hades stirs his cauldron, the host leans over a giant studio mug and stirs it,
and FF7's purple smoke pours out of the coffee. Where Hades throws his arms wide, so does he:
we'll be right back. The banner reads "We'll Be Right Back".

It is the set Kramer found in a dumpster and put up in his apartment, and Kramer is who the
show puts in the chair. No performer's name or likeness anywhere: three swivel chairs on a
carpeted riser, a striped flat behind them, no sign, no logo.

References: the show stills in $FS7_WORK/art-ref/kramer (NAS, never in git; 06 is the beige
sport coat over a blue open collar) and his battle model's recipe, kramer_ff7.py, whose head
this follows: a tall mop of dark hair standing straight up off a long face, long sideburns,
brows up near the hair, a long nose. There are no stills of the set on the NAS: it is its
basics only (the riser, the chairs, a flat in the browns and oranges of the decade).

Built by cameo_kit.py on Hades' skeleton (47 bones, clips of 5, 35, 82 and 10 frames):

* the set: facets on Hades' cauldron bone, which never moves: the riser, the host's chair and
  two guests' chairs, the flat (seen from the front only), and where the cauldron stands a
  pedestal table with the mug on it, its rim where the cauldron's is.
* the host: FF7's Reno (the body Kramer's battle model is made of), standing at the table:
  FF7's reveal close-up is about 400 units tall round Hades' skull, and only a standing man
  of 2.4 times the party's size has his whole head and hair in it (seated in the chair at a
  size that fits the chair, he was cropped at the hair or at the mouth: both were cast).
  Hades has no leg bones, so hips and legs are one part; the torso bends at the waist; arms
  by targets. Cid's face with
  kramer_ff7's jaw, nose and hair, polygon eyes and high brows, two mouths (a closed lopsided
  smile; open, for talking). Cue cards in his left hand; in his right a coffee stirrer on a
  bone of its own, lying along his forearm inside the sleeve until he needs it.
* skeleton: Hades has no legs: two bare bones run from the cauldron to his robe. Here they
  reach the host's waist. His jaw carries one mouth; his hood's bone, which
  hangs off the chest, carries the other (it takes the head's turn in every frame, and tips
  down into the chest to hide).
* clips (tools/summon_clip_times.py: clip 1 plays 25.7-27.8 s after the confirm, clip 2
  28.0-33.3 s, clip 3 from 33.5 s): clip 1: 0-12 turned to the guest's chair, talking, the
  cards in his hand; 13-18 round to the camera; 19-34 FF7's close-up: the smile, a finger
  for the viewer. Clip 2: 0-5 the same; 8-16 the stirrer out, over the mug; 18-66 stirring;
  70-81 upright, arms wide. Clip 3: arms wide, talking.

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
FILE = "HADES.BIN"
OUT = ROOT / "mod" / "summons" / "merv-griffin" / "HADES.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "hades"
FRAMES = {0: 5, 1: 35, 2: 82, 3: 10}

S = 2.4                                          # FF7's party polygons to the summon's size: standing, his head is where Hades' is
# stored colours, sRGB (the battle engine's light lifts them)
COAT, SHIRT, SLACKS, SHOE = (164, 142, 112), (92, 136, 186), (110, 86, 62), (60, 34, 22)
WHITE, IRIS, PUPIL, LASH, BROW = (214, 208, 196), (84, 56, 34), (14, 10, 10), (30, 20, 16), (30, 20, 16)
MOUTH, TONGUE, LIP = (56, 14, 14), (150, 60, 58), (128, 66, 58)
CARD, CARD_BLUE, STIR = (212, 208, 196), (96, 132, 180), (196, 190, 176)
CARPET, CARPET_DARK, WOOD, WOOD_DARK = (150, 70, 26), (104, 46, 18), (96, 60, 34), (62, 38, 22)
CHAIR, CHAIR_DARK, CHROME = (186, 96, 30), (126, 60, 20), (150, 152, 158)
FLAT = [(92, 54, 30), (188, 110, 36), (206, 164, 62), (150, 70, 26), (214, 196, 150)]     # the flat's stripes: the decade's browns
MUG, MUG_BAND, COFFEE = (212, 206, 190), (188, 110, 36), (52, 30, 16)

# -- the arena (X to his left, Y up from the floor, Z forward, towards the enemy) ------------------
AT = np.array([0.0, 730.0, 988.0])               # Hades' root: the middle of his cauldron; it never moves
RIM = 1457.0                                     # the cauldron's rim: the mug's
RISER = 150.0                                    # the riser's top
HIP_Z = 210.0                                    # where he stands: at the table, just behind the mug

# -- the figure's measures (units at S; "pelvis" is his waist, where Reno's root is) ---------------
WAIST = 60 * S                                   # the waist to where the chest bends
CHEST = 200 * S - WAIST                          # the chest joint to the base of the neck
NECK = 38.0                                      # the base of the neck to the head's joint (Hades' neck bone at its shortest)
SHOULDER = (110 * S, 125 * S - WAIST, 0.0)       # the left shoulder in the chest's frame
UPPER, FORE, HAND = 124 * S, 151 * S, 58 * S
HIP = (41 * S, -85 * S, 0.0)                     # the left hip joint from the waist
THIGH, SHIN, HEEL = 203 * S, 274 * S, 57 * S
STAND = RISER + HEEL + SHIN + THIGH - HIP[1]     # his waist above the floor, standing on the riser
HEAD_K = 512 * 1.10 * S                          # the face's metres to units (jerry_ff7.HEAD_SCALE)
PIVOT = (0.0, 60.0, 125.0)                       # inside the skull behind the mouth: where the shut mouth turns
PROUD = .020                                     # the mouths stand this far off the face (docs/SUMMONS.md, T252)
LIPS = 60.0
GRIP = (0.0, -70.0, 40.0)                        # the stirrer in his right fist, from the wrist
STIRRER = 460.0

HUMAN = kit.Human({
    "set": Part(None, (0, 0, 0)),
    "pelvis": Part("set", (0, STAND - AT[1], HIP_Z - AT[2])),
    "chest": Part("pelvis", (0, WAIST, 0)),
    "head": Part("chest", (0, CHEST + NECK, 0)),
    "mouth_shut": Part("head", PIVOT),
    "mouth_talk": Part("chest", (0, CHEST, 0)),                       # on the hood's bone: at the base of the neck
    "upper_l": Part("chest", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("chest", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "stir": Part("hand_r", GRIP),
})

_SH = float(np.linalg.norm(SHOULDER))
# Hades' bones (docs/RIGS.md "The talk-show set on Hades")
BIND = kit.Binding(
    carry={
        46: ("set", UP), 3: ("pelvis", UP), 4: ("chest", UP), 7: ("head", kit.unit(PIVOT)), 8: ("mouth_shut", UP), 9: ("mouth_talk", UP),
        12: ("upper_l", DOWN), 13: ("fore_l", DOWN), 14: ("hand_l", DOWN),
        30: ("upper_r", DOWN), 31: ("fore_r", DOWN), 35: ("hand_r", DOWN), 33: ("stir", DOWN),
    },
    aim={6: ("chest", (0, CHEST + NECK, 0)), 32: ("stir", (0, 0, 0))},
    ik=[((1,), (2,), "pelvis", (0, 0, 0), (0, 0, 1)),
        ((10,), (11,), "chest", SHOULDER, (0, 0, -1)),
        ((28,), (29,), "chest", (-SHOULDER[0], SHOULDER[1], SHOULDER[2]), (0, 0, -1))],
    lengths={1: -820, 2: -820, 3: -round(WAIST), 4: -round(CHEST), 6: -round(NECK), 7: -round(float(np.linalg.norm(PIVOT))), 8: -round(LIPS),
             9: -120, 10: -round(_SH * .62), 11: -round(_SH * .5), 28: -round(_SH * .62), 29: -round(_SH * .5),
             12: -round(UPPER), 13: -round(FORE), 30: -round(UPPER), 31: -round(FORE), 32: -round(float(np.linalg.norm(GRIP)))},
)


# -- the set (the arena's frame; `the_set` moves it to the cauldron bone's) ------------------------

def grid(x0, x1, z0, z1, y, nx, nz, colours) -> Soup:
    """A floor in small squares facing up (a large polygon under small ones is lost on the PS1: docs/SUMMONS.md)."""
    xs, zs = np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)
    tris, cols = [], []
    for i in range(nx):
        for k in range(nz):
            tris += kit.quad((xs[i], y, zs[k]), (xs[i + 1], y, zs[k]), (xs[i + 1], y, zs[k + 1]), (xs[i], y, zs[k + 1]))
            cols += [colours[(i + k) % len(colours)]] * 2
    return kit.facets(tris, np.array(cols, float), (0, y - 500, 0))


def wall(x0, x1, y0, y1, z, nx, ny, colour_at) -> Soup:
    """A flat in panels facing forward only: from behind it is not drawn, so FF7's camera can pass it."""
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    tris, cols = [], []
    for i in range(nx):
        for k in range(ny):
            tris += kit.quad((xs[i], ys[k], z), (xs[i + 1], ys[k], z), (xs[i + 1], ys[k + 1], z), (xs[i], ys[k + 1], z))
            cols += [colour_at(i, k)] * 2
    return kit.facets(tris, np.array(cols, float), (0, 0, z - 500))


def chair(colour=CHAIR, dark=CHAIR_DARK, k: float = S / 3.4) -> Soup:
    """A swivel chair of the decade: a padded seat and a tall back in one colour, a chrome stem, a round foot. Its foot
    stands on y = 0, its middle the origin; it faces forward."""
    top = RISER + HEEL + SHIN - RISER                                  # the seat's top above the riser: under a sitter's knees
    seat = kit.box((-330 * k, top - 150 * k, -300 * k), (330 * k, top, 330 * k), colour, lit=(.45, .25))
    back = kit.box((-330 * k, top - 60 * k, -420 * k), (330 * k, top + 860 * k, -300 * k), colour, lit=(.3, .45))
    arms = [kit.box((sx * 330 * k - 50 * k, top, -300 * k), (sx * 330 * k + 50 * k, top + 190 * k, 250 * k), dark, lit=(.4, .3)) for sx in (-1, 1)]
    stem = kit.tube([(0, top - 150 * k, 0), (0, 40, 0)], [44 * k, 44 * k], CHROME, sides=6, caps=False, lit=(.2, .5))
    foot = kit.tube([(0, 40, 0), (0, 0, 0)], [260 * k, 300 * k], dark, sides=8, lit=(.5, .2))
    return Soup.join([seat, back, *arms, stem, foot])


def mug() -> Soup:
    """The studio mug on its pedestal table, where the cauldron stands: rim at the cauldron's rim, a band round it, a
    handle, coffee to the brim."""
    cx, cz = AT[0], AT[2]
    top, r, tall = RIM, 330.0, 560.0
    wall_ = kit.tube([(cx, top - tall, cz), (cx, top - tall * .62, cz), (cx, top - tall * .40, cz), (cx, top, cz)], [r * .92, r, r, r],
                     [MUG, MUG_BAND, MUG, MUG], sides=10, caps=False, lit=(.25, .35))
    disc = [(cx + r * .9 * math.cos(math.tau * k / 10), top - 30, cz + r * .9 * math.sin(math.tau * k / 10)) for k in range(10)]
    coffee = kit.facets([((cx, top - 30, cz), disc[k], disc[(k + 1) % 10]) for k in range(10)], COFFEE, (cx, top - 500, cz))
    handle = kit.tube([(cx + r * .96, top - 110, cz), (cx + r + 190, top - 150, cz), (cx + r + 190, top - 380, cz), (cx + r * .96, top - 430, cz)],
                      [46] * 4, MUG, sides=4, caps=False, lit=(.3, .3))
    y = top - tall
    table = kit.tube([(cx, y, cz), (cx, y - 50, cz)], [370, 370], WOOD, sides=10, lit=(.5, .2))
    stem = kit.tube([(cx, y - 50, cz), (cx, 40, cz)], [60, 60], WOOD_DARK, sides=6, caps=False, lit=(.2, .4))
    foot = kit.tube([(cx, 40, cz), (cx, 0, cz)], [240, 300], WOOD_DARK, sides=8, lit=(.5, .2))
    return Soup.join([coffee, handle, wall_, table, stem, foot])


def the_set() -> Soup:
    """Everything that stands still, from the cauldron bone's joint: the riser, three chairs, the flat, the mug."""
    riser = Soup.join([
        grid(-2700, 2700, -1500, 520, RISER, 6, 3, [CARPET, CARPET_DARK]),
        wall(-2700, 2700, 0, RISER, 520, 6, 1, lambda i, k: WOOD_DARK),
    ])
    host = chair().moved((0, RISER, HIP_Z - 700))                       # his own, behind him: he is up for the monologue
    guests = [chair(colour=(196, 150, 60), dark=(132, 96, 34)).turned(kit.ry(-sx * 28)).moved((sx * 1500, RISER, HIP_Z - 620)) for sx in (1, -1)]
    stripes = [0, 1, 1, 2, 4, 2, 3, 3, 0]
    flat = wall(-2700, 2700, RISER, 3500, -1500, 9, 3, lambda i, k: np.asarray(FLAT[stripes[i]], float) * (1.0, .92, .84)[k])
    return Soup.join([host, *guests, mug(), riser, flat]).moved(-AT)


# -- the host ----------------------------------------------------------------------------------

def split(s: Soup, times: int = 1) -> Soup:
    """Every triangle into four (frank_titan.split: what lies under the eyes is cut small, for the PS1's depth order)."""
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


def torso(reno: kit.Source, skin) -> Soup:
    """Reno's open jacket as the sport coat, his shirt as the blue open collar."""
    s = reno.part(1, UP)
    c = s.col.mean(1)
    jacket = (c[:, 2] > c[:, 0] * 1.05) & (c.mean(1) < 110)
    flesh = ~jacket & (c[:, 0] > c[:, 2] * 1.25) & (c[:, 0] > 80)
    s.paint(COAT, jacket, keep=.45, lo=.7, hi=1.2)
    s.paint(SHIRT, ~jacket & ~flesh, keep=.4, lo=.75, hi=1.2)
    s.paint(skin, flesh, keep=.5)
    return s.scaled(S)


def standing(reno: kit.Source) -> Soup:
    """His hips and legs as one part (Hades has no leg bones: a robe), standing, feet a little apart. From his waist."""
    hips = reno.part(7, DOWN).scaled(S * 1.02, S, S * 1.05).paint(SLACKS, keep=.5)
    th, sh, _ = reno.limb(9, 10, 11, folds=BACK)
    foot = reno.part(11, DOWN, hint=reno.direction(13), to=FWD, more=(13,))
    th = th.scaled(S * 1.1, THIGH / reno.length(9), S * 1.1).paint(SLACKS, keep=.5)
    sh = sh.scaled(S, SHIN / reno.length(10), S).paint(SLACKS, keep=.5)
    foot = foot.scaled(S).paint(SHOE, keep=.45)
    parts = [hips]
    for sx in (1, -1):
        out = kit.rz(-sx * 4) @ kit.ry(sx * 12)                           # feet apart, toes out
        hip = np.array([sx * HIP[0], HIP[1], HIP[2]])
        knee = hip + out @ np.array([0, -THIGH, 0])
        leg_t, leg_s, leg_f = (p if sx == 1 else p.mirrored() for p in (th, sh, foot))
        parts += [leg_t.turned(out).moved(hip), leg_s.turned(out).moved(knee), leg_f.turned(out).moved(knee + out @ np.array([0, -SHIN, 0]))]
    return Soup.join(parts)


def cards() -> Soup:
    """Cue cards in his left hand: a small stack, the top one blue."""
    stack = [kit.box((-70, -150 - 14 * k, 20 + 12 * k), (70, 60 - 14 * k, 30 + 12 * k), CARD_BLUE if k == 0 else CARD, lit=(.2, .5)) for k in range(3)]
    return Soup.join(stack).moved((10, -HAND * .55, 30))


def body(reno: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {"pelvis": standing(reno), "chest": torso(reno, skin).moved((0, -WAIST, 0))}
    ua, fa, hand = reno.limb(27, 28, 29, folds=FWD)
    out["upper_l"] = ua.scaled(S * 1.05, UPPER / reno.length(27), S * 1.05).paint(COAT, keep=.45, lo=.7, hi=1.2)
    out["fore_l"] = fa.scaled(S * 1.05, FORE / reno.length(28), S * 1.05).paint(COAT, keep=.45, lo=.7, hi=1.2)
    hand = hand.scaled(S).paint(skin, keep=.55)
    tip, x = float(hand.pos[..., 1].min()), float(hand.pos[..., 0].mean())
    finger = kit.tube([(-x, tip + 40, 20), (-x, tip - 110, 20)], [26, 18], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))     # the one for the viewer
    out["hand_l"] = Soup.join([cards(), hand])
    out["upper_r"], out["fore_r"], out["hand_r"] = out["upper_l"].mirrored(), out["fore_l"].mirrored(), Soup.join([hand.mirrored(), finger])
    out["stir"] = kit.tube([(0, 60, 0), (0, -STIRRER, 0)], [14, 14], STIR, sides=4, lit=(.2, .4))
    return out


def head() -> tuple[Soup, Soup, Soup, np.ndarray]:
    """Cid's face with kramer_ff7's jaw, nose and hair; polygon eyes under brows up near the hair; his two mouths.
    Returns the head, the shut mouth (from where it turns), the talking one (from the head's joint), his skin."""
    import jerry_ff7 as jf
    import kramer_ff7 as kr
    face = kit.Face(jaw=kr.JAW, nose=kr.NOSE, tone=(1.44, 1.30, 1.24))
    base = face.base
    dark = (face.skin.col.mean((1, 2)) < 60) & (face.skin.centres[:, 1] < .075)
    face.skin.col[dark] = np.clip(np.asarray(base) * .66, 0, 255)
    hair = [kit.from_fp(s) for s in (jf.forehead(base), jf.sideburns(), kr.hair())]

    def eye(side: int) -> Soup:
        white = face.shape([(12, 29), (19, 21), (29, 18.5), (40, 20.5), (49, 28), (40, 37), (29, 39), (19, 37)], WHITE, .0110, side)
        iris = face.shape([(24, 24.5), (30, 23), (35, 25.5), (36, 30), (33, 35), (27, 36), (23, 32)], IRIS, .0128, side)
        pupil = face.shape([(27.5, 27), (31.5, 27), (32.5, 30.5), (29.5, 32.5), (26.5, 30.5)], PUPIL, .0142, side)
        lid = face.stroke([(12, 29), (19, 21), (29, 18.5), (40, 20.5), (50, 28)], [1.2, 1.8, 2.0, 1.8, 1.2], LASH, .0146, side)
        brow = face.stroke([(8, 14), (15, 9.5), (25, 7.5), (36, 7.5), (46, 9.5), (53, 14)], [3.6, 5.0, 5.4, 5.4, 4.6, 3.0], BROW, .0210, side)    # high: astonished
        return Soup.join([brow, lid, pupil, iris, white])

    parts = [face.both(eye), face.skin, split(face.patch(), 2), *hair]
    at = np.asarray(jf.HEAD_AT, float) * 512 * S
    whole = Soup.join(parts).scaled(HEAD_K).moved(at)
    shut = Soup.join([                                                    # a closed, lopsided smile: both corners up, one higher
        face.stroke([(12, 20.5), (21, 24), (32, 25), (43, 23), (52, 18)], [1.6, 2.2, 2.4, 2.2, 1.6], np.asarray(MOUTH) * 1.2, PROUD + .0060, cell="mouth"),
        face.stroke([(26, 31), (37, 30)], 1.3, np.asarray(base) * .62, PROUD + .0060, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    gape = [(15, 19), (24, 16.5), (32, 16), (40, 16.5), (49, 19), (46, 32), (40, 39), (32, 41), (24, 39), (18, 32)]
    talk = Soup.join([                                                    # open, mid-word: no teeth to speak of
        face.shape([(22, 31), (32, 28), (42, 31), (40, 37), (32, 39), (24, 37)], TONGUE, PROUD + .0090, cell="mouth"),
        face.shape(gape, MOUTH, PROUD + .0070, cell="mouth"),
        face.stroke(gape + gape[:1], 2.0, LIP, PROUD + .0064, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    return whole, shut.moved(-np.asarray(PIVOT, float)), talk.moved((0, NECK, 0)), base


def parts() -> tuple[dict[str, Soup], dict]:
    reno = kit.Source.party("ENEMY048")
    whole, shut, talk, base = head()
    out = body(reno, np.clip(np.asarray(base) * 1.0, 0, 255))
    out["head"], out["mouth_shut"], out["mouth_talk"] = whole, shut, talk
    out["set"] = the_set()
    return out, {"ff7_source": "ENEMY048 (body), CID (head)", "scale": S, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

SHOWN, HIDDEN = np.eye(3), kit.ry(180)
_M = np.array([0.0, NECK + .05 * HEAD_K, .15 * HEAD_K])              # the talking mouth from the base of his neck
TUCK = kit.rx(math.degrees(math.atan2(_M[2], -_M[1])))               # ... tipped over and down into his chest: hidden


def C(x, y, z):
    """A wrist's place in the chest's frame (it goes with the chest), in units at S = 3."""
    return ("c", (x * S / 3, y * S / 3, z * S / 3))


def W(x, y, z):
    """A wrist's place in the arena."""
    return ("w", (x, y, z))


# his wrists, in units at S = 3 (C) or in the arena (W)
_SIDE_L = C(330, -330, 120)                                         # the left hand down by his side
_CARDS = C(230, 150, 420)                                           # the cards held up in front of him
_GEST_L = C(500, 300, 380)                                          # ... waved at the guest's chair
_POINT = C(-300, 360, 470)                                          # the finger, up by his face, at the viewer
_COCK = C(-330, 200, 300)
_REST_R = C(-330, -330, 120)
_WIDE_L, _WIDE_R = C(760, 470, 120), C(-760, 470, 120)              # arms wide
_OVER = W(-60, RIM + 330, AT[2] - 130)                              # his right fist over the mug
_STIR_R = 130.0                                                     # the circle the stirrer makes


def _stir(turns: float):
    a = math.tau * turns
    return W(-40 + _STIR_R * math.cos(a), RIM + 320, AT[2] - 130 + _STIR_R * math.sin(a))


CLIPS = {
    # the flash: he is mid-monologue, turned to the chair on his right
    0: {"lean": [(0, 2)], "chest": [(0, (0, -34, 0))], "head": [(0, (0, -30, 0))],
        "hl": [(0, _CARDS)], "hr": [(0, _REST_R)], "out": [(0, 0)], "talk": [(0, 4)]},
    # ... talking, the cards waved; round to the camera; FF7's close-up: the smile, the finger
    1: {"lean": [(0, 2), (12, 2), (18, 6), (34, 6)],
        "chest": [(0, (0, -34, 0)), (12, (0, -34, 0)), (18, (0, 0, 0)), (34, (0, 0, 0))],
        "head": [(0, (0, -30, 0)), (5, (4, -34, 5)), (10, (0, -30, -4)), (13, (0, -20, 0)), (18, (-4, 0, 0)), (24, (-4, 0, 7)), (34, (-4, 0, 5))],
        "hl": [(0, _CARDS), (4, _GEST_L), (8, _CARDS), (12, _GEST_L), (18, _CARDS), (34, _CARDS)],
        "hr": [(0, _REST_R), (19, _REST_R), (22, _COCK), (25, _POINT), (34, _POINT)],
        "out": [(0, 0)], "talk": [(1, 3), (6, 8), (10, 12)]},
    # the close-up still; then over the mug, stirring, FF7's smoke coming up out of it; upright again, arms wide
    2: {"lean": [(0, 6), (5, 6), (14, 36), (64, 36), (72, 0), (81, -6)],
        "chest": [(0, (0, 0, 0)), (14, (0, 8, 0)), (64, (0, 8, 0)), (72, (0, 0, 0))],
        "head": [(0, (-4, 0, 5)), (5, (-4, 0, 5)), (14, (14, 0, 0)), (30, (14, 0, 0)), (36, (-28, 0, 0)), (44, (-28, 0, 0)), (50, (14, 0, 0)), (64, (14, 0, 0)),
                 (72, (-4, 0, 0)), (81, (-6, 0, 0))],
        "hl": [(0, _CARDS), (10, _CARDS), (16, _SIDE_L), (64, _SIDE_L), (74, _WIDE_L), (81, _WIDE_L)],
        "hr": [(0, _POINT), (5, _POINT), (10, _COCK), (16, _OVER)] + [(18 + k * 4, _stir(k / 8)) for k in range(12)] + [(66, _OVER), (74, _WIDE_R), (81, _WIDE_R)],
        "out": [(0, 0), (9, 0), (15, 1), (64, 1), (70, 0), (81, 0)], "talk": [(74, 81)]},
    # we'll be right back
    3: {"lean": [(0, -6)], "chest": [(0, (0, 0, 0))], "head": [(0, (-6, 0, 0)), (4, (-6, 0, 6)), (9, (-6, 0, 0))],
        "hl": [(0, _WIDE_L)], "hr": [(0, _WIDE_R)], "out": [(0, 0)], "talk": [(0, 2), (5, 7)]},
}


def _hand(keys, f, chest):
    r, j = chest

    def world(v):
        kind, p = v
        return j + r @ np.asarray(p, float) if kind == "c" else np.asarray(p, float) - AT
    return kit.keyed([(k, world(v)) for k, v in keys], f)


def performance(clip: int):
    keys = CLIPS[clip]

    def at(f: int):
        talking = any(a <= f <= b for a, b in keys["talk"])
        lean = float(kit.keyed(keys["lean"], f))
        c, h = kit.keyed(keys["chest"], f), kit.keyed(keys["head"], f)
        pose = {"chest": turn(lean + c[0], c[1], c[2]), "head": turn(*h)}
        pose["mouth_shut"] = HIDDEN if talking else SHOWN
        fig = HUMAN.fk(pose)
        head_r = fig["head"][0]
        pose["world:mouth_talk"] = head_r if talking else head_r @ TUCK
        chest = fig["chest"]
        for side, sx in (("l", 1.0), ("r", -1.0)):
            target = _hand(keys["h" + side], f, chest)
            elbow = chest[0] @ np.array([.5 * sx, -.75, -.45])
            upper, fore = kit.reach(fig["upper_" + side][1], target, UPPER, FORE, elbow, chest[0] @ FWD)
            pose["world:upper_" + side], pose["world:fore_" + side], pose["world:hand_" + side] = upper, fore, fore
        # the stirrer: along his forearm inside the sleeve; out, it hangs straight down from his fist into the mug
        out = float(kit.keyed(keys["out"], f))
        fig = HUMAN.fk(pose)
        fore = fig["fore_r"][0]
        along = fore @ kit.rx(180)                                        # its length back up the forearm
        down = np.eye(3)
        m = along * (1 - out) + down * out
        u, _, vt = np.linalg.svd(m)                                       # the nearest rotation between the two
        pose["world:stir"] = u @ vt
        return pose, AT
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "pelvis", "chest")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/talk_show.py", "cameo": "Merv Griffin", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/merv-griffin)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/hades/)")
    a = ap.parse_args()
    out = (a.out / "HADES.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    if a.cards:
        kit.cards(out, CARDS, "talk-show", "Merv Griffin (Hades' summon, HADES)", "anim01", 28, [4, 12, 28], (7, 8, 9), [28, 6],
                  more={"anim02": [16, 30, 44, 78]})
    if a.sheet:
        kit.preview(out, out.with_name("HADES-clip1.png"), "anim01", [4, 12, 28], yaws=(0, 40, 90, 180), size=(300, 280),
                    title="Merv Griffin (HADES) clip 1: talking to the guest's chair, round to the camera, the finger")
        kit.preview(out, out.with_name("HADES-clip2.png"), "anim02", [16, 30, 44, 78], yaws=(0, 40, 90, 180), size=(300, 280),
                    title="Merv Griffin (HADES) clip 2: over the mug, stirring, arms wide")
        kit.preview(out, out.with_name("HADES-head.png"), "anim01", [28, 6], yaws=(0, 35, 90, 180), size=(300, 300), only=(7, 8, 9),
                    title="Merv Griffin (HADES): the head, smiling and talking")


if __name__ == "__main__":
    main()

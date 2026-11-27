"""The Soup Nazi himself: Ifrit's summon given a creature of its own (T244).

    uv run python mod/graphics/source/models/soup_nazi.py            # mod/summons/soup-nazi/IFLEET.glb
    uv run python mod/graphics/source/models/soup_nazi.py --out DIR --sheet
    uv run python mod/graphics/source/models/soup_nazi.py --cards    # and the review cards

Mikola, 2026-11-11: "the current summons are just palette swaps, they need actual models";
on this one, when the agent pitched another guest: "ifrit is soup nazi". The guest, the name
and the banner ("No Soup For You") were already his; what the summon showed was FF7's Ifrit in
chef's colours.

The gag (docs/CAMEO_PITCHES.md): the fire that erupts from the floor is his stockpot boiling
over, and he comes up out of it standing in the pot to the waist, ramrod straight, one fist on
his hip, the ladle upright like a sceptre. In the wide shot and from above he stirs. Then he
tastes: the ladle goes to his lips, and in FF7's close-up of the demon's mouth filling with
fire it is his mouth the fire comes out of, the glare not moving. The arm goes out, stiff,
pointing, and the ball of fire is his answer: no soup for you.

References: the show stills in $FS7_WORK/art-ref/soup-nazi (NAS, never in git) and the concept
sheet mod/graphics/concept/CA-60-soup-nazi.png. What they say makes him the soup chef: lean and
upright; dark wavy hair swept up and back; dark arched brows drawn down in a glare; a thick
dark moustache; a white double-breasted chef's jacket, a cream neckerchief tied loosely at the
throat, a white apron; a steel ladle. The stills have no full-body view and no ladle in his
hand (he is always behind the counter); the sheet supplies both.

Built by cameo_kit.py on Ifrit's skeleton (48 bones, clips of 100 and 45 frames):

* body, from the waist up: Cid's polygons from the base disc stood up straight and scaled,
  repainted as the jacket (white, FF7's shading kept), sleeves and hands; his hips as the top
  of the dark trousers under the apron. Buttons, neckerchief, apron and its bow are facets.
* head: Cid's face as jerry_ff7.cid_face leaves it, narrowed; jerry_ff7's swept-up hair shell
  in dark brown; eyes, glaring brows and the moustache as polygons where FF7's texels were.
* the pot: a twelve-sided steel stockpot as tall as his legs would be, soup to the brim, two
  handles; it rides the root, so it travels with him. No legs are built: they are in the soup.
* the ladle: a steel bowl of soup on a long handle, on a bone of its own past his right hand
  (Ifrit's fingers), so it turns in his grip.
* skeleton: Ifrit's tree and bone count; lengths within the importer's limits. Ifrit's legs,
  toes, claws, tail plates and horns carry nothing. **Bone 6**, a bare bone off Ifrit's neck,
  is where the effect lights the fire of the close-up (at its end: with the bone left lying
  along the head the flame burned over his hair); here it is aimed at his lips.
* clips: the root is FF7's in the first (the pot stands where Ifrit does); in the second his
  face is placed where FF7's close-up looks for the demon's (`ff7_head`, `AIM`). Frames
  against the cast: clip 0 plays 5.3-12.0 s after the confirm (0-48 the sceptre, up through
  the fire; 58-88 the stir; 88-99 the ladle to his lips), clip 1 12.0-15.0 s (0-8 the taste;
  14-30 the ladle back in the pot, the fire at his mouth; 35-44 the arm out, held inside the
  ball of fire).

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
from cameo_kit import DOWN, FWD, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FILE = "IFLEET.BIN"
OUT = ROOT / "mod" / "summons" / "soup-nazi" / "IFLEET.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "ifrit"
FRAMES = {0: 100, 1: 45}

S = 1.95                                         # Cid's polygons to Ifrit's size: his pelvis where the demon's root is
# stored colours, sRGB (the battle engine's light lifts them)
JACKET, APRON, KERCHIEF = (196, 192, 182), (206, 204, 196), (204, 190, 150)
BUTTON, TROUSERS = (120, 118, 112), (44, 40, 40)
STEEL_DARK, STEEL, STEEL_LIGHT = (62, 66, 74), (120, 126, 136), (186, 190, 198)
SOUP, SOUP_LIGHT = (212, 110, 24), (240, 160, 50)
WHITE, IRIS, PUPIL, LASH, BROW, TACHE = (204, 196, 184), (52, 30, 18), (14, 8, 6), (20, 10, 6), (30, 18, 12), (34, 20, 14)

# -- the figure's measures (units; "base" is the root: it never turns, the pot rides it) -----------
WAIST = 1103.0                                   # the root's height: FF7 keeps Ifrit's there in both clips
HIPS = 156.0                                     # pelvis to the bottom of the ribs
CHEST = 365.0                                    # ... to the neck
NECK = 60.0
SHOULDER = (272.0, 277.0, -18.0)                 # the left shoulder in the chest's frame
UPPER, FORE = 214.0, 270.0
HAND = 118.0                                     # wrist to the middle of the fist: where the ladle is held
HEAD_K = 512 * 1.10 * S
PIVOT = (0.0, 60.0, 40.0)                        # inside the skull: where Ifrit's head and jaw bones start
MOUTH = (0.0, 0.03 * HEAD_K, 0.155 * HEAD_K)     # his lips, from the neck joint
POT_R, POT_RIM, POT_SOUP = 430.0, -205.0, -262.0  # the pot round the root: radius, the rim and the soup below the waist

HUMAN = kit.Human({
    "base": Part(None, (0, 0, 0)),
    "hips": Part("base", (0, 0, 0)),
    "chest": Part("hips", (0, HIPS, 0)),
    "head": Part("chest", (0, CHEST, 0)),
    "upper_l": Part("chest", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("chest", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "ladle": Part("hand_r", (0, -HAND, 0)),
})

# Ifrit's bones (docs/RIGS.md "The Soup Nazi on Ifrit")
BIND = kit.Binding(
    carry={
        31: ("base", DOWN), 1: ("hips", UP), 2: ("chest", UP), 4: ("head", kit.unit(PIVOT)),
        9: ("upper_l", DOWN), 10: ("fore_l", DOWN), 11: ("hand_l", DOWN),
        17: ("upper_r", DOWN), 18: ("fore_r", DOWN), 19: ("hand_r", DOWN), 20: ("ladle", DOWN),
    },
    aim={6: ("head", MOUTH)},        # Ifrit's bare jaw bone: the effect lights its fire at this bone's end
    ik=[((7,), (8,), "chest", SHOULDER, (0, 0, -1)),
        ((15,), (16,), "chest", (-SHOULDER[0], SHOULDER[1], SHOULDER[2]), (0, 0, -1))],
    lengths={1: -round(HIPS), 2: -round(CHEST - NECK), 3: -round(NECK), 4: -round(float(np.linalg.norm(PIVOT))),
             6: -round(float(np.linalg.norm(np.subtract(MOUTH, PIVOT)))), 7: -260, 8: -150, 15: -260, 16: -150,
             9: -round(UPPER), 10: -round(FORE), 11: -round(HAND), 17: -round(UPPER), 18: -round(FORE), 19: -round(HAND)},
)


# -- the parts ---------------------------------------------------------------------------------

def disc(y: float, r: float, colour, sides: int = 12, up: bool = True, rim=None) -> Soup:
    pts = [(r * math.cos(math.tau * k / sides), y, r * math.sin(math.tau * k / sides)) for k in range(sides)]
    tris = [((0, y, 0), pts[k], pts[(k + 1) % sides]) for k in range(sides)]
    cols = [[colour, rim if rim is not None else colour, rim if rim is not None else colour]] * sides
    return kit.facets(tris, cols, (0, y - (50 if up else -50), 0))


def pot() -> Soup:
    """A steel stockpot round the root: floor to just under his waist, soup to the brim, two handles."""
    sides = 12
    wall = kit.tube([(0, -WAIST, 0), (0, -WAIST + 90, 0), (0, POT_RIM - 60, 0), (0, POT_RIM, 0)],
                    [POT_R * .97, POT_R, POT_R, POT_R * 1.03], [STEEL_DARK, STEEL, STEEL, STEEL_LIGHT], sides=sides, caps=False,
                    lit=(.2, .5))
    lip = kit.tube([(0, POT_RIM, 0), (0, POT_RIM - 4, 0)], [POT_R * 1.03, POT_R * .93], STEEL_LIGHT, sides=sides, caps=False, lit=(0, 0))
    lip.pos = lip.pos[:, [0, 2, 1]]                 # the rim's top faces up
    lip.col = lip.col[:, [0, 2, 1]]
    soup = disc(POT_SOUP, POT_R * .95, SOUP_LIGHT, sides, rim=SOUP)
    handles = []
    for sx in (1, -1):
        x0, x1 = sx * POT_R * .98, sx * (POT_R + 78)
        handles.append(kit.box((min(x0, x1), POT_RIM - 120, -70), (max(x0, x1), POT_RIM - 84, 70), STEEL_LIGHT))
    return Soup.join([wall, lip, soup, *handles])


def ladle() -> Soup:
    """From his fist: the handle up past it a little and down to a bowl of soup. Along -Y, the bowl opening to +Z."""
    handle = kit.tube([(0, 96, 0), (0, -330, 0)], [14, 14], [STEEL_LIGHT, STEEL], sides=5, lit=(.2, .5))
    hook = kit.tube([(0, 96, 0), (0, 118, -22)], [14, 11], STEEL_LIGHT, sides=5, lit=(.2, .5))
    c, r = np.array([0.0, -392.0, 30.0]), 92.0
    rings, sides = 3, 8
    pts = [[c + r * np.array([math.cos(math.tau * k / sides) * math.cos(a), math.sin(math.tau * k / sides) * math.cos(a), -math.sin(a) * .8])
            for k in range(sides)] for a in (0.0, math.radians(40), math.radians(72))]
    tris, cols = [], []
    for i in range(rings - 1):
        for k in range(sides):
            tris += kit.quad(pts[i][k], pts[i][(k + 1) % sides], pts[i + 1][(k + 1) % sides], pts[i + 1][k])
            cols += [STEEL if i else STEEL_LIGHT] * 2
    for k in range(1, sides - 1):
        tris.append((pts[-1][0], pts[-1][k], pts[-1][k + 1]))
        cols.append(STEEL_DARK)
    bowl = kit.facets(tris, cols, c + [0, 0, 30])
    soup = kit.facets([(c + [0, 0, 4], pts[0][k] * [.9, .9, 1] + c * [.1, .1, 0] + [0, 0, 4], pts[0][(k + 1) % sides] * [.9, .9, 1] + c * [.1, .1, 0] + [0, 0, 4])
                       for k in range(sides)], SOUP_LIGHT, c - [0, 0, 60])
    return Soup.join([handle, hook, bowl, soup])


def body(cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(S * .98, S, S * 1.0).paint(TROUSERS, keep=.5)
    # the apron: from the waist down into the pot, round the front; its strings in a bow behind
    top, low = HIPS * .55, POT_RIM - 30
    w0, w1, z0, z1 = 150.0, 190.0, 128.0, 150.0
    front = kit.quad((-w0, top, z0), (w0, top, z0), (w1, low, z1), (-w1, low, z1))
    sides = kit.quad((w0, top, z0), (w0 + 22, top, 20), (w1 + 26, low, 30), (w1, low, z1)) + \
        kit.quad((-w0 - 22, top, 20), (-w0, top, z0), (-w1, low, z1), (-w1 - 26, low, 30))
    apron = kit.facets(front + sides, [APRON] * 2 + [np.asarray(APRON) * .86] * 4, (0, 0, -100), lit=(.2, .3))
    band = kit.tube([(0, top - 6, 0), (0, top + 26, 0)], [(176, 146), (176, 146)], np.asarray(APRON) * .93, sides=8, caps=False, lit=(.2, .4))
    bow = Soup.join([kit.box((-74, top - 10, -168), (-8, top + 34, -140), APRON), kit.box((8, top - 10, -168), (74, top + 34, -140), APRON),
                     kit.box((-34, top - 150, -160), (-10, top - 6, -142), np.asarray(APRON) * .9),
                     kit.box((10, top - 130, -160), (34, top - 6, -142), np.asarray(APRON) * .9)])
    out["hips"] = Soup.join([hips, apron, band, bow])
    chest = cid.part(2, UP).scaled(S * .86, S, S * .94).paint(JACKET, keep=.34, hi=1.18)
    front = float(chest.pos[..., 2].max())
    buttons = Soup.join([kit.box((sx * 62 - 13, y - 13, front * .86), (sx * 62 + 13, y + 13, front * .86 + 12), BUTTON)
                         for sx in (1, -1) for y in (118, 190, 262)])
    # the neckerchief: a band round the throat, a knot, two tails
    y0 = CHEST - 12
    band2 = kit.tube([(0, y0 - 16, 6), (0, y0 + 30, 0)], [(104, 96), (92, 86)], KERCHIEF, sides=8, caps=False, lit=(.3, .4))
    knot = kit.box((-30, y0 - 46, front * .78), (30, y0 + 4, front * .78 + 34), np.asarray(KERCHIEF) * 1.04)
    tails = kit.facets(kit.quad((-26, y0 - 40, front * .8 + 30), (-4, y0 - 40, front * .8 + 34), (-22, y0 - 150, front * .9 + 18), (-66, y0 - 132, front * .9 + 8))
                       + kit.quad((4, y0 - 40, front * .8 + 34), (26, y0 - 40, front * .8 + 30), (62, y0 - 118, front * .9 + 8), (24, y0 - 140, front * .9 + 18)),
                       [KERCHIEF] * 2 + [np.asarray(KERCHIEF) * .9] * 2, (0, y0 - 80, 0), lit=(.2, .2))
    out["chest"] = Soup.join([chest, buttons, band2, knot, tails])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = ua.scaled(S * .92, UPPER / cid.length(7), S * .92).paint(JACKET, keep=.4, hi=1.2)
    fa = fa.scaled(S * .88, FORE / cid.length(8), S * .88).paint(JACKET, keep=.4, hi=1.2)
    hand = hand.scaled(S * .94).paint(skin, keep=.55)
    out["upper_l"], out["fore_l"], out["hand_l"] = ua, fa, Soup.join([hand, finger(hand, skin, 1)])
    out["upper_r"], out["fore_r"], out["hand_r"] = ua.mirrored(), fa.mirrored(), hand.mirrored()
    # (the ladle's handle runs through the right fist: it is the ladle's own part)
    return out


def finger(hand: Soup, skin, sx: int) -> Soup:
    """The index finger out straight past the fist: the arm that points."""
    tip = float(hand.pos[..., 1].min())
    x = float(hand.pos[..., 0].mean())
    return kit.tube([(x + sx * 4, tip + 30, 16), (x + sx * 4, tip - 56, 16)], [15, 10], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))


def head() -> tuple[Soup, np.ndarray]:
    """Cid's face, leaner; swept-up dark hair; the glare and the moustache as polygons."""
    import jerry_ff7 as jf
    face = kit.Face(jaw=.20, nose=(.008, .004), strap=jf.HAIR_DARK, tone=(1.26, 1.24, 1.22))
    base = face.base
    hair = [kit.from_fp(s) for s in (jf.forehead(base), jf.sideburns(), jf.hair())]

    def eye(side: int) -> Soup:
        white = face.shape([(15, 30), (21, 26), (29, 24.5), (39, 26), (47, 30), (39, 35), (29, 36.5), (21, 35)], WHITE, .0050, side)
        iris = face.shape([(24, 25.5), (30, 24.5), (35, 26.5), (36, 31), (33, 35), (27, 36), (23, 32)], IRIS, .0068, side)
        pupil = face.shape([(27.5, 27.5), (31.5, 27.5), (32.5, 31), (29.5, 33), (26.5, 31)], PUPIL, .0082, side)
        lid = face.stroke([(13, 30.5), (19, 26), (29, 24), (40, 25.5), (49, 30)], [1.8, 3.0, 3.4, 3.0, 1.6], LASH, .0086, side)
        # the brow drawn down to the nose and up at the temple: the glare
        brow = face.stroke([(5, 20), (16, 16.5), (30, 13), (43, 11), (53, 12)], [5.8, 6.2, 5.6, 4.6, 3.0], BROW, .0092, side)
        return Soup.join([white, iris, pupil, lid, brow])

    # the moustache: thick, over the whole lip, the ends a little down (mouth cell pixels: the lips' line is near y = 22)
    tache = Soup.join([
        face.shape([(3, 24), (9, 11), (21, 3), (32, 1), (43, 3), (55, 11), (61, 24), (54, 29), (42, 23), (32, 21), (22, 23), (10, 29)],
                   TACHE, .0105, cell="mouth"),
        face.stroke([(20, 25), (32, 23.5), (44, 25)], 2.0, np.asarray(base) * .5, .0060, cell="mouth"),      # the lower lip under it
    ])
    whole = Soup.join([face.skin, face.patch(), *hair, face.both(eye), tache])
    return whole.scaled(HEAD_K).moved(np.asarray(jf.HEAD_AT, float) * 512 * S), base


def parts() -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    whole, base = head()
    out = body(cid, np.clip(np.asarray(base) * 1.04, 0, 255))
    out["head"], out["base"], out["ladle"] = whole, pot(), ladle()
    return out, {"ff7_source": "CID", "scale": S, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

def ff7_root(clip: int) -> list[np.ndarray]:
    model, _ = kit.creature(FILE)
    return [kit.FLIP @ np.asarray(pos, float) for pos, _ in model.clips()[0][clip][1].frames]


def ff7_head(clip: int) -> list[np.ndarray]:
    """Where Ifrit's head is from his root in each frame of FF7's clip (the figure's frame): the middle of the
    head bone's polygons. FF7's close-up is aimed there."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[5].mesh.vertices, float)
    out = []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[5]
        out.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3] - np.asarray(pos, float)))
    return out


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# the body's key poses: part -> (pitch, yaw, roll[, twist]) degrees; the left arm is at +X
FIST_ON_HIP = {"upper_l": (14, 0, 34, -40), "fore_l": (-98, 0, 0), "hand_l": (0, 0, 0)}
STRAIGHT = {"hips": (0, 0, 0), "chest": (-4, 0, 0), "head": (-6, 0, 0), **FIST_ON_HIP}          # ramrod
OVER_POT = {"hips": (14, 0, 0), "chest": (20, 0, 0), "head": (16, 0, 0), **FIST_ON_HIP}         # bent to the soup
TASTING = {"hips": (8, 0, 0), "chest": (12, 8, 0), "head": (6, 32, 0), **FIST_ON_HIP}          # out over the rim, his face to FF7's close camera (below him, on his left)
# no soup for you: the left arm out stiff, pointing
REFUSING = {"hips": (2, -8, 0), "chest": (0, -12, 0), "head": (-4, 8, 0),
            "upper_l": (-92, 0, 4, 0), "fore_l": (-2, 0, 0), "hand_l": (0, 0, 0)}
BODY = {0: [(0, STRAIGHT), (48, STRAIGHT), (58, OVER_POT), (88, OVER_POT), (99, TASTING)],
        1: [(0, TASTING), (29, TASTING), (35, REFUSING), (44, REFUSING)]}
# the ladle: (frame, where his right fist is, which way the ladle runs from it to the bowl, which way the bowl opens),
# in the figure's frame from the root. "lips" + offset: from his mouth, wherever the pose has put it
SCEPTRE = ((-262, 322, 170), (0.06, 1, 0.04), (0, 0, 1))
IN_SOUP = ((-70, -10, 200), (0, -1, 0.12), (0, 0, 1))
UP_BACK = ((-330, 500, -40), (-0.35, 0.86, -0.36), (0, 0, 1))
STIR_R, STIR_PERIOD = 90.0, 16.0                      # the stir: a circle of the fist over the pot, frames a turn
LADLE = {0: [(0, SCEPTRE), (48, SCEPTRE), (58, IN_SOUP), (88, IN_SOUP), (99, "lips")],
         1: [(0, "lips"), (8, "lips"), (14, IN_SOUP), (30, IN_SOUP), (36, UP_BACK), (44, UP_BACK)]}
BOWL = 392.0                                          # fist to the middle of the bowl
SIP = ((1.0, 0.22, -0.3), (0, -26, 96))               # tasting: the ladle comes in from his right; the bowl from his lips
LIPS = (0.0, 0.03, 0.155)                             # his lips from the neck joint, the face's metres
EYES = (0.0, 0.09, 0.15)
# the face in clip 1 from where Ifrit's head is (left, up, forward): FF7's close-up is on the demon's muzzle
AIM = (-40.0, -118.0, 200.0)


def _ladle(clip: int, f: int, pose: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """His fist, the ladle's direction and the way its bowl opens at frame f."""
    fig = HUMAN.fk(pose)
    r, j = fig["head"]
    lips = j + r @ (np.asarray(LIPS) * HEAD_K)
    d = kit.unit(SIP[0])
    sip = (lips + np.asarray(SIP[1], float) - BOWL * d, d, np.array([0.0, 1, 0]))
    keys = [(k, sip if v == "lips" else v) for k, v in LADLE[clip]]
    fist = kit.keyed([(k, v[0]) for k, v in keys], f)
    way = kit.unit(kit.keyed([(k, kit.unit(v[1])) for k, v in keys], f))
    opens = kit.unit(kit.keyed([(k, v[2]) for k, v in keys], f))
    stirring = float(kit.keyed([(0, 0), (52, 0), (60, 1), (86, 1), (92, 0)], f)) if clip == 0 else 0.0
    a = math.tau * f / STIR_PERIOD
    fist = fist + stirring * STIR_R * np.array([math.cos(a), 0, math.sin(a)])
    way = kit.unit(way + stirring * .16 * np.array([math.cos(a), 0, math.sin(a)]))        # the bowl swings wider than the fist
    return fist, way, opens


def performance(clip: int):
    root = ff7_root(clip)
    head = ff7_head(clip)

    def at(f: int):
        pose = {}
        for n in STRAIGHT:
            v = kit.keyed([(k, (p[n] + (0,) * 4)[:4]) for k, p in BODY[clip]], f)
            pose[n] = arm(*v) if n.startswith("upper") else turn(*v[:3])
        if clip == 0 and f < 48:                         # up through the fire: he looks the room over, slowly
            pose["head"] = pose["head"] @ turn(0, 26 * math.sin(f / 48 * math.tau), 0)
        fist, way, opens = _ladle(clip, f, pose)
        fig = HUMAN.fk(pose)
        upper, lower = kit.reach(fig["upper_r"][1], fist, UPPER, FORE + HAND, (-0.7, -0.6, -0.2))
        pose["world:upper_r"], pose["world:fore_r"], pose["world:hand_r"] = upper, lower, lower
        pose["world:ladle"] = kit.hang(way, opens)
        k = min(f, len(root) - 1)
        place = root[k]
        if clip == 1:                                    # his face where the camera looks for the demon's
            r, j = fig["head"]
            place = root[k] + head[k] + np.asarray(AIM, float) - (j + r @ (np.asarray(EYES) * HEAD_K))
        return pose, place
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "hips", "chest")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/soup_nazi.py", "cameo": "Soup Nazi", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/soup-nazi)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/ifrit/)")
    a = ap.parse_args()
    out = (a.out / "IFLEET.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    if a.cards:
        kit.cards(out, CARDS, "soup-nazi", "Soup Nazi (Ifrit's summon, IFLEET)", "anim00", 20, [20, 62, 90], (4,), [20],
                  more={"anim01": [14, 40]})
    if a.sheet:
        kit.preview(out, out.with_name("IFLEET-close.png"), "anim00", [20, 62, 90], yaws=(0, 35, 90, 180), size=(300, 400), close=True,
                    title="Soup Nazi (IFLEET): the sceptre, the stir")
        kit.preview(out, out.with_name("IFLEET-close1.png"), "anim01", [14, 40], yaws=(0, 35, 90, 180), size=(300, 400), close=True,
                    title="Soup Nazi (IFLEET): the taste, the refusal")
        kit.preview(out, out.with_name("IFLEET-head.png"), "anim00", [20], yaws=(0, 35, 90, 180), size=(300, 300), only=(4,),
                    title="Soup Nazi (IFLEET): the head")


if __name__ == "__main__":
    main()

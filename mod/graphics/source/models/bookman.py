"""Bookman: Odin's summon re-shot as the library cop on his book cart (T260).

    uv run python mod/graphics/source/models/bookman.py            # mod/summons/bookman/ODIN2.glb and ODIN1.glb
    uv run python mod/graphics/source/models/bookman.py --out DIR --sheet
    uv run python mod/graphics/source/models/bookman.py --cards    # and the review cards

Mikola, 2026-11-11: "the current summons are just palette swaps, they need actual models";
"the summons are great. can you go do the rest of them?".

The gag (the roster's guest, kept; docs/CAMEO_PITCHES.md): FF7's Odin is death on a
six-legged horse: he waits on a cliff against the moon, rides down and cuts every enemy in
two. The show has a man who talks about a library book twenty years overdue as if it were a
homicide. So the rider is the library cop in his charcoal raincoat, the horse is a library
book cart with a red light turning on it, and the sword is a date stamp as long as he is:
he stands on the cliff with it on his shoulder, the cart rears like the horse, and he stamps
the enemies three times where Odin's cut flashes three times. When the enemies cannot be
killed outright FF7 throws a lance instead (Gunge Lance): the lance is the effect's own and
stays; he rides in, jabs a finger at the enemy the way he does, and throws it.

References: work/art-ref/bookman (five stills from the one scene: a lean, weathered man in his
sixties, thick grey hair combed back, heavy brows, a charcoal-grey raincoat over a dark suit,
white shirt, dark tie, a finger jabbing as he talks; no full-body view) and the concept sheet
(mod/graphics/concept/CA-60-bookman.png: the cart, the stamp). Checked against both: coat,
hair and the finger are the stills'; the cart and the stamp are the sheet's.

Built by cameo_kit.py on Odin's two skeletons (ODIN2.BIN, the sword, six clips; ODIN1.BIN,
the Gunge Lance, five; 49 bones each, the same parts in a different order). Odin is a rider
whose legs are part of his saddle and a horse in two halves; the figure uses the bones for
other things than FF7 did:

* body: Cid's polygons from the base disc stood up straight, scaled to Odin's size and
  repainted: hips and chest in the raincoat, a shirt front and a tie, the coat's skirt down to
  the cart's step (he has no legs: Odin's are his saddle's), hands as skin, one finger out.
* head: Cid's face as jerry_ff7.cid_face leaves it, leaner; jerry_ff7's hair shell in grey;
  narrowed eyes, heavy brows drawn down and a hard mouth as polygons.
* the cart: a book truck of tiled walls (kit.tiles: two shelves of spines each side, iron
  ends and posts, a rail), on the bone that was the horse's forehand; its four wheels each on
  the first bone of a leg, reached from his hips by the leg's bare bone, so they turn; a red
  light on the bone that was the horse's head, turning.
* the stamp: a wooden handle, an iron yoke, a green roller of date bands, on the hand that
  held the sword; a mallet as tall as he is.
* the coat's tails: the cape's chain, three panels streaming.
* the root is placed every frame so that his face is where Odin's is: FF7's cameras are aimed
  at the rider (the close-up of Odin's face in the Gunge Lance is his scowl).

Nothing is stored from the disc but the models this writes.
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
OUT = ROOT / "mod" / "summons" / "bookman"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "odin"
SWORD, LANCE = "ODIN2.BIN", "ODIN1.BIN"
FRAMES = {SWORD: {0: 60, 1: 45, 2: 15, 3: 10, 4: 15, 5: 15}, LANCE: {0: 30, 1: 60, 2: 15, 3: 75, 4: 30}}

K = 1.9                                          # against a man of Cid's size: Odin is a giant
S = 1.2 * K                                      # Cid's polygons to that
# stored colours, sRGB (the battle engine's light lifts them)
COAT, COAT_DARK, SHIRT, TIE = (70, 70, 80), (46, 46, 56), (200, 200, 194), (30, 26, 30)
HAIR, HAIR_DARK = (150, 150, 154), (100, 100, 106)
IRON, IRON_DARK, WOOD, WOOD_DARK, GREEN, GREEN_DARK = (84, 86, 96), (50, 52, 60), (156, 114, 66), (112, 80, 44), (40, 118, 62), (24, 78, 40)
BOOKS = [(120, 44, 40), (40, 92, 56), (160, 128, 74), (52, 64, 110), (130, 100, 44), (88, 50, 90)]
PAGE, TYRE, RED, GLASS = (206, 198, 176), (24, 24, 28), (206, 30, 26), (220, 214, 200)
WHITE, IRIS, PUPIL, LASH, BROW = (204, 198, 186), (70, 84, 96), (14, 8, 6), (24, 16, 12), (40, 36, 36)
MOUTH = (72, 30, 28)

# -- the figure's measures (units; the root is the ground under the middle of the cart) -----------
PELVIS = (0.0, 1290.0, -820.0)                   # his hips from the root: he stands on the cart's step, behind its shelves
HIPS, CHEST = 148.0 * K, 172.0 * K               # the pelvis to his waist, his waist to the bottom of his neck
NECK = 30.0 * K
SHOULDER = (172.0 * K, -58.0 * K, -12.0 * K)     # the left shoulder from the bottom of the neck
UPPER, FORE, HAND = 128.0 * K, 164.0 * K, 60.0 * K
HEAD_K = 512 * 1.10 * S
TAIL_AT = (0.0, -CHEST - 10.0, -70.0 * K)        # where the coat's tails hang from: the small of his back, from the neck's foot
TAIL = 300.0                                     # one panel of the tails
# the cart (from the root): its length, half width, where its decks are
CART_Z = (-640.0, 1160.0)                        # the shelves' back and front
CART_X, DECK, SHELF, TOP = 430.0, 330.0, 780.0, 1220.0
STEP_Z = -1080.0                                 # the step he stands on runs back to here
WHEEL_R = 210.0
AXLES = {"fl": (CART_X + 40, WHEEL_R, 900.0), "fr": (-CART_X - 40, WHEEL_R, 900.0),
         "rl": (CART_X + 40, WHEEL_R, -760.0), "rr": (-CART_X - 40, WHEEL_R, -760.0)}
LIGHT_AT = (0.0, TOP + 220.0, 260.0)             # the red light, on a mast in the middle of the top
STAMP = 760.0                                    # the stamp's reach past his fist, as drawn
STAMP_K = 1.9                                    # and how much bigger than that it is: as long as he is tall above the cart

PARTS = {
    "cart": Part(None, (0, 0, 0)),
    "hips": Part("cart", PELVIS),
    "chest": Part("hips", (0, HIPS, 0)),
    "head": Part("chest", (0, CHEST, 0)),
    "upper_l": Part("chest", (SHOULDER[0], CHEST + SHOULDER[1], SHOULDER[2])),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("chest", (-SHOULDER[0], CHEST + SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
    "tail_a": Part("chest", (TAIL_AT[0], CHEST + TAIL_AT[1], TAIL_AT[2])),
    "tail_b": Part("tail_a", (0, -TAIL, 0)),
    "tail_c": Part("tail_b", (0, -TAIL, 0)),
    **{f"wheel_{k}": Part("cart", v) for k, v in AXLES.items()},
    "light": Part("cart", LIGHT_AT),
}
HUMAN = kit.Human(PARTS)

# Odin's bones by what they are here (docs/RIGS.md "Bookman on Odin"): the two creatures have the same parts in
# a different order. shoulder_*: the bare bone from the neck's foot to that shoulder; tails: the bare bone and
# the three that follow; wheels: (the leg's bare bone, its first bone); light: (bare, the bone that carries it)
BONES = {
    SWORD: {"cart": 1, "hips": 2, "chest": 3, "head": 4, "shoulder_r": 15, "arm_r": (16, 17, 18), "shoulder_l": 7, "arm_l": (8, 9, 10),
            "tails": (11, 12, 13, 14), "wheels": {"fl": (19, 20), "fr": (27, 28), "rl": (23, 24), "rr": (31, 32)}, "light": (35, 36)},
    LANCE: {"cart": 1, "hips": 2, "chest": 3, "head": 4, "shoulder_r": 5, "arm_r": (6, 7, 8), "shoulder_l": 13, "arm_l": (14, 15, 16),
            "tails": (9, 10, 11, 12), "wheels": {"fl": (19, 20), "fr": (27, 28), "rl": (23, 24), "rr": (31, 32)}, "light": (35, 36)},
}


def _len(a, b=(0, 0, 0)) -> int:
    return -round(float(np.linalg.norm(np.subtract(a, b))))


def binding(file: str) -> kit.Binding:
    b = BONES[file]
    neck = (0.0, CHEST, 0.0)                                              # the neck's foot, in the chest's frame
    sh_l, sh_r = PARTS["upper_l"].at, PARTS["upper_r"].at
    carry = {b["cart"]: ("cart", tuple(kit.unit(PELVIS))), b["hips"]: ("hips", UP), b["chest"]: ("chest", UP), b["head"]: ("head", UP)}
    aim = {b["shoulder_l"]: ("chest", sh_l), b["shoulder_r"]: ("chest", sh_r), b["tails"][0]: ("chest", PARTS["tail_a"].at),
           b["light"][0]: ("cart", LIGHT_AT)}
    lengths = {b["cart"]: _len(PELVIS), b["hips"]: -round(HIPS), b["chest"]: -round(CHEST),
               b["shoulder_l"]: _len(sh_l, neck), b["shoulder_r"]: _len(sh_r, neck), b["tails"][0]: _len(PARTS["tail_a"].at, neck),
               b["tails"][1]: -round(TAIL), b["tails"][2]: -round(TAIL), b["light"][0]: _len(LIGHT_AT, PELVIS)}
    for side in "lr":
        up, fore, hand = b["arm_" + side]
        carry |= {up: ("upper_" + side, DOWN), fore: ("fore_" + side, DOWN), hand: ("hand_" + side, DOWN)}
        lengths |= {up: -round(UPPER), fore: -round(FORE)}
    for n, bone in enumerate(b["tails"][1:]):
        carry[bone] = ("tail_" + "abc"[n], DOWN)
    for k, (bare, bone) in b["wheels"].items():
        aim[bare] = ("cart", AXLES[k])
        lengths[bare] = _len(AXLES[k], PELVIS)
        carry[bone] = ("wheel_" + k, (1.0, 0.0, 0.0))                    # along its axle: it turns about its own bone
    carry[b["light"][1]] = ("light", UP)
    return kit.Binding(carry=carry, aim=aim, lengths=lengths)


# -- the parts ---------------------------------------------------------------------------------

def cart() -> Soup:
    """The book truck, from the ground under its middle: two shelves of books each side, iron ends, posts and a
    top, a rail at the back, the step he stands on and its panel, the light's mast. Every wall is tiled (books are
    cells of the wall), so nothing lies on anything else."""
    z0, z1 = CART_Z
    x = CART_X
    mid = (0, 700, 260)
    parts = []
    n = 9                                                                 # books to a shelf
    zs = [z0, z0 + 50] + [z0 + 50 + (z1 - z0 - 100) * k / n for k in range(1, n + 1)] + [z1]
    ys = [DECK, DECK + 40, SHELF - 60, SHELF, SHELF + 40, TOP - 70, TOP]

    def side(sx: int):
        def cell(i, j):
            if i in (0, len(zs) - 2) or j in (0, 3, 6):
                return IRON if j != 3 else IRON_DARK                      # posts, decks
            if j in (2, 5):
                return (16, 14, 14) if (i + j + (sx > 0)) % 4 else PAGE   # the gap over the books (one stands taller)
            c = np.asarray(BOOKS[(i * 3 + j * 2 + (sx > 0)) % len(BOOKS)], float)
            return (c * .7, c)
        return kit.tiles(zs, ys, lambda z, y, sx=sx: (sx * x, y, z), cell, mid)
    parts += [side(1), side(-1)]
    for z in (z0, z1):                                                    # the ends: iron, a rib across each
        parts.append(kit.tiles([-x, x], [DECK, SHELF, SHELF + 40, TOP], lambda u, y, z=z: (u, y, z),
                               lambda i, j: IRON_DARK if j == 1 else (IRON_DARK, IRON), mid))
    parts.append(kit.tiles([-x, x], [z0, z1], lambda u, z: (u, TOP, z), lambda i, j: np.asarray(IRON) * 1.1, mid))
    parts.append(kit.tiles([-x, x], [STEP_Z, z1], lambda u, z: (u, DECK, z), lambda i, j: IRON_DARK, (0, 900, 0)))
    parts.append(kit.tiles([-x, x], [STEP_Z, z1], lambda u, z: (u, DECK - 50, z), lambda i, j: np.asarray(IRON_DARK) * .7, (0, 900, 0)))
    # the step's own sides and back, up to the rail: a tub he stands in
    rail = TOP - 120
    for sx in (1, -1):
        parts.append(kit.tiles([STEP_Z, z0], [DECK - 50, rail - 60, rail], lambda z, y, sx=sx: (sx * x, y, z),
                               lambda i, j: IRON if j == 1 else (IRON_DARK, IRON), (0, 700, -860)))
    parts.append(kit.tiles([-x, x], [DECK - 50, rail - 60, rail], lambda u, y: (u, y, STEP_Z), lambda i, j: IRON if j == 1 else (IRON_DARK, IRON),
                           (0, 700, -860)))
    for z in (z0, z1):
        parts.append(kit.tiles([-x, x], [DECK - 50, DECK], lambda u, y, z=z: (u, y, z), lambda i, j: IRON_DARK, mid))
    mast = kit.tube([(LIGHT_AT[0], TOP, LIGHT_AT[2]), LIGHT_AT], [26, 22], IRON_DARK, sides=5, caps=False, lit=(.2, .2))
    return Soup.join([*parts, mast])


def wheel() -> Soup:
    """A castor wheel on its axle (along X): a dark tyre, and two pale spokes across it so that its turning shows."""
    w = 70.0
    tyre = kit.tube([(-w, 0, 0), (w, 0, 0)], [WHEEL_R, WHEEL_R], TYRE, sides=8, lit=(.3, .2))
    spokes = [kit.box((-w - 6, -WHEEL_R * .82, -26), (w + 6, WHEEL_R * .82, 26), IRON, lit=(.2, .2)),
              kit.box((-w - 6, -26, -WHEEL_R * .82), (w + 6, 26, -26), IRON, lit=(.2, .2)),
              kit.box((-w - 6, -26, 26), (w + 6, 26, WHEEL_R * .82), IRON, lit=(.2, .2))]
    return Soup.join([*spokes, tyre])


def light() -> Soup:
    """The red light on the cart: a dome with one pale face, so that turning it flashes."""
    r = 110.0
    base = kit.tube([(0, 0, 0), (0, 40, 0)], [r * 1.1, r * 1.1], IRON_DARK, sides=6, lit=(.2, .2))
    ring = [(r * math.sin(math.tau * k / 4 + math.pi / 4), r * math.cos(math.tau * k / 4 + math.pi / 4)) for k in range(4)]
    tris, cols = [], []
    for k in range(4):
        (xa, za), (xb, zb) = ring[k], ring[(k + 1) % 4]
        col = GLASS if k == 0 else RED
        tris += kit.quad((xa, 40, za), (xb, 40, zb), (xb * .7, 230, zb * .7), (xa * .7, 230, za * .7))
        cols += [col, col]
        tris.append(((xa * .7, 230, za * .7), (xb * .7, 230, zb * .7), (0, 270, 0)))
        cols.append(np.asarray(col) * .9)
    return Soup.join([kit.facets(tris, cols, (0, 120, 0)), base])


def stamp() -> Soup:
    """The date stamp, from his fist along the way his hand runs (-Y): a turned wooden handle, an iron yoke, a
    green roller of date bands across it; as long as his arm."""
    handle = kit.tube([(0, 70, 0), (0, -120, 0), (0, -300, 0), (0, -STAMP + 330, 0)], [44, 40, 62, 46], [WOOD, WOOD, WOOD_DARK, WOOD], sides=6,
                      lit=(.3, .3))
    knob = kit.tube([(0, 70, 0), (0, 130, 0)], [60, 44], WOOD_DARK, sides=6, lit=(.3, .3))
    y0, y1 = -STAMP + 330, -STAMP + 150
    yoke = kit.box((-250, y1, -120), (250, y0, 120), IRON, lit=(.3, .3))
    bands = []
    for k in range(5):                                                    # the roller: five bands, light and dark green
        x0, x1 = -235 + 94 * k, -235 + 94 * (k + 1) - 8
        bands.append(kit.tube([(x0, y1 - 20, 0), (x1, y1 - 20, 0)], [150, 150], GREEN if k % 2 == 0 else GREEN_DARK, sides=8, lit=(.3, .3)))
    return Soup.join([knob, handle, yoke, *bands])


def tails() -> list[Soup]:
    """The raincoat's tails in three panels, each from its own joint, hanging; charcoal outside, darker within."""
    out = []
    for i, (w0, w1) in enumerate(((150, 190), (190, 230), (230, 260))):
        tris = kit.quad((-w0, 0, 0), (w0, 0, 0), (w1, -TAIL, 0), (-w1, -TAIL, 0))
        shade = 1 - .08 * i
        out.append(Soup.join([kit.facets(tris, np.asarray(COAT) * shade, (0, -TAIL / 2, 200)),
                              kit.facets(tris, np.asarray(COAT_DARK) * shade, (0, -TAIL / 2, -200))]))
    return out


def body(cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(S * 1.04, S, S * 1.08).paint(COAT, keep=.5)
    w, dz = 80 * K, 64 * K
    skirt = kit.tube([(0, 30 * K, 0), (0, -150 * K, 0), (0, -(PELVIS[1] - DECK) + 30, 10 * K)],
                     [(w, dz), (w * 1.12, dz * 1.16), (w * 1.3, dz * 1.34)], [COAT, COAT, COAT_DARK], sides=8, caps=False, lit=(.3, .3))
    belt = kit.tube([(0, HIPS - 20, 0), (0, HIPS - 70, 0)], [(w * 1.02, dz * 1.04)] * 2, COAT_DARK, sides=8, caps=False, lit=(.2, .2))
    out["hips"] = Soup.join([belt, skirt, hips])
    chest = cid.part(2, UP).scaled(S * .98, S, S * 1.02).paint(COAT, keep=.4, hi=1.2).moved((0, 80 * S - HIPS, 0))
    front = float(chest.pos[..., 2].max())
    top = CHEST
    shirt = kit.facets([((-52, top - 6, front * .78 + 6), (52, top - 6, front * .78 + 6), (0, top - 150, front + 6))], SHIRT, (0, top - 60, 0), lit=(.2, .2))
    tie = kit.facets(kit.quad((-13, top - 22, front * .8 + 12), (13, top - 22, front * .8 + 12), (17, top - 130, front + 12), (-17, top - 130, front + 12)),
                     TIE, (0, top - 80, 0), lit=(.1, .1))
    collar = kit.tube([(-120, top - 30, 40), (-70, top + 20, -70), (70, top + 20, -70), (120, top - 30, 40)], [(30, 14)] * 4, COAT_DARK, sides=5,
                      caps=False, lit=(.4, .3))
    out["chest"] = Soup.join([tie, shirt, collar, chest])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    out["upper_l"] = ua.scaled(S * 1.04, UPPER / cid.length(7), S * 1.04).paint(COAT, keep=.4, hi=1.2)
    out["fore_l"] = fa.scaled(S * .98, FORE / cid.length(8), S * .98).paint(COAT, keep=.4, hi=1.2)
    hand = hand.scaled(S * 1.0).paint(skin, keep=.55)
    tip, x = float(hand.pos[..., 1].min()), float(hand.pos[..., 0].mean())
    finger = kit.tube([(x + 6, tip + 40, 20), (x + 6, tip - 90, 20)], [20, 14], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))
    out["hand_l"] = Soup.join([hand, finger])
    out["upper_r"], out["fore_r"] = out["upper_l"].mirrored(), out["fore_l"].mirrored()
    out["hand_r"] = hand.mirrored()
    return out


def head() -> tuple[Soup, np.ndarray]:
    """Cid's face made lean, grey hair combed back, narrowed eyes under heavy brows drawn down, a hard mouth."""
    import jerry_ff7 as jf
    face = kit.Face(jaw=.08, nose=(.006, .004), strap=HAIR_DARK, tone=(1.12, 1.08, 1.04))
    base = face.base
    hair = [kit.from_fp(s).paint(HAIR, keep=.5) for s in (jf.forehead(base), jf.sideburns(HAIR_DARK), jf.hair())]
    hair[0] = kit.from_fp(jf.forehead(base))                              # the forehead is skin, not hair

    def eye(side: int) -> Soup:
        white = face.shape([(15, 30), (21, 26.5), (29, 25.5), (40, 26.5), (47, 30), (40, 34), (29, 35), (21, 34)], WHITE, .0050, side)
        iris = face.shape([(25, 26), (30, 25.5), (35, 26.5), (36, 30), (33, 34), (27, 34.5), (24, 31)], IRIS, .0068, side)
        pupil = face.shape([(28, 27.5), (31.5, 27.5), (32.5, 30.5), (29.5, 32.5), (27, 30.5)], PUPIL, .0082, side)
        lid = face.stroke([(13, 30.5), (20, 26.5), (29, 25), (40, 26), (49, 30)], [1.8, 2.8, 3.2, 2.8, 1.6], LASH, .0086, side)
        bag = face.stroke([(17, 38), (28, 40.5), (40, 39.5), (47, 36.5)], 1.3, np.asarray(base) * .7, .0060, side)
        brow = face.stroke([(7, 22), (18, 19), (31, 18.5), (44, 21), (54, 27)], [3.6, 5.2, 6.0, 5.6, 4.2], BROW, .0092, side)   # down at the nose
        return Soup.join([brow, lid, pupil, iris, white, bag])

    mouth = Soup.join([
        face.stroke([(12, 27), (20, 24), (32, 23), (44, 24), (52, 27)], 2.4, MOUTH, .0060, cell="mouth"),                 # corners down
        face.stroke([(9, 20), (12, 29)], 1.2, np.asarray(base) * .66, .0060, cell="mouth"),                               # the lines beside it
        face.stroke([(55, 20), (52, 29)], 1.2, np.asarray(base) * .66, .0060, cell="mouth"),
        face.stroke([(26, 31), (38, 31)], 1.3, np.asarray(base) * .62, .0060, cell="mouth"),
    ])
    # what lies on the face goes first (within one depth step the engine draws the polygon stored last first)
    parts = [face.both(eye), mouth, face.skin, face.patch(), *hair]
    at = np.asarray(jf.HEAD_AT, float) * 512 * S + [0, NECK, 0]
    return Soup.join(parts).scaled(HEAD_K).moved(at), base


def parts(file: str) -> tuple[dict[str, Soup], dict]:
    """The sword's creature has the stamp in his right hand. The Gunge Lance's has that hand empty (FF7's lance is
    drawn at it: the effect's own, it follows the hand's bone) and the stamp lying along the top of the cart."""
    cid = kit.Source.party("CID")
    whole, base = head()
    out = body(cid, np.clip(np.asarray(base) * 1.02, 0, 255))
    out["head"] = whole
    out["cart"] = cart()
    big = stamp().scaled(STAMP_K)
    if file == SWORD:
        out["hand_r"] = Soup.join([out["hand_r"], big.moved((0, -HAND * .5, 0))])
    else:                                                                  # laid down: its handle forward along the top, by the mast
        out["cart"] = Soup.join([out["cart"], big.turned(kit.rx(-90)).turned(kit.rz(0)).moved((-210, TOP + 160, CART_Z[0] + 120))])
    for k in AXLES:
        out["wheel_" + k] = wheel()
    out["light"] = light()
    out["tail_a"], out["tail_b"], out["tail_c"] = tails()
    return out, {"ff7_source": "CID", "scale": round(S, 2), "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

def ff7_head(file: str, clip: int) -> list[np.ndarray]:
    """Where Odin's head is in each frame of FF7's clip (the figure's frame, the model's own space)."""
    model, _ = kit.creature(file)
    bone = BONES[file]["head"]
    v = np.asarray(model.skeleton.bones[bone].mesh.vertices, float)
    out = []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[bone]
        out.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3]))
    return out


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# key poses: part -> (pitch, yaw, roll[, twist]) degrees; the left arm is at +X, the stamp is in the right hand.
# the stamp on his shoulder, the left hand on the rail
STAND = {"cart": (0, 0, 0), "hips": (0, 0, 0), "chest": (-3, 0, 0), "head": (0, 0, 0),
         "upper_r": (24, 0, -16, 0), "fore_r": (-128, 0, 0), "hand_r": (0, 0, 0),
         "upper_l": (-28, 0, 12, 0), "fore_l": (-46, 0, 0), "hand_l": (0, 0, 0)}
# the stamp held up over his head
RAISED = {**STAND, "chest": (-8, 0, 0), "head": (-6, 0, 0), "upper_r": (-12, 0, -162, 0), "fore_r": (-8, 0, 0)}
# the cart rears like the horse: he leans into it
REAR = {**RAISED, "cart": (-34, 0, 0), "hips": (16, 0, 0), "chest": (8, 0, 0), "head": (8, 0, 0)}
# riding down on them: bent forward, the finger out ahead, the stamp cocked behind his shoulder
CHARGE = {"cart": (3, 0, 0), "hips": (10, 0, 0), "chest": (16, 0, 0), "head": (-16, 0, 0),
          "upper_r": (30, 0, -40, 0), "fore_r": (-100, 0, 0), "hand_r": (0, 0, 0),
          "upper_l": (-98, 0, 6, 0), "fore_l": (-4, 0, 0), "hand_l": (0, 0, 0)}
HIGH = {**CHARGE, "chest": (2, 0, 0), "head": (-4, 0, 0), "upper_r": (-16, 0, -158, 0), "fore_r": (-10, 0, 0)}
# the stamp comes down in front of him
STRIKE = {**CHARGE, "hips": (14, 0, 0), "chest": (26, -18, 0), "head": (-20, 12, 0), "upper_r": (-74, 0, -52, 0), "fore_r": (-6, 0, 0),
          "upper_l": (-40, 0, 30, 0), "fore_l": (-60, 0, 0)}
# the finger at the enemy, jabbing (the stills): two poses the jab goes between
POINT = {**STAND, "chest": (6, 10, 0), "head": (-2, 6, 0), "upper_l": (-84, -8, 6, 0), "fore_l": (-4, 0, 0)}
COCKED = {**STAND, "chest": (0, 6, 0), "head": (0, 4, 0), "upper_l": (-50, 0, 20, 0), "fore_l": (-96, 0, 0)}
# the lance thrown: the arm that held it back, then through
BACK = {**STAND, "cart": (-26, 0, 0), "hips": (10, 0, 0), "chest": (-14, -26, 0), "head": (6, 20, 0),
        "upper_r": (40, 0, -96, 0), "fore_r": (-70, 0, 0), "upper_l": (-80, 0, 10, 0), "fore_l": (-6, 0, 0)}
THROWN = {**STAND, "hips": (12, 0, 0), "chest": (26, 22, 0), "head": (-20, -14, 0),
          "upper_r": (-84, 12, -10, 0), "fore_r": (-6, 0, 0), "upper_l": (20, 0, 24, 0), "fore_l": (-30, 0, 0)}
WATCH = {**STAND, "chest": (-10, 0, 0), "head": (-22, 0, 0), "upper_r": (-10, 0, -14, 0), "fore_r": (-20, 0, 0)}

KEYS = {
    SWORD: {0: [(0, STAND), (22, STAND), (44, RAISED), (59, RAISED)],
            1: [(0, RAISED), (4, RAISED), (16, REAR), (26, REAR), (35, HIGH), (44, CHARGE)],
            2: [(0, CHARGE), (14, CHARGE)],
            3: [(0, CHARGE), (9, HIGH)],
            4: [(0, HIGH), (3, HIGH), (6, STRIKE), (9, STRIKE), (14, HIGH)],
            5: [(0, STAND), (14, STAND)]},
    LANCE: {0: [(0, CHARGE), (18, CHARGE), (29, STAND)],
            1: [(0, STAND), (8, COCKED), (12, POINT), (20, POINT), (24, COCKED), (28, POINT), (36, POINT), (40, COCKED), (44, POINT),
                (52, POINT), (59, STAND)],
            2: [(0, STAND), (14, STAND)],
            3: [(0, STAND), (8, STAND), (20, BACK), (27, BACK), (32, THROWN), (42, THROWN), (54, WATCH), (74, WATCH)],
            4: [(0, WATCH), (29, WATCH)]},
}
# how fast the wheels turn (degrees a frame) and how the tails fly (0 hanging, 1 straight out behind) in each clip
ROLLING = {SWORD: {0: (0, .35), 1: (14, .5), 2: (64, 1.0), 3: (64, 1.0), 4: (64, .9), 5: (40, .8)},
           LANCE: {0: (48, .9), 1: (0, .3), 2: (0, .3), 3: (0, .45), 4: (0, .3)}}
# how far the cart stands turned from the way Odin's horse faces (degrees, keyed by frame): on the cliff and when it
# rears FF7's cameras look at the horse from the front, where a cart is only its end; turned, they see its shelves,
# and he twists at the waist to face where Odin faced
TURNED = {SWORD: {0: [(0, 62), (59, 62)], 1: [(0, 62), (24, 62), (37, 0)]}}
FACE = np.array([0.0, .09, .15]) * HEAD_K + [0, NECK, 0]                   # the middle of his face from the head's joint


def performance(file: str, clip: int):
    head = ff7_head(file, clip)
    frames = FRAMES[file][clip]
    spin, fly = ROLLING[file][clip]
    names = list(STAND)

    def at(f: int):
        pose = {}
        for n in names:
            v = kit.keyed([(k, (p[n] + (0,) * 4)[:4]) for k, p in KEYS[file][clip]], f)
            pose[n] = arm(*v) if n.startswith("upper") else turn(*v[:3])
        yaw = float(kit.keyed(TURNED.get(file, {}).get(clip, [(0, 0.0)]), f))
        if yaw:
            pose["cart"] = turn(0, yaw, 0) @ pose["cart"]
            pose["hips"] = turn(0, -.75 * yaw, 0) @ pose["hips"]
        t = f / frames
        beat = math.tau * (2 * t if frames >= 30 else t)                   # whole beats to a clip, so a looped clip meets itself
        if spin:                                                           # rolling: it rattles
            pose["cart"] = pose["cart"] @ turn(1.2 * math.sin(2 * beat), 0, 1.6 * math.sin(beat))
        elif file == SWORD and clip == 0:                                  # far off on the cliff: he looks the place over
            pose["head"] = pose["head"] @ turn(0, 26 * math.sin(math.tau * t), 0)
        for k in AXLES:
            pose["wheel_" + k] = kit.rx(spin * f)
        pose["light"] = kit.ry(48.0 * f)
        pose["tail_a"] = turn(18 + 52 * fly + 7 * math.sin(beat), 0, 4 * math.sin(beat + 1))
        pose["tail_b"] = turn(8 + 14 * fly + 10 * math.sin(beat - 1.0), 0, 0)
        pose["tail_c"] = turn(6 + 8 * fly + 12 * math.sin(beat - 2.0), 0, 0)
        fig = HUMAN.fk(pose)
        r, j = fig["head"]
        k = min(f, len(head) - 1)
        return pose, head[k] - (j + r @ FACE)                              # his face where Odin's is
    return at


def build(file: str, out: Path) -> dict:
    meshes, report = parts(file)
    out.parent.mkdir(parents=True, exist_ok=True)
    kit.shade_clothing(meshes, "hips", "chest")
    return kit.build(file, HUMAN, binding(file), meshes, {c: (performance(file, c), n) for c, n in FRAMES[file].items()}, out,
                     {"recipe": "mod/graphics/source/models/bookman.py", "cameo": "Bookman", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the results (default: mod/summons/bookman)")
    ap.add_argument("--only", choices=["sword", "lance"], help="one of the two creatures")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to them")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/odin/)")
    a = ap.parse_args()
    folder = a.out or OUT
    for file in (SWORD, LANCE):
        if a.only and (a.only == "sword") != (file == SWORD):
            continue
        out = folder / (file.split(".")[0] + ".glb")
        rep = build(file, out)
        chk = kit.check(file, out)
        print(file, "triangles", rep["triangles"], "bytes", rep["bytes"], "of", rep["slot"], "miss",
              {c: v.get("worst_miss") for c, v in rep["clips"].items() if v.get("worst_miss")}, "imports", chk["imported_clips"],
              "problems", chk["problems"], "budget", chk["budget"][:1], "warnings", chk["warnings"][:2])
        if a.sheet:
            clips = {SWORD: [("anim00", [50]), ("anim01", [20]), ("anim02", [5]), ("anim04", [3, 8])],
                     LANCE: [("anim01", [12, 24]), ("anim03", [24, 34])]}[file]
            for name, fr in clips:
                kit.preview(out, out.with_name(f"{out.stem}-{name}.png"), name, fr, yaws=(0, 40, 90, 180, 270), size=(300, 320),
                            title=f"Bookman ({file}) {name}")
    if a.cards and not a.only:                                             # at most 1600 px each
        sword, lance = folder / "ODIN2.glb", folder / "ODIN1.glb"
        title = "Bookman (Odin's summon)"
        kit.preview(sword, CARDS / "bookman-turnaround.png", "anim00", [50], yaws=(0, 45, 90, 135, 180, 225, 270, 315), size=(196, 300),
                    title=f"{title}: all round, the stamp up (ODIN2 anim00 frame 50)")
        kit.preview(sword, CARDS / "bookman-sword.png", "anim01", [20], yaws=(0, 40, 90, 180), size=(300, 300),
                    title=f"{title}: the cart rears (ODIN2 anim01)")
        kit.preview(sword, CARDS / "bookman-stamp.png", "anim04", [2, 5, 8, 12], yaws=(0, 40, 90, 180), size=(300, 280),
                    title=f"{title}: the stamp comes down, three times (ODIN2 anim04, looped)")
        kit.preview(lance, CARDS / "bookman-lance.png", "anim03", [10, 24, 34, 60], yaws=(0, 40, 90, 180), size=(300, 280),
                    title=f"{title}: the Gunge Lance thrown (ODIN1 anim03; the lance is the effect's)")
        kit.preview(sword, CARDS / "bookman-head.png", "anim00", [10], yaws=(0, 35, 90, 180), size=(300, 300), only=(BONES[SWORD]["head"],),
                    title=f"{title}: the head")


if __name__ == "__main__":
    main()

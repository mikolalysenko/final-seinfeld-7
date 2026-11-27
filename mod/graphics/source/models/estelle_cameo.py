"""Estelle on the three Bahamuts: one woman in three escalating appearances (T251 and after).

    uv run python mod/graphics/source/models/estelle_cameo.py bahamut            # mod/summons/estelle/VAHAMUT.glb
    uv run python mod/graphics/source/models/estelle_cameo.py neo-bahamut        # mod/summons/neo-estelle/VAHAMUT2.glb
    uv run python mod/graphics/source/models/estelle_cameo.py bahamut-zero       # mod/summons/estelle-zero/VAHAMUT0.glb
    uv run python mod/graphics/source/models/estelle_cameo.py bahamut --out DIR --sheet
    uv run python mod/graphics/source/models/estelle_cameo.py bahamut --cards    # and the review cards

Mikola, 2026-11-11, on the first three re-shot cameos: "the summons are great. can you go do
the rest of them?"; and before them: "the current summons are just palette swaps, they need
actual models", "for each of them we will need a custom animation and model", "the redone
cameos need to be really funny".

The gag (docs/CAMEO_PITCHES.md): FF7's dragon king unfurls in the sky and breathes the Mega
Flare. The show's loudest thing is George's mother. Where the dragon unfurls a short round
woman with a copper bouffant, a mauve cardigan and a handbag on her arm hangs in the sky with
her fists on her hips, looking down at you, one foot tapping; and FF7's side close-up of the
dragon's head charging its flare is her profile, the mouth opening far too wide: the flare is
the yell. Each Bahamut is her again, bigger and less dressed for it (`LOOKS`): on Neo Bahamut
(T258) she has got out of bed: curlers in the bouffant, a quilted pink housecoat to her
ankles, slippers, a wooden spoon in her fist. On Bahamut ZERO (T259), in orbit, she is on the
kitchen telephone: the housecoat and curlers again, cold cream on her face, the receiver at
her ear and its cord trailing down towards the planet; she talks (the two mouths swap every
other frame), and FF7's close shot of the dragon charging is her shouting down the line.

References: the show stills in $FS7_WORK/art-ref/estelle (NAS, never in git). What they say: a
short, plump older woman; a teased, curly copper-red bouffant; a round face, thin arched
brows, red lipstick, gold earrings; purple cardigans over patterned blouses (teal, purple).
The stills have no full-body standing view: the skirt, stockings and shoes are this recipe's.

Built by cameo_kit.py on the dragon's skeleton, from FF7's own polygons:

* body: Cid's polygons from the base disc stood up straight, widened, shortened in the leg
  and repainted: hips and chest as one torso in the cardigan, sleeves, hands as skin, shins in
  stockings, his feet as low shoes. The blouse's V, the necklace, the skirt (a tube with a
  floor, on a bone of its own so the torso bends without it), the handbag (hanging from her
  left forearm, on its own bone, so it swings) and the bouffant (a lumpy shell of copper
  facets) are facets.
* head: Cid's face as jerry_ff7.cid_face leaves it, rounder at the jaw, larger than life (a
  caricature's head: it is what FF7's close-up is on); polygon eyes with thin arched brows;
  two mouths, one shown at a time: pursed red lips, and the yell, which is not flat: a
  ring of lips standing out from the face like the bell of a horn, so it reads in profile.
* skeleton: the dragon's tree and bone count, lengths within the importer's limits. The
  torso is the dragon's body bone, the head its head bone at the end of its (now short,
  straight) neck; its arms and legs are hers; its wing roots reach the two mouths; its tail
  carries the skirt and, past it, the handbag. The dragon's jaw bone is bare and aimed at her
  lips (the effect lights the flare from the head: docs/SUMMONS.md).
* clips: FF7's frame counts. Her face is kept where the dragon's head is when FF7's camera
  is close on it.
* a look's skeleton may have fewer bones to give her than Bahamut's: a part its binding does
  not carry is welded to the part it hangs from (`weld`: Neo Bahamut's arms are two bones, so
  her hands are part of her forearms; the wooden spoon is part of the hand).

Nothing is stored from the disc but the model this writes.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
from cameo_kit import BACK, DOWN, FWD, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT

# stored colours, sRGB (the battle engine's light lifts them)
CARDIGAN, CARDIGAN_DARK, BLOUSE, SKIRT, SKIRT_DARK = (128, 70, 132), (92, 46, 100), (36, 122, 128), (86, 44, 92), (52, 26, 58)
STOCKING, SHOE, GOLD = (176, 132, 104), (40, 26, 30), (214, 168, 42)
HAIR, HAIR_DARK, HAIR_LIGHT = (196, 88, 30), (150, 58, 18), (226, 122, 46)
BAG, BAG_DARK, CLASP = (150, 104, 56), (104, 68, 34), (214, 180, 70)
WHITE, IRIS, PUPIL, LASH, BROW, SHADOW = (214, 208, 198), (62, 84, 60), (14, 8, 6), (24, 12, 8), (104, 44, 16), (120, 108, 150)
LIPSTICK, MOUTH, TONGUE, TEETH = (190, 30, 34), (48, 8, 12), (160, 60, 62), (214, 208, 192)
HOUSECOAT, HOUSECOAT_DARK, QUILT, CURLER, SLIPPER, SPOON = (206, 120, 150), (160, 82, 112), (228, 158, 180), (236, 150, 190), (214, 110, 150), (176, 128, 70)
PHONE, PHONE_DARK, CORD = (218, 172, 48), (160, 120, 30), (218, 172, 48)       # a kitchen telephone in harvest gold


@dataclass
class Look:
    """One appearance: which creature, how big, what she wears and holds."""
    key: str                              # the summon's key (mod/graphics/wip/summon/<key>/)
    cameo: str
    file: str                             # the creature's overlay in MAGIC/
    folder: str                           # mod/summons/<folder>/
    s: float                              # Cid's polygons to her size
    head: float = 1.5                     # her head against her body's scale: a caricature's
    costume: str = "cardigan"             # "cardigan" (street clothes, handbag), "housecoat" (curlers, slippers, a wooden spoon), "phone"
    frames: dict[int, int] = field(default_factory=dict)
    drop: float = 0.0                     # how far under her pelvis the skirt's bone starts (a creature whose tail has a bare first bone)
    sink: float = 0.0                     # how far down her neck the head's bone starts, in the face's metres: Bahamut ZERO's close
                                          # camera and its charge follow that bone, and the charge gathers this far above it

    @property
    def out(self) -> Path:
        return ROOT / "mod" / "summons" / self.folder / (self.file.split(".")[0] + ".glb")

    @property
    def cards(self) -> Path:
        return ROOT / "mod" / "graphics" / "wip" / "summon" / self.key


LOOKS = {
    "bahamut": Look("bahamut", "Estelle", "VAHAMUT.BIN", "estelle", 3.0, frames={0: 25, 1: 175}),
    "neo-bahamut": Look("neo-bahamut", "Neo Estelle", "VAHAMUT2.BIN", "neo-estelle", 3.5, costume="housecoat",
                        frames={0: 120, 1: 60, 2: 75}, drop=200.0),
    "bahamut-zero": Look("bahamut-zero", "Estelle ZERO", "VAHAMUT0.BIN", "estelle-zero", 4.2, costume="phone",
                         frames={0: 50, 1: 260}, drop=120.0, sink=0.10),
}


class Figure:
    """Her measures at a look's size (units; the pelvis is the root) and the tree of her parts."""

    def __init__(self, look: Look):
        s = self.s = look.s
        self.look = look
        self.thigh, self.shin, self.ankle = 126.0 * s, 140.0 * s, 50.0 * s      # short in the leg
        self.torso = 267.0 * s                                # pelvis to the bottom of the neck
        self.neck = 100.0 * s                                 # ... to where the head turns (the dragon's neck bones, at their shortest)
        self.rise = 180.0 * s                                 # how far up the torso its bone ends: where the dragon's limbs start
        self.shoulder = (165.0 * s, 214.0 * s, -10.0 * s)
        self.hip = (62.0 * s, 0.0, 0.0)
        self.upper, self.fore, self.hand = 104.0 * s, 128.0 * s, 52.0 * s
        self.head_k = 512 * 1.10 * s * look.head
        self.sink = look.sink * self.head_k                                  # the head's joint is this far below where her head sits
        self.pivot = (0.0, 0.055 * self.head_k + self.sink, 0.06 * self.head_k)          # inside the skull behind the mouth
        self.lips = (0.0, 0.032 * self.head_k + self.sink, 0.158 * self.head_k)          # from the head's joint
        self.eyes = (0.0, 0.09 * self.head_k + self.sink, 0.15 * self.head_k)
        self.skirt = (166.0 if look.costume == "cardigan" else 284.0) * s       # the skirt's length below the pelvis (the housecoat: to her ankles)
        self.drop = look.drop
        self.crook = (0.0, -0.45 * self.fore, 0.0)             # where the handbag's strap sits on her left forearm
        self.grip = (0.0, -self.hand * .7, 0.0)                # what her right fist holds
        self.cord_at = (0.0, 0.0, 0.0)                         # where the telephone cord leaves the receiver, from the grip (set below)
        self.cord = 1100.0                                    # the cord's first length; the rest hangs from its end
        mr = (-self.shoulder[0], self.shoulder[1], self.shoulder[2])
        if look.costume == "phone":                           # the mouthpiece's end
            r, shift = _handset(self)
            self.cord_at = tuple(float(v) for v in r @ np.array([0.0, HANDSET * s, 0.0]) + shift)
        self.human = kit.Human({
            "pelvis": Part(None, (0, 0, 0)),
            "skirt": Part("pelvis", (0, -self.drop, 0)),
            "torso": Part("pelvis", (0, 0, 0)),
            "head": Part("torso", (0, self.torso + self.neck - self.sink, 0)),
            "mouth_shut": Part("head", self.pivot),
            "mouth_yell": Part("head", self.pivot),
            "upper_l": Part("torso", self.shoulder),
            "fore_l": Part("upper_l", (0, -self.upper, 0)),
            "hand_l": Part("fore_l", (0, -self.fore, 0)),
            "upper_r": Part("torso", mr),
            "fore_r": Part("upper_r", (0, -self.upper, 0)),
            "hand_r": Part("fore_r", (0, -self.fore, 0)),
            "prop": Part("hand_r", self.grip),
            "cord_a": Part("prop", self.cord_at),
            "cord_b": Part("cord_a", (0, -self.cord, 0)),
            "bag": Part("fore_l", self.crook),
            "leg_l": Part("pelvis", (0, 0, 0)),                # no polygons of their own: a creature with one bone to a leg carries
            "leg_r": Part("pelvis", (0, 0, 0)),                # the whole leg on these (`weld`)
            "thigh_l": Part("leg_l", self.hip),
            "shin_l": Part("thigh_l", (0, -self.thigh, 0)),
            "foot_l": Part("shin_l", (0, -self.shin, 0)),
            "thigh_r": Part("leg_r", (-self.hip[0], 0, 0)),
            "shin_r": Part("thigh_r", (0, -self.thigh, 0)),
            "foot_r": Part("shin_r", (0, -self.shin, 0)),
        })

    @property
    def height(self) -> float:
        return self.thigh + self.shin + self.ankle


def _len(v: float) -> int:
    return -int(round(v))


def bind_bahamut(fig: Figure) -> kit.Binding:
    """Bahamut's 48 bones (docs/RIGS.md "Estelle on Bahamut"): 1 the body; 14-16 the neck, 17 the head, 18 the jaw;
    2-6 and 19-23 the arms; 7-13 and 24-30 the wings; 31-35 and 36-40 the legs; 41-47 the tail."""
    sh, mr = fig.shoulder, (-fig.shoulder[0], fig.shoulder[1], fig.shoulder[2])
    top = fig.torso + fig.neck - fig.rise                      # the end of the body's bone to the head's joint: three neck bones
    pv = float(np.linalg.norm(fig.pivot))
    return kit.Binding(
        carry={
            1: ("torso", UP), 17: ("head", kit.unit(fig.pivot)), 9: ("mouth_shut", UP), 26: ("mouth_yell", UP),
            4: ("upper_l", DOWN), 5: ("fore_l", DOWN), 6: ("hand_l", DOWN),
            21: ("upper_r", DOWN), 22: ("fore_r", DOWN), 23: ("hand_r", DOWN),
            32: ("thigh_l", DOWN), 33: ("shin_l", DOWN), 34: ("foot_l", DOWN),
            37: ("thigh_r", DOWN), 38: ("shin_r", DOWN), 39: ("foot_r", DOWN),
            41: ("skirt", DOWN), 44: ("bag", DOWN),
        },
        aim={18: ("head", fig.lips),                               # the dragon's jaw: bare, to her lips
             31: ("pelvis", fig.hip), 36: ("pelvis", (-fig.hip[0], 0, 0))},
        ik=[((2,), (3,), "torso", sh, (0, 0, -1)), ((19,), (20,), "torso", mr, (0, 0, -1)),
            ((7,), (8,), "head", fig.pivot, (0, 0, -1)), ((24,), (25,), "head", fig.pivot, (0, 0, -1)),
            ((42,), (43,), "fore_l", fig.crook, (0, 0, -1))],
        lengths={1: _len(fig.rise), 14: _len(top - 160), 15: -84, 16: -76, 17: _len(pv),
                 18: _len(float(np.linalg.norm(np.subtract(fig.lips, fig.pivot)))),
                 2: -420, 3: -300, 19: -420, 20: -300, 7: -400, 8: -400, 24: -400, 25: -400,
                 4: _len(fig.upper), 5: _len(fig.fore), 21: _len(fig.upper), 22: _len(fig.fore),
                 31: _len(fig.hip[0]), 36: _len(fig.hip[0]), 32: _len(fig.thigh), 33: _len(fig.shin), 37: _len(fig.thigh), 38: _len(fig.shin),
                 41: _len(fig.skirt), 42: -1100, 43: -1100},
    )


def bind_neo(fig: Figure) -> kit.Binding:
    """Neo Bahamut's 49 bones (docs/RIGS.md "Neo Estelle on Neo Bahamut"): 1 the body; 20-27 the neck, 28 the head, 29
    the jaw, 30-35 the crest; 4-6 and 7-9 the arms (two bones each: her hands are part of her forearms); the wing
    plates, spars and blades (2-3, 10-19) carry nothing; 36-40 the tail; 41-44 and 45-48 the legs."""
    sh, mr = fig.shoulder, (-fig.shoulder[0], fig.shoulder[1], fig.shoulder[2])
    reach = float(np.linalg.norm(np.subtract(sh, (0, fig.rise, 0))))
    pv = float(np.linalg.norm(fig.pivot))
    return kit.Binding(
        carry={
            1: ("torso", UP), 28: ("head", kit.unit(fig.pivot)), 30: ("mouth_shut", UP), 31: ("mouth_yell", UP),
            5: ("upper_l", DOWN), 6: ("fore_l", DOWN), 8: ("upper_r", DOWN), 9: ("fore_r", DOWN),
            42: ("thigh_l", DOWN), 43: ("shin_l", DOWN), 44: ("foot_l", DOWN),
            46: ("thigh_r", DOWN), 47: ("shin_r", DOWN), 48: ("foot_r", DOWN),
            37: ("skirt", DOWN),
        },
        aim={29: ("head", fig.lips),                               # the dragon's jaw: bare, to her lips
             4: ("torso", sh), 7: ("torso", mr),
             41: ("pelvis", fig.hip), 45: ("pelvis", (-fig.hip[0], 0, 0)),
             36: ("skirt", (0, 0, 0))},
        # the dragon's long neck, bare, folded up inside her from the top of the body's bone to where her head turns
        ik=[((20,), (21, 22, 23, 24, 25, 26, 27), "head", (0, 0, 0), (0, 0, -1))],
        lengths={1: _len(fig.rise), 20: -300, 21: -93, 22: -88, 23: -82, 24: -73, 25: -66, 26: -60, 27: -58,
                 28: _len(pv), 29: _len(float(np.linalg.norm(np.subtract(fig.lips, fig.pivot)))),
                 4: _len(reach), 7: _len(reach), 5: _len(fig.upper), 6: _len(fig.fore), 8: _len(fig.upper), 9: _len(fig.fore),
                 41: _len(fig.hip[0]), 45: _len(fig.hip[0]), 42: _len(fig.thigh), 43: _len(fig.shin), 46: _len(fig.thigh), 47: _len(fig.shin),
                 36: _len(fig.drop)},
    )


def bind_zero(fig: Figure) -> kit.Binding:
    """Bahamut ZERO's 49 bones (docs/RIGS.md "Estelle ZERO on Bahamut ZERO"): 1 the body; 2-5 the neck, 6 the head, 7 the
    jaw; 8-11 and 12-15 the horns; 16 and 29 its small arms (one bone each: unused); six wings of four bones (17-28,
    30-41): the first pair are her arms, a right one her telephone cord; the horns' third bones carry her two mouths; 42-46 the tail; 47 and 48 the legs, one bone
    each (her whole leg is welded to it)."""
    sh, mr = fig.shoulder, (-fig.shoulder[0], fig.shoulder[1], fig.shoulder[2])
    reach = float(np.linalg.norm(np.subtract(sh, (0, fig.rise, 0))))
    top = fig.torso + fig.neck - fig.sink - fig.rise
    pv = float(np.linalg.norm(fig.pivot))
    return kit.Binding(
        carry={
            1: ("torso", UP), 6: ("head", kit.unit(fig.pivot)), 10: ("mouth_shut", UP), 14: ("mouth_yell", UP),
            18: ("upper_l", DOWN), 19: ("fore_l", DOWN), 31: ("upper_r", DOWN), 32: ("fore_r", DOWN),
            47: ("leg_l", DOWN), 48: ("leg_r", DOWN), 43: ("skirt", DOWN),
            36: ("cord_a", DOWN), 37: ("cord_b", DOWN),
        },
        aim={7: ("head", fig.lips),                                # the dragon's jaw: bare, to her lips
             17: ("torso", sh), 30: ("torso", mr),
             42: ("skirt", (0, 0, 0))},
        ik=[((34,), (35,), "cord_a", (0, 0, 0), (0, 0, -1)),         # bare, from her chest to the receiver: the cord starts there
            ((8,), (9,), "head", fig.pivot, (0, 0, -1)), ((12,), (13,), "head", fig.pivot, (0, 0, -1))],      # the horns: bare, to where her mouths turn
        lengths={1: _len(fig.rise), 2: _len(top - 223), 3: -85, 4: -78, 5: -60, 6: _len(pv),
                 7: _len(float(np.linalg.norm(np.subtract(fig.lips, fig.pivot)))), 8: -300, 9: -400, 12: -300, 13: -400,
                 17: _len(reach), 30: _len(reach), 18: _len(fig.upper), 31: _len(fig.upper), 19: -663, 32: -663,
                 34: -1100, 35: -1100, 36: _len(fig.cord), 42: _len(fig.drop)},
    )


# -- the parts ---------------------------------------------------------------------------------

def _rng(seed: int):
    return np.random.default_rng(seed)


def bouffant(curlers: bool = False) -> Soup:
    """A teased bouffant of curls: a lumpy shell round the top, sides and back of her head (the face's frame,
    metres). The face comes out of its lower front. `curlers`: rows of pink rollers on it."""
    c, r = np.array([0.0, 0.218, 0.000]), np.array([0.170, 0.132, 0.158])
    n, rings = 10, 6
    rnd = _rng(7)
    pts = [[c + [0, r[1], 0]]]
    for i in range(1, rings):
        a = math.pi * i / rings
        ring = []
        for k in range(n):
            b = math.tau * (k + .5 * (i % 2)) / n
            bump = 1 + .11 * rnd.uniform(-1, 1)
            ring.append(c + r * bump * np.array([math.sin(a) * math.sin(b), math.cos(a), math.sin(a) * math.cos(b)]))
        pts.append(ring)
    pts.append([c - [0, r[1] * .96, 0]])
    tris = []
    for k in range(n):
        tris.append((pts[0][0], pts[1][k], pts[1][(k + 1) % n]))
        tris.append((pts[-1][0], pts[-2][(k + 1) % n], pts[-2][k]))
    for i in range(1, rings - 1):
        for k in range(n):
            a, b = pts[i][k], pts[i][(k + 1) % n]
            d, e = pts[i + 1][k], pts[i + 1][(k + 1) % n]
            tris += [(a, d, b), (b, d, e)] if i % 2 else [(a, d, e), (a, e, b)]
    shades = [HAIR, HAIR_DARK, HAIR_LIGHT, HAIR]
    cols = [shades[int(rnd.integers(0, 4))] for _ in tris]
    out = [kit.facets(tris, cols, c, lit=(.5, .2))]
    # down the back of her head to the collar
    nc, nr = np.array([0.0, 0.085, -0.052]), np.array([0.112, 0.105, 0.082])
    nape = []
    ring = lambda a, k: nc + nr * (1 + .08 * rnd.uniform(-1, 1)) * np.array([math.sin(a) * math.sin(k), math.cos(a), -abs(math.sin(a) * math.cos(k)) - .02])
    rows = [[ring(a, math.pi * (j / 5 - .5)) for j in range(6)] for a in (math.radians(35), math.radians(80), math.radians(125), math.radians(165))]
    for i in range(3):
        for j in range(5):
            nape += kit.quad(rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j])
    out.append(kit.facets(nape, [shades[int(rnd.integers(0, 4))] for _ in nape], nc + [0, 0, .05], lit=(.4, .1)))
    if curlers:
        for y, zs in ((0.330, (0.06, -0.04)), (0.300, (0.12, 0.02, -0.09)), (0.235, (0.155,))):
            for z in zs:
                half = 0.085 if y > .24 else 0.06
                out.append(kit.tube([(-half, y, z), (half, y, z)], [0.024, 0.024], CURLER, sides=5, lit=(.4, .3)))
        for sx in (1, -1):
            out.append(kit.tube([(sx * 0.155, 0.255, 0.05), (sx * 0.155, 0.255, -0.06)], [0.024, 0.024], CURLER, sides=5, lit=(.4, .3)))
    return Soup.join(out)


def yell(face: kit.Face) -> Soup:
    """The open mouth as a horn's bell: a ring of red lips standing out from the face, the dark of the mouth inside
    it, upper teeth, a tongue (the face's frame, metres)."""
    p, n = face.at(32, 26, cell="mouth")
    n = kit.unit(n + np.array([0, -.18, 0]))                     # it opens a little downward: the jaw has dropped
    p = p + np.array([0, -.012, 0])
    path = [p - n * .010, p + n * .024, p + n * .050]
    rad = [(.042, .046), (.056, .066), (.068, .080)]
    lips = kit.tube(path, rad, [np.asarray(LIPSTICK) * .8, LIPSTICK, np.asarray(LIPSTICK) * 1.1], sides=8, caps=False, lit=(.3, .2))
    inner = kit.tube([p + n * .004, p + n * .048], [(.040, .044), (.064, .076)], [MOUTH, np.asarray(MOUTH) * 1.6], sides=8, caps=False, lit=(0, 0))
    inner = Soup(inner.pos[:, [0, 2, 1]].copy(), inner.col[:, [0, 2, 1]].copy())          # seen from inside
    f = kit.frame_of(n, UP)
    up, across = f[:, 1], f[:, 2]

    def disc(at, rx_, ry_, colour, sides=8):
        ring = [at + across * rx_ * math.cos(math.tau * k / sides) + up * ry_ * math.sin(math.tau * k / sides) for k in range(sides)]
        return kit.facets([(ring[0], ring[k], ring[k + 1]) for k in range(1, sides - 1)], colour, at - n)

    back = disc(p + n * .004, .040, .044, MOUTH)
    tongue = disc(p + n * .014 - up * .024, .026, .018, TONGUE, 6)
    a, b = p + n * .036 + up * .058, p + n * .036 + up * .038
    teeth = kit.facets(kit.quad(a - across * .038, a + across * .038, b + across * .032, b - across * .032), TEETH, p - n)
    return Soup.join([teeth, tongue, lips, inner, back])


TONE = (1.30, 1.24, 1.22)                        # her skin against Cid's
CREAM = (1.36, 2.16, 2.52)                       # ... under cold cream: pale green-white all over the face


def head(fig: Figure) -> tuple[Soup, Soup, Soup, np.ndarray]:
    """Cid's face made round, the bouffant, polygon eyes under thin arched brows, earrings; her two mouths, each
    for its own bone (from the pivot they turn on)."""
    import jerry_ff7 as jf
    look = fig.look
    face = kit.Face(jaw=-.04, nose=(.002, .004), strap=HAIR_DARK, tone=CREAM if look.costume == "phone" else TONE)
    base = face.base

    def eye(side: int) -> Soup:
        white = face.shape([(13, 29), (20, 23.5), (29, 21.5), (40, 23.5), (48, 29), (40, 35), (29, 36.5), (20, 35)], WHITE, .0050, side)
        iris = face.shape([(24, 24.5), (30, 23), (35, 25.5), (36, 30), (33, 35), (27, 36), (23, 32)], IRIS, .0068, side)
        pupil = face.shape([(27.5, 27), (31.5, 27), (32.5, 30.5), (29.5, 32.5), (26.5, 30.5)], PUPIL, .0082, side)
        shadow = face.stroke([(12, 24), (20, 18.5), (30, 16.5), (41, 18.5), (50, 24)], [3.0, 4.6, 5.0, 4.4, 2.6], SHADOW, .0060, side)
        lid = face.stroke([(12, 30), (19, 24.5), (29, 22), (40, 24), (50, 28.5)], [1.6, 2.6, 3.0, 2.6, 1.6], LASH, .0086, side)
        brow = face.stroke([(7, 12), (17, 6), (30, 3.5), (43, 6), (53, 13)], [2.6, 3.6, 3.8, 3.2, 2.0], BROW, .0092, side)       # pencilled, high
        return Soup.join([brow, lid, pupil, iris, shadow, white])

    earrings = Soup.join([kit.box((sx * .101 - .012, .078, .012), (sx * .101 + .012, .104, .036), GOLD, lit=(.3, .3)) for sx in (1, -1)]) \
        if look.costume == "cardigan" else Soup.join([])
    hair = bouffant(curlers=look.costume != "cardigan")
    # what lies on the face goes first (within one depth step the engine draws the polygon stored last first)
    patch = face.patch()
    skin = face.skin.without_backing(patch)
    whole = Soup.join([face.both(eye), earrings, skin, patch, kit.from_fp(jf.forehead(base)), hair])
    at = np.asarray(jf.HEAD_AT, float) * 512 * fig.s + np.array([0.0, fig.sink, 0.0])
    k = fig.head_k
    whole = whole.scaled(k).moved(at)
    shut = Soup.join([                                                    # pursed: a short red line, the corners down
        face.stroke([(19, 26.5), (25, 23.5), (32, 22.5), (39, 23.5), (45, 26.5)], [2.4, 4.2, 4.8, 4.2, 2.4], LIPSTICK, .0062, cell="mouth"),
        face.stroke([(25, 31), (39, 31)], 1.4, np.asarray(base) * .66, .0060, cell="mouth"),
    ]).scaled(k).moved(at)
    wide = yell(face).scaled(k).moved(at)
    pivot = np.asarray(fig.pivot, float)
    return whole, shut.moved(-pivot), wide.moved(-pivot), base


def skirt(fig: Figure, colour, dark) -> Soup:
    """A tube from her waist to her knees with a floor, so nothing is seen up it. Hangs from the pelvis (along -Y)."""
    s = fig.s
    wall = kit.tube([(0, 40 * s, 0), (0, -30 * s, 4 * s), (0, -fig.skirt, 6 * s)],
                    [(128 * s, 112 * s), (150 * s, 132 * s), (158 * s, 136 * s)], [colour, colour, dark], sides=8, caps=False, lit=(.3, .4))
    n = 8
    y, rx_, rz_ = -fig.skirt + 2 * s, 156 * s, 134 * s
    ring = [(rx_ * math.sin(math.tau * k / n), y, 6 * s + rz_ * math.cos(math.tau * k / n)) for k in range(n)]
    floor = kit.facets([(ring[0], ring[k], ring[k + 1]) for k in range(1, n - 1)], np.asarray(dark) * .6, (0, y + 100, 0))
    return Soup.join([wall, floor])


def handbag(fig: Figure) -> Soup:
    """Hanging from the crook of her arm (the origin): two straps down to a tan bag with a flap and a clasp."""
    s = fig.s
    top, w, h, d = -70 * s, 62 * s, 74 * s, 26 * s
    body = kit.box((-w, top - h, -d), (w, top, d), BAG, lit=(.4, .4))
    flap = kit.box((-w * 1.03, top - h * .45, -d * 1.08), (w * 1.03, top + 4 * s, d * 1.08), BAG_DARK, lit=(.4, .4))
    clasp = kit.box((-8 * s, top - h * .52, d * 1.05), (8 * s, top - h * .36, d * 1.05 + 6 * s), CLASP, lit=(0, 0))
    straps = [kit.tube([(sx * 10 * s, 0, 0), (sx * w * .7, top, 0)], [6 * s, 6 * s], BAG_DARK, sides=4, caps=False, lit=(.2, .2)) for sx in (1, -1)]
    loop = kit.tube([(-12 * s, 14 * s, 0), (12 * s, 14 * s, 0)], [(30 * s, 30 * s)] * 2, BAG_DARK, sides=6, caps=False, lit=(.2, .2))
    return Soup.join([clasp, flap, body, *straps, loop])


def body(fig: Figure, cid: kit.Source, skin) -> dict[str, Soup]:
    s, look = fig.s, fig.look
    coat, coat_dark = (CARDIGAN, CARDIGAN_DARK) if look.costume == "cardigan" else (HOUSECOAT, HOUSECOAT_DARK)
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(s * 1.36, s, s * 1.40).paint(coat_dark, keep=.4)
    chest = cid.part(2, UP).scaled(s * 1.22, s, s * 1.34).paint(coat, keep=.34, hi=1.2).moved((0, 80 * s, 0))
    front = float(chest.pos[..., 2].max())
    top = fig.torso
    # the blouse in the cardigan's V, a necklace over it
    v = [(-58 * s, top - 6 * s, front * .70), (58 * s, top - 6 * s, front * .70), (34 * s, top - 96 * s, front * 1.0 + 3 * s),
         (0, top - 150 * s, front * .98 + 3 * s), (-34 * s, top - 96 * s, front * 1.0 + 3 * s)]
    blouse = kit.facets([(v[0], v[1], v[2]), (v[0], v[2], v[4]), (v[4], v[2], v[3])], BLOUSE if look.costume == "cardigan" else QUILT,
                        (0, top - 80 * s, 0), lit=(.2, .2))
    beads = kit.tube([(-40 * s, top - 14 * s, front * .76 + 4 * s), (0, top - 60 * s, front * .96 + 6 * s), (40 * s, top - 14 * s, front * .76 + 4 * s)],
                     [5 * s] * 3, GOLD, sides=4, caps=False, lit=(.2, .2))
    if look.costume == "cardigan":
        out["torso"] = Soup.join([beads, blouse, chest, hips])
    else:                                                                  # the housecoat: a sash round the middle, no necklace
        sash = kit.tube([(0, 70 * s, 0), (0, 96 * s, 0)], [(150 * s, 142 * s)] * 2, coat_dark, sides=8, caps=False, lit=(.3, .3))
        out["torso"] = Soup.join([blouse, sash, chest, hips])
    # The dragon's neck chain positions the head but carries no geometry. Bury
    # both rims inside the existing collar and jaw, including during the yell.
    neck = kit.tube([(0, top - 12 * s, 0), (0, top + 48 * s, 0), (0, top + fig.neck + 14 * s, 0)],
                    [(48 * s, 43 * s), (39 * s, 37 * s), (42 * s, 39 * s)],
                    skin, sides=8, caps=False, lit=(.25, .22))
    out["torso"] = Soup.join([neck, out["torso"]])
    out["skirt"] = skirt(fig, *((SKIRT, SKIRT_DARK) if look.costume == "cardigan" else (HOUSECOAT, HOUSECOAT_DARK))).moved((0, fig.drop, 0))
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = ua.scaled(s * 1.18, fig.upper / cid.length(7), s * 1.18).paint(coat, keep=.4, hi=1.2)
    fa = fa.scaled(s * 1.08, fig.fore / cid.length(8), s * 1.08).paint(coat, keep=.4, hi=1.2)
    hand = hand.scaled(s * .96).paint(skin, keep=.55)
    out["upper_l"], out["fore_l"], out["hand_l"] = ua, fa, hand
    out["upper_r"], out["fore_r"], out["hand_r"] = ua.mirrored(), fa.mirrored(), hand.mirrored()
    _, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    out["thigh_l"] = Soup.join([])                                         # under the skirt
    out["shin_l"] = sh.scaled(s * .96, fig.shin / cid.length(20), s * .96).paint(STOCKING, keep=.5)
    out["foot_l"] = foot.scaled(s * 1.0, fig.ankle / 82.0, s * .86).paint(SHOE if look.costume == "cardigan" else SLIPPER, keep=.4)
    for part in ("thigh", "shin", "foot"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    return out


def spoon(fig: Figure) -> Soup:
    """A wooden spoon in her fist: the handle through it and on past the hand (along -Y, as the hand runs), the bowl at
    the far end, its hollow to the front."""
    s = fig.s
    handle = kit.tube([(0, 40 * s, 0), (0, -150 * s, 0)], [9 * s, 8 * s], SPOON, sides=5, lit=(.4, .3))
    c = np.array([0.0, -196 * s, 0.0])
    n = 8
    ring = [c + np.array([40 * s * math.sin(math.tau * k / n), 54 * s * math.cos(math.tau * k / n), 0]) for k in range(n)]
    tris, cols = [], []
    for z, colour in ((9 * s, np.asarray(SPOON) * .8), (-9 * s, np.asarray(SPOON) * 1.05)):
        for k in range(n):
            tris.append((c + [0, 0, z * .3], ring[k] + [0, 0, z], ring[(k + 1) % n] + [0, 0, z]))
            cols.append(colour)
    for k in range(n):
        tris += kit.quad(ring[k] + [0, 0, 9 * s], ring[(k + 1) % n] + [0, 0, 9 * s], ring[(k + 1) % n] + [0, 0, -9 * s], ring[k] + [0, 0, -9 * s])
        cols += [np.asarray(SPOON) * .9] * 2
    return Soup.join([handle, kit.facets(tris, cols, c, lit=(.2, .3))])


HANDSET = 108.0                                  # half the handset's length, at s = 1
# the handset in her fist's frame when the hand is at her ear (X towards her head, Y back down the forearm, Z behind
# her): from the earpiece by the fist forward and down to her mouth
HANDSET_WAY = (0.42, 0.60, -0.68)
EARPIECE = (22.0, -34.0, 0.0)                    # the earpiece's end from the grip, at s = 1


def _handset(fig: Figure) -> tuple[np.ndarray, np.ndarray]:
    """The turn and the shift that put a handset built along Y (the earpiece at -Y, its cups towards +X) in her fist."""
    r = kit.align(UP, np.array([1.0, 0, 0]), kit.unit(HANDSET_WAY), np.array([1.0, 0, 0]))
    shift = np.asarray(EARPIECE, float) * fig.s - r @ np.array([0.0, -HANDSET * fig.s, 0.0])
    return r, shift


def receiver(fig: Figure) -> Soup:
    """The telephone's handset in her fist: a bar from her ear to her mouth, a cup at each end towards her face."""
    s = fig.s
    h = HANDSET * s
    bar = kit.box((-16 * s, -h, -20 * s), (16 * s, h, 20 * s), PHONE, lit=(.4, .3))
    cups = [kit.box((6 * s, y - 34 * s, -30 * s), (52 * s, y + 34 * s, 30 * s), PHONE_DARK, lit=(.4, .3)) for y in (-h + 30 * s, h - 30 * s)]
    r, shift = _handset(fig)
    return Soup.join([*cups, bar]).turned(r).moved(shift)


def cord(length: float, width: float, kinks: int) -> Soup:
    """A length of coiled telephone cord hanging from its joint (along -Y): a zigzag of thin square tube."""
    pts = [(0.0, 0.0, 0.0)] + [(width * 2.2 * (1 if k % 2 else -1), -length * (k + .5) / kinks, 0.0) for k in range(kinks)] + [(0.0, -length, 0.0)]
    return kit.tube(pts, [width] * len(pts), CORD, sides=4, caps=False, lit=(.3, .3))


def parts(fig: Figure) -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    whole, shut, wide, base = head(fig)
    if fig.look.costume == "phone":                                        # her hands are not creamed
        base = np.asarray(base, float) / np.asarray(CREAM) * np.asarray(TONE)
    out = body(fig, cid, np.clip(np.asarray(base) * 1.02, 0, 255))
    out["head"], out["mouth_shut"], out["mouth_yell"] = whole, shut, wide
    if fig.look.costume == "cardigan":
        out["bag"] = handbag(fig)
    if fig.look.costume == "housecoat":
        out["prop"] = spoon(fig)
    if fig.look.costume == "phone":
        out["prop"] = receiver(fig)
        out["cord_a"], out["cord_b"] = cord(fig.cord, 9 * fig.s, 7), cord(2800.0, 7 * fig.s, 9)
    return out, {"ff7_source": "CID", "scale": fig.s, "parts": {k: len(v) for k, v in out.items()}}


def weld(fig: Figure, bind: kit.Binding, meshes: dict[str, Soup]) -> dict[str, Soup]:
    """The parts the binding carries, each with the polygons of whatever hangs from it that the binding does not carry
    (a hand on a forearm, the spoon in the hand), where its joint puts it."""
    carried = {part for part, _ in bind.carry.values()}
    out = {k: v for k, v in meshes.items()}
    for name in reversed(list(fig.human.parts)):               # leaves first: a part's parent comes before it
        part = fig.human.parts[name]
        if name in carried or name not in out or part.parent is None:
            continue
        soup = out.pop(name)
        if len(soup) and part.parent != "pelvis":
            out[part.parent] = Soup.join([soup.moved(part.at), out.get(part.parent, Soup.join([]))])
    for name in carried:
        out.setdefault(name, Soup.join([]))
    return {k: v for k, v in out.items() if k in carried}


# -- the performance ---------------------------------------------------------------------------

SHOWN, HIDDEN = np.eye(3), kit.rx(-150)         # hidden: turned up and back into the middle of her skull


def ff7_track(file: str, clip: int, bone: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """FF7's clip: the root's place in each frame, and where the middle of `bone`'s polygons is (the figure's frame)."""
    model, _ = kit.creature(file)
    v = np.asarray(model.skeleton.bones[bone].mesh.vertices, float)
    roots, mids = [], []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[bone]
        roots.append(kit.FLIP @ np.asarray(pos, float))
        mids.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3]))
    return roots, mids


def smooth(points: list[np.ndarray], half: int) -> list[np.ndarray]:
    """Each point as the mean of those within `half` frames of it."""
    p = np.asarray(points, float)
    return [p[max(0, i - half):i + half + 1].mean(0) for i in range(len(p))]


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    """An upper arm from hanging: `roll` out to the side, `pitch` forward (negative) or back, `yaw` round the body,
    `twist` about its own length (which way the elbow folds)."""
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# key poses: part -> (pitch, yaw, roll[, twist]) degrees; the left arm is at +X
LEGS = {"thigh_l": (0, 0, 5), "shin_l": (0, 0, -5), "foot_l": (0, 8, 0), "thigh_r": (0, 0, -5), "shin_r": (0, 0, 5), "foot_r": (0, -8, 0)}
# fists on her hips, looking down at you
AKIMBO = {"pelvis": (0, 0, 0), "torso": (5, 0, 0), "head": (16, 0, 0), "skirt": (0, 0, 0),
          "upper_l": (14, 0, 44, -38), "fore_l": (-104, 0, 0), "hand_l": (0, 0, 0),
          "upper_r": (14, 0, -44, 38), "fore_r": (-104, 0, 0), "hand_r": (0, 0, 0), **LEGS}
# one finger shaken at them: the right forearm up, beating
SCOLD = {**AKIMBO, "torso": (10, -8, 0), "head": (18, 6, 0),
         "upper_r": (-58, 0, -18, 0), "fore_r": (-74, 0, 0), "hand_r": (0, 0, 0)}
# the breath before it: back, chin up, fists down behind her
INHALE = {"pelvis": (0, 0, 0), "torso": (-14, 0, 0), "head": (-16, 0, 0), "skirt": (0, 0, 0),
          "upper_l": (24, 0, 20, 0), "fore_l": (-34, 0, 0), "hand_l": (0, 0, 0),
          "upper_r": (24, 0, -20, 0), "fore_r": (-34, 0, 0), "hand_r": (0, 0, 0), **LEGS}
# the yell: everything forward from the hips, the head out on its neck, both arms rigid behind her
YELL = {"pelvis": (0, 0, 0), "torso": (24, 0, 0), "head": (-6, 0, 0), "skirt": (0, 0, 0),
        "upper_l": (52, 0, 26, 0), "fore_l": (-8, 0, 0), "hand_l": (0, 0, 0),
        "upper_r": (52, 0, -26, 0), "fore_r": (-8, 0, 0), "hand_r": (0, 0, 0), **LEGS}


def keyed_pose(keys, f: float) -> dict[str, np.ndarray]:
    out = {}
    for n in AKIMBO:
        v = kit.keyed([(k, (p[n] + (0,) * 4)[:4]) for k, p in keys], f)
        out[n] = arm(*v) if n.startswith("upper") else turn(*v[:3])
    return out


def swing_bag(fig: Figure, pose: dict, lag: float, shake: float = 0.0) -> None:
    """The handbag hangs plumb from her forearm, swung back by `lag` degrees and from side to side by `shake`."""
    pose["world:bag"] = turn(lag, 0, shake)


class Bahamut:
    """Clip 0 (25 frames) loops twice while the dragon is curled in its ball of light, 9.9-13.2 s after the confirm;
    clip 1 (175 frames) plays once from 13.3 s: the ball opens (0-25), the wide shot from the front (25-75, 15-18.3 s),
    from behind her, the enemy below (75-105), FF7's side close-up of the head (110-150, 20.7-23.3 s), the flare
    leaves (175)."""

    KEYS = {0: [(0, AKIMBO), (24, AKIMBO)],
            1: [(0, AKIMBO), (74, AKIMBO), (80, SCOLD), (96, SCOLD), (104, INHALE), (110, INHALE), (114, YELL), (174, YELL)]}
    YELLS = (112, 175)
    # her face from where the dragon's head is (left, up, forward), by frame of clip 1: up into the shot from behind
    # her (FF7 has the dragon's back and wings there); then her mouth to where the flare gathers (the dragon's snout,
    # well ahead of the middle of its head)
    AIM = [(0, (0, 0, 0)), (70, (0, 0, 0)), (80, (0, 500, 0)), (98, (0, 500, 0)), (108, (0, -60, 450)), (174, (0, -60, 450))]

    def __init__(self, fig: Figure):
        self.fig = fig
        self.file = fig.look.file
        self.frames = fig.look.frames
        self.root0, _ = ff7_track(self.file, 0, 17)
        root1, head1 = ff7_track(self.file, 1, 17)
        self.target = smooth(head1, 5)
        self.root1 = root1

    def performance(self, clip: int):
        fig = self.fig
        n = self.frames[clip]

        def at(f: int):
            pose = keyed_pose(self.KEYS[clip], f)
            yelling = clip == 1 and self.YELLS[0] <= f <= self.YELLS[1]
            shake = (1 if f % 2 else -1) * (1.0 if yelling else 0.0)
            tap = max(0.0, math.sin(math.tau * f / 12.5)) if not yelling else 0.0        # her right foot, twice a loop of clip 0
            pose["foot_r"] = pose["foot_r"] @ turn(-22 * tap, 0, 0)
            if clip == 1 and 24 <= f < 74:                       # the wide shot: she looks them over, slowly, shaking her head
                pose["head"] = pose["head"] @ turn(0, 20 * math.sin((f - 24) / 25 * math.tau), 0)
            if clip == 1 and 80 <= f <= 98:                      # the finger beats
                pose["fore_r"] = pose["fore_r"] @ turn(22 * math.sin((f - 80) / 6 * math.tau), 0, 0)
            pose["head"] = pose["head"] @ turn(1.5 * shake, 2.5 * shake, 0)
            pose["torso"] = pose["torso"] @ turn(0, 1.0 * shake, 0)
            pose["mouth_shut"], pose["mouth_yell"] = (HIDDEN, SHOWN) if yelling else (SHOWN, HIDDEN)
            swing_bag(fig, pose, (40 + 8 * shake) if yelling else 8 * math.sin(math.tau * f / 25), 6 * shake)
            pose["world:skirt"] = turn(0, 0, 0)
            r, j = fig.human.fk(pose)["head"]
            face = j + r @ np.asarray(fig.eyes, float)
            if clip == 0:
                place = self.root0[min(f, len(self.root0) - 1)] + np.array([0.0, -fig.torso * .5, 0.0])
            else:
                k = min(f, len(self.target) - 1)
                start = self.root0[0] + np.array([0.0, -fig.torso * .5, 0.0])
                goal = self.target[max(k, 24)] + kit.keyed(self.AIM, f) - face
                t = kit.ease(f / 24.0)
                place = start * (1 - t) + goal * t
            return pose, place
        return at


# the wooden spoon up: the right forearm raised beside her, the spoon standing in her fist; the left fist on her hip
SPOON_UP = {**AKIMBO, "torso": (6, -6, 0), "head": (14, 4, 0),
            "upper_r": (-30, 0, -40, 0), "fore_r": (-112, 0, 0), "hand_r": (0, 0, 0)}
# the spoon shaken at them: the arm out towards the enemy
SPOON_OUT = {**SPOON_UP, "torso": (12, -10, 0), "upper_r": (-72, 0, -20, 0), "fore_r": (-40, 0, 0)}
# the yell with her whole body: bent over from the hips, both fists driven down beside her, the head thrown forward
YELL_ALL = {"pelvis": (0, 0, 0), "torso": (34, 0, 0), "head": (-22, 0, 0), "skirt": (0, 0, 0),
            "upper_l": (30, 0, 30, 0), "fore_l": (-20, 0, 0), "hand_l": (0, 0, 0),
            "upper_r": (30, 0, -30, 0), "fore_r": (-20, 0, 0), "hand_r": (0, 0, 0), **LEGS}


class Neo:
    """Neo Bahamut's three clips play once each, 24.1-32.0 s, 32.2-36.0 s and 36.2-41.0 s after the confirm: beside the
    rock in the sky (120 frames), FF7's close shots of the dragon (60), the flare (75). The dragon's root never moves:
    the effect flies the creature itself."""

    KEYS = {0: [(0, AKIMBO), (30, AKIMBO), (38, SPOON_UP), (60, SPOON_UP), (66, SPOON_OUT), (119, SPOON_OUT)],
            1: [(0, SPOON_OUT), (20, SPOON_UP), (40, SPOON_UP), (50, INHALE), (59, INHALE)],
            2: [(0, INHALE), (4, YELL_ALL), (74, YELL_ALL)]}
    # her face from where the dragon's head is (left, up, forward), by clip: (frame, offset)
    # (up into FF7's low shot of the dragon's wings, the last second of clip 0 and the first two of clip 1)
    AIM = {0: [(0, (0, 0, 0)), (100, (0, 0, 0)), (110, (0, 450, 0))], 1: [(0, (0, 450, 0)), (22, (0, 450, 0)), (32, (0, 0, 0))], 2: [(0, (0, 0, 0))]}

    def __init__(self, fig: Figure):
        self.fig = fig
        self.frames = fig.look.frames
        self.target = {c: smooth(ff7_track(fig.look.file, c, 28)[1], 5) for c in self.frames}

    def performance(self, clip: int):
        fig = self.fig

        def at(f: int):
            pose = keyed_pose(self.KEYS[clip], f)
            yelling = clip == 2 and f >= 3
            shake = (1 if f % 2 else -1) * (1.0 if yelling else 0.0)
            if clip == 0 and f < 30:                             # she looks them over, shaking her head
                pose["head"] = pose["head"] @ turn(0, 20 * math.sin(f / 15 * math.tau), 0)
            if (clip == 0 and f >= 66) or (clip == 1 and f < 20):    # the spoon beats
                pose["fore_r"] = pose["fore_r"] @ turn(24 * math.sin(f / 6 * math.tau), 0, 0)
            pose["head"] = pose["head"] @ turn(1.5 * shake, 3.0 * shake, 0)
            pose["torso"] = pose["torso"] @ turn(1.5 * shake, 1.5 * shake, 0)
            pose["mouth_shut"], pose["mouth_yell"] = (HIDDEN, SHOWN) if yelling else (SHOWN, HIDDEN)
            pose["world:skirt"] = turn(0, 0, 0)
            r, j = fig.human.fk(pose)["head"]
            face = j + r @ np.asarray(fig.eyes, float)
            k = min(f, len(self.target[clip]) - 1)
            return pose, self.target[clip][k] + kit.keyed(self.AIM[clip], f) - face
        return at


# on the telephone: the left fist on her hip (the right arm is solved to her ear)
ON_PHONE = {**AKIMBO, "torso": (4, 6, 0), "head": (8, -8, 6)}
# talking with her free hand: the left forearm out, palm up
HAND_OUT = {**ON_PHONE, "upper_l": (-20, 0, 30, 0), "fore_l": (-80, 0, 0), "hand_l": (0, 0, 0)}
# ... and thrown up over her head (FF7's shots of the wings unfolding look above her: the hand is what is in them)
HAND_UP = {**ON_PHONE, "upper_l": (-10, 0, 158, 0), "fore_l": (-20, 0, 0), "hand_l": (0, 0, 0)}
# shouting down the line: bent into it, the left fist driven down behind her
DOWN_LINE = {"pelvis": (0, 0, 0), "torso": (22, 4, 0), "head": (-8, -6, 4), "skirt": (0, 0, 0),
             "upper_l": (44, 0, 26, 0), "fore_l": (-10, 0, 0), "hand_l": (0, 0, 0),
             "upper_r": (0, 0, 0, 0), "fore_r": (0, 0, 0), "hand_r": (0, 0, 0), **LEGS}


class Zero:
    """Bahamut ZERO's two clips play once each, 26.6-29.8 s and 30.0-46.6 s after the confirm: round the planet (50
    frames); then (260) FF7's shots of the wings unfolding (0-57), the whole dragon from the front in its aura (65-95),
    the head close as the charge gathers (110-170), the shot from the side as it fires (177-192), small against the
    planet (200-245)."""

    KEYS = {0: [(0, ON_PHONE), (20, ON_PHONE), (26, HAND_OUT), (44, HAND_OUT), (49, ON_PHONE)],
            1: [(0, ON_PHONE), (26, ON_PHONE), (34, HAND_UP), (68, HAND_UP), (76, ON_PHONE), (108, ON_PHONE), (118, DOWN_LINE), (259, DOWN_LINE)]}
    YELLS = (116, 260)                           # frames of clip 1
    # her face from where the dragon's head is (left, up, forward). FF7's cameras here follow the head's bone, and so
    # does the charge (moving her 700 units up, or 240, changed nothing in the frame): the look's `sink` puts that bone
    # lower in her neck instead, which brings the charge from her eyes down to her mouth
    AIM = {0: [(0, (0, 0, 0))], 1: [(0, (0, 0, 0))]}
    EAR = (-0.150, 0.100, 0.050)                 # where her right fist is: beside her right ear (the face's metres, from the head's joint)

    def __init__(self, fig: Figure):
        self.fig = fig
        self.frames = fig.look.frames
        self.target = {c: smooth(ff7_track(fig.look.file, c, 6)[1], 6) for c in self.frames}

    def performance(self, clip: int):
        fig = self.fig

        def at(f: int):
            pose = keyed_pose(self.KEYS[clip], f)
            yelling = clip == 1 and self.YELLS[0] <= f < self.YELLS[1]
            shake = (1 if f % 2 else -1) * (1.0 if yelling else 0.0)
            talking = not yelling and (f // 2) % 2 == 0 and (f // 16) % 3 != 2        # chatter: two frames open, two shut; a breath now and then
            if not yelling:
                pose["head"] = pose["head"] @ turn(3 * math.sin(f / 5 * math.tau), 0, 0)      # nodding as she talks
                pose["fore_l"] = pose["fore_l"] @ turn((26 if clip == 1 and 34 <= f <= 68 else 10) * math.sin(f / 8 * math.tau), 0, 0)
            pose["head"] = pose["head"] @ turn(1.5 * shake, 3.0 * shake, 0)
            pose["torso"] = pose["torso"] @ turn(1.2 * shake, 1.2 * shake, 0)
            pose["mouth_shut"], pose["mouth_yell"] = (HIDDEN, SHOWN) if (yelling or talking) else (SHOWN, HIDDEN)
            pose["world:skirt"] = turn(0, 0, 0)
            # the receiver at her right ear, whatever her head does
            body = fig.human.fk(pose)
            hr, hj = body["head"]
            ear = hj + hr @ (np.asarray(self.EAR, float) * fig.head_k + np.array([0.0, fig.sink, 0.0]))
            upper, lower = kit.reach(body["upper_r"][1], ear, fig.upper, fig.fore + fig.hand * .7, (-0.6, -1.0, 0.4), BACK)
            pose["world:upper_r"], pose["world:fore_r"], pose["world:hand_r"], pose["world:prop"] = upper, lower, lower, lower
            # the cord hangs from the receiver towards the planet below her, swaying; whipped about by the yell
            sway = 6 * math.sin(f / 20 * math.tau)
            pose["world:cord_a"] = turn(8 + 10 * shake, 0, sway + 12 * shake)
            pose["world:cord_b"] = turn(-4 - 14 * shake, 0, -1.5 * sway - 16 * shake)
            r, j = body["head"]
            face = j + r @ np.asarray(fig.eyes, float)
            k = min(f, len(self.target[clip]) - 1)
            return pose, self.target[clip][k] + kit.keyed(self.AIM[clip], f) - face
        return at


STAGING = {"bahamut": (bind_bahamut, Bahamut), "neo-bahamut": (bind_neo, Neo), "bahamut-zero": (bind_zero, Zero)}


def build(key: str, out: Path | None = None) -> dict:
    look = LOOKS[key]
    fig = Figure(look)
    binder, stage = STAGING[key]
    meshes, report = parts(fig)
    bind = binder(fig)
    show = stage(fig)
    # The housecoat already has quilted shading across the chest.
    garments = ("torso", "skirt") if look.costume == "cardigan" else ("skirt", "upper_l", "upper_r")
    kit.shade_clothing(meshes, *garments)
    return kit.build(look.file, fig.human, bind, weld(fig, bind, meshes), {c: (show.performance(c), n) for c, n in look.frames.items()},
                     out or look.out, {"recipe": "mod/graphics/source/models/estelle_cameo.py", "cameo": look.cameo, **report})


# the review cards: the clip, the frame of the turnaround, the key poses, the head's frames, other clips' frames
CARD_FRAMES = {"bahamut": ("anim01", 40, [40, 88, 108, 130], [40, 130], {"anim00": [0, 6]}),
               "neo-bahamut": ("anim00", 10, [10, 50, 90], [10], {"anim01": [30, 55], "anim02": [20, 60]}),
               "bahamut-zero": ("anim01", 80, [10, 44, 80, 140], [81, 140], {"anim00": [10, 30]})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("key", choices=sorted(LOOKS))
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/<cameo>)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/<key>/)")
    a = ap.parse_args()
    look = LOOKS[a.key]
    stem = look.file.split(".")[0]
    out = (a.out / f"{stem}.glb") if a.out else look.out
    rep = build(a.key, out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(look.file, out)))
    clip, turnaround, poses, faces, more = CARD_FRAMES[a.key]
    heads = tuple(b for b, (part, _) in STAGING[a.key][0](Figure(look)).carry.items() if part in ("head", "mouth_shut", "mouth_yell"))
    title = f"{look.cameo} ({a.key}'s summon, {stem})"
    if a.cards:
        kit.cards(out, look.cards, look.folder, title, clip, turnaround, poses, heads, faces, more=more)
    if a.sheet:
        kit.preview(out, out.with_name(f"{stem}-close.png"), clip, poses, yaws=(0, 35, 90, 180), size=(300, 380), close=True, title=title)
        kit.preview(out, out.with_name(f"{stem}-head.png"), clip, faces, yaws=(0, 35, 90, 180), size=(300, 300), only=heads,
                    title=title + ": the head")


if __name__ == "__main__":
    main()

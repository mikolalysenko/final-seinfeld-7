"""Face Painter: Shiva's summon re-shot as Puddy on game night (T243).

    uv run python mod/graphics/source/models/face_painter.py            # mod/summons/face-painter/SIVA.glb
    uv run python mod/graphics/source/models/face_painter.py --out DIR --sheet
    uv run python mod/graphics/source/models/face_painter.py --cards    # and the review cards

Mikola, 2026-11-11: "we need to make sure shiva/ifrit/ramuh are all reshot with new funnier
cameos. for each of them we will need a custom animation and model … the redone cameos need
to be really funny"; "the current summons are just palette swaps, they need actual models";
and on this slot, after two other pitches: "do puddy" (docs/CAMEO_PITCHES.md has the history).

The gag: the game he paints his face for is ice hockey, so he is the ice summon. FF7 lowers
its ice goddess down a shaft of light and lets the camera circle her, slowly and close, up
to her face. Here the shaft of light delivers a big man in a red hockey jersey with his fists
over his head, and when the camera arrives at the face it is a devil's mask in red and green
paint that turns into the lens and yells, mouth wide open. He pounds on the glass; where
Shiva raises her arm to gather the ice he holds up one finger (number one) and the ice
gathers on it; the cast is both fists on the glass. The banner reads "The Devils!".

References: the show stills in $FS7_WORK/art-ref/puddy (NAS, never in git): 04 and 10 are
the face paint and the jersey. What they say makes him the face painter: tall, broad in the
shoulder, square-jawed; thick dark-brown hair combed back; the whole face painted red to the
jaw with green over the eyes and brow and dark lines; a red hockey jersey with dark
shoulders, white bands on the sleeves and hem, and a round crest on the chest. Generic and
unbranded: the crest here is a plain ring, the team is nobody's.

Built by cameo_kit.py on Shiva's skeleton (48 bones, one clip of 165 frames):

* body: Cid's polygons from the base disc, stood up straight, scaled to a big man and
  repainted: chest and arms as the jersey (the yoke, the sleeve bands), legs as jeans, feet
  as sneakers, hands as skin. The jersey's skirt and its hem, the crest and a pointing finger
  are facets.
* head: Cid's face as jerry_ff7.cid_face leaves it; jerry_ff7's combed-back hair shell in
  dark brown; the face paint is the face's own polygons in red (ears and neck stay skin) with
  green laid over the eyes and brow; eyes and brows as polygons where FF7's eye texels were;
  two mouths on two of Shiva's hair bones, one shown at a time: shut, a flat line, and wide
  open, teeth and tongue (a bone flipped inside the skull hides its mouth). The open mouth is
  the point of this one; Mikola's "no wide toothy grin" was about the cast's resting faces.
* skeleton: Shiva's tree and bone count; lengths changed within the importer's limits. Her
  arms hang from the root, not the chest, so two bare bones per side reach from the pelvis
  to each shoulder like an elbow as the spine bends. Her hair chains and ribbons carry
  nothing (except the two mouths).
* clip: the root follows FF7's path down the shaft of light, placed in every frame so his
  face is where the camera looks for Shiva's; every rotation is new. Frames against the cast (clip frame k plays 6.6 + k / 15 s
  after the confirm): 0-40 fists over his head, pumping, feet first down the light; 42-54 the
  head comes round into FF7's closest camera and yells; 56-62 the yell goes up at the camera
  above; 64-80 mouth shut, he pounds the glass; 84-124 one finger up where the ice gathers,
  chanting; 126-138 both fists on the glass; 142-164 fists up again.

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
FILE = "SIVA.BIN"
OUT = ROOT / "mod" / "summons" / "face-painter" / "SIVA.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "shiva"
FRAMES = 165

S = 1.75                                         # Cid's polygons to the summon's size (Shiva stands about twice the party)
# stored colours, sRGB (the battle engine's light lifts them)
JERSEY, YOKE, BAND = (176, 26, 30), (26, 24, 28), (208, 206, 200)
JEANS, SNEAKER = (44, 62, 112), (196, 196, 190)
PAINT_RED, PAINT_GREEN, PAINT_LINE = (190, 28, 26), (26, 112, 52), (14, 12, 12)
WHITE, IRIS, PUPIL, LASH, BROW = (214, 208, 196), (70, 42, 22), (14, 8, 6), (12, 8, 6), (14, 10, 10)
MOUTH, TONGUE, TEETH, LIP = (44, 8, 10), (150, 52, 54), (212, 206, 190), (120, 14, 16)

# -- the figure's measures (design units at S; the pelvis is the root) ---------------------------
U = 0.88                                         # the whole figure against those: Shiva is long in the leg, and FF7's camera
                                                 # frames her hips and her face together; a man's are further apart
BELLY = 160                                      # pelvis to the bottom of the ribs
CHEST = 327                                      # ... to the neck
NECK = 84
SHOULDER = (254.0, 252.0, -17.0)                 # the left shoulder in the chest's frame
UPPER, FORE = 200.0, 240.0
HIP = (92.0, 0.0, 0.0)
THIGH, SHIN = 330.0, 350.0
HEAD_K = 512 * 1.10 * S                          # the face's metres to units (jerry_ff7.HEAD_SCALE)
PIVOT = (0.0, 48.0, 90.0)                        # inside the skull behind the mouth: where the two mouths turn


def _u(v):
    return tuple(float(x) * U for x in v)


def _n(v: float) -> int:
    return -int(round(v * U))


HUMAN = kit.Human({
    "pelvis": Part(None, (0, 0, 0)),
    "belly": Part("pelvis", (0, 0, 0)),
    "chest": Part("belly", _u((0, BELLY, 0))),
    "head": Part("chest", _u((0, CHEST, 0))),
    "mouth_shut": Part("head", _u(PIVOT)),
    "mouth_yell": Part("head", _u(PIVOT)),
    "upper_l": Part("chest", _u(SHOULDER)),
    "fore_l": Part("upper_l", _u((0, -UPPER, 0))),
    "hand_l": Part("fore_l", _u((0, -FORE, 0))),
    "upper_r": Part("chest", _u((-SHOULDER[0], SHOULDER[1], SHOULDER[2]))),
    "fore_r": Part("upper_r", _u((0, -UPPER, 0))),
    "hand_r": Part("fore_r", _u((0, -FORE, 0))),
    "thigh_l": Part("pelvis", _u(HIP)),
    "shin_l": Part("thigh_l", _u((0, -THIGH, 0))),
    "foot_l": Part("shin_l", _u((0, -SHIN, 0))),
    "thigh_r": Part("pelvis", _u((-HIP[0], HIP[1], HIP[2]))),
    "shin_r": Part("thigh_r", _u((0, -THIGH, 0))),
    "foot_r": Part("shin_r", _u((0, -SHIN, 0))),
})

# Shiva's bones (docs/RIGS.md "Face Painter on Shiva")
BIND = kit.Binding(
    carry={
        23: ("pelvis", DOWN), 1: ("belly", UP), 2: ("chest", UP), 4: ("head", kit.unit(PIVOT)),
        5: ("mouth_shut", UP), 11: ("mouth_yell", UP),
        34: ("upper_l", DOWN), 35: ("fore_l", DOWN), 36: ("hand_l", DOWN),
        46: ("upper_r", DOWN), 47: ("fore_r", DOWN), 48: ("hand_r", DOWN),
        25: ("thigh_l", DOWN), 26: ("shin_l", DOWN), 27: ("foot_l", DOWN),
        29: ("thigh_r", DOWN), 30: ("shin_r", DOWN), 31: ("foot_r", DOWN),
    },
    aim={24: ("pelvis", _u(HIP)), 28: ("pelvis", _u((-HIP[0], HIP[1], HIP[2])))},
    ik=[((32,), (33,), "chest", _u(SHOULDER), (0, 0, -1)),
        ((44,), (45,), "chest", _u((-SHOULDER[0], SHOULDER[1], SHOULDER[2])), (0, 0, -1))],
    lengths={1: _n(BELLY), 2: _n(CHEST - NECK), 3: _n(NECK), 4: _n(float(np.linalg.norm(PIVOT))),
             23: _n(40), 24: _n(float(np.hypot(HIP[0], 40))), 28: _n(float(np.hypot(HIP[0], 40))),
             25: _n(THIGH), 26: _n(SHIN), 29: _n(THIGH), 30: _n(SHIN),
             32: _n(300), 33: _n(220), 44: _n(300), 45: _n(220), 34: _n(UPPER), 35: _n(FORE), 46: _n(UPPER), 47: _n(FORE)},
)


# -- the parts ---------------------------------------------------------------------------------

def ring(at, r0: float, r1: float, colour, sides: int = 8, normal=FWD) -> Soup:
    """A flat ring (r0 = 0: a disc) facing `normal`."""
    at = np.asarray(at, float)
    f = kit.frame_of(normal, UP)
    u, v = f[:, 1], f[:, 2]
    pts = [[at + r * (u * math.cos(math.tau * k / sides) + v * math.sin(math.tau * k / sides)) for k in range(sides)] for r in (r0, r1)]
    tris = []
    for k in range(sides):
        j = (k + 1) % sides
        tris += kit.quad(pts[0][k], pts[0][j], pts[1][j], pts[1][k]) if r0 > 0 else [(at, pts[1][k], pts[1][j])]
    return kit.facets(tris, colour, at - np.asarray(normal, float) * 50)


def bands(s: Soup, spans: list[tuple[float, float, tuple]], keep: float = .4) -> Soup:
    """Triangles whose middle lies between two heights along the part (fractions of its length from the joint) repainted."""
    y = s.centres[:, 1]
    lo, hi = float(s.pos[..., 1].min()), float(min(s.pos[..., 1].max(), 0.0))
    t = (hi - y) / max(hi - lo, 1e-9)
    for a, b, colour in spans:
        s.paint(colour, (t >= a) & (t < b), keep=keep, hi=1.2)
    return s


def body(cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    out["pelvis"] = cid.part(1, UP).scaled(S * 1.1, S * 1.05, S * 1.15).paint(JEANS, keep=.5)
    # the jersey hangs straight from the chest to below the hips: a boxy skirt with a white band and a dark hem
    r = (196.0, 150.0)
    wide = (r[0] * 1.03, r[1] * 1.04)
    skirt = kit.tube([(0, BELLY + 20, 0), (0, 40, 4), (0, -62, 6), (0, -70, 6), (0, -100, 6), (0, -106, 6), (0, -128, 6)],
                     [(r[0] * .98, r[1] * .98), r, wide, wide, wide, wide, wide],
                     [JERSEY, JERSEY, JERSEY, BAND, BAND, YOKE, YOKE], sides=8, caps=False, lit=(.3, .45))
    out["belly"] = skirt
    chest = cid.part(2, UP).scaled(S * .98, S, S * 1.08).paint(JERSEY, keep=.34, hi=1.2)
    top = float(chest.pos[..., 1].max())
    yoke = (chest.centres[:, 1] > top * .70) | ((np.abs(chest.centres[:, 0]) > 150) & (chest.centres[:, 1] > top * .56))
    chest.paint(YOKE, yoke, keep=.3)
    front = float(chest.pos[..., 2].max())
    crest = Soup.join([ring((0, 150, front * .97 + 10), 0, 46, JERSEY), ring((0, 150, front * .97 + 6), 44, 78, BAND),
                       ring((0, 150, front * .97 + 2), 76, 90, YOKE)])
    collar = kit.tube([(0, CHEST - 34, 8), (0, CHEST - 2, 0)], [(96, 88), (84, 78)], [BAND, YOKE], sides=8, caps=False, lit=(.2, .4))
    out["chest"] = Soup.join([crest, chest, collar])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = bands(ua.scaled(S * 1.12, UPPER / cid.length(7), S * 1.12).paint(JERSEY, keep=.4, hi=1.2),
               [(0.0, .22, YOKE), (.70, .86, BAND), (.86, 1.01, YOKE)])
    fa = bands(fa.scaled(S * 1.06, FORE / cid.length(8), S * 1.06).paint(JERSEY, keep=.4, hi=1.2),
               [(.62, .80, BAND), (.80, 1.01, YOKE)])
    hand = hand.scaled(S * 1.02).paint(skin, keep=.55)
    out["upper_l"], out["fore_l"], out["hand_l"] = ua, fa, hand
    out["upper_r"], out["fore_r"] = ua.mirrored(), fa.mirrored()
    out["hand_r"] = Soup.join([hand.mirrored(), finger(hand.mirrored(), skin)])
    th, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    out["thigh_l"] = th.scaled(S * 1.08, THIGH / cid.length(19), S * 1.08).paint(JEANS, keep=.5)
    out["shin_l"] = sh.scaled(S * .98, SHIN / cid.length(20), S * .98).paint(JEANS, keep=.5)
    out["foot_l"] = foot.scaled(S).paint(SNEAKER, keep=.5, lo=.7, hi=1.2)
    for part in ("thigh", "shin", "foot"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    return out


def finger(hand: Soup, skin) -> Soup:
    """The index finger, out straight past the fist: number one."""
    tip = float(hand.pos[..., 1].min())
    x = float(hand.pos[..., 0].mean())
    return kit.tube([(x - 6, tip + 26, 14), (x - 6, tip - 52, 14)], [15, 10], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))


def head() -> tuple[Soup, Soup, Soup, np.ndarray]:
    """Cid's face painted for the game, combed-back dark hair, polygon eyes and brows; his two mouths, each for its
    own bone. Returns the head, the shut mouth, the open one, his skin."""
    import jerry_ff7 as jf
    face = kit.Face(jaw=.04, nose=(.004, .002), strap=jf.HAIR_DARK, tone=(1.12, 1.12, 1.12))
    base = face.base
    # the paint: the face's own polygons, from the hairline to the jaw and back to in front of the ears
    skin, patch, brow_band = face.skin, face.patch(), kit.from_fp(jf.forehead(base))
    for part in (skin, patch, brow_band):
        c = part.centres
        on_face = (c[:, 2] > .052) & (c[:, 1] > -.012) & (np.abs(c[:, 0]) < .098)
        part.paint(PAINT_RED, on_face, keep=.5, lo=.6, hi=1.3)
    # green over the brow too: the forehead's lower row either side of the middle (the stills: two green wings)
    c = brow_band.centres
    brow_band.paint(PAINT_GREEN, (c[:, 1] < .156) & (np.abs(c[:, 0]) > .014), keep=.4, lo=.7, hi=1.25)
    hair = [kit.from_fp(jf.sideburns()), kit.from_fp(jf.hair())]

    def eye(side: int) -> Soup:
        # green over the socket and the brow, out to the temple, a dark edge under it
        green = face.shape([(3, 6), (30, 1), (58, 4), (63, 24), (50, 43), (30, 47), (12, 44), (2, 30)], PAINT_GREEN, .0034, side)
        edge = face.stroke([(2, 31), (12, 45), (30, 48), (50, 44), (63, 25)], 2.6, PAINT_LINE, .0046, side)
        white = face.shape([(12, 29), (19, 23), (29, 21), (40, 23), (49, 29), (40, 36.5), (29, 38.5), (19, 36.5)], WHITE, .0060, side)
        iris = face.shape([(24, 24.5), (30, 23), (35, 25.5), (36, 30), (33, 35), (27, 36), (23, 32)], IRIS, .0074, side)
        pupil = face.shape([(27.5, 27), (31.5, 27), (32.5, 30.5), (29.5, 32.5), (26.5, 30.5)], PUPIL, .0086, side)
        lid = face.stroke([(13, 30), (19, 24.5), (29, 22), (40, 24), (49, 29)], [1.8, 2.8, 3.2, 2.8, 1.6], LASH, .0090, side)
        brow = face.stroke([(5, 19), (17, 14.5), (31, 11.5), (44, 10.5), (54, 12.5)], [5.0, 5.6, 5.2, 4.2, 2.8], BROW, .0096, side)
        return Soup.join([brow, lid, pupil, iris, white, edge, green])

    # what lies on the face goes first (within one depth step the engine draws the polygon stored last first)
    parts = [face.both(eye), skin, patch, brow_band, *hair]
    at = np.asarray(jf.HEAD_AT, float) * 512 * S
    whole = Soup.join(parts).scaled(HEAD_K).moved(at)
    # the mouths: cell pixels (the mouth cell is 64 wide, the lips' line near y = 22)
    shut = Soup.join([
        face.stroke([(13, 23), (22, 22), (32, 22.5), (42, 22), (51, 23)], 2.4, PAINT_LINE, .0060, cell="mouth"),
        face.stroke([(26, 30.5), (38, 30.5)], 1.3, np.asarray(PAINT_RED) * .6, .0060, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    gape = [(7, 17), (19, 8), (32, 5.5), (45, 8), (57, 17), (54, 37), (45, 49), (32, 52), (19, 49), (10, 37)]
    wide = Soup.join([
        face.shape([(12, 16), (32, 10), (52, 16), (50, 22.5), (32, 18.5), (14, 22.5)], TEETH, .0100, cell="mouth"),         # upper teeth
        face.shape([(17, 41), (32, 44.5), (47, 41), (45, 47), (32, 49.5), (19, 47)], TEETH, .0100, cell="mouth"),           # lower
        face.shape([(20, 35), (32, 31), (44, 35), (42, 42), (32, 44), (22, 42)], TONGUE, .0090, cell="mouth"),
        face.shape(gape, MOUTH, .0070, cell="mouth"),
        face.stroke(gape + gape[:1], 2.2, LIP, .0064, cell="mouth"),
    ]).scaled(HEAD_K).moved(at)
    pivot = np.asarray(PIVOT, float)
    return whole, shut.moved(-pivot), wide.moved(-pivot), base


def parts() -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    whole, shut, wide, base = head()
    out = body(cid, np.clip(np.asarray(base) * 1.02, 0, 255))
    out["head"], out["mouth_shut"], out["mouth_yell"] = whole, shut, wide
    out = {k: v.scaled(U) for k, v in out.items()}
    return out, {"ff7_source": "CID", "scale": S * U, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

SHOWN, HIDDEN = np.eye(3), kit.ry(180)


def ff7_root() -> list[np.ndarray]:
    """The root's path in FF7's clip (the figure's frame): down the shaft of light."""
    model, _ = kit.creature(FILE)
    return [kit.FLIP @ np.asarray(pos, float) for pos, _ in model.clips()[0][0][1].frames]


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    """An upper arm from hanging: `roll` out to the side, `pitch` forward (negative) or back, `yaw` round
    the body, `twist` about its own length (which way the elbow folds)."""
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# key poses: part -> (pitch, yaw, roll[, twist]) degrees. Left is +X; the right arm's roll and yaw mirror the left's.
LEGS = {"thigh_l": (-8, 0, 7), "shin_l": (18, 0, 0), "foot_l": (26, 0, 0), "thigh_r": (-2, 0, -7), "shin_r": (10, 0, 0), "foot_r": (24, 0, 0)}
# fists over his head (the two key poses the pumping goes between)
UP_A = {"belly": (-2, 0, 0), "chest": (-6, 0, 0), "head": (-8, 0, 0),
        "upper_l": (0, 0, 150, 90), "fore_l": (-30, 0, 0), "hand_l": (0, 0, 0),
        "upper_r": (0, 0, -118, -90), "fore_r": (-84, 0, 0), "hand_r": (0, 0, 0), **LEGS}
UP_B = {**UP_A, "upper_l": (0, 0, 118, 90), "fore_l": (-84, 0, 0), "upper_r": (0, 0, -150, -90), "fore_r": (-30, 0, 0)}
# into the lens: the chest turned to FF7's closest camera (on his left), the head out on its neck, fists up by his ears
LENS = {"belly": (6, 18, 0), "chest": (10, 22, 0), "head": (-8, 22, 0),
        "upper_l": (-10, 0, 100, 90), "fore_l": (-104, 0, 0), "hand_l": (0, 0, 0),
        "upper_r": (-10, 0, -100, -90), "fore_r": (-104, 0, 0), "hand_r": (0, 0, 0), **LEGS}
# at the camera above: head right back, fists up
SKYWARD = {**UP_A, "belly": (-6, 0, 0), "chest": (-12, 0, 0), "head": (-46, 0, 0),
           "upper_l": (0, 0, 136, 90), "fore_l": (-52, 0, 0), "upper_r": (0, 0, -136, -90), "fore_r": (-52, 0, 0)}
# pounding the glass: fists up by the shoulders, then one out flat against it (left, then right)
POUND_L = {"belly": (8, 8, 0), "chest": (10, 14, 0), "head": (-4, -10, 0),
           "upper_l": (-84, 0, 14, 0), "fore_l": (-10, 0, 0), "hand_l": (0, 0, 0),
           "upper_r": (-40, 0, -40, 0), "fore_r": (-120, 0, 0), "hand_r": (0, 0, 0), **LEGS}
POUND_R = {**POUND_L, "belly": (8, -8, 0), "chest": (10, -14, 0), "head": (-4, 10, 0),
           "upper_l": (-40, 0, 40, 0), "fore_l": (-120, 0, 0), "upper_r": (-84, 0, -14, 0), "fore_r": (-10, 0, 0)}
# number one: the right arm straight up, one finger; the left fist on his hip
ONE = {"belly": (-2, 0, 0), "chest": (-10, 0, 0), "head": (-22, 0, 0),
       "upper_l": (6, 0, 36, -30), "fore_l": (-96, 0, 0), "hand_l": (0, 0, 0),
       "upper_r": (-6, 0, -168, 0), "fore_r": (-6, 0, 0), "hand_r": (0, 0, 0), **LEGS}
# both fists on the glass
SLAM_BACK = {"belly": (-8, 0, 0), "chest": (-14, 0, 0), "head": (-6, 0, 0),
             "upper_l": (10, 0, 112, 90), "fore_l": (-96, 0, 0), "hand_l": (0, 0, 0),
             "upper_r": (10, 0, -112, -90), "fore_r": (-96, 0, 0), "hand_r": (0, 0, 0), **LEGS}
SLAM = {"belly": (16, 0, 0), "chest": (20, 0, 0), "head": (-18, 0, 0),
        "upper_l": (-88, 0, 10, 0), "fore_l": (-8, 0, 0), "hand_l": (0, 0, 0),
        "upper_r": (-88, 0, -10, 0), "fore_r": (-8, 0, 0), "hand_r": (0, 0, 0), **LEGS}
KEYS = [(0, UP_A), (6, UP_B), (12, UP_A), (18, UP_B), (24, UP_A), (30, UP_B), (36, UP_A), (40, UP_A), (45, LENS), (54, LENS),
        (58, SKYWARD), (62, SKYWARD), (66, POUND_R), (69, POUND_L), (72, POUND_R), (75, POUND_L), (78, POUND_R), (80, POUND_R),
        (87, ONE), (122, ONE), (126, SLAM_BACK), (129, SLAM), (132, SLAM_BACK), (135, SLAM), (139, SLAM),
        (146, UP_A), (152, UP_B), (158, UP_A), (164, UP_B)]
# FF7's camera is aimed at Shiva, and its close shots at her face, so his face is kept where hers is in every frame
# (`ff7_face`: about 377 units above her root and over it; his hips hang lower than hers for it). PUSH moves it from
# there (left, up, forward): right up into the closest camera while he yells into it
PUSH = [(0, (0, 0, 0)), (41, (0, 0, 0)), (46, (62, 22, 34)), (53, (62, 22, 34)), (57, (0, 10, 0)), (164, (0, 10, 0))]
EYES = (0.0, 0.09, 0.15)                          # the middle of his face from the neck joint, the face's metres
# when the open mouth shows: into the lens and up at the camera above; the chant; the last cheer
YELLS = ((43, 63), (88, 141), (147, 164))


def pose_at(f: int) -> dict[str, tuple]:
    out = {}
    for n in UP_A:
        out[n] = kit.keyed([(k, (p[n] + (0,) * 4)[:4]) for k, p in KEYS], f)
    return out


def ff7_face() -> list[np.ndarray]:
    """Where Shiva's face is from her root in each frame of FF7's clip (the figure's frame): the middle of the
    textured polygons on her head bone."""
    model, _ = kit.creature(FILE)
    tex = np.array([[q for q, _ in t] for g, _, t in model.skeleton.bones[2].mesh.triangles() if g == "tex"], float).reshape(-1, 3)
    out = []
    for pos, rots in model.clips()[0][0][1].frames:
        m = model.skeleton.rest(rots, pos)[2]
        out.append(kit.FLIP @ ((tex @ m[:3, :3].T).mean(0) + m[:3, 3] - np.asarray(pos, float)))
    return out


def performance(root: list[np.ndarray]):
    hers = ff7_face()

    def at(f: int):
        p = pose_at(f)
        yelling = any(a <= f <= b for a, b in YELLS)
        shake = (1 if f % 2 else -1) * (1.0 if yelling else 0.0)       # the head shakes with the yell: every other frame
        chant = 5 * math.sin(f * math.tau / 8) if 88 <= f <= 122 else 0.0      # the raised arm beats time
        pose = {
            "belly": turn(*p["belly"][:3]),
            "chest": turn(p["chest"][0], p["chest"][1] + .8 * shake, p["chest"][2]),
            "head": turn(p["head"][0] + 1.5 * shake, p["head"][1] + 2.5 * shake, 1.5 * shake),
        }
        for side in ("l", "r"):
            u = p["upper_" + side]
            pose["upper_" + side] = arm(u[0], u[1], u[2] + (chant if side == "r" else 0), u[3])
            for part in ("fore_", "hand_", "thigh_", "shin_", "foot_"):
                pose[part + side] = turn(*p[part + side][:3])
            pose["foot_" + side] = pose["foot_" + side] @ turn(4 * kit.wobble(f, .8, 2.0 if side == "l" else 5.0))
        pose["mouth_shut"], pose["mouth_yell"] = (HIDDEN, SHOWN) if yelling else (SHOWN, HIDDEN)
        r, j = HUMAN.fk(pose)["head"]
        face = j + r @ (np.asarray(EYES) * HEAD_K * U)
        k = min(f, len(root) - 1)
        return pose, root[k] + hers[k] + kit.keyed(PUSH, f) - face
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    perf = performance(ff7_root())
    kit.shade_clothing(meshes, "pelvis", "belly", "chest")
    return kit.build(FILE, HUMAN, BIND, meshes, {0: (perf, FRAMES)}, out,
                     {"recipe": "mod/graphics/source/models/face_painter.py", "cameo": "Face Painter", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/face-painter)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/shiva/)")
    a = ap.parse_args()
    out = (a.out / "SIVA.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    chk = kit.check(FILE, out)
    print(kit.report_json(chk))
    if a.cards:
        kit.cards(out, CARDS, "face-painter", "Face Painter (Shiva's summon, SIVA)", "anim00", 24, [24, 50, 69, 100, 129], (4, 5, 11), [70, 100])
    if a.sheet:
        kit.preview(out, out.with_name("SIVA-close.png"), frames=[24, 50, 69, 100, 129], yaws=(0, 35, 90, 180), size=(280, 340),
                    close=True, title="Face Painter (SIVA): fists up, into the lens, the glass, number one, both fists")
        kit.preview(out, out.with_name("SIVA-head.png"), frames=[70, 100], yaws=(0, 35, 90, 180), size=(300, 300),
                    only=(4, 5, 11), title="Face Painter (SIVA): the head, shut and yelling")


if __name__ == "__main__":
    main()

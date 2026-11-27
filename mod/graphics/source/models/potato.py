"""Potato: the figure a party member becomes under FF7's Frog status (T286; replaces T248's Shrinkage).

    uv run python mod/graphics/source/models/potato.py            # mod/models/frog/FROG.glb
    uv run python mod/graphics/source/models/potato.py --out DIR --sheet
    uv run python mod/graphics/source/models/potato.py --cards    # and the review cards

Mikola, 2026-11-13, on the conditions: the names "need to be short, snappy, stupid and sophmoric";
"think outside the box ... really really dumb interpretations of these states". Frog is Potato: the
party member turns into a potato. A couch potato, if anyone asks.

FF7 turns the afflicted party member into a small green frog, the same frog for all nine. Here it
is the same potato for all nine: a lumpy brown russet standing upright on two stubby legs, two
stub arms out at its sides, big round polygon eyes (the pupils not quite pointing the same way),
a dopey open mouth, a few dark potato eyes in its skin and a green sprout on top. It rocks from
side to side while it waits, waddles, bonks the enemy with its whole body, and when it is KO'd it
falls flat on its back with its legs in the air.

Where it goes (src/fs7/partyfrog.py, docs/FORMATS.md "The party's frog"): a battle-model container
inside BATTLE.X, 17,724 bytes for the skeleton and all twenty clips together, and it cannot move.

Built with cameo_kit.py on the frog's own skeleton (21 bones: FF7's Touch Me; docs/RIGS.md):

* bone 1 carries a small dark hip block hidden in the potato's bottom; 2 the potato (the waist
  joint is at its bottom, so a turn of the torso rocks the whole potato on its base); 3 the face
  and the sprout, its joint at the potato's middle, so when the head turns the eyes slide over the
  skin (a potato looking round); 6-8 and 11-13 the arms, 15-17 and 19-21 the legs. Bones 4-5 and
  9-10 reach from the waist to the shoulders, 14 and 18 from the root to the hips.
* the skin is a latitude-longitude grid over an egg with a few slow bumps in it (deterministic,
  `lump`), each corner shaded the way FF7 bakes light into a body. The face is polygons on that
  skin: nothing painted.
* every clip slot the frog's scripts play gets a clip of FF7's frame count, the root's path over
  the ground FF7's own (the scripts move the fighter with it).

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
from cameo_kit import DOWN, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FILE = "FROG"
OUT = ROOT / "mod" / "models" / "frog" / "FROG.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "potato" / "battle" / "FROG"

# stored colours, sRGB (the battle engine's light lifts them)
SKIN = (150, 102, 58)                            # russet
SPOT = (88, 56, 30)                              # the potato's own eyes
LIMB = (168, 120, 70)                            # arms and legs: the same potato, a shade lighter (they read against it)
WHITE, PUPIL, MOUTH = (232, 228, 214), (16, 10, 6), (62, 20, 16)
SPROUT, LEAF = (120, 168, 70), (84, 146, 52)
SOLE = (146, 103, 62)                            # lit russet bottoms, visible in the hop and KO

# -- the measures (design units, scaled by SIZE below; the pelvis is the root) ---------------------
HIP = 40.0
THIGH, SHIN, ANKLE = 44.0, 40.0, 16.0
WAIST = 12.0                                     # the pelvis joint to the potato's base
BODY_C = np.array([0.0, 110.0, 0.0])             # the potato's middle in the torso's frame
BODY_R = np.array([96.0, 122.0, 80.0])           # its half-width, half-height, half-depth
TORSO = float(BODY_C[1])                         # the waist to the head joint (the potato's middle)
SHOULDER = (98.0, 100.0, 6.0)                    # the left shoulder in the torso's frame (just out of the skin)
UPPER, FORE = 50.0, 44.0
STUB = 8.0

SIZE = 1.3                                       # everything above, scaled into the model: about 30 px tall in battle


def mu(*v: float) -> tuple[float, ...]:
    """Design units -> model units."""
    return tuple(SIZE * x for x in v)


_SH = mu(*SHOULDER)
HUMAN = kit.Human({
    "pelvis": Part(None, (0, 0, 0)),
    "torso": Part("pelvis", mu(0, WAIST, 0)),
    "head": Part("torso", mu(0, TORSO, 0)),
    "upper_l": Part("torso", _SH),
    "fore_l": Part("upper_l", mu(0, -UPPER, 0)),
    "hand_l": Part("fore_l", mu(0, -FORE, 0)),
    "upper_r": Part("torso", (-_SH[0], _SH[1], _SH[2])),
    "fore_r": Part("upper_r", mu(0, -UPPER, 0)),
    "hand_r": Part("fore_r", mu(0, -FORE, 0)),
    "thigh_l": Part("pelvis", mu(HIP, 0, 0)),
    "shin_l": Part("thigh_l", mu(0, -THIGH, 0)),
    "foot_l": Part("shin_l", mu(0, -SHIN, 0)),
    "thigh_r": Part("pelvis", mu(-HIP, 0, 0)),
    "shin_r": Part("thigh_r", mu(0, -THIGH, 0)),
    "foot_r": Part("shin_r", mu(0, -SHIN, 0)),
})
PARTS = tuple(HUMAN.parts)

_REACH = float(np.linalg.norm(_SH))


def _len(x: float) -> int:
    return -int(round(SIZE * x))


BIND = kit.Binding(
    carry={
        1: ("pelvis", UP), 2: ("torso", UP), 3: ("head", UP),
        6: ("upper_l", DOWN), 7: ("fore_l", DOWN), 8: ("hand_l", DOWN),
        11: ("upper_r", DOWN), 12: ("fore_r", DOWN), 13: ("hand_r", DOWN),
        15: ("thigh_l", DOWN), 16: ("shin_l", DOWN), 17: ("foot_l", DOWN),
        19: ("thigh_r", DOWN), 20: ("shin_r", DOWN), 21: ("foot_r", DOWN),
    },
    aim={14: ("pelvis", mu(HIP, 0, 0)), 18: ("pelvis", mu(-HIP, 0, 0))},
    ik=[((4,), (5,), "torso", _SH, (0, 0, -1)),
        ((9,), (10,), "torso", (-_SH[0], _SH[1], _SH[2]), (0, 0, -1))],
    lengths={1: _len(WAIST), 2: _len(TORSO), 4: -int(round(_REACH - SIZE * STUB)), 5: _len(STUB),
             9: -int(round(_REACH - SIZE * STUB)), 10: _len(STUB), 6: _len(UPPER), 7: _len(FORE), 11: _len(UPPER),
             12: _len(FORE), 14: _len(HIP), 18: _len(HIP), 15: _len(THIGH), 16: _len(SHIN), 19: _len(THIGH), 20: _len(SHIN)},
)


# -- facets ------------------------------------------------------------------------------------

LIGHT = kit.unit((0.3, 0.8, 0.55))


def lit(colour, normal, lo: float = .66, hi: float = 1.16) -> np.ndarray:
    """A corner's stored colour: light from above and in front, as FF7 bakes it into a body."""
    n = kit.unit(normal)
    return np.clip(np.asarray(colour, float) * (lo + (hi - lo) * float(np.clip(n @ LIGHT * .5 + .5, 0, 1))), 0, 255)


def flat(points, colour, away, shade: float = 1.0) -> Soup:
    """One flat polygon (a fan over `points` in order), facing away from `away`."""
    q = [np.asarray(x, float) for x in points]
    tris = [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]
    return kit.facets(tris, np.clip(np.asarray(colour, float) * shade, 0, 255), away)


def loft(rings, sides: int, top: bool = False, bottom: bool = False, phase: float = 0.0) -> Soup:
    """Rings (x, y, z, rx, rz, colour) joined by quads, corners shaded by where they face; `top` / `bottom` close the
    first / last ring."""
    pts, nrm = [], []
    for i, ring in enumerate(rings):
        x, y, z, rx, rz = ring[:5]
        a0, a1 = rings[max(i - 1, 0)], rings[min(i + 1, len(rings) - 1)]
        slope = ((a1[3] + a1[4]) - (a0[3] + a0[4])) / 2 / (a1[1] - a0[1]) if a1[1] != a0[1] else 0.0
        angs = [phase + math.tau * k / sides for k in range(sides)]
        pts.append([np.array([x + rx * math.sin(a), y, z + rz * math.cos(a)]) for a in angs])
        nrm.append([kit.unit([math.sin(a) * rz, -slope * math.hypot(rx, rz) * .7, math.cos(a) * rx]) for a in angs])
    tris, cols = [], []
    for i in range(len(rings) - 1):
        for k in range(sides):
            j = (k + 1) % sides
            quad = [(i, k), (i, j), (i + 1, j), (i + 1, k)]
            c = [lit(rings[r][5], nrm[r][s]) for r, s in quad]
            q = [pts[r][s] for r, s in quad]
            tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            cols += [(c[0], c[1], c[2]), (c[0], c[2], c[3])]
    falls = rings[0][1] > rings[-1][1]
    for flag, i, n in ((top, 0, UP if falls else DOWN), (bottom, len(rings) - 1, DOWN if falls else UP)):
        if flag:
            c = lit(rings[i][5], n)
            for k in range(1, sides - 1):
                tris.append((pts[i][0], pts[i][k], pts[i][k + 1]))
                cols.append((c, c, c))
    mid = np.mean([r[:3] for r in rings], axis=0)
    return kit.facets(tris, np.array(cols), mid)


# -- the potato --------------------------------------------------------------------------------

LATS = (0.0, 26.0, 52.0, 78.0, 102.0, 128.0, 154.0, 180.0)   # degrees from the top
LONS = 10                                                     # points round each ring


def lump(d: np.ndarray) -> float:
    """How far out the skin is in direction `d` (a unit vector of the potato's frame), as a share of the egg: a few
    slow bumps that never line up, and the top end a little narrower than the bottom (a russet stands on its fat
    end)."""
    x, y, z = d
    th, ph = math.acos(float(np.clip(y, -1, 1))), math.atan2(x, z)
    return (1.0 + .065 * math.sin(2 * th + .7) * math.cos(3 * ph + .4) + .05 * math.sin(3 * th + 1.9 * ph + 1.1)
            + .04 * math.cos(5 * ph - 2 * th) - .05 * max(y, 0.0))


def skin(d) -> np.ndarray:
    """The point of the skin in direction `d` from the potato's middle (torso frame)."""
    d = kit.unit(d)
    e = d / BODY_R
    r = 1.0 / math.sqrt(float(e @ e))                         # where the ray leaves the egg
    return BODY_C + d * r * lump(d)


def toward(lat: float, lon: float) -> np.ndarray:
    """The direction at `lat` degrees from the top, `lon` degrees round from the front (+Z) towards its left (+X)."""
    a, b = math.radians(lat), math.radians(lon)
    return np.array([math.sin(a) * math.sin(b), math.cos(a), math.sin(a) * math.cos(b)])


def on_skin(lat: float, lon: float, out: float = 0.0) -> np.ndarray:
    """A point `out` units above the skin at (lat, lon)."""
    d = toward(lat, lon)
    p = skin(d)
    return p + kit.unit(p - BODY_C) * out


def body() -> Soup:
    """The potato's skin: a grid over the lumpy egg, poles at the top and the bottom; the potato's own dark eyes on it
    (small flat diamonds just above the skin; stored first: within one depth step the engine draws the polygon stored
    last first)."""
    grid = [[skin(toward(lat, 360.0 * k / LONS + (lat % 52) * .35)) for k in range(LONS)] for lat in LATS[1:-1]]
    top, bot = skin(UP), skin(DOWN)

    def shade(p):
        return lit(SKIN, p - BODY_C)

    tris, cols = [], []
    for k in range(LONS):
        j = (k + 1) % LONS
        a, b = grid[0][k], grid[0][j]
        tris.append((top, a, b))
        cols.append((shade(top), shade(a), shade(b)))
        a, b = grid[-1][k], grid[-1][j]
        tris.append((bot, b, a))
        cols.append((shade(bot), shade(b), shade(a)))
        for i in range(len(grid) - 1):
            q = (grid[i][k], grid[i][j], grid[i + 1][j], grid[i + 1][k])
            tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            cols += [(shade(q[0]), shade(q[1]), shade(q[2])), (shade(q[0]), shade(q[2]), shade(q[3]))]
    shell = kit.facets(tris, np.array(cols), BODY_C)
    spots = []
    for lat, lon, s in ((60, 120, 7), (112, -150, 8), (138, 70, 6), (40, -100, 6), (96, 175, 7), (126, -42, 6)):
        c = on_skin(lat, lon, 2.0)
        n = kit.unit(c - BODY_C)
        u = kit.unit(np.cross(n, UP if abs(n[1]) < .9 else (1, 0, 0)))
        v = np.cross(n, u)
        spots.append(flat([c + u * s, c + v * s * .7, c - u * s, c - v * s * .7], lit(SPOT, n), BODY_C))
    return Soup.join([*spots, shell])


def pelvis() -> Soup:
    """Rounded russet underside. The rim overlaps the belly and both moving hip joints."""
    return loft([(0, WAIST + 16, 0, 40, 33, SKIN), (0, 1, 0, 56, 40, SKIN),
                 (0, -17, 1, 30, 24, LIMB)], 6, top=True, bottom=True, phase=math.tau / 12)


EYE_LAT, EYE_LON = 50.0, 24.0                    # where the eyes sit on the skin: high on the front, wide enough apart that one shows from the side


def head() -> Soup:
    """The face and the sprout, in the head's frame (its joint at the potato's middle): big round eyes, the pupils not
    quite pointing the same way, a dopey open mouth, and a sprout of two leaves on top."""
    out = []
    c = BODY_C

    def ring(lat, lon, rx, ry, out_, sides=8):
        """`sides` points round (lat, lon) on the skin, rx degrees across and ry up and down."""
        return [on_skin(lat - ry * math.cos(math.tau * k / sides), lon + rx * math.sin(math.tau * k / sides), out_) - c
                for k in range(sides)]

    for sx, look in ((1, (-3.0, 2.5)), (-1, (2.0, 4.5))):    # the pupils: one up and in, one down a bit
        lon = sx * EYE_LON
        out.append(flat(ring(EYE_LAT, lon, 16.0, 18.0, 6.5), WHITE, (0, 0, 0)))
        out.append(flat(ring(EYE_LAT + look[1], lon + sx * look[0], 7.0, 8.0, 8.5, 6), PUPIL, (0, 0, 0)))
    # the mouth: a D lying on its back, open, under the eyes
    m = [on_skin(76.0 + 10 * math.sin(math.pi * k / 6), 15.0 * math.cos(math.pi * k / 6), 3.5) - c for k in range(7)]
    out.append(flat(m, MOUTH, (0, 0, 0)))
    # the sprout: a stalk up from the top of the potato and two leaves off it
    base = skin(UP) - c + (0, -6, 0)
    tip = base + (6, 40, 0)
    stalk = kit.facets([(base + (-5, 0, 3), base + (5, 0, 3), tip), (base + (5, 0, 3), base + (0, 0, -6), tip),
                        (base + (0, 0, -6), base + (-5, 0, 3), tip)],
                       np.array([[lit(SPROUT, (0, .3, 1))] * 3, [lit(SPROUT, (1, .3, -.5))] * 3, [lit(SPROUT, (-1, .3, -.5))] * 3]),
                       base + (0, 20, 0))
    leaves = []
    for sx in (1, -1):
        at = base + (3 + sx * 2, 28, 0)
        leaf = [at, at + (sx * 14, 12, 6), at + (sx * 26, 8, 2), at + (sx * 14, 2, -4)]
        leaves += [flat(leaf, LEAF, at + (0, -20, 0), 1.08), flat(leaf, LEAF, at + (0, 20, 0), .85)]     # both sides
    return Soup.join([*out, *leaves, stalk])


def limb(length: float, r0: float, r1: float, colour, sides: int = 5,
         phase: float = 0.0) -> Soup:
    """A part hanging down from its joint: `r0` at the joint, `r1` at the far end."""
    return loft([(0, 4.0, 0, r0, r0, colour), (0, -length - 3.0, 0, r1, r1, colour)], sides, top=True, bottom=True, phase=phase)


def hand() -> Soup:
    """A round little mitten."""
    return loft([(0, 4, 0, 12, 10, LIMB), (0, -10, 1, 15, 11, LIMB), (0, -22, 2, 9, 7, LIMB)], 5, top=True, bottom=True)


def foot() -> Soup:
    """The ankle at the origin, the sole ANKLE below it, a fat round toe forward."""
    return loft([(0, 4, 4, 14, 14, LIMB), (0, -ANKLE + 4, 14, 20, 26, LIMB), (0, -ANKLE, 16, 19, 25, SOLE)], 6, top=True,
                bottom=True)


def parts() -> tuple[dict[str, Soup], dict]:
    out = {"pelvis": pelvis(), "torso": body(), "head": head()}
    ua, fa, ha = limb(UPPER, 13, 11, LIMB, 5), limb(FORE, 11, 10, LIMB, 5), hand()
    th, sh, ft = limb(THIGH, 19, 16, LIMB, 5, phase=math.tau / 10), limb(SHIN, 16, 14, LIMB, 5, phase=math.tau / 10), foot()
    for side, mirror in (("l", False), ("r", True)):
        for name, s in (("upper", ua), ("fore", fa), ("hand", ha), ("thigh", th), ("shin", sh), ("foot", ft)):
            out[f"{name}_{side}"] = s.mirrored() if mirror else s
    out = {name: soup.scaled(SIZE) for name, soup in out.items()}
    return out, {"parts": {name: len(v) for name, v in out.items()}}


# -- poses -------------------------------------------------------------------------------------
# A pose is {part: its rotation in its parent's frame}. `P` writes one from degrees (cameo_kit.turn: pitch, yaw,
# roll; an upper arm also turns about its own length). Pitch < 0 swings a limb forward and up; roll < 0 takes the
# left arm out to the side (> 0 the right).

def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    """An upper arm's turn; the roll's sign is the one that takes a left arm out when < 0 (cameo_kit's is the other)."""
    return turn(pitch, yaw, -roll) @ kit.ry(twist)


def P(base: dict | None = None, **angles) -> dict:
    out = {n: np.eye(3) for n in PARTS} if base is None else dict(base)
    for n, v in angles.items():
        out[n] = arm(*v) if n.startswith("upper") else turn(*v)
    return out


def _quat(m: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    return np.array([w, math.copysign(x, m[2, 1] - m[1, 2]), math.copysign(y, m[0, 2] - m[2, 0]), math.copysign(z, m[1, 0] - m[0, 1])])


def _matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    qa, qb = _quat(a), _quat(b)
    d = float(qa @ qb)
    if d < 0:
        qb, d = -qb, -d
    if d > .9995:
        return _matrix(qa + (qb - qa) * t)
    w = math.acos(d)
    return _matrix((math.sin((1 - t) * w) * qa + math.sin(t * w) * qb) / math.sin(w))


def keyed(keys: list[tuple[float, dict]], f: float) -> dict:
    """The pose at frame `f` from (frame, pose) keys, eased from each to the next."""
    if f <= keys[0][0]:
        return dict(keys[0][1])
    for (f0, p0), (f1, p1) in zip(keys, keys[1:]):
        if f <= f1:
            t = kit.ease((f - f0) / max(f1 - f0, 1e-9))
            return {n: slerp(p0[n], p1[n], t) for n in PARTS}
    return dict(keys[-1][1])


ARMS = dict(upper_l=(-10, 0, -50, 0), fore_l=(-30, 0, 0), upper_r=(-10, 0, 50, 0), fore_r=(-30, 0, 0))
LEGS = dict(thigh_l=(-8, 0, -4), shin_l=(12, 0, 0), thigh_r=(-8, 0, 4), shin_r=(12, 0, 0))
STAND = P(**ARMS, **LEGS)
SQUAT = P(torso=(10, 0, 0), upper_l=(-30, 0, -50, 0), fore_l=(-40, 0, 0), upper_r=(-30, 0, 50, 0), fore_r=(-40, 0, 0),
          thigh_l=(-60, 0, -10), shin_l=(100, 0, 0), thigh_r=(-60, 0, 10), shin_r=(100, 0, 0))
TUCK = P(torso=(-6, 0, 0), upper_l=(-10, 0, -80, 0), fore_l=(-30, 0, 0), upper_r=(-10, 0, 80, 0), fore_r=(-30, 0, 0),
         thigh_l=(-80, 0, -8), shin_l=(110, 0, 0), thigh_r=(-80, 0, 8), shin_r=(110, 0, 0))
BONK_BACK = P(torso=(-24, 0, 0), head=(-6, 0, 0), upper_l=(30, 0, -60, 0), fore_l=(-20, 0, 0), upper_r=(30, 0, 60, 0),
              fore_r=(-20, 0, 0), thigh_l=(-50, 0, -8), shin_l=(70, 0, 0), thigh_r=(-50, 0, 8), shin_r=(70, 0, 0))
BONK = P(torso=(58, 0, 0), head=(-10, 0, 0), upper_l=(50, 0, -40, 0), fore_l=(-10, 0, 0), upper_r=(50, 0, 40, 0),
         fore_r=(-10, 0, 0), thigh_l=(30, 0, -6), shin_l=(20, 0, 0), thigh_r=(30, 0, 6), shin_r=(20, 0, 0))
RECOIL = P(torso=(-22, 0, 8), head=(-8, 14, 0), upper_l=(-60, 0, -100, 0), fore_l=(-10, 0, 0), upper_r=(-60, 0, 100, 0),
           fore_r=(-10, 0, 0), thigh_l=(-40, 0, -14), shin_l=(50, 0, 0), thigh_r=(-4, 0, 10), shin_r=(10, 0, 0))
ARMS_UP = P(torso=(-6, 0, 0), head=(-4, 0, 0), upper_l=(-20, 0, -145, 0), fore_l=(-10, 0, 0), upper_r=(-20, 0, 145, 0),
            fore_r=(-10, 0, 0), thigh_l=(-4, 0, -6), shin_l=(8, 0, 0), thigh_r=(-14, 0, 6), shin_r=(26, 0, 0))
GATHER = P(torso=(14, 0, 0), head=(4, 0, 0), upper_l=(-70, 0, -10, 0), fore_l=(-50, 0, 0), upper_r=(-70, 0, 10, 0),
           fore_r=(-50, 0, 0), thigh_l=(-40, 0, -10), shin_l=(64, 0, 0), thigh_r=(-40, 0, 10), shin_r=(64, 0, 0))
TOSS_BACK = P(STAND, torso=(-6, 0, 0), upper_r=(40, 0, 30, 0), fore_r=(-30, 0, 0))
TOSS = P(STAND, torso=(8, 0, 0), upper_r=(-100, 0, 20, 0), fore_r=(-10, 0, 0))
LOB_BACK = P(STAND, torso=(-14, 0, 0), upper_r=(-160, 0, 20, 0), fore_r=(-70, 0, 0))
LOB = P(STAND, torso=(14, 0, 0), upper_r=(-80, 0, 16, 0), fore_r=(-6, 0, 0))
DODGE = P(torso=(-8, 0, -24), head=(0, -20, 10), upper_l=(-20, 0, -90, 0), fore_l=(-30, 0, 0), upper_r=(-20, 0, 70, 0),
          fore_r=(-30, 0, 0), thigh_l=(-60, 0, -14), shin_l=(80, 0, 0), thigh_r=(-6, 0, 18), shin_r=(10, 0, 0))
# KO: flat on its back, legs straight up, arms flopped out
DOWN_POSE = P(upper_l=(-90, 0, -70, 0), fore_l=(-10, 0, 0), upper_r=(-90, 0, 70, 0), fore_r=(-10, 0, 0),
              thigh_l=(-96, 0, -12), shin_l=(4, 0, 0), foot_l=(-30, 0, 0), thigh_r=(-84, 0, 10), shin_r=(8, 0, 0),
              foot_r=(-30, 0, 0), head=(0, 0, 0))
DOWN_POSE["pelvis"] = kit.rx(-90)


def waddle(a: float, roll: float, lean: float = 6.0, head=(0, 0, 0)) -> dict:
    """A step: the left foot lifted by `a` (> 0) or the right (< 0), the potato rolled `roll` degrees onto the other."""
    l, r = max(a, 0.0), max(-a, 0.0)
    return P(torso=(lean, 0, roll), head=head,
             upper_l=(-10 + 30 * r - 20 * l, 0, -50, 0), fore_l=(-30, 0, 0), upper_r=(-10 + 30 * l - 20 * r, 0, 50, 0), fore_r=(-30, 0, 0),
             thigh_l=(-8 - 50 * l, 0, -4), shin_l=(12 + 60 * l, 0, 0), thigh_r=(-8 - 50 * r, 0, 4), shin_r=(12 + 60 * r, 0, 0))


def kit_pose(p: dict, flat_feet: bool) -> dict:
    pose = dict(p)
    if flat_feet:
        pose["world:foot_l"] = pose["world:foot_r"] = np.eye(3)
    return pose


_POINTS: dict[str, np.ndarray] = {}


def lowest(pose: dict) -> float:
    """The lowest point (figure frame, the pelvis at the origin) of the posed figure."""
    if not _POINTS:
        for n, s in parts()[0].items():
            _POINTS[n] = np.unique(np.rint(s.pos.reshape(-1, 3)), axis=0)
    fig = HUMAN.fk(pose)
    return min(float((_POINTS[n] @ r.T + j)[:, 1].min()) for n, (r, j) in fig.items())


_FF7_ROOT: dict[int, list] = {}


def ff7_root(slot: int) -> list[np.ndarray]:
    """FF7's root path in that clip (FF7 model space: y down, -z forward)."""
    if not _FF7_ROOT:
        model, _ = kit.creature(FILE)
        for s, (_, clip) in model.clips()[0].items():
            _FF7_ROOT[s] = [np.asarray(pos, float) for pos, _ in clip.frames]
    return _FF7_ROOT[slot]


FRAMES = {0: 24, 1: 14, 2: 2, 3: 4, 4: 14, 5: 44, 6: 8, 7: 8, 10: 5, 11: 14, 12: 18, 13: 14, 14: 28, 15: 9, 16: 8, 17: 4,
          18: 11, 19: 1, 20: 2, 21: 2}
FF7_Y = -119.0                                    # the height of FF7's root when the frog stands in place
ROCK = 7.0                                        # the idle's roll each way (degrees)


def performance(slot: int):
    n = FRAMES[slot]

    def at(f: int):
        t = f / max(n - 1, 1)
        flat_feet, lift = True, None
        if slot == 0:                                          # idle: rocking side to side, the eyes going round
            w = math.tau * f / n
            p = P(STAND, torso=(2, 0, ROCK * math.sin(w)), head=(0, 18 * math.sin(2 * w + .6), 0),
                  upper_l=(-10, 0, -50 + 10 * math.sin(w), 0), upper_r=(-10, 0, 50 + 10 * math.sin(w), 0))
        elif slot == 1:                                        # hurt: knocked back, arms flung up, then back
            p = keyed([(0, RECOIL), (3, RECOIL), (11, STAND), (13, STAND)], f)
            flat_feet = f > 5
        elif slot == 2:                                        # the attack: down
            p = keyed([(0, STAND), (1, SQUAT)], f)
        elif slot == 3:                                        # in the air, legs up
            p = TUCK
            flat_feet = False
        elif slot == 4:                                        # the hit: it bonks the enemy with its whole self
            p = keyed([(0, TUCK), (3, BONK_BACK), (6, BONK), (9, BONK), (13, TUCK)], f)
            flat_feet = False
        elif slot == 20:                                       # after it: coming down
            p = keyed([(0, TUCK), (1, SQUAT)], f)
            flat_feet = False
        elif slot == 21:                                       # back in place
            p = keyed([(0, SQUAT), (1, STAND)], f)
        elif slot == 5:                                        # victory: hopping, arms up and waving, 4 times round
            w = math.tau * 4 * f / n
            p = P(ARMS_UP, torso=(-6, 0, 8 * math.sin(w)), upper_l=(-20, 0, -145 - 20 * math.sin(w), 0),
                  upper_r=(-20, 0, 145 - 20 * math.sin(w), 0))
            lift = 24 * abs(math.sin(w))
        elif slot in (6, 7, 10):                               # waddling (forward, back, on the spot)
            w = math.tau * (f / n if slot == 10 else 2 * f / n)
            p = waddle(math.sin(w), -10 * math.sin(w), {6: 8, 7: -4, 10: 10}[slot])
            lift = 0.0
        elif slot == 11:                                       # an item: underhand, and back
            p = keyed([(0, STAND), (4, TOSS_BACK), (8, TOSS), (10, TOSS), (13, STAND)], f)
        elif slot == 12:                                       # an item thrown: over the top
            p = keyed([(0, STAND), (5, LOB_BACK), (7, LOB_BACK), (11, LOB), (13, LOB), (17, STAND)], f)
        elif slot == 13:                                       # the dodge: a lurch away on one leg
            p = keyed([(0, DODGE), (5, DODGE), (12, STAND), (13, STAND)], f)
            lift = 0.0
        elif slot == 14:                                       # the cast: squatting, straining, arms out in front
            w = math.tau * 3 * f / n
            p = P(keyed([(0, STAND), (8, GATHER), (27, GATHER)], f))
            if f >= 8:
                p["torso"] = p["torso"] @ kit.rz(4 * math.sin(w) * t)
            lift = 0.0
        elif slot == 15:                                       # ... and up, both arms up
            p = keyed([(0, GATHER), (3, ARMS_UP), (8, ARMS_UP)], f)
            flat_feet = f < 2
        elif slot == 16:                                       # the landing
            p = keyed([(0, ARMS_UP), (5, SQUAT), (7, STAND)], f)
            flat_feet = f >= 5
        elif slot == 17:                                       # the jump: up
            p = keyed([(0, SQUAT), (1, TUCK), (3, TUCK)], f)
            flat_feet = f < 1
        elif slot == 18:                                       # ... and down
            p = keyed([(0, TUCK), (7, TUCK), (9, SQUAT), (10, STAND)], f)
            flat_feet = f >= 9
        elif slot == 19:                                       # down: on its back, legs in the air
            p = DOWN_POSE
            flat_feet = False
        else:
            raise KeyError(slot)
        pose = kit_pose(p, flat_feet)
        # where the pelvis goes: FF7's path over the ground; its own height (its lowest point on the ground), plus
        # FF7's height above its standing height when the frog is in the air
        path = ff7_root(slot)
        x, y, z = path[min(f, len(path) - 1)]
        up = max(0.0, FF7_Y - y) if lift is None else lift
        return pose, np.array([x, -lowest(pose) + up, -z])
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    rep = kit.build(FILE, HUMAN, BIND, meshes, {s: (performance(s), n) for s, n in FRAMES.items()}, out,
                    {"recipe": "mod/graphics/source/models/potato.py", "figure": "Potato (FF7's party frog)", **report},
                    keys=True)
    for junk in out.parent.glob("._*"):                       # AppleDouble files the NAS leaves: a model folder holds one file
        junk.unlink()
    return rep


def check(glb: Path = OUT) -> dict:
    """Import `glb` onto FF7's frog as the build does: what the game gets."""
    from fs7 import partyfrog
    ff7 = partyfrog.base()
    model, rep = partyfrog.imported(ff7, glb)
    s = partyfrog.summary(model)
    return {"bytes": s["bytes"], "room": partyfrog.MODEL_ROOM, "left": partyfrog.MODEL_ROOM - s["bytes"], "polygons": s["polygons"],
            "vertices": s["vertices"], "skeleton_bytes": len(model.sections[0]),
            "clip_bytes": sum(c["bytes"] for c in s["clips"].values()), "clips": {k: (c["frames"], c["bytes"]) for k, c in s["clips"].items()},
            "changed_bones": len(rep.changed), "imported_clips": len(rep.animations), "warnings": list(rep.warnings),
            "problems": partyfrog.problems(model)}


SHEETS = {"anim00": [0, 6, 12, 18], "anim01": [1, 6, 12], "anim04": [0, 3, 7, 12], "anim05": [0, 3, 8, 14], "anim06": [1, 3],
          "anim11": [4, 8], "anim12": [6, 12], "anim13": [2], "anim15": [5], "anim19": [0]}


def cards(glb: Path = OUT, folder: Path = CARDS) -> list[Path]:
    title = "Potato (FF7's party frog, FROG)"
    out = [kit.preview(glb, folder / "potato-turnaround.png", "anim00", [0], yaws=(0, 45, 90, 135, 180, 225, 270, 315),
                       size=(180, 220), close=True, title=f"{title}: all round (the idle)"),
           kit.preview(glb, folder / "potato-underside.png", "anim17", [0, 2], yaws=(0, 110, 225),
                       size=(200, 175), pitch=-69, close=True, title="Potato underside · takeoff and tuck"),
           kit.preview(glb, folder / "potato-face.png", "anim00", [0], yaws=(0, 35, 90, 180), size=(300, 300), only=(2, 3),
                       title=f"{title}: the face")]
    from PIL import Image
    from fs7 import partyfrog
    from fs7.preview import sheets
    rows = []
    for clip, frames in SHEETS.items():
        tmp = folder / f".{clip}.png"
        kit.preview(glb, tmp, clip, frames, yaws=(35,), size=(190, 200), close=True)
        im = Image.open(tmp).convert("RGB")
        tmp.unlink()
        rows.append((f"{clip}: {partyfrog.SLOTS[int(clip[4:])]}", im, len(frames)))
    strips = []
    for label, im, n in rows:
        h = im.height // n
        cells = [im.crop((0, k * h, im.width, (k + 1) * h)) for k in range(n)]
        strips.append(sheets.label(sheets.grid(cells, len(cells)), label, 12))
    cols = [sheets.stack(*strips[:5], pad=4), sheets.stack(*strips[5:], pad=4)]
    sheet = Image.new("RGB", (cols[0].width + cols[1].width + 8, max(c.height for c in cols)), (14, 16, 20))
    sheet.paste(cols[0], (0, 0))
    sheet.paste(cols[1], (cols[0].width + 8, 0))
    sheet = sheets.label(sheet, f"{title}: the clips", 13)
    if max(sheet.size) > 1600:
        k = 1600 / max(sheet.size)
        sheet = sheet.resize((int(sheet.width * k), int(sheet.height * k)), Image.LANCZOS)
    path = folder / "potato-clips.png"
    sheet.save(path)
    for junk in folder.glob("._*"):
        junk.unlink()
    return out + [path]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/models/frog)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/potato/battle/FROG/)")
    a = ap.parse_args()
    out = (a.out / "FROG.glb") if a.out else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    rep = build(out)
    print(kit.report_json({k: v for k, v in rep.items() if k != "lengths"}))
    print(kit.report_json(check(out)))
    if a.cards:
        cards(out)
    if a.sheet:
        cards(out, out.parent)


if __name__ == "__main__":
    main()

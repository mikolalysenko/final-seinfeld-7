"""What OPENINGE's cuts share: Elaine, her bag of muffins, the Mako light and the camera's way
round her.

Sector 8's alley: its ground is z = 0 and Elaine stands at the origin facing -y, toward the
street. The broken pipe and its green motes are in front of her and to her left.
"""
import math

import disney
from gang import HEIGHT, cast  # noqa: F401  (the cast as every movie has it; the cuts import cast from here)

MAKO = (0.16, 1.0, 0.42)


def orbit(c, frame, az, el, dist, at, zoom=None, roll=0.0, ease=None):
    """The camera on a sphere about `at`: `az` is where it stands by Susan's compass (0 = in
    front of her, 90 = at her left, 180 = behind her), `el` degrees above the level of `at`."""
    a, e = math.radians(az), math.radians(el)
    pos = (at[0] + dist * math.sin(a) * math.cos(e), at[1] - dist * math.cos(a) * math.cos(e), at[2] + dist * math.sin(e))
    c.camera.key(frame, pos=pos, target=at, zoom=zoom, roll=roll, ease=ease)


def frame_point(c, frame, point, az, el, dist, px, zoom=300, ease=None):
    """The camera `dist` metres from the world `point`, on its compass (`orbit`), turned so the
    point lands on picture point `px` (320x224): how a cut is matched to FF7's framing of its
    own figure."""
    point = tuple(point)
    at = list(point)
    a, e = math.radians(az), math.radians(el)
    pos = (point[0] + dist * math.sin(a) * math.cos(e), point[1] - dist * math.cos(a) * math.cos(e), point[2] + dist * math.sin(e))
    fwd = [h - p for h, p in zip(point, pos)]
    n = math.sqrt(sum(v * v for v in fwd))
    fwd = [v / n for v in fwd]
    rn = math.hypot(fwd[0], fwd[1]) or 1.0
    right = (fwd[1] / rn, -fwd[0] / rn, 0.0)                # fwd x up(z)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
    for _ in range(4):                                     # the turn changes the projection a little: settle
        c.camera.key(frame, pos=pos, target=at, zoom=zoom, ease=ease)
        x, y, _d = c.camera.project(frame, point)
        dx, dy = (px[0] - x) / zoom * dist, (px[1] - y) / zoom * dist
        at = [t - right[i] * dx + up[i] * dy for i, t in enumerate(at)]
    c.camera.key(frame, pos=pos, target=at, zoom=zoom, ease=ease)


def frame_head(c, actor, frame, az, el, dist, px, zoom=300, ease=None):
    """`frame_point` on the middle of the actor's head."""
    frame_point(c, frame, actor.where(frame, "head", 0.45), az, el, dist, px, zoom, ease)


def motes(c, first, last, n=16, seed=7, box=((-0.5, 0.5), (-0.75, -0.1), (1.0, 1.9)), rise=0.5, size=0.0045):
    """Green motes of Mako drifting up through `box` (x, y, z ranges, metres) for the frames
    given: each rises `rise` metres over the run, wandering a little."""
    import random
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        p = c.prop("orb", name=f"mote{i}", radius=size * rnd.uniform(0.7, 1.5), color=(0.1, 1.0, 0.3), strength=rnd.uniform(0.7, 1.3))
        x, y, z = (rnd.uniform(*r) for r in box)
        dx, dy, dz = rnd.uniform(-0.12, 0.12), rnd.uniform(-0.06, 0.06), rise * rnd.uniform(0.5, 1.3)
        mid = (first + last) // 2
        p.key(first, pos=(x, y, z), ease="linear")
        p.key(mid, pos=(x + dx * 0.7, y + dy * 0.4, z + dz * 0.5), ease="linear")
        p.key(last, pos=(x + dx * 0.5, y + dy, z + dz), ease="linear")
        out.append(p)
    return out


# ---- Elaine's face: one head that eats ---------------------------------------------------------
#
# Her head is one model for the whole movie (heads swapped per expression are different sculpts:
# the skull, the hair and the skin jump at every swap). The eating is shapes on that head
# (stage.py `actor.morph`): a small jaw motion and a cheek that fills on either side.
# The sculpted lips stay intact. The numbers are metres from the nose, read off the
# head's profile: lips 4.7 cm below it, chin 9.5 cm, cheeks 9 cm either side, hair from 10 cm.
MOUTH_Z = -0.047
JAW_DROP = 0.006


def _smooth(t):
    import numpy as np
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def jaw_shape(p):
    """Everything under the line of the lips, in the front of the face and between the hair,
    moves slightly down and back without stretching the sculpted lips apart."""
    import numpy as np
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    w = _smooth((MOUTH_Z - z) / 0.012) * (1 - _smooth((np.abs(x) - 0.06) / 0.03)) * (1 - _smooth((y - 0.065) / 0.035))
    return np.stack([0 * w, 0.0015 * w, -JAW_DROP * w], 1)


def chin_shape(side=0.0):
    """Chewing with the lips shut. `side` 0: the chin and the jaw under the lower lip go down,
    the lips stay where they are. `side` 1: the mouth and the chin slide to her left together
    (the lips move, they do not stretch): the jaw going round."""
    def fn(p):
        import numpy as np
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        front = (1 - _smooth((np.abs(x) - 0.06) / 0.03)) * (1 - _smooth((y - 0.065) / 0.035))
        if side:
            w = _smooth((MOUTH_Z + 0.02 - z) / 0.016) * front
            return np.stack([0.0025 * w, 0 * w, 0 * w], 1)
        w = _smooth((MOUTH_Z - 0.012 - z) / 0.016) * front
        return np.stack([0 * w, 0.0015 * w, -0.006 * w], 1)
    return fn


def cheek_shape(side):
    """A cheek pushed out by what is in it (`side` 1 = her left)."""
    def fn(p):
        import numpy as np
        r = np.linalg.norm(p - np.array([side * 0.068, 0.042, -0.05], np.float32), axis=1)
        w = np.clip(1 - (r / 0.06) ** 2, 0, 1) ** 2 * (1 - _smooth((np.abs(p[:, 0]) - 0.088) / 0.012))
        return w[:, None] * (np.array([side * 0.85, -0.5, -0.1], np.float32) * 0.009)
    return fn


def blink_shape(p):
    """Natural eyelid blink calibrated to Elaine's neutral head (eye aperture z=+0.029..+0.066,
    brows dip near the bridge at z=+0.074 and arch higher laterally). Compresses the aperture
    monotonically into a curved lid crease strictly below the brow line."""
    import numpy as np
    delta = np.zeros_like(p)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    face = _smooth((0.068 - y) / 0.016)
    for cx in (-0.051, 0.054):
        dx = (x - cx) / 0.030
        line = 0.036 - 0.0025 * np.minimum(dx * dx, 1.0)
        # Follow the natural arch under the brow (lower near the nose bridge, higher laterally)
        arch = 0.0035 * np.clip((np.abs(x) - 0.050) / 0.024, -1.0, 1.0)
        top_in = 0.0305 + arch
        top_out = 0.0355 + arch
        horizontal = _smooth((1.24 - np.abs(dx)) / 0.34)
        dz_in = z - line
        # Vectorized piecewise-linear monotonic map using per-vertex brow-safe top_in/top_out
        mapped = np.where(
            dz_in <= -0.019, dz_in,
            np.where(
                dz_in <= -0.009, -0.019 + (dz_in + 0.019) / 0.010 * (0.019 - 0.0007),
                np.where(
                    dz_in <= top_in, -0.0007 + (dz_in + 0.009) / (top_in + 0.009) * 0.0014,
                    np.where(
                        dz_in <= top_out, 0.0007 + (dz_in - top_in) / (top_out - top_in) * (top_out - 0.0007),
                        dz_in,
                    ),
                ),
            ),
        )
        dz = mapped - dz_in
        delta[:, 2] += horizontal * face * dz
    return delta


def _at(keys, f):
    keys = sorted(keys)
    if f <= keys[0][0]:
        return keys[0][1]
    for (fa, va), (fb, vb) in zip(keys, keys[1:]):
        if f <= fb:
            t = (f - fa) / (fb - fa)
            t = t * t * (3 - 2 * t)
            return va + (vb - va) * t
    return keys[-1][1]


class Face:
    """Small bite, closed-lip chewing and natural blinking motions on the sculpted head.

    The muffin masks the bite itself; no separate mouth overlay is needed.
    """

    def __init__(self, c, actor):
        self.actor = actor
        actor.morph("jaw", jaw_shape)
        actor.morph("chin", chin_shape(0.0))
        actor.morph("chin.side", chin_shape(1.0))
        actor.morph("cheek.L", cheek_shape(1))
        actor.morph("cheek.R", cheek_shape(-1))
        actor.morph("blink", blink_shape)
        for n in ("jaw", "chin", "chin.side", "cheek.L", "cheek.R", "blink"):
            actor.morph_key(-10 ** 6, n, 0.0)

    def blink(self, frame, close=2, open_f=3):
        """A natural human blink peaking closed at `frame` (faster close than open)."""
        m = self.actor.morph_key
        m(frame - close, "blink", 0.0)
        m(frame, "blink", 1.0, "out")
        m(frame + open_f, "blink", 0.0, "in_out3")

    def jaw(self, frame, amount, ease=None):
        """A small jaw motion beneath the sculpted lips, in the range 0-1."""
        self.actor.morph_key(frame, "jaw", amount, ease)

    def bite(self, frame, hold=3):
        """Open on the food by `frame`, shut on it `hold` frames later."""
        self.jaw(frame - 9, 0.0)                     # open before the food is there, so the mouth is seen
        self.jaw(frame - 5, 1.0)
        self.jaw(frame + hold, 1.0)
        self.jaw(frame + hold + 2, 0.1)              # the bite itself: fast
        self.jaw(frame + hold + 4, 0.0)

    def chew(self, first, last, period=6, side="L", full=1.0):
        """Lips shut and the jaw working: down and round every `period` frames, in a steady
        rhythm, the cheek on `side` full and riding with it."""
        cheek, sign = f"cheek.{side}", (1.0 if side == "L" else -1.0)
        m = self.actor.morph_key
        m(first - 3, cheek, 0.0)
        m(first - 1, "chin", 0.0)
        m(first - 1, "chin.side", 0.0)
        f, n = first, 0
        while f + period <= last:
            half = f + period // 2
            m(f, "chin", 0.1)
            m(half, "chin", 1.0)                                    # down...
            m(f, "chin.side", sign * (0.9 if n % 2 else -0.3))      # ...and round
            m(half, "chin.side", sign * 0.3)
            m(f, cheek, full)                                       # the food rides up as the teeth close
            m(half, cheek, full * 0.5)
            f += period
            n += 1
        m(f, "chin", 0.0)
        m(f, "chin.side", 0.0)
        m(f, cheek, full * 0.5)
        m(f + 8, cheek, 0.0)                                        # swallowed

    def lips(self, frame):
        """The middle of her lips, in the head's carried space."""
        return self.actor.face(0.0, -0.018, MOUTH_Z)



def fed(top_keys, f, hand, mouth, side=0.0, drop=0.05):
    """Where a thing in her hand is while `top_keys` (frame, 0 = in the hand, 1 = at her lips)
    brings it to her mouth: its near edge between her lips at 1. `side`: metres to her left of
    the middle of her mouth (a bite from the corner, so the open mouth shows beside it)."""
    t = _at(top_keys, f)
    return mix(tuple(hand), (mouth.x + side, mouth.y - 0.035, mouth.z - drop), t), t      # its middle under her lips: tipped back, its edge is in them


def crumbs(c, frame, source, n=4, seed=0):
    """A few crumbs dropping from `source(frame)` at `frame`."""
    import props
    import random
    rnd = random.Random(seed)
    for i in range(n):
        cr = c.prop(props.crumb, name=f"crumb{seed}-{i}", seed=seed * 7 + i)
        p0 = source(frame)
        vx, vy, vz = rnd.uniform(-0.12, 0.12), rnd.uniform(-0.25, -0.05), rnd.uniform(-0.1, 0.25)
        start = frame + rnd.randint(0, 3)
        for f in range(start, start + 12):
            t = (f - start) / 15.0
            cr.key(f, pos=(p0[0] + vx * t, p0[1] + vy * t, p0[2] + vz * t - 4.9 * t * t), rot=(40 * (f - start), 25 * i, 0), ease="linear")
        cr.visible(-10 ** 6, False)
        cr.visible(start, True)
        cr.visible(start + 11, False)


def closeup(c):
    """Shot 1's face (f660-768): Elaine out of the dark, chewing; what is left of a muffin's top
    comes up into the picture, she bites it, crumbs fall, and she chews on with a full cheek."""
    import props
    elaine = cast(c, "elaine", head="neutral")
    face = Face(c, elaine)
    elaine.place(660, pos=(0, 0, 0), yaw=0)
    elaine.pose(660, "snack", head=[("x", 5), ("z", 3), ("y", -2)])
    elaine.pose(682, "snack", chest=[("x", -1)], head=[("x", 3), ("z", -2), ("y", 2)], ease="spline")
    elaine.pose(694, "snack", chest=[("x", -2)], head=[("x", 8), ("z", 2)], ease="antic_soft")   # eyes dip in anticipation
    elaine.pose(704, "snack", chest=[("x", 4)], neck=[("x", 3)], head=[("x", 12), ("z", -2)], ease="overshoot_soft")  # eager bite
    elaine.pose(714, "snack", chest=[("x", -2)], head=[("x", -1), ("z", -4), ("y", -3)], ease="overshoot_soft")
    elaine.pose(738, "snack", chest=[("x", -3)], head=[("x", -6), ("z", 3), ("y", 3)], ease="spline")   # savoring nod
    elaine.pose(754, "snack", head=[("x", -2), ("z", -1), ("y", -2)], ease="spline")
    elaine.pose(768, "snack", head=[("x", -4), ("z", -2), ("y", 1)], ease="spline")
    disney.overlap(elaine, "snappy", scale=0.8, exclude=("hand.L", "hand.R"))
    disney.alive(elaine, 660, 768, style="elaine", amp=0.85, arms=0.3, hips=0.35, seed=1)
    # Subtle chewing head-rhythm synced with her jaw
    elaine.layer(lambda f: {"head": [("x", 1.8 * math.sin((f - 664) * math.pi / 3.0)),
                                     ("y", 1.2 * math.cos((f - 664) * math.pi / 6.0))]}
                 if (664 <= f <= 690 or 712 <= f <= 768) else {}, fade=2.0)
    chest = lambda f, x, y, z: elaine.where(f, "chest", local=(x, y, z))
    low_l = lambda f: chest(f, 0.07, -0.29, 0.03)
    lips = face.lips(0)
    at_mouth = lambda f: elaine.where(f, "head", local=(lips[0] + 0.075, lips[1] - 0.07, lips[2] - 0.085))
    elaine.reach("hand.R", 660, lambda f: chest(f, -0.1, -0.27, 0.0), hint=(-0.7, 0.5, -0.8))
    elaine.reach("hand.L", 660, low_l, hint=(0.6, 0.4, -0.8))
    elaine.reach("hand.L", 692, low_l, hint=(0.6, 0.4, -0.8))
    elaine.reach("hand.L", 701, at_mouth, hint=(0.6, 0.2, -0.9), ease="out", arc=(0.04, -0.05, 0.03))
    elaine.reach("hand.L", 709, at_mouth, hint=(0.6, 0.2, -0.9))
    elaine.reach("hand.L", 720, low_l, hint=(0.6, 0.4, -0.8), ease="in_out3", arc=(0.03, -0.04, -0.02))
    face.chew(664, 690, side="R")
    face.blink(686)
    face.bite(704)
    face.chew(712, 768, side="L")
    face.blink(740)
    feed = [(694, 0.0), (703, 1.0), (708, 1.0), (716, 0.0)]
    mouth = lambda f: elaine.where(f, "head", local=lips)
    for b in (1, 2):
        top = c.prop(props.muffin_top, name=f"top{b}", bitten=b)
        for f in range(660, 769):
            # Bring the bitten edge cleanly to the sculpted lips (clear of her nose); the muffin
            # occludes the bite, then the small closed-lip chew carries the action.
            pos, t = fed(feed, f, elaine.where(f, "hand.L", 1.0), mouth(f), side=0.0, drop=0.032)
            top.key(f, pos=pos, rot=(-65.0 * t, 0.0, 180.0 + 30.0 * t), ease="linear")   # its dome to the camera, its bitten edge to her lips
        top.visible(660, b == 1)
        top.visible(708, b == 2)
    crumbs(c, 707, lambda f: mouth(f) + elaine.root(f).to_3x3() @ vec3(0, -0.03, -0.01), n=5, seed=1)
    # her mouth in the middle of the picture: the eating is what the shot is of
    frame_head(c, elaine, 660, 2, 4, 1.36, (160, 84), zoom=470)
    frame_head(c, elaine, 768, -2, 3, 1.30, (155, 88), zoom=470)
    head = tuple(elaine.where(700, "head", 0.45))
    c.sun(az=-12, el=14, strength=2.3, color=MAKO, angle=30)
    c.sun(az=20, el=30, strength=0.55, color=(1.0, 0.9, 0.75), angle=30)       # a little plain light: a muffin's colour
    c.ambient(0.05, MAKO)
    motes(c, 660, 768, n=26, box=((-0.42, 0.42), (-0.6, -0.15), (head[2] - 0.55, head[2] + 0.2)), rise=0.45, size=0.003)
    c.opacity(662, 0.0)
    c.opacity(682, 1.0)
    return elaine


def vec3(x, y, z):
    from mathutils import Vector
    return Vector((x, y, z))


# ---- the alley (shot 1, f769-990): one staging, cut into three files ---------------------------

NIBBLE = 822                 # a bite as the camera comes round to her face
DROP = (850, 862)            # the stump leaves her hand
LAST = (862, 870)            # the last of the top goes in
WALK = (886, 990)            # out to the street
STEP, STRIDE = 8, 0.42       # frames and metres a step

# FF7's camera, matched by eye against its frames: (frame, az, el, distance, where the middle of
# her head lands in the 320x224 picture)
CAMERA = [
    (769, 112, -24, 1.70, (140, 62)),
    (779, 108, -24, 1.65, (136, 56)),
    (789, 102, -24, 1.62, (146, 46)),
    (809, 95, -22, 1.58, (160, 44)),
    (829, 78, -18, 1.45, (156, 58)),
    (839, 55, -14, 1.25, (160, 62)),
    (849, 28, -12, 1.15, (170, 60)),
    (869, 22, -10, 1.15, (166, 62)),
    (879, 12, -10, 1.20, (150, 62)),
    (884, 5, -14, 1.28, (130, 62)),
    (889, 0, -18, 1.45, (120, 62)),
    (899, 0, -18, 1.50, (127, 57)),
    (909, 0, -18, 1.56, (137, 46)),
    (919, 0, -17, 1.62, (143, 44)),
    (929, 0, -16, 1.72, (140, 46)),
    (939, 0, -14, 1.85, (147, 49)),
    (949, 0, -13, 2.00, (147, 53)),
    (959, 0, -12, 2.20, (150, 59)),
    (969, 0, -11, 2.36, (157, 65)),
    (979, 0, -10, 2.64, (170, 69)),
    (989, 0, -9, 3.00, (183, 72)),
    (990, 0, -9, 3.04, (184, 72)),
]


def walked(frame):
    """How far along -y Elaine has come by `frame`, in metres (C1 smooth acceleration out of standing)."""
    u = max(0.0, min(frame, WALK[1] + 8) - WALK[0])
    ramp = 6.0
    eff = 0.5 * u * u / ramp if u < ramp else u - 0.5 * ramp
    return eff * STRIDE / STEP


def walk(actor, first=WALK[0], last=WALK[1] + 8):
    """She walks down -y from the origin: her feet start cleanly planted at standing, accelerate
    smoothly into full stride, and stay locked where each foot lands until it lifts."""
    ankle = actor.where(first, "foot.L").z
    side = abs(actor.where(first, "foot.L").x)
    for f in range(first, last + 1):
        actor.place(f, pos=(0, -walked(f), 0), yaw=0, ease="linear")

    def foot(lead):
        """`lead`: distance (in steps) at which this foot first lands ahead of her."""
        def at(f):
            ph = walked(f) / STRIDE - lead               # steps since this foot's first landing
            x = (1 if lead > 1.0 else -1) * side * 0.8
            first_span = min(0.8, lead)
            if ph <= -first_span:                        # standing cleanly before first lift
                return (x, 0.0, ankle)
            n = math.floor(ph / 2)
            t = ph - 2 * n                               # 0 = lands; planted until 1.2; then swings to 2
            land = -(lead + 2 * n + 0.5) * STRIDE
            if n < 0:                                    # first step: smooth lift off standing
                s = (ph + first_span) / first_span
                s2 = s * s * (3 - 2 * s)
                return (x, -(lead + 0.5) * STRIDE * s2, ankle + 0.065 * math.sin(math.pi * s))
            if t <= 1.2:
                return (x, land, ankle)
            s = (t - 1.2) / 0.8
            return (x, land - 2 * STRIDE * s * s * (3 - 2 * s), ankle + 0.07 * math.sin(math.pi * s))
        return at

    for end, lead, hx in (("foot.L", 1.65, 0.05), ("foot.R", 0.65, -0.05)):
        actor.reach(end, first - 3, foot(lead), hint=(hx, -1.0, 0.1), weight=0.0)
        actor.reach(end, first + 3, foot(lead), hint=(hx, -1.0, 0.1), weight=1.0)


def _bag_pos(elaine, hang, f):
    """World origin of Elaine's bakery bag hung from her right forearm: handles drape cleanly over
    her forearm while carrying and slide naturally down into her elbow crook whenever she raises
    her hand to toss the stump, keeping the kraft bag and muffins clear of her arm and skirt."""
    elb = elaine.where(f, "forearm.R", 0.0)
    wri = elaine.where(f, "forearm.R", 1.0)
    lift = max(0.0, min(1.0, (wri.z - elb.z - 0.01) / 0.14))
    lift = lift * lift * (3.0 - 2.0 * lift)
    p = elaine.where(f, "forearm.R", 0.35 * (1.0 - lift) + 0.04 * lift)
    z_top = min(p.z, elb.z) + 0.028 * (1.0 - 0.65 * lift)
    a = math.radians(elaine.place_keys.at(f)[3])
    out_x = -0.028 - 0.020 * lift
    out_y = -0.010 * (1.0 - lift)
    dx = out_x * math.cos(a) - out_y * math.sin(a)
    dy = out_x * math.sin(a) + out_y * math.cos(a)
    return (p.x + dx, p.y + dy, z_top - hang[2])


def carried(prop, frames, where, rot=(0, 0, 0)):
    """Key `prop` on every frame at the world point `where(frame)` with the turn `rot(frame)`
    (or a fixed one): a thing in a hand that stays the right way up whatever the hand does."""
    for f in frames:
        prop.key(f, pos=tuple(where(f)), rot=rot(f) if callable(rot) else rot, ease="linear")


def mix(a, b, t):
    t = max(0.0, min(1.0, t))
    t = t * t * (3 - 2 * t)
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def alley(c):
    """Elaine in the alley, f769-990: what is left of the top in one hand, its stump in the
    other. She chews, takes a nibble as FF7's camera comes round to her face, tosses the stump
    over her shoulder without looking, puts the last of the top in her mouth and walks out to
    the street with the bag on her arm, sucking a crumb off her thumb and reaching in for the
    next one. One head throughout; the jaw, the cheek and the open mouth are `Face`'s."""
    import props
    elaine = cast(c, "elaine", head="neutral")
    face = Face(c, elaine)
    elaine.place(769, pos=(0, 0, 0), yaw=0)
    lips = face.lips(0)
    mouth = lambda f: elaine.where(f, "head", local=lips)

    # -- the body (anticipation, overlapping turns, contrapposto walk)
    elaine.pose(769, "snack", head=[("x", -2), ("z", -4), ("y", 2)])
    elaine.pose(784, "snack", chest=[("z", 3)], head=[("x", -4), ("z", 8), ("y", 3)], ease="spline")   # curious glance toward Mako glow
    elaine.pose(800, "snack", chest=[("z", -4)], head=[("x", 9), ("z", -14), ("y", -3)], ease="in_out3")  # inspecting the stump
    elaine.pose(812, "snack", chest=[("z", 2)], head=[("x", 4), ("z", 3)], ease="spline")
    elaine.pose(NIBBLE, "snack", chest=[("x", 4)], neck=[("x", 2)], head=[("x", 11), ("z", 2)], ease="overshoot_soft")  # into the nibble
    elaine.pose(NIBBLE + 8, "snack", chest=[("x", -2)], head=[("x", -3), ("z", 6), ("y", 3)], ease="overshoot_soft")
    elaine.pose(DROP[0] - 2, "snack", spine=[("z", -4)], chest=[("z", -6)], head=[("x", -2), ("z", 4)], ease="antic_soft")
    elaine.pose(DROP[0] + 5, "snack", spine=[("z", 5)], chest=[("z", 8), ("y", 4)], head=[("x", -5), ("z", 12), ("y", 4)], ease="overshoot_soft")  # casual nonchalant toss
    elaine.pose(LAST[0] + 3, "snack", chest=[("x", 3)], head=[("x", 9), ("z", -2)], ease="overshoot_soft")
    elaine.pose(LAST[1] + 6, "snack", chest=[("x", -2)], head=[("x", -5), ("z", 4), ("y", 3)], ease="spline")
    elaine.pose(WALK[0] - 2, "snack", spine=[("x", 1)], head=[("x", -2), ("z", 1)], ease="spline")
    elaine.pose(WALK[0] + 8, "walk", head=[("x", -3), ("z", -3)], ease="spline")
    elaine.pose(WALK[0] + 18, "walk", head=[("x", -1), ("z", 2)], ease="spline")
    elaine.pose(932, "walk", head=[("x", 6), ("z", -10)], ease="in_out3")      # glancing down toward the bag
    elaine.pose(960, "walk", head=[("x", 3), ("z", -5)], ease="spline")
    elaine.pose(WALK[1] + 8, "walk", head=[("x", -3), ("z", 3)], ease="spline")

    disney.overlap(elaine, "snappy", scale=0.85, exclude=("foot.L", "foot.R"))
    disney.alive(elaine, 769, WALK[1] + 8, style="elaine", amp=0.85, arms=0.2, hips=0.35, seed=2)
    # Four-phase contrapposto hip sway, pelvic roll, opposing chest twist & vertical bob on her walk
    # (foot.L / foot.R stay on exact planted IK targets from walk(); kept gentle so her jacket/skirt seam stays sealed)
    disney.walk_layer(elaine, WALK[0], WALK[1] + 8, speed=1.0 / (2.0 * STEP), style="elaine",
                      amp=0.35, arms=0.0, legs=0.0, torso=0.35, fade=6.0, phase0=0.4)

    # -- her mouth & eyes
    face.chew(769, NIBBLE - 6, side="L")
    face.blink(804)
    face.bite(NIBBLE, hold=2)
    face.chew(NIBBLE + 6, LAST[0] - 2, side="R")
    face.blink(856)
    face.bite(LAST[0] + 4, hold=2)
    face.chew(LAST[1] + 2, 900, side="L")
    face.jaw(902, 0.0)                                                         # her thumb at her lips
    face.jaw(906, 0.5)
    face.jaw(920, 0.5)
    face.jaw(925, 0.0)
    face.blink(922)
    face.blink(968)

    # -- her right hand: smooth stump wind-up -> over-the-shoulder arc -> natural bag-carry posture
    chest = lambda f, x, y, z: elaine.where(f, "chest", local=(x, y, z))
    held_r = lambda f: chest(f, -0.15, -0.27, 0.01)
    windup_r = lambda f: chest(f, -0.22, -0.30, -0.04)
    aside = lambda f: chest(f, -0.43, -0.12, 0.21)
    rest_r = lambda f: chest(f, -0.22, -0.26, 0.03)
    elaine.reach("hand.R", 769, held_r, hint=(-0.7, 0.5, -0.8))
    elaine.reach("hand.R", DROP[0] - 8, held_r, hint=(-0.7, 0.5, -0.8))
    elaine.reach("hand.R", DROP[0] - 2, windup_r, hint=(-0.7, 0.5, -0.8), ease="in_out3")
    elaine.reach("hand.R", DROP[0] + 4, aside, hint=(-0.55, 0.3, -1.0), ease="out", arc=(-0.06, -0.03, 0.05))
    elaine.reach("hand.R", DROP[1] - 4, lambda f: chest(f, -0.39, 0.01, 0.31), hint=(-0.55, 0.3, -1.0), ease="spline", arc=(-0.04, 0.03, 0.05))
    elaine.reach("hand.R", DROP[1] + 2, lambda f: chest(f, -0.35, 0.04, 0.25), hint=(-0.55, 0.3, -1.0), ease="out")   # follow-through
    elaine.reach("hand.R", DROP[1] + 14, rest_r, hint=(-0.7, 0.5, -0.8), ease="in_out3", arc=(-0.05, -0.06, -0.02))

    # -- her left hand: curved arcs to/from mouth, thumb, and cleanly over the bakery bag rim
    low_l = lambda f: chest(f, 0.07, -0.29, 0.03)
    at_mouth = lambda f: elaine.where(f, "head", local=(lips[0] + 0.075, lips[1] - 0.07, lips[2] - 0.085))
    thumb = lambda f: elaine.where(f, "head", local=(lips[0] + 0.05, lips[1] - 0.05, lips[2] - 0.055))
    for f, target, hint, ease, arc in (
        (769, low_l, 0, None, None),
        (NIBBLE - 8, low_l, 0, None, None),
        (NIBBLE - 2, at_mouth, 1, "out", (0.04, -0.05, 0.03)),
        (NIBBLE + 3, at_mouth, 1, None, None),
        (NIBBLE + 11, low_l, 0, "in_out3", (0.03, -0.04, -0.02)),
        (LAST[0] - 2, low_l, 0, None, None),
        (LAST[0] + 3, at_mouth, 1, "out", (0.04, -0.05, 0.03)),
        (LAST[1], at_mouth, 1, None, None),
        (LAST[1] + 10, low_l, 0, "in_out3", (0.03, -0.04, -0.02)),
        (892, low_l, 0, None, None),
        (903, thumb, 2, "in_out3", (0.04, -0.05, 0.03)),
        (925, thumb, 2, None, None),
    ):
        elaine.reach("hand.L", f, target, hint=((0.6, 0.4, -0.8), (0.6, 0.2, -0.9), (0.5, 0.1, -1.0))[hint], ease=ease, arc=arc)

    walk(elaine)

    # -- the bag: hung by its handles on her right forearm, swinging with pendulum lag
    bag = c.prop(props.bakery_bag, name="bag")
    hang = bag.points["hang"]

    def bag_at(f):
        return _bag_pos(elaine, hang, f)

    def bag_rot(f):
        # Pendulum trails stride & reacts gently to the stump toss flick
        toss = 0.0 if f < DROP[0] - 2 or f > DROP[1] + 16 else 8.0 * math.sin((f - DROP[0]) * 0.42) * math.exp(-max(0.0, f - DROP[1]) * 0.14)
        walk_s = 0.0 if f < WALK[0] else 7.5 * math.sin((f - WALK[0] - 2.0) / STEP * math.pi) * min(1.0, (f - WALK[0]) / 8.0)
        roll_s = 0.0 if f < WALK[0] else 3.5 * math.cos((f - WALK[0] - 1.5) / STEP * math.pi) * min(1.0, (f - WALK[0]) / 8.0)
        return (walk_s + toss, roll_s, 18.0)

    # ...and the next one comes cleanly UP and OUT over the bag rim as she reaches the street
    over_bag = lambda f: bag.point(f, (0.04, -0.07, hang[2] - 0.01))
    in_bag = lambda f: bag.point(f, (-0.01, -0.03, 0.255))
    elaine.reach("hand.L", 936, over_bag, hint=(0.45, -0.35, -0.85), ease="in_out3", arc=(0.04, -0.06, 0.02))
    elaine.reach("hand.L", 945, in_bag, hint=(0.45, -0.35, -0.85), ease="out", arc=(0.01, -0.03, 0.02))
    elaine.reach("hand.L", 954, in_bag, hint=(0.45, -0.35, -0.85))
    elaine.reach("hand.L", 963, over_bag, hint=(0.45, -0.35, -0.85), ease="out", arc=(0.02, -0.04, 0.03))
    elaine.reach("hand.L", 976, low_l, hint=(0.6, 0.4, -0.8), ease="in_out3", arc=(0.04, -0.05, 0.02))
    frames = range(769, WALK[1] + 1)
    carried(bag, frames, bag_at, bag_rot)

    # -- the muffin: its stump in her right hand, what is left of the top in her left
    grip_r = lambda f: elaine.where(f, "hand.R", 1.0, offset=(0.0, 0.0, -0.012))
    stump = c.prop(props.muffin_stump, name="stump")
    fall0 = DROP[1] - 4

    def stump_at(f):
        if f <= fall0:
            return grip_r(f)
        p, t = grip_r(fall0), (f - fall0) / 15.0                       # let go: over her shoulder and down behind her
        return (p[0] - 0.15 * t, p[1] + 1.5 * t, p[2] + 1.6 * t - 4.9 * t * t)

    carried(stump, range(769, fall0 + 14), stump_at, lambda f: (0, 0, 0) if f <= fall0 else (-55.0 * (f - fall0), 0, 0))
    stump.visible(fall0 + 13, False)

    feed = [(NIBBLE - 8, 0.0), (NIBBLE - 2, 1.0), (NIBBLE + 3, 1.0), (NIBBLE + 10, 0.0), (LAST[0] - 2, 0.0), (LAST[0] + 3, 1.0), (LAST[1], 1.0)]
    top = c.prop(props.muffin_top, name="top", bitten=2)                # two bites out of it already (the close-up)
    for f in range(769, LAST[1] + 1):
        pos, t = fed(feed, f, elaine.where(f, "hand.L", 1.0), mouth(f))
        top.key(f, pos=pos, rot=(-65.0 * t, 0.0, 180.0), ease="linear")
    top.visible(LAST[0] + 6, False)                                     # the last of it is in her mouth
    crumbs(c, NIBBLE + 3, lambda f: mouth(f) + vec3(0, -0.03, -0.01), n=3, seed=2)
    crumbs(c, LAST[0] + 6, lambda f: mouth(f) + vec3(0, -0.03, -0.01), n=4, seed=3)
    nxt = c.prop(props.muffin_top, name="next", bitten=0, seed=4)       # the next one, out of the bag
    carried(nxt, range(950, WALK[1] + 1), lambda f: elaine.where(f, "hand.L", 1.0, offset=(0.0, -0.03, 0.035)), (-25, 0, 0))
    nxt.visible(769, False)
    nxt.visible(955, True)

    # -- the camera
    for f, az, el, dist, px in CAMERA:
        frame_head(c, elaine, f, az, el, dist, px, ease="linear")

    # -- the light: Mako green from the pipe ahead of her, the street's lamps as she comes out
    mako = c.sun(az=-25, el=8, strength=2.1, color=MAKO, angle=30)
    street = c.sun(az=-35, el=42, strength=0.0, color=(1.0, 0.93, 0.8), angle=20)
    mako.key(769, energy=2.1)
    mako.key(884, energy=1.9)
    mako.key(925, energy=0.25)
    street.key(884, energy=0.3)
    street.key(905, energy=0.5)
    street.key(940, energy=1.8)
    # ...and a little plain light once it is in front of her, so a muffin is a muffin's colour
    front = c.sun(az=25, el=25, strength=0.0, color=(1.0, 0.95, 0.85), angle=30)
    front.key(828, energy=0.0)
    front.key(846, energy=0.9)
    front.key(900, energy=0.7)
    front.key(930, energy=0.0)
    # her hair and jacket are dark in a dark alley: a dim cool light from the camera's side of
    # her while it is behind her, so her shape reads against the wall
    back = c.sun(az=125, el=18, strength=0.0, color=(0.55, 0.85, 0.7), angle=40)
    back.key(769, energy=1.1)
    back.key(830, energy=1.0)
    back.key(850, energy=0.0)
    c.ambient(0.12, (0.6, 0.9, 0.75))
    return elaine


# ---- the kerb (shot 2, f998-1112): Elaine small across the street, FF7's traffic in front -----

# FF7's camera low on the street, backing away: (frame, distance, where her feet land). From
# f1084 she is twenty pixels tall behind the crowd; FF7's girl was tracked there by the colour
# of her dress.
STREET = [
    (998, 3.25, (205, 199)), (1000, 3.45, (203, 193)), (1004, 3.9, (197, 183)), (1008, 4.4, (197, 177)),
    (1012, 4.7, (197, 175)), (1014, 4.85, (196, 174)), (1028, 5.7, (187, 170)),
    (1030, 5.9, (187, 169)), (1034, 6.7, (187, 163)), (1038, 7.7, (187, 159)), (1042, 8.4, (190, 156)),
    (1050, 9.3, (190, 155)), (1054, 9.9, (187, 155)), (1058, 10.6, (190, 152)), (1062, 11.2, (190, 151)),
    (1066, 11.8, (192, 150)), (1084, 18.0, (187, 177)), (1094, 18.7, (186, 176)), (1100, 19.5, (183, 176)),
    (1104, 21.0, (178, 176)), (1108, 24.0, (171, 166)), (1112, 28.0, (165, 158)),
]
KERB_END = 1112


def kerb(c):
    """Elaine at the kerb with the bag on her arm, the next muffin's top on its way to her
    mouth; she bites it as the street's passers-by start to cross in front of her, and stands
    there chewing while the camera backs away up the street."""
    import props
    elaine = cast(c, "elaine", head="neutral")
    face = Face(c, elaine)
    elaine.place(998, pos=(0, 0, 0), yaw=8)
    lips = face.lips(0)
    chest = lambda f, x, y, z: elaine.where(f, "chest", local=(x, y, z))
    low_l = lambda f: chest(f, 0.07, -0.29, 0.03)
    at_mouth = lambda f: elaine.where(f, "head", local=(lips[0] + 0.075, lips[1] - 0.07, lips[2] - 0.085))
    elaine.pose(998, "snack", chest=[("z", 4)], head=[("x", 4), ("z", 15), ("y", -2)])   # looking up the street
    elaine.pose(1012, "snack", chest=[("z", 3)], head=[("x", 4), ("z", 11)], ease="spline")
    elaine.pose(1030, "snack", chest=[("z", -3)], head=[("x", 2), ("z", -8)], ease="in_out3")
    elaine.pose(1038, "snack", chest=[("x", 4)], head=[("x", 11)], ease="overshoot_soft")  # into the bite
    elaine.pose(1045, "snack", chest=[("x", -2)], head=[("x", -4), ("z", 5), ("y", 2)], ease="overshoot_soft")
    elaine.pose(1078, "snack", head=[("x", -3), ("z", 8), ("y", -2)], ease="spline")
    elaine.pose(KERB_END, "snack", head=[("x", -4), ("z", 3)], ease="spline")
    disney.overlap(elaine, "snappy", scale=0.85, exclude=("hand.L", "hand.R"))
    disney.alive(elaine, 998, KERB_END, style="elaine", amp=0.95, arms=0.25, seed=3)
    elaine.layer(lambda f: {"head": [("x", 2.0 * math.sin((f - 1044) * math.pi / 3.0))]} if f >= 1044 else {}, fade=2.0)
    face.blink(1024)
    face.bite(1038, hold=2)
    face.chew(1044, KERB_END, side="L")
    face.blink(1062)
    elaine.reach("hand.R", 998, lambda f: chest(f, -0.22, -0.26, 0.03), hint=(-0.7, 0.5, -0.8))
    elaine.reach("hand.L", 998, low_l, hint=(0.6, 0.4, -0.8))
    elaine.reach("hand.L", 1030, low_l, hint=(0.6, 0.4, -0.8))
    elaine.reach("hand.L", 1036, at_mouth, hint=(0.6, 0.2, -0.9), ease="out", arc=(0.04, -0.05, 0.03))
    elaine.reach("hand.L", 1042, at_mouth, hint=(0.6, 0.2, -0.9))
    elaine.reach("hand.L", 1050, low_l, hint=(0.6, 0.4, -0.8), ease="in_out3", arc=(0.03, -0.04, -0.02))
    frames = range(998, KERB_END + 1)
    bag = c.prop(props.bakery_bag, name="bag")
    hang = bag.points["hang"]
    carried(bag, frames, lambda f: _bag_pos(elaine, hang, f),
            lambda f: (3.0 * math.sin((f - 998) * 0.14), 1.5 * math.cos((f - 998) * 0.11), 18.0))
    mouth = lambda f: elaine.where(f, "head", local=lips)

    feed = [(1030, 0.0), (1036, 1.0), (1041, 1.0), (1050, 0.0)]
    for b in (0, 1):
        top = c.prop(props.muffin_top, name=f"top{b}", bitten=b, seed=4)
        for f in frames:
            pos, t = fed(feed, f, elaine.where(f, "hand.L", 1.0), mouth(f))
            top.key(f, pos=pos, rot=(-65.0 * t, 0.0, 180.0), ease="linear")
        top.visible(998, b == 0)
        top.visible(1041, b == 1)
    for f, dist, px in STREET:
        # FF7's girl was measured to the hem of her dress; her soles, and the shadow under them, are lower.
        # From f1008 to f1066 they were still 5-7 px above FF7's boots (T305, read off gridded frames),
        # which left the smudged pavement where FF7's legs had been showing under Elaine's feet
        low = 6.0 if 1006 <= f <= 1066 else 2.0 if f == 1004 else 0.0
        sole = (px[0], px[1] + 0.065 * 300 * HEIGHT["elaine"] / dist + low)
        frame_point(c, f, (0, 0, 0), 0, math.degrees(math.asin(0.45 / dist)), dist, sole, ease="linear")
    c.sun(az=-30, el=48, strength=1.9, color=(1.0, 0.95, 0.82), angle=20)
    c.sun(az=150, el=30, strength=0.5, color=(0.7, 0.8, 1.0), angle=30)
    c.ambient(0.16, (0.8, 0.85, 1.0))
    return elaine


# ---- the train's roof (shot 13): through the movie's own camera ---------------------------------

# Shot 13's frames carry FF7's camera (docs/FORMATS.md "Movie camera"), in the station's field
# units; the cuts work in metres from a point on the locomotive's top. By the time the camera
# finds the train (f1700) it has all but stopped: its top lies on one line in the field, the
# walkmesh's platform edge moved out to the middle of the track.
FIELD_UNIT = 1.0 / 57.0                       # metres to a field unit: the field's people stand about 100 units
TRACK = (0.1075, 1.0)                         # the track's way in the field's xy (x per y)
ROOF = (3828.0, 27000.0, 547.0)               # the middle of the boiler's top at y = 27000: the stage's origin


def from_field(p):
    """A field point -> the stage's metres."""
    return tuple((a - b) * FIELD_UNIT for a, b in zip(p, ROOF))


def on_roof(along, across=0.0, up=0.0):
    """A point on the locomotive's top, in metres: `along` back from the stage's origin toward
    the cars (the train came in the other way), `across` to its left looking back."""
    n = math.hypot(*TRACK)
    tx, ty = TRACK[0] / n, TRACK[1] / n
    return (along * tx + across * ty, along * ty - across * tx, up)


def movie_camera(c, first, last):
    """Key the stage's camera on every frame from FF7's camera blocks (the extraction's
    camera.bin, 40 bytes a frame): a field point p is at R p + T in the camera's space (x
    right, y down, z forward), so the camera stands at -R^T T looking along R's third row."""
    import struct
    from pathlib import Path
    from mathutils import Vector
    raw = (Path(c.job["out"]).parents[1] / "camera.bin").read_bytes()
    for f in range(first, last + 1):
        b = raw[f * 40:f * 40 + 40]
        r = [v / 4096.0 for v in struct.unpack_from("<9h", b, 0)]
        t = struct.unpack_from("<3i", b, 20)
        zoom = struct.unpack_from("<H", b, 36)[0]
        rows = (r[0:3], r[3:6], r[6:9])
        pos = [-(rows[0][i] * t[0] + rows[1][i] * t[1] + rows[2][i] * t[2]) for i in range(3)]
        fwd, up = Vector(rows[2]), -Vector(rows[1])
        q = fwd.to_track_quat("-Z", "Y")
        roll = math.degrees(math.atan2(up.dot(q @ Vector((1, 0, 0))), up.dot(q @ Vector((0, 1, 0)))))
        p = from_field(pos)
        c.camera.key(f, pos=p, target=tuple(a + b for a, b in zip(p, fwd)), zoom=zoom, roll=roll, ease="linear")


def riders(c, first, last, origin=(0.0, 0.0, 0.0), yaw=0.0):
    """Jerry and George on the locomotive's top, from `first` to `last`: Jerry at `origin`
    facing `yaw` (the way the train goes), feet apart, hands at his pockets, riding it like a
    hero: one look down at what has hold of his leg, and ahead again. George beside and behind
    him flat on his front, both hands round Jerry's ankle, head up, legs kicking for a hold:
    riding it like George. Both cuts with them in (shots 9 and 13) call this."""
    a = math.radians(yaw)

    def at(left, back, up=0.0):
        """A point by Jerry: metres to his left, behind him and up (at yaw 0 he faces -y, his left is +x)."""
        return (origin[0] + left * math.cos(a) - back * math.sin(a), origin[1] + left * math.sin(a) + back * math.cos(a), origin[2] + up)

    jerry = cast(c, "jerry", head="neutral")
    jerry.place(first, pos=origin, yaw=yaw)
    n = last - first
    jerry.pose(first, "ride")
    jerry.pose(first + n * 0.42, "ride", chest=[("x", 9)], head=[("x", -9), ("z", 4)], ease="in_out3")      # brakes bite
    jerry.pose(first + n * 0.58, "ride", chest=[("x", 7), ("z", 6)], neck=[("x", 8), ("z", 8)],
               head=[("x", 16), ("z", 24)], ease="overshoot")                                               # double-take down at George
    jerry.pose(first + n * 0.76, "ride", head=[("x", -8), ("z", -4)], ease="overshoot_soft")                # ...and ahead again
    jerry.pose(last, "ride", head=[("x", -6), ("z", -8)], ease="spline")
    disney.overlap(jerry, "snappy")
    disney.alive(jerry, first, last, style="jerry", amp=0.95, seed=5)
    george = cast(c, "george", head="neutral")
    feet, head = at(1.3, 1.65, 0.17), at(0.55, 0.12, 0.17)
    george.place(first, pos=feet, yaw=math.degrees(math.atan2(head[0] - feet[0], -(head[1] - feet[1]))), pitch=90)
    for f in range(first, last + 1):                                                               # smooth frantic staggered kicks
        t = (f - first) * math.pi / 5.4
        kl = math.sin(t)
        kr = math.sin(t + math.pi * 0.92)
        sl = math.sin(t - 0.7)
        sr = math.sin(t + math.pi * 0.92 - 0.7)
        george.pose(f, "cling", neck=[("x", -24)],
                    head=[("x", -34), ("z", 10 * math.sin(t * 0.5)), ("y", 4 * kl)],
                    **{"thigh.L": [("y", -14), ("x", 9 + 16 * kl)], "thigh.R": [("y", 14), ("x", 9 + 16 * kr)],
                       "shin.L": [("x", 24 + 17 * sl)], "shin.R": [("x", 24 + 17 * sr)]}, ease="linear")
    for hand, side in (("hand.L", 0.05), ("hand.R", -0.05)):
        george.reach(hand, first, lambda fr, side=side: jerry.where(fr, "shin.L", 0.75, offset=(side, 0.07, 0.0)), hint=(side * 8, 0.0, 1.0))
    return jerry, george

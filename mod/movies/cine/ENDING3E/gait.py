"""Contact-driven quadruped golden retriever descendant and puppies for ENDING3E."""

import math
from mathutils import Matrix, Vector
import air_bud

NECK = air_bud.NECK
TAIL = air_bud.TAIL
SHOULDER = air_bud.SHOULDER
HIP = air_bud.HIP
EAR_ROOT = air_bud.EAR_ROOT
JAW_ROOT = air_bud.JAW_ROOT

LEGS = ("FL", "FR", "BL", "BR")
# Canine rotary-gallop / joyous bounding phase offsets across the 4 paws
GAIT_OFFSETS = {"FL": 0.00, "FR": 0.18, "BL": 0.52, "BR": 0.70}


def paw_mesh(c, s, pup):
    """Compact golden retriever paw resting flush at z = 0, pointing toward -Y."""
    m = air_bud._Sculpt(c, ["coat", "feather", "pad"], s, pup=pup)
    ps = 1.24 if pup else 1.0
    # Rounded paw body + three toes + subtle dark pad underneath
    m.blob((0.0, -0.014 * ps, 0.024 * ps), (0.036 * ps, 0.048 * ps, 0.024 * ps), "feather", segs=(14, 10))
    for tx, ty in ((-0.017, -0.026), (0.0, -0.034), (0.017, -0.026)):
        m.blob((tx * ps, (-0.014 + ty) * ps, 0.017 * ps), (0.014 * ps, 0.019 * ps, 0.016 * ps), "feather", segs=(10, 8))
    m.blob((0.0, 0.008 * ps, 0.038 * ps), (0.027 * ps, 0.029 * ps, 0.028 * ps), "coat", segs=(12, 8))
    m.blob((0.0, -0.016 * ps, 0.008 * ps), (0.026 * ps, 0.030 * ps, 0.008 * ps), "pad", segs=(10, 6))
    ob = m.done("grounded paw", subsurf=1)
    floor = min(v.co.z for v in ob.data.vertices)
    for v in ob.data.vertices:
        v.co.z -= floor
    return ob, {"ankle": (0.0, 0.008 * ps * s, 0.040 * ps * s - floor), "sole": (0.0, 0.0, 0.0)}


def limb_segment(c, s, length, upper, front, pup):
    """Smooth tapered canine leg segment (0 -> -length along Z) with rounded joint caps."""
    m = air_bud._Sculpt(c, ["coat", "feather"], s, pup=pup)
    if upper:
        r_top = (0.052, 0.064) if front else (0.060, 0.080)
        r_mid = (0.045, 0.054) if front else (0.052, 0.066)
        r_bot = (0.036, 0.042) if front else (0.038, 0.046)
    else:
        r_top = (0.036, 0.042) if front else (0.037, 0.043)
        r_mid = (0.031, 0.035) if front else (0.031, 0.035)
        r_bot = (0.027, 0.029)
    pts = [(0.0, 0.0, 0.024), (0.0, 0.0, 0.0), (0.0, 0.0, -length * 0.5), (0.0, 0.0, -length), (0.0, 0.0, -length - 0.016)]
    radii = [r_top, r_top, r_mid, r_bot, (r_bot[0] * 0.8, r_bot[1] * 0.8)]
    m.tube(pts, radii, "coat", segs=12)
    # Flush rear feathering along forearm / thigh
    if (not upper and front) or (upper and not front):
        m.flap(
            [(0.0, 0.032, -length * 0.12), (0.0, 0.038, -length * 0.48), (0.0, 0.026, -length * 0.84)],
            [0.034, 0.040, 0.018],
            [0.028, 0.032, 0.014],
            (1, 0, 0),
            "feather",
        )
    return m.done("articulated leg segment", subsurf=1), {}


def two_link(a, b, l1, l2, bend_hint=None):
    """Planar 2-link IK joint position with safe reach clamping so leaps never raise."""
    delta = b - a
    d = delta.length
    lo = abs(l1 - l2) + 1e-4
    hi = (l1 + l2) * 0.996
    if d < 1e-6:
        axis = Vector((0.0, 0.0, -1.0))
        d = lo
    else:
        axis = delta / d
        d = max(lo, min(hi, d))
    hint = Vector((0.0, 1.0, 0.0)) if bend_hint is None else Vector(bend_hint)
    bend = hint - axis * hint.dot(axis)
    if bend.length < 1e-5:
        bend = axis.orthogonal()
    bend.normalize()
    along = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    perp = math.sqrt(max(0.0, l1 * l1 - along * along))
    return a + along * axis + perp * bend


class Retriever:
    """Four-legged IK golden retriever (adult descendant or puppy) for ENDING3E."""

    def __init__(self, c, name, adult=True, height=1.35):
        self.c, self.name, self.adult = c, name, adult
        self.pup = not adult
        self.s = height / air_bud.H0
        s = self.s
        pup = self.pup

        # Every prop starts with `f"{name} "` so family_camera.place_family parents the whole pup!
        self.body = c.prop(lambda st: air_bud.body(st, s, pup=pup, collar=False), name=f"{name} body")
        self.head = c.prop(lambda st: air_bud.head(st, s, pup=pup), name=f"{name} head")
        self.jaw = c.prop(lambda st: air_bud.jaw(st, s, pup=pup), name=f"{name} jaw")
        self.ears = {
            k: c.prop(lambda st, k=k: air_bud.ear(st, s, 1.0 if k == "L" else -1.0, pup=pup), name=f"{name} ear {k}")
            for k in "LR"
        }
        self.tail = c.prop(lambda st: air_bud.tail(st, s, pup=pup), name=f"{name} tail")
        self.neck = Vector(NECK) * s

        self.joints = {}
        self.lengths = {}
        self.feet = {}
        self.upper = {}
        self.lower = {}
        self.proof = []

        for k in LEGS:
            front = k[0] == "F"
            sg = 1.0 if k[1] == "L" else -1.0
            orig = SHOULDER if front else HIP
            self.joints[k] = Vector((sg * orig[0], orig[1], orig[2])) * s
            l1 = (0.218 if front else 0.222) * s
            l2 = (0.222 if front else 0.226) * s
            self.lengths[k] = (l1, l2)
            self.feet[k] = c.prop(lambda st: paw_mesh(st, s, pup), name=f"{name} paw {k}")
            self.upper[k] = c.prop(
                lambda st, l1=l1, front=front: limb_segment(st, s, l1 / s, True, front, pup),
                name=f"{name} upper {k}",
            )
            self.lower[k] = c.prop(
                lambda st, l2=l2, front=front: limb_segment(st, s, l2 / s, False, front, pup),
                name=f"{name} lower {k}",
            )

    def key_head_and_tail(self, f, M, *, nod=0.0, head_roll=0.0, head_yaw=0.0, head_shift=(0.0, 0.0, 0.0),
                          jaw_open=16.0, ears=(5.0, 4.0), wag=0.5, wag_phase=0.0, tail_pitch=10.0):
        s = self.s
        sc_head = 1.18 if self.pup else 1.0
        hsx, hsy, hsz = head_shift
        H_local = (
            Matrix.Translation(self.neck + Vector((hsx, hsy, hsz)))
            @ Matrix.Rotation(math.radians(head_yaw), 4, "Z")
            @ Matrix.Rotation(math.radians(head_roll), 4, "Y")
            @ Matrix.Rotation(math.radians(nod), 4, "X")
        )
        MH = M @ H_local
        air_bud.Dog._key(self.head, f, MH, "linear")

        J_local = (
            Matrix.Translation((JAW_ROOT[0] * sc_head * s, JAW_ROOT[1] * sc_head * s, JAW_ROOT[2] * sc_head * s))
            @ Matrix.Rotation(math.radians(jaw_open), 4, "X")
        )
        air_bud.Dog._key(self.jaw, f, MH @ J_local, "linear")

        eflare, esweep = ears
        for ek, sg in (("L", 1.0), ("R", -1.0)):
            E_local = (
                Matrix.Translation((EAR_ROOT[0] * sg * sc_head * s, EAR_ROOT[1] * sc_head * s, EAR_ROOT[2] * sc_head * s))
                @ Matrix.Rotation(math.radians(sg * eflare), 4, "Y")
                @ Matrix.Rotation(math.radians(esweep), 4, "X")
            )
            air_bud.Dog._key(self.ears[ek], f, MH @ E_local, "linear")

        wag_z = 34.0 * wag * math.sin(wag_phase)
        wag_x = tail_pitch + 7.0 * wag * math.cos(2.0 * wag_phase)
        T_local = (
            Matrix.Translation(tuple(v * s for v in TAIL))
            @ Matrix.Rotation(math.radians(wag_z), 4, "Z")
            @ Matrix.Rotation(math.radians(wag_x), 4, "X")
        )
        air_bud.Dog._key(self.tail, f, M @ T_local, "linear")
        return MH

    def key(self, f, speed, period, start, phase=0.0):
        """Joyous 4-legged golden retriever rotary gallop along the canyon floor (s01_canyon)."""
        s = self.s
        t = f / 15.0
        u = f / period + phase
        pos = Vector((start[0], start[1] - speed * t, 0.0))

        # Canine gallop suspension bounce, rhythmic spine flex pitch, and joyful bounding ear/tail follow-through
        bob = (0.032 if self.adult else 0.022) * s * (1.0 - math.cos(math.tau * u))
        pitch_bob = (6.5 if self.adult else 8.0) * math.sin(math.tau * u - 0.35)
        roll_bob = (2.2 if self.adult else 3.0) * math.sin(math.tau * u)
        M = (
            Matrix.Translation(pos + Vector((0.0, 0.0, bob)))
            @ Matrix.Rotation(math.radians(pitch_bob), 4, "X")
            @ Matrix.Rotation(math.radians(roll_bob), 4, "Y")
        )
        air_bud.Dog._key(self.body, f, M, "linear")

        # Head counter-stabilizes pitch smoothly while floppy ears bounce with secondary overlap!
        head_nod = -0.55 * pitch_bob - 4.0 + 3.5 * math.sin(math.tau * u - 0.9)
        ear_flare = 10.0 + 14.0 * (0.5 + 0.5 * math.sin(math.tau * u - 1.1))
        ear_sweep = 14.0 + 10.0 * math.cos(math.tau * u - 0.8)
        self.key_head_and_tail(
            f,
            M,
            nod=head_nod,
            head_roll=2.5 * math.sin(math.tau * u),
            jaw_open=17.0 + 3.0 * math.sin(math.tau * u),
            ears=(ear_flare, ear_sweep),
            wag=0.55 if self.adult else 0.75,
            wag_phase=math.tau * u * 1.5,
            tail_pitch=-6.0 - 8.0 * math.sin(math.tau * u - 0.7),
        )

        duty = 0.42
        for k in LEGS:
            j = self.joints[k]
            l1, l2 = self.lengths[k]
            offset = phase + GAIT_OFFSETS[k]
            q = f / period + offset
            cycle = math.floor(q)
            p = q - cycle
            touchdown = (cycle - offset) * period / 15.0
            y = start[1] - speed * (touchdown + duty * period / 30.0) + j.y
            z = 0.0
            if p > duty:
                v = (p - duty) / (1.0 - duty)
                e = v * v * (3.0 - 2.0 * v)
                y -= speed * period / 15.0 * e
                z = (0.105 if self.adult else 0.072) * s * (math.sin(math.pi * v) ** 1.6)
            footpos = Vector((start[0] + j.x, y, z))
            self.feet[k].key(f, pos=footpos, ease="linear")
            ankle = footpos + Vector(self.feet[k].points["ankle"])
            hip = M @ j
            knee = two_link(hip, ankle, l1, l2, bend_hint=(0.0, 1.0, 0.0))
            for prop, a_pt, b_pt in ((self.upper[k], hip, knee), (self.lower[k], knee, ankle)):
                delta = b_pt - a_pt
                turn = Vector((0.0, 0.0, -1.0)).rotation_difference(delta.normalized()).to_matrix().to_4x4()
                air_bud.Dog._key(prop, f, Matrix.Translation(a_pt) @ turn, "linear")
            self.proof.append({
                "frame": f,
                "side": k,
                "stance": p <= duty,
                "cycle": cycle,
                "sole": list(footpos),
                "length_error": max(abs((hip - knee).length - l1), abs((knee - ankle).length - l2)),
            })


# Preserve drop-in class alias
Bird = Retriever


def bake_motion(c, dogs, settings):
    """Dense baked motion for final temporal/shutter sampling (linear keys avoid contact overshoot)."""
    subframes = [c.first + i / 8 for i in range((c.last - c.first) * 8 + 1)]
    for f in subframes:
        for dog, settings_row in zip(dogs, settings):
            dog.key(f, *settings_row)
    for prop in c.props.values():
        prop.bake(subframes)
    configured = False

    def interpolate(frame):
        nonlocal configured
        if configured:
            return
        for prop in c.props.values():
            if not prop.obj.animation_data or not prop.obj.animation_data.action:
                continue
            action = prop.obj.animation_data.action
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        for curve in bag.fcurves:
                            for key in curve.keyframe_points:
                                key.interpolation = "LINEAR"
                        qs = {curve.array_index: curve for curve in bag.fcurves if curve.data_path == "rotation_quaternion"}
                        if len(qs) == 4:
                            previous = None
                            for index in range(len(qs[0].keyframe_points)):
                                keys = [qs[k].keyframe_points[index] for k in range(4)]
                                values = [key.co.y for key in keys]
                                if previous is not None and sum(a * b for a, b in zip(previous, values)) < 0:
                                    values = [-v for v in values]
                                    for key, value in zip(keys, values):
                                        key.co.y = value
                                previous = values
        configured = True

    c.each_frame(interpolate)

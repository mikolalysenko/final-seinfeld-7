"""Adult golden retriever rock bounds; puppies scramble up the connected talus ramps."""

import math
from mathutils import Matrix, Vector
import air_bud
import gait as rig

Bird = rig.Retriever
Retriever = rig.Retriever
LEGS = rig.LEGS
GAIT_OFFSETS = rig.GAIT_OFFSETS

ORIGIN = 190 / 15 * 1.4
STEPS = [-28.4, -31.4, -34.4, -37.4, -40.4]
HOPS = [
    (484, 504, ORIGIN - 1.4 * 484 / 15, -30.6, 0, 1, 1.25),
    (516, 536, -30.6, -33.6, 1, 2, 1.25),
    (542, 562, -33.6, -36.6, 2, 3, 1.25),
    (568, 588, -36.6, -39.6, 3, 4, 1.25),
    (594, 614, -39.6, -44.2, 4, 5, 1.9),
]


def height(x, y):
    ramp = max(0, min(5, (-y - 27.6) / 3))
    step = sum(y <= edge for edge in STEPS)
    blend = max(0, min(1, (abs(x) - 0.75) / 0.40))
    blend = blend * blend * (3 - 2 * blend)
    return (1 - blend) * step + blend * ramp


def root_x(f, start):
    target = {-1.2: -1.4, 0.8: 1.4}.get(start, start)
    t = max(0, min(1, (f - 430) / 50))
    return start + (target - start) * t * t * (3 - 2 * t)


def root_y(f, start, stop=None):
    if stop is None or f <= stop - 10:
        return start - 1.4 * f / 15
    a = stop - 10
    y0 = start - 1.4 * a / 15
    t = min(10, f - a)
    return y0 - 1.4 / 15 * (t - t * t / 20)


def pose(
    b,
    f,
    root,
    soles,
    angles=None,
    tilt=0.0,
    roll=0.0,
    yaw=0.0,
    nod=0.0,
    head_roll=0.0,
    head_shift=(0.0, 0.0, 0.0),
    head_yaw=0.0,
    jaw_open=16.0,
    ears=(6.0, 5.0),
    wag=0.55,
    wag_phase=0.0,
    tail_pitch=10.0,
    stance=None,
    cycle=0,
):
    yaw_m = Matrix.Rotation(math.radians(yaw), 4, "Z")
    M = (
        Matrix.Translation(Vector(root))
        @ yaw_m
        @ Matrix.Rotation(math.radians(tilt), 4, "X")
        @ Matrix.Rotation(math.radians(roll), 4, "Y")
    )
    air_bud.Dog._key(b.body, f, M, "linear")

    if isinstance(head_shift, (int, float)):
        head_shift = (0.0, head_shift, 0.0)
    b.key_head_and_tail(
        f,
        M,
        nod=nod,
        head_roll=head_roll,
        head_yaw=head_yaw,
        head_shift=head_shift,
        jaw_open=jaw_open,
        ears=ears,
        wag=wag,
        wag_phase=wag_phase,
        tail_pitch=tail_pitch,
    )

    bend_hint = yaw_m.to_3x3() @ Vector((0.0, 1.0, 0.0))
    for k, sole in soles.items():
        slope_ang = (angles or {}).get(k, 0.0)
        footM = Matrix.Translation(Vector(sole)) @ yaw_m @ Matrix.Rotation(slope_ang, 4, "X")
        air_bud.Dog._key(b.feet[k], f, footM, "linear")
        hip = M @ b.joints[k]
        ankle = footM @ Vector(b.feet[k].points["ankle"])
        l1, l2 = b.lengths[k]
        knee = rig.two_link(hip, ankle, l1, l2, bend_hint=bend_hint)
        for prop, a_pt, z_pt in ((b.upper[k], hip, knee), (b.lower[k], knee, ankle)):
            delta = z_pt - a_pt
            turn = Vector((0.0, 0.0, -1.0)).rotation_difference(delta.normalized()).to_matrix().to_4x4()
            air_bud.Dog._key(prop, f, Matrix.Translation(a_pt) @ turn, "linear")
        b.proof.append({
            "frame": f,
            "side": k,
            "stance": (stance or {}).get(k, False),
            "cycle": cycle if not isinstance(cycle, dict) else cycle[k],
            "sole": list(sole),
            "ankle": list(ankle),
            "angle": slope_ang,
            "length_error": max(abs((hip - knee).length - l1), abs((knee - ankle).length - l2)),
        })


def ground(b, f, start, period, phase=0.0, stop=None, apply=True):
    x0, y0 = start
    x = root_x(f, x0)
    u = f / period + phase
    y = root_y(f, y0, stop)
    activity = 1.0 if stop is None else max(0.0, min(1.0, (stop + period - f) / period))
    bob = (0.032 if b.adult else 0.022) * b.s * (1.0 - math.cos(math.tau * u)) * activity
    pitch_bob = (6.5 if b.adult else 7.5) * math.sin(math.tau * u - 0.35) * activity
    roll_bob = (2.4 if b.adult else 3.2) * math.sin(math.tau * u) * activity

    # Natural terrain slope pitch along the talus ramp so all 4 legs sit naturally on the incline!
    slope_root = (height(x, y - 0.25) - height(x, y + 0.25)) / 0.5
    terrain_tilt = -math.degrees(math.atan(slope_root)) * 0.72

    idle = 1.0 - activity
    idle_nod = 4.0 * math.sin(f * 0.16 + phase * 6.0) * idle
    idle_yaw = (11.0 if not b.adult else 7.0) * math.sin(f * 0.11 + phase * 9.0) * idle
    idle_roll = 4.5 * math.sin(f * 0.13 + phase * 4.0) * idle

    root = (x, y, height(x, y) + bob)
    soles = {}
    angles = {}
    stances = {}
    cycles = {}
    duty = 0.42
    for k in rig.LEGS:
        j = b.joints[k]
        off = phase + rig.GAIT_OFFSETS[k]
        q = f / period + off
        cycle = math.floor(q)
        p = q - cycle
        touch = (cycle - off) * period
        fy = root_y(touch + duty * period / 2.0, y0, stop) + j.y
        fx = root_x(touch + duty * period / 2.0, x0) + j.x
        lift = 0.0
        if p > duty:
            v = (p - duty) / (1.0 - duty)
            e = v * v * (3.0 - 2.0 * v)
            fy += (root_y(touch + period + duty * period / 2.0, y0, stop) + j.y - fy) * e
            fx += (root_x(touch + period + duty * period / 2.0, x0) + j.x - fx) * e
            lift = (0.105 if b.adult else 0.072) * b.s * (math.sin(math.pi * v) ** 1.6) * activity
        slope = (height(fx, fy + 0.001) - height(fx, fy - 0.001)) / 0.002
        angle = math.atan(slope)
        rotation = Matrix.Rotation(angle, 4, "X")
        offset = max(
            height(fx + (rotation @ v.co).x, fy + (rotation @ v.co).y) - (rotation @ v.co).z
            for v in b.feet[k].obj.data.vertices
        )
        soles[k] = (fx, fy, offset + lift)
        angles[k] = angle
        stances[k] = p <= duty or activity == 0
        cycles[k] = cycle

    if apply:
        nod = (-0.5 * pitch_bob - 4.0) * activity + idle_nod
        ear_flare = (9.0 + 13.0 * (0.5 + 0.5 * math.sin(math.tau * u - 1.1))) * activity + (5.0 + 3.0 * math.sin(f * 0.2)) * idle
        ear_sweep = (14.0 + 10.0 * math.cos(math.tau * u - 0.8)) * activity + 4.0 * idle
        pose(
            b,
            f,
            root,
            soles,
            angles,
            tilt=terrain_tilt + pitch_bob,
            roll=roll_bob,
            nod=nod,
            head_roll=idle_roll,
            head_yaw=idle_yaw,
            jaw_open=16.0 + 3.0 * math.sin(f * 0.4),
            ears=(ear_flare, ear_sweep),
            wag=0.65 if not b.adult else 0.50,
            wag_phase=f * 0.48 + phase * 6.0,
            tail_pitch=-4.0 - 6.0 * math.sin(math.tau * u - 0.7) * activity + 4.0 * idle,
            stance=stances,
            cycle=cycles,
        )
    return root, soles, angles


def adult(b, f):
    if f < 484:
        # Canine coil-crouch anticipation right before the first cliff leap (f479..484)
        if f >= 479:
            root, soles, angles = ground(b, f, (0, ORIGIN), 10, apply=False)
            u = (f - 479) / 5.0
            crouch = math.sin(math.pi * u * 0.5)
            pose(
                b,
                f,
                (root[0], root[1], root[2] - 0.085 * b.s * crouch),
                soles,
                angles,
                tilt=14.0 * crouch,
                nod=-18.0 * crouch,
                jaw_open=18.0,
                ears=(8.0 + 10.0 * crouch, 14.0 + 14.0 * crouch),
                wag=0.2,
                wag_phase=f * 0.5,
                tail_pitch=-10.0 * crouch,
                stance={k: True for k in rig.LEGS},
                cycle=48,
            )
            return
        return ground(b, f, (0, ORIGIN), 10)

    for index, (a, z, y0, y1, h0, h1, arc) in enumerate(HOPS):
        if f <= z:
            t = max(0.0, min(1.0, (f - a) / (z - a)))
            if index == 0:
                initial_root, initial_feet, _ = ground(b, 484, (0, ORIGIN), 10, apply=False)
                offsets = {k: Vector(p) - Vector(initial_root) for k, p in initial_feet.items()}
            else:
                offsets = {k: Vector((b.joints[k].x, b.joints[k].y, 0.0)) for k in rig.LEGS}
            y = y0 + (y1 - y0) * t
            initial_z = initial_root[2] if index == 0 else h0
            zpos = initial_z + (h1 - initial_z) * t + 4.0 * arc * t * (1.0 - t)
            root = (0.0, y, zpos)
            soles = {}
            for k in rig.LEGS:
                j = b.joints[k]
                front = k[0] == "F"
                target = Vector((j.x, j.y, 0.0))
                ease = min(1.0, t * 3.0)
                ease = ease * ease * (3.0 - 2.0 * ease)
                offset = offsets[k].lerp(target, ease)
                # Athletic golden retriever bound: front paws reach forward-up during ascent & reach down for landing;
                # hind paws drive back cleanly in midair then tuck forward to land!
                air = math.sin(math.pi * t)
                if front:
                    dy = (-0.18 * (1.0 - t) - 0.10 * t) * b.s * air
                    dz = (0.14 * (1.0 - 0.65 * t)) * b.s * air
                else:
                    dy = (0.20 * (1.0 - t) - 0.06 * t) * b.s * air
                    dz = (0.12 * (1.0 - 0.4 * t)) * b.s * air
                soles[k] = Vector(root) + offset + Vector((0.0, dy, dz))
            stances = {k: (t == 1 or (t == 0 and index > 0)) for k in rig.LEGS}
            cycle = 2000 + index if t == 1 else (2000 + index - 1 if index else 48)
            # Launch nose-up (-22 deg) -> crest level -> landing dive (+18 deg)
            hop_tilt = -22.0 * math.sin(math.pi * min(1.0, t * 1.35)) + 18.0 * max(0.0, (t - 0.52) / 0.48) * math.sin(math.pi * t)
            hop_nod = -hop_tilt * 0.55 - 4.0
            pose(
                b,
                f,
                root,
                soles,
                tilt=hop_tilt,
                nod=hop_nod,
                jaw_open=20.0,
                ears=(18.0 * math.sin(math.pi * t) + 6.0, 28.0 * math.sin(math.pi * t) + 8.0),
                wag=0.25,
                wag_phase=f * 0.5,
                tail_pitch=-12.0 * math.sin(math.pi * t),
                stance=stances,
                cycle=cycle,
            )
            return

        next_a = HOPS[index + 1][0] if index + 1 < len(HOPS) else float("inf")
        if f < next_a:
            # 1. Cushioned front-paw landing absorption (f in [z, z+6])
            land_t = min(1.0, (f - z) / 6.0)
            land_dip = 0.085 * b.s * (math.sin(math.pi * land_t) ** 1.3)
            land_tilt = 12.0 * math.sin(math.pi * land_t)
            # 2. Anticipation crouch before the NEXT cliff leap (last 5 frames before next_a)
            ant_dip = ant_tilt = ant_nod = 0.0
            if next_a < 1e9 and f >= next_a - 5.0:
                au = (f - (next_a - 5.0)) / 5.0
                ac = math.sin(math.pi * au * 0.5)
                ant_dip = 0.090 * b.s * ac
                ant_tilt = 14.0 * ac
                ant_nod = -18.0 * ac
            # 3. Noble summit lookout over green reclaimed Midgar after the final hop
            is_summit = next_a > 1e8 and f > z + 6
            summit_yaw = 10.0 * math.sin((f - z) * 0.065) if is_summit else 0.0
            summit_nod = -6.0 + 3.0 * math.cos((f - z) * 0.11) if is_summit else 0.0
            summit_roll = 3.5 * math.sin((f - z) * 0.08) if is_summit else 0.0
            soles = {k: (b.joints[k].x, y1 + b.joints[k].y, h1) for k in rig.LEGS}
            pose(
                b,
                f,
                (0.0, y1, h1 - max(land_dip, ant_dip)),
                soles,
                tilt=land_tilt + ant_tilt,
                nod=ant_nod + summit_nod - 0.35 * land_tilt,
                head_roll=summit_roll,
                head_yaw=summit_yaw,
                jaw_open=15.0 + 2.5 * math.sin(f * 0.35),
                ears=(5.0 + 8.0 * math.sin(math.pi * land_t), 6.0 + 12.0 * math.sin(math.pi * land_t)),
                wag=0.60 if is_summit else 0.35,
                wag_phase=f * 0.42,
                tail_pitch=-2.0 if is_summit else -10.0,
                stance={k: True for k in rig.LEGS},
                cycle=2000 + index,
            )
            return


def keys(c, dogs, first, last, dense=False):
    times = [first + i / (8 if dense else 1) for i in range(int((last - first) * (8 if dense else 1)) + 1)]
    for f in times:
        adult(dogs[0], f)
        ground(dogs[1], f, (-1.2, ORIGIN + 0.6), 5, 0.13, 675)
        ground(dogs[2], f, (0.8, ORIGIN + 1.6), 5, 0.46, 702)
    if dense:
        for prop in c.props.values():
            prop.bake(times)
        configured = False

        def linear(frame):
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
                                for i in range(len(qs[0].keyframe_points)):
                                    kk = [qs[k].keyframe_points[i] for k in range(4)]
                                    values = [key.co.y for key in kk]
                                    if previous is not None and sum(a * b for a, b in zip(previous, values)) < 0:
                                        values = [-v for v in values]
                                        for key, v in zip(kk, values):
                                            key.co.y = v
                                    previous = values
            configured = True

        c.each_frame(linear)

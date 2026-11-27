"""Development crew shot: brace at the rail while Peterman keeps reading."""

import bpy, math, json
import numpy as np
from pathlib import Path
from mathutils import Vector, Quaternion
import air_bud, disney, gang
from geometry import cube, mat


def build(c):
    c.poses.update(gang.POSES)
    # Break lockstep unison: each character reacts on their own beat with distinct weight,
    # head focus, and free-right-arm counterbalance while hand.L stays calibrated to the rail!
    specs = [
        ("frank", 1.85, "frank", [
            (391, 2, -12, -74, 8, -18, 0.0, None),
            (402, 1, -10, -72, 10, -20, 0.0, "antic_soft"),         # stubbornly notices late
            (412, 20, -16, -58, 22, -38, -0.020, "overshoot"),      # heavy stout brace (right arm swings back/out, clear of rail)
            (422, 12, -8, -66, 14, -28, -0.010, "spline"),
            (431, 8, -14, -71, 10, -22, -0.005, "spline"),
            (440, 6, -12, -73, 8, -20, -0.003, "smooth"),
        ]),
        ("george", -1.40, "george", [
            (391, 1, 6, -74, 8, -24, 0.0, None),
            (399, 0, 12, -68, 12, -32, -0.005, "antic_soft"),       # jumpy: reacts first!
            (408, 24, -8, -46, 26, -54, -0.032, "snap"),            # deep panicked flinch & counterbalance right arm behind rail
            (418, 15, 14, -58, 18, -40, -0.018, "overshoot_soft"),
            (429, 9, 6, -66, 12, -30, -0.008, "spline"),
            (440, 6, 4, -72, 8, -24, -0.004, "smooth"),
        ]),
        ("elaine", 0.32, "elaine", [
            (391, 1, 4, -76, 8, -18, 0.0, None),
            (400, 0, 8, -74, 10, -22, -0.004, "antic_soft"),
            (410, 17, 14, -56, 22, -36, -0.022, "overshoot"),       # nimble athletic counterbalance clear of rail
            (420, 10, 2, -66, 14, -26, -0.010, "spline"),
            (430, 7, 6, -72, 10, -20, -0.005, "spline"),
            (440, 5, 4, -75, 8, -18, -0.002, "smooth"),
        ]),
    ]
    for idx, (name, x, style, keys) in enumerate(specs):
        a = c.actor(name, head="neutral")
        a.place(391, pos=(x, -0.55, 0))
        a.place(440, pos=(x, -0.55, 0))
        for f, lean, hz, uay, uax, fax, shift_z, ease in keys:
            a.pose(
                f,
                {
                    "_base": "stand",
                    "_shift": (0.0, 0.0, shift_z),
                    "spine": [("x", lean * 0.65), ("z", hz * 0.25)],
                    "chest": [("x", lean * 0.45), ("z", hz * 0.3)],
                    "neck": [("x", 4 - lean * 0.15), ("z", hz * 0.35)],
                    "head": [("x", 10 - lean * 0.25), ("z", hz)],
                    "upper_arm.L": [("y", 40), ("z", -25)],
                    "forearm.L": [("y", 20)],
                    # Curl fingers downward around the front of the rail (George's rig rolls 270 so -y curls down)
                    "fingers.L": [("y", -55 if name == "george" else (68 if name == "frank" else 58))],
                    "upper_arm.R": [("y", uay), ("x", uax)],
                    "forearm.R": [("x", fax)],
                },
                ease=ease,
            )
        # Apply living breath & overlap on torso/head/right arm BEFORE rail calibration
        # (excluding hand.L & fingers.L so the exact rail contact solver converges cleanly!)
        disney.overlap(a, "snappy" if name != "frank" else "heavy", scale=0.75,
                       exclude=("hand.L", "fingers.L"))
        disney.alive(a, 391, 440, style=style, amp=0.75, arms=0.0, hips=0.15, seed=idx + 1)
        body = next(o for o in a.meshes if o.name.endswith(" body"))
        groups = {g.index: g.name for g in body.vertex_groups}
        selected = [
            v
            for v in body.data.vertices
            if sum(
                g.weight for g in v.groups if groups[g.group] in ["hand.L", "fingers.L"]
            )
            > 0.5
        ]
        coords = np.array([(*v.co, 1) for v in selected])
        weights = {}
        for i, v in enumerate(selected):
            for g in v.groups:
                name = groups[g.group]
                if name in a.skel.rest:
                    weights.setdefault(name, np.zeros(len(selected)))[i] = g.weight
        norm = sum(weights.values())

        def hand_points(f):
            root, _, move, posed = a.state(f)
            points = np.zeros((len(coords), 4))
            for bone, w in weights.items():
                M = np.array(root @ a.fit @ posed[bone] @ a.skel.rest[bone].inverted())
                points += (coords @ M.T) * (w / norm)[:, None]
            return points[:, :3]

        # Frank has a larger stylized palm (~13 cm), so seat his wrist slightly further back on the rail
        wrist_y = -0.91 if a.name == "frank" else -0.96
        initial = Vector((x + 0.20, wrist_y, 1.08))
        a.reach("hand.L", 391, initial, hint=(0.3, 0.2, -1))
        a.aim("hand.L", 391, initial + Vector((0, -0.13, 0)))
        roll_deg = 270 if a.name == "george" else 90
        desired = (
            Quaternion(
                Vector((0, -1, 0)), math.radians(roll_deg)
            )
            @ a.bone(391, "hand.L").to_quaternion()
        )
        a.aims.pop("hand.L")
        a._cache.clear()

        def wrist_at(f, z):
            wrist = Vector((x + 0.20, wrist_y, z))
            a.reach("hand.L", f, wrist, hint=(0.3, 0.2, -1))
            root, solved, move, _ = a.state(f)
            basis, shift = base_poses[f]
            basis = dict(basis)
            posed = a.skel.fk(solved, move)
            name = "hand.L"
            parent = a.skel.parent[name]
            local = (posed[parent] @ a.skel.rel[name]).to_quaternion()
            to_arm = (root @ a.fit).to_quaternion().conjugated()
            wanted = to_arm @ desired @ a.skel.rest[name].to_quaternion()
            basis[name] = local.conjugated() @ wanted
            a.pose_keys.key(f, (basis, shift))
            a._cache.clear()
            return wrist

        targets = {}
        base_poses = {f: a.pose_keys.at(f) for f in range(391, 441)}
        for f in range(391, 441):
            lo, hi = 0.94, 1.28
            for _ in range(16):
                z = (lo + hi) / 2
                wrist = wrist_at(f, z)
                p = hand_points(f)
                gap = (
                    np.sqrt((p[:, 1] + 1.05) ** 2 + (p[:, 2] - 0.96) ** 2).min() - 0.043
                )
                if gap < 0.0006:
                    lo = z
                else:
                    hi = z
            z = hi
            wrist = wrist_at(f, z)
            targets[f] = list(wrist)
        a.bake(range(391, 441))
        # Check the evaluated armature result too: its deformation can differ
        # slightly from the linear skinning approximation used by the first fit.
        calibration = []
        ids = [v.index for v in selected]
        for f in range(391, 441):
            start_z = targets[f][2]
            for iteration in range(6):
                c.scene.frame_set(f)
                bpy.context.view_layer.update()
                ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
                actual = ev.to_mesh()
                points = [ev.matrix_world @ actual.vertices[i].co for i in ids]
                nearest = min(
                    points, key=lambda p: (p.y + 1.05) ** 2 + (p.z - 0.96) ** 2
                )
                radius = math.hypot(nearest.y + 1.05, nearest.z - 0.96)
                gap = radius - 0.043
                ev.to_mesh_clear()
                if gap >= 0.00055:
                    break
                derivative = max(0.15, (nearest.z - 0.96) / radius)
                targets[f][2] += (0.0007 - gap) / derivative
                wrist_at(f, targets[f][2])
                a.bake([f])
            else:
                raise ValueError(f"{a.name} rail contact did not converge at {f}")
            calibration.append(
                {
                    "frame": f,
                    "wrist_lift_m": targets[f][2] - start_z,
                    "evaluated_radial_gap_m": gap,
                    "iterations": iteration,
                }
            )
        (Path(c.job["out"]) / (a.name + "-rail-targets.json")).write_text(
            json.dumps(targets, indent=2)
        )
        (Path(c.job["out"]) / (a.name + "-rail-calibration.json")).write_text(
            json.dumps(calibration, indent=2)
        )
    # Air Bud braces on a broad cargo box beside Elaine: crouch anticipation -> wind-swept brace -> happy recovery
    crate = mat("shipping crate", (0.21, 0.12, 0.052))
    cube("cargo box", (-0.66, -0.28, 0.27), (0.68, 0.72, 0.54), crate, 0.018)
    dog = air_bud.Dog(c, height=0.78, name="air bud", pup=False, collar=True)
    for f in range(391, 441):
        # Jolt envelope: brief crouch anticipation (f399..402), braced lurch peak (f402..418), settle (f418..440)
        t = max(0.0, min(1.0, (f - 402) / 18.0))
        jolt = math.sin(math.pi * t) ** 0.75 if 402 <= f <= 422 else 0.0
        ant = max(0.0, 1.0 - abs(f - 400.5) / 2.5) if 398 <= f <= 403 else 0.0
        crouch = 0.045 * ant + 0.070 * jolt
        pitch = 4.0 * ant + 9.0 * jolt + 1.5 * math.sin((f - 391) * 0.22)
        head_pitch = -6.0 * ant + 10.0 * jolt * math.cos((f - 402) * 0.35) - 3.0 * math.sin((f - 391) * 0.20)
        head_roll = 6.0 * math.sin((f - 414) * 0.28) * (1.0 - jolt * 0.6) if f > 414 else 3.0 * math.sin((f - 391) * 0.16)
        head_yaw = 10.0 * math.sin((f - 391) * 0.16) + 9.0 * jolt
        jaw = 15.0 + 11.0 * jolt + 2.5 * math.sin((f - 391) * 0.55)
        ear_flare = 4.0 + 16.0 * jolt + 4.0 * abs(math.sin((f - 391) * 0.30))
        ear_sweep = 4.0 + 26.0 * jolt
        brace = 16.0 * jolt + 6.0 * ant
        dog.key(
            f,
            (-0.66, -0.28, 0.542),
            yaw=-26 + 4.0 * jolt,
            pitch=pitch,
            head=(head_pitch, head_roll, head_yaw),
            jaw_open=jaw,
            ears=(ear_flare, ear_sweep),
            wag=0.55 * (1.0 - 0.65 * jolt),
            wag_phase=(f - 391) * 0.55,
            tail_pitch=-2.0 - 14.0 * jolt,
            crouch=crouch,
            leg_angles={"FL": -brace, "FR": -brace * 0.85, "BL": brace * 0.9, "BR": brace},
        )
    import peterman

    objs = set(peterman.build())
    headroot = bpy.data.objects.new("Peterman reading head", None)
    c.scene.collection.objects.link(headroot)
    headroot.location = (0, 0.12, 1.90)
    bpy.context.view_layer.update()
    for o in objs:
        if o.name.startswith(
            (
                "Peterman continuous face",
                "combed silver hair",
                "ear",
                "eye white",
                "blue eye",
                "heavy brow",
                "upper eyelid",
                "closed mouth",
            )
        ):
            M = o.matrix_world.copy()
            o.parent = headroot
            o.matrix_world = M
    objs.add(headroot)
    root = bpy.data.objects.new("Peterman rolling tiger", None)
    c.scene.collection.objects.link(root)
    for o in objs:
        if o.parent is None:
            o.parent = root
    root.scale = (0.92, 0.92, 0.92)
    for f in range(391, 441):
        shift = gang.at_keys(
            [(391, 0), (402, 0), (417, 0.25), (426, 0.155), (433, 0.178), (440, 0.17)], f
        )
        # Subtle rolling recoil rock as the tiger hits its stop, while Peterman barely looks up
        rock = 2.4 * math.sin((f - 414) * 0.45) * math.exp(-max(0.0, f - 414) * 0.15) if f >= 414 else 0.0
        root.location = (-3.09 + shift, -0.22, 0)
        root.rotation_euler.y = math.radians(rock)
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)
        headroot.rotation_euler.x = math.radians(
            22 + 3.0 * math.sin((f - 391) / 49 * math.pi) - 0.6 * rock
        )
        headroot.rotation_euler.z = math.radians(2.5 * math.sin((f - 391) * 0.11))
        headroot.keyframe_insert("rotation_euler", frame=f)
        for wheel in [o for o in objs if o.name.startswith("small wheel")]:
            wheel.rotation_mode = "QUATERNION"
            wheel.rotation_quaternion = Quaternion(
                Vector((0, 1, 0)), shift / (0.07 * 0.92)
            ) @ Quaternion(Vector((0, 0, 1)), math.pi / 2)
            wheel.keyframe_insert("rotation_quaternion", frame=f)

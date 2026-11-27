"""Private blocking: continuous collapse around the hips, then George's aid."""

import math
import disney
import gang
from mathutils import Vector


def mix(keys, f):
    return gang.at_keys(keys, f)


def build(c):
    c.poses.update(gang.POSES)
    e = c.actor("elaine", head="neutral")
    g = c.actor("george", head="neutral")
    # Canonical bodies and faces; no mouth mesh or new facial distortion.
    headache = {
        "_base": "stand",
        "spine": [("x", 4)],
        "head": [("x", -8), ("z", -8)],
        "upper_arm.L": [("y", 12), ("z", -55)],
        "forearm.L": [("y", 70), ("z", -30)],
        "upper_arm.R": [("y", -76), ("x", 6)],
        "forearm.R": [("x", -35)],
    }
    for f, pose, ease in [
        (661, headache, None),
        (
            678,
            {
                **headache,
                "spine": [("x", 5), ("y", 3)],
                "chest": [("x", 2), ("y", 2)],
                "head": [("x", -4), ("z", -12), ("y", 5)],               # dizzy sway & wince
            },
            "spline",
        ),
        (
            690,
            {
                **headache,
                "spine": [("x", 2), ("y", -3)],
                "chest": [("x", -2)],
                "head": [("x", -10), ("z", -6), ("y", -4)],
                "thigh": [("x", -8)],
                "shin": [("x", 16)],                                     # knees start softening
            },
            "in_out3",
        ),
        (
            711,
            {
                "_base": "stand",
                "thigh": [("x", -42)],
                "shin": [("x", 75)],
                "spine": [("x", -8), ("y", 4)],
                "chest": [("x", -6)],
                "neck": [("x", 4)],
                "head": [("x", 8), ("y", -6)],
                "upper_arm": [("y", 48), ("x", -24)],                    # softer limp elbows instead of stiff sticks
                "forearm": [("x", -44)],
                "upper_arm.R": [("y", -86), ("x", -18)],
                "forearm.R": [("x", -36)],
            },
            "in",
        ),
        (
            721,
            {
                "_base": "stand",
                "thigh": [("x", -85)],
                "shin": [("x", 20)],
                "spine": [("x", -4), ("y", 3)],
                "chest": [("x", -3)],
                "neck": [("x", 8)],
                "head": [("x", 14), ("z", 4), ("y", -4)],
                "upper_arm": [("y", 36), ("x", -22)],
                "forearm": [("x", -38)],
                "upper_arm.R": [("y", -88), ("x", -16)],
                "forearm.R": [("x", -32)],
            },
            "spline",
        ),
        (
            737,
            {
                "_base": "stand",
                "thigh": [("x", -45)],
                "shin": [("x", 12)],
                "neck": [("x", 10)],
                "head": [("x", 18), ("z", 6)],
                "upper_arm": [("y", 60), ("x", -10)],
                "forearm": [("x", -22)],
                "upper_arm.R": [("y", -90), ("x", -14)],
                "forearm.R": [("x", -18)],
            },
            "in",
        ),
        (
            748,
            {
                "_base": "supine",
                "upper_arm.R": [("y", -88)],
                "forearm.R": [("x", -10)],
                "neck": [("x", 12)],
                "head": [("x", 22), ("z", 8)],
            },
            "out",
        ),
        (
            796,
            {
                "_base": "supine",
                "upper_arm.R": [("y", -88)],
                "forearm.R": [("x", -10)],
                "neck": [("x", 12)],
                "head": [("x", 22), ("z", 8)],
            },
            "smooth",
        ),
    ]:
        e.pose(f, pose, ease=ease)
    # Limp gravity follow-through & gentle breathing (hips=0 keeps supine deck/hair height exact!)
    disney.overlap(e, "limp", scale=0.75, exclude=("hand.L", "fingers.L", "legs"))
    disney.alive(e, 661, 796, style="elaine", amp=0.55, sway=0.5, arms=0.0, hips=0.0, seed=1)
    e.place(661, pos=(0.35, 0.15, 0))
    hip0 = e.where(661, "hips").z
    for f in range(661, 797):
        pitch = mix(
            [(661, 0), (690, -4), (711, -12), (721, -12), (737, -62), (748, -90)], f
        )
        hz = mix(
            [
                (661, hip0),
                (690, hip0 - 0.05),
                (711, 0.491),
                (721, 0.12),
                (737, 0.113),
                (748, 0.165),
            ],
            f,
        )
        hy = mix([(661, 0.15), (690, 0.18), (711, 0.32), (721, 0.40)], f)
        e.place(f, pos=(0, 0, 0), yaw=0, pitch=pitch, roll=0, ease="linear")
        h = e.where(f, "hips")
        e.place(f, pos=Vector((0.35, hy, hz)) - h, ease="linear")
    # Private grounded-hair test: compress only the rear hair against the deck.
    # Protect the complete forward face region; never alter lips or mouth geometry.
    import numpy as np

    head = e.bone(748, "head")
    rotation = np.array(head.to_3x3())
    inverse = np.linalg.inv(rotation)
    origin = np.array(head.translation)
    nose = np.array(e.face())

    def hair_floor(p):
        world = (p + nose) @ rotation.T + origin
        lift = np.where(p[:, 1] > 0.055, np.maximum(0.001 - world[:, 2], 0), 0)
        world_delta = np.zeros_like(p)
        world_delta[:, 2] = lift
        return world_delta @ inverse.T

    e.morph("deck hair compression", hair_floor)
    e.morph_key(737, "deck hair compression", 0)
    e.morph_key(748, "deck hair compression", 1, ease="smooth")
    import eyelids

    eyelids.add(e)
    # Plant then slide/lift the feet along a world-space path. Avoid blending
    # incompatible IK and keyed knee rotations through the floor.
    for side in ["L", "R"]:
        bone = "foot." + side
        point = e.where(661, bone)
        tip = e.where(661, bone, along=1)
        finish = e.where(721, bone)
        endtip = e.where(721, bone, along=1)

        def ankle(f, start=point.copy(), end=finish.copy()):
            t = max(0, min(1, (f - 708) / 13))
            t = t * t * (3 - 2 * t)
            return start.lerp(end, t) + Vector((0, 0, 0.055 * math.sin(math.pi * t)))

        def toe(f, start=tip.copy(), end=endtip.copy()):
            t = max(0, min(1, (f - 708) / 13))
            t = t * t * (3 - 2 * t)
            return start.lerp(end, t) + Vector((0, 0, 0.055 * math.sin(math.pi * t)))

        e.reach(bone, 661, ankle, hint=(0.1 if side == "L" else -0.1, -1, 0.1))
        e.reach(bone, 721, ankle)
        e.reach(bone, 722, ankle, weight=0)
        e.aim(bone, 661, toe)
        e.aim(bone, 721, toe)
        e.aim(bone, 722, toe, weight=0)
    # George steps toward her, then lowers onto one knee.
    for f, pos, yaw in [
        (661, (-0.65, -0.34, 0), 90),
        (722, (-0.65, -0.34, 0), 90),
        (729, (-0.51, -0.23, -0.086), 90),
        (732, (-0.43, -0.06, -0.094), 90),
        (735, (-0.36, 0.25, 0.025), 90),
        (737, (-0.32, 0.45, 0.151), 90),
        (740, (-0.30, 0.45, 0.138), 90),
        (776, (-0.30, 0.45, 0.138), 90),
        (796, (-0.30, 0.45, 0.072), 90),
    ]:
        g.place(f, pos=pos, yaw=yaw, ease="smooth")
    for f, pose, ease in [
        (661, {"_base": "stand", "head": [("z", -20)]}, None),
        (710, {"_base": "stand", "spine": [("x", 4)], "chest": [("z", -6)], "head": [("x", 6), ("z", -16)]}, "spline"),
        (718, {"_base": "stand", "spine": [("x", 10)], "chest": [("x", 6)], "head": [("x", 16), ("z", -6)]}, "antic_soft"),  # sees her drop!
        (722, {"_base": "stand", "spine": [("x", 14)], "head": [("x", 20)]}, "out"),
        (
            740,
            {
                "_base": "knee",
                "_shift": (0, 0.02, -0.23),
                "spine": [("x", 72)],
                "head": [("x", 20)],
                "upper_arm": [("y", 50), ("x", -20)],
                "forearm": [("x", -30)],
                "upper_arm.R": [("y", -76), ("x", 6)],
                "forearm.R": [("x", -10)],
            },
            "in_out3",
        ),
        (
            775,
            {
                "_base": "knee",
                "_shift": (0, 0.02, -0.23),
                "spine": [("x", 72)],
                "head": [("x", 18), ("z", -4)],                          # slight anticipation before head turns
                "upper_arm": [("y", 50), ("x", -20)],
                "forearm": [("x", -30)],
                "upper_arm.R": [("y", -76), ("x", 6)],
                "forearm.R": [("x", -10)],
            },
            "antic_soft",
        ),
        # Fix 4-frame robot turret snap: head & neck lead cleanly (f775->781), chest & torso follow (f786)
        (
            781,
            {
                "_base": "knee",
                "spine": [("x", 36)],
                "chest": [("z", 20)],
                "neck": [("z", 24)],
                "head": [("x", -8), ("z", 34)],
                "upper_arm": [("y", 72), ("x", 2)],
                "forearm": [("x", -18)],
                "fingers": [("y", 22)],
            },
            "overshoot_soft",
        ),
        (
            787,
            {
                "_base": "knee",
                "spine": [("x", 10)],
                "chest": [("z", 35)],
                "neck": [("z", 25)],
                "head": [("x", -6), ("z", 30)],
                "upper_arm": [("y", 76), ("x", 6)],
                "forearm": [("x", -10)],
                "fingers": [("y", 22)],
            },
            "in_out3",
        ),
        (
            796,
            {
                "_base": "knee",
                "spine": [("x", 10)],
                "chest": [("z", 35)],
                "neck": [("z", 25)],
                "head": [("x", -6), ("z", 30)],
                "upper_arm": [("y", 76), ("x", 6)],
                "forearm": [("x", -10)],
                "fingers": [("y", 22)],
            },
            "smooth",
        ),
    ]:
        g.pose(f, pose, ease=ease)
    # Alive anxious breathing & snappy head-led overlap (hips=0 & legs excluded preserves exact floor soles!)
    disney.overlap(g, "snappy", scale=0.8, exclude=("hand.L", "fingers.L", "legs"))
    disney.alive(g, 661, 796, style="george", amp=0.7, arms=0.0, hips=0.0, seed=2)
    # Two short steps with independent planted soles, then hold the kneeling feet.
    # Sample both endpoints before adding reaches, so targets never depend on IK.
    footprints = {
        side: (
            g.where(722, "foot." + side),
            g.where(722, "foot." + side, along=1),
            g.where(740, "foot." + side),
            g.where(740, "foot." + side, along=1),
        )
        for side in ["L", "R"]
    }
    turns = {
        side: (
            g.bone(722, "foot." + side).to_quaternion(),
            g.bone(740, "foot." + side).to_quaternion(),
        )
        for side in ["L", "R"]
    }
    body = next(o for o in g.meshes if o.name.endswith(" body"))
    soles = {
        side: [
            (v.co - g.skel.rest["foot." + side].translation) * g.scale
            for v in body.data.vertices
            if v.co.z < -0.75 and (v.co.x > 0.04 if side == "L" else v.co.x < -0.04)
        ]
        for side in ["L", "R"]
    }
    footpaths = {}
    for side, (start, tip, end, endtip) in footprints.items():
        begin, finish = (723, 735) if side == "L" else (727, 740)

        def path(
            f,
            a=start.copy(),
            b=end.copy(),
            first=begin,
            last=finish,
            rot=turns[side],
            sole=soles[side],
        ):
            t = max(0, min(1, (f - first) / (last - first)))
            t = t * t * (3 - 2 * t)
            position = a.lerp(b, t) + Vector((0, 0, 0.045 * math.sin(math.pi * t)))
            rotation = rot[0].slerp(rot[1], t)
            position.z = max(position.z, 0.001 - min((rotation @ v).z for v in sole))
            return position

        def toes(f, a=tip.copy(), b=endtip.copy(), first=begin, last=finish):
            t = max(0, min(1, (f - first) / (last - first)))
            t = t * t * (3 - 2 * t)
            return a.lerp(b, t) + Vector((0, 0, 0.045 * math.sin(math.pi * t)))

        footpaths[side] = path
        g.reach(
            "foot." + side, 722, path, hint=(0.15 if side == "L" else -0.15, -1, 0.15)
        )
    # Set the complete foot orientation, including roll; aim only fixes one axis.
    keys = []
    for f in range(661, 797):
        root, solved, move, _ = g.state(f)
        solved = dict(solved)
        basis, shift = g.pose_keys.at(f)
        basis = dict(basis)
        to_arm = (root @ g.fit).to_quaternion().conjugated()
        for side, (start, end) in turns.items():
            first, last = (723, 735) if side == "L" else (727, 740)
            t = max(0, min(1, (f - first) / (last - first)))
            t = t * t * (3 - 2 * t)
            turn = start.slerp(end, t)
            name = "foot." + side
            posed = g.skel.fk(solved, move)
            parent = g.skel.parent[name]
            local = (posed[parent] @ g.skel.rel[name]).to_quaternion()
            wanted = to_arm @ turn @ g.skel.rest[name].to_quaternion()
            solved[name] = basis[name] = local.conjugated() @ wanted
        keys.append((f, (basis, shift)))
    for f, pose in keys:
        g.pose_keys.key(f, pose)
    g._cache.clear()
    # Wrist targets are derived from the posed head/shoulder before adding IK.
    temple = {
        f: e.where(f, "head", local=e.face(0.14, -0.064, -0.041))
        for f in range(661, 706)
    }
    release = {f: e.where(f, "hand.L") for f in [705, 711]}
    away = temple[690] + e.bone(690, "head").to_3x3() @ Vector((0, -0.08, -0.02))

    def temple_path(f):
        if f <= 690:
            return Vector(mix(list(temple.items()), f))
        return Vector(
            mix(
                [
                    (690, tuple(temple[690])),
                    (694, tuple(away)),
                    (705, tuple(release[705])),
                    (711, tuple(release[711])),
                ],
                f,
            )
        )

    for f in [661, 690, 694, 705]:
        e.reach(
            "hand.L", f, temple_path, hint=(0.8, -0.4, -0.1), weight=1, ease="smooth"
        )
    e.reach("hand.L", 711, temple_path, weight=0, ease="smooth")
    # Carry the held hand orientation with the head, then release it gradually.
    relative = (
        e.bone(661, "head").to_quaternion().conjugated()
        @ e.bone(661, "hand.L").to_quaternion()
    )
    keys = []
    for f in range(661, 706):
        root, solved, move, _ = e.state(f)
        basis, shift = e.pose_keys.at(f)
        basis = dict(basis)
        w = max(0, min(1, (705 - f) / 11))
        w = w * w * (3 - 2 * w)
        current = e.bone(f, "hand.L").to_quaternion()
        held = e.bone(f, "head").to_quaternion() @ relative
        turn = current.slerp(held, w)
        to_arm = (root @ e.fit).to_quaternion().conjugated()
        posed = e.skel.fk(solved, move)
        name = "hand.L"
        parent = e.skel.parent[name]
        local = (posed[parent] @ e.skel.rel[name]).to_quaternion()
        wanted = to_arm @ turn @ e.skel.rest[name].to_quaternion()
        basis[name] = local.conjugated() @ wanted
        keys.append((f, (basis, shift)))
    for f, pose in keys:
        e.pose_keys.key(f, pose)
    e._cache.clear()
    # Follow a world-space arc from the standing wrist to the shoulder.
    # A pose/IK crossfade allowed the unrestrained wrist to cross Elaine's head.
    start = g.where(722, "hand.L").copy()
    support_point = (
        e.where(752, "chest")
        + Vector((-0.14, 0, 0.17))
        + Vector((0.0183419883, 0.0044351816, -0.0235720426)) * 0.985
    )

    def support(f):
        if f <= 722:
            return start
        return Vector(
            mix(
                [
                    (722, tuple(start)),
                    (737, tuple(support_point + Vector((-0.35, 0, 0.38)))),
                    (744, tuple(support_point + Vector((-0.22, 0, 0.23)))),
                    (748, tuple(support_point + Vector((-0.08, 0, 0.14)))),
                    (752, tuple(support_point)),
                ],
                f,
            )
        )

    for f in [722, 737, 744, 752, 776]:
        g.reach("hand.L", f, support, weight=1, hint=(0.4, 0.3, -1), ease="smooth")
    g.reach("hand.L", 784, support, weight=0, ease="smooth")
    g.aim("hand.L", 722, lambda f: support(f) + Vector((0.16, 0, -0.035)), weight=0)
    for f in [737, 752, 776]:
        g.aim(
            "hand.L",
            f,
            lambda f: support(f) + Vector((0.16, 0, -0.035)),
            weight=1,
            ease="smooth",
        )
    g.aim("hand.L", 784, lambda f: support(f) + Vector((0.16, 0, -0.035)), weight=0)
    for f in range(c.first, c.last + 1):
        if f < 722:
            t = (f - 661) / 60
            target = e.where(f, "chest") + Vector((0, 0, 0.20))
            pos = (target.x + 1.2, -0.75, max(1.65, target.z + 0.3))
            zoom = 250
        elif f < 748:
            pos = (2.7, -1.0, 1.7)
            target = (0.1, 0.5, 0.40)
            zoom = 300
        elif f < 777:
            pos = (2.7, -1.0, 1.7)
            target = (-0.05, 0.5, 0.42)
            zoom = 330
        else:
            target = g.where(f, "head")
            pos = target + Vector((2.6, 0.2, 0.2))
            zoom = 430
        c.camera.key(f, pos=pos, target=target, zoom=zoom, ease="linear")
    for a in [e, g]:
        for bone in ["head", "hips", "hand.L", "hand.R", "foot.L", "foot.R"]:
            c.track(a.name + " " + bone, lambda f, a=a, bone=bone: a.where(f, bone))
    import json
    from pathlib import Path

    rows = []
    for f in [661, 690, 711, 721, 737, 748, 752, 765, 776, 796]:
        row = {
            "frame": f,
            "george_support_target": list(support(f)),
            "george_wrist": list(g.where(f, "hand.L")),
            "wrist_target_gap": (g.where(f, "hand.L") - support(f)).length,
        }
        row["george_shoulder"] = list(g.where(f, "upper_arm.L"))
        row["elaine_temple_target"] = list(mix(list(temple.items()), f))
        row["elaine_wrist"] = list(e.where(f, "hand.L"))
        rows.append(row)
    (Path(c.job["out"]) / "kinematic-probe.json").write_text(json.dumps(rows, indent=2))
    (Path(c.job["out"]) / "foot-reach.json").write_text(
        json.dumps(
            [
                {
                    "frame": f,
                    **{
                        side: (g.where(f, "foot." + side) - path(f)).length
                        for side, path in footpaths.items()
                    },
                }
                for f in range(722, 797)
            ],
            indent=2,
        )
    )
    return e, g

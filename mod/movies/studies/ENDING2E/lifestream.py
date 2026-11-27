"""Jerry wakes among physical light strands and reaches toward Susan's light."""

import math
import random
import bpy
from mathutils import Vector
import disney
import gang
import common
import lifestream_light
import jerry_eyes


def strands(c):
    rng = random.Random(2152)
    root = bpy.data.objects.new("circling Lifestream", None)
    c.scene.collection.objects.link(root)
    for bundle in range(3):
        phase = bundle * math.tau / 3
        for filament in range(3):
            material = common.emissive(
                f"green thread {bundle}-{filament}", (0.28, 1, 0.3), 2.5
            )
            points = []
            for j in range(140):
                t = j / 139
                angle = (
                    phase
                    + t * math.tau * 0.55
                    + 0.5 * math.sin(t * 8 + phase)
                    + filament * 0.025
                )
                z = -0.35 + t * 3.1 + 0.18 * math.sin(t * 7 + phase)
                radius = 0.9 + 0.3 * math.sin(t * 9 + phase) + filament * 0.014
                x, y = radius * math.cos(angle), radius * math.sin(angle)
                # Upper wisps flow behind the head instead of across the mouth.
                upper = common.smooth((z - 0.9) / 0.3)
                y = y * (1 - upper) + (0.85 + abs(y)) * upper
                points.append((x, y, z))
            radius = rng.uniform(0.002, 0.004)
            ob = common.tube(
                c, f"Lifestream filament {bundle}-{filament}", points, radius, material
            )
            ob.parent = root
            for j, point in enumerate(ob.data.splines[0].points):
                point.radius = 0.01 + math.sin(j / 139 * math.pi) ** 0.8
            for frame, level in [
                (151, 0),
                (215 + bundle * 7, 0),
                (255 + bundle * 7, 1),
                (485, 1),
                (545, 0.55),
                (567, 0.2),
                (600, 0),
                (794, 0),
            ]:
                ob.data.bevel_depth = radius * level
                ob.data.keyframe_insert("bevel_depth", frame=frame)
            common.linear(ob.data)
    for f in range(151, 795):
        root.rotation_euler.z = 0.18 * math.sin((f - 210) * 0.025)
        root.location.z = 0.08 * math.sin(f * 0.027)
        root.keyframe_insert("rotation_euler", frame=f)
        root.keyframe_insert("location", frame=f)
    common.linear(root)


def motes(c):
    rng = random.Random(2153)
    material = common.emissive("green motes", (0.45, 1, 0.28), 1.8)
    mesh = common.sphere_mesh("Lifestream mote", material)
    keys = sorted({151, 794, *range(151, 795, 4)})
    for i in range(210):
        ob = common.obj(c, f"Lifestream mote {i}", mesh)
        ob.visible_shadow = False
        angle = rng.uniform(0, math.tau)
        radius = rng.uniform(0.8, 3.2)
        z = rng.uniform(-1, 3)
        speed = rng.uniform(0.006, 0.025)
        birth = rng.randint(205, 365)
        size = rng.uniform(0.008, 0.045)
        for f in keys:
            t = f - 210
            phase = angle + t * speed
            expanded = 1 + common.smooth((f - 520) / 80) * 1.4
            ob.location = (
                radius * math.cos(phase) * expanded,
                radius * math.sin(phase) * expanded,
                z + 0.0015 * t,
            )
            visibility = common.smooth((f - birth) / 25)
            ob.scale = (size * visibility,) * 3
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("scale", frame=f)
        common.linear(ob)


def build(c):
    c.poses.update(gang.POSES)
    c.ambient(0.12, (0.4, 0.65, 0.45))
    c.lamp((-0.8, -1.5, 2.3), energy=120, color=(0.85, 0.93, 1), radius=1)
    fill = c.lamp((1, 0.5, 1), energy=45, color=(0.4, 1, 0.25), radius=1.2)
    for f, e in [
        (151, 0),
        (205, 3),
        (315, 45),
        (540, 95),
        (563, 160),
        (568, 90),
        (674, 65),
        (754, 130),
        (794, 160),
    ]:
        fill.obj.data.energy = e
        fill.obj.data.keyframe_insert("energy", frame=f)
    common.linear(fill.obj.data)
    a = gang.cast(c, "jerry", head="neutral")
    jerry_eyes.add(a)
    a.pivot = (0, 0, 0.9)
    poses = [
        (151, 4, 0),
        (205, 4, 0),
        (265, -3, -8),
        (315, -7, 10),
        (430, -14, -8),
        (563, -12, 0),
        (568, -12, 0),
        (674, -5, 12),
        (675, -3, 8),
        (730, -15, 0),
        (754, -15, 0),
        (794, -18, 0),
    ]
    for idx, (f, tilt, turn) in enumerate(poses):
        p = {
            **gang.POSES["stand"],
            "chest": [("x", -2 if f >= 730 else 0), ("z", turn * 0.25)],
            "neck": [("x", tilt * 0.35), ("z", turn * 0.3)],
            "upper_arm": [("y", 61), ("x", 4)],
            "forearm": [("x", -14)],
            "head": [("x", tilt * 0.65), ("z", turn * 0.7)],
            "thigh.L": [("x", -4)],
            "shin.L": [("x", 7)],
            "thigh.R": [("x", 3)],
            "shin.R": [("x", 5)],
        }
        if f >= 730:
            p["upper_arm.R"] = [("y", 20), ("z", 60)]
            p["forearm.R"] = [("y", 28), ("x", -10)]
            p["fingers.R"] = [("y", 4)]
        a.pose(f, p, ease="spline" if idx else None)
    # Dreamy fluid zero-G trailing limbs, gentle breath & overlapping gaze turns in the Lifestream
    disney.overlap(a, "solemn", scale=0.9)
    disney.weightless_drift(a, 151, 794, amp=0.72, arms=0.55, legs=0.95, head=0.45, seed=2)
    disney.alive(a, 151, 794, style="solemn", amp=0.85, arms=0.0, hips=0.15, seed=2)
    for f in range(151, 795):
        roll = 0 if f < 755 else 20 * common.smooth((f - 755) / 39)
        pitch = 0 if f < 755 else -18 * common.smooth((f - 755) / 39)
        a.place(
            f,
            pos=(0, 0, 0.015 * math.sin(f * 0.035)),
            roll=roll,
            pitch=pitch,
            ease="linear",
        )
        face = a.where(f, "head", local=a.face(0, 0, -0.025))
        if f < 315:
            t = common.smooth((f - 205) / 109)
            eye = Vector((face.x, face.y - 0.83, face.z + 0.025)).lerp(
                Vector((-0.18, -5.2, 1.8)), t
            )
            target = face.lerp(Vector((0, 0, 0.92)), t)
            common.frame_camera(c, f, eye, target)
        elif f < 568:
            t = (f - 315) / 252
            angle = 0.10 + t * 0.29
            d = 4.5 + t * 1.5
            common.frame_camera(
                c,
                f,
                (d * math.sin(angle), -d * math.cos(angle), 2.5 + t * 1.8),
                (0, 0, 0.95),
                roll=4 * t,
            )
        elif f < 675:
            t = (f - 568) / 106
            common.frame_camera(
                c, f, (0.8 * (1 - t), -7.1 + 2.6 * t, 3.5 - 0.6 * t), (0, 0, 0.95)
            )
        elif f < 755:
            t = (f - 675) / 79
            common.frame_camera(
                c, f, (face.x + 0.12 - 0.1 * t, face.y - 0.85, face.z + 0.05), face
            )
        else:
            t = (f - 755) / 39
            common.frame_camera(c, f, (0, -4.8, 2.5), (0, 0, 0.95), roll=20 + 12 * t)
    lifestream_light.background(c)
    strands(c)
    motes(c)
    c.opacity(151, 0)
    c.opacity(155, 0)
    c.opacity(164, 1)
    c.opacity(794, 1)
    c.flash(151, 0)
    c.flash(552, 0)
    c.flash(563, 0.55)
    c.flash(564, 0.72)
    c.flash(567, 0.72)
    c.flash(568, 0.28)
    c.flash(588, 0)
    c.flash(794, 0)
    c.notes["scope"] = (
        "Development f151–794; no original character or effect pixels, no ENDING2E installation."
    )

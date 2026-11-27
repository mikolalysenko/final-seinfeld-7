"""Susan's bare hand and Jerry reaching toward it, in one authored light field."""

import math
import bmesh
from mathutils import Vector
import common
import disney
import gang
import lifestream_light
import reaching_hand


def replace_jerry_hand(a):
    body = next(o for o in a.meshes if "head." not in o.name)
    # A planar sleeve cut avoids the tiny zigzags produced by a weight threshold.
    # The rest-pose right wrist lies beyond the torso, so this plane cuts only
    # the outstretched right forearm. Keep the new boundary rigid to that bone.
    wrist = a.skel.rest["hand.R"].to_translation()
    elbow = a.skel.rest["forearm.R"].to_translation()
    normal = (wrist - elbow).normalized()
    point = wrist - normal * (0.020 / a.scale)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bmesh.ops.bisect_plane(
        bm,
        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
        plane_co=point,
        plane_no=normal,
        dist=1e-6,
        clear_outer=True,
        clear_inner=False,
    )
    weights = bm.verts.layers.deform.verify()
    group = body.vertex_groups["forearm.R"].index
    boundary = [v for v in bm.verts if abs((v.co - point).dot(normal)) < 2e-6]
    assert len(boundary) >= 8, "Expected a resolved sleeve cross-section"
    for v in boundary:
        for key in list(v[weights].keys()):
            del v[weights][key]
        v[weights][group] = 1.0
    bm.normal_update()
    bm.to_mesh(body.data)
    bm.free()
    a.override(
        "body",
        "Scene-local planar sleeve cut and authored open right hand; head and skeleton remain canonical.",
    )


def hand_camera(c, frame, eye, target, zoom, roll):
    """Centre the requested point in the native picture, including camera roll."""
    aim = Vector(target)
    eye = Vector(eye)
    for _ in range(5):
        c.camera.key(frame, pos=eye, target=aim, zoom=zoom, roll=roll, ease="linear")
        x, y, depth = c.camera.project(frame, target)
        matrix, _ = c.camera.matrix(frame)
        aim += matrix.to_3x3() @ Vector(
            ((x - 160) * depth / zoom, (92 - y) * depth / zoom, 0)
        )
    c.camera.key(frame, pos=eye, target=aim, zoom=zoom, roll=roll, ease="linear")
    x, y, _ = c.camera.project(frame, target)
    assert abs(x - 160) < 0.01 and abs(y - 92) < 0.01


def build(c):
    c.poses.update(gang.POSES)
    c.ambient(0.3, (0.6, 0.8, 0.65))
    c.lamp((-1, -2, 3), energy=100, color=(1, 0.92, 0.82), radius=1.2)
    c.lamp((1, 1, 2), energy=90, color=(0.7, 1, 0.75), radius=1)
    c.lamp((-0.2, -0.7, 0.8), energy=35, color=(1, 0.83, 0.7), radius=0.7)
    sky = lifestream_light.background(c)
    sky["tree"].animation_data_clear()
    for socket, values in [
        (sky["white"], [(795, 1), (824, 0.45), (825, 0.45), (914, 0.3)]),
        (sky["power"], [(795, 2.2), (824, 1.4), (914, 1.4)]),
        (sky["beam"], [(795, 3), (914, 3)]),
        (sky["drift"], [(795, 1.7), (914, 2.0)]),
    ]:
        common.key_input(socket, values)
    common.linear(sky["tree"])
    hand = reaching_hand.make(
        c, "Susan reaching hand", (0.58, 0.34, 0.22), forearm=0.8, scale=0.85
    )
    jerry = gang.cast(c, "jerry", head="neutral")
    replace_jerry_hand(jerry)
    jhand = reaching_hand.make(
        c, "Jerry open right hand", (0.52, 0.31, 0.20), forearm=0.045
    )
    reaching_hand.open_fingers(
        hand, [(795, 0), (810, 0.65), (824, 1), (914, 1)], scale=0.85
    )
    reaching_hand.open_fingers(
        jhand, [(795, 0), (825, 0), (870, 0.6), (900, 1), (914, 1)]
    )
    # Same physical pair across the hand close-up and the reverse angle.
    disney.overlap(jerry, "solemn", scale=0.8, exclude=("hand.R", "fingers.R"))
    disney.alive(jerry, 795, 914, style="solemn", amp=0.75, arms=0.0, hips=0.12, seed=3)
    for f in range(795, 915):
        t = common.smooth((f - 795) / 119)
        entry = common.smooth((f - 795) / 29)
        reaching = common.smooth((f - 825) / 89)
        # Gentle ethereal curved float arc on Susan's approaching hand & Jerry's outstretched reach
        arc_z = 0.018 * math.sin(math.pi * reaching)
        wrist = Vector((0.48, 0.30 - 0.07 * entry - 0.07 * reaching, 1.38 + 0.012 * math.sin(math.pi * entry)))
        reaching_hand.key(hand, f, wrist, (0.15, -0.35, 1.30 + 0.01 * math.sin(math.pi * reaching)), (0, 0, 1))
        jerry.place(f, pos=(0, -0.65 + 0.08 * t, 0), yaw=180)
        jerry.pose(
            f,
            "stand",
            chest=[("x", 3 * reaching), ("z", -6 * reaching)],
            neck=[("x", -1 + 5 * common.smooth((f - 810) / 85)), ("z", -3 - 5 * common.smooth((f - 825) / 70))],
            head=[
                ("x", -3 + 12 * common.smooth((f - 810) / 85)),
                ("z", -5 - 11 * common.smooth((f - 825) / 70)),
            ],
            upper_arm=[("y", 65)],
            fingers=[("y", 4)],
        )
        jerry.reach(
            "hand.R",
            f,
            (0.42, -0.04 + 0.09 * t, 1.32 + 0.03 * t + arc_z),
            hint=(-0.5, 0.3, -1),
            ease="linear",
        )
        jerry.aim("hand.R", f, wrist, ease="linear")
        jwrist = jerry.where(f, "hand.R")
        reaching_hand.key(
            jhand,
            f,
            jwrist,
            wrist + hand.rotation_quaternion @ Vector((0, 0.18, 0)),
            (0, 0, 1),
        )
        if f < 825:
            target = wrist + hand.rotation_quaternion @ Vector((0, 0.14, 0))
            if f == 795:
                close_at = target.copy()
                close_eye = target + Vector((0.13, -0.10, -0.34))
            hand_camera(c, f, close_eye, close_at, zoom=165, roll=135)
        else:
            target = jerry.where(f, "head", local=jerry.face(0, 0, 0.04))
            hand_camera(c, f, (0.5, 0.86 - 0.15 * t, 1.85), target, zoom=215, roll=-5)
    reaching_hand.cuff(c, jerry, jhand)
    c.notes["scope"] = (
        "Development f795-914. Authored hands and canonical Jerry reach; framing and contacts require saved-scene review. No installation."
    )

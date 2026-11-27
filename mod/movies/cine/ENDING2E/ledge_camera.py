"""Fit the original two-shot using a real ledge grip, camera marks and partner eyelines."""

import math

import bpy
import numpy as np
from mathutils import Vector
from gang import at_keys

# Jerry's eyes, Elaine's eyes, Jerry's hair width and the original camera orbit.
MARKS = {
    18: [
        (1192, 108, 85, 119, 140, 76, -65, 53),
        (1224, 125, 48, 139, 119, 80, -61, 59),
        (1290, 128, 40, 151, 100, 80, -59, 56),
    ],
    19: [
        (1291, 150, 45, 174, 89, 80, -47, 3),
        (1332, 150, 44, 173, 93, 83, -48, 3),
        (1392, 149, 40, 168, 112, 83, -49, 4),
    ],
    20: [
        (1393, 139, 51, 187, 183, 112, -57, 19),
        (1412, 138, 23, 196, 157, 120, -58, 19),
        (1437, 116, -14, 211, 117, 132, -59, 19),
        (1470, 106, -41, 207, 106, 146, -62, 18),
        (1505, 81, -50, 187, 104, 154, -58, 16),
        (1531, 65, -52, 162, 99, 161, -55, 16),
    ],
    21: [
        (1532, 165, 67, 151, 102, 37, 177, 4),
        (1548, 162, 71, 146, 99, 39, 171, 2),
        (1574, 178, 71, 126, 86, 45, 161, 1),
    ],
}


def fit(c, shot, jerry, elaine):
    frames = range(c.first, c.last + 1)
    jerry.bake(frames)
    head = jerry.heads[jerry.head_keys.at(c.first)]
    deps = bpy.context.evaluated_depsgraph_get()
    zoom = 740
    fitted = []
    base = Vector(elaine.place_keys.at(1191)[:3])
    old_right = {
        track: getattr(elaine, track)["hand.R"].at(1191)
        for track in ("reaches", "aims")
    }
    hand = bpy.data.objects["Elaine reaching right hand"]
    cuff = bpy.data.objects["Elaine rescue jacket cuff"]
    c.scene.frame_set(1191)
    wrist = hand.location.copy()
    left = bpy.data.objects["Jerry curled left hand"]
    old_cuff = bpy.data.objects["Jerry rescue left cuff"]
    bpy.data.objects.remove(old_cuff, do_unlink=True)
    from performance import study_path

    with study_path():
        import reaching_hand
        import rescue_grip
    for f in frames:
        c.scene.frame_set(f)
        obj = head.evaluated_get(deps)
        coords = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get("co", coords)
        matrix = np.array(obj.matrix_world)
        cloud = coords.reshape(-1, 3)[::23] @ matrix[:3, :3].T + matrix[:3, 3]
        x, y, bx, by, width, az, el = at_keys([(r[0], r[1:]) for r in MARKS[shot]], f)
        eyes = np.asarray(jerry.where(f, "head", local=jerry.face(0, -0.023, 0.034)))
        a, e = map(math.radians, (az, el))
        back = np.array(
            (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))
        )
        right = np.array((math.cos(a), math.sin(a), 0))
        up = np.cross(back, right)
        axes = np.column_stack((right, up, back))
        points = (cloud - eyes) @ axes
        dist = zoom * np.ptp(points[:, 0]) / width
        for _ in range(6):
            pan = (160 - x) * dist / zoom
            us = (points[:, 0] - pan) * zoom / (dist - points[:, 2])
            dist *= np.ptp(us) / width
        target = (
            eyes + right * ((160 - x) * dist / zoom) + up * ((y - 112) * dist / zoom)
        )
        c.camera.key(
            f,
            pos=tuple(target + back * dist),
            target=tuple(target),
            zoom=zoom,
            ease="linear",
        )

        # Elaine settles into Jerry's supporting arm as the camera descends past
        # his raised shoulder. Translate her whole rig and its fitted hand and
        # cuff. Keep her left hand on him, and move his free wrist under her arm.
        elaine.place(f, pos=base)
        other = elaine.where(f, "head", local=elaine.face(0, -0.023, 0.034))
        ox, oy, depth = c.camera.project(f, other)
        shift = Vector(right * (bx - ox) * depth / zoom + up * (oy - by) * depth / zoom)
        ray = (other + shift - Vector(target + back * dist)).normalized()
        socket = jerry.where(f, "upper_arm.R")
        near = elaine.where(f, "upper_arm.L") + shift
        slide = (socket - near).dot(ray)
        shift += ray * max(-0.72, min(0.72, slide))
        elaine.place(f, pos=base + shift)
        pt, hint, w = old_right["reaches"]
        elaine.reach(
            "hand.R", f, Vector(pt) + shift, hint=hint, weight=w, ease="linear"
        )
        pt, _, w = old_right["aims"]
        elaine.aim("hand.R", f, Vector(pt) + shift, weight=w, ease="linear")
        hand.location = wrist + shift
        hand.keyframe_insert("location", frame=f)
        cuff.location = shift
        cuff.keyframe_insert("location", frame=f)
        anchor = jerry.where(f, "upper_arm.L")
        # With the full weight on the rock the left elbow straightens. The
        # curled hand follows the actual evaluated wrist, including the cuff.
        length = (
            jerry.skel.length["upper_arm.L"] + jerry.skel.length["forearm.L"]
        ) * jerry.scale
        grip = anchor + Vector(-right * 0.62 + up * 0.77) * length
        jerry.reach("hand.L", f, grip, hint=(0.6, -0.4, -0.2), ease="linear")
        tip = grip + Vector((0.015, 0.015, 0.17))
        jerry.aim("hand.L", f, tip, ease="linear")
        reaching_hand.key(left, f, jerry.where(f, "hand.L"), tip, (0, -1, 0))
        # Her arm folds over his chest. His right palm supports its underside;
        # choose the highest reachable point between her elbow and wrist.
        contact = jerry.where(f, "chest", local=(-0.10, -0.08, 0.12))
        elaine.reach("hand.L", f, contact, hint=(0.5, -0.3, -0.3), ease="linear")
        elaine.aim("hand.L", f, contact + Vector((0.09, -0.04, 0.05)), ease="linear")
        socket = jerry.where(f, "upper_arm.R")
        arm_length = (
            jerry.skel.length["upper_arm.R"] + jerry.skel.length["forearm.R"]
        ) * jerry.scale
        points = [elaine.where(f, "forearm.L", along=t) for t in np.linspace(0, 1, 21)]
        target_crease = next(
            (p for p in points if (p - socket).length < 0.94 * arm_length),
            min(points, key=lambda p: (p - socket).length),
        )
        wrist_target = target_crease + Vector((0, 0.01, -0.025))
        jerry.reach("hand.R", f, wrist_target, hint=(-0.8, 0.1, -0.5), ease="linear")
        jerry.aim(
            "hand.R", f, target_crease + Vector((-0.10, -0.025, 0.015)), ease="linear"
        )
        if f in (c.first, (c.first + c.last) // 2, c.last):
            fitted.append(
                dict(
                    frame=f,
                    jerry=tuple(round(v, 1) for v in c.camera.project(f, eyes)[:2]),
                    elaine=tuple(
                        round(v, 1) for v in c.camera.project(f, other + shift)[:2]
                    ),
                    width=round(float(np.ptp(us)), 1),
                    support_distance=round(
                        (jerry.where(f, "hand.R") - wrist_target).length, 3
                    ),
                )
            )
    with study_path():
        rescue_grip.fit_cuff(c, jerry)
    c.notes["ledge_camera"] = fitted

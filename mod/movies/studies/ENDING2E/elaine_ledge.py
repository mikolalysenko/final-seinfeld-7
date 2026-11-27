"""Elaine reaches down from a real supporting ledge as the camera pulls back."""

import bpy
from mathutils import Vector
import common
import disney
import gang
import ledge_world
import reaching_hand
from susan_reach import hand_camera, replace_jerry_hand


def lower_leg_weights(c, actor):
    """Keep each boot on its own leg, with a smooth ankle bend.

    The canonical proximity weights blend inner boot vertices across both
    legs. That stretches the shoes into fins when this crouch separates them.
    Preserve rest geometry and blend back to the original weights above the
    lower shin; the shared cast remains unchanged.
    """
    body = next(o for o in actor.meshes if "head." not in o.name)
    count = 0
    for v in body.data.vertices:
        z = v.co.z
        if z >= -0.55:
            continue
        amount = 1 - common.smooth((z + 0.65) / 0.10)
        side = "L" if v.co.x > 0 else "R"
        foot = 1 - common.smooth((z + 0.90) / 0.10)
        old = {g.group: g.weight for g in v.groups}
        weights = {i: w * (1 - amount) for i, w in old.items()}
        for name, weight in [("foot.", foot), ("shin.", 1 - foot)]:
            i = body.vertex_groups[name + side].index
            weights[i] = weights.get(i, 0) + amount * weight
        for i in old:
            body.vertex_groups[i].remove([v.index])
        for i, weight in weights.items():
            if weight > 1e-8:
                body.vertex_groups[i].add([v.index], weight, "REPLACE")
        count += 1
    c.notes["lower_leg_weight_vertices"] = count


def fit_support(c, actor):
    """Fit the two soles to the flat ledge without changing the cast mesh.

    The canonical skin has weights shared across the legs. Solve both ankle
    heights together using evaluated sole positions, not joint positions.
    The independent saved-scene check still tests the actual rock surfaces.
    """
    import numpy as np

    body = next(o for o in actor.meshes if "head." not in o.name)
    targets = {"L": [0.23, -0.15, 0.1033], "R": [-0.21, 0.30, 0.0731]}
    # A level sole requires the foot bone's canonical downward slope.
    forward = {
        side: actor.root(c.first).to_3x3()
        @ (
            actor.arm.data.bones["foot." + side].tail_local
            - actor.arm.data.bones["foot." + side].head_local
        ).normalized()
        for side in ("L", "R")
    }
    regions = {"L": [], "R": []}
    palm = []
    for v in body.data.vertices:
        weights = {body.vertex_groups[g.group].name: g.weight for g in v.groups}
        legs = [
            sum(weights.get(part + side, 0) for part in ("foot.", "shin."))
            for side in ("L", "R")
        ]
        if sum(legs) > 0.4:
            regions["L" if legs[0] > legs[1] else "R"].append(v.index)
        if weights.get("hand.L", 0) + weights.get("fingers.L", 0) > 0.5:
            palm.append(v.index)

    def key(frame):
        for side, p in targets.items():
            actor.reach(
                "foot." + side,
                frame,
                p,
                hint=(0.4 if side == "L" else -0.5, -1, 0.2),
                ease="linear",
            )
            actor.aim("foot." + side, frame, Vector(p) + forward[side], ease="linear")

    def evaluate():
        key(c.first)
        actor.bake([c.first])
        c.scene.frame_set(c.first)
        bpy.context.view_layer.update()
        ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = ev.to_mesh()
        points = [ev.matrix_world @ v.co for v in mesh.vertices]
        heights = np.array(
            [min(points[i].z for i in regions[side]) for side in ("L", "R")]
        )
        palm_low = min(points[i].z for i in palm)
        ev.to_mesh_clear()
        return heights, palm_low

    for _ in range(5):
        heights, _ = evaluate()
        if max(abs(heights - 0.0001)) < 0.00002:
            break
        columns = []
        for side in ("L", "R"):
            targets[side][2] += 0.001
            shifted, _ = evaluate()
            columns.append((shifted - heights) / 0.001)
            targets[side][2] -= 0.001
        change = np.linalg.solve(np.array(columns).T, 0.0001 - heights)
        for side, delta in zip(("L", "R"), change):
            targets[side][2] += float(np.clip(delta, -0.02, 0.02))
    heights, palm_low = evaluate()
    assert max(abs(heights - 0.0001)) < 0.0001, "Soles did not converge onto ledge"
    for frame in range(c.first, c.last + 1):
        key(frame)
    support = bpy.data.objects["left hand support"]
    support.location.z = palm_low - 0.0001 - 0.3525 / 2
    c.notes["support_fit"] = {
        "ankles": targets,
        "sole_z": heights.tolist(),
        "palm_z": palm_low,
        "support_top_z": palm_low - 0.0001,
    }


def build(c):
    c.poses.update(gang.POSES)
    ledge_world.build(c)
    elaine = gang.cast(c, "elaine", head="neutral")
    replace_jerry_hand(elaine)
    lower_leg_weights(c, elaine)
    hand = reaching_hand.make(
        c, "Elaine reaching right hand", (0.58, 0.34, 0.22), forearm=0.05, scale=0.85
    )
    reaching_hand.open_fingers(hand, [(915, 0.1), (937, 0.8), (969, 1)], scale=0.85)
    for f in range(915, 970):
        t = common.smooth((f - 915) / 54)
        elaine.place(f, pos=(0, 0.1, 0), yaw=-8)
        elaine.pose(
            f,
            "stand",
            _shift=(0, 0, -0.23),
            spine=[("x", 8)],
            chest=[("x", 5)],
            head=[("x", 3 + 7 * t), ("z", -4 - 3 * t)],
            fingers=[("y", 2)],
        )
        elaine.reach(
            "foot.L", f, (0.23, -0.15, 0.1033), hint=(0.4, -1, 0.2), ease="linear"
        )
        elaine.reach(
            "foot.R", f, (-0.21, 0.30, 0.0731), hint=(-0.5, -1, 0.2), ease="linear"
        )
        elaine.aim("foot.L", f, (0.23, -0.5, 0.1033), ease="linear")
        elaine.aim("foot.R", f, (-0.21, -0.1, 0.0731), ease="linear")
        elaine.reach(
            "hand.L", f, (0.32, 0.17, 0.34), hint=(0.5, 0.4, -1), ease="linear"
        )
        elaine.aim("hand.L", f, (0.40, -0.02, 0.27), ease="linear")
        wrist = Vector((-0.22 + 0.025 * t, -0.30 - 0.03 * t, 0.79 - 0.03 * t))
        elaine.reach("hand.R", f, wrist, hint=(-0.3, 0.1, -1), ease="linear")
        fingers = wrist + Vector((-0.12, -0.14, 0.09))
        elaine.aim("hand.R", f, fingers, ease="linear")
        reaching_hand.key(hand, f, elaine.where(f, "hand.R"), fingers, (0, -1, 0))
        target = Vector((-0.06, -0.10, 0.78 - 0.14 * t))
        distance = 1.10 + 6.4 * t
        eye = target + Vector((0.14, -1, 0.03 + 0.28 * t)).normalized() * distance
        hand_camera(c, f, eye, target, zoom=210, roll=-4)
    # Anxious living breathing on the ledge BEFORE fit_support (arms=0, hips=0 keeps sole/palm rock fit exact!)
    disney.alive(elaine, 915, 969, style="anxious", amp=0.72, arms=0.0, hips=0.0, seed=4)
    fit_support(c, elaine)
    reaching_hand.cuff(c, elaine, hand)
    cuff = bpy.data.objects["Jerry fitted shirt cuff"]
    cuff.name = "Elaine fitted jacket cuff"
    cuff.data.materials.clear()
    cuff.data.materials.append(
        c.principled("Elaine jacket cuff", (0.018, 0.012, 0.009), roughness=0.8)
    )
    c.notes["scope"] = (
        "Development f915-969: authored ledge and canonical Elaine with scene-local right hand. Support, contacts, anatomy, framing and motion need independent review. Not installed."
    )
    c.notes["left_wrist_target"] = [0.32, 0.17, 0.34]

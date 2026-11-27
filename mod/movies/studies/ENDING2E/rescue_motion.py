"""Shared cavern and Jerry motion for the boot insert, face dissolve and fall."""

import math
import bpy
import numpy as np
from mathutils import Vector
import common
import disney
import gang
import jerry_eyes
import ledge_world

FIRST, LAST = 970, 1022
UPPER, LOWER = -0.5, -2.2
ROOT = (-2.0, -2.0)


def floor_height(f):
    return UPPER + (LOWER - UPPER) * common.smooth((f - 986) / 26)


def lift(f):
    if not 973 < f < 986:
        return 0.0
    return 0.055 * math.sin(math.pi * (f - 973) / 13)


def current(c):
    mat = common.emissive("current below rescue ledge", (0.03, 0.6, 0.35), 1.1)
    nt = mat.node_tree
    shader = next(n for n in nt.nodes if n.type == "EMISSION")
    pos = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Scale"].default_value = 0.65
    noise.inputs["Detail"].default_value = 5
    nt.links.new(pos.outputs["Position"], noise.inputs["Vector"])
    common.key_input(noise.inputs["W"], [(FIRST, 0), (LAST, 0.3)])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.002, 0.035, 0.018, 1)
    ramp.color_ramp.elements[1].color = (0.06, 0.68, 0.36, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], shader.inputs[0])
    mesh = bpy.data.meshes.new("deep current plane")
    mesh.from_pydata(
        [(-25, -25, -8), (25, -25, -8), (25, 25, -8), (-25, 25, -8)], [], [(0, 1, 2, 3)]
    )
    mesh.materials.append(mat)
    ob = bpy.data.objects.new("deep current plane", mesh)
    c.scene.collection.objects.link(ob)
    c.lamp((-2.5, -1.5, -4.5), energy=180, color=(0.25, 1, 0.65), radius=3)


def world(c):
    mat = ledge_world.build(c)
    current(c)
    # The reverse views look west, away from the wall behind Elaine. Continue
    # the same cavern around that side instead of exposing an empty backdrop.
    for column in range(-5, 3):
        for row in range(-4, 5):
            ledge_world.rock(
                c,
                f"west cavern {column} {row}",
                (-4.7, column * 1.6, row * 1.65),
                (1.5, 2.0, 2.1),
                mat,
                3400 + column * 100 + row,
            )
    backing = bpy.data.meshes.new("west cavern backing")
    backing.from_pydata(
        [(-5.5, -12, -9), (-5.5, 6, -9), (-5.5, 6, 10), (-5.5, -12, 10)],
        [],
        [(0, 1, 2, 3)],
    )
    backing.materials.append(mat)
    ob = bpy.data.objects.new("west cavern backing", backing)
    c.scene.collection.objects.link(ob)
    ledge_world.rock(
        c,
        "upper foothold root",
        (-3.3, -2, UPPER - 0.35),
        (1.6, 1.0, 0.7),
        mat,
        221,
        flat_top=True,
    )
    ledge_world.rock(
        c, "lower shelf buttress", (-2, -0.65, -3.2), (2.4, 3.8, 1.8), mat, 229
    )
    upper = ledge_world.rock(
        c,
        "Jerry breaking foothold",
        (*ROOT, UPPER - 0.35),
        (1.9, 1.45, 0.7),
        mat,
        224,
        flat_top=True,
    )
    ledge_world.rock(
        c,
        "Jerry landing shelf",
        (*ROOT, LOWER - 0.45),
        (2.6, 1.9, 0.9),
        mat,
        228,
        flat_top=True,
    )
    for f in range(FIRST, LAST + 1):
        t = max(0, (f - 986) / 15)
        upper.location = (ROOT[0] - 1.4 * t * t, ROOT[1], UPPER - 0.35 - 4.9 * t * t)
        upper.rotation_euler = (0, -0.3 * t, 0.1 * t)
        upper.keyframe_insert("location", frame=f)
        upper.keyframe_insert("rotation_euler", frame=f)
    common.linear(upper)
    c.lamp((-3.0, -3, 1.8), energy=150, color=(1, 0.88, 0.67), radius=1.4)


def fit_feet(c, actor):
    """Fit both evaluated soles to the moving foot planes, then plant the landing.

    In the airborne interval these are pose targets, not contact claims. The
    actual moving rock and landing shelf are checked independently afterward.
    """
    body = next(o for o in actor.meshes if "head." not in o.name)
    regions = {"L": [], "R": []}
    for v in body.data.vertices:
        weights = {body.vertex_groups[g.group].name: g.weight for g in v.groups}
        legs = [
            sum(weights.get(p + side, 0) for p in ("foot.", "shin."))
            for side in ("L", "R")
        ]
        if sum(legs) > 0.4:
            regions["L" if legs[0] > legs[1] else "R"].append(v.index)
    anchors = {side: actor.where(FIRST, "foot." + side).copy() for side in ("L", "R")}
    # The foot bone slopes down toward the toes in the canonical rig. Aiming
    # that bone horizontally tips the whole shoe up by about 21 degrees.
    # Preserve its rest direction so the sole, rather than the bone, is level.
    forward = {
        side: actor.root(FIRST).to_3x3()
        @ (
            actor.arm.data.bones["foot." + side].tail_local
            - actor.arm.data.bones["foot." + side].head_local
        ).normalized()
        for side in ("L", "R")
    }
    records = []
    for f in range(FIRST, LAST + 1):
        floor = floor_height(f)
        desired = np.array([floor + 0.0001, floor + lift(f) + 0.0001])
        targets = {
            side: p + Vector((0, 0, floor - UPPER + (lift(f) if side == "R" else 0)))
            for side, p in anchors.items()
        }

        def evaluate():
            for side, p in targets.items():
                actor.reach(
                    "foot." + side,
                    f,
                    p,
                    hint=(0.15 if side == "L" else -0.15, -1, 0.2),
                    ease="linear",
                )
                actor.aim("foot." + side, f, p + forward[side], ease="linear")
            actor.bake([f])
            c.scene.frame_set(f)
            bpy.context.view_layer.update()
            ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = ev.to_mesh()
            coords = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", coords)
            coords = coords.reshape(-1, 3)
            matrix = np.array(ev.matrix_world)
            result = []
            for side in ("L", "R"):
                points = coords[regions[side]] @ matrix[:3, :3].T + matrix[:3, 3]
                result.append(points[:, 2].min())
            ev.to_mesh_clear()
            return np.array(result)

        for _ in range(6):
            heights = evaluate()
            if max(abs(heights - desired)) < 0.00002:
                break
            jacobian = []
            for side in ("L", "R"):
                targets[side].z += 0.001
                shifted = evaluate()
                jacobian.append((shifted - heights) / 0.001)
                targets[side].z -= 0.001
            delta = np.linalg.solve(np.array(jacobian).T, desired - heights)
            for side, change in zip(("L", "R"), delta):
                targets[side].z += float(np.clip(change, -0.04, 0.04))
        heights = evaluate()
        assert max(abs(heights - desired)) < 0.0001, (f, heights, desired)
        records.append(
            {
                "frame": f,
                "foot_plane": desired.tolist(),
                "sole_z": heights.tolist(),
                "ankles": {side: list(p) for side, p in targets.items()},
            }
        )
    c.notes["foot_fit"] = records


def build(c):
    c.poses.update(gang.POSES)
    world(c)
    jerry = gang.cast(c, "jerry", head="neutral")
    jerry.morph("rescue light squint", jerry_eyes.warp)
    for f, w in [(970, 0), (991, 0), (997, 1), (1003, 0.5), (1006, 0), (1022, 0)]:
        jerry.morph_key(f, "rescue light squint", w, ease="smooth")
    for f in range(FIRST, LAST + 1):
        falling = common.smooth((f - 985) / 12)
        # Cushioned landing squash compression with subtle elastic rebound at f1015..1022
        compression = common.smooth((f - 1007) / 6) * (
            1.15 - 0.45 * common.smooth((f - 1014) / 7)
        )
        flinch = math.sin(math.pi * max(0.0, min(1.0, (f - 985) / 22.0)))
        jerry.place(f, pos=(*ROOT, floor_height(f)), yaw=105)
        jerry.pose(
            f,
            "stand",
            _shift=(0, 0, -0.105 * compression),
            spine=[("x", 9 * compression - 5 * flinch)],
            chest=[("x", 6 * compression - 4 * flinch), ("z", -6 * flinch)],
            neck=[("x", -4 - 5 * common.smooth((f - 991) / 11))],
            head=[("x", -4 - 11 * common.smooth((f - 991) / 11)), ("z", -10 + 4 * flinch)],
            **{
                "upper_arm.L": [("y", 73 - 42 * falling), ("x", -14 * falling)],
                "forearm.L": [("x", -14 - 26 * falling)],
                "upper_arm.R": [("y", -73 + 32 * falling), ("x", -6 * falling)],
                "forearm.R": [("x", -12 - 20 * falling)],
            },
            fingers=[("y", 15)],
        )
    disney.overlap(jerry, "snappy", scale=0.75, exclude=("legs",))
    disney.alive(jerry, FIRST, LAST, style="jerry", amp=0.65, arms=0.25, hips=0.0, seed=5)
    fit_feet(c, jerry)
    c.notes["scope"] = (
        "Development f970-1022. One authored cavern and Jerry action across boot/face/fall views; f991 needs a two-camera dissolve. Contacts, anatomy and motion require independent saved-scene and movie review. Not installed."
    )
    return jerry

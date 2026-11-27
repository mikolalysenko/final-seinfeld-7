"""Newman dissolves into light; the canonical face and finale courier outfit."""

import math
import random
import sys
from pathlib import Path
import bpy
from mathutils import Vector
import disney
import gang
import common


def dissolve(objects):
    """One world-space breakup field over the complete figure and satchel."""
    materials = {m for ob in objects for m in ob.data.materials if m}
    for material in materials:
        material.surface_render_method = "DITHERED"
        nt = material.node_tree
        output = next(
            n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
        )
        source = output.inputs["Surface"].links[0].from_socket
        geometry = nt.nodes.new("ShaderNodeNewGeometry")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 9
        noise.inputs["Detail"].default_value = 2
        nt.links.new(geometry.outputs["Position"], noise.inputs["Vector"])
        threshold = nt.nodes.new("ShaderNodeMath")
        threshold.operation = "LESS_THAN"
        nt.links.new(noise.outputs["Fac"], threshold.inputs[0])
        common.key_input(
            threshold.inputs[1],
            [(0, -0.1), (55, -0.1), (66, 0.16), (83, 0.58), (100, 1.1), (150, 1.1)],
        )
        white = nt.nodes.new("ShaderNodeEmission")
        white.inputs[0].default_value = (1, 0.86, 0.8, 1)
        white.inputs[1].default_value = 2.5
        brighten = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(source, brighten.inputs[1])
        nt.links.new(white.outputs[0], brighten.inputs[2])
        common.key_input(
            brighten.inputs[0],
            [(0, 0), (19, 0), (42, 0.1), (65, 0.8), (81, 1), (150, 1)],
        )
        transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(threshold.outputs[0], mix.inputs[0])
        nt.links.new(brighten.outputs[0], mix.inputs[1])
        nt.links.new(transparent.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], output.inputs["Surface"])
        common.linear(nt)


def rays(c):
    rng = random.Random(2150)
    material = common.emissive("Newman release white light", (1, 0.83, 0.76), 3)
    # Feather each wedge across its UV width; a bright centre with transparent
    # edges reads as emitted light instead of a solid white triangle.
    material.surface_render_method = "DITHERED"
    nt = material.node_tree
    output = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    emission = next(n for n in nt.nodes if n.type == "EMISSION")
    uv = nt.nodes.new("ShaderNodeTexCoord")
    split = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], split.inputs[0])
    reverse = nt.nodes.new("ShaderNodeMath")
    reverse.operation = "SUBTRACT"
    reverse.inputs[0].default_value = 1
    nt.links.new(split.outputs["X"], reverse.inputs[1])
    product = nt.nodes.new("ShaderNodeMath")
    product.operation = "MULTIPLY"
    nt.links.new(split.outputs["X"], product.inputs[0])
    nt.links.new(reverse.outputs[0], product.inputs[1])
    gain = nt.nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY"
    gain.inputs[1].default_value = 4
    nt.links.new(product.outputs[0], gain.inputs[0])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(gain.outputs[0], mix.inputs[0])
    nt.links.new(transparent.outputs[0], mix.inputs[1])
    nt.links.new(emission.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], output.inputs["Surface"])
    objects = []
    for i in range(11):
        angle = rng.uniform(0, math.tau)
        direction = Vector((math.cos(angle), rng.uniform(-0.35, 0.35), math.sin(angle)))
        side = Vector((-math.sin(angle), 0, math.cos(angle)))
        origin = Vector((0, 0, rng.uniform(0.5, 1.45)))
        length = rng.uniform(4, 8)
        width = rng.uniform(0.07, 0.16)
        vertices = [
            tuple(origin),
            tuple(origin + direction * length + side * width),
            tuple(origin + direction * length - side * width),
        ]
        mesh = bpy.data.meshes.new("light wedge")
        mesh.from_pydata(vertices, [], [(0, 1, 2)])
        mesh.materials.append(material)
        uv = mesh.uv_layers.new(name="beam feather")
        for loop, co in zip(uv.data, [(0.5, 0), (0, 1), (1, 1)]):
            loop.uv = co
        ob = common.obj(c, f"release ray {i}", mesh)
        # Scale about the chest so the rays grow out of him, not the world origin.
        for v in mesh.vertices:
            v.co -= Vector((0, 0, 0.9))
        ob.location = (0, 0, 0.9)
        birth = 24 + i * 1.4
        for f, s in [
            (0, 0),
            (birth, 0),
            (birth + 8, 0.22),
            (75, 1),
            (88, 1.1),
            (112, 0),
            (150, 0),
        ]:
            ob.scale = (s,) * 3
            ob.keyframe_insert("scale", frame=f)
        common.linear(ob)
        objects.append(ob)
    # Curled red-white filaments carry the release beyond the straight rays.
    for i in range(16):
        phase = i * math.tau / 16 + rng.uniform(-0.16, 0.16)
        points = []
        for j in range(90):
            t = j / 89
            r = 5.5 * t
            a = phase + 0.8 * t * t
            points.append(
                (r * math.cos(a), 0.2 * math.sin(a * 2), 0.9 + r * math.sin(a))
            )
        core = common.emissive(f"release filament {i}", (1, 0.3, 0.25), 3)
        ob = common.tube(c, f"curling release {i}", points, 0.015, core)
        for pt in ob.data.splines[0].points:
            pt.radius = 0.6
        for f, scale in [(0, 0), (45, 0), (70, 0.6), (90, 1), (125, 1.5), (145, 1.7)]:
            ob.scale = (scale,) * 3
            ob.keyframe_insert("scale", frame=f)
        shader = next(n for n in core.node_tree.nodes if n.type == "EMISSION")
        common.key_input(
            shader.inputs[1],
            [(0, 0), (45, 0), (70, 1.7), (90, 1.7), (103, 0.25), (114, 0), (150, 0)],
        )
        # Geometry remains luminous over black until it recedes; no original pixels.
        common.linear(ob)
        common.linear(core.node_tree)
        objects.append(ob)
    return objects


def sparks(c, surfaces):
    rng = random.Random(2151)
    material = common.emissive("release motes", (1, 0.70, 0.58), 2)
    mesh = common.sphere_mesh("release mote", material)
    c.scene.frame_set(72)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pools = []
    for ob in surfaces:
        if ob.type != "MESH" or ob.hide_render:
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        # Sample each visible part in turn; the dense head must not take every mote.
        points = [ev.matrix_world @ v.co for v in me.vertices]
        ev.to_mesh_clear()
        if points:
            pools.append(points)
    for i in range(180):
        pool = pools[i % len(pools)]
        start = pool[rng.randrange(len(pool))]
        delta = start - Vector((0, 0, 0.9))
        velocity = delta.normalized() * rng.uniform(0.02, 0.055) + Vector(
            (
                rng.uniform(-0.015, 0.015),
                rng.uniform(-0.015, 0.015),
                rng.uniform(-0.005, 0.015),
            )
        )
        birth = rng.randint(65, 90)
        life = rng.randint(28, 49)
        radius = rng.uniform(0.008, 0.025)
        ob = common.obj(c, f"released mote {i}", mesh)
        for f in range(0, 151):
            age = max(0, f - birth)
            ob.location = start + velocity * age
            fade = common.smooth(age / 3) * (1 - common.smooth((age - life + 14) / 14))
            ob.scale = (radius * fade,) * 3
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("scale", frame=f)
        common.linear(ob)


def finale(name):
    module = common.load_finale(name)
    sys.modules[module.__name__] = module
    return module


def build(c):
    c.poses.update(gang.POSES)
    c.ambient(0.04, (0.4, 0.5, 0.7))
    c.lamp((-0.6, -1.5, 2.3), energy=85, color=(1, 0.88, 0.79), radius=0.8)
    c.lamp((0.8, 0.4, 1.7), energy=65, color=(0.65, 0.8, 1), radius=0.7)
    man = gang.cast(c, "newman", head="calm")
    finale("uniform").dress(man)
    man.place(0, pos=(0, 0, 0), yaw=0)
    for f, arms, elbow, head, chest, ease in [
        (0, 76, -12, -3, 1, None),
        (19, 78, -16, -2, 2, "antic_soft"),                              # subtle anticipation gather
        (45, 36, -34, -10, -4, "in_out3"),                               # elbow leads dramatic arm rise
        (75, 22, -14, -15, -7, "overshoot_soft"),                        # wrist unfolds as he dissolves
        (150, 24, -12, -14, -6, "smooth"),
    ]:
        man.pose(
            f,
            "stand",
            chest=[("x", chest)],
            upper_arm=[("y", arms), ("x", 6)],
            forearm=[("x", elbow)],
            **{"upper_arm.R": [("y", -76), ("x", 6)], "forearm.R": [("x", -12)]},
            head=[("x", head)],
            ease=ease,
        )
    # Heavy dramatic overlap & deep breathing (exclude right arm so bag-side arm stays beside satchel!)
    disney.overlap(man, "heavy", scale=0.85, exclude=("arm.R",))
    disney.alive(man, 0, 150, style="newman", amp=0.9, arms=0.0, hips=0.15, seed=1)
    before = set(bpy.data.objects)
    # Keep the bag-side arm beside his delivery while the free arm lifts.
    # Register the nested procedural prop source even when Python uses a pyc.
    courier = finale("courier_props")
    (Path(courier.__file__).parents[1] / "NIVLSFS" / "props.py").read_bytes()
    courier.attach(c, man)
    c.notes["courier_props"].pop("pose_constant_frames", None)
    c.notes["courier_props"]["fit_checked_frame"] = c.first
    c.notes["courier_props"]["moving_arm_requires_sweep_check"] = True
    extras = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
    surfaces = [
        o for o in man.meshes if o not in man.heads.values() or o == man.heads["calm"]
    ] + extras
    man.bake(range(151))
    # Camera has separate close/full views at the original flash boundary.
    for f in range(151):
        face = man.where(f, "head", local=man.face(0, 0, -0.01))
        if f < 19:
            common.frame_camera(
                c, f, (face.x, face.y - 0.43, face.z + 0.025), face, 270
            )
        else:
            distance = gang.at_keys([(19, 2.1), (42, 3.8), (90, 6.0), (150, 6.0)], f)
            height = gang.at_keys([(19, 1.18), (42, 0.92)], f)
            common.frame_camera(c, f, (0.12, -distance, 1.35), (0, 0, height), 270)
    sparks(c, surfaces)
    dissolve(surfaces)
    rays(c)
    man.override(
        "material",
        "Scene-local spatial dissolution into light; canonical face geometry and texture retained",
    )
    c.flash(0, 0)
    c.flash(14, 0)
    c.flash(15, 0.76)
    c.flash(18, 0.76)
    c.flash(19, 0)
    c.notes["scope"] = (
        "Development f0–150, no installed ENDING2E replacement; no original picture contribution."
    )
    c.notes["courier_outfit"]["scope"] = (
        "ENDING2E study; same clothing construction as ENDING01"
    )

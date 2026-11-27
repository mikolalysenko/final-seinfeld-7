"""Authored crater, night sky and synchronized blast light for FF_DAIKU.

The column and motes stay beyond the deck; this module never alters cast poses.
Pulse frames follow the original movie's surge, lull and final white-blue blast.
"""

import math
import random
import bpy
from mathutils import Vector
from geometry import mesh, cube

PULSE = [
    (391, 0.8),
    (440, 1.4),
    (661, 22),
    (675, 10),
    (690, 5),
    (710, 1),
    (721, 0.5),
    (748, 2),
    (758, 3),
    (768, 22),
    (776, 1.2),
    (780, 2),
    (788, 7),
    (796, 32),
]


def _sky(s):
    nt = s.world.node_tree
    bg = nt.nodes.get("Background")
    bg.inputs["Strength"].default_value = 0.5
    co = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(co.outputs["Normal"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements.remove(ramp.color_ramp.elements[1])
    a = ramp.color_ramp.elements[0]
    a.position = 0
    a.color = (0.035, 0.09, 0.22, 1)
    for p, c in [(0.25, (0.014, 0.035, 0.13, 1)), (0.8, (0.002, 0.004, 0.045, 1))]:
        a = ramp.color_ramp.elements.new(p)
        a.color = c
    nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4
    noise.inputs["Detail"].default_value = 3
    nt.links.new(co.outputs["Normal"], noise.inputs[0])
    cloud = nt.nodes.new("ShaderNodeValToRGB")
    cloud.color_ramp.elements[0].position = 0.35
    cloud.color_ramp.elements[0].color = (0.3, 0.4, 0.7, 1)
    cloud.color_ramp.elements[1].position = 0.7
    cloud.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(noise.outputs["Fac"], cloud.inputs[0])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.8
    nt.links.new(ramp.outputs[0], mix.inputs[1])
    nt.links.new(cloud.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], bg.inputs["Color"])
    # One mesh of distant star discs, each oriented toward the world origin.
    m = bpy.data.materials.new("cold star emission")
    m.use_nodes = True
    n = m.node_tree
    n.nodes.clear()
    e = n.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (0.38, 0.58, 1, 1)
    e.inputs[1].default_value = 2
    o = n.nodes.new("ShaderNodeOutputMaterial")
    n.links.new(e.outputs[0], o.inputs["Surface"])
    rng = random.Random(36441)
    vs = []
    fs = []
    for i in range(1400):
        a = rng.uniform(0, math.tau)
        z = rng.uniform(-0.05, 0.85)
        p = (
            Vector(
                (
                    math.cos(a) * math.sqrt(1 - z * z),
                    math.sin(a) * math.sqrt(1 - z * z),
                    z,
                )
            )
            * 95
        )
        n = p.normalized()
        u = n.cross(Vector((0, 0, 1))).normalized()
        v = n.cross(u)
        r = rng.uniform(0.025, 0.09) * (2 if i % 29 == 0 else 1)
        base = len(vs)
        for j in range(6):
            vs.append(
                p
                + r * (math.cos(j * math.tau / 6) * u + math.sin(j * math.tau / 6) * v)
            )
        fs.append(tuple(range(base, base + 6)))
    mesh("night star field", vs, fs, m)


def _column(s):
    # Analytic soft radial envelope; turbulence makes bright vertical strands.
    m = bpy.data.materials.new("crater energy volume")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Color"].default_value = (0.04, 0.22, 0.3, 1)
    v.inputs["Emission Color"].default_value = (0.3, 0.85, 1, 1)
    nt.links.new(v.outputs[0], o.inputs["Volume"])
    t = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(t.outputs["Generated"], sep.inputs[0])

    def mathnode(op, a, b=None):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, k in enumerate([a, b]):
            if k is None:
                continue
            if isinstance(k, (int, float)):
                n.inputs[i].default_value = k
            else:
                nt.links.new(k, n.inputs[i])
        return n.outputs[0]

    x = mathnode("SUBTRACT", sep.outputs["X"], 0.5)
    y = mathnode("SUBTRACT", sep.outputs["Y"], 0.5)
    rad = mathnode("ADD", mathnode("MULTIPLY", x, x), mathnode("MULTIPLY", y, y))
    gauss = mathnode("EXPONENT", mathnode("MULTIPLY", rad, -45))
    scale = nt.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (18, 18, 1.4)
    nt.links.new(t.outputs["Generated"], scale.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Scale"].default_value = 1
    noise.inputs["Detail"].default_value = 3
    nt.links.new(scale.outputs[0], noise.inputs[0])
    power = mathnode(
        "MULTIPLY",
        gauss,
        mathnode(
            "ADD",
            0.07,
            mathnode("MULTIPLY", mathnode("POWER", noise.outputs["Fac"], 5), 3),
        ),
    )
    amp = nt.nodes.new("ShaderNodeMath")
    amp.operation = "MULTIPLY"
    nt.links.new(power, amp.inputs[0])
    nt.links.new(amp.outputs[0], v.inputs["Emission Strength"])
    density = mathnode("MULTIPLY", gauss, 0.025)
    nt.links.new(density, v.inputs["Density"])
    from geometry import cube

    cube("soft crater column", (-12, 6, 20), (15, 15, 60), m)

    for f, p in PULSE:
        amp.inputs[1].default_value = p
        amp.inputs[1].keyframe_insert("default_value", frame=f)
        noise.inputs["W"].default_value = f * 0.025
        noise.inputs["W"].keyframe_insert("default_value", frame=f)


def _crater(s):
    from terrain import build

    build()


def _motes(s):
    # Sparse drifting motes around the column; no hard luminous rods.
    fil = bpy.data.materials.new("energy motes")
    fil.use_nodes = True
    nt = fil.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (0.16, 0.65, 1, 1)
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], outn.inputs["Surface"])
    for f, p in PULSE:
        em.inputs[1].default_value = 0.5 + p * 0.4
        em.inputs[1].keyframe_insert("default_value", frame=f)
    rng = random.Random(364602)
    for i in range(220):
        a = rng.uniform(0, math.tau)
        radius = rng.uniform(3, 10)
        z = rng.uniform(-11, 27)
        point = Vector((-12 + radius * math.cos(a), 6 + radius * math.sin(a), z))
        normal = (Vector((0, 0, 1)) - point).normalized()
        u = normal.cross(Vector((0, 0, 1))).normalized()
        v = normal.cross(u)
        sz = rng.uniform(0.025, 0.07)
        points = [
            sz * (math.cos(j * math.tau / 8) * u + math.sin(j * math.tau / 8) * v)
            for j in range(8)
        ]
        ob = mesh("drifting crater mote", points, [tuple(range(8))], fil)
        for f in [391, 796]:
            ob.location = point + Vector((0.001 * (f - 391), 0, 0.022 * (f - 391)))
            ob.keyframe_insert("location", frame=f)


def lights(s):
    for name, pos, target, energy, color, size in [
        ("deck fill", (0, -4, 3), (0, 0, 1), 250, (0.68, 0.78, 1), 5),
        ("warm cabin spill", (-3, 1.5, 2), (0, 0, 1), 70, (1, 0.65, 0.34), 3),
        ("crater glow", (-8, 6, 5), (0, 0.3, 0.9), 150, (0.28, 0.8, 1), 6),
    ]:
        o = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        s.collection.objects.link(o)
        o.location = pos
        o.data.energy = energy
        o.data.color = color
        o.data.shape = "DISK"
        o.data.size = size
        o.rotation_euler = (
            (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()
        )
        if name == "crater glow":
            for f, p in PULSE:
                o.data.energy = 150 + p * 350
                o.data.keyframe_insert("energy", frame=f)
    # Crater bounce; the deck's existing area light provides the matching rim.
    o = bpy.data.objects.new(
        "crater basin bounce", bpy.data.lights.new("crater basin bounce", "POINT")
    )
    s.collection.objects.link(o)
    o.location = (-12, 6, -2)
    o.data.color = (0.28, 0.8, 1)
    o.data.shadow_soft_size = 3
    for f, p in PULSE:
        o.data.energy = 500 + p * 700
        o.data.keyframe_insert("energy", frame=f)


def _glow(s):
    nt = bpy.data.node_groups.new("crater optical glow", "CompositorNodeTree")
    s.compositing_node_group = nt
    nt.interface.new_socket(
        name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
    )
    rl = nt.nodes.new("CompositorNodeRLayers")
    gl = nt.nodes.new("CompositorNodeGlare")
    gl.inputs["Type"].default_value = "Fog Glow"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 1.5
    gl.inputs["Strength"].default_value = 0.12
    nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
    out = nt.nodes.new("NodeGroupOutput")
    nt.links.new(gl.outputs["Image"], out.inputs["Image"])


def build(c):
    c.ambient(0.5, (0.035, 0.09, 0.22))
    for builder in [_sky, _column, _crater, _motes, lights, _glow]:
        builder(c.scene)
    c.scene.eevee.taa_render_samples = 96

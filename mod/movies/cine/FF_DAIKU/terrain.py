"""Authored ice basin with exposed cliff strata and wind-covered shelves."""

import math
import bpy
from mathutils import Vector
from mathutils.noise import fractal
from geometry import mat, mesh


def material():
    m = mat("stratified crater ice", (0.16, 0.25, 0.3), 0.72)
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    normal = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], normal.inputs[0])
    snow = nt.nodes.new("ShaderNodeMapRange")
    snow.inputs["From Min"].default_value = 0.38
    snow.inputs["From Max"].default_value = 0.88
    nt.links.new(normal.outputs["Z"], snow.inputs["Value"])
    broad = nt.nodes.new("ShaderNodeTexNoise")
    broad.inputs["Scale"].default_value = 0.075
    broad.inputs["Detail"].default_value = 4
    nt.links.new(geo.outputs["Position"], broad.inputs[0])
    color = nt.nodes.new("ShaderNodeValToRGB")
    color.color_ramp.elements[0].position = 0.2
    color.color_ramp.elements[0].color = (0.025, 0.065, 0.085, 1)
    color.color_ramp.elements[1].position = 0.8
    color.color_ramp.elements[1].color = (0.18, 0.31, 0.37, 1)
    nt.links.new(broad.outputs["Fac"], color.inputs[0])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    cover = nt.nodes.new("ShaderNodeMath")
    cover.operation = "MULTIPLY"
    nt.links.new(snow.outputs["Result"], cover.inputs[0])
    nt.links.new(broad.outputs["Fac"], cover.inputs[1])
    nt.links.new(cover.outputs[0], mix.inputs[0])
    nt.links.new(color.outputs[0], mix.inputs[1])
    mix.inputs[2].default_value = (0.55, 0.67, 0.7, 1)
    nt.links.new(mix.outputs[0], bs.inputs["Base Color"])
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 0.65
    fine.inputs["Detail"].default_value = 3
    nt.links.new(geo.outputs["Position"], fine.inputs[0])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.15
    nt.links.new(fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bs.inputs["Normal"])
    return m


def height(radius, angle):
    x, y = radius * math.cos(angle), radius * math.sin(angle)
    coarse = fractal(Vector((x * 0.014, y * 0.014, 2)), 1, 2, 2)
    detail = fractal(Vector((x * 0.07, y * 0.07, 0)), 1, 2, 2)
    rim = 65 * (1 + 0.1 * math.sin(5 * angle) + 0.06 * math.sin(11 * angle + 0.6))
    if radius < rim:
        t = min(1, max(0, (radius - rim + 22) / 22))
        bowl = -38 + 30 * (6 * t**5 - 15 * t**4 + 10 * t**3)
    else:
        bowl = -8 - 0.012 * (radius - rim)
    crest = 13 * math.exp(-(((radius - rim) / 7) ** 2))
    # Irregular mountain belts with broad rock shoulders, not isolated cones.
    mountain = 0
    for center, width, amount in [(165, 65, 23), (370, 110, 38), (660, 150, 45)]:
        mountain += amount * math.exp(-(((radius - center) / width) ** 2))
    mountain *= max(0, coarse + 0.3) ** 1.3
    outer = min(1, max(0, (radius - rim + 8) / 35))
    return bowl + crest + outer * mountain + (0.3 + 0.7 * outer) * detail


def build():
    vertices, faces = [], []
    radii = [0.02 + 799.98 * (j / 179) ** 1.8 for j in range(180)]
    radii.extend([1000, 1400, 2200, 3500, 6000, 12000])
    rings, sides = len(radii), 512
    for radius in radii:
        for i in range(sides):
            a = math.tau * i / sides
            vertices.append(
                (radius * math.cos(a) - 12, radius * math.sin(a) + 6, height(radius, a))
            )
    for j in range(rings - 1):
        for i in range(sides):
            a = j * sides + i
            b = j * sides + (i + 1) % sides
            faces.extend([(a, b, b + sides), (a, b + sides, a + sides)])
    return mesh("stratified ice basin", vertices, faces, material())

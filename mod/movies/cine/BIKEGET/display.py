"""Brushed brass cladding and dark stone on the vehicle showroom's raised display."""
import math
from geometry import Mesh


def finish(m, index, scale, dark, light, bump=.045, stretch=(1, 1, 1)):
    mat = m.mats[index]
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    p = nodes.get("Principled BSDF")
    coords = nodes.new("ShaderNodeTexCoord")
    mult = nodes.new("ShaderNodeVectorMath")
    mult.operation = "MULTIPLY"
    mult.inputs[1].default_value = stretch
    links.new(coords.outputs["Object"], mult.inputs[0])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3.5
    links.new(mult.outputs[0], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    for end, rgb in zip(ramp.color_ramp.elements, (dark, light)):
        end.color = (*rgb, 1)
    links.new(noise.outputs["Fac"], ramp.inputs[0])
    links.new(ramp.outputs[0], p.inputs["Base Color"])
    relief = nodes.new("ShaderNodeBump")
    relief.inputs["Strength"].default_value = bump
    relief.inputs["Distance"].default_value = .015
    links.new(noise.outputs["Fac"], relief.inputs["Height"])
    links.new(relief.outputs[0], p.inputs["Normal"])


def build(c):
    m = Mesh(c)
    stone = m.material("graphite display stone", (.06, .066, .075), metallic=.24, roughness=.36)
    brass = m.material("anodized gold panels", (.4, .25, .07), metallic=.53, roughness=.34)
    joint = m.material("recesses", (.009, .011, .015), roughness=.62)
    trim = m.material("machined edging", (.32, .34, .32), metallic=.73, roughness=.28)
    finish(m, stone, 16, (.023,.029,.034), (.15,.16,.17), .19)
    finish(m, brass, 28, (.18,.12,.039), (.53,.37,.115), .085, (1,1,12))
    m.box((0, 0, -.13), (15, 16, .25), stone, .02)
    # The front of the display and panel edges sweep diagonally across the low lens.
    for x in (-3.0, 3.0):
        m.box((x, 0, 2), (.18, 18, 5.5), joint)
        for y in range(-8, 9, 2):
            for z, h, mat in ((.35,.7,brass),(1.36,1.27,stone),(2.20,.35,brass),(3.5,2.15,stone)):
                m.box((x-math.copysign(.10,x), y, z), (.09,1.98,h), mat, .009)
            for z in (.13,.55,1.9):
                m.tube((x-math.copysign(.15,x),y-.88,z), (x-math.copysign(.155,x),y-.88,z), .016, trim)
    m.box((0, 5, 2), (12,.2,5.5), stone)
    m.box((0, 4.88, 1.14), (12,.04,.45), brass, .01)
    m.object("showroom display and cladding")
    c.sun(az=45, el=51, strength=1.65, color=(.84,.89,1), angle=12)
    c.ambient(.32,(.62,.67,.77))
    c.lamp((-2,-1,2.8), 290,(1,.83,.54),radius=.65)
    c.lamp((1.4,1.8,2.6), 550,(.72,.82,1),radius=.5)

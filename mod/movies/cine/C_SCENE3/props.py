"""C_SCENE3's own props (tools/cine/stage.py `c.prop(props.black_mail)` ...), built from a few numbers.

`black_mail`: the Black Mail, the original Final Package authorization: a black shipping label
(a stiff card with clipped corners) whose border, barcode and address lines glow violet, held by
its right end. Its face is the xz plane (it is thin along y), the glowing side toward -y.
`stain`: the mark it leaves as it sinks into him: a violet glow on a disc that the cut grows.
"""
import bmesh

VIOLET = (0.62, 0.22, 1.0)


def _glow(stage, name, color, strength):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _quad(bm, x0, z0, x1, z1, y, mat):
    vs = [bm.verts.new((x, y, z)) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
    f = bm.faces.new(vs)
    f.material_index = mat
    return f


def black_mail(stage, w=0.13, h=0.08, glow=4.0):
    """The label: a black card w x h metres with clipped corners, a violet border, a barcode and
    three address lines on its -y face. Points: centre, grip (where fingers pinch its right end),
    front (just in front of its face, for a lamp)."""
    bm = bmesh.new()
    card = stage.principled("black mail", (0.015, 0.012, 0.02), roughness=0.35)
    ink = _glow(stage, "black mail glow", VIOLET, glow)
    t, c = 0.0025, 0.012
    outline = [(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c), (w / 2, h / 2 - c),
               (w / 2 - c, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)]
    front = [bm.verts.new((x, -t / 2, z)) for x, z in outline]
    back = [bm.verts.new((x, t / 2, z)) for x, z in outline]
    bm.faces.new(front[::-1])
    bm.faces.new(back)
    for i in range(len(outline)):
        j = (i + 1) % len(outline)
        bm.faces.new((front[i], front[j], back[j], back[i]))
    y = -t / 2 - 0.0005
    b = 0.004                                            # the border, as four glowing strips
    _quad(bm, -w / 2 + c, -h / 2 + 0.003, w / 2 - c, -h / 2 + 0.003 + b, y, 1)
    _quad(bm, -w / 2 + c, h / 2 - 0.003 - b, w / 2 - c, h / 2 - 0.003, y, 1)
    _quad(bm, -w / 2 + 0.003, -h / 2 + c, -w / 2 + 0.003 + b, h / 2 - c, y, 1)
    _quad(bm, w / 2 - 0.003 - b, -h / 2 + c, w / 2 - 0.003, h / 2 - c, y, 1)
    x = -w / 2 + 0.014                                   # the barcode, left
    for k in range(11):
        bw = 0.0016 if k % 3 else 0.0032
        _quad(bm, x, -h / 2 + 0.014, x + bw, h / 2 - 0.014, y, 1)
        x += bw + 0.0022
    for k in range(3):                                   # the address lines, right
        z = h / 2 - 0.022 - k * 0.014
        _quad(bm, 0.005, z, w / 2 - 0.016 - (k == 2) * 0.02, z + 0.004, y, 1)
    o = stage.mesh_object("black mail", bm, [card, ink])
    return o, {"centre": (0, 0, 0), "grip": (w / 2 - 0.01, 0, 0), "front": (0, -0.05, 0)}


def stain(stage, glow=3.0):
    """A soft violet glow on a unit disc in the xz plane (facing -y), bright at the middle and
    gone at its rim, with a dark ring under it: the label going in like a stamp into wet wax."""
    import bpy
    bm = bmesh.new()
    import math
    center=bm.verts.new((0,0,0));previous=None
    for ring in range(1,7):
        radius=ring/6
        current=[bm.verts.new((radius*math.cos(i*math.tau/40),0,radius*math.sin(i*math.tau/40))) for i in range(40)]
        for i in range(40):
            j=(i+1)%40
            bm.faces.new((center,current[i],current[j]) if previous is None else (previous[i],current[i],current[j],previous[j]))
        previous=current
    m = bpy.data.materials.new("stain")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeTexCoord")
    length = nt.nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*VIOLET, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.05, 0.0, 0.08, 0.0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = glow
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Object"], length.inputs[0])
    nt.links.new(length.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(ramp.outputs["Alpha"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    o = stage.mesh_object("stain", bm, [m])
    o.visible_shadow = False
    return o, {"centre": (0, 0, 0)}

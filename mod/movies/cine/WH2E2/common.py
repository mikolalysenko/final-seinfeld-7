"""What WH2E2's cuts share: Susan as EARITHDD made her (one head, `serene`: her eyes are closed
all through the vision), the sealed invitation glowing between her palms, the Lifestream's light,
and Newman's letter opener.

The vision is seen through FF7's own Lifestream mist: every cut renders Susan a little
translucent (`c.opacity`) so the mist moving behind her shows through, as it does through
FF7's figure. Susan kneels at the origin facing -y, as at the altar in EARITHDD.
"""
import gang
from acting import frame_point  # noqa: F401  (the cuts import it from here)

OPENER = dict(length=1.5, grip=0.3)             # EARITHDD's letter opener
INVITE = (0.95, 0.97, 1.0)                      # the light the sealed invitation gives off


def susan(c):
    """Susan and her one head for the whole movie (`serene`: eyes closed)."""
    return gang.cast(c, "susan", head="serene")


def stream_light(c, key=1.0, fill=1.0):
    """The Lifestream: pale light from above and behind, deep blue from everywhere, and a cool
    rim; the invitation's own glow is a lamp at her hands (`glow`)."""
    c.sun(az=170, el=65, strength=2.4 * key, color=(0.80, 0.90, 1.0), angle=12)
    c.sun(az=-150, el=20, strength=1.2 * key, color=(0.55, 0.75, 1.0), angle=20)
    c.ambient(0.55 * fill, (0.45, 0.62, 1.0))


def invitation(c):
    """Cream paper, its folded flap and the burgundy wax at the flap tip."""
    import bmesh
    from mathutils import Vector

    prop = c.prop("envelope", w=.15, h=.100)
    obj = prop.obj
    wax = c.principled("invitation wax", (.36, .035, .09), roughness=.38)
    obj.data.materials.append(wax)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    prior = set(bm.faces)
    seal = bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=8, radius=1)["verts"]
    for vertex in seal:
        x, y, z = vertex.co
        vertex.co = Vector((x*.015, .004+y*.003, -.007+z*.014))
    for face in set(bm.faces)-prior:
        face.material_index = len(obj.data.materials)-1
        face.smooth = True
    bm.to_mesh(obj.data)
    bm.free()
    return prop


def glow(c, prop, strength):
    """Keep the wax and flap legible under the light reflected onto her hands."""
    for mat in prop.obj.data.materials:
        node = mat.node_tree.nodes.get("Principled BSDF")
        color = node.inputs["Base Color"].default_value
        node.inputs["Emission Color"].default_value = tuple(color)
        node.inputs["Emission Strength"].default_value = strength*(.17 if "wax" in mat.name else 1)
    return c.lamp((0, 0, 0), energy=2.6, color=INVITE, radius=0.045)


def fade_below(actor, z0, z1):
    """The vision's figure dissolves into the Lifestream downward: everything of `actor` below
    world height `z0` is gone, solid from `z1` up (a ramp on each material by world z). FF7's
    figure is only ever seen from the chest up, over the shell or in the mist."""
    import bpy
    actor.override("material", "dissolves downward into the Lifestream (WH2E2 fade_below)")
    done = set()
    for o in actor.meshes:
        for m in o.data.materials:
            if m is None or m.name in done:
                continue
            done.add(m.name)
            nt = m.node_tree
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
            link = next((lk for lk in nt.links if lk.to_node == out and lk.to_socket.name == "Surface"), None)
            if link is None:
                continue
            shader = link.from_socket
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.interpolation_type = "SMOOTHSTEP"
            ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = z0, z1
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            mix = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(geo.outputs["Position"], sep.inputs[0])
            nt.links.new(sep.outputs["Z"], ramp.inputs["Value"])
            nt.links.new(ramp.outputs["Result"], mix.inputs[0])
            nt.links.new(tr.outputs[0], mix.inputs[1])
            nt.links.new(shader, mix.inputs[2])
            nt.links.new(mix.outputs[0], out.inputs["Surface"])
            m.surface_render_method = "DITHERED"
    return bpy


def pray(c, s, frame, env, height=0.0, lean=0.0):
    """The sealed invitation upright between her palms, raised to her chin, edge-on to her face:
    EARITHDD's praying hands with the invitation in them (`press_envelope`), held higher, the way
    FF7's figure prays here. `height` raises it (metres), `lean` tips it toward her face."""
    env.key(frame, pos=(0.0, -0.25, 0.86 + height), rot=(-8 - lean, 0, -76), on=s)
    for hand, side in (("hand.L", 1), ("hand.R", -1)):
        # Put the middle of each hand against its own side of the paper.
        # The directed wrist-to-knuckle distance comes from Susan's rig.
        palm = (-.008, side*.014, -.029)
        knuckle = s.scale * s.skel.length[hand] * .65
        wrist_offset = (side*.006, .28*knuckle, -.96*knuckle)
        s.reach(hand, frame, env.at(palm, wrist_offset, s), hint=(side*.8, .2, -1.0))
        s.aim(hand, frame, env.at(palm, (0, -.014, .048), s))

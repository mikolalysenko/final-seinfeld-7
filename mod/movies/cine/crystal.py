"""Shared staging for Newman asleep in the crystal (C_SCENE2 and C_SCENE3).

The scene uses an authored undershirt, bare arms and neck. Crystal tint, depth
fade and closed eyelids are applied after that scene-specific reconstruction.
"""

import gang

HEIGHT = gang.HEIGHT["newman"]  # Newman's canonical height (the lens numbers below are for it)
# his lenses, read off a marked close-up of the `calm` head (NIVLSFS common.LENS): centred 5.1 cm
# either side of the nose tip, 3.8 cm up, 1.7 cm behind it, 3.1 cm across the radius
LENS = dict(x=0.051, forward=-0.017, up=0.038, radius=0.031)


def newman(c, height=HEIGHT, shirt=True):
    man = c.actor("newman", height=height, head="calm")
    if shirt:
        undershirt(man)
    return man


def undershirt(man):
    """Build the scene-specific torso and remove the old collar fragments."""
    import crystal_body
    man.override("outfit", "authored crystal undershirt and bare arms")
    man.override("material", "authored skin and cotton under crystal tint")
    crystal_body.rebuild(man)
    return man


def _flat(name, color):
    """An unlit colour: the lids are small curved caps that caught the key light and went white
    whatever their colour, so they carry the face's rendered shade themselves."""
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _lid(stage, color=(0.22, 0.17, 0.09), lash=(0.012, 0.009, 0.006)):
    """A shut eyelid: a flattened cap (x left, -y forward, z up) in the face's shade as it renders (linear)
    in the crystal's light, with a dark lash line along its lower edge. One metre across in x
    before sizing; the caller sizes it."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=0.5)
    for v in bm.verts:
        v.co.y = min(v.co.y, 0.0) * 0.35            # only the front half, flattened
        v.co.z *= 0.62
        if v.co.z < 0:
            v.co.z *= 1.55
    for f in bm.faces:
        cz = sum(v.co.z for v in f.verts) / len(f.verts)
        f.material_index = 1 if cz < -0.25 else 0
    o = stage.mesh_object("eyelid", bm, [_flat("eyelid", color), _flat("lashes", lash)], smooth=True)
    o.visible_shadow = False
    return o, {"centre": (0, 0, 0)}


def eyelids(c, man, frames, height=HEIGHT):
    """His eyes shut: a lid over each eye, riding the head bone. The generated head's eyes are
    painted on its lenses, so the lids sit just in front of the lens surface, inside the rims."""
    k = man.height / height
    for i, side in enumerate((1.0, -1.0)):
        lid = c.prop(_lid, name=f"newman lid {i}")
        for f in frames:
            lid.key(f, pos=man.face(side * LENS["x"] * k, (LENS["forward"] + 0.005) * k, (LENS["up"] + 0.005) * k),
                    on=(man, "head"), ease="linear")
        lid.size(frames[0], (0.036 * k, 0.036 * k, 0.036 * k))
    return k


def light(c, key=1.0, fill=1.0):
    """The crystal: cold teal light from above and from inside the stone all round."""
    c.sun(az=-55, el=40, strength=2.9 * key, color=(0.65, 0.95, 0.92), angle=20)
    c.sun(az=180, el=20, strength=1.4 * key, color=(0.45, 0.85, 0.9), angle=25)
    c.ambient(0.31 * fill, (0.35, 0.75, 0.78))


def frame(c, f, point, dist, px, el=8.0, zoom=300):
    """The camera in front of him, a little above, turned so
    `point` lands on picture point `px`."""
    from gang import frame_point
    frame_point(c, f, point, 0, el, dist, px, zoom=zoom)


TEAL = (0.28, 0.62, 0.60)       # the crystal's colour (linear)


def in_stone(man, z0, z1, tint=0.38, color=TEAL, props=()):
    """Inside the crystal: every material of the actor (and of `props`, the lids) is pulled
    `tint` of the way toward the crystal's teal, and fades out downward by world height (gone at
    `z0`, whole from `z1` up): his legs are lost in the stone, as FF7's sleeper's are. Dithered
    transparency (BLENDED sorts a head and a body wrongly)."""
    man.override("material", "inside the crystal: tinted teal and fading downward (crystal.in_stone)")
    done = set()
    objs = list(man.meshes) + [p.obj for p in props]
    for o in objs:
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
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (*color, 1.0)
            em.inputs["Strength"].default_value = 0.9
            tinted = nt.nodes.new("ShaderNodeMixShader")
            tinted.inputs[0].default_value = tint
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.interpolation_type = "SMOOTHSTEP"
            ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = z0, z1
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            faded = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(shader, tinted.inputs[1])
            nt.links.new(em.outputs[0], tinted.inputs[2])
            nt.links.new(geo.outputs["Position"], sep.inputs[0])
            nt.links.new(sep.outputs["Z"], ramp.inputs["Value"])
            nt.links.new(ramp.outputs["Result"], faded.inputs[0])
            nt.links.new(tr.outputs[0], faded.inputs[1])
            nt.links.new(tinted.outputs[0], faded.inputs[2])
            nt.links.new(faded.outputs[0], out.inputs["Surface"])
            m.surface_render_method = "DITHERED"

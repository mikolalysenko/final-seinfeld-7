"""Susan, the surface of the lake (z = 0) and the light shared by the three shots."""
import gang
from gang import frame_point  # noqa: F401  (the cuts import it from here)

WATER = (0.16, 0.42, 0.85)      # the lake's colour under the surface
FLOAT = (-0.85, 0.0, -0.03)    # where Susan's feet are as she floats: her middle is at the origin


def susan(c):
    s = gang.cast(c, "susan", head="serene")
    s.pivot = (0, 0, 0.0)
    return s


def waterline(actor, level=0.0, depth=0.35, tint=0.6, clear=0.75):
    """Under world height `level` the actor's materials go toward the lake's colour and fade:
    at the surface as modelled, `depth` metres down `tint` of the way to WATER and only `clear`
    solid (the lake's own pixels show through). Dithered transparency (BLENDED sorts a head and
    a jacket wrongly)."""
    actor.override("material", "under the lake's surface: tinted toward the water and faded (FUNERAL waterline)")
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
            under = nt.nodes.new("ShaderNodeMapRange")          # 0 above the surface, 1 at `depth`
            under.interpolation_type = "SMOOTHSTEP"
            under.inputs["From Min"].default_value, under.inputs["From Max"].default_value = level + 0.01, level - depth
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (*WATER, 1.0)
            em.inputs["Strength"].default_value = 0.8
            tint_amt = nt.nodes.new("ShaderNodeMath")
            tint_amt.operation = "MULTIPLY"
            tint_amt.inputs[1].default_value = tint
            tinted = nt.nodes.new("ShaderNodeMixShader")
            fade_amt = nt.nodes.new("ShaderNodeMath")
            fade_amt.operation = "MULTIPLY"
            fade_amt.inputs[1].default_value = 1.0 - clear
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            faded = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(geo.outputs["Position"], sep.inputs[0])
            nt.links.new(sep.outputs["Z"], under.inputs["Value"])
            nt.links.new(under.outputs["Result"], tint_amt.inputs[0])
            nt.links.new(under.outputs["Result"], fade_amt.inputs[0])
            nt.links.new(tint_amt.outputs[0], tinted.inputs[0])
            nt.links.new(shader, tinted.inputs[1])
            nt.links.new(em.outputs[0], tinted.inputs[2])
            nt.links.new(fade_amt.outputs[0], faded.inputs[0])
            nt.links.new(tinted.outputs[0], faded.inputs[1])
            nt.links.new(tr.outputs[0], faded.inputs[2])
            nt.links.new(faded.outputs[0], out.inputs["Surface"])
            m.surface_render_method = "DITHERED"


def lake_light(c, key=1.0, fill=1.0):
    """The lake: pale light from the crystal trees behind George (+y, low), a soft sky from above,
    and the water's blue from everywhere."""
    c.sun(az=180, el=24, strength=2.6 * key, color=(0.86, 0.94, 1.0), angle=20)
    c.sun(az=-20, el=70, strength=1.4 * key, color=(0.80, 0.90, 1.0), angle=25)
    c.ambient(0.55 * fill, (0.55, 0.72, 1.0))


def fold_hands(s, frame):
    """Her hands folded on her middle, palms down, left over right."""
    belly = lambda side: (lambda f: s.where(f, "spine", 0.15, local=(side * 0.05, -0.15, 0.0)))
    s.reach("hand.L", frame, belly(-0.4), hint=(0.6, -0.4, -0.6))
    s.reach("hand.R", frame, belly(0.4), hint=(-0.6, -0.4, -0.6))

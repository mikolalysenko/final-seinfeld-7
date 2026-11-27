"""Distant opaque light field: flowing depth without translucent shells on the cast."""

import common


def background(c):
    material = common.emissive("deep Lifestream", (0, 0, 0), 1)
    nt = material.node_tree
    emission = next(n for n in nt.nodes if n.type == "EMISSION")
    geometry = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "4D"
    noise.inputs["Scale"].default_value = 0.11
    noise.inputs["Detail"].default_value = 3
    noise.inputs["Roughness"].default_value = 0.58
    nt.links.new(geometry.outputs["Position"], noise.inputs["Vector"])
    common.key_input(noise.inputs["W"], [(151, 0), (794, 1.7)])
    clouds = nt.nodes.new("ShaderNodeValToRGB")
    clouds.color_ramp.elements[0].position = 0.28
    clouds.color_ramp.elements[0].color = (0.012, 0.045, 0.022, 1)
    clouds.color_ramp.elements[1].position = 0.72
    clouds.color_ramp.elements[1].color = (0.38, 0.7, 0.43, 1)
    nt.links.new(noise.outputs["Fac"], clouds.inputs[0])

    def math_node(op, a, b=None):
        node = nt.nodes.new("ShaderNodeMath")
        node.operation = op
        for i, value in enumerate([a] if b is None else [a, b]):
            if isinstance(value, (float, int)):
                node.inputs[i].default_value = value
            else:
                nt.links.new(value, node.inputs[i])
        return node.outputs[0]

    xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geometry.outputs["Position"], xyz.inputs[0])
    # A slanting current on the far sphere, distorted by the drifting field.
    diagonal = math_node(
        "SUBTRACT", xyz.outputs["X"], math_node("MULTIPLY", xyz.outputs["Z"], 0.45)
    )
    turbulence = math_node(
        "MULTIPLY", math_node("SUBTRACT", noise.outputs["Fac"], 0.5), 9
    )
    distance = math_node("DIVIDE", math_node("ADD", diagonal, turbulence), 5.5)
    gaussian = math_node(
        "EXPONENT", math_node("MULTIPLY", math_node("MULTIPLY", distance, distance), -1)
    )
    strength = nt.nodes.new("ShaderNodeValue")
    common.key_input(
        strength.outputs[0],
        [(151, 0), (674, 0), (710, 0.15), (754, 1.5), (755, 1.5), (794, 5)],
    )
    beam = nt.nodes.new("ShaderNodeMixRGB")
    beam.blend_type = "MULTIPLY"
    beam.inputs[0].default_value = 1
    beam.inputs[1].default_value = (0.68, 1, 0.74, 1)
    nt.links.new(math_node("MULTIPLY", gaussian, strength.outputs[0]), beam.inputs[2])
    combined = nt.nodes.new("ShaderNodeMixRGB")
    combined.blend_type = "ADD"
    combined.inputs[0].default_value = 1
    nt.links.new(clouds.outputs[0], combined.inputs[1])
    nt.links.new(beam.outputs[0], combined.inputs[2])
    white = nt.nodes.new("ShaderNodeMixRGB")
    white.inputs[2].default_value = (1, 1, 1, 1)
    nt.links.new(combined.outputs[0], white.inputs[1])
    common.key_input(white.inputs[0], [(151, 0), (775, 0), (794, 1)])
    nt.links.new(white.outputs[0], emission.inputs[0])
    common.key_input(
        emission.inputs[1],
        [
            (151, 0),
            (315, 0),
            (540, 0.001),
            (563, 0.3),
            (568, 0.05),
            (674, 0.025),
            (675, 0.8),
            (754, 1.2),
            (755, 1.1),
            (794, 2.2),
        ],
    )
    mesh = common.sphere_mesh("surrounding light", material)
    ob = common.obj(c, "surrounding Lifestream", mesh)
    ob.scale = (40, 40, 40)
    common.linear(nt)
    c.notes["light_field"] = (
        "Opaque distant procedural light, no translucent current shells crossing the cast."
    )

    return {
        "tree": nt,
        "white": white.inputs[0],
        "power": emission.inputs[1],
        "beam": strength.outputs[0],
        "drift": noise.inputs["W"],
    }

"""The departure's crater surround and distant stars."""

import math
import bpy
import crater_world


def build(c):
    s = c.scene
    old = crater_world.PULSE
    crater_world.PULSE = [
        (857, 45),
        (875, 8),
        (900, 3),
        (940, 0.6),
        (1000, 0.1),
        (1070, 0.03),
    ]
    try:
        crater_world.build(c)
    finally:
        crater_world.PULSE = old
    bpy.data.objects["night star field"].scale = (50, 50, 50)
    # The wider camera must not reveal the top of the close-shot volume box.
    # Keep its original base and world-space turbulence frequency while letting
    # the blast continue well above the flight, beyond the visible sky.
    column = bpy.data.objects["soft crater column"]
    column.location.z = 490
    column.dimensions.z = 1000
    material = column.data.materials[0]
    scale = next(
        n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeVectorMath"
    )
    scale.inputs[1].default_value = (18, 18, 1.4 * 1000 / 60)
    key = bpy.data.objects.new(
        "departure moon", bpy.data.lights.new("departure moon", "SUN")
    )
    s.collection.objects.link(key)
    key.rotation_euler = (math.radians(30), math.radians(-20), math.radians(-30))
    key.data.energy = 2.1
    key.data.color = (0.65, 0.76, 1)
    key.data.angle = 0.12

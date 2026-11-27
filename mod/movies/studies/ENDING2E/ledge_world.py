"""Authored fractured rock surrounding the finale's rescue ledges."""

import math
import random
import bpy


def stone(c):
    mat = c.principled("sorting cavern stone", (0.20, 0.17, 0.10), roughness=0.94)
    nt = mat.node_tree
    bs = nt.nodes.get("Principled BSDF")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 5
    noise.inputs["Detail"].default_value = 5
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.045, 0.038, 0.020, 1)
    ramp.color_ramp.elements[1].color = (0.32, 0.27, 0.17, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bs.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.32
    bump.inputs["Distance"].default_value = 0.065
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bs.inputs["Normal"])
    return mat


def rock(c, name, center, size, material, seed, flat_top=False):
    rng = random.Random(seed)
    vertices = []
    n = 9
    angles = [i * math.tau / n + rng.uniform(-0.12, 0.12) for i in range(n)]
    for row, z in enumerate((-0.5, -0.22, 0.30, 0.5)):
        for angle in angles:
            radius = rng.uniform(0.85, 1.08) * (0.85 if row in (0, 3) else 1)
            dz = 0 if flat_top and row == 3 else rng.uniform(-0.06, 0.06)
            vertices.append(
                (
                    math.cos(angle) * size[0] * radius / 2,
                    math.sin(angle) * size[1] * radius / 2,
                    (z + dz) * size[2],
                )
            )
    faces = [tuple(reversed(range(n))), tuple(range(3 * n, 4 * n))]
    for row in range(3):
        for i in range(n):
            j = (i + 1) % n
            faces.append(
                (row * n + i, row * n + j, (row + 1) * n + j, (row + 1) * n + i)
            )
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(material)
    ob = bpy.data.objects.new(name, mesh)
    c.scene.collection.objects.link(ob)
    ob.location = center
    bevel = ob.modifiers.new("small fractured edge", "BEVEL")
    bevel.width = 0.025
    bevel.segments = 1
    return ob


def build(c):
    mat = stone(c)
    # Continuous rock behind the projecting blocks closes their deep crevices.
    vertices = []
    for row in range(16):
        z = -6 + row
        for column in range(21):
            x = column - 10
            y = 2.45 + 0.12 * math.sin(x * 1.7 + z * 0.8)
            vertices.append((x, y, z))
    faces = []
    for row in range(15):
        for column in range(20):
            i = row * 21 + column
            faces.append((i, i + 1, i + 22, i + 21))
    mesh = bpy.data.meshes.new("continuous cavern backing")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(mat)
    ob = bpy.data.objects.new("continuous cavern backing", mesh)
    c.scene.collection.objects.link(ob)
    rock(
        c,
        "Elaine supporting ledge",
        (0, 0.20, -0.45),
        (2.7, 2.0, 0.9),
        mat,
        23,
        flat_top=True,
    )
    rock(
        c,
        "left hand support",
        (0.34, 0.18, 0.1348),
        (0.28, 0.30, 0.3525),
        mat,
        17,
        flat_top=True,
    )
    rng = random.Random(932)
    for column in range(-5, 6):
        for row in range(-3, 5):
            x = column * 1.45 + rng.uniform(-0.30, 0.30)
            z = row * 1.6 + rng.uniform(-0.25, 0.25)
            ob = rock(
                c,
                f"cavern wall {column} {row}",
                (x, 1.55 + rng.uniform(0, 0.5), z),
                (rng.uniform(1.5, 2.2), rng.uniform(1.1, 1.6), rng.uniform(1.9, 2.6)),
                mat,
                1200 + column * 100 + row,
            )
            ob.rotation_euler = (
                rng.uniform(-0.08, 0.08),
                rng.uniform(-0.25, 0.25),
                rng.uniform(-0.08, 0.08),
            )
    # A lower broken shelf gives the camera real foreground depth.
    rock(c, "lower broken shelf", (0.7, -0.2, -2.1), (3.7, 2.3, 1.8), mat, 65)
    for i in range(15):
        start = 941 + i % 17
        x, y = rng.uniform(-2.7, 2.7), rng.uniform(-0.5, 0.8)
        # Keep the falling lanes outside the occupied ledge. A near-centre
        # fragment otherwise passes through Elaine during the pullback.
        x = math.copysign(max(0.9, abs(x)), x)
        size = rng.uniform(0.06, 0.18)
        ob = rock(
            c,
            f"falling fragment {i}",
            (x, y, 3.8),
            (size, size * 0.8, size * 1.3),
            mat,
            i,
        )
        for f in range(c.first, c.last + 1):
            t = max(0, (f - start) / 15)
            ob.location = (x + t * 0.15, y - t * 0.15, 3.8 - 4.9 * t * t)
            ob.rotation_euler = (t * 2 + i, t * 1.4, t)
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_euler", frame=f)
    c.ambient(0.12, (0.55, 0.65, 0.50))
    c.lamp((2.3, -2.8, 3.4), energy=700, color=(1, 0.87, 0.62), radius=0.18)
    c.lamp((-1.2, -1.3, -2.0), energy=100, color=(0.30, 1, 0.65), radius=1.5)
    return mat

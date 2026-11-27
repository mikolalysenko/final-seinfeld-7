"""Authored development airship: observation gallery, hull, wings and engines.

The craft is a scene study, not a production replacement or an extracted model.
All geometry and materials are authored here; the gallery uses cast metre units.
"""

import math
import bpy
from geometry import mat, mesh, cube, tube, ellipsoid


def build():
    s = bpy.context.scene
    before = set(bpy.data.objects)
    metal = mat("weathered silver hull", (0.28, 0.31, 0.33), 0.48, 0.7)
    dark = mat("graphite hull seams", (0.045, 0.054, 0.06), 0.53, 0.7)
    bronze = mat("aged brass trim", (0.31, 0.21, 0.085), 0.4, 0.75)
    wood = mat("observation deck boards", (0.16, 0.085, 0.04), 0.8)
    glass = mat("blue cockpit glazing", (0.025, 0.085, 0.12), 0.23, 0.55)
    # Panel grain is in object space and travels with the hull.
    nt = metal.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.2
    noise.inputs["Detail"].default_value = 2
    coordinates = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(coordinates.outputs["Object"], noise.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.16, 0.19, 0.21, 1)
    ramp.color_ramp.elements[1].color = (0.43, 0.46, 0.47, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], nt.nodes["Principled BSDF"].inputs["Normal"])
    # Long center hull and lower gondola; a continuous open observation gallery
    # separates them on the near side, rather than cutting holes into a plate.
    ellipsoid("upper center envelope", (0, 2, 7.0), (20, 4.5, 3.4), metal)
    # A paneled boat hull, with a flat structural top and curved keel.
    sections = [
        (-15, 0.15),
        (-13, 0.48),
        (-10, 0.83),
        (-6, 1),
        (0, 1),
        (6, 0.94),
        (11, 0.68),
        (15, 0.18),
    ]
    profile = [
        (-3.8, -0.05),
        (-3.8, -1.0),
        (-2.8, -2.5),
        (0, -4.4),
        (2.8, -2.5),
        (3.8, -1.0),
        (3.8, -0.05),
    ]
    verts = [(x, 2 + y * w, z * w) for x, w in sections for y, z in profile]
    faces = []
    for j in range(len(sections) - 1):
        for i in range(len(profile) - 1):
            faces.append(
                (j * 7 + i, (j + 1) * 7 + i, (j + 1) * 7 + i + 1, j * 7 + i + 1)
            )
    faces.extend(
        [
            tuple(range(6, -1, -1)),
            tuple(range((len(sections) - 1) * 7, len(sections) * 7)),
            tuple(
                [j * 7 for j in range(len(sections))]
                + [j * 7 + 6 for j in reversed(range(len(sections)))]
            ),
        ]
    )
    hull = mesh("paneled lower hull", verts, faces, metal)
    for poly in hull.data.polygons:
        poly.use_smooth = False
    bevel = hull.modifiers.new("hull edge rounding", "BEVEL")
    bevel.width = 0.2
    bevel.segments = 3
    hull.modifiers.new("hull normals", "WEIGHTED_NORMAL")
    for x, w in sections[1:-1]:
        tube(
            "lower hull frame",
            [(x, 2 + y * w, z * w) for y, z in profile],
            [0.035] * len(profile),
            dark,
            N=6,
        )
    for i in [1, 2, 4, 5]:
        tube(
            "hull longitudinal seam",
            [(x, 2 + profile[i][0] * w, profile[i][1] * w) for x, w in sections],
            [0.035] * len(sections),
            dark,
            N=6,
        )

    for x in [-16, -12, -8, -4, 0, 4, 8, 12, 16]:
        radius = math.sqrt(max(0, 1 - (x / 20) ** 2))
        points = [
            (x, 2 + 4.52 * radius * math.cos(a), 7 + 3.42 * radius * math.sin(a))
            for a in [i * math.tau / 64 for i in range(65)]
        ]
        tube("envelope panel rib", points, [0.035] * len(points), dark, N=6)
    # A deck shelf, fascia, weathered planks and brass rails.
    for i in range(41):
        cube("deck plank", (-4 + i * 0.2, 0.25, -0.06), (0.19, 4.5, 0.12), wood)
    cube("gallery lower fascia", (0, -1.3, -0.65), (9, 0.23, 1.3), metal, 0.08)
    for y in [-1.05, 1.9]:
        for z, rad in [(0.96, 0.043), (0.49, 0.026), (0.12, 0.033)]:
            tube("gallery rail", [(-4.3, y, z), (4.3, y, z)], [rad, rad], bronze, N=12)
        for x in [-4.2, -3.3, -2.4, -1.5, -0.6, 0.3, 1.2, 2.1, 3, 3.9]:
            tube("gallery post", [(x, y, 0), (x, y, 0.96)], [0.024, 0.024], bronze, N=8)
    for x in [-4.5, 4.5]:
        cube("gallery metal pillar", (x, 0.2, 1.65), (0.6, 4.6, 3.3), metal, 0.2)
    cube("gallery canopy", (0, 0.2, 3.5), (10, 4.9, 0.35), dark, 0.1)
    # Swept load-bearing wings and their paneled surfaces.
    for side in [-1, 1]:
        verts = [
            (-3, 2, 4),
            (5, 2, 4),
            (-1, 2 + side * 14, 4.9),
            (-8, 2 + side * 14, 4.9),
            (-3, 2, 3.7),
            (5, 2, 3.7),
            (-1, 2 + side * 14, 4.6),
            (-8, 2 + side * 14, 4.6),
        ]
        mesh(
            "swept main wing",
            verts,
            [
                (0, 1, 2, 3),
                (4, 7, 6, 5),
                (0, 4, 5, 1),
                (1, 5, 6, 2),
                (2, 6, 7, 3),
                (3, 7, 4, 0),
            ],
            metal,
        )
        for t in [0.2, 0.4, 0.6, 0.8]:
            tube(
                "wing panel seam",
                [
                    (-3 - 5 * t, 2 + side * 14 * t, 4 + 0.9 * t),
                    (5 - 6 * t, 2 + side * 14 * t, 4 + 0.9 * t),
                ],
                [0.025, 0.025],
                dark,
                N=6,
            )
        y = 2 + side * 14
        ellipsoid("outboard engine pod", (-6, y, 6.8), (7, 2.6, 2.5), metal)
        for x in [-11, -8, -5, -2]:
            rr = math.sqrt(max(0, 1 - ((x + 6) / 7) ** 2))
            pts = [
                (x, y + 2.62 * rr * math.cos(a), 6.8 + 2.52 * rr * math.sin(a))
                for a in [i * math.tau / 32 for i in range(33)]
            ]
            tube("pod brass band", pts, [0.045] * len(pts), bronze, N=6)
        # Four broad blades, one rigid propeller parent; spin is continuous in time.
        prop = bpy.data.objects.new("engine propeller", None)
        s.collection.objects.link(prop)
        prop.location = (-13.2, y, 6.8)
        ellipsoid("propeller boss", (-13.2, y, 6.8), (0.5, 0.48, 0.48), bronze)
        for i in range(4):
            a = i * math.pi / 2
            vs = []
            for xx, rad, tan in [
                (-0.08, 0.35, -0.1),
                (-0.08, 4.0, -0.18),
                (0.08, 4.4, 0.3),
                (0.08, 0.6, 0.34),
            ]:
                vs.append(
                    (
                        xx,
                        rad * math.cos(a) - tan * math.sin(a),
                        rad * math.sin(a) + tan * math.cos(a),
                    )
                )
            ob = mesh("propeller blade", vs, [(0, 1, 2, 3)], dark)
            ob.parent = prop
        for f in [857, 1070]:
            prop.rotation_euler.x = (f - 857) * 1.9
            prop.keyframe_insert("rotation_euler", frame=f)
    # Tailplanes and upright fins.
    for side in [-1, 1]:
        mesh(
            "tail stabilizer",
            [(13, 2, 7), (19, 2, 7), (17, 2 + side * 8, 7.5), (13, 2 + side * 8, 7.5)],
            [(0, 1, 2, 3)],
            metal,
        )
    mesh(
        "vertical tail fin",
        [(12, 2, 8), (19, 2, 7), (17, 2, 15), (14, 2, 15)],
        [(0, 1, 2, 3)],
        metal,
    )
    for x in [-14, -11, -8]:
        # Follow the envelope instead of placing planar cards above its nose.
        # Subdivisions keep each pane attached along the compound curvature.
        for side in [-1, 1]:
            points = []
            faces = []
            for j in range(5):
                angle = math.radians(25 + 23 * j / 4)
                for i in range(5):
                    xx = x - 0.85 + 1.7 * i / 4
                    radius = math.sqrt(1 - (xx / 20) ** 2)
                    yy = side * 4.5 * radius * math.cos(angle)
                    zz = 3.4 * radius * math.sin(angle)
                    # Lift 3 cm along the ellipsoid normal to avoid z-fighting.
                    normal = (xx / 400, yy / 4.5**2, zz / 3.4**2)
                    length = math.sqrt(sum(v * v for v in normal))
                    points.append(
                        tuple(
                            base + 0.03 * n / length
                            for base, n in zip((xx, 2 + yy, 7 + zz), normal)
                        )
                    )
            for j in range(4):
                for i in range(4):
                    k = j * 5 + i
                    face = (k, k + 1, k + 6, k + 5)
                    faces.append(face if side == -1 else tuple(reversed(face)))
            mesh("cockpit window", points, faces, glass)
    # Flush louvres belong to the gallery pillars. The earlier free-standing
    # porthole ellipsoids did not follow the tapered envelope surface.
    for x in [-4.5, 4.5]:
        cube("gallery vent recess", (x, -2.11, 2.15), (0.43, 0.04, 0.95), dark)
        for j in range(7):
            cube(
                "gallery vent slat",
                (x, -2.145, 1.78 + j * 0.12),
                (0.42, 0.05, 0.045),
                bronze,
            )
    # Small rivet heads follow the structural seams on the lower hull.
    studs = []
    for x, w in sections[1:-1]:
        for side in [-1, 1]:
            for j in range(9):
                z = -0.18 - j * 0.08
                studs.append((x + 0.10, 2 + side * (3.8 * w + 0.025), z * w))
    for side in [-1, 1]:
        for j in range(71):
            x = -10 + 20 * j / 70
            for (xa, wa), (xb, wb) in zip(sections, sections[1:]):
                if xa <= x <= xb:
                    w = wa + (wb - wa) * (x - xa) / (xb - xa)
                    studs.append((x, 2 + side * (3.8 * w + 0.025), -0.18 * w))
                    break
    vertices, faces = [], []
    for x, y, z in studs:
        base = len(vertices)
        for j in range(5):
            phi = math.pi * (j + 0.5) / 5
            for i in range(8):
                a = math.tau * i / 8
                vertices.append(
                    (
                        x + 0.045 * math.sin(phi) * math.cos(a),
                        y + 0.035 * math.sin(phi) * math.sin(a),
                        z + 0.045 * math.cos(phi),
                    )
                )
        for j in range(4):
            for i in range(8):
                k = base + j * 8 + i
                n = base + j * 8 + (i + 1) % 8
                faces.append((k, n, n + 8, k + 8))
        faces.append(tuple(base + i for i in reversed(range(8))))
        faces.append(tuple(base + 32 + i for i in range(8)))
    mesh("hull seam rivets", vertices, faces, bronze)
    return set(bpy.data.objects) - before

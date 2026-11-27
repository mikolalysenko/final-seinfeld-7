"""Authored safari rider, catalogue and wheeled plush tiger for the deck draft."""

import bpy, math
from mathutils import Vector
from geometry import mat, ellipsoid, cube, mesh
import numpy as np


def tube(name, centers, radii, m, N=32):
    # Parallel-transport ring frame prevents the previous axis-switch crease.
    from mathutils import Quaternion

    cc = [Vector(p) for p in centers]
    rr = list(radii)

    def cat(a, b, c, d, t):
        return 0.5 * (
            (2 * b)
            + (-a + c) * t
            + (2 * a - 5 * b + 4 * c - d) * t * t
            + (-a + 3 * b - 3 * c + d) * t * t * t
        )

    if len(cc) > 2:
        new = []
        rad = []
        for j in range(len(cc) - 1):
            ids = [max(0, j - 1), j, j + 1, min(len(cc) - 1, j + 2)]
            for k in range(12):
                t = k / 12
                new.append(cat(*[cc[i] for i in ids], t))
                rad.append(cat(*[rr[i] for i in ids], t))
        cc = new + [cc[-1]]
        rr = rad + [rr[-1]]
    tangents = [
        (cc[min(len(cc) - 1, j + 1)] - cc[max(0, j - 1)]).normalized()
        for j in range(len(cc))
    ]
    axis = tangents[0]
    right = axis.cross(
        Vector((0, 0, 1)) if abs(axis.z) < 0.9 else Vector((0, 1, 0))
    ).normalized()
    verts = []
    faces = []
    for j, (p, r, axis) in enumerate(zip(cc, rr, tangents)):
        if j:
            right = tangents[j - 1].rotation_difference(axis) @ right
        right = (right - axis * right.dot(axis)).normalized()
        up = axis.cross(right)
        for i in range(N):
            a = math.tau * i / N
            verts.append(tuple(p + r * (right * math.cos(a) + up * math.sin(a))))
    for j in range(len(cc) - 1):
        for i in range(N):
            faces.append(
                (
                    j * N + i,
                    j * N + (i + 1) % N,
                    (j + 1) * N + (i + 1) % N,
                    (j + 1) * N + i,
                )
            )
    faces.extend(
        [tuple(reversed(range(N))), tuple(range((len(cc) - 1) * N, len(cc) * N))]
    )
    return mesh(name, verts, faces, m)


def unite(objects, name, voxel=0.003):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
        # Smooth each coarse source surface before constructing its volume.
        sub = o.modifiers.new("source curvature", "SUBSURF")
        sub.levels = 2

    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = name
    o.data.remesh_voxel_size = voxel
    bpy.ops.object.voxel_remesh()
    m = o.modifiers.new("fabric smoothing", "SMOOTH")
    m.factor = 0.7
    m.iterations = 12
    bpy.ops.object.modifier_apply(modifier=m.name)
    for p in o.data.polygons:
        p.use_smooth = True
    return o


def build():
    before = set(bpy.data.objects)
    orange = mat("plush orange", (0.46, 0.18, 0.035), 0.95)
    cream = mat("plush cream", (0.64, 0.51, 0.30), 0.95)
    dark = mat("charcoal seams", (0.018, 0.012, 0.008), 0.95)
    nose = mat("rose nose", (0.24, 0.08, 0.065), 0.8)
    eye = mat("amber eye", (0.64, 0.33, 0.055), 0.3)
    white = mat("eye glint", (0.9, 0.9, 0.82), 0.2)
    wood = mat("wheeled plinth", (0.17, 0.07, 0.025))
    rubber = mat("wheels", (0.018, 0.018, 0.022))
    skin = mat("rider skin", (0.56, 0.34, 0.22), 0.83)
    khaki = mat("safari jacket", (0.31, 0.27, 0.16))
    shirt = mat("linen shirt", (0.64, 0.59, 0.43))
    scarf = mat("rust neckerchief", (0.32, 0.08, 0.035))
    leather = mat("riding boots", (0.035, 0.022, 0.014))
    hair = mat("silver hair", (0.46, 0.48, 0.51))
    brow = mat("brows", (0.065, 0.058, 0.052))
    paper = mat("catalogue paper", (0.74, 0.69, 0.53))
    lip = mat("closed lip", (0.27, 0.12, 0.09))
    # Shared plush material has woven-scale bump; stripes are explicit sewn panels.
    for m in [orange, cream]:
        nt = m.node_tree
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 190
        noise.inputs["Detail"].default_value = 2
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.18
        bump.inputs["Distance"].default_value = 0.0015
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(
            bump.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"]
        )
    ellipsoid("tiger stuffing", (0, 0, 0.66), (0.52, 0.39, 0.58), orange)
    ellipsoid("cream belly", (0, -0.29, 0.62), (0.37, 0.15, 0.43), cream)
    ellipsoid("tiger head", (0, -0.07, 1.18), (0.39, 0.32, 0.31), orange)
    for side in [-1, 1]:
        ellipsoid("round ear", (side * 0.31, -0.04, 1.42), (0.13, 0.07, 0.14), orange)
        ellipsoid("inner ear", (side * 0.31, -0.103, 1.42), (0.082, 0.025, 0.085), dark)
        ellipsoid("muzzle", (side * 0.11, -0.338, 1.08), (0.15, 0.09, 0.10), cream)
        ellipsoid(
            "button eye", (side * 0.15, -0.348, 1.255), (0.055, 0.022, 0.063), eye
        )
        ellipsoid(
            "eye pupil", (side * 0.15, -0.369, 1.255), (0.025, 0.008, 0.044), dark
        )
        ellipsoid(
            "small eye glint",
            (side * 0.135, -0.378, 1.278),
            (0.009, 0.005, 0.012),
            white,
        )
        tube(
            "tiger brow",
            [
                (side * 0.08, -0.354, 1.316),
                (side * 0.15, -0.354, 1.335),
                (side * 0.22, -0.326, 1.32),
            ],
            [0.012, 0.018, 0.008],
            dark,
            12,
        )
        tube(
            "stubby arm",
            [
                (side * 0.43, 0.02, 0.90),
                (side * 0.62, -0.03, 0.82),
                (side * 0.64, -0.19, 0.74),
            ],
            [0.17, 0.15, 0.145],
            orange,
        )
        ellipsoid("mitten paw", (side * 0.64, -0.20, 0.72), (0.16, 0.14, 0.14), orange)
        ellipsoid("broad foot", (side * 0.28, -0.13, 0.18), (0.25, 0.32, 0.15), orange)
        cube("wood skid", (side * 0.28, -0.09, 0.065), (0.47, 0.52, 0.06), wood, 0.025)
        for y in [-0.24, 0.11]:
            for x in [side * 0.28 - 0.20, side * 0.28 + 0.20]:
                o = ellipsoid(
                    "small wheel", (x, y, 0.070), (0.030, 0.070, 0.070), rubber
                )
        for k in [-1, 0, 1]:
            tube(
                "paw stitch",
                [
                    (side * 0.64 + k * 0.035, -0.33, 0.71),
                    (side * 0.64 + k * 0.035, -0.329, 0.75),
                ],
                [0.004, 0.004],
                dark,
                8,
            )
        # Short tapering cheek stripes, kept on the head surface.

    ellipsoid("tiger nose", (0, -0.415, 1.135), (0.055, 0.032, 0.033), nose)
    tube(
        "stitched mouth",
        [(0, -0.415, 1.11), (0, -0.415, 1.06), (-0.06, -0.405, 1.035)],
        [0.005, 0.005, 0.003],
        dark,
        10,
    )
    tube(
        "stitched mouth",
        [(0, -0.415, 1.06), (0.06, -0.405, 1.035)],
        [0.005, 0.003],
        dark,
        10,
    )
    tube(
        "plush tail",
        [(0, 0.32, 0.42), (0.35, 0.52, 0.32), (0.65, 0.46, 0.42), (0.72, 0.28, 0.61)],
        [0.075, 0.07, 0.055, 0.035],
        orange,
    )
    # Rider is seated behind the tiger's head, with his own face and no mouth overlay.
    ellipsoid("jacket torso", (0, 0.12, 1.64), (0.17, 0.12, 0.25), khaki)
    ellipsoid("seated hips", (0, 0.12, 1.42), (0.18, 0.14, 0.10), khaki)
    cube("shirt front", (0, -0.007, 1.70), (0.13, 0.018, 0.24), shirt, 0.014)
    for side in [-1, 1]:
        tube(
            "seated thigh",
            [
                (side * 0.11, 0.12, 1.45),
                (side * 0.25, 0.02, 1.39),
                (side * 0.29, -0.06, 1.25),
            ],
            [0.10, 0.105, 0.075],
            khaki,
        )
        tube(
            "riding boot shaft",
            [(side * 0.29, -0.055, 1.25), (side * 0.30, -0.04, 1.08)],
            [0.076, 0.068],
            leather,
        )
        ellipsoid(
            "riding boot toe", (side * 0.30, -0.12, 1.06), (0.075, 0.13, 0.06), leather
        )
        tube(
            "jacket sleeve",
            [
                (side * 0.15, 0.12, 1.80),
                (side * 0.24, -0.04, 1.65),
                (side * 0.18, -0.20, 1.66),
            ],
            [0.075, 0.067, 0.055],
            khaki,
        )
        ellipsoid("hand", (side * 0.18, -0.225, 1.66), (0.044, 0.05, 0.035), skin)
        cube(
            "jacket pocket",
            (side * 0.10, -0.01, 1.58),
            (0.085, 0.018, 0.085),
            khaki,
            0.012,
        )
        ellipsoid(
            "pocket button", (side * 0.10, -0.027, 1.61), (0.008, 0.004, 0.008), dark
        )
    tube("neck", [(0, 0.12, 1.82), (0, 0.12, 1.91)], [0.07, 0.065], skin)
    tube(
        "neckerchief",
        [
            (0, -0.012, 1.83),
            (-0.045, -0.03, 1.74),
            (0, -0.04, 1.68),
            (0.04, -0.03, 1.76),
        ],
        [0.025, 0.03, 0.018, 0.025],
        scarf,
    )
    # Joined head mass, square jaw and long nose.
    parts = [
        ellipsoid("head", (0, 0.115, 2.00), (0.105, 0.085, 0.16), skin),
        cube("square jaw", (0, 0.085, 1.92), (0.17, 0.12, 0.10), skin, 0.025),
        ellipsoid("long nose", (0, 0.008, 1.995), (0.020, 0.040, 0.050), skin),
    ]
    head = unite(parts, "Peterman continuous face", 0.0015)
    for side in [-1, 1]:
        ellipsoid("ear", (side * 0.105, 0.11, 1.99), (0.025, 0.025, 0.045), skin)
        ellipsoid(
            "eye white", (side * 0.047, 0.028, 2.025), (0.025, 0.012, 0.012), white
        )
        ellipsoid("blue eye", (side * 0.047, 0.014, 2.025), (0.008, 0.005, 0.010), brow)
        tube(
            "upper eyelid",
            [
                (side * 0.024, 0.022, 2.028),
                (side * 0.047, 0.012, 2.036),
                (side * 0.071, 0.023, 2.028),
            ],
            [0.002, 0.0035, 0.002],
            skin,
            16,
        )
        tube(
            "heavy brow",
            [
                (side * 0.021, 0.012, 2.052),
                (side * 0.050, 0.010, 2.060),
                (side * 0.080, 0.030, 2.052),
            ],
            [0.009, 0.012, 0.007],
            brow,
            12,
        )
        ellipsoid("sideburn", (side * 0.095, 0.083, 2.04), (0.017, 0.021, 0.054), hair)
    # Swept silver coiffure; lock ridges flow back rather than floating above the head.
    ellipsoid("silver coiffure", (0, 0.13, 2.13), (0.108, 0.094, 0.055), hair)
    for x in [-0.06, -0.02, 0.02, 0.06]:
        ellipsoid(
            "swept hair lock",
            (x, 0.115, 2.145 - abs(x) * 0.1),
            (0.032, 0.075, 0.043),
            hair,
        )
    tube(
        "closed mouth",
        [(-0.043, 0.008, 1.94), (0, -0.005, 1.935), (0.043, 0.008, 1.94)],
        [0.003, 0.004, 0.003],
        lip,
        12,
    )
    # Oversized catalogue reads in the wide shot and gives the rider a characteristic prop.
    book = cube("catalogue", (0, -0.25, 1.64), (0.32, 0.035, 0.20), paper, 0.006)
    book.rotation_euler.x = math.radians(18)
    for text, z, size in [
        ("J. PETERMAN", 0.063, 0.022),
        ("THE URBAN", 0.005, 0.023),
        ("EXPLORER", -0.026, 0.023),
    ]:
        curve = bpy.data.curves.new("catalogue lettering", "FONT")
        curve.body = text
        curve.size = size
        curve.align_x = "CENTER"
        curve.extrude = 0.0001
        o = bpy.data.objects.new("catalogue " + text, curve)
        bpy.context.scene.collection.objects.link(o)
        o.data.materials.append(dark)
        o.parent = book
        o.location = (0, -0.019, z)
        o.rotation_euler = (math.pi / 2, 0, 0)
    # Seat both grips around the catalogue, with a narrow clearance at the cover.
    for hand in [
        o
        for o in bpy.context.scene.objects
        if o.name.startswith("hand") and o.type == "MESH"
    ]:
        cutter = book.copy()
        cutter.data = book.data.copy()
        bpy.context.scene.collection.objects.link(cutter)
        cutter.scale = (1.003, 1.025, 1.004)
        bpy.ops.object.select_all(action="DESELECT")
        hand.select_set(True)
        bpy.context.view_layer.objects.active = hand
        cut = hand.modifiers.new("catalogue clearance", "BOOLEAN")
        cut.operation = "DIFFERENCE"
        cut.solver = "EXACT"
        cut.object = cutter
        bpy.ops.object.modifier_apply(modifier=cut.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
    # Blend the plush shell and tailoring; keep distinct ears, cuffs, paws as sewn parts.
    for side in [-1, 1]:
        ellipsoid(
            "arm shoulder stuffing",
            (side * 0.43, 0.02, 0.90),
            (0.17, 0.17, 0.17),
            orange,
        )
        ellipsoid(
            "arm paw stuffing",
            (side * 0.64, -0.19, 0.74),
            (0.145, 0.145, 0.145),
            orange,
        )
        ellipsoid(
            "sleeve shoulder stuffing",
            (side * 0.15, 0.12, 1.80),
            (0.075, 0.075, 0.075),
            khaki,
        )
    shell = [
        o
        for o in bpy.context.scene.objects
        if o.name.startswith(
            (
                "tiger stuffing",
                "stubby arm",
                "plush tail",
                "arm shoulder stuffing",
                "arm paw stuffing",
                "mitten paw",
            )
        )
    ]
    unite(shell, "continuous plush shell", 0.004)
    jacket = [
        o
        for o in bpy.context.scene.objects
        if o.name.startswith(
            ("jacket torso", "jacket sleeve", "sleeve shoulder stuffing")
        )
    ]
    unite(jacket, "continuous safari jacket", 0.002)
    coiffure = [
        o
        for o in bpy.context.scene.objects
        if o.name.startswith(("silver coiffure", "swept hair lock", "sideburn"))
    ]
    unite(coiffure, "combed silver hair", 0.0015)
    # Painted cloth stripes follow the actual surface, including the rear.
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH" or not o.data.materials or o.data.materials[0] != orange:
            continue
        if not o.name.startswith(
            ("continuous plush", "tiger head", "broad foot", "round ear")
        ):
            continue
        if o.name.startswith(("round ear", "broad foot")):
            continue
        if o.name.startswith("tiger head"):
            sub = o.modifiers.new("head fabric density", "SUBSURF")
            sub.levels = 3
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.modifier_apply(modifier=sub.name)
        me = o.data
        co = np.array([tuple(v.co) for v in me.vertices])
        x, y, z = co.T
        if o.name.startswith("tiger head"):
            side = np.clip((abs(x) - 0.19) / 0.05, 0, 1)
            wave = np.sin((z - 1.1) * 42 + 3.5 * (abs(x) - 0.2) + y * 5)
            sides = np.clip((wave - 0.60) / 0.12, 0, 1) * side
            forehead = (
                np.clip((z - 1.29) / 0.025, 0, 1)
                * np.clip((-y - 0.18) / 0.03, 0, 1)
                * np.clip((0.19 - abs(x)) / 0.04, 0, 1)
            )
            forehead *= np.clip((np.cos(x * 62) - 0.65) / 0.15, 0, 1)
            weight = np.maximum(sides, forehead)
        else:
            ang = np.arctan2(x, y)
            phase = z * 30 + 2 * np.sin(ang * 3) + 0.6 * np.sin(z * 13 + ang * 4)
            weight = np.clip((np.sin(phase) - 0.57) / 0.13, 0, 1)
            front = np.clip((-y - 0.11) / 0.15, 0, 1) * np.clip(
                (0.32 - abs(x)) / 0.1, 0, 1
            )
            weight *= 1 - front
        att = me.color_attributes.new(
            name="sewn stripes", type="FLOAT_COLOR", domain="POINT"
        )
        rgba = np.column_stack((weight, weight, weight, np.ones(len(weight)))).astype(
            np.float32
        )
        att.data.foreach_set("color", rgba.ravel())
        material = orange.copy()
        material.name = "striped woven cloth"
        nt = material.node_tree
        bs = nt.nodes["Principled BSDF"]
        c = nt.nodes.new("ShaderNodeVertexColor")
        c.layer_name = "sewn stripes"
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = (0.46, 0.18, 0.035, 1)
        mix.inputs[2].default_value = (0.018, 0.012, 0.008, 1)
        nt.links.new(c.outputs["Color"], mix.inputs[0])
        nt.links.new(mix.outputs[0], bs.inputs["Base Color"])
        o.data.materials[0] = material
        if o.name.startswith("continuous plush"):
            pw = (
                np.clip((abs(x) - 0.51) / 0.018, 0, 1)
                * np.clip((-0.16 - y) / 0.018, 0, 1)
                * np.clip((0.845 - z) / 0.018, 0, 1)
            )
            att = me.color_attributes.new(
                name="cream mittens", type="FLOAT_COLOR", domain="POINT"
            )
            att.data.foreach_set(
                "color",
                np.column_stack((pw, pw, pw, np.ones(len(pw))))
                .astype(np.float32)
                .ravel(),
            )
            c = nt.nodes.new("ShaderNodeVertexColor")
            c.layer_name = "cream mittens"
            paint = nt.nodes.new("ShaderNodeMixRGB")
            nt.links.new(c.outputs["Color"], paint.inputs[0])
            nt.links.new(mix.outputs[0], paint.inputs[1])
            paint.inputs[2].default_value = (0.64, 0.51, 0.30, 1)
            nt.links.new(paint.outputs[0], bs.inputs["Base Color"])
    created = sorted(set(bpy.data.objects) - before, key=lambda o: o.name)
    for o in created:
        if o.name.startswith("small wheel"):
            center = sum((v.co for v in o.data.vertices), Vector()) / len(
                o.data.vertices
            )
            for v in o.data.vertices:
                v.co -= center
            o.location = center
            o.rotation_euler.z = math.pi / 2
        elif o.parent is None:
            o.location.z += 0.04
    return created

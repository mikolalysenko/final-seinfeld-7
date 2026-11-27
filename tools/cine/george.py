"""Authored George parka, trousers, boots and neck for the current cinematic cast.

Replace the damaged clothing and imported collar fragments while retaining the
forward face and hand surfaces. The existing skeleton and rig properties remain
unchanged. Garment weights follow the local torso and limb chains; hands lose
remote torso/leg influences. All rebuilt surfaces close before skinning.

Dimensions describe George's current source mesh, not a general wardrobe tool.
"""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector


def finish(body, rig, heads):
    heads = list(heads)
    if len(heads) != 1:
        raise ValueError("George wardrobe expects the single neutral source head")
    head = heads[0]

    def smooth(t):
        t = max(0, min(1, t))
        return t * t * (3 - 2 * t)

    def mat(name, color):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = 0.82
        return m

    skin = mat("authored throat", (0.53, 0.29, 0.18))

    def threshold(x, y):
        return min(
            0.610,
            0.445
            + 0.150 * smooth((y + 0.04) / 0.10)
            + 0.08 * smooth((abs(x) - 0.16) / 0.07),
        )

    bm = bmesh.new()
    bm.from_mesh(head.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    for v in bm.verts:
        v.co.z -= threshold(v.co.x, v.co.y)
    bmesh.ops.bisect_plane(
        bm,
        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
        dist=1e-7,
        plane_co=(0, 0, 0),
        plane_no=(0, 0, 1),
        clear_inner=True,
    )
    for v in bm.verts:
        v.co.z += threshold(v.co.x, v.co.y)
        if v.co.y > 0.02 and v.co.z < 0.68:
            t = smooth((0.68 - v.co.z) / 0.09)
            v.co.y = 0.02 + (v.co.y - 0.02) * (1 - 0.55 * t)
            v.co.x *= 1 - 0.16 * t
    # The curved cut separates four pieces of the imported collar from the head.
    # Keep the connected face/hair shell; closed stray islands still look torn.
    seen = set()
    components = []
    for start in bm.verts:
        if start in seen:
            continue
        pending = [start]
        seen.add(start)
        component = []
        while pending:
            vertex = pending.pop()
            component.append(vertex)
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        components.append(component)
    largest = max(components, key=len)
    for component in components:
        if component is largest:
            continue
        if any(
            v.co.y < -0.04 and v.co.z > 0.48 and abs(v.co.x) < 0.16 for v in component
        ):
            raise ValueError("George collar cleanup would discard a facial surface")
        bmesh.ops.delete(bm, geom=component, context="VERTS")
    bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=1e-7)
    bm.verts.index_update()
    bm.edges.index_update()
    head.data.materials.append(skin)
    mi = len(head.data.materials) - 1
    filled = bmesh.ops.holes_fill(
        bm, edges=[e for e in bm.edges if e.is_boundary], sides=0
    )
    for f in filled.get("faces", []):
        f.material_index = mi
        f.smooth = True
    if any(not e.is_manifold for e in bm.edges):
        raise ValueError("George head closure is not manifold")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(head.data)
    bm.free()
    for group in head.vertex_groups:
        group.remove(list(range(len(head.data.vertices))))
    (head.vertex_groups.get("head") or head.vertex_groups.new(name="head")).add(
        list(range(len(head.data.vertices))), 1, "REPLACE"
    )

    def loft(name, rows, N=64, axis="z"):
        vv = []
        ff = []
        for center, ra, rb in rows:
            center = Vector(center)
            for i in range(N):
                t = i * math.tau / N
                off = (
                    Vector((ra * math.cos(t), rb * math.sin(t), 0))
                    if axis == "z"
                    else Vector((0, ra * math.cos(t), rb * math.sin(t)))
                )
                vv.append(tuple(center + off))
        for j in range(len(rows) - 1):
            for i in range(N):
                ff.append(
                    (
                        j * N + i,
                        j * N + (i + 1) % N,
                        (j + 1) * N + (i + 1) % N,
                        (j + 1) * N + i,
                    )
                )
        ff.extend(
            [
                tuple(reversed(range(N))),
                tuple(range((len(rows) - 1) * N, len(rows) * N)),
            ]
        )
        me = bpy.data.meshes.new(name)
        me.from_pydata(vv, [], ff)
        me.update()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        return o

    neck = loft(
        "authored neck",
        [
            ((-0.006, cy, z), rx, ry)
            for z, cy, rx, ry in [
                (0.35, 0.025, 0.080, 0.072),
                (0.40, 0.030, 0.080, 0.065),
                (0.47, 0.045, 0.077, 0.055),
                (0.54, 0.055, 0.075, 0.050),
                (0.60, 0.055, 0.075, 0.050),
            ]
        ],
    )
    neck.data.materials.append(skin)
    for name in ["head", "neck", "chest"]:
        neck.vertex_groups.new(name=name)
    for v in neck.data.vertices:
        h = smooth((v.co.z - 0.42) / 0.13)
        c = 1 - smooth((v.co.z - 0.35) / 0.08)
        for name, w in [
            ("head", h),
            ("neck", (1 - h) * (1 - c)),
            ("chest", (1 - h) * c),
        ]:
            if w:
                neck.vertex_groups[name].add([v.index], w, "REPLACE")
    neck.parent = rig
    mod = neck.modifiers.new("rig", "ARMATURE")
    mod.object = rig
    for f in neck.data.polygons:
        f.use_smooth = True
    coat = loft(
        "authored parka",
        [
            ((-0.006, cy, z), rx, ry)
            for z, rx, ry, cy in [
                (-0.24, 0.29, 0.19, 0.015),
                (-0.20, 0.315, 0.205, 0.01),
                (-0.08, 0.33, 0.235, 0.0),
                (0.08, 0.335, 0.24, -0.005),
                (0.22, 0.325, 0.225, -0.005),
                (0.32, 0.30, 0.19, 0.015),
                (0.39, 0.265, 0.16, 0.025),
                (0.435, 0.20, 0.125, 0.02),
                (0.46, 0.13, 0.095, -0.005),
                (0.49, 0.105, 0.083, -0.025),
            ]
        ],
    )
    parts = [coat]
    for side in ["L", "R"]:
        shoulder = rig.data.bones["upper_arm." + side].head_local
        elbow = rig.data.bones["forearm." + side].head_local
        wrist = rig.data.bones["hand." + side].head_local
        rows = []
        for p, r in [
            (shoulder, 0.12),
            (shoulder.lerp(elbow, 0.3), 0.13),
            (shoulder.lerp(elbow, 0.65), 0.125),
            (elbow, 0.12),
            (elbow.lerp(wrist, 0.45), 0.112),
            (elbow.lerp(wrist, 0.85), 0.100),
            (wrist, 0.090),
        ]:
            rows.append((p, r, r))
        parts.append(loft("parka sleeve", rows, 48, "x"))
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=1)
        for v in bm.verts:
            v.co = shoulder + Vector((v.co.x * 0.145, v.co.y * 0.13, v.co.z * 0.12))
        me = bpy.data.meshes.new("rounded shoulder")
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new("rounded shoulder", me)
        bpy.context.scene.collection.objects.link(ob)
        parts.append(ob)
    pants = loft(
        "authored trousers pelvis",
        [
            ((-0.006, 0.025, z), rx, ry)
            for z, rx, ry in [
                (-0.10, 0.275, 0.17),
                (-0.19, 0.27, 0.17),
                (-0.27, 0.23, 0.155),
            ]
        ],
    )
    trousers = [pants]
    for side in ["L", "R"]:
        hip = rig.data.bones["thigh." + side].head_local
        knee = rig.data.bones["shin." + side].head_local
        ankle = rig.data.bones["foot." + side].head_local
        rows = []
        for z, r in [
            (-0.15, 0.128),
            (-0.24, 0.13),
            (-0.34, 0.122),
            (-0.42, 0.115),
            (-0.52, 0.111),
            (-0.62, 0.106),
            (-0.73, 0.103),
        ]:
            t = max(0, min(1, (hip.z - z) / (hip.z - ankle.z)))
            center = hip.lerp(ankle, t)
            center.z = z
            rows.append((center, r, r * 1.06))
        trousers.append(loft("trouser leg", rows, 48))

    def union(parts, name):
        bpy.ops.object.select_all(action="DESELECT")
        for o in parts:
            o.select_set(True)
        o = parts[0]
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.join()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(o.data)
        bm.free()
        o.data.remesh_voxel_size = 0.006
        bpy.ops.object.voxel_remesh()
        m = o.modifiers.new("soft seams", "SMOOTH")
        m.factor = 0.6
        m.iterations = 4
        bpy.ops.object.modifier_apply(modifier=m.name)
        o.name = name
        for f in o.data.polygons:
            f.use_smooth = True
        return o

    coat = union(parts, "authored parka")
    pants = union(trousers, "authored trousers")
    N = 64
    vv = []
    ff = []
    for rx, ry, top in [
        (0.105, 0.085, False),
        (0.155, 0.13, False),
        (0.155, 0.13, True),
        (0.105, 0.085, True),
    ]:
        for i in range(N):
            t = i * math.tau / N
            z = 0.415 if not top else 0.425 + 0.11 * (math.sin(t) + 1) / 2
            vv.append((-0.006 + rx * math.cos(t), 0.025 + ry * math.sin(t), z))
    for k in range(4):
        for i in range(N):
            ff.append(
                (
                    k * N + i,
                    k * N + (i + 1) % N,
                    ((k + 1) % 4) * N + (i + 1) % N,
                    ((k + 1) % 4) * N + i,
                )
            )
    me = bpy.data.meshes.new("folded collar")
    me.from_pydata(vv, [], ff)
    me.update()
    collar = bpy.data.objects.new("folded collar", me)
    bpy.context.scene.collection.objects.link(collar)
    bpy.ops.object.select_all(action="DESELECT")
    coat.select_set(True)
    collar.select_set(True)
    bpy.context.view_layer.objects.active = coat
    bpy.ops.object.join()
    for f in coat.data.polygons:
        f.use_smooth = True

    # Sewn baffles have real depth, rather than colour bands on a smooth tube.
    for v in coat.data.vertices:
        x, y, z = v.co
        ax = abs(x)
        if z > 0.40 and ax < 0.20:
            continue
        arm = smooth((ax - 0.23) / 0.18)
        bodywave = 0.022 * math.cos(math.tau * (z + 0.11) / 0.15)
        v.co.x *= 1 + bodywave * (1 - arm)
        v.co.y = -0.005 + (y + 0.005) * (1 + bodywave * (1 - arm))
        if arm:
            side = "L" if x > 0 else "R"
            start = rig.data.bones["upper_arm." + side].head_local
            end = rig.data.bones["hand." + side].head_local
            t = max(0, min(1, (ax - abs(start.x)) / (abs(end.x) - abs(start.x))))
            center = start.lerp(end, t)
            wave = 0.055 * math.cos(math.tau * (ax - 0.43) / 0.15) * arm
            v.co.y = center.y + (v.co.y - center.y) * (1 + wave)
            v.co.z = center.z + (v.co.z - center.z) * (1 + wave)
    for o in [coat, pants]:
        for g in body.vertex_groups:
            o.vertex_groups.new(name=g.name)
        weights = np.zeros((len(o.data.vertices), len(o.vertex_groups)))
        names = {g.name: g.index for g in o.vertex_groups}
        for v in o.data.vertices:
            x, y, z = v.co
            ax = abs(x)
            side = "L" if x > 0 else "R"
            row = {}
            if o == pants:
                leg = smooth((-0.10 - z) / 0.16)
                knee = smooth((-0.35 - z) / 0.14)
                left = smooth((x + 0.04) / 0.08)
                row = {
                    "hips": 1 - leg,
                    "thigh.L": leg * (1 - knee) * left,
                    "thigh.R": leg * (1 - knee) * (1 - left),
                    "shin.L": leg * knee * left,
                    "shin.R": leg * knee * (1 - left),
                }
            else:
                arm = smooth((ax - 0.23) / 0.20)
                elbow = smooth((ax - 0.54) / 0.15)
                spine = smooth((z + 0.12) / 0.20)
                chest = smooth((z - 0.08) / 0.20)
                row = {
                    "hips": (1 - spine) * (1 - arm),
                    "spine": spine * (1 - chest) * (1 - arm),
                    "chest": spine * chest * (1 - arm),
                    "upper_arm." + side: arm * (1 - elbow),
                    "forearm." + side: arm * elbow,
                }
            for name, w in row.items():
                weights[v.index, names[name]] = w
        edges = np.array([e.vertices[:] for e in o.data.edges])
        degree = np.maximum(1, np.bincount(edges.reshape(-1), minlength=len(weights)))[
            :, None
        ]
        for _ in range(10):
            sums = np.zeros_like(weights)
            np.add.at(sums, edges[:, 0], weights[edges[:, 1]])
            np.add.at(sums, edges[:, 1], weights[edges[:, 0]])
            weights = 0.5 * weights + 0.5 * sums / degree
        weights[weights < 1e-5] = 0
        weights /= weights.sum(1)[:, None]
        for i, row in enumerate(weights):
            for gi, w in enumerate(row):
                if w:
                    o.vertex_groups[gi].add([i], float(w), "REPLACE")
        o.parent = rig
        o.matrix_world = body.matrix_world.copy()
        mod = o.modifiers.new("rig", "ARMATURE")
        mod.object = rig
        mod.use_deform_preserve_volume = True
        m = mat(o.name, (0.16, 0.095, 0.042))
        o.data.materials.append(m)
        if o == coat:
            colors = o.data.color_attributes.new("parka panels", "FLOAT_COLOR", "POINT")
            for v, col in zip(o.data.vertices, colors.data):
                x, y, z = v.co
                rgb = (0.25, 0.16, 0.075)
                if (
                    (ax := abs(x)) < 0.34
                    and z > 0.22
                    or ax >= 0.34
                    and (ax < 0.49 or ax > 0.83)
                ):
                    rgb = (0.024, 0.042, 0.075)
                if abs(x) < 0.015 and y < -0.12:
                    rgb = (0.035, 0.030, 0.025)
                if (
                    y < -0.12
                    and 0.13 < abs(x) < 0.25
                    and -0.16 < z < -0.01
                    and (
                        abs(z + 0.14) < 0.006
                        or abs(z + 0.025) < 0.006
                        or abs(abs(x) - 0.145) < 0.006
                        or abs(abs(x) - 0.23) < 0.006
                    )
                ):
                    rgb = (0.13, 0.08, 0.035)
                # Subtle stitched horizontal quilting, carried with the cloth.
                seam = (
                    min(abs(z - k) for k in [-0.185, -0.035, 0.115, 0.265])
                    if abs(x) < 0.34
                    else min(abs(abs(x) - k) for k in [0.505, 0.655, 0.805])
                )
                shade = 0.75 if seam < 0.006 else 1
                col.color = (*[q * shade for q in rgb], 1)
            node = m.node_tree.nodes.new("ShaderNodeVertexColor")
            node.layer_name = "parka panels"
            m.node_tree.links.new(
                node.outputs["Color"],
                m.node_tree.nodes["Principled BSDF"].inputs["Base Color"],
            )
    # Closed winter boots replace the source ankles' torn trouser remnants.
    boots = []
    for side in ["L", "R"]:
        x = rig.data.bones["foot." + side].head_local.x
        boot = loft(
            "winter boot " + side,
            [
                ((x, cy, z), rx, ry)
                for z, cy, rx, ry in [
                    (-0.8218, 0.025, 0.092, 0.12),
                    (-0.805, 0.025, 0.108, 0.135),
                    (-0.77, 0.025, 0.112, 0.137),
                    (-0.735, 0.05, 0.104, 0.115),
                    (-0.69, 0.08, 0.101, 0.105),
                ]
            ],
        )
        boot.data.materials.append(mat("warm grey boot", (0.50, 0.53, 0.54)))
        boot.data.materials.append(mat("dark rubber sole", (0.045, 0.042, 0.036)))
        for f in boot.data.polygons:
            if f.center.z < -0.805:
                f.material_index = 1
        for name in ["foot." + side, "shin." + side]:
            boot.vertex_groups.new(name=name)
        for v in boot.data.vertices:
            shin = smooth((v.co.z + 0.75) / 0.06)
            for name, w in [("foot." + side, 1 - shin), ("shin." + side, shin)]:
                if w:
                    boot.vertex_groups[name].add([v.index], w, "REPLACE")
        for f in boot.data.polygons:
            f.use_smooth = True
        boot.parent = rig
        mod = boot.modifiers.new("rig", "ARMATURE")
        mod.object = rig
        boots.append(boot)
    # Eliminate the old hands' remote leg/torso influences while retaining their mesh.
    for v in body.data.vertices:
        if abs(v.co.x) < 0.88:
            continue
        side = "L" if v.co.x > 0 else "R"
        ax = abs(v.co.x)
        hand = smooth((ax - 0.89) / 0.055)
        fingers = smooth((ax - 0.95) / 0.04)
        for gi in [g.group for g in v.groups]:
            body.vertex_groups[gi].remove([v.index])
        for name, w in [
            ("forearm." + side, 1 - hand),
            ("hand." + side, hand * (1 - fingers)),
            ("fingers." + side, hand * fingers),
        ]:
            if w:
                body.vertex_groups[name].add([v.index], w, "REPLACE")
    # Trim the proximal source cuff at x=0.90: the older 0.89 boundary
    # left a skin-coloured lobe outside the parka during wrist rotation.
    # Distal hand/finger vertices beyond 0.90 stay in place.
    bm = bmesh.new()
    bm.from_mesh(body.data)
    for co, no in [((0.90, 0, 0), (1, 0, 0)), ((-0.90, 0, 0), (-1, 0, 0))]:
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            dist=1e-7,
            plane_co=co,
            plane_no=no,
        )
    gone = [f for f in bm.faces if abs(f.calc_center_median().x) < 0.90]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    body.data.materials.append(skin)
    mi = len(body.data.materials) - 1
    filled = bmesh.ops.holes_fill(
        bm, edges=[e for e in bm.edges if e.is_boundary], sides=0
    )
    for f in filled.get("faces", []):
        f.material_index = mi
        f.smooth = True
    bm.to_mesh(body.data)
    bm.free()
    bpy.ops.object.select_all(action="DESELECT")
    for o in [body, coat, pants, neck, *boots]:
        o.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()

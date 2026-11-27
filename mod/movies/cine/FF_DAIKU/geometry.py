"""Simple authored solids and spline lofts for the tower office."""

import bpy, bmesh, math
from mathutils import Vector


def mat(name, color, rough=0.7, metal=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def mesh(name, verts, faces, m):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(m)
    for p in me.polygons:
        p.use_smooth = True
    return ob


def ellipsoid(name, loc, radius, m):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=1)
    for v in bm.verts:
        v.co = Vector(loc) + Vector([v.co[i] * radius[i] for i in range(3)])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(m)
    for p in me.polygons:
        p.use_smooth = True
    return o


def tube(name, centers, radii, m, N=32):
    centers = [Vector(p) for p in centers]
    radii = [Vector((r, r) if isinstance(r, (int, float)) else r) for r in radii]
    if len(centers) > 2:

        def cat(a, b, c, d, t):
            return 0.5 * (
                (2 * b)
                + (-a + c) * t
                + (2 * a - 5 * b + 4 * c - d) * t * t
                + (-a + 3 * b - 3 * c + d) * t * t * t
            )

        cc = []
        rr = []
        for j in range(len(centers) - 1):
            for k in range(8):
                t = k / 8
                ids = [max(0, j - 1), j, j + 1, min(len(centers) - 1, j + 2)]
                cc.append(cat(*[centers[i] for i in ids], t))
                rr.append(cat(*[radii[i] for i in ids], t))
        centers = cc + [centers[-1]]
        radii = rr + [radii[-1]]
    verts = []
    faces = []
    for j, p in enumerate(centers):
        tangent = Vector(centers[min(len(centers) - 1, j + 1)]) - Vector(
            centers[max(0, j - 1)]
        )
        axis = tangent.normalized()
        right = Vector((0, 1, 0) if abs(axis.x) > 0.9 else (1, 0, 0))
        right = (right - axis * right.dot(axis)).normalized()
        up = axis.cross(right)
        r = radii[j]
        r = (r, r) if isinstance(r, (float, int)) else r
        for i in range(N):
            a = math.tau * i / N
            verts.append(
                tuple(
                    Vector(p) + right * (r[0] * math.cos(a)) + up * (r[1] * math.sin(a))
                )
            )
    for j in range(len(centers) - 1):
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
        [
            tuple(reversed(range(N))),
            tuple(range((len(centers) - 1) * N, len(centers) * N)),
        ]
    )
    return mesh(name, verts, faces, m)


def cube(name, pos, size, m, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(m)
    if bevel:
        b = o.modifiers.new("edge highlight", "BEVEL")
        b.width = bevel
        b.segments = 3
        o.modifiers.new("weighted corner normals", "WEIGHTED_NORMAL")
    return o


def emission(name, color, strength):
    m = mat(name, color)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Emission Color"].default_value = (*color, 1)
    b.inputs["Emission Strength"].default_value = strength
    return m

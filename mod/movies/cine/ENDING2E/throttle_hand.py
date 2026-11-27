"""Frank's right sleeve and closed hand on the Highwind's emergency crossbar."""

import bmesh
import bpy
from mathutils import Vector


def fit(c, actor):
    from performance import study_path
    from rescue_grip import make

    with study_path():
        import reaching_hand

        body = next(o for o in actor.meshes if o not in actor.heads.values())
        wrist = actor.skel.rest["hand.R"].to_translation()
        elbow = actor.skel.rest["forearm.R"].to_translation()
        normal = (wrist - elbow).normalized()
        plane = wrist - normal * (0.018 / actor.scale)
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            plane_co=plane,
            plane_no=normal,
            dist=1e-6,
            clear_outer=True,
        )
        weights = bm.verts.layers.deform.verify()
        group = body.vertex_groups["forearm.R"].index
        boundary = [v for v in bm.verts if abs((v.co - plane).dot(normal)) < 2e-6]
        if len(boundary) < 8:
            raise ValueError("The right cuff has no sleeve boundary")
        for v in boundary:
            v[weights].clear()
            v[weights][group] = 1.0
        bm.verts.index_update()
        edge_ids = [
            (e.verts[0].index, e.verts[1].index)
            for e in bm.edges
            if e.is_boundary
            and all(abs((v.co - plane).dot(normal)) < 2e-6 for v in e.verts)
        ]
        bm.to_mesh(body.data)
        bm.free()
        actor.override(
            "body",
            "Scene-local sleeve opening at Frank's right wrist for the emergency throttle.",
        )
        palm = make(c)
        palm.name = "Frank's curled throttle hand"
        # Mirror the sculpt's thumb for a right hand, preserving normals.
        bm = bmesh.new()
        bm.from_mesh(palm.data)
        for v in bm.verts:
            v.co.x = -v.co.x
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(palm.data)
        bm.free()
        palm.data.materials[0] = c.principled(
            "Frank's knuckles", (0.45, 0.255, 0.17), roughness=0.70
        )
        for f in range(c.first, c.last + 1):
            wrist = actor.where(f, "hand.R")
            forward = Vector((0.16, -0.24, 0.90)).normalized()
            # On the overhead insert the wrist passes under the near edge and
            # the curled fingers hook away from camera, around the far edge.
            reaching_hand.key(palm, f, wrist, wrist + forward, (0, -1, 0))
        sleeve(c, actor, body, edge_ids)


def sleeve(c, actor, body, edges):
    # Frank's textured body has split UV islands. Bridge the actual cut edge
    # on each island to the wrist, so duplicated UV vertices follow together.
    vertex_ids = sorted({v for e in edges for v in e})
    if len(vertex_ids) < 8:
        raise ValueError("No rendered wrist ring")
    remap = {v: i for i, v in enumerate(vertex_ids)}
    n = len(vertex_ids)
    faces = [(remap[a], remap[b], n + remap[b], n + remap[a]) for a, b in edges]
    actor.bake(range(c.first, c.last + 1))
    mesh = bpy.data.meshes.new("Frank's sweater cuff")
    obj = bpy.data.objects.new(mesh.name, mesh)
    c.scene.collection.objects.link(obj)
    mesh.materials.append(
        c.principled("Wine sweater ribbing", (0.145, 0.033, 0.025), roughness=0.87)
    )
    for f in range(c.first, c.last + 1):
        c.scene.frame_set(f)
        ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        wrist = actor.where(f, "hand.R")
        axis = (wrist - actor.where(f, "forearm.R")).normalized()
        outer = [ev.matrix_world @ ev.data.vertices[v].co for v in vertex_ids]
        inner = []
        for point in outer:
            radial = point - wrist
            radial -= axis * radial.dot(axis)
            inner.append(wrist + axis * 0.011 + radial.normalized() * 0.025)
        if f == c.first:
            mesh.from_pydata(outer + inner, [], faces)
            mesh.update()
            obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name=f"Cuff {f}")
        for v, point in zip(key.data, outer + inner):
            v.co = point
        for tick, value in [(f - 1, 0), (f, 1), (f + 1, 0)]:
            key.value = value
            key.keyframe_insert("value", frame=tick)
    c.notes["throttle_cuff"] = {"vertices": n, "frames": [c.first, c.last]}

"""Reconstruct Elaine's original curls from the uncut head, keeping facial features.

Connected dark surfaces rooted at the crown identify hair; disconnected eyes,
brows and lips keep their source geometry/UVs. The hair shell closes classifier
holes and curls its lower edge inward. Coordinates fit Elaine's two-unit mesh.
"""
import bpy
import bmesh
import numpy as np
import math

def finish(heads, spec):
    for head in heads:
        rig = next((m.object for m in head.modifiers if m.type == 'ARMATURE'))
        bm = bmesh.new()
        bm.from_mesh(head.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-05)
        bm.to_mesh(head.data)
        bm.free()
        me = head.data
        n = len(me.polygons)
        centers = np.array([p.center[:] for p in me.polygons])
        uv = me.uv_layers.active.data
        img = next((n.image for n in me.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.image))
        (w, h) = img.size
        a = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)
        rgb = np.zeros((n, 3))
        for p in me.polygons:
            q = np.mean([uv[i].uv[:] for i in p.loop_indices], axis=0)
            rgb[p.index] = a[min(h - 1, max(0, int(q[1] * h))), min(w - 1, max(0, int(q[0] * w))), :3]
        (x, y, z) = centers.T
        color = (rgb[:, 0] < 0.52) & (rgb[:, 1] < 0.31) & (rgb[:, 2] < 0.28) & ((rgb[:, 0] > rgb[:, 1] * 1.15) | (z > 0.67))
        # Remove the crop’s jacket inside the lower hair curtain.
        outer = (x / 0.205) ** 2 + ((y + 0.1) / 0.145) ** 2 > 1
        neckline = (abs(x) < np.clip(0.14 + 0.5 * (0.6 - z), 0.14, 0.28)) & (y < 0.13) & (z < 0.6)
        angle = np.arctan2(y + 0.02, x)
        end = 0.33 + 0.025 * np.sin(9 * angle) + 0.012 * np.cos(13 * angle)
        hairmask = color & ((z > 0.61) | outer) & (z > end) & ~neckline
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        pending = {f for f in bm.faces if hairmask[f.index]}
        components = []
        chosen = set()
        # Crown-connected components are hair; eyebrows and eyes stay separate.
        while pending:
            f = pending.pop()
            todo = [f]
            component = {f}
            while todo:
                f = todo.pop()
                adj = {n for e in f.edges for n in e.link_faces if n in pending}
                pending -= adj
                component |= adj
                todo.extend(adj)
            ids = [f.index for f in component]
            c = centers[ids]
            lo = c.min(0)
            hi = c.max(0)
            select = hi[2] > 0.89 and len(ids) > 100 or (len(ids) > 1000 and (lo[0] > 0.17 or hi[0] < -0.17 or lo[1] > 0.02))
            components.append({'faces': len(ids), 'lo': lo.tolist(), 'hi': hi.tolist(), 'selected': bool(select)})
            if select:
                chosen.update(ids)
        hairmask = np.array([i in chosen for i in range(n)])
        bm.free()
        print('Elaine hair components', sorted(components, key=lambda c: -c['faces'])[:8], flush=True)
        keepface = (z > 0.67) | (abs(x) < 0.16) & (y < -0.08) & (z > 0.61) | (abs(x) < 0.14) & (y < -0.08) & (z > 0.55) | (abs(x) < 0.22) & (abs(x) > 0.14) & (y < -0.1) & (z > 0.58)
        # The head crop also contains pale collar scraps beside the jaw.
        clothing = (z < 0.65) & (abs(x) > 0.12) & ((rgb[:, 0] < 1.12 * rgb[:, 1]) | (rgb[:, 1] < 1.08 * rgb[:, 2]))
        keepface &= ~clothing
        hair = head.copy()
        hair.data = head.data.copy()
        bpy.context.scene.collection.objects.link(hair)
        hair.name = 'hair union'
        for (ob, delete) in [(head, hairmask | ~keepface), (hair, ~hairmask)]:
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if delete[f.index]], context='FACES')
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-05)
            bm.to_mesh(ob.data)
            bm.free()
        bpy.ops.object.select_all(action='DESELECT')
        hair.select_set(True)
        bpy.context.view_layer.objects.active = hair
        for mod in list(hair.modifiers):
            hair.modifiers.remove(mod)
        mod = hair.modifiers.new('scalp shell', 'SOLIDIFY')
        mod.thickness = 0.007
        mod.offset = 0
        bpy.ops.object.modifier_apply(modifier=mod.name)
        hair.data.remesh_voxel_size = 0.003
        bpy.ops.object.voxel_remesh()
        mod = hair.modifiers.new('soft curls', 'SMOOTH')
        mod.factor = 0.45
        mod.iterations = 3
        bpy.ops.object.modifier_apply(modifier=mod.name)
        # Round the lower edge inward instead of retaining the flat crop.
        for v in hair.data.vertices:
            (x, y, z) = v.co
            angle = math.atan2(y + 0.02, x)
            end = 0.33 + 0.025 * math.sin(9 * angle) + 0.012 * math.cos(13 * angle)
            t = max(0, min(1, (0.45 - z) / max(0.45 - end, 0.01)))
            bend = 0.26 * t * t
            v.co.x = x * (1 - bend)
            v.co.y = -0.02 + (y + 0.02) * (1 - bend)
        mat = bpy.data.materials.new('continuous original curls')
        mat.use_nodes = True
        bs = mat.node_tree.nodes['Principled BSDF']
        orig = head.data.materials[0].node_tree.nodes['Principled BSDF']
        for socket in orig.inputs:
            if hasattr(socket, 'default_value') and socket.name in bs.inputs:
                bs.inputs[socket.name].default_value = socket.default_value
        srgb = (0.270588, 0.14902, 0.12549)
        bs.inputs['Base Color'].default_value = (*(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in srgb), 1)
        hair.data.materials.clear()
        hair.data.materials.append(mat)
        for p in hair.data.polygons:
            p.material_index = 0
            p.use_smooth = True
        for p in head.data.polygons:
            p.use_smooth = True
        hair.vertex_groups.clear()
        g = hair.vertex_groups.new(name='head')
        g.add(list(range(len(hair.data.vertices))), 1, 'REPLACE')
        mod = hair.modifiers.new('rig', 'ARMATURE')
        mod.object = rig
        head.select_set(True)
        bpy.context.view_layer.objects.active = head
        bpy.ops.object.join()

"""Rebuild Susan's torn lower hair in her two-unit rest space.

The face and upper hair keep their original geometry, UVs and material. New
strips follow the cut's outline and tangent, curl inward at the ends, and use
bilinear samples of the original texture. The skin neck opening is capped
inside the high collar instead of being extruded with the hair.
"""
import bpy, bmesh, numpy as np, math

def finish(heads, spec):
    for obj in heads:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        z = spec.get('top', 0.6)
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-07, plane_co=(0, 0, z), plane_no=(0, 0, 1), clear_inner=True)
        bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if abs(v.co.z - z) < 1e-06], dist=1e-05)
        bm.verts.index_update()
        bm.edges.index_update()
        edges = [e for e in bm.edges if e.is_boundary and all((abs(v.co.z - z) < 1e-05 for v in e.verts))]
        print(obj.name, 'loft', len(edges), flush=True)
        uv = bm.loops.layers.uv.active
        colors = bm.loops.layers.float_color.new('lower_hair')
        pixels = {}
        for i, slot in enumerate(obj.material_slots):
            img = next((n.image for n in slot.material.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)
            if img:
                w, h = img.size
                a = np.empty(w * h * 4, np.float32)
                img.pixels.foreach_get(a)
                pixels[i] = (a.reshape(h, w, 4), w, h)
        tint = {}
        weights = bm.verts.layers.deform.active
        source = sorted({v for e in edges for v in e.verts}, key=lambda v: v.index)
        for v in source:
            samples = []
            for l in v.link_loops:
                if l.face.material_index not in pixels or l.face.calc_area() < 1e-12:
                    continue
                a, w, h = pixels[l.face.material_index]
                u, t = l[uv].uv
                px = u * w - 0.5
                py = t * h - 0.5
                ix = math.floor(px)
                iy = math.floor(py)
                fx = px - ix
                fy = py - iy
                color = np.zeros(3)
                for dx, dy, weight in [(0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)]:
                    rgb = a[min(h - 1, max(0, iy + dy)), min(w - 1, max(0, ix + dx)), :3]
                    color += weight * np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                samples.append(color)
            if not samples:
                raise ValueError(f'authored_hair_ends: untextured boundary on {obj.name}')
            tint[v] = np.mean(samples, axis=0)
        mat = bpy.data.materials.new('sculpted hair ends')
        mat.use_nodes = True
        bs = mat.node_tree.nodes['Principled BSDF']
        original = obj.data.materials[0].node_tree.nodes['Principled BSDF']
        for socket in original.inputs:
            if hasattr(socket, 'default_value') and socket.name in bs.inputs:
                bs.inputs[socket.name].default_value = socket.default_value
        vc = mat.node_tree.nodes.new('ShaderNodeVertexColor')
        vc.layer_name = 'lower_hair'
        mat.node_tree.links.new(vc.outputs['Color'], bs.inputs['Base Color'])
        obj.data.materials.append(mat)
        mi = len(obj.data.materials) - 1
        neck_edges = []
        hair_edges = []
        remaining = set(edges)
        while remaining:
            pending = [remaining.pop()]
            component = set(pending)
            while pending:
                for v in pending.pop().verts:
                    adjacent = set(v.link_edges) & remaining
                    remaining -= adjacent
                    component |= adjacent
                    pending.extend(adjacent)
            vv = {v for e in component for v in e.verts}
            neck_loop = max((abs(v.co.x) for v in vv)) < 0.09 and max((v.co.y for v in vv)) < 0.025
            print('loop', obj.name, len(vv), 'neck', neck_loop, flush=True)
            (neck_edges if neck_loop else hair_edges).extend(component)
        edges = sorted(hair_edges, key=lambda e: e.index)
        neck_edges.sort(key=lambda e: e.index)
        source = sorted({v for e in edges for v in e.verts}, key=lambda v: v.index)
        bm.normal_update()
        slopes = {}
        for v in source:
            n = np.array(v.normal[:])
            d = n[:2] * n[2] / max(float(n[:2] @ n[:2]), 0.01)
            d *= min(1, 0.6 / max(float(np.linalg.norm(d)), 1e-08))
            slopes[v] = d
        adjacency = {v: [] for v in source}
        for e in edges:
            a, b = e.verts
            adjacency[a].append(b)
            adjacency[b].append(a)
        for _ in range(60):
            slopes = {v: 0.5 * slopes[v] + 0.5 * np.mean([slopes[n] for n in adjacency[v]], axis=0) for v in source}
        oriented = [(e.link_loops[0].vert, e.link_loops[0].link_loop_next.vert) for e in edges]
        previous = {v: v for v in source}
        newfaces = bmesh.ops.holes_fill(bm, edges=neck_edges, sides=0)['faces']
        for t in (0.12, 0.25, 0.45, 0.65, 0.82, 0.94, 1):
            current = {}
            for v in source:
                x, y, _ = v.co
                back = max(0, min(1, (y + 0.01) / 0.12))
                end = 0.48 - 0.04 * back + 0.006 * math.cos(x * 65)
                neck = max(0, min(1, (0.085 - abs(x)) / 0.02)) * max(0, min(1, (-0.035 - y) / 0.03))
                end = end * (1 - neck) + 0.53 * neck
                xy = np.array([x, y])
                xy = xy + slopes[v] * (z - end) * t * (1 - t) ** 2 - xy * 0.1 * (3 * t * t - 2 * t * t * t)
                p = (*xy, z + (end - z) * t)
                nv = bm.verts.new(p)
                tint[nv] = tint[v]
                current[v] = nv
                for g, w in v[weights].items():
                    nv[weights][g] = w
            for a, b in oriented:
                newfaces.append(bm.faces.new([previous[b], previous[a], current[a], current[b]]))
            previous = current
        bottom = {e for v in previous.values() for e in v.link_edges if e.is_boundary}
        bm.verts.index_update()
        newfaces += bmesh.ops.holes_fill(bm, edges=sorted(bottom, key=lambda e: tuple(sorted((v.index for v in e.verts)))), sides=0)['faces']
        for f in newfaces:
            f.material_index = mi
            f.smooth = True
            for l in f.loops:
                l[colors] = (*tint[l.vert], 1)
        bm.to_mesh(obj.data)
        bm.free()

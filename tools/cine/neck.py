"""Rebuild Jerry's throat and shirt opening in the two-unit cast rest space.

The generated head's shirt fragments and the body's leftover chin are removed.
An ordered, closed throat loft runs from the unchanged jaw down inside the shirt.
Analytic head/neck/chest weights keep its surface smooth as the head turns; the
collar overlaps that throat with the same weights at its inner edge. The face,
hair, skeleton, hands and lower clothing are preserved. Opt in only for Jerry's
current recipe; these dimensions describe that source model.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector

def boundary_loops(bm):
    edges = {e for e in bm.edges if e.is_boundary}
    loops = []
    while edges:
        first = min(edges, key=lambda e: e.index)
        a = first.verts[0]
        verts = [a]
        e = first
        while True:
            edges.remove(e)
            b = e.other_vert(a)
            if b is verts[0]:
                break
            verts.append(b)
            n = [x for x in b.link_edges if x in edges]
            if len(n) != 1:
                raise ValueError('branched rim')
            a, e = (b, n[0])
        loops.append(verts)
    return loops

def prepare(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-05)
    bm.verts.index_update()
    bm.edges.index_update()
    return bm

def ccw(vv):
    if sum((a.co.x * b.co.y - b.co.x * a.co.y for a, b in zip(vv, vv[1:] + vv[:1]))) < 0:
        vv = list(reversed(vv))
    i = min(range(len(vv)), key=lambda i: math.atan2(vv[i].co.y + 0.03, vv[i].co.x + 0.00265))
    return vv[i:] + vv[:i]

def weights(obj, bm, v):
    z = v.co.z
    h = max(0, min(1, (z - 0.2) / 0.15))
    h = h * h * (3 - 2 * h)
    n = max(0, min(1, (z - 0.1) / 0.1))
    n = n * n * (3 - 2 * n)
    dw = bm.verts.layers.deform.verify()
    for name, w in [('head', h), ('neck', (1 - h) * n), ('chest', (1 - h) * (1 - n))]:
        g = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        v[dw][g.index] = w

def material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = 0.8
    return m

def radii(z):
    t = max(0, min(1, (z - 0.12) / 0.14))
    t = t * t * (3 - 2 * t)
    return (0.052 + 0.023 * t, 0.06 + 0.025 * t)

def finish(body, heads):
    common_skin = None
    for head in heads:
        bm = prepare(head)
        plane = Vector((0, -0.18, 1))
        z = 0.375
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-07, plane_co=(0, 0, z), plane_no=plane)
        lower = {f for f in bm.faces if plane.dot(f.calc_center_median() - Vector((0, 0, z))) < -1e-07}
        gone = []
        while lower:
            first = lower.pop()
            todo = [first]
            comp = {first}
            while todo:
                f = todo.pop()
                for e in f.edges:
                    nxt = set(e.link_faces) & lower
                    lower -= nxt
                    comp |= nxt
                    todo.extend(nxt)
            if min((v.co.y for f in comp for v in f.verts)) < 0:
                gone.extend(comp)
        bmesh.ops.delete(bm, geom=gone, context='FACES')
        bm.edges.index_update()
        rims = boundary_loops(bm)
        assert len(rims) == 1
        top = ccw(rims[0])
        uv = bm.loops.layers.uv.active
        im = next((n.image for n in head.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.image))
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        samples = []
        for v in top:
            for l in v.link_loops:
                u, t = l[uv].uv
                rgb = px[min(h - 1, max(0, int(t * h))), min(w - 1, max(0, int(u * w))), :3]
                samples.append(np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4))
        if common_skin is None:
            common_skin = np.median(samples, axis=0)
        head.data.materials.append(material('authored throat', common_skin))
        mi = len(head.data.materials) - 1
        lengths = [0.0]
        for a, b in zip(top, top[1:] + top[:1]):
            lengths.append(lengths[-1] + (a.co - b.co).length)
        uu = np.array(lengths) / lengths[-1]
        N = 128
        sampled = []
        for k in range(N):
            t = k / N
            i = min(len(top) - 1, int(np.searchsorted(uu, t, side='right') - 1))
            v = (t - uu[i]) / (uu[i + 1] - uu[i])
            sampled.append(top[i].co.lerp(top[(i + 1) % len(top)].co, v))
        rings = []
        for t in [0.025, 0.12, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]:
            ring = []
            for k, p in enumerate(sampled):
                theta = -math.pi + 2 * math.pi * k / N
                z = p.z * (1 - t) + 0.12 * t
                rx, ry = radii(z)
                a = min(1, t * 3)
                a = a * a * (3 - 2 * a)
                target = Vector((-0.00265 + rx * math.cos(theta), -0.03 + ry * math.sin(theta), z))
                point = p.lerp(target, a)
                point.z = z
                v = bm.verts.new(point)
                weights(head, bm, v)
                ring.append(v)
            rings.append(ring)
        first = rings[0]
        i = j = 0
        while i < len(top) or j < N:
            if i < len(top) and (j == N or uu[i + 1] <= (j + 1) / N):
                f = bm.faces.new([top[i % len(top)], first[j % N], top[(i + 1) % len(top)]])
                i += 1
            else:
                f = bm.faces.new([top[i % len(top)], first[j % N], first[(j + 1) % N]])
                j += 1
            f.material_index = mi
            f.smooth = True
        for a, b in zip(rings, rings[1:]):
            for i in range(N):
                j = (i + 1) % N
                f = bm.faces.new([a[i], b[i], b[j], a[j]])
                f.material_index = mi
                f.smooth = True
        f = bm.faces.new(list(reversed(rings[-1])))
        f.material_index = mi
        bm.normal_update()
        bm.to_mesh(head.data)
        bm.free()
    bb = prepare(body)
    for point, normal in [((-0.00265, 0, 0.14), (-2, 0, 1)), ((-0.00265, 0, 0.14), (2, 0, 1)), ((0, -0.035, 0), (0, 1, 0))]:
        bmesh.ops.bisect_plane(bb, geom=list(bb.verts) + list(bb.edges) + list(bb.faces), dist=1e-07, plane_co=point, plane_no=normal)
    gone = [f for f in bb.faces if (c := f.calc_center_median()).z > 0.14 + 2 * abs(c.x + 0.00265) and c.y < -0.035]
    bmesh.ops.delete(bb, geom=gone, context='FACES')
    bmesh.ops.remove_doubles(bb, verts=[v for v in bb.verts if v.is_boundary], dist=1e-05)
    bmesh.ops.dissolve_degenerate(bb, edges=list(bb.edges), dist=1e-06)
    bb.edges.index_update()
    loops = boundary_loops(bb)
    loops.sort(key=len, reverse=True)
    for small in loops[1:]:
        assert len(small) < 24 and max((max((v.co[i] for v in small)) - min((v.co[i] for v in small)) for i in range(3))) < 0.015
        edges = [bb.edges.get((a, b)) for a, b in zip(small, small[1:] + small[:1])]
        bmesh.ops.holes_fill(bb, edges=edges, sides=0)
    outer = loops[0]
    body.data.materials.append(material('blue shirt collar', [0.09, 0.17, 0.27]))
    mi = len(body.data.materials) - 1
    inside = {}
    for v in outer:
        z = v.co.z
        rx, ry = radii(z)
        theta = math.atan2((v.co.y + 0.03) / ry, (v.co.x + 0.00265) / rx)
        p = Vector((-0.00265 + (rx + 0.001) * math.cos(theta), -0.03 + (ry + 0.001) * math.sin(theta), z + 0.002))
        nv = bb.verts.new(p)
        weights(body, bb, nv)
        inside[v] = nv
    for a, b in zip(outer, outer[1:] + outer[:1]):
        src = bb.edges.get((a, b)).link_loops[0]
        aa = src.vert
        bv = src.link_loop_next.vert
        f = bb.faces.new([bv, aa, inside[aa], inside[bv]])
        f.material_index = mi
        f.smooth = True
    bb.to_mesh(body.data)
    bb.free()
    attr = body.data.color_attributes.new(name='shirt collar', type='FLOAT_COLOR', domain='CORNER')

    def smooth(t):
        t = max(0, min(1, t))
        return t * t * (3 - 2 * t)
    for l in body.data.loops:
        p = body.data.vertices[l.vertex_index].co
        d = abs(p.x + 0.00265) - max(0, (p.z - 0.14) * 0.5)
        mask = smooth((0.035 - d) / 0.012) * smooth((p.z - 0.15) / 0.03) * smooth((-p.y - 0.035) / 0.035)
        attr.data[l.index].color = (0.09, 0.17, 0.27, mask)
    for mat in body.data.materials:
        nt = mat.node_tree
        bs = nt.nodes.get('Principled BSDF')
        old = bs.inputs['Base Color']
        source = old.links[0].from_socket if old.is_linked else None
        vc = nt.nodes.new('ShaderNodeVertexColor')
        vc.layer_name = 'shirt collar'
        mix = nt.nodes.new('ShaderNodeMixRGB')
        mix.blend_type = 'MIX'
        if source:
            nt.links.new(source, mix.inputs[1])
        else:
            mix.inputs[1].default_value = old.default_value
        nt.links.new(vc.outputs['Alpha'], mix.inputs[0])
        nt.links.new(vc.outputs['Color'], mix.inputs[2])
        nt.links.new(mix.outputs[0], old)

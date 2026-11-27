"""Authored, deforming wardrobe surfaces for cast meshes with damaged clothing.

The opt-in sweater replaces the torso and sleeves, preserving the original wrists,
hands, trousers, shoes and their weights. A closed high collar overlaps the head;
the original head geometry and expressions are kept intact.
The garment is welded before skinning, and weight diffusion avoids shoulder ridges.
"""
import bpy
import bmesh
import math
import numpy as np
from mathutils import Vector, kdtree

def sweater(body, rig, spec):
    """Susan's two-unit rest-space garment; enabled only by her cast recipe."""
    scene = bpy.context.scene
    kd = kdtree.KDTree(len(body.data.vertices))
    old = []
    for v in body.data.vertices:
        kd.insert(v.co, v.index)
        old.append([(body.vertex_groups[g.group].name, g.weight) for g in v.groups])
    kd.balance()
    verts = []
    faces = []
    N = 64
    profiles = [(-0.16, 0.165, 0.118, -0.005), (-0.12, 0.17, 0.12, -0.005), (-0.04, 0.175, 0.127, -0.008), (0.08, 0.18, 0.13, -0.015), (0.22, 0.185, 0.13, -0.025), (0.34, 0.19, 0.12, -0.025), (0.41, 0.2, 0.11, -0.025), (0.46, 0.15, 0.095, -0.035), (0.51, 0.115, 0.08, -0.05), (0.57, 0.088, 0.068, -0.065), (0.62, 0.072, 0.058, -0.07)]
    elaine = spec.get("style") == "elaine"
    if elaine:
        profiles = [(-.18,.205,.13,-.008),(-.13,.21,.135,-.008),(-.04,.185,.125,-.008),(.08,.17,.122,-.015),(.22,.19,.14,-.025),(.34,.215,.135,-.025),(.41,.22,.11,-.025),(.46,.17,.085,-.035),(.50,.105,.065,-.045),(.54,.072,.055,-.07),(.57,.077,.065,-.105),(.605,.085,.073,-.14)]
    for z, rx, ry, cy in profiles:
        for i in range(N):
            t = i * 2 * math.pi / N
            verts.append((rx * math.cos(t), cy + ry * math.sin(t), z))
    for j in range(len(profiles) - 1):
        for i in range(N):
            faces.append((j * N + i, j * N + (i + 1) % N, (j + 1) * N + (i + 1) % N, (j + 1) * N + i))
    faces.append(tuple(reversed(range(N))))
    faces.append(tuple(range((len(profiles) - 1) * N, len(profiles) * N)))
    mesh = bpy.data.meshes.new('clean sweater')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new('clean sweater', mesh)
    scene.collection.objects.link(obj)
    parts = [obj]
    for side in ['L', 'R']:
        bones = [rig.data.bones['upper_arm.' + side], rig.data.bones['forearm.' + side]]
        start = bones[0].head_local
        mid = bones[0].tail_local
        end = bones[1].tail_local
        rings = [(start, 0.078), ((start + mid) * 0.5, 0.074), (mid, 0.064), ((mid + end) * 0.5, 0.058), (end, 0.049)]
        vv = []
        ff = []
        count = 32
        for pos, r in rings:
            for i in range(count):
                t = 2 * math.pi * i / count
                vv.append(tuple(pos + Vector((0, math.cos(t) * r, math.sin(t) * r))))
        for j in range(len(rings) - 1):
            for i in range(count):
                ff.append((j * count + i, j * count + (i + 1) % count, (j + 1) * count + (i + 1) % count, (j + 1) * count + i))
        ff.append(tuple(reversed(range(count))))
        ff.append(tuple(range((len(rings) - 1) * count, len(rings) * count)))
        me = bpy.data.meshes.new('sleeve')
        me.from_pydata(vv, [], ff)
        me.update()
        ob = bpy.data.objects.new('sleeve', me)
        scene.collection.objects.link(ob)
        parts.append(ob)
        # Join the sleeve to the sloping upper torso. The straight sleeve's
        # end cap otherwise leaves a visible notch above each armpit.
        shoulder = bmesh.new()
        bmesh.ops.create_uvsphere(shoulder, u_segments=32, v_segments=16, radius=1)
        center = start + Vector((-0.025 if side == 'L' else 0.025, 0, 0))
        for vertex in shoulder.verts:
            vertex.co = center + Vector((vertex.co.x * 0.105, vertex.co.y * 0.09, vertex.co.z * 0.095))
        me = bpy.data.meshes.new('shoulder')
        shoulder.to_mesh(me)
        shoulder.free()
        ob = bpy.data.objects.new('shoulder', me)
        scene.collection.objects.link(ob)
        parts.append(ob)
    bpy.ops.object.select_all(action='DESELECT')
    for ob in parts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()
    # Mirrored sleeves run in opposite directions. Give each closed volume an
    # outward winding before the voxel union, rather than subtracting a sleeve.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.remesh_voxel_size = spec.get('voxel', 0.005)
    bpy.ops.object.voxel_remesh()
    mod = obj.modifiers.new('relax', 'SMOOTH')
    mod.factor = 0.8
    mod.iterations = 5
    bpy.ops.object.modifier_apply(modifier=mod.name)
    mat = bpy.data.materials.new('green sweater')
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*spec['color'], 1)
    bs.inputs['Roughness'].default_value = 0.90 if elaine else 0.87
    if elaine:
        bs.inputs['Metallic'].default_value = 1
    # Keep the established green-cardigan/coral-shirt layout on the solid
    # surface. Rest-space vertex colors stay attached during neck/arm bends.
    colors = obj.data.color_attributes.new('cardigan_front', 'FLOAT_COLOR', 'POINT')
    for v, color in zip(obj.data.vertices, colors.data):
        x, y, z = v.co
        if elaine:
            opening = max(0,(z-.08))*.28
            panel = max(0,min(1,(opening-abs(x))/.003)) * max(0,min(1,(-.05-y)/.012))
            shirt=panel
            rgb=[a*(1-shirt)+b*shirt for a,b in zip(spec['color'],spec['shirt_color'])]
            # Subtle black lapel edge follows the deep V down to the jacket button.
            lapel=max(0,min(1,(.022-abs(abs(x)-opening))/.005))*(1-panel)
            if y<-.08 and .08<z<.47:
                rgb=[c*(1-lapel)+l*lapel for c,l in zip(rgb,(.032,.024,.019))]
            skin=max(0,min(1,(z-.495)/.02))*max(0,min(1,(.13-abs(x))/.02))
            rgb=[a*(1-skin)+b*skin for a,b in zip(rgb,(.56,.31,.18))]
        else:
            opening = 0.058 + max(0, z - 0.40) * 0.55
            panel = max(0, min(1, (opening - abs(x)) / 0.006))
            panel *= max(0, min(1, (-0.055 - y) / 0.012))
            collar = max(0, min(1, (z - 0.55) / 0.025))
            shirt = max(panel, collar)
            rgb = [a * (1 - shirt) + b * shirt for a, b in zip(spec['color'], spec['shirt_color'])]
            if y < -0.10 and abs(x - 0.075) < 0.006 and min(abs(z - h) for h in (0.02, 0.16, 0.30)) < 0.006:
                rgb = [0.055, 0.04, 0.025]
        color.color = (*rgb, 1)
    vertex_color = mat.node_tree.nodes.new('ShaderNodeVertexColor')
    vertex_color.layer_name = 'cardigan_front'
    mat.node_tree.links.new(vertex_color.outputs['Color'], bs.inputs['Base Color'])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    for group in body.vertex_groups:
        obj.vertex_groups.new(name=group.name)
    neck = rig.data.bones['neck'].head_local.z
    chin = rig.data.bones['head'].head_local.z + 0.02 * rig['cine_height']
    names = [g.name for g in obj.vertex_groups]
    weights_array = np.zeros((len(obj.data.vertices), len(names)))
    for v in obj.data.vertices:
        _, index, _ = kd.find(v.co)
        weights = dict(old[index])
        fade = max(0, min(1, (0.19 - abs(v.co.x)) / 0.08)) * max(0, min(1, (v.co.z - 0.35) / 0.07))
        if fade:
            t = max(0, min(1, (v.co.z - neck) / (chin - neck)))
            t = t * t * (3 - 2 * t)
            u = max(0, min(1, (neck - v.co.z) / (0.06 * rig['cine_height'])))
            for name in weights:
                weights[name] *= 1 - fade
            for name, w in {'head': t, 'neck': (1 - t) * (1 - u), 'chest': (1 - t) * u}.items():
                weights[name] = weights.get(name, 0) + w * fade
        for name, w in weights.items():
            weights_array[v.index, names.index(name)] = w
    edges = np.array([e.vertices[:] for e in obj.data.edges])
    counts = np.bincount(edges.reshape(-1), minlength=len(weights_array))[:, None]
    for _ in range(18):
        sums = np.zeros_like(weights_array)
        np.add.at(sums, edges[:, 0], weights_array[edges[:, 1]])
        np.add.at(sums, edges[:, 1], weights_array[edges[:, 0]])
        weights_array = 0.45 * weights_array + 0.55 * sums / np.maximum(counts, 1)
    # The source skin can have slightly incomplete totals. Normalize after
    # diffusion and pruning so the new garment never drifts during animation.
    weights_array[weights_array <= 1e-5] = 0
    totals = weights_array.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError('authored_sweater: a garment vertex has no skin weights')
    weights_array /= totals
    for i, row in enumerate(weights_array):
        for j, w in enumerate(row):
            if w > 1e-05:
                obj.vertex_groups[j].add([i], float(w), 'REPLACE')
    obj.matrix_world = body.matrix_world.copy()
    bm = bmesh.new()
    bm.from_mesh(body.data)
    wrist = abs(rig.data.bones['forearm.L'].tail_local.x)
    gone = [f for f in bm.faces if (p := f.calc_center_median()).z > -0.145 and abs(p.x) < wrist - 0.008]
    bmesh.ops.delete(bm, geom=gone, context='FACES')
    bm.to_mesh(body.data)
    bm.free()
    bpy.ops.object.select_all(action='DESELECT')
    body.hide_set(False)
    body.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()

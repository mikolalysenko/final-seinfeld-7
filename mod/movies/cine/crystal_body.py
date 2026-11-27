"""Newman's crystal-only undershirt, arms and neck, fitted to his current cast mesh.

The torso is a welded, smoothly weighted surface. The angled neck cut removes
old coat fragments while preserving the original face and its UV seams. Neither
the canonical model nor its skeleton is changed. Recheck both crystal movies if
the mesh, rig, torso profiles or trim plane changes.
"""
import bpy
import bmesh
import math
import numpy as np
from mathutils import Vector, kdtree

def _torso(body, rig, spec):
    """Replace the coat with the fitted torso and arms in armature rest space."""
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
    profiles = [(-.18,.30,.20,-.01),(-.10,.32,.22,-.02),(.02,.33,.23,-.025),(.15,.32,.21,-.025),(.28,.30,.18,-.025),(.39,.31,.145,-.005),(.45,.29,.13,0),(.50,.18,.115,0),(.54,.115,.10,0),(.57,.105,.10,0),(.61,.095,.09,0)]
    for z, rx, ry, cy in profiles:
        for i in range(N):
            t = i * 2 * math.pi / N
            verts.append((rx * math.cos(t), cy + ry * math.sin(t), z))
    for j in range(len(profiles) - 1):
        for i in range(N):
            faces.append((j * N + i, j * N + (i + 1) % N, (j + 1) * N + (i + 1) % N, (j + 1) * N + i))
    faces.append(tuple(reversed(range(N))))
    faces.append(tuple(range((len(profiles) - 1) * N, len(profiles) * N)))
    mesh = bpy.data.meshes.new('crystal torso')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new('crystal torso', mesh)
    scene.collection.objects.link(obj)
    parts = [obj]
    for side in ['L', 'R']:
        bones = [rig.data.bones['upper_arm.' + side], rig.data.bones['forearm.' + side]]
        start = bones[0].head_local
        mid = bones[0].tail_local
        end = bones[1].tail_local
        rings = [(start, .105), ((start+mid)*.5,.10),(mid,.083),((mid+end)*.5,.073),(end,.054)]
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
            vertex.co = center + Vector((vertex.co.x * 0.13, vertex.co.y * 0.12, vertex.co.z * 0.12))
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
    mat = bpy.data.materials.new('crystal torso')
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*spec['color'], 1)
    bs.inputs['Roughness'].default_value = .87
    # Rest-space colors keep the undershirt attached during neck and arm bends.
    colors = obj.data.color_attributes.new('undershirt', 'FLOAT_COLOR', 'POINT')
    for v, color in zip(obj.data.vertices, colors.data):
        x, y, z = v.co
        # Broad white undershirt with a rounded neckline and bare arms.
        neck_edge = .61 - .35 * max(0,1-(x/.19)**2)
        shirt = max(0,min(1,(neck_edge-z)/.008))
        shirt *= max(max(0,min(1,(.25-z)/.04)), max(0,min(1,(.285-abs(x))/.012)))
        rgb=[a*(1-shirt)+b*shirt for a,b in zip(spec['color'],spec['shirt_color'])]
        color.color = (*rgb, 1)
    vertex_color = mat.node_tree.nodes.new('ShaderNodeVertexColor')
    vertex_color.layer_name = 'undershirt'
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
    for _ in range(160):
        sums = np.zeros_like(weights_array)
        np.add.at(sums, edges[:, 0], weights_array[edges[:, 1]])
        np.add.at(sums, edges[:, 1], weights_array[edges[:, 0]])
        weights_array = 0.45 * weights_array + 0.55 * sums / np.maximum(counts, 1)
    # The source skin can have slightly incomplete totals. Normalize after
    # diffusion and pruning so the new garment never drifts during animation.
    weights_array[weights_array <= 1e-5] = 0
    totals = weights_array.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError('crystal body: a torso vertex has no skin weights')
    weights_array /= totals
    for i, row in enumerate(weights_array):
        for j, w in enumerate(row):
            if w > 0:
                obj.vertex_groups[j].add([i], float(w), 'REPLACE')
    obj.matrix_world = body.matrix_world.copy()
    body.shape_key_clear()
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


def rebuild(man):
    body=next(o for o in man.meshes if 'head.' not in o.name)
    _torso(body,man.arm,{'color':(.55,.35,.22),'shirt_color':(.90,.90,.86),'voxel':.004})
    rest=body.data.attributes.new('crystal_rest','FLOAT_VECTOR','POINT')
    for v,point in zip(body.data.vertices,rest.data):point.vector=v.co
    for mat in body.data.materials:
        if mat.name.startswith('crystal torso'):continue
        if not mat.use_nodes:continue
        bs=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
        if bs is None:continue
        for link in list(bs.inputs['Base Color'].links):mat.node_tree.links.remove(link)
        nt=mat.node_tree
        attr=nt.nodes.new('ShaderNodeAttribute');attr.attribute_name='crystal_rest'
        sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(attr.outputs['Vector'],sep.inputs[0])
        low=nt.nodes.new('ShaderNodeMath');low.operation='LESS_THAN';low.inputs[1].default_value=-.145
        nt.links.new(sep.outputs['Z'],low.inputs[0])
        mix=nt.nodes.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.55,.35,.22,1);mix.inputs[2].default_value=(.16,.16,.20,1)
        nt.links.new(low.outputs[0],mix.inputs[0]);nt.links.new(mix.outputs[0],bs.inputs['Base Color'])
        bs.inputs['Metallic'].default_value=0
        bs.inputs['Roughness'].default_value=.87
    # The generated lower head contains a second collar and the old collar bridge.
    for head in man.heads.values():
        head.shape_key_clear()
        bm=bmesh.new();bm.from_mesh(head.data)
        bridge=bm.verts.layers.int.get('collar_body')
        if bridge:
            bmesh.ops.delete(bm,geom=[v for v in bm.verts if v[bridge]>0],context='VERTS')
        plane=Vector((0,-.4,1));origin=Vector((0,0,.58))
        bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=1e-7,plane_co=origin,plane_no=plane)
        gone=[v for v in bm.verts if plane.dot(v.co-origin)<-1e-7]
        bmesh.ops.delete(bm,geom=gone,context='VERTS')
        bmesh.ops.remove_doubles(bm,verts=[v for v in bm.verts if abs(plane.dot(v.co-origin))<1e-5],dist=1e-5)
        rim=[e for e in bm.edges if e.is_boundary and all(abs(plane.dot(v.co-origin))<1e-5 for v in e.verts)]
        if not rim:raise ValueError('crystal body: missing lower-head rim')
        skin=bpy.data.materials.new('crystal neck skin');skin.use_nodes=True
        bs=skin.node_tree.nodes['Principled BSDF'];bs.inputs['Base Color'].default_value=(.55,.35,.22,1);bs.inputs['Roughness'].default_value=.87
        head.data.materials.append(skin);mi=len(head.data.materials)-1
        deform=bm.verts.layers.deform.verify()
        previous={v:v for e in rim for v in e.verts}
        original=dict(previous)
        for t in (.25,.5,.75,1):
            following={}
            for source in original:
                co=source.co.copy()
                co.x*=1-.4*t;co.y*=1-.35*t;co.z=co.z*(1-t)+.49*t
                v=bm.verts.new(co);following[source]=v
                for gi,w in source[deform].items():v[deform][gi]=w
            for e in rim:
                a,b=e.verts
                f=bm.faces.new([previous[a],previous[b],following[b],following[a]])
                f.material_index=mi;f.smooth=True
            previous=following
        boundary=[e for e in bm.edges if e.is_boundary and max(v.co.z for v in e.verts)<.49001]
        result=bmesh.ops.holes_fill(bm,edges=boundary,sides=0)
        for f in result.get('faces',[]):f.material_index=mi;f.smooth=True
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(head.data);bm.free()


def chest_surface(man,frames):
    from mathutils.bvhtree import BVHTree
    frames=sorted(set(frames));man.bake(frames)
    body=next(o for o in man.meshes if 'head.' not in o.name)
    scene=bpy.context.scene;before=scene.frame_current;result={}
    for frame in frames:
        scene.frame_set(frame)
        obj=body.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=obj.to_mesh()
        verts=[obj.matrix_world@v.co for v in mesh.vertices]
        tree=BVHTree.FromPolygons(verts,[p.vertices[:] for p in mesh.polygons])
        anchor=man.where(frame,'chest',.55,local=(.07,0,0))
        point,normal,index,distance=tree.ray_cast(anchor+Vector((0,-2,0)),Vector((0,1,0)),4)
        obj.to_mesh_clear()
        if point is None:raise ValueError(f'crystal body: no chest surface at {frame}')
        result[frame]=point.copy()
    scene.frame_set(before)
    return result


def fit_glow(man,prop,frames):
    from mathutils import Matrix
    from mathutils.bvhtree import BVHTree
    frames=sorted(set(frames));man.bake(frames)
    body=next(o for o in man.meshes if 'head.' not in o.name)
    obj=prop.obj;original=[v.co.copy() for v in obj.data.vertices]
    obj.shape_key_add(name='Basis')
    scene=bpy.context.scene;before=scene.frame_current
    for frame in frames:
        scene.frame_set(frame)
        ev=body.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=ev.to_mesh()
        tree=BVHTree.FromPolygons([ev.matrix_world@v.co for v in mesh.vertices],[p.vertices[:] for p in mesh.polygons]);ev.to_mesh_clear()
        scale=prop.sizes.at(frame);matrix=prop.matrix(frame)@Matrix.Diagonal((*scale,1));inv=matrix.inverted()
        key=obj.shape_key_add(name=f'contact {frame}')
        for v,co in zip(key.data,original):
            anchor=matrix@co
            point,_,_,_=tree.ray_cast(anchor+Vector((0,-2,0)),Vector((0,1,0)),4)
            if point is None:raise ValueError(f'crystal glow misses body at {frame}')
            v.co=inv@(point+Vector((0,-.0015,0)))
        for f,value in [(frame-1,0),(frame,1),(frame+1,0)]:
            key.value=value;key.keyframe_insert('value',frame=f)
    scene.frame_set(before)

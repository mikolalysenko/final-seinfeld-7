"""Fit the existing mailbag and an authored strap to the finale's actual pose."""
import importlib.util
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def attach(c,a):
    p=Path(__file__).parents[1]/'NIVLSFS'/'props.py'
    spec=importlib.util.spec_from_file_location('ending_postal_props',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    bag=c.prop(mod.mailbag,name='Newman mailbag')
    # Both views hold the same standing pose. Fit against its evaluated surface,
    # including the hands, before keying the unchanged bag through the cut.
    a.bake([c.first]);c.scene.frame_set(c.first)
    body=next(o for o in a.meshes if 'head.' not in o.name)
    ev=body.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh()
    vs=[ev.matrix_world@v.co for v in me.vertices];fs=[list(p.vertices) for p in me.polygons]
    tree=BVHTree.FromPolygons(vs,fs);ev.to_mesh_clear()
    local=[v.co.copy() for v in bag.obj.data.vertices]
    faces=[list(p.vertices) for p in bag.obj.data.polygons]
    x=-.335
    for attempt in range(50):
        bag.key(c.first,pos=(x,-.03,.05),rot=(0,0,8),on=(a,'hips'))
        matrix=bag.matrix(c.first);points=[matrix@v for v in local]
        collisions=len(tree.overlap(BVHTree.FromPolygons(points,faces)))
        gap=min(tree.find_nearest(v)[3] for v in points)
        if collisions==0 and gap>=.006:break
        x-=.01
    else:raise ValueError('Finale mailbag cannot clear the posed body')
    for f in range(c.first,c.last+1):
        bag.key(f,pos=(x,-.03,.05),rot=(0,0,8),on=(a,'hips'),ease='linear')
    # Two fitted diagonal runs and the bridge over the shoulder. The edge
    # samples follow the cloth surface, so the ribbon cannot cut through it.
    shoulder_x=.22
    front=bag.point(c.first,'front');back=bag.point(c.first,'back')
    peak=tree.ray_cast(Vector((shoulder_x,0,3)),Vector((0,0,-1)),4)[0]
    if peak is None:raise ValueError('Missing courier shoulder surface')
    z=peak.z+.016
    ends=[Vector((shoulder_x,-.08,z)),Vector((shoulder_x,.075,z))]
    for end in ends:
        hit=tree.ray_cast(Vector((end.x,end.y,3)),Vector((0,0,-1)),4)[0]
        if hit is not None:end.z=hit.z+.008
    vertices=[];strips=[]
    def surface_y(x,z,y,forward):
        start=Vector((x,-2 if forward else 2,z))
        hit=tree.ray_cast(start,Vector((0,1 if forward else -1,0)),4)[0]
        if hit is None:return y
        return min(y,hit.y-.010) if forward else max(y,hit.y+.010)
    for base,end,forward in [(front,ends[0],True),(back,ends[1],False)]:
        indices=[];tangent=(end-base).normalized();across=Vector((tangent.z,0,-tangent.x)).normalized()*.0225
        for i in range(81):
            t=i/80;center=base.lerp(end,t)
            if forward:
                center.x=(1-t)**2*base.x+2*t*(1-t)*.28+t*t*end.x
            pair=[]
            for sign in (-1,-.75,-.5,-.25,0,.25,.5,.75,1):
                turn=max(0,min(1,(t-.75)/.25))
                width_axis=across.lerp(Vector((.0225,0,0)),turn)
                v=center+width_axis*sign
                v.y=surface_y(v.x,v.z,v.y,forward)
                pair.append(len(vertices));vertices.append(tuple(v))
            indices.append(pair)
        strips.append(indices)
    # Shoulder bridge uses each run's actual last edge, preserving its width.
    left,right=[vertices[i] for i in strips[0][-1]],[vertices[i] for i in strips[1][-1]]
    bridge=[]
    for i in range(17):
        t=i/16;pair=[]
        for start,end in zip(left,right):
            v=Vector(start).lerp(Vector(end),t)
            hit=tree.ray_cast(Vector((v.x,v.y,3)),Vector((0,0,-1)),4)[0]
            if hit is not None:v.z=hit.z+.008
            pair.append(len(vertices));vertices.append(tuple(v))
        bridge.append(pair)
    # Share the fitted shoulder edges with the diagonal runs.
    for run,edge in [(strips[0],bridge[0]),(strips[1],bridge[-1])]:
        for old,new in zip(run[-1],edge):vertices[old]=vertices[new]
    strips.append(bridge)
    polys=[]
    for strip in strips:
        for a0,b0 in zip(strip,strip[1:]):
            for j in range(len(a0)-1):polys.append((a0[j],a0[j+1],b0[j+1],b0[j]))
    mesh=bpy.data.meshes.new('fitted courier strap');mesh.from_pydata(vertices,[],polys);mesh.update()
    ob=bpy.data.objects.new('Newman satchel strap',mesh);c.scene.collection.objects.link(ob)
    material=c.principled('courier strap leather',(.36,.21,.10),roughness=.7)
    material.use_backface_culling=False;mesh.materials.append(material)
    for p in mesh.polygons:p.use_smooth=True
    intersections=len(tree.overlap(BVHTree.FromPolygons([Vector(v) for v in vertices],polys)))
    if intersections:
        overlaps=tree.overlap(BVHTree.FromPolygons([Vector(v) for v in vertices],polys))
        print('STRAP CONTACTS',[(i,j,[vertices[k] for k in polys[j]]) for i,j in overlaps],flush=True)
        raise ValueError(f'Courier strap intersects the body: {intersections} pairs')
    c.notes['courier_props']={'bag_hip_x':x,'bag_body_triangle_pairs':collisions,
                             'bag_vertex_body_min_distance':gap,
                             'strap_body_triangle_pairs':intersections,
                             'pose_constant_frames':[c.first,c.last]}

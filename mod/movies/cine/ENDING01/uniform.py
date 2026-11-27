"""Finale-only courier clothing: a clean shirt and trousers on Newman's rig.

The face, hair, skeleton and stature stay the established cast's. The proven
crystal neck trim removes the old doubled coat collar; clothing is constructed
in rest space and skinned to the existing bones. Other movies are untouched.
"""
import math
import bpy
import bmesh
from mathutils import Vector
import crystal_body


def dress(man):
    crystal_body.rebuild(man)
    man.override('outfit','Final confrontation: plain blue courier shirt and trousers, no damaged coat collar')
    man.override('material','Authored courier cloth and the existing crystal neck repair')
    body=next(o for o in man.meshes if 'head.' not in o.name)
    # Keep the new continuous torso, original hands and original shoes. The old
    # coat tails and trousers are removed before the new trousers are joined.
    bm=bmesh.new();bm.from_mesh(body.data)
    def keep(f):
        if body.data.materials[f.material_index].name.startswith('crystal torso'): return True
        return all(abs(v.co.x)>.90 for v in f.verts) or all(v.co.z<-.77 for v in f.verts)
    bmesh.ops.delete(bm,geom=[f for f in bm.faces if not keep(f)],context='FACES')
    bm.to_mesh(body.data);bm.free()
    colors=body.data.color_attributes.get('undershirt')
    if colors is None: raise ValueError('Courier outfit requires the continuous torso color layer')
    for v,col in zip(body.data.vertices,colors.data):
        x,y,z=v.co
        # Relax the shoulder cap into a shirt slope rather than a padded ball.
        if z>.32:
            w=math.exp(-((abs(x)-.31)/.12)**2)
            v.co.z-=max(0,z-.37)*.48*w
        neck=max(0,min(1,(z-.48)/.055))*max(0,min(1,(.13-abs(x))/.03))
        blue=(.12,.21,.32);skin=(.55,.35,.22)
        col.color=(*(a*(1-neck)+b*neck for a,b in zip(blue,skin)),1)
    # Relax the coarse torso profile into cloth; preserve the fitted neckline
    # and cuffs, and never smooth the original hands or shoes.
    cloth={i for p in body.data.polygons
           if body.data.materials[p.material_index].name.startswith('crystal torso')
           for i in p.vertices}
    group=body.vertex_groups.new(name='courier cloth relax')
    for i in cloth:
        v=body.data.vertices[i]
        w=max(0,min(1,(.52-v.co.z)/.08))*max(0,min(1,(.89-abs(v.co.x))/.08))
        if w:group.add([i],w,'REPLACE')
    bpy.ops.object.select_all(action='DESELECT');body.hide_set(False);body.select_set(True)
    bpy.context.view_layer.objects.active=body
    mod=body.modifiers.new('relaxed courier cloth','SMOOTH')
    mod.factor=.7;mod.iterations=160;mod.vertex_group=group.name
    bpy.ops.object.modifier_move_to_index(modifier=mod.name,index=0)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    body.vertex_groups.remove(body.vertex_groups['courier cloth relax'])
    parts=[]
    # Folded shirt collar: two closed fabric wedges over the joined neckline.
    verts=[];faces=[]
    for side in (-1,1):
        triangle=[(side*.012,-.116,.54),(side*.112,-.088,.51),(side*.065,-.169,.405)]
        n=len(verts);verts.extend(triangle);verts.extend([(x,y+.006,z) for x,y,z in triangle])
        faces.extend([(n,n+1,n+2),(n+5,n+4,n+3),(n,n+3,n+4,n+1),(n+1,n+4,n+5,n+2),(n+2,n+5,n+3,n)])
    me=bpy.data.meshes.new('folded shirt collar');me.from_pydata(verts,[],faces);me.update()
    ob=bpy.data.objects.new('folded shirt collar',me);man.stage.scene.collection.objects.link(ob);me.materials.append(man.stage.principled('collar cloth',(.25,.36,.49),roughness=.92));ob.vertex_groups.new(name='chest').add(list(range(len(verts))),1,'REPLACE');ob.matrix_world=body.matrix_world.copy();parts.append(ob)
    for side in ('L','R'):
        thigh=man.arm.data.bones['thigh.'+side];shin=man.arm.data.bones['shin.'+side]
        start,mid,end=thigh.head_local,thigh.tail_local,shin.tail_local
        profiles=[(start+Vector((0,0,.03)),.15,0),((start+mid)*.5,.137,0),(mid,.112,.5),((mid+end)*.5,.092,1),(end+Vector((0,0,-.022)),.084,1)]
        verts=[];faces=[];N=48
        for center,r,t in profiles:
            for i in range(N):
                a=i*math.tau/N;verts.append(tuple(center+Vector((r*math.cos(a),r*.92*math.sin(a),0))))
        for j in range(len(profiles)-1):
            for i in range(N):faces.append((j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i))
        faces.append(tuple(reversed(range(N))));faces.append(tuple(range((len(profiles)-1)*N,len(profiles)*N)))
        me=bpy.data.meshes.new('courier trousers');me.from_pydata(verts,[],faces);me.update()
        ob=bpy.data.objects.new('courier trousers '+side,me);man.stage.scene.collection.objects.link(ob)
        material=man.stage.principled('navy trouser cloth',(.045,.065,.10),roughness=.92);me.materials.append(material)
        groups=[ob.vertex_groups.new(name=n) for n in ('thigh.'+side,'shin.'+side)]
        for j,(_,_,t) in enumerate(profiles):
            ids=list(range(j*N,(j+1)*N))
            if t<1:groups[0].add(ids,1-t,'REPLACE')
            if t>0:groups[1].add(ids,t,'REPLACE')
        for p in me.polygons:p.use_smooth=True
        ob.matrix_world=body.matrix_world.copy();parts.append(ob)
    bpy.ops.object.select_all(action='DESELECT');body.hide_set(False);body.select_set(True)
    for ob in parts:ob.select_set(True)
    bpy.context.view_layer.objects.active=body;bpy.ops.object.join()
    man.stage.notes['courier_outfit']={'scope':'ENDING01 only','old_coat_removed':True,'canonical_face':'calm','skeleton_changed':False}

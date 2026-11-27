"""The final fall, authored as geometry and light, with no original character pixels.

Metres, Z up. The tunnel follows +Y, about Z=.85. A single time coordinate
continues through adjacent cuts; black bars preserve the original 320x160 view.
"""
import math
import random


def bars(frame, f):
    """Authored black framing; deliberately never sample the source picture."""
    import numpy as np
    out = np.zeros((224, 320, 4), np.float32)
    out[:32, :, 3] = 1
    out[192:, :, 3] = 1
    return out


def smooth(t):
    t = max(0., min(1., t))
    return t*t*(3-2*t)


def tube(c, name, points, radius, material):
    import bpy
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.resolution_u = 1
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    sp = cu.splines.new('POLY')
    sp.points.add(len(points)-1)
    for p, co in zip(sp.points, points):
        p.co = (*co, 1)
    ob = bpy.data.objects.new(name, cu)
    c.scene.collection.objects.link(ob)
    cu.materials.append(material)
    return ob


def envelope(c):
    import bmesh
    from mathutils import Matrix
    bm = bmesh.new()
    cream = c.principled('old envelope paper', (.72, .69, .59), roughness=.87)
    seam = c.principled('envelope flap seam', (.29, .27, .22), roughness=.9)
    stamp = c.principled('faded postal stamp', (.22, .045, .035), roughness=.9)
    verts = bmesh.ops.create_cube(bm, size=1)['verts']
    bmesh.ops.transform(bm, matrix=Matrix.Diagonal((.24, .008, .135, 1)), verts=verts)
    # Back flap is a crease, not a separate sheet hovering above the paper.
    for a, b in [((-.12,-.0045,.0675),(0,-.0045,-.015)), ((0,-.0045,-.015),(.12,-.0045,.0675))]:
        from mathutils import Vector
        a, b = Vector(a), Vector(b)
        v = bmesh.ops.create_cone(bm, cap_ends=True, segments=5, radius1=.00065, radius2=.00065, depth=(b-a).length)['verts']
        mx = Matrix.Translation((a+b)/2) @ (b-a).to_track_quat('Z','Y').to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=mx, verts=v)
        for face in {f for x in v for f in x.link_faces}: face.material_index=1
    v = bmesh.ops.create_cube(bm,size=1)['verts']
    bmesh.ops.transform(bm,matrix=Matrix.Translation((.078,.0045,.037))@Matrix.Diagonal((.035,.001,.038,1)),verts=v)
    for face in {f for x in v for f in x.link_faces}: face.material_index=2
    return c.mesh_object('loose envelope',bm,[cream,seam,stamp]), {}


def mail(c, first, last, count=24):
    rng = random.Random(364)
    for i in range(count):
        p = c.prop(envelope, name=f'undelivered envelope {i}')
        radius = rng.uniform(1.4, 3.4)
        phase, depth = rng.uniform(0, math.tau), rng.uniform(-10, 55)
        for f in range(first,last+1,3):
            # Loops reset behind the lens; there is no on-screen teleport.
            y = (depth-f*.16+14)%70-14
            a = phase+y*.12+f*.012
            p.key(f, pos=(radius*math.cos(a),y,.85+radius*math.sin(a)),
                  rot=(f*1.9+i*17,f*1.1+i*29,f*.7+i*41),ease='linear')
    return None


def wisps(c, first, last, teal=False, count=56, fade=None):
    """Helical strands share the cast's 3D camera, with a travelling luminous core."""
    import bpy
    rng=random.Random(814)
    root=bpy.data.objects.new('turning light tunnel',None);c.scene.collection.objects.link(root)
    mats=[c.principled('stream light '+str(i),(.013,.021,.022),emission=tuple(v*.16 for v in col),strength=s,alpha=1)
          for i,(col,s) in enumerate([((.18,.28,.30),.7),((.38,.46,.44),.7),((.08,.30,.24),.8)])]
    for i in range(count):
        phase=rng.uniform(0,math.tau);radius=rng.uniform(2.4,5.8);rate=rng.uniform(.018,.07)
        pts=[]
        for j in range(90):
            y=-12+j*1.35
            a=phase+y*rate
            rr=radius*(1+.06*math.sin(y*.21+i))
            pts.append((rr*math.cos(a),y,.85+rr*math.sin(a)))
        ob=tube(c,f'light filament {i}',pts,rng.uniform(.002,.014),mats[2 if teal and i%3 else i%2]);ob.parent=root
    mist_material=mist(c,root,teal)
    if fade:
        for m in mats:m.surface_render_method='BLENDED'
        def appear(f):
            value=smooth((f-fade[0])/max(1,fade[1]-fade[0]))
            for m in mats:m.node_tree.nodes.get('Principled BSDF').inputs['Alpha'].default_value=value
            mist_material.node_tree.nodes.get('Color Ramp').color_ramp.elements[1].color=(.45*value,)*3+(1,)
        c.each_frame(appear)
    for f in range(first,last+1):
        root.rotation_euler[1]=f*.009
        root.keyframe_insert(data_path='rotation_euler',frame=f)
    c.lamp((-.8,-1.0,2.8),energy=48,color=(.67,.82,1),radius=2)
    c.lamp((.8,3,1.7),energy=80,color=(.65,1,.83) if teal else (1,.88,.67),radius=2)
    c.ambient(.12,(.48,.58,.66))
    c.sun(az=-35,el=25,strength=1.15,color=(.68,.8,1),angle=20)
    return root


def mist(c,root,teal):
    """Broad irregular luminous vapour between the narrow moving filaments."""
    import bpy,bmesh
    bm=bmesh.new();rings=[];N=96
    for j in range(100):
        y=-15+j*1.3;row=[]
        for k in range(N):
            a=k*math.tau/N;r=5.9+.6*math.sin(y*.12+a*3)+.2*math.cos(y*.34-a*5)
            row.append(bm.verts.new((r*math.cos(a),y,.85+r*math.sin(a))))
        rings.append(row)
    for a,b in zip(rings,rings[1:]):
        for k in range(N):bm.faces.new((a[k],a[(k+1)%N],b[(k+1)%N],b[k]))
    m=bpy.data.materials.new('luminous tunnel vapour');m.use_nodes=True;m.surface_render_method='BLENDED'
    nt=m.node_tree;nt.nodes.clear();tex=nt.nodes.new('ShaderNodeTexCoord');stretch=nt.nodes.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY';stretch.inputs[1].default_value=(.8,.07,.8);nt.links.new(tex.outputs['Object'],stretch.inputs[0])
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1.5;noise.inputs['Detail'].default_value=5;noise.inputs['Roughness'].default_value=.72;nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.35;ramp.color_ramp.elements[0].color=(0,0,0,1);ramp.color_ramp.elements[1].position=.75;ramp.color_ramp.elements[1].color=(.45,.45,.45,1);nt.links.new(noise.outputs['Fac'],ramp.inputs[0])
    em=nt.nodes.new('ShaderNodeEmission');em.inputs[0].default_value=(.13,.35,.30,1) if teal else (.32,.38,.42,1);em.inputs[1].default_value=2.8
    tr=nt.nodes.new('ShaderNodeBsdfTransparent');mix=nt.nodes.new('ShaderNodeMixShader');nt.links.new(ramp.outputs[0],mix.inputs[0]);nt.links.new(tr.outputs[0],mix.inputs[1]);nt.links.new(em.outputs[0],mix.inputs[2]);out=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(mix.outputs[0],out.inputs[0])
    ob=c.mesh_object('moving vapour',bm,[m],smooth=True);ob.parent=root;ob.visible_shadow=False
    return m


def outbound_camera(frame):
    """One continuous flight across the rock/star render boundary at 395/396.

    Decelerate before reaching open space. Hermite endpoints carry both pose
    and velocity; look slopes avoid a pitch jump from differently distant
    targets. The two render cuts evaluate this same global-time path.
    """
    def rock(f):
        t=(f-311)/84
        x=.22*math.sin(t*math.tau); dx=.22*math.tau/84*math.cos(t*math.tau)
        z=.85+.18*math.cos(t*math.tau); dz=-.18*math.tau/84*math.sin(t*math.tau)
        return ((x,-6+130*t,z,-1.4*x/18,(.85-z)/18,16*math.sin(t*math.pi)),
                (dx,130/84,dz,-1.4*dx/18,-dz/18,16*math.pi/84*math.cos(t*math.pi)))

    def space(f):
        t=(f-396)/169
        x=3*math.sin(t*2); dx=6/169*math.cos(t*2)
        y=124+30*t; dy=30/169; distance=225-y
        return ((x,y,1.03,-x/distance,0,10*math.sin(t*3)),
                (dx,dy,0,-dx/distance-x*dy/distance**2,0,30/169*math.cos(t*3)))

    first,last=360,430
    if frame<=first: values=rock(frame)[0]
    elif frame>=last: values=space(frame)[0]
    else:
        a,da=rock(first); b,db=space(last); span=last-first; t=(frame-first)/span
        h00=2*t**3-3*t*t+1; h10=t**3-2*t*t+t
        h01=-2*t**3+3*t*t; h11=t**3-t*t
        values=tuple(h00*p+h10*span*v+h01*q+h11*span*w for p,v,q,w in zip(a,da,b,db))
    x,y,z,sx,sz,roll=values
    return dict(pos=(x,y,z),target=(x+100*sx,y+100,z+100*sz),zoom=260,roll=roll)


def stone_tunnel(c, first, last, start=0, end=50):
    import bmesh
    from mathutils import Vector
    bm=bmesh.new();rings=[];N=72
    for j in range(151):
        y=-12+j*.8;row=[]
        for k in range(N):
            a=k*math.tau/N
            r=3.7+.35*math.sin(y*.95+a*3)+.19*math.sin(a*7-y*.31)+.10*math.cos(a*19+y*2)
            row.append(bm.verts.new((r*math.cos(a),y,.85+r*math.sin(a))))
        rings.append(row)
    for a,b in zip(rings,rings[1:]):
        for k in range(N): bm.faces.new((a[k],a[(k+1)%N],b[(k+1)%N],b[k]))
    m=c.principled('deep strata',(.19,.13,.08),roughness=.91)
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
    coord=nt.nodes.new('ShaderNodeTexCoord');noise=nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=4;noise.inputs['Detail'].default_value=5
    nt.links.new(coord.outputs['Object'],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.012,.009,.006,1);ramp.color_ramp.elements[1].color=(.32,.23,.14,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.12;bump.inputs['Strength'].default_value=.55
    nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    c.mesh_object('continuous rock corridor',bm,[m],smooth=True)
    lamp=c.lamp((0,-4,1),energy=300,color=(1,.72,.41),radius=2)
    c.ambient(.03,(.3,.4,.5))
    for f in range(first,last+1):
        t=(f-first)/max(1,last-first);y=start+(end-start)*t
        x=.22*math.sin(t*math.pi*2);z=.85+.18*math.cos(t*math.pi*2)
        if end==130:
            c.camera.key(f,**outbound_camera(f),ease='linear')
        else:
            c.camera.key(f,pos=(x,y-6,z),target=(-x*.4,y+12,.85),zoom=260,roll=16*math.sin(t*math.pi),ease='linear')
        if end==130:
            px,py,pz=outbound_camera(f)['pos']
            lamp.key(f,pos=(px,py+3,pz+.7),energy=300,ease='linear')
        else:
            lamp.key(f,pos=(x,y-3,z+.7),energy=300,ease='linear')
    if end==130:
        for f in (first-1,last+1):
            c.camera.key(f,**outbound_camera(f),ease='linear')
        c.camera.bake([first-1,last+1])
    # Starlight at the far opening, never a black cap intersecting the camera.
    stars(c,first,last,far=225)


def stars(c,first,last,far=90):
    import bmesh
    from mathutils import Vector
    rng=random.Random(1999);bm=bmesh.new()
    glow=c.principled('distant stars',(.65,.7,.74),emission=(.75,.85,1),strength=2.5)
    for _ in range(500):
        x=rng.uniform(-65,65);z=rng.uniform(-40,40);y=far+rng.uniform(0,28);r=rng.uniform(.11,.25)
        v=bmesh.ops.create_icosphere(bm,subdivisions=1,radius=r)['verts']
        for p in v:p.co+=Vector((x,y,z))
    c.mesh_object('starfield',bm,[glow])
    moon=c.prop('orb',name='pale distant moon',radius=4.5,color=(.49,.43,.26),strength=1.2)
    moon.key(first,pos=(9,far+4,11))
    material=moon.obj.data.materials[0];nt=material.node_tree;bs=nt.nodes.get('Principled BSDF')
    ns=nt.nodes.new('ShaderNodeTexNoise');ns.inputs['Scale'].default_value=6;ns.inputs['Detail'].default_value=4
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.12,.105,.06,1);ramp.color_ramp.elements[1].color=(.62,.56,.34,1)
    nt.links.new(ns.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Emission Color'])
    return moon


def floor(c):
    import bmesh
    bm=bmesh.new();v=bmesh.ops.create_grid(bm,x_segments=2,y_segments=2,size=20)['verts']
    for p in v:p.co.z=0
    m=c.principled('the empty sorting floor',(.055,.064,.069),roughness=.95)
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF');ns=nt.nodes.new('ShaderNodeTexNoise');ns.inputs['Scale'].default_value=3;ns.inputs['Detail'].default_value=4
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.011,.013,.016,1);ramp.color_ramp.elements[1].color=(.07,.075,.08,1)
    nt.links.new(ns.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    c.mesh_object('dark floor',bm,[m])
    c.lamp((-1.8,-1.5,4.8),energy=450,color=(.76,.83,.90),radius=.65,kind='SPOT',target=(0,0,.2),spot=65)
    c.sun(az=155,el=35,strength=.65,color=(.43,.57,.65),angle=15)
    c.ambient(.025,(.5,.58,.65))


def setup(c):
    c.plate(c.first,0)
    c.opacity(c.first,1)
    if hasattr(c.scene.render,'use_motion_blur'):
        c.scene.render.use_motion_blur=True
        c.scene.render.motion_blur_shutter=1.2
    # Fine emissive strands do not require screen-space reflection tracing.
    c.each_frame(lambda f: setattr(c.scene.eevee,'use_raytracing',False))

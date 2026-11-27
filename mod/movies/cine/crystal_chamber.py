"""Authored crystal cavern, physical entry ripples and electrical discharges.

The crystal skin shares the cast camera. The full procedural cavern remains
available for scene studies."""
import math
import random
import bpy
import bmesh
from mathutils import Vector, Matrix


def column(bm, start, end, radius, tip, material=0, segments=7):
    a,b=Vector(start),Vector(end);d=b-a
    mx=Matrix.Translation((a+b)/2)@d.to_track_quat('Z','Y').to_matrix().to_4x4()
    old=set(bm.faces)
    vs=bmesh.ops.create_cone(bm,cap_ends=True,segments=segments,radius1=radius,radius2=tip,depth=d.length)['verts']
    for v in vs:v.co=mx@v.co
    for f in set(bm.faces)-old:f.material_index=material


def skin(c):
    """The translucent shell around Newman and the opaque mineral at his waist."""
    # Main crystal: a clear faceted shell, strongest at grazing angles.
    bm=bmesh.new();N=10;rings=[]
    for z,rx,ry in [(-.2,.30,.27),(.18,.74,.50),(1.75,.73,.48),(2.35,.12,.15)]:
        ring=[bm.verts.new((rx*math.cos(math.tau*i/N),ry*math.sin(math.tau*i/N),z)) for i in range(N)]
        rings.append(ring)
    for a,b in zip(rings,rings[1:]):
        for i in range(N):
            j=(i+1)%N
            # Keep the readable front clear through the shared material.
            # The shell is transparent, including the camera-facing facets.
            face=bm.faces.new((a[i],a[j],b[j],b[i]));face.material_index=0 if i%3 else 1
    shell=c.principled('clear crystal skin',(.08,.38,.43),roughness=.2)
    nt=shell.node_tree;nt.nodes.clear()
    tr=nt.nodes.new('ShaderNodeBsdfTransparent')
    em=nt.nodes.new('ShaderNodeEmission');em.inputs['Color'].default_value=(.07,.40,.48,1)
    facing=nt.nodes.new('ShaderNodeLayerWeight')
    power=nt.nodes.new('ShaderNodeMath');power.operation='POWER';power.inputs[1].default_value=3
    amount=nt.nodes.new('ShaderNodeMath');amount.operation='MULTIPLY_ADD';amount.inputs[1].default_value=.18;amount.inputs[2].default_value=.012
    mix=nt.nodes.new('ShaderNodeMixShader');out=nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(facing.outputs['Facing'],power.inputs[0]);nt.links.new(power.outputs[0],amount.inputs[0]);nt.links.new(amount.outputs[0],mix.inputs[0])
    # The lower crystal is opaque mineral, hiding the legs within the stone.
    geo=nt.nodes.new('ShaderNodeNewGeometry');sep=nt.nodes.new('ShaderNodeSeparateXYZ')
    depth=nt.nodes.new('ShaderNodeMapRange');depth.interpolation_type='SMOOTHSTEP'
    depth.inputs['From Min'].default_value=1.10;depth.inputs['From Max'].default_value=.40
    depth.inputs['To Min'].default_value=.012;depth.inputs['To Max'].default_value=.23
    maximum=nt.nodes.new('ShaderNodeMath');maximum.operation='MAXIMUM'
    nt.links.new(geo.outputs['Position'],sep.inputs[0]);nt.links.new(sep.outputs['Z'],depth.inputs['Value'])
    nt.links.new(depth.outputs['Result'],maximum.inputs[0]);nt.links.new(amount.outputs[0],maximum.inputs[1]);nt.links.new(maximum.outputs[0],mix.inputs[0])
    nt.links.new(tr.outputs[0],mix.inputs[1]);nt.links.new(em.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],out.inputs['Surface'])
    shell.surface_render_method='BLENDED'
    polish_shell(shell)
    for f in bm.faces:f.material_index=0
    c.mesh_object('sleeper crystal facets',bm,[shell]).visible_shadow=False


def build(c):
    c.opacity(c.first,1)
    c.plate(c.first,0)
    rng=random.Random(36403)
    mats=[c.principled('cavern charcoal',(.018,.035,.038),roughness=.94),
          c.principled('cavern teal',(.025,.10,.105),roughness=.74),
          c.principled('crystal side',(.055,.24,.26),roughness=.33,emission=(.025,.15,.18),strength=.3),
          c.principled('crystal light',(.12,.48,.52),roughness=.28,emission=(.04,.34,.43),strength=.7)]
    for i,mat in enumerate(mats):mineral(mat,i)
    bm=bmesh.new();bmesh.ops.create_uvsphere(bm,u_segments=48,v_segments=24,radius=8)
    for v in bm.verts:
        v.co.z=v.co.z*.65+1.1
        v.co*=rng.uniform(.97,1.03)
    c.mesh_object('continuous cave enclosure',bm,[mats[0]]).visible_shadow=False
    c.ground(z=-1.45,size=20,color=(.025,.045,.047))
    # Irregular clusters leave the frontal push-in corridor open.
    bm=bmesh.new()
    for i in range(18):
        angle=math.tau*(i+rng.uniform(-.25,.25))/18
        radius=rng.uniform(2.5,4.1)
        x,y=radius*math.cos(angle),radius*math.sin(angle)
        if y<-.6 and abs(x)<1.25:continue
        for j in range(rng.randint(2,4)):
            xx=x+rng.uniform(-.35,.35);yy=y+rng.uniform(-.3,.3)
            height=rng.uniform(1.0,3.8)
            column(bm,(xx,yy,-1.45),(xx+rng.uniform(-.45,.45),yy+rng.uniform(-.4,.4),height),rng.uniform(.12,.32),.008,2+j%2)
    for i in range(35):
        angle=math.tau*(i+rng.uniform(-.3,.3))/35;radius=rng.uniform(3.5,5)
        x,y=radius*math.cos(angle),radius*math.sin(angle)
        if y<-.6 and abs(x)<1.25:continue
        column(bm,(x,y,-1.5),(x*.94,y*.94,rng.uniform(.4,2.7)),rng.uniform(.3,.75),.05,i%2)
    c.mesh_object('irregular crystal clusters',bm,mats)
    skin(c)
    # Thin ribs define its volume without overlaying a flat teal rectangle.
    bm=bmesh.new()
    for side in (-1,1):
        points=[(side*.3,0,-.18),(side*.74,0,.18),(side*.73,0,1.75),(side*.12,0,2.35)]
        for a,b in zip(points,points[1:]):column(bm,a,b,.012,.009,0,5)
    c.mesh_object('crystal edge glints',bm,[mats[3]])
    # The enclosing growth stays at the sides, allowing the label and face to read.
    root=c.principled('mineral roots',(.07,.064,.044),roughness=.88)
    mineral(root,4)
    bm=bmesh.new()
    for side in (-1,1):
        points=[(side*1.8,.6,-1.5),(side*1.2,.2,-.2),(side*.95,.0,.55),(side*1.12,.23,1.45),(side*.85,.5,2.15),(side*1.7,.7,3.3),(side*3,1.3,4.2)]
        branch(bm,[(x*1.55,y,z) for x,y,z in points],.20,.07)
    c.mesh_object('mineral growth beside crystal',bm,[root],smooth=True)
    c.lamp((-1.0,-.1,1.7),energy=22,color=(.1,.75,1),radius=.7)
    c.lamp((1.2,.6,1.4),energy=18,color=(.25,1,.7),radius=.8)
    c.each_frame(lambda f:setattr(c.scene.eevee,'use_raytracing',False))


def keep_letter_clear(man, mail, frames, gap=.012):
    """Keep the floating label ahead of the torso until its intended absorption."""
    from mathutils.bvhtree import BVHTree
    frames=list(frames);man.bake(frames)
    body=next(o for o in man.meshes if 'head.' not in o.name)
    positions=[];report=[]
    # Snapshot the original interpolated path before adding dense corrected keys.
    matrices={f:mail.matrix(f).copy() for f in frames}
    for f in frames:
        bpy.context.scene.frame_set(f)
        obj=body.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=obj.to_mesh()
        tree=BVHTree.FromPolygons([obj.matrix_world@v.co for v in mesh.vertices],[p.vertices[:] for p in mesh.polygons]);obj.to_mesh_clear()
        matrix=matrices[f];shift=0.0
        for ix in range(9):
            for iz in range(7):
                sample=matrix@Vector((-.065+.13*ix/8,.00125,-.04+.08*iz/6))
                hit,_,_,_=tree.ray_cast(Vector((sample.x,-3,sample.z)),Vector((0,1,0)),6)
                if hit is not None:shift=min(shift,hit.y-gap-sample.y)
        pos=matrix.to_translation()+Vector((0,shift,0));positions.append((f,tuple(pos)))
        verts=[matrix@v.co+Vector((0,shift,0)) for v in mail.obj.data.vertices]
        card=BVHTree.FromPolygons(verts,[p.vertices[:] for p in mail.obj.data.polygons if p.material_index==0])
        pairs=len(tree.overlap(card));report.append({'frame':f,'forward_adjustment':shift,'triangle_pairs':pairs})
        if pairs:raise ValueError(f'letter still intersects torso at {f}: {pairs}')
    for f,pos in positions:
        # Prop.key defaults to zero rotation: retain the fitted held-card tilt.
        rotation=tuple(math.degrees(a) for a in matrices[f].to_euler('XYZ'))
        mail.key(f,pos=pos,rot=rotation,ease='linear')
    return report



def mineral(mat, kind):
    """World-space mineral grain and fine uneven surface normals."""
    nt=mat.node_tree;bs=nt.nodes.get('Principled BSDF')
    tex=nt.nodes.new('ShaderNodeTexCoord')
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=4 if kind<4 else 11
    noise.inputs['Detail'].default_value=4;noise.inputs['Roughness'].default_value=.72
    nt.links.new(tex.outputs['Object'],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    palettes=[((.009,.018,.023),(.055,.09,.10)),((.012,.045,.05),(.08,.18,.19)),
              ((.018,.07,.09),(.11,.30,.34)),((.03,.11,.14),(.18,.42,.46)),
              ((.027,.021,.013),(.14,.11,.071))]
    dark,light=palettes[kind]
    ramp.color_ramp.elements[0].position=.22;ramp.color_ramp.elements[0].color=(*dark,1)
    ramp.color_ramp.elements[1].position=.77;ramp.color_ramp.elements[1].color=(*light,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs['Color'],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.2;bump.inputs['Distance'].default_value=.025
    nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    if kind in (2,3):
        nt.links.new(ramp.outputs['Color'],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=.18 if kind==2 else .35


def branch(bm, points, radius, tip):
    """A continuous curved mineral root with smooth taper."""
    pts=[Vector(p) for p in points];prev=None;N=10;normal=Vector((1,0,0))
    for seg in range(len(pts)-1):
        a=pts[max(0,seg-1)];b=pts[seg];c=pts[seg+1];d=pts[min(len(pts)-1,seg+2)]
        for j in range(8+(seg==len(pts)-2)):
            t=j/8;p=.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t)
            tangent=(-a+c)+2*(2*a-5*b+4*c-d)*t+3*(-a+3*b-3*c+d)*t*t
            tangent.normalize();normal=(normal-tangent*normal.dot(tangent)).normalized()
            cross=tangent.cross(normal);r=radius+(tip-radius)*(seg+t)/(len(pts)-1)
            ring=[bm.verts.new(p+r*(normal*math.cos(math.tau*i/N)+cross*math.sin(math.tau*i/N))) for i in range(N)]
            if prev:
                for i in range(N):bm.faces.new((prev[i],prev[(i+1)%N],ring[(i+1)%N],ring[i]))
            else:bm.faces.new(tuple(reversed(ring)))
            prev=ring
    bm.faces.new(tuple(prev))


def glow_material(c,name,color,strength):
    mat=c.principled(name,color,roughness=.6,emission=color,strength=strength)
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0,0,0,1)
    return mat


def wire(c,name,paths,radius,material):
    """Round filaments, with frame-exact shape keys for reproducible motion."""
    N=5;first=min(paths);samples=len(paths[first]);faces=[]
    for j in range(samples-1):
        for i in range(N):faces.append((j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i))
    def coords(path):
        out=[];normal=Vector((0,1,0))
        for j,p in enumerate(path):
            tangent=path[min(j+1,len(path)-1)]-path[max(j-1,0)]
            tangent.normalize();normal=normal-tangent*normal.dot(tangent)
            if normal.length<.001:normal=tangent.cross(Vector((1,0,0)))
            normal.normalize();cross=tangent.cross(normal)
            out.extend(p+radius*(normal*math.cos(math.tau*i/N)+cross*math.sin(math.tau*i/N)) for i in range(N))
        return out
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(coords(paths[first]),[],faces);mesh.materials.append(material)
    ob=bpy.data.objects.new(name,mesh);c.scene.collection.objects.link(ob);ob.visible_shadow=False
    ob.shape_key_add(name='Basis')
    for f,path in paths.items():
        key=ob.shape_key_add(name=str(f))
        for v,p in zip(key.data,coords(path)):v.co=p
        for tick,value in [(f-1,0),(f,1),(f+1,0)]:key.value=value;key.keyframe_insert('value',frame=tick)
    return ob


def electrical(c,frames):
    """Brief branching blue discharges wrap the front surface of the crystal."""
    frames=list(frames)
    for strand in range(2):
        mat=glow_material(c,f'crystal electrical arc {strand}',(.08,.25,1),4)
        paths={};forks={}
        for f in frames:
            rng=random.Random(8300+strand*101+f//2);path=[]
            for j in range(29):
                t=j/28;x=-.68+1.36*t
                z=.63+strand*.55+.10*math.sin(t*8+f*.19)+rng.uniform(-.045,.045)
                y=-.51*math.sqrt(max(.1,1-(x/.76)**2))-.012
                path.append(Vector((x,y,z)))
            paths[f]=path
            base=path[12];forks[f]=[base+Vector((t*.23,-.025*math.sin(t*3),t*.24+.025*math.sin(t*14+f))) for t in [j/10 for j in range(11)]]
        objects=[wire(c,f'crystal arc {strand}',paths,.0023,mat),wire(c,f'crystal arc fork {strand}',forks,.0014,mat)]
        for f in frames:
            active=(f+strand*3)%8<3
            for ob in objects:ob.hide_render=not active;ob.keyframe_insert('hide_render',frame=f)
            emission=mat.node_tree.nodes['Principled BSDF'].inputs['Emission Strength']
            emission.default_value=2+2*abs(math.sin(f*.7+strand*1.9));emission.keyframe_insert('default_value',frame=f)
    lamp=c.lamp((0,-.7,1.3),energy=0,color=(.10,.25,1),radius=.9)
    for f in frames:lamp.key(f,energy=(5+12*abs(math.sin(f*.71))) if any((f+i*3)%8<3 for i in range(2)) else 0)


def ripples(c,mail,frames=range(12,27)):
    """Brief rings around the entry point, fading as Jerry withdraws."""
    frames=list(frames);mat=bpy.data.materials.new('crystal entry rings');mat.use_nodes=True
    nt=mat.node_tree;nt.nodes.clear()
    tr=nt.nodes.new('ShaderNodeBsdfTransparent');em=nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value=(.08,.35,.55,1);em.inputs['Strength'].default_value=1.8
    mix=nt.nodes.new('ShaderNodeMixShader');out=nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(tr.outputs[0],mix.inputs[1]);nt.links.new(em.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],out.inputs['Surface'])
    mat.surface_render_method='BLENDED'
    for f in frames:
        mix.inputs[0].default_value=1-(f-frames[0])/(frames[-1]-frames[0]);mix.inputs[0].keyframe_insert('default_value',frame=f)
    for ring in range(3):
        paths={}
        for f in frames:
            p=mail.point(min(f,16),'grip');center=Vector((.708,p.y,p.z))
            r=.018+.010*ring+.002*(f-frames[0]);phase=(f-frames[0])*.12
            path=[]
            for j in range(41):
                t=math.tau*j/40;rr=r*(1+.08*math.sin(5*t+phase))
                path.append(center+Vector((.018*math.sin(t*3+phase),rr*math.cos(t),rr*math.sin(t))))
            paths[f]=path
        ob=wire(c,f'entry ripple {ring}',paths,.0009,mat)
        for f,hidden in [(0,True),(frames[0],False),(frames[-1]+1,True)]:
            ob.hide_render=hidden;ob.keyframe_insert('hide_render',frame=f)



def polish_shell(mat):
    """Shaded, mottled lower mineral instead of a flat emissive fill."""
    nt=mat.node_tree;old=next(n for n in nt.nodes if n.type=='EMISSION')
    links=[link.to_socket for link in old.outputs[0].links];nt.nodes.remove(old)
    bs=nt.nodes.new('ShaderNodeBsdfPrincipled');bs.inputs['Roughness'].default_value=.28
    bs.inputs['Metallic'].default_value=.12;bs.inputs['Emission Color'].default_value=(.015,.07,.10,1);bs.inputs['Emission Strength'].default_value=.3
    coord=nt.nodes.new('ShaderNodeTexCoord');noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=5;noise.inputs['Detail'].default_value=3
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.018,.09,.13,1);ramp.color_ramp.elements[1].color=(.06,.26,.31,1)
    nt.links.new(coord.outputs['Object'],noise.inputs['Vector']);nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs['Color'],bs.inputs['Base Color'])
    for target in links:nt.links.new(bs.outputs[0],target)

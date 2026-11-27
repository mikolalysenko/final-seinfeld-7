"""The altar pavilion in world space: stone rings, curved ribs and a cold light shaft.

Used where the original moving plate cannot be cleaned without visible erasure.
The characters and architecture share depth, illumination and camera perspective.
"""
import math
import random


def sky(f, ff7, cut):
    import numpy as np
    y,x=np.mgrid[:224,:320].astype(float)
    light=np.exp(-((x-160)/130)**2-((y-20)/180)**2)
    return np.stack((3+light*5,7+light*13,18+light*28),axis=-1)


def tube(bm, a, b, radius, end=None, material=0, segments=12):
    import bmesh
    from mathutils import Vector, Matrix
    a,b=Vector(a),Vector(b);d=b-a
    mx=Matrix.Translation((a+b)/2)@d.to_track_quat('Z','Y').to_matrix().to_4x4()
    faces=set(bm.faces)
    vertices=bmesh.ops.create_cone(bm,cap_ends=True,segments=segments,radius1=radius,
                                  radius2=radius if end is None else end,depth=d.length)['verts']
    for v in vertices:v.co=mx@v.co
    for face in set(bm.faces)-faces:face.material_index=material;face.smooth=True


def ring(bm, radius, z, thickness, material=0):
    for i in range(96):
        a=i*math.tau/96;b=(i+1)*math.tau/96
        tube(bm,(radius*math.cos(a),radius*math.sin(a),z),
             (radius*math.cos(b),radius*math.sin(b),z),thickness,material=material,segments=8)


def stone(c, name, colors):
    m=c.principled(name,colors[0],roughness=.68)
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=2.8
    noise.inputs['Detail'].default_value=4.5
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    for element,color in zip(ramp.color_ramp.elements,colors):element.color=(*color,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.2;bump.inputs['Distance'].default_value=.035
    nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
    return m


def build(c):
    import bmesh
    dark=stone(c,'altar slate',((.025,.036,.055),(.13,.16,.20)))
    pale=stone(c,'altar carved stone',((.04,.05,.065),(.12,.15,.18)))
    edge=c.principled('altar silver inlay',(.26,.34,.39),roughness=.32,metallic=.4)
    crystal=c.principled('pale blue crystal',(.045,.085,.14),roughness=.4,metallic=.12,
                         emission=(.025,.06,.10),strength=.2)
    bm=bmesh.new()
    # A raised circular dais, with radial seams rather than a flat painted slab.
    tube(bm,(0,0,-1.6),(0,0,-.4),1.6,material=0,segments=48)
    tube(bm,(0,0,-.42),(0,0,0),3.35,material=0,segments=96)
    for r in (.95,2.1,3.25):ring(bm,r,.002,.014,2)
    for i in range(16):
        a=i*math.tau/16
        tube(bm,(.95*math.cos(a),.95*math.sin(a),.003),(3.25*math.cos(a),3.25*math.sin(a),.003),.008,material=2,segments=6)
    # Railing interrupted at the stair entrance, with the original pavilion's pointed caps.
    for i in range(16):
        a=i*math.tau/16
        if math.sin(a)<-.85:continue
        x,y=3.1*math.cos(a),3.1*math.sin(a)
        tube(bm,(x,y,0),(x,y,.92),.095,material=1)
        tube(bm,(x,y,.92),(x,y,1.16),.14,0,1)
        b=(i+1)*math.tau/16
        if math.sin(b)<-.85:continue
        for z in (.28,.7):tube(bm,(x,y,z),(3.1*math.cos(b),3.1*math.sin(b),z),.047,material=1)
    # Tall curved stone ribs around the descending figure; the crown opens onto light.
    for i in range(6):
        a=i*math.tau/6
        path=[(3.8,0),(3.8,3.0),(3.7,5.3),(3.2,7.2),(2.35,8.8),(1.25,10.5)]
        for (r0,z0),(r1,z1) in zip(path,path[1:]):
            tube(bm,(r0*math.cos(a),r0*math.sin(a),z0),(r1*math.cos(a),r1*math.sin(a),z1),.22,material=0)
        tube(bm,(1.25*math.cos(a),1.25*math.sin(a),10.5),(.8*math.cos(a),.8*math.sin(a),11.5),.19,.025,3)
    ring(bm,3.2,7.2,.045,0)
    c.mesh_object('altar pavilion',bm,[dark,pale,edge,crystal])
    # Distant crystalline walls behind the open arches, deliberately outside the action.
    bm=bmesh.new();rng=random.Random(1042)
    for i in range(18):
        a=i*math.tau/18;r=rng.uniform(24,32)
        x,y=r*math.cos(a),r*math.sin(a)
        h=rng.uniform(16,35)
        tube(bm,(x,y,-6),(x+rng.uniform(-1,1),y,h),rng.uniform(2.2,3.8),.12,i%2,segments=5)
    c.mesh_object('distant crystal cavern',bm,[dark,crystal])
    # Transparent emission curtains place the shaft behind and around the figures.
    # They have world-space noise and cannot create a screen-space erasure boundary.
    m=c.principled('cold light shaft',(.13,.37,.38),alpha=.12)
    m.use_transparent_shadow=False
    nt=m.node_tree;nt.nodes.clear()
    coord=nt.nodes.new('ShaderNodeTexCoord');stretch=nt.nodes.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=(3,3,.025);nt.links.new(coord.outputs['Object'],stretch.inputs[0])
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=3;noise.inputs['Detail'].default_value=2
    nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    amount=nt.nodes.new('ShaderNodeMath');amount.operation='MULTIPLY';amount.inputs[1].default_value=.045
    nt.links.new(noise.outputs['Fac'],amount.inputs[0])
    emission=nt.nodes.new('ShaderNodeEmission');emission.inputs['Color'].default_value=(.28,.75,.72,1);emission.inputs['Strength'].default_value=2
    clear=nt.nodes.new('ShaderNodeBsdfTransparent');mix=nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(amount.outputs[0],mix.inputs[0]);nt.links.new(clear.outputs[0],mix.inputs[1]);nt.links.new(emission.outputs[0],mix.inputs[2])
    output=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(mix.outputs[0],output.inputs['Surface'])
    bm=bmesh.new()
    for i in range(32):
        a=i*math.tau/32;b=(i+1)*math.tau/32
        bm.faces.new([bm.verts.new((r*math.cos(t),r*math.sin(t),z)) for t,z,r in ((a,.015,1.8),(b,.015,1.8),(b,13,.65),(a,13,.65))])
    shaft=c.mesh_object('light shaft volume',bm,[m]);shaft.visible_shadow=False
    c.lamp((0,0,11.5),energy=1800,color=(.6,1,1),radius=1.0,kind='SPOT',target=(0,0,0),spot=34)
    # A luminous crown reads in the upward view without a screen-aligned white patch.
    bm=bmesh.new();ring(bm,.72,11.65,.12)
    glow=c.principled('skylight',(.3,.65,.7),emission=(.5,1,1),strength=5)
    c.mesh_object('skylight aperture',bm,[glow])
    # The light is beyond the entire fall, so it silhouettes him without hiding
    # him behind an opaque disc in the middle of the camera's path.
    bm=bmesh.new();tube(bm,(0,0,70),(0,0,70.02),9,segments=64)
    c.mesh_object('light beyond the crown',bm,[glow])
    # Deep water surrounding the dais catches blue-green light.
    water=c.ground(z=-1.3,size=200,color=(.01,.05,.08))
    bs=water.data.materials[0].node_tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value=.65;bs.inputs['Metallic'].default_value=0
    bs.inputs['Specular IOR Level'].default_value=.12
    nt=water.data.materials[0].node_tree
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=60
    noise.inputs['Detail'].default_value=3
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=(.004,.025,.032,1)
    ramp.color_ramp.elements[1].color=(.025,.10,.12,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12
    bump.inputs['Distance'].default_value=.06
    nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
    c.each_frame(lambda f:setattr(c.scene.eevee,'use_raytracing',False))

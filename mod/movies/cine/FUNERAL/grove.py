"""A continuous authored lake and crystal grove, in the actors' world space.

No erased source pixels: the water, shoreline, trees and actors share the camera.
The surface is transparent enough to retain Susan's silhouette as she is lowered.
"""
import math
import random


def sky(f, ff7, cut):
    import numpy as np
    y, x = np.mgrid[:224, :320].astype(float)
    glow = np.exp(-((x-175)/160)**2-((y-45)/105)**2)
    return np.stack((8+10*glow+y*.01, 16+22*glow+y*.018, 34+34*glow+y*.03), axis=-1)


def column(bm, start, end, radius, tip, material=0):
    import bmesh
    from mathutils import Vector, Matrix
    a,b=Vector(start),Vector(end)
    d=b-a
    mx=Matrix.Translation((a+b)/2)@d.to_track_quat('Z','Y').to_matrix().to_4x4()
    faces=set(bm.faces)
    verts=bmesh.ops.create_cone(bm,cap_ends=True,segments=6,radius1=radius,radius2=tip,depth=d.length)['verts']
    for v in verts:v.co=mx@v.co
    for face in set(bm.faces)-faces:face.material_index=material


def lake(c):
    import bmesh
    # Quiet blue water with shallow ripples: actual world-space depth and occlusion.
    water=c.principled('lake surface',(.025,.10,.19),roughness=.8)
    water.surface_render_method='BLENDED'
    water.use_transparent_shadow=False
    nt=water.node_tree;nt.nodes.clear()
    coord=nt.nodes.new('ShaderNodeTexCoord')
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.noise_dimensions='4D'
    noise.inputs['Scale'].default_value=3.8
    noise.inputs['Detail'].default_value=2.5
    noise.inputs['W'].default_value=0
    noise.inputs['W'].keyframe_insert('default_value',frame=2)
    noise.inputs['W'].default_value=.65
    noise.inputs['W'].keyframe_insert('default_value',frame=269)
    stretch=nt.nodes.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=(.8,2.5,1)
    nt.links.new(coord.outputs['Object'],stretch.inputs[0])
    nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=(.018,.07,.14,1)
    ramp.color_ramp.elements[1].color=(.04,.15,.25,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0])
    tint=nt.nodes.new('ShaderNodeEmission')
    nt.links.new(ramp.outputs[0],tint.inputs['Color'])
    transparent=nt.nodes.new('ShaderNodeBsdfTransparent')
    mix=nt.nodes.new('ShaderNodeMixShader');mix.inputs[0].default_value=.3
    nt.links.new(transparent.outputs[0],mix.inputs[1]);nt.links.new(tint.outputs[0],mix.inputs[2])
    output=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(mix.outputs[0],output.inputs['Surface'])
    bm=bmesh.new()
    bmesh.ops.create_grid(bm,x_segments=1,y_segments=1,size=70)
    surface=c.mesh_object('continuous lake surface',bm,[water])
    surface.visible_shadow=False
    bed=c.ground(z=-.72,size=140,color=(.018,.064,.12))
    mat=bed.data.materials[0]
    nt=mat.node_tree; bs=nt.nodes.get('Principled BSDF')
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=6
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color=(.012,.035,.065,1)
    ramp.color_ramp.elements[1].color=(.035,.11,.19,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0])
    nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])


def grove(c):
    import bmesh
    rng=random.Random(364)
    mats=[c.principled('crystal bark',(.18,.27,.34),roughness=.55),
          c.principled('pale crystal',(.30,.52,.62),roughness=.3,emission=(.07,.18,.24),strength=.35),
          c.principled('crystal tip',(.52,.71,.78),roughness=.28,emission=(.18,.33,.42),strength=.4)]
    bm=bmesh.new()
    # Shore ring entirely outside the actors' shallows, continuous behind every camera angle.
    for i in range(56):
        a=math.tau*i/56
        radius=rng.uniform(8,13)
        x,y=radius*math.cos(a),radius*math.sin(a)
        h=rng.uniform(3,7)
        base=(x,y,-.4);top=(x+rng.uniform(-.4,.4),y+rng.uniform(-.4,.4),h)
        column(bm,base,top,rng.uniform(.18,.34),.035,0)
        for j in range(4):
            z=h*(.35+j*.14)
            az=a+j*2.4
            end=(x+math.cos(az)*(h-z)*.8,y+math.sin(az)*(h-z)*.8,z+.7)
            column(bm,(x,y,z),end,.12,.015,1)
            column(bm,end,(end[0]+.12,end[1]-.1,end[2]+rng.uniform(.6,1.8)),.19,0,2)
    c.mesh_object('pale branching crystal grove',bm,mats)


def build(c):
    # Screen-space ray tracing is unstable with the overlapping transparent
    # water and rigged figures on Metal. Direct shared lighting is sufficient.
    c.each_frame(lambda f: setattr(c.scene.eevee, 'use_raytracing', False))
    lake(c)
    grove(c)


def caustics(x, y, t):
    """Slowly travelling irregular wave intersections; no regular spoke pattern."""
    import numpy as np
    rng=np.random.default_rng(364)
    phase=np.zeros_like(x)
    for _ in range(8):
        angle=rng.uniform(0,math.tau);freq=rng.uniform(.016,.055)
        phase+=np.sin(x*math.cos(angle)*freq+y*math.sin(angle)*freq+rng.uniform(0,math.tau)+t*rng.uniform(-.09,.09))
    return np.exp(-np.abs(phase)*2.5)


def underwater(f, ff7, cut):
    """Soft surface caustics and shafts of light, without source silhouettes."""
    import numpy as np
    y,x=np.mgrid[:224,:320].astype(float)
    t=(f-270)/15
    dx=x-140;dy=y+28
    halo=np.exp(-((dx/200)**2+(dy/290)**2)*1.8)
    rng=np.random.default_rng(270)
    shafts=np.zeros_like(x)
    for _ in range(12):
        slope=rng.uniform(-1.4,1.4)
        center=rng.uniform(80,200)+slope*y
        width=rng.uniform(12,35)+y*.04
        warp=np.sin(y*.012+t*.06+rng.uniform(0,6))*12
        shafts+=np.exp(-((x-center+warp)/width)**2)*rng.uniform(.01,.04)
    shafts*=np.exp(-y/240)
    ripple=caustics(x,y,t)*np.exp(-y/100)*.14
    light=np.clip(halo+shafts+ripple,0,1.15)
    return np.stack((8+light*95,25+light*140,60+light*158),axis=-1)


def deep(f, ff7, cut):
    """Unbroken deep blue with faint suspended motes, and a full-frame fade."""
    import numpy as np
    y,x=np.mgrid[:224,:320].astype(float)
    halo=np.exp(-((x-160)/160)**2-((y-108)/140)**2)
    t=(f-360)/15
    light=halo+caustics(x,y,t)*.08
    rgb=np.stack((4+light*10,14+light*40,35+light*66),axis=-1)
    rng=np.random.default_rng(541)
    for _ in range(24):
        px,py=rng.uniform(0,320),rng.uniform(0,224)
        py=(py-t*.8)%224
        mote=np.exp(-((x-px)**2+(y-py)**2)/3)*rng.uniform(3,9)
        rgb+=mote[...,None]*np.array([.3,.65,1])
    fade=np.interp(f,[455,470,480,490,500,510,520,530,536],[1,.82,.64,.46,.30,.155,.067,.015,0])
    return rgb*fade

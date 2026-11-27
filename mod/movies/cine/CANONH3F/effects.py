"""Window glass, incoming shells and a volumetric blast in the office's 3D space."""
import math,random
import bpy
from mathutils import Vector
from geometry import mat,mesh,tube,ellipsoid,cube,emission


def smooth(t):
    t=max(0,min(1,t));return t*t*(3-2*t)


def sky(c):
    nt=c.world.node_tree;bg=nt.nodes['Background'];tex=nt.nodes.new('ShaderNodeTexCoord');noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=2.4;noise.inputs['Detail'].default_value=3
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.005,.012,.017,1);ramp.color_ramp.elements[1].color=(.025,.037,.042,1)
    nt.links.new(tex.outputs['Normal'],noise.inputs['Vector']);nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs['Color'],bg.inputs['Color'])
    mist=bpy.data.materials.new('city atmospheric depth');mist.use_nodes=True;nt=mist.node_tree;nt.nodes.clear();v=nt.nodes.new('ShaderNodeVolumePrincipled');v.inputs['Density'].default_value=.018;v.inputs['Color'].default_value=(.13,.20,.22,1);v.inputs['Emission Color'].default_value=(.025,.044,.05,1);v.inputs['Emission Strength'].default_value=.04;out=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(v.outputs[0],out.inputs['Volume']);cube('city haze',(0,-12,-1),(40,20,16),mist)


def projectiles(c,shot):
    core=emission('shell hot core',(1,.83,.38),7);trail=emission('shell yellow trail',(1,.39,.035),3)
    flights=[(-2.8,2.7,-19,.009,.12,-.005),(1.2,2.15,-24,-.004,.145,-.002),(-.4,3.15,-28,.002,.17,-.007),(3.2,2.6,-16,-.006,.105,-.003),(-1.7,1.95,-21,.003,.13,.001),(.6,2.85,-31,.001,.19,-.006),(2.2,2.35,-18,-.008,.115,-.002),(-3.8,3,-26,.007,.16,-.004)]
    for i,(x,z,y,vx,vy,vz) in enumerate(flights):
        root=bpy.data.objects.new('incoming shell '+str(i),None);c.scene.collection.objects.link(root)
        ob=ellipsoid('shell nose',(0,0,0),(.025,.07,.025),core);ob.parent=root
        ob=tube('shell taper',[(0,-1.15,0),(0,-.35,0),(0,0,0)],[.001,.020,.028],trail,12);ob.parent=root
        for f in range(c.first,c.last+1):
            root.location=(x+vx*f,y+vy*f,z+vz*f)
            root.rotation_mode='QUATERNION';root.rotation_quaternion=Vector((0,1,0)).rotation_difference(Vector((vx,vy,vz)).normalized())
            root.scale=(1,1,1) if f<141 else (0,0,0)
            root.keyframe_insert('location',frame=f);root.keyframe_insert('scale',frame=f)
    glass=bpy.data.materials.new('thin window glass');glass.use_nodes=True;nt=glass.node_tree;nt.nodes.clear();trans=nt.nodes.new('ShaderNodeBsdfTransparent');trans.inputs['Color'].default_value=(.94,.98,1,1);out=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(trans.outputs[0],out.inputs['Surface']);glass.surface_render_method='BLENDED'
    for x in (-2.8,0,2.8):
        pane=mesh('office window glass',[(x-1.24,-2.21,.39),(x+1.24,-2.21,.39),(x+1.24,-2.21,2.84),(x-1.24,-2.21,2.84)],[(0,1,2,3)],glass)
        if shot==6:
            for f,on in [(136,False),(140,False),(141,True),(188,True)]:pane.hide_render=on;pane.keyframe_insert('hide_render',frame=f)


def fire_material(index):
    m=bpy.data.materials.new('blast volume '+str(index));m.use_nodes=True;nt=m.node_tree;nt.nodes.clear()
    co=nt.nodes.new('ShaderNodeTexCoord');noise=nt.nodes.new('ShaderNodeTexNoise');noise.noise_dimensions='4D';noise.inputs['Scale'].default_value=5;noise.inputs['Detail'].default_value=4;nt.links.new(co.outputs['Generated'],noise.inputs['Vector'])
    edge=nt.nodes.new('ShaderNodeVectorMath');edge.operation='DISTANCE';edge.inputs[1].default_value=(.5,.5,.5);nt.links.new(co.outputs['Generated'],edge.inputs[0])
    fall=nt.nodes.new('ShaderNodeMapRange');fall.clamp=True;fall.inputs['From Min'].default_value=.22;fall.inputs['From Max'].default_value=.5;fall.inputs['To Min'].default_value=1;fall.inputs['To Max'].default_value=0;nt.links.new(edge.outputs['Value'],fall.inputs['Value'])
    pockets=nt.nodes.new('ShaderNodeMapRange');pockets.clamp=True;pockets.inputs['From Min'].default_value=.38;pockets.inputs['From Max'].default_value=.66;nt.links.new(noise.outputs['Fac'],pockets.inputs['Value'])
    density=nt.nodes.new('ShaderNodeMath');density.operation='MULTIPLY';nt.links.new(fall.outputs[0],density.inputs[0]);nt.links.new(pockets.outputs[0],density.inputs[1])
    energy=nt.nodes.new('ShaderNodeMath');energy.operation='MULTIPLY';energy.inputs[1].default_value=5;nt.links.new(density.outputs[0],energy.inputs[0])
    colour=nt.nodes.new('ShaderNodeValToRGB');r=colour.color_ramp;r.elements[0].position=.3;r.elements[0].color=(.8,.035,.002,1);r.elements[1].position=.72;r.elements[1].color=(1,.9,.55,1);r.elements.new(.52).color=(1,.27,.015,1);nt.links.new(noise.outputs['Fac'],colour.inputs[0])
    volume=nt.nodes.new('ShaderNodeVolumePrincipled');volume.inputs['Color'].default_value=(.16,.065,.02,1);nt.links.new(density.outputs[0],volume.inputs['Density']);nt.links.new(energy.outputs[0],volume.inputs['Emission Strength']);nt.links.new(colour.outputs[0],volume.inputs['Emission Color'])
    out=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(volume.outputs[0],out.inputs['Volume'])
    return m,noise


def blast(c,lights):
    for i,(x,y,z) in enumerate([(-1.4,-2.5,1.9),(1.4,-2.5,1.4),(0,-3,1.5),(-2.3,-2.5,2.8),(2.3,-2.5,2.6)]):
        material,noise=fire_material(i);cloud=cube('expanding blast '+str(i),(x,y,z),(1,1,1),material)
        for f in range(136,189):
            t=max(0,f-139-i*.7);r=.01+.11*t
            cloud.location=(x,y+t*.16,z+.022*t);cloud.scale=(2*r,2*r,1.8*r);cloud.hide_render=f<139
            cloud.keyframe_insert('location',frame=f);cloud.keyframe_insert('scale',frame=f);cloud.keyframe_insert('hide_render',frame=f)
            noise.inputs['W'].default_value=i*.8+f*.11;noise.inputs['W'].keyframe_insert('default_value',frame=f)
    for f in range(136,189):
        lights['night window'].data.energy=28+2400*smooth((f-138)/14)
        lights['night window'].data.color=(1,.46,.12)
        lights['night window'].data.keyframe_insert('energy',frame=f);lights['night window'].data.keyframe_insert('color',frame=f)
        lights['office softbox'].data.energy=32*(1-.8*smooth((f-138)/6));lights['office softbox'].data.keyframe_insert('energy',frame=f)
    for f,value in [(136,0),(143,0),(151,.08),(160,.65),(169,.96),(176,1),(188,1)]:c.flash(f,value,ease='smooth')
    glass=bpy.data.materials.new('thin reflective glass shards');glass.use_nodes=True;nt=glass.node_tree;nt.nodes.clear();trans=nt.nodes.new('ShaderNodeBsdfTransparent');trans.inputs[0].default_value=(.92,.97,1,1);shine=nt.nodes.new('ShaderNodeBsdfAnisotropic');shine.inputs['Color'].default_value=(.65,.8,.85,1);shine.inputs['Roughness'].default_value=.08;mix=nt.nodes.new('ShaderNodeMixShader');mix.inputs[0].default_value=.14;nt.links.new(trans.outputs[0],mix.inputs[1]);nt.links.new(shine.outputs[0],mix.inputs[2]);out=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(mix.outputs[0],out.inputs['Surface']);glass.surface_render_method='BLENDED';rng=random.Random(364)
    for i in range(64):
        side=-1 if i%2 else 1;x=side*rng.uniform(.65,2.8);z=rng.uniform(.5,2.8);size=rng.uniform(.025,.09)
        shard=mesh('window shard '+str(i),[(-size,0,-size*.4),(size,0,-size*.5),(size*.2,0,size)],[(0,1,2)],glass)
        shard.visible_shadow=False
        velocity=Vector((side*rng.uniform(.2,.9),rng.uniform(2,5),rng.uniform(.3,2)))
        for f in range(136,189):
            t=max(0,(f-141)/15);shard.location=Vector((x,-2.15,z))+velocity*t+Vector((0,0,-2*t*t));shard.rotation_euler=(t*(i+1),t*(i%7),t*(i%5));shard.hide_render=f<141 or shard.location.z<0
            shard.keyframe_insert('location',frame=f);shard.keyframe_insert('rotation_euler',frame=f);shard.keyframe_insert('hide_render',frame=f)

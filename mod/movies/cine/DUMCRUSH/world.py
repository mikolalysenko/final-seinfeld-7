"""The clinic ravine and wooden walkway, built with the cast in one 3D world."""
import math
import random


def sky(f, ff7, cut):
    import numpy as np
    y,x=np.mgrid[:224,:320].astype(float)
    cloud=(np.sin(x*.027+y*.013)+np.sin(x*.009-y*.031))*.5
    return np.stack((78+y*.13+cloud*7,108+y*.09+cloud*7,115+y*.08+cloud*6),axis=-1)


def stream(f, ff7, cut):
    import numpy as np
    y,x=np.mgrid[:224,:320].astype(float)
    dx=(x-155)/150;dy=(y-112)/105
    r=np.sqrt(dx*dx+dy*dy);a=np.arctan2(dy,dx)
    t=(f-225)/15
    q=a-r*2.2+t*.13
    u=r*np.cos(q);v=r*np.sin(q)
    cloud=np.zeros_like(r);rng=np.random.default_rng(347)
    for i in range(12):
        freq=rng.uniform(3,38);angle=rng.uniform(0,math.tau)
        cloud+=np.sin(u*math.cos(angle)*freq+v*math.sin(angle)*freq+rng.uniform(0,6)+t*rng.uniform(-.1,.1))/(1+i*.15)
    cloud=np.clip(.5+cloud*.11,0,1)
    glow=np.exp(-r*r*.8)
    rgb=np.stack((12+cloud*65+glow*16,60+cloud*145+glow*25,32+cloud*100+glow*20),axis=-1)
    return np.clip(rgb,0,255)*np.clip((346-f)/31,0,1)


def wood(c):
    m=c.principled('weathered walkway wood',(.22,.12,.055),roughness=.9)
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
    tex=nt.nodes.new('ShaderNodeTexCoord');stretch=nt.nodes.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=(2,35,8)
    nt.links.new(tex.outputs['Generated'],stretch.inputs[0])
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=3
    nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.075,.035,.012,1);ramp.color_ramp.elements[1].color=(.31,.19,.095,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    return m


def box(c, size, mat, name="block"):
    import bmesh
    from mathutils import Matrix
    bm=bmesh.new();bmesh.ops.create_cube(bm,size=1,matrix=Matrix.Diagonal((*size,1)))
    return c.mesh_object(name,bm,[mat]),{}


def plank(c, mat):return box(c,(2.1,.43,.11),mat,name='walkway plank')


def clinic(c):
    import bmesh
    from props import _slab
    bm=bmesh.new()
    walls=c.principled('clinic pale plaster',(.57,.49,.31),roughness=.9)
    roof=c.principled('clinic old red roof',(.26,.075,.04),roughness=.9)
    dark=c.principled('clinic windows',(.025,.045,.035),roughness=.9)
    sign=c.principled('clinic sign',(.7,.64,.46),roughness=.9)
    red=c.principled('clinic cross',(.42,.045,.018),roughness=.9)
    _slab(bm,(0,0,1.35),(3.4,2.7,2.7),0)
    for side in (-1,1):
        # Two pitched roof slopes with shared ridge and eaves.
        vs=[bm.verts.new(p) for p in ((0,-1.55,3.7),(0,1.55,3.7),(side*2,1.55,2.65),(side*2,-1.55,2.65))]
        bm.faces.new(vs).material_index=1
    _slab(bm,(0,-1.36,.92),(.8,.04,1.84),2)
    for x in (-1.15,1.15):_slab(bm,(x,-1.37,1.5),(.55,.05,.7),2)
    _slab(bm,(0,-1.40,2.25),(.7,.06,.55),3)
    _slab(bm,(0,-1.44,2.25),(.13,.03,.42),4)
    _slab(bm,(0,-1.44,2.25),(.43,.03,.13),4)
    return c.mesh_object('clinic',bm,[walls,roof,dark,sign,red]),{}


def palm(c, x, y, mat, leaves, seed):
    import bmesh
    from props import _tube
    rng=random.Random(seed);bm=bmesh.new();h=rng.uniform(3,5.5)
    _tube(bm,(x,y,0),(x+.35,y+.15,h),.12,0,seg=7)
    for i in range(7):
        a=i*math.tau/7
        p=(x+.35,y+.15,h)
        end=(p[0]+math.cos(a)*1.5,p[1]+math.sin(a)*1.5,h-.65)
        mid=(p[0]+math.cos(a)*.7,p[1]+math.sin(a)*.7,h+.1)
        cross=(-math.sin(a)*.22,math.cos(a)*.22,0)
        face=bm.faces.new([bm.verts.new(v) for v in (p,(mid[0]+cross[0],mid[1]+cross[1],mid[2]),end,(mid[0]-cross[0],mid[1]-cross[1],mid[2]))]);face.material_index=1
    c.mesh_object('ravine palm',bm,[mat,leaves])


def stone(c):
    mat=c.principled('weathered ravine strata',(.22,.15,.075),roughness=.92)
    nt=mat.node_tree;bs=nt.nodes.get('Principled BSDF')
    coord=nt.nodes.new('ShaderNodeTexCoord');stretch=nt.nodes.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=(3,3,24);nt.links.new(coord.outputs['Generated'],stretch.inputs[0])
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=3;noise.inputs['Detail'].default_value=4
    nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.065,.045,.022,1);ramp.color_ramp.elements[1].color=(.35,.24,.12,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.3;bump.inputs['Distance'].default_value=.08
    nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs[0],bs.inputs['Normal'])
    return mat


def bank(c, size, mat, grass, seed=280):
    import bmesh
    rng=random.Random(seed);bm=bmesh.new();rings=[];n=40
    for j,z in enumerate((0,-.15,-.4,-.8,-1.3,-2,-3,-4.5,-6.5,-9,-12)):
        ring=[]
        for k in range(n):
            a=k*math.tau/n;co=math.cos(a);si=math.sin(a)
            scale=1+rng.uniform(-.025,.025)+(.035 if j%2 else 0)
            x=math.copysign(abs(co)**.35,co)*size[0]*.5*scale
            y=math.copysign(abs(si)**.35,si)*size[1]*.5*scale
            ring.append(bm.verts.new((x,y,z*size[2]/12+(rng.uniform(-.05,.05) if j else 0))))
        rings.append(ring)
    bm.faces.new(rings[0]).material_index=1
    for a,b in zip(rings,rings[1:]):
        for k in range(n):bm.faces.new((a[k],b[k],b[(k+1)%n],a[(k+1)%n]))
    return c.mesh_object('layered ravine bank',bm,[mat,grass]),{}


def tree(c,x,y,seed):
    import bmesh
    from mathutils import Vector
    from props import _tube
    rng=random.Random(seed);bm=bmesh.new();h=rng.uniform(2.8,4.8)
    trunk=c.principled('jungle tree bark',(.15,.075,.028),roughness=.95)
    leaves=[c.principled('jungle foliage',color,roughness=.9) for color in ((.035,.12,.018),(.06,.20,.025),(.10,.25,.045))]
    _tube(bm,(x,y,0),(x,y,h),.15,0,seg=7)
    for i in range(6):
        a=i*math.tau/6;center=Vector((x+math.cos(a)*.8,y+math.sin(a)*.8,h+rng.uniform(-.3,.7)))
        _tube(bm,(x,y,h*.65),center,.055,0,seg=6)
        verts=bmesh.ops.create_icosphere(bm,subdivisions=2,radius=rng.uniform(.85,1.2))['verts']
        for v in verts:
            v.co.z*=.65;v.co+=center
            for face in v.link_faces:face.material_index=1+i%3
    c.mesh_object('jungle canopy',bm,[trunk,*leaves])


def mist(c,size,density,color):
    import bmesh
    from mathutils import Matrix
    mat=c.principled('ravine haze',color)
    nt=mat.node_tree;nt.nodes.clear()
    volume=nt.nodes.new('ShaderNodeVolumeScatter');volume.inputs['Color'].default_value=(*color,1);volume.inputs['Density'].default_value=density
    output=nt.nodes.new('ShaderNodeOutputMaterial');nt.links.new(volume.outputs[0],output.inputs['Volume'])
    bm=bmesh.new();bmesh.ops.create_cube(bm,size=1,matrix=Matrix.Diagonal((*size,1)))
    return c.mesh_object('ravine haze',bm,[mat]),{}


def build(c, offset=0, collapse=False):
    woodmat=wood(c)
    rock=stone(c)
    grass=c.principled('bank grass',(.09,.17,.045),roughness=.95)
    for y in (12,-36):
        base=c.prop(bank,name=f'bank {y}',size=(20,20,15),mat=rock,grass=grass,seed=280+y)
        base.key(0,pos=(0,y+offset,0))
    rng=random.Random(280)
    for side in (-1,1):
        for i in range(7):
            b=c.prop(bank,name=f'ravine crag {side} {i}',size=(4.5,6.5,16),mat=rock,grass=grass,seed=i+side*10)
            b.key(0,pos=(side*(8.5+rng.uniform(-.5,.5)),-i*4+offset,rng.uniform(-1,1)),rot=(0,0,rng.uniform(-14,14)))
    for i in range(59):
        y=1.3-i*.45
        p=c.prop(plank,name=f'bridge board {i}',mat=woodmat)
        p.key(0,pos=(0,y+offset,-.055))
        if not collapse:
            p.key(53,pos=(0,y+offset,-.055))
            for f in (57,62,70,100,149,179):
                wobble=math.sin(i*.7+f*.3)*(.035 if f<75 else .012)
                p.key(f,pos=(0,y+offset,-.055+wobble),rot=(0,wobble*20,0))
        elif y < -19:
            start=188+int(abs(y+22)*2)
            p.key(start,pos=(0,y+offset,-.055))
            t=224-start
            p.key(224,pos=(rng.uniform(-1,1),y+offset-.03*t,-.055-.01*t*t),rot=(rng.uniform(30,170),rng.uniform(-60,60),rng.uniform(-35,35)))
    # Stringers below the deck: the failing section breaks with the boards.
    for side in (-1,1):
        beam=c.prop(box,name=f'bridge beam {side}',size=(.16,20,.25),mat=woodmat)
        beam.key(0,pos=(side*.75,-8.5+offset,-.22))
    hut=c.prop(clinic,name='clinic on the bank')
    hut.key(0,pos=(3,6+offset,0))
    hut.key(53,pos=(3,6+offset,0));hut.key(62,pos=(3,6+offset,-.05),rot=(0,4,2));hut.key(149,pos=(3,6+offset,-.13),rot=(0,7,3))
    for i,(x,y) in enumerate(((-4,5),(6,3),(-6,10),(8,8),(-5,-31),(5,-28))):palm(c,x,y+offset,woodmat,grass,i)
    for i in range(24):
        x=rng.uniform(-7,7);y=rng.uniform(5,18)
        if 1<x<5 and y<9:continue
        tree(c,x,y+offset,280+i)
    for i in range(12):tree(c,rng.uniform(-6,6),rng.uniform(-41,-29)+offset,320+i)
    haze=c.prop(mist,name='green ravine haze',size=(12,27,6),density=.018,color=(.25,.55,.3))
    haze.key(0,pos=(0,-12+offset,-4))
    if not collapse:
        for i in range(3):
            dust=c.prop(mist,name=f'earthquake dust {i}',size=(3,3,2),density=.04,color=(.52,.42,.26))
            dust.key(0,pos=(-1+i*2,2+offset,.5));dust.visible(0,False);dust.visible(54,True)
            dust.size(54,(.1,.1,.1));dust.size(90,(1.5,1.5,1.6));dust.size(149,(2,2,2))
    # The stream lights the underside of the bridge and the falling characters.
    glow=c.principled('Lifestream glow',(.015,.09,.04),roughness=.9,emission=(.015,.22,.075),strength=1.5)
    nt=glow.node_tree;bs=nt.nodes.get('Principled BSDF')
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=8;noise.inputs['Detail'].default_value=4
    coord=nt.nodes.new('ShaderNodeTexCoord');nt.links.new(coord.outputs['Generated'],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.01,.075,.025,1);ramp.color_ramp.elements[1].color=(.06,.38,.15,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],bs.inputs['Emission Color'])
    water=c.prop(box,name='Lifestream below',size=(22,60,.1),mat=glow);water.key(0,pos=(0,-12+offset,-7))
    c.sun(az=30,el=45,strength=3.1,color=(1,.93,.79),angle=12)
    c.sun(az=200,el=35,strength=1.0,color=(.7,.88,.8),angle=30)
    c.ambient(.5,(.72,.83,.76))
    c.lamp(pos=(0,-22+offset,-3),energy=320,color=(.15,1,.45),radius=3)

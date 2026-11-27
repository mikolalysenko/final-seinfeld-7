"""Authored canyon, clouds and descendant run."""
import math,random

def rock_material(c):
    m=c.principled('layered warm sandstone',(.35,.25,.14),roughness=.98)
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF');geo=nt.nodes.new('ShaderNodeNewGeometry')
    noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=2.4;noise.inputs['Detail'].default_value=5;noise.inputs['Roughness'].default_value=.75;nt.links.new(geo.outputs['Position'],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.15;ramp.color_ramp.elements[0].color=(.065,.055,.043,1);ramp.color_ramp.elements[1].position=.83;ramp.color_ramp.elements[1].color=(.49,.38,.25,1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0])
    wave=nt.nodes.new('ShaderNodeTexWave');wave.wave_type='BANDS';wave.bands_direction='Z';wave.inputs['Scale'].default_value=.35;wave.inputs['Distortion'].default_value=.8;wave.inputs['Detail'].default_value=3
    nt.links.new(geo.outputs['Position'],wave.inputs['Vector'])
    mix=nt.nodes.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY'
    normal=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Normal'],normal.inputs[0])
    cliff=nt.nodes.new('ShaderNodeMapRange');cliff.inputs['From Min'].default_value=.25;cliff.inputs['From Max'].default_value=.85;cliff.inputs['To Min'].default_value=.045;cliff.inputs['To Max'].default_value=0
    nt.links.new(normal.outputs['Z'],cliff.inputs['Value']);nt.links.new(cliff.outputs['Result'],mix.inputs[0])
    nt.links.new(ramp.outputs['Color'],mix.inputs[1]);nt.links.new(wave.outputs['Color'],mix.inputs[2]);nt.links.new(mix.outputs[0],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.45;bump.inputs['Distance'].default_value=.22;nt.links.new(noise.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    return m

def landscape(c,first_y=-85):
    import bmesh
    from mathutils import Vector, noise
    # noise_vector has process-local random offsets unless explicitly seeded.
    noise.seed_set(364)
    material=rock_material(c)
    def n(x,y,z):return noise.noise_vector(Vector((x,y,z)))[0]
    # A contiguous flat running bed, rough talus shoulders and independent
    # vertical cliff faces keep the silhouettes steep rather than dune-like.
    bm=bmesh.new();rows=[]
    for j in range(441):
        y=first_y+(91-first_y)*j/440;row=[]
        for i in range(101):
            x=-10+i*.2;fade=max(0,min(1,(abs(x)-1.8)/1.5))
            z=fade*(.09*n(x*3,y*3,0)+.08*n(x,y,1))
            row.append(bm.verts.new((x,y,z)))
        rows.append(row)
    for j in range(440):
        for i in range(100):bm.faces.new((rows[j][i],rows[j][i+1],rows[j+1][i+1],rows[j+1][i]))
    c.mesh_object('flat run with eroded talus shoulders',bm,[material],smooth=True)
    for side in [-1,1]:
        bm=bmesh.new();rows=[]
        for j in range(441):
            y=first_y+(91-first_y)*j/440;row=[]
            top=13+1.8*math.sin(y*.18+side)+1.0*math.sin(y*.63)+.7*n(y*.55,side,0)
            taper=max(0,min(1,(-y-34.5)/8.1));top=top*(1-taper)+5*taper
            for k in range(57):
                if k<=48:
                    z=-.3+(top+.3)*k/48
                    ledges=.08*math.sin(z*2.7+y*.12)+.07*math.sin(z*6.1+y*.27)
                    buttress=.6*math.sin(y*.43+side)+.3*math.sin(y*1.3)
                    x=3.6+.12*z+buttress+ledges+.65*n(y*.2,z*.22,side)+.18*n(y*.9,z*.55,side)
                else:
                    x=3.6+.12*top+.6*math.sin(y*.43+side)+.3*math.sin(y*1.3)+.08*math.sin(top*2.7+y*.12)+.07*math.sin(top*6.1+y*.27)+.65*n(y*.2,top*.22,side)+.18*n(y*.9,top*.55,side)+(k-48)*8
                    z=top+.8*math.sin((k-48)*1.3+y*.18)
                row.append(bm.verts.new((x*side,y,z)))
            rows.append(row)
        for j in range(440):
            for k in range(56):
                face=(rows[j][k],rows[j+1][k],rows[j+1][k+1],rows[j][k+1])
                bm.faces.new(tuple(reversed(face)) if side==1 else face)
        c.mesh_object('eroded canyon cliff '+str(side),bm,[material],smooth=True)
    rng=random.Random(500)
    for k in range(180):
        x=rng.choice([-1,1])*rng.uniform(2.1,3.5);y=rng.uniform(-40,30);r=rng.uniform(.06,.42)
        bm=bmesh.new();bmesh.ops.create_icosphere(bm,subdivisions=2,radius=r)
        for v in bm.verts:v.co=Vector((v.co.x+rng.uniform(-.04,.04),v.co.y,v.co.z*.8+r*.45))+Vector((x,y,0))
        c.mesh_object('talus stone',bm,[material],smooth=False)


def sky(c):
    # A visible sky independent of the low-energy ambient illumination.
    nt=c.world.node_tree;out=nt.nodes.get('World Output');ambient=nt.nodes.get('Background')
    tex=nt.nodes.new('ShaderNodeTexCoord');sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(tex.outputs['Normal'],sep.inputs[0])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=0;ramp.color_ramp.elements[0].color=(.27,.45,.72,1);ramp.color_ramp.elements[1].position=.7;ramp.color_ramp.elements[1].color=(.07,.22,.50,1)
    nt.links.new(sep.outputs['Z'],ramp.inputs[0]);bg=nt.nodes.new('ShaderNodeBackground');bg.inputs['Strength'].default_value=.8;nt.links.new(ramp.outputs[0],bg.inputs['Color'])
    path=nt.nodes.new('ShaderNodeLightPath');mix=nt.nodes.new('ShaderNodeMixShader');nt.links.new(path.outputs['Is Camera Ray'],mix.inputs[0]);nt.links.new(ambient.outputs[0],mix.inputs[1]);nt.links.new(bg.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],out.inputs['Surface'])


def clouds(c):
    import bpy,bmesh
    from mathutils import Vector
    m=bpy.data.materials.new('soft cumulus billows');m.use_nodes=True;nt=m.node_tree;nt.nodes.clear()
    out=nt.nodes.new('ShaderNodeOutputMaterial');volume=nt.nodes.new('ShaderNodeVolumePrincipled');volume.inputs['Color'].default_value=(.98,.99,1,1);volume.inputs['Anisotropy'].default_value=.15
    tex=nt.nodes.new('ShaderNodeTexCoord');noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=7;noise.inputs['Detail'].default_value=3;nt.links.new(tex.outputs['Generated'],noise.inputs['Vector'])
    dist=nt.nodes.new('ShaderNodeVectorMath');dist.operation='DISTANCE';dist.inputs[1].default_value=(.5,.5,.5);nt.links.new(tex.outputs['Generated'],dist.inputs[0])
    mult=nt.nodes.new('ShaderNodeMath');mult.operation='MULTIPLY';mult.inputs[1].default_value=.20;nt.links.new(noise.outputs['Fac'],mult.inputs[0])
    add=nt.nodes.new('ShaderNodeMath');add.operation='ADD';nt.links.new(dist.outputs['Value'],add.inputs[0]);nt.links.new(mult.outputs[0],add.inputs[1])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.27;ramp.color_ramp.elements[0].color=(.45,.45,.45,1);ramp.color_ramp.elements[1].position=.49;ramp.color_ramp.elements[1].color=(0,0,0,1)
    nt.links.new(add.outputs[0],ramp.inputs[0]);nt.links.new(ramp.outputs[0],volume.inputs['Density'])
    emission=nt.nodes.new('ShaderNodeMath');emission.operation='MULTIPLY';emission.inputs[1].default_value=.6;nt.links.new(ramp.outputs[0],emission.inputs[0]);nt.links.new(emission.outputs[0],volume.inputs['Emission Strength']);volume.inputs['Emission Color'].default_value=(.8,.86,1,1)
    nt.links.new(volume.outputs[0],out.inputs['Volume'])
    rng=random.Random(683)
    for k in range(85):
        bm=bmesh.new();bmesh.ops.create_cube(bm,size=1)
        ob=c.mesh_object('billowing cloud',bm,[m]);ob.location=(rng.uniform(-180,180),rng.uniform(-220,100),rng.uniform(40,56));ob.scale=(rng.uniform(42,78),rng.uniform(42,78),rng.uniform(22,38))


"""Petrified golden retriever (Seto) and embedded darts on the native sanctuary ledge."""
import math


def stone(c,name,color,scale=7):
    m=c.principled(name,color,roughness=.9)
    nt=m.node_tree
    bs=nt.nodes.get('Principled BSDF')
    noise=nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=scale
    noise.inputs['Detail'].default_value=4
    noise.inputs['Roughness'].default_value=.75
    tex=nt.nodes.new('ShaderNodeTexCoord')
    stretch=nt.nodes.new('ShaderNodeVectorMath'); stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=(1,1,5)
    nt.links.new(tex.outputs['Generated'],stretch.inputs[0])
    nt.links.new(stretch.outputs[0],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position=.18
    ramp.color_ramp.elements[0].color=(*(v*.25 for v in color),1)
    ramp.color_ramp.elements[1].position=.8
    ramp.color_ramp.elements[1].color=(*(v*1.3 for v in color),1)
    bump=nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.4
    bump.inputs['Distance'].default_value=.025
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0])
    nt.links.new(ramp.outputs[0],bs.inputs['Base Color'])
    detail=nt.nodes.new('ShaderNodeTexNoise')
    detail.inputs['Scale'].default_value=scale*9
    detail.inputs['Detail'].default_value=3
    nt.links.new(detail.outputs['Fac'],bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    import bpy
    from pathlib import Path
    image = nt.nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(Path(c.job["out"]).parent/"ledge-rock.png"), check_existing=True)
    image.projection = "BOX"
    image.projection_blend = .24
    source = nt.nodes.new("ShaderNodeVectorMath")
    source.operation = "SCALE"
    source.inputs["Scale"].default_value = 1.9
    nt.links.new(tex.outputs["Object"],source.inputs[0])
    nt.links.new(source.outputs[0],image.inputs["Vector"])
    nt.links.new(image.outputs["Color"],bs.inputs["Base Color"])
    nt.links.new(image.outputs["Color"],bump.inputs["Height"])
    bs.inputs["Roughness"].default_value=.62
    return m


def arrow(c,i,tip,tail):
    import bmesh
    from mathutils import Vector,Matrix
    bm=bmesh.new()
    shaft=c.principled('arrow dark wood',(.12,.065,.025),roughness=.8)
    feather=c.principled('arrow pale fletching',(.48,.39,.25),roughness=.9)
    a,b=Vector(tip),Vector(tail)
    delta=b-a; q=delta.to_track_quat('Z','Y')
    verts=bmesh.ops.create_cone(bm,cap_ends=True,segments=8,radius1=.009,radius2=.009,depth=delta.length)['verts']
    mx=Matrix.Translation((a+b)/2)@q.to_matrix().to_4x4()
    for v in verts:v.co=mx@v.co
    side=delta.normalized().orthogonal().normalized()
    end=b-delta.normalized()*.04
    start=end-delta.normalized()*.16
    for angle in (0,math.tau/3,2*math.tau/3):
        from mathutils import Quaternion
        wing=Quaternion(delta.normalized(),angle)@side*.055
        face=bm.faces.new([bm.verts.new(v) for v in (start,end,end+wing,start+wing*.25)])
        face.material_index=1
    ob=c.mesh_object(f'embedded arrow {i}',bm,[shaft,feather])
    return ob


def build(c, profile=False):
    from mathutils import Vector
    from gang import at_keys
    import air_bud

    # Seto: Air Bud's legendary golden retriever father, petrified mid-stance holding the gap.
    dog = air_bud.Dog(c, height=1.50, name="Seto", pup=False, collar=False, tongue=False)
    granite = stone(c, "petrified guardian", (.16, .13, .10), 14)
    dog.set_material(granite)
    # Noble defiant goal-line stand: paws planted firmly on the cliff rock, crouched low,
    # head lowered sternly with jaw shut, floppy stone ears swept back, tail braced low.
    dog.key(
        0,
        pos=(0, 0, -0.055),
        yaw=0,
        pitch=11,
        head=(24, 0, 0),
        jaw_open=-2,
        ears=(10, 14),
        wag=0.0,
        tail_pitch=-22,
        crouch=0.050,
        leg_angles={"FL": -12, "FR": -8, "BL": 10, "BR": 14},
    )
    body = dog.body.matrix(0)
    s = dog.s
    # Five tranquilliser darts/arrows embedded across his stone withers, back and flanks
    for i, (base, direction) in enumerate([
        ((0.10 * s, -0.22 * s, 0.52 * s), (0.42, 0.28, 0.82)),
        ((-0.11 * s, -0.18 * s, 0.54 * s), (-0.30, 0.44, 0.86)),
        ((0.12 * s, -0.02 * s, 0.55 * s), (0.28, 0.36, 0.88)),
        ((-0.12 * s, 0.06 * s, 0.54 * s), (-0.46, 0.32, 0.64)),
        ((0.14 * s, 0.18 * s, 0.52 * s), (0.46, -0.20, 0.58)),
    ]):
        point = min(dog.body.obj.data.vertices, key=lambda v: (v.co - Vector(base)).length_squared)
        root = body @ (point.co * 0.96)
        arrow(c, i, root, root + Vector(direction))

    # The original starts in side view and moves round to the back of the
    # motionless guardian. Match the scale using the projected paw plane.
    marks = [(0,(215,104,25,81,-5)),(6,(189,106,26,83,-4)),
             (12,(161,111,26,87,-3)),(18,(146,120,26,100,-2)),
             (24,(150,138,27,120,-1)),(30,(156,152,30,146,0)),
             (36,(161,164,33,164,2)),(48,(162,165,40,169,3)),
             (60,(165,166,47,172,4)),(70,(165,166,47,172,4))]
    for f in range(c.first,c.last+1):
        if profile:
            px,py,pixels,az,el = 152,162,175,88,-6
        else:
            ref = 0 if c.first >= 100 else min(70,f)
            px,py,pixels,az,el = at_keys(marks, ref, smooth=False)
            pixels *= 1.26
        a,e = math.radians(az),math.radians(el)
        back = Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)))
        rot = (-back).to_track_quat("-Z","Y")
        distance = 310/pixels
        target = rot @ Vector((-(px-160)/pixels, (py-112)/pixels, 0))
        if profile:
            target += dog.where(0, "head", "eyes").lerp(dog.where(0, "head", "nose"), 0.35)
        c.camera.key(f, pos=target+distance*back, target=target, zoom=310)
    c.sun(az=58,el=32,strength=3.3,color=(1,.81,.63),angle=6)
    c.sun(az=232,el=34,strength=1.65,color=(.60,.66,.89),angle=12)
    c.ambient(.075,(.48,.42,.60))

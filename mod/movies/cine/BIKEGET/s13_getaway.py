"""Axle-height landing. The rear tyre drops into the lane as the suspension settles."""
import math
import gang
import vehicles
from sequence import rider
from contact import ground

CUT = {"shot": 13, "frames": [627,659], "note": "Scooter rear tyre lands beside the lane marking",
       "plate": {"fn": "highway_plate:landing"}, "samples": 48}


def build(c):
    import bpy
    scooter=c.prop(vehicles.scooter,name="mobility scooter")
    for f in range(627,660):
        t=max(0,(f-634)/25)
        height=max(0,.86*(1-(f-627)/8)) + .085*abs(math.sin(math.pi*t*3))*math.exp(-4*t)
        scooter.key(f,pos=(0,-.12*(f-627),height),rot=(5*math.sin(t*12)*math.exp(-4*t),0,0),ease="linear")
    rider(c,scooter,627,659,13)
    for n in scooter.obj["wheel_names"]:
        wheel=bpy.data.objects[n]
        for f in range(627,660):
            wheel.rotation_euler.x=(f-627)*.12/wheel["radius"]
            wheel.keyframe_insert("rotation_euler",frame=f)
    ground(c,scooter,lamp=False)
    # Keep the lens looking down the lane throughout. The wheels enter from
    # above at f632 and grow as the camera catches the slowing scooter.
    rows=[(627,-163,-4,118,(265,-157)),(631,-161,-3,133,(259,-24)),
          (635,-157,-2,160,(238,75)),(640,-151,-3,184,(211,103)),
          (649,-144,-5,236,(197,111)),(659,-136,-5,435,(202,122))]
    gang.follow(c,rows,lambda f:scooter.point(f,(-.32,.51,.22)))
    touchdown(c,scooter)
    c.sun(az=-120,el=42,strength=1.6,color=(.58,.73,1),angle=12)
    c.ambient(.25,(.52,.63,.83))
    c.lamp((-.8,-1,1.7),130,(.72,.83,1),radius=.45)


def touchdown(c,scooter):
    """The tyres scuff the lane on impact. Dust stays where each wheel touched."""
    import bpy
    import random
    from contact import pool
    from mathutils import Vector

    pool(c,None,"landing reflection",(0,0,.009),(.3,.4),.64,(1,.34,.045))
    reflect=bpy.data.objects["landing reflection"]
    for f,strength in ((627,0),(633,0),(635,.8),(637,1),(639,.43),(641,0),(659,0)):
        point=scooter.point(f,(-.25,.5,0))
        reflect.location=(point.x,point.y,.012)
        reflect.scale=(.28*strength,.49*strength,1)
        reflect.keyframe_insert("location",frame=f)
        reflect.keyframe_insert("scale",frame=f)

    pool(c,None,"landing tyre dust",(0,0,0),(1,1),.40,(.37,.40,.44))
    template=bpy.data.objects["landing tyre dust"]
    # Break up the edge of each puff, and illuminate only the first burst.
    nodes=template.data.materials[0].node_tree.nodes
    links=template.data.materials[0].node_tree.links
    noise=nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value=3.6
    noise.inputs["Detail"].default_value=3.5
    links.new(nodes.get("Texture Coordinate").outputs["Object"],noise.inputs["Vector"])
    density=nodes.new("ShaderNodeMath")
    density.operation="MULTIPLY"
    links.new(nodes.get("Map Range").outputs[0],density.inputs[0])
    links.new(noise.outputs["Fac"],density.inputs[1])
    links.new(density.outputs[0],nodes.get("Mix Shader").inputs[0])
    rng=random.Random(635)
    for i in range(28):
        puff=template if i==0 else template.copy()
        if i:
            puff.animation_data_clear()
            c.scene.collection.objects.link(puff)
        puff.rotation_mode="QUATERNION"
        start=634+i//2
        anchor=scooter.point(start,((-.32,.32)[i%2],.51,.012))
        drift=Vector((rng.uniform(-.019,.019),rng.uniform(.016,.050),rng.uniform(.009,.021)))
        for f in range(627,660):
            age=f-start
            size=(.047+.015*age)*max(0,math.sin(math.pi*age/15)) if 0<age<15 else .0001
            puff.location=anchor+drift*max(0,age)
            puff.scale=(size*1.5,size,1)
            puff.rotation_quaternion=c.camera.matrix(f)[0].to_quaternion()
            for key in ("location","rotation_quaternion","scale"):
                puff.keyframe_insert(key,frame=f)

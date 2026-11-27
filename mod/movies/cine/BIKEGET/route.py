"""Vehicle blocking against the photographed sets. One transform carries chassis, wheels and riders."""
import math

import bpy
from mathutils import Vector

import gang
from sequence import occupants
import vehicles
from contact import ground


def key_path(prop, c, rows, first, last, jolt=0):
    """Rows give frame, projected ground centre, pixels/metre, yaw and nose pitch.
    Key in camera depth: apparent approach accelerates naturally toward the lens.
    """
    poses = []
    for f, x, y, scale, yaw, pitch in rows:
        camera, zoom = c.camera.matrix(f)
        pos = camera @ Vector(((x-160)/scale, (112-y)/scale, -zoom/scale))
        poses.append((f, (*pos, yaw, pitch)))
    wheels = [bpy.data.objects[n] for n in prop.obj["wheel_names"]]
    travel = 0
    for f in range(first, last+1):
        x, y, z, yaw, pitch = gang.at_keys(poses, f, smooth=False)
        pos = Vector((x, y, z))
        if f != first:
            travel += (pos-prev).length
        prev = pos
        # Short wheelbase and long wheelbase meet the same risers at different phases.
        phase = math.tau*travel/.56
        pos = pos + Vector((0, 0, jolt*(1-math.cos(phase))*.5))
        prop.key(f, pos=pos, rot=(pitch + jolt*38*math.sin(phase), 0, yaw), ease="linear")
        for wheel in wheels:
            wheel.rotation_euler.x = travel/wheel["radius"]
            wheel.keyframe_insert("rotation_euler", frame=f)


def coverage(c, first, last, scooter_rows, cart_rows, shot, tilt=0, jolt=0):
    angle = math.radians(tilt)
    c.camera.key(first, pos=(0, 0, 1), target=(0, 10*math.cos(angle), 1+10*math.sin(angle)), zoom=300)
    scooter = c.prop(vehicles.scooter, name="mobility scooter")
    cart = c.prop(vehicles.cart, name="golf cart")
    key_path(scooter, c, scooter_rows, first, last, jolt)
    key_path(cart, c, cart_rows, first, last, jolt*.75)
    ground(c, scooter)
    ground(c, cart, cart=True)
    occupants(c, scooter, cart, first, last, shot)
    # Each vehicle passes under the same bank of practicals at its own depth.
    for prop in (scooter, cart):
        light = c.lamp((0,0,3), 150, (.83,.89,1), radius=.65)
        for f in range(first,last+1):
            p = prop.point(f,(0,0,0))
            light.key(f, pos=(p.x-1.6,p.y-1.1,p.z+3), energy=145+60*math.sin(p.y*.8), ease="linear")
    c.sun(az=-36 if shot == 7 else 36, el=47, strength=1.6, color=(.93, .88, .78), angle=12)
    c.sun(az=156, el=29, strength=.85, color=(.52, .65, 1), angle=24)
    c.ambient(.25, (.52, .59, .74))

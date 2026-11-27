"""Newman pulls the chrome door cover away from its hinges and throws it clear."""
import math
from mathutils import Vector

import disney
from common import chamber_light, frame_point, newman
from doorway import PULL, THROW, WIDE, mark


def hold(c, man, f, hand, x, y, depth):
    camera, zoom = c.camera.matrix(f)
    ray = Vector(((x-160)/zoom, (112-y)/zoom, -1))
    touch = camera @ (ray * depth)
    direction = (camera.to_3x3() @ Vector((.18 if hand.endswith("L") else -.18, .91, -.34))).normalized()
    # Fit the fleshy middle of the hand, allowing the fingers to curl over
    # the edge while the bulk of the jacket stays below and behind it.
    length = man.skel.length[hand] * man.scale
    man.reach(hand, f, touch-direction*length*.64, hint=(.75 if hand.endswith("L") else -.75, .3, -.65))
    man.aim(hand, f, touch+direction*length*.55)


def pull(c):
    man, face = newman(c)
    man.place(c.first, pos=(0, 0, 0), yaw=0)
    for f in range(c.first, c.last + 1):
        # Anticipation crouch load into f290, strained surging heave f290..314, follow-through past f314
        u = min(1.0, max(0.0, (f - 289) / 25.0))
        t = u * u * (3.0 - 2.0 * u)
        strain = math.sin(math.pi * u)
        load = max(0.0, 1.0 - abs(f - 288) / 4.0)
        man.pose(f, "seize" if f < 290 else "heave",
                 _shift=(0.0, 0.015 * t, -0.025 * load - 0.018 * strain),
                 spine=[("x", 5 * load - 8 * t), ("z", 4 * t)],
                 chest=[("x", 8 + 4 * load - 17 * t), ("z", 12 * t), ("y", -4 * strain)],
                 neck=[("x", -4 * strain)],
                 head=[("x", -7 + 6 * t + 3 * strain), ("z", -6 * t)],
                 **{"shoulder.L": [("z", 6 * strain)], "shoulder.R": [("z", -6 * strain)]},
                 ease="linear")
    disney.overlap(man, "heavy", scale=0.65, exclude=("hand.L", "hand.R", "fingers.L", "fingers.R"))
    face.finish(range(c.first, c.last + 1))
    for f in range(c.first,c.last+1):
        if f <= 314:
            x,y,w,hx,hy,kx,ky = mark(PULL,f)
            az,el=mark([(285,179,5),(294,198,5),(302,229,2),(314,258,-1)],f)
        else:
            # Deliberate insert. Only the sleeved arm and forearm enter
            # from the upper left before the native spark fills the lens.
            x,y,w,hx,hy,kx,ky = mark([
                (315,-132,5,75,125,37,27,29),(320,-148,-35,76,108,13,9,2),
                (326,-170,-78,77,78,-29,-22,-39),(330,-190,-114,77,56,-49,-39,-56)],f)
            az,el=254,-3
        focal=400
        d=90/w
        point=man.where(f,"head",local=man.face(0,-.040,.040))
        frame_point(c,f,point,az,el,d,(x,y),zoom=focal,ease="linear")
        front=c.camera.project(f,point)[2]
        for hand,px,py in [("hand.R",hx,hy),("hand.L",kx,ky)]:
            hold(c,man,f,hand,px,py,front + .17)
    chamber_light(c,up=.5,rim=1.25,fill=.12,front=.55)


def throw(c):
    man, face = newman(c)
    man.place(c.first, pos=(0, 0, 0), yaw=0)
    for f in range(c.first, c.last + 1):
        t = mark([(375, 0), (396, -0.08), (402, 0.20), (409, 0.74), (416, 1.06), (424, 0.88), (437, 0.66)], f)[0]
        heave_squash = -0.025 * max(0.0, math.sin(math.pi * max(0.0, min(1.0, (f - 398) / 22.0))))
        man.pose(f, "heave",
                 _shift=(0.015 * t, 0.0, heave_squash),
                 spine=[("x", -3 + 14 * t), ("z", -4 + 12 * t)],
                 chest=[("x", -5 + 31 * t), ("z", -6 + 25 * t), ("y", 5 * t)],
                 neck=[("x", -2 + 12 * t)],
                 head=[("x", -5 + 34 * t), ("z", 6 + 13 * t)], ease="linear")
    disney.overlap(man, "heavy", scale=0.75, exclude=("hand.L", "hand.R", "fingers.L", "fingers.R"))
    disney.alive(man, max(c.first, 420), c.last, style="newman", amp=0.9, arms=0.0, hips=0.2, fade=4.0, seed=5)
    face.finish(range(c.first, c.last + 1))
    for f in range(c.first,c.last+1):
        if f<405:
            x,y,w=mark(WIDE,f)
            az,el=253,2
            hands=[(x+29,y+8),(x+14,y+12)]
        else:
            x,y,w=mark(THROW,f)
            az,el=mark([(405,112,3),(409,134,3),(414,146,5),(437,158,9)],f)
            hx,hy,kx,ky=mark([(405,41,147,75,150),(408,5,160,38,153),
                              (413,-16,190,2,190),(421,8,239,37,248),
                              (437,122,263,149,266)],f)
            hands=[(hx,hy),(kx,ky)]
        point=man.where(f,"head",local=man.face(0,-.04,.04))
        frame_point(c,f,point,az,el,90/w,(x,y),zoom=400,ease="linear")
        depth=c.camera.project(f,point)[2]
        for hand,(px,py) in zip(("hand.R","hand.L"),hands):
            hold(c,man,f,hand,px,py,depth+.05)
    light=chamber_light(c,up=.48, rim=1.2, fill=.075, front=.4)
    if c.first==375:
        light.key(375,energy=.52)
        light.key(380,energy=.35)
        light.key(383,energy=1.65)
        c.opacity(375,.65)
        c.opacity(383,1)

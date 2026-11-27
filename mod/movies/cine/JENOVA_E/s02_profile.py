"""Shot 2 (f165-269): Newman's profile low at the left, looking up at FF7's chrome figure over
the door, with the last two lines: he is here to pick her up."""
from mathutils import Vector

import disney
from common import LINES, chamber_light, frame_head, newman, speak

CUT = {
    "shot": 2, "frames": [165, 269],
    "note": "Newman's profile under the chrome figure: here to pick you up",
    # FF7's frames with its profile, its hair and its gloved hand smudged out of the dark wall (walls.py)
    "plate": {"fn": "doorway:profile", "unletter": True},
}


def build(c):
    man, face = newman(c)
    man.place(165, pos=(0, 0, 0), yaw=0)
    man.pose(165, "up")
    man.pose(200, "up", chest=[("x", -4)], head=[("x", -17), ("y", 3)], ease="spline")
    man.pose(226, "up", chest=[("x", -2)], head=[("x", -12), ("y", -2)], ease="in_out3")    # "so don't worry"
    man.pose(242, "up", chest=[("x", -5)], head=[("x", -17)], ease="spline")
    man.pose(269, "up", chest=[("x", -6)], head=[("x", -20)], ease="in_out3")
    disney.overlap(man, "heavy", scale=0.8, exclude=("hand.R", "fingers.R"))
    disney.alive(man, 165, 269, style="newman", amp=0.85, arms=0.2, hips=0.2, seed=2)
    disney.speak_act(man, [LINES[4], LINES[5]], amp=0.8, arms=0.2, seed=2)
    speak(face, 4, 5)
    face.finish(range(165, 270))
    # from his right: he faces the right of the picture, the figure above and beyond him
    # his right hand comes up toward the figure: he is about to take hold of it (shot 3)
    frame_head(c, man, 165, -90, -4, 0.83, (54, 139), zoom=400)
    frame_head(c, man, 245, -90, -4, 0.83, (53, 137), zoom=400)
    frame_head(c, man, 269, -90, -4, 0.82, (70, 115), zoom=400)
    # The profile is already holding a hand against the door at f165. Follow
    # the wrist, well below the fingertips, into the final short upward pull.
    for f, x, y in [(165, 163, 218), (239, 163, 218), (249, 165, 211),
                    (256, 167, 203), (261, 170, 193), (269, 171, 181)]:
        camera, zoom = c.camera.matrix(f)
        depth = c.camera.project(f, man.where(f, "upper_arm.R"))[2] - 0.075
        wrist = camera @ Vector(((x-160)*depth/zoom, (112-y)*depth/zoom, -depth))
        man.reach("hand.R", f, wrist, hint=(-0.7, -0.1, -1.0))
        fingertip = camera @ Vector(((x+13-160)*depth/zoom, (112-y+37)*depth/zoom, -depth-.02))
        man.aim("hand.R", f, fingertip)
    c.sun(az=-52, el=43, strength=.85, color=(.76, .81, .88), angle=22)
    chamber_light(c, up=0.7, rim=0.6, front=0.9)

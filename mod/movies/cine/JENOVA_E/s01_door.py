"""Shot 1 (f0-164): Newman at the sealed door, lit from below, head down. He talks to whatever is
behind it, three lines, and lifts his face to it as the light comes up."""
import disney
from common import LINES, chamber_light, frame_head, newman, speak

CUT = {
    "shot": 1, "frames": [0, 164],
    "note": "Newman at the sealed door: three lines, and his face comes up",
    # FF7's figure stands in the middle of a dark chamber: smudged over, and ours is wider
    "plate": {"ff7": True, "unletter": True, "erase": [[0, 62, 14, 258, 223]]},
}


def build(c):
    man, face = newman(c)
    man.place(0, pos=(0, 0, 0), yaw=0)
    man.pose(0, "bowed", spine=[("x", 3)], chest=[("x", 5)], head=[("x", 24), ("z", -2)])
    man.pose(36, "bowed", spine=[("x", 2), ("z", -3)], chest=[("x", 4), ("z", -4)],
             head=[("x", 18), ("z", -5), ("y", -2)], ease="spline")
    man.pose(60, "bowed", spine=[("x", 4), ("z", 4)], chest=[("x", 6), ("z", 6)],
             head=[("x", 14), ("z", 6), ("y", 3)], ease="in_out3")             # "those ungrateful recipients"
    man.pose(74, "bowed", spine=[("x", 3), ("z", -4)], chest=[("x", 5), ("z", -6)],
             head=[("x", 15), ("z", -7), ("y", -3)], ease="spline")
    man.pose(88, "bowed", spine=[("x", 2), ("z", 3)], chest=[("x", 4), ("z", 4)],
             head=[("x", 13), ("z", 4), ("y", 2)], ease="spline")
    man.pose(108, "bowed", spine=[("x", 4)], chest=[("x", 6)], head=[("x", 14), ("z", 0)], ease="antic_soft")
    # up at the door: "Mother" (keep head pitch >= 0 so chin never lifts off the collar; raise right arm subtly like FF7)
    man.pose(148, "stand", spine=[("x", -1)], chest=[("x", -2), ("z", 3)], neck=[("x", 1)], head=[("x", 2), ("z", 2)],
             **{"shoulder.R": [("z", -5)], "upper_arm.R": [("y", -64), ("x", -16)], "forearm.R": [("x", -34)]},
             ease="in_out3")
    man.pose(164, "stand", spine=[("x", -1)], chest=[("x", -1), ("z", 2)], neck=[("x", 0)], head=[("x", 1), ("z", 1)],
             **{"shoulder.R": [("z", -7)], "upper_arm.R": [("y", -58), ("x", -22)], "forearm.R": [("x", -44)]},
             ease="smooth")
    disney.overlap(man, "heavy", scale=0.85)
    disney.alive(man, 0, 164, style="newman", amp=0.95, arms=0.55, hips=0.3, seed=1)
    disney.speak_act(man, [LINES[1], LINES[2], LINES[3]], amp=0.9, arms=0.65, seed=1)
    speak(face, 1, 2, 3)
    face.finish(range(0, 165))
    # from a little above his face, as FF7 looks down on its figure (and from below the neck's join shows)
    frame_head(c, man, 0, 0, 9, 1.52, (160, 92), zoom=420)
    frame_head(c, man, 108, 0, 9, 1.50, (160, 90), zoom=420)
    frame_head(c, man, 164, 0, 8, 1.46, (160, 80), zoom=420)
    key = chamber_light(c)
    key.key(0, energy=1.5)
    key.key(120, energy=1.6)
    key.key(150, energy=2.6)

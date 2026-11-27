"""Shot 1 (f0-83): Susan kneels at the altar, eyes closed, and licks the last invitation's
flap shut; then she lowers it and lifts her face toward Jerry, eyes still closed. They are
open when shot 3 finds her."""
import disney
from common import altar_light, cast

from stationery import invitation

CUT = {
    "shot": 1, "frames": [0, 83],
    "note": "Susan seals the last invitation, then lifts her face",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 0, "pan": [[0, 1.16, -12, 0], [83, 1.2, 14, 2]], "match": [0, 0, 120, 62, 223]},
}


def build(c):
    susan = cast(c, "susan", head="serene")
    susan.place(0, pos=(0, 0, 0), yaw=0)
    susan.pose(0, "kneel_seal")
    susan.pose(18, "kneel_seal", chest=[("x", 5)], head=[("x", 16), ("z", -2)], ease="in_out3")   # tender dip to seal
    susan.pose(34, "kneel_seal", chest=[("x", 3)], head=[("x", 11), ("z", 2)], ease="spline")
    susan.pose(50, "kneel_seal", chest=[("x", 4)], head=[("x", 12)], ease="antic_soft")
    susan.pose(72, "kneel_look", chest=[("x", -2), ("z", 4)], neck=[("x", -4), ("z", 4)],
               head=[("x", -6), ("z", 14)], ease="in_out3")                                       # graceful lift toward him
    susan.pose(83, "kneel_look", chest=[("x", -3), ("z", 5)], head=[("x", -8), ("z", 16)], ease="smooth")
    disney.overlap(susan, "solemn", scale=0.85, exclude=("hand.L", "hand.R"))
    disney.alive(susan, 0, 83, style="susan", amp=0.9, arms=0.0, hips=0.15, seed=1)

    env = invitation(c)
    # at her lips (it rides her head while she licks the flap), then arcs gently down to her chest
    lips = susan.face(0, 0.0, -0.105)      # the envelope's middle: its top edge at her lips
    env.key(0, pos=lips, rot=(-26, 0, 216), on=(susan, "head"))
    env.key(50, pos=lips, rot=(-26, 0, 216), on=(susan, "head"))
    env.key(51, pos=tuple(susan.where(51, "head", local=lips)), rot=(-40, 0, 216), ease="hold")
    env.key(74, pos=(0.0, -0.2, 0.78), rot=(-10, 0, 205), ease="in_out3", arc=(0.0, -0.05, 0.03))
    for hand, side in (("hand.L", 1), ("hand.R", -1)):
        susan.reach(hand, 0, env.at((-side * 0.080, 0.0, -0.035), (side * 0.02, 0.04, -0.05), susan),
                    hint=(side * 0.5, 0.3, -1.0))

    c.camera.key(0, pos=(0.88, -0.96, 0.95), target=(-0.03, 0.0, 1.12), zoom=378)
    c.camera.key(83, pos=(0.76, -1.05, 0.95), target=(-0.01, 0.0, 1.13))
    altar_light(c)

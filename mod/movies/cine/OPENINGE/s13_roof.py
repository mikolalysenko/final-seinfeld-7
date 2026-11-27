"""Shot 13 (f1688-1750): the train lies in the Sector 1 station under FF7's camera with two
people on the locomotive's top (common.riders): Jerry standing, feet apart, hands at his
pockets, looking ahead; George beside and behind him flat on his front, both hands round
Jerry's ankle, legs kicking. Jerry looks down at him once. The camera is the movie's own (its
blocks, f1592 on), so they stay on the roof as it comes down past them; they are out of the
picture before it settles on the platform, and the last frames are FF7's."""
import math

import disney
import gang
from common import movie_camera, on_roof, riders

CUT = {
    "shot": 13, "frames": [1688, 1750],
    "note": "Jerry and George on the locomotive's top as the camera comes down on the station",
    "plate": {"ff7": True},
}


def build(c):
    jerry, george = riders(c, 1688, 1750, origin=on_roof(-0.4), yaw=-6.1)
    # The gag has to land when the camera can read their faces, not during the distant
    # approach. George freezes mid-kick with a sheepish recoil when Jerry double-takes down at
    # him, then bursts back into panicked clinging. Hands stay locked onto Jerry's ankle.
    george.place(1688, pitch=70)
    for hand, side in (("hand.L", 0.05), ("hand.R", -0.05)):
        george.reach(hand, 1688, lambda fr, side=side: jerry.where(
            fr, "shin.L", 0.75, offset=(side, 0.07, 0.0)), hint=(side * 16, -0.7, -0.4))
    # Replace riders()'s pose track with crisp expressive beats + overlapping head/chest follow-through
    jerry.pose_keys.keys.clear()
    george.pose_keys.keys.clear()
    jerry.pose(1688, "ride", head=[("x", -8), ("z", -4)])
    jerry.pose(1723, "ride", chest=[("x", 7)], head=[("x", -9), ("z", -2)], ease="spline")
    jerry.pose(1727, "ride", chest=[("x", 5), ("z", -4)], head=[("x", -10), ("z", -6)], ease="antic_soft")
    jerry.pose(1732, "ride", chest=[("x", 9), ("z", 8)], neck=[("x", 8), ("z", 8)],
               head=[("x", 18), ("z", 32), ("y", -6)], ease="overshoot")               # deadpan double-take down
    jerry.pose(1738, "ride", chest=[("x", 9), ("z", 7)], neck=[("x", 7), ("z", 7)],
               head=[("x", 16), ("z", 28), ("y", -4)], ease="smooth")
    jerry.pose(1744, "ride", chest=[("x", 5)], head=[("x", -8), ("z", -4)], ease="overshoot_soft")
    jerry.pose(1750, "ride", head=[("x", -6), ("z", -7)], ease="spline")
    disney.overlap(jerry, "snappy", scale=0.75)
    for f in range(1688, 1751):
        notice = gang.at_keys([(1688, 0.0), (1729, 0.0), (1732, 1.0),
                               (1738, 1.0), (1742, 0.0), (1750, 0.0)], f)
        # Asymmetric frantic kick with shin drag; freezes sheepishly with micro-shudder when caught
        t = (f - 1688) * math.pi / 5.4
        kl = (1.0 - notice) * math.sin(t)
        kr = (1.0 - notice) * math.sin(t + math.pi * 0.92)
        sl = (1.0 - notice) * math.sin(t - 0.7)
        sr = (1.0 - notice) * math.sin(t + math.pi * 0.92 - 0.7)
        shudder = notice * 2.0 * math.sin(f * 2.0)
        george.pose(f, "cling", spine=[("x", -10 - 3 * notice)], chest=[("x", -18 - 4 * notice)],
                    neck=[("x", -28 + 4 * notice)],
                    head=[("x", -48 + 8 * notice + shudder), ("z", -24 + 12 * notice), ("y", 6 * notice + 3 * kl)],
                    **{"thigh.L": [("y", -14), ("x", 9 + 16 * kl)],
                       "thigh.R": [("y", 14), ("x", 9 + 16 * kr)],
                       "shin.L": [("x", 24 + 17 * sl)],
                       "shin.R": [("x", 24 + 17 * sr)],
                       "foot.L": [("x", 55 + 12 * sl)], "foot.R": [("x", 55 + 12 * sr)]}, ease="linear")
    # Subtle train rumble & wind sway on Jerry
    jerry.layer(lambda f: {"spine": [("x", 1.2 * math.sin(f * 0.65))],
                           "_shift": (0.0, 0.0, 0.004 * math.sin(f * 1.3))})
    movie_camera(c, 1688, 1750)
    c.sun(az=200, el=62, strength=2.4, color=(1.0, 0.9, 0.7), angle=25)             # the station's lamps, from above
    c.sun(az=20, el=30, strength=0.7, color=(0.6, 0.8, 0.9), angle=30)
    c.ambient(0.2, (0.8, 0.85, 0.9))

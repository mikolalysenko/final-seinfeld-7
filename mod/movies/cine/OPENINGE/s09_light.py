"""Shot 9 (f1524-1531): the flash cut past the locomotive's headlight. They are on it: Jerry
from behind, standing in the lamp's glow with his feet apart, George flat at his heels with
both hands round his ankle (common.riders). Eight frames; FF7's camera sweeps along the
engine, so they cross the picture with it."""
import math

from common import frame_point, riders

CUT = {
    "shot": 9, "frames": [1524, 1531],
    "note": "a flash of Jerry and George on the locomotive, by the headlight",
    "plate": {"ff7": True},
}

# where Jerry's feet land in FF7's frames as its camera sweeps: (frame, x, y), and how far off he is
FEET = [(1524, 216, 191), (1531, 102, 193)]
DIST = 5.3


def build(c):
    riders(c, 1524, 1531)
    for f in range(1524, 1532):
        t = (f - 1524) / 7.0
        px = (FEET[0][1] + (FEET[1][1] - FEET[0][1]) * t, FEET[0][2] + (FEET[1][2] - FEET[0][2]) * t)
        frame_point(c, f, (0, 0, 0), 180, 9, DIST, px, ease="linear")          # from behind and a little above
    c.sun(az=-20, el=18, strength=3.0, color=(1.0, 0.93, 0.7), angle=12)       # the headlight's glow, from ahead of them
    c.sun(az=170, el=40, strength=0.35, color=(0.6, 0.7, 0.9), angle=40)
    c.ambient(0.06, (0.7, 0.8, 1.0))

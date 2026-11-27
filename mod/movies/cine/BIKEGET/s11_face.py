"""Jerry lowers his chin, then looks ahead through the gap above the tiller."""
import math
import gang
import vehicles
from sequence import rider

CUT = {"shot": 11, "frames": [549, 563], "note": "Jerry looks up over the controls",
       "plate": {"fn": "lobby_plates:cab_wall"}, "samples": 48}


def build(c):
    scooter = c.prop(vehicles.scooter, name="mobility scooter")
    scooter.key(549)
    jerry = rider(c, scooter, 549, 563, 11)
    # Expressive anticipation dip -> brisk determined look-up with soft overshoot -> steady hold.
    # Hands stay locked on the grips via rider()'s pre-installed reaches!
    jerry.pose_keys.keys.clear()
    jerry.pose(549, "sit", spine=[("x", 11)], neck=[("x", 4)], head=[("x", 13), ("z", -13)],
               hand=[("x", 90)], fingers=[("y", 70)])
    jerry.pose(552, "sit", spine=[("x", 12.5)], neck=[("x", 6)], head=[("x", 16), ("z", -15), ("y", -3)],
               hand=[("x", 90)], fingers=[("y", 70)], ease="antic_soft")
    jerry.pose(559, "sit", spine=[("x", 9.5)], neck=[("x", -6)], head=[("x", -4), ("z", 2), ("y", 2)],
               hand=[("x", 90)], fingers=[("y", 70)], ease="overshoot")
    jerry.pose(563, "sit", spine=[("x", 10.5)], neck=[("x", -5)], head=[("x", -3), ("z", 1)],
               hand=[("x", 90)], fingers=[("y", 70)], ease="smooth")
    # Subtle scooter engine idle vibration
    jerry.layer(lambda f: {"spine": [("x", 0.55 * math.sin(f * 2.5))],
                           "head": [("x", 0.7 * math.cos(f * 2.5))]})
    for f in range(549, 564):
        t = (f - 549) / 14
        gang.frame_head(c, jerry, f, -12, -13, .73, (202 - 13 * t, 99), zoom=265, ease="linear")
    c.ambient(.21, (.52, .61, .77))
    c.lamp((-.83, -1.26, 1.54), 62, (.78, .86, 1), radius=.43)
    c.lamp((.55, .48, 2.29), 128, (1, .82, .58), radius=.38)

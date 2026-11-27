"""Shot 4, last part (f309-321): from the altar floor, the view tips down from the skylight as
Newman comes down on Susan, the letter opener's point over her bowed head. The tilt follows the original pavilion down from the crown."""
import disney
from common import CARRIED, OPENER, altar_light, cast, grip, press_envelope

from stationery import invitation

CUT = {
    "shot": 4, "frames": [309, 321],
    "note": "wide: Newman comes down on Susan",
    "plate": {"fn": "pavilion:tilt"}, "samples": 48, "bloom": 0.18,
}


def build(c):
    susan = cast(c, "susan", head="gentle")
    susan.place(311, pos=(0, 0, 0), yaw=0)
    susan.pose(311, "kneel_look")
    disney.alive(susan, 309, 321, style="susan", amp=0.7, arms=0.0, hips=0.1, seed=5)
    env = invitation(c)
    press_envelope(c, susan, 311, env)

    newman = cast(c, "newman", head="smirk")
    opener = c.prop("opener", **OPENER)
    newman.place(309, pos=(0.0, 0.4, 6.95), yaw=0, ease="linear")
    newman.place(311, pos=(0.0, 0.4, 5.9), yaw=0, ease="linear")
    newman.place(321, pos=(0.0, 0.4, .62), yaw=0, ease="linear")
    newman.pose(311, "descend")
    newman.pose(321, "plunge", spine=[("x", 12)], chest=[("x", 14)], head=[("x", 22)], ease="in")
    disney.weightless_drift(newman, 309, 321, amp=0.4, arms=0.0, head=0.15, legs=1.0, seed=6)
    opener.key(311, on=newman, pos=(0,-.34,1.83), rot=CARRIED["rot"])
    opener.key(317, on=newman, pos=(0,-.34,1.78), rot=CARRIED["rot"])
    opener.key(321, on=newman, **CARRIED, ease="in")
    grip(c, newman, 311, opener)

    cam = (0., -2.7, .55)
    for f, z, zoom in ((309,13.,300),(311,7.1,294),(313,3.86,277),(315,2.49,263),
                       (317,1.91,257),(319,1.54,254),(321,1.24,251)):
        c.camera.key(f, pos=cam, target=(0.,0.,z), zoom=zoom, ease="linear")
    altar_light(c)

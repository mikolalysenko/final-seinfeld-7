"""Shot 4, first part (f259-278): Newman drops out of the light. Close on him in profile, both
hands on the letter opener; he falls away from the camera toward Susan, a speck in her pool of
light far below."""
import disney
from common import OPENER, altar_light, cast, grip, press_envelope

from stationery import invitation

CUT = {
    "shot": 4, "frames": [259, 278],
    "note": "Newman plunges: close in profile, then falling away toward Susan",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "use": [259, 263, 267, 271]},
}

TOP, SPEED = 12.5, 5.2          # metres above the altar at f259, metres a second


def build(c):
    newman = cast(c, "newman", head="smirk")
    opener = c.prop("opener", **OPENER)
    for f in (259, 278):
        t = (f - 259) / 15
        newman.place(f, pos=(0, 0.3, TOP - SPEED * t), yaw=0, pitch=10, ease="linear")
    newman.pose(259, "plunge")
    newman.pose(278, "plunge", spine=[("x", 14)], chest=[("x", 16)], head=[("x", 26)], ease="in")
    disney.weightless_drift(newman, 259, 278, amp=0.5, arms=0.0, head=0.2, legs=1.2, seed=3)
    opener.key(259, pos=(0, -0.5, 1.3), rot=(-100, 0, 0), on=newman)
    grip(c, newman, 259, opener)

    cam = (-1.0, -0.6, TOP + 1.5)
    c.camera.key(259, pos=(-0.8, -1.0, TOP + 1.55), target=newman.where(259, "head", 0.3), zoom=420)
    for f in range(262, 279):
        c.camera.key(f, pos=cam, target=newman.where(f, "chest", offset=(0, -0.25, 0.0)), zoom=420,
                     ease="smooth" if f == 262 else "linear")
    # far below, Susan in her pool of light
    susan = cast(c, "susan", head="gentle")
    susan.place(259, pos=(0, 0, 0), yaw=0)
    susan.pose(259, "kneel_look")
    disney.alive(susan, 259, 278, style="susan", amp=0.8, arms=0.0, hips=0.1, seed=4)
    press_envelope(c, susan, 259, invitation(c))
    c.prop("pool", radius=1.5).key(259, pos=(0, 0, 0.02))
    altar_light(c, face=(-70, 30, 1.2))

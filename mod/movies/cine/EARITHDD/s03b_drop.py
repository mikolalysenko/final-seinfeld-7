"""Shot 3, second part (f231-258): looking straight up the pavilion shaft. The light flares
and a dark figure drops out of it, blade first, until he fills the frame."""
import disney
from common import CARRIED, OPENER, cast, grip

CUT = {
    "shot": 3, "frames": [231, 258],
    "note": "Newman drops out of the light, seen from below",
    "plate": {"fn": "pavilion:crown"},
    "bloom": 0.25,
}

# his feet above the altar, frame by frame: far and slow in the light, then on top of us
FALL = [(231, 85.0), (235, 72.0), (236, 46.0), (239, 15.0), (245, 5.1), (251, 3.5), (254, 2.55), (256, 1.98), (258, 1.44)]


def build(c):
    newman = cast(c, "newman", head="smirk")
    opener = c.prop("opener", **OPENER)
    for f, z in FALL:
        newman.place(f, pos=(0.0, 0.25, z), yaw=180, ease="linear")
    newman.pose(236, "descend")
    newman.pose(258, "descend", spine=[("x", 7)], chest=[("x", 9)], head=[("x", 22)], ease="in")
    disney.weightless_drift(newman, 231, 258, amp=0.45, arms=0.0, head=0.2, legs=1.1, seed=2)
    opener.key(236, on=newman, **CARRIED)
    grip(c, newman, 236, opener)
    c.camera.key(236, pos=(0.0, 0.1, 1.0), target=(0.0, 0.12, 30.0), zoom=300)
    # the light is all above him: he comes down as a silhouette with a cold edge
    c.sun(az=0, el=88, strength=4.0, color=(0.85, 0.97, 1.0))
    c.ambient(0.16, (0.5, 0.75, 1.0))
    c.plate(237, 1.0)           # the flare whitens as he comes
    c.plate(246, 1.03)
    # Carry the flare from Susan’s smile across the tilt into the skylight.
    c.flash(231, 0.71)
    c.flash(234, 0.26)
    c.flash(236, 0.08)
    c.flash(246, 0.04)

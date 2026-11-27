"""Shot 5, last part (f426-500, dissolving in over s05a to f437): from down by her shoulder, up the blade to Newman's gloved
hands on the hilt, dark against the ring of light."""
import disney
from common import OPENER, cast, grip, run_through, NEWMAN_STANDS

CUT = {
    "shot": 5, "frames": [426, 500],
    "note": "up the blade to Newman's hands, against the skylight",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 470, "pan": [[435, 1.03, 2, 0], [500, 1.05, -2, 0]]},
    # FF7 dissolves from her face to the skylight here (f420-450); a hard cut from the pale railing
    # behind her to the dark ring of light stepped the picture (T354): dissolve over s05a instead
    "fade_in": 12,
}


def build(c):
    susan = cast(c, "susan", head="pained")
    susan.place(435, pos=(0, 0, 0), yaw=0)
    susan.pose(435, "kneel_slump", head=[("x", 27), ("y", 9)])
    disney.alive(susan, 426, 500, style="susan", amp=0.4, sway=0.2, arms=0.15, hips=0.05, seed=9)
    newman = cast(c, "newman", head="calm")
    opener = c.prop("opener", **OPENER)
    newman.place(435, pos=NEWMAN_STANDS, yaw=0)
    newman.pose(435, "thrust")
    newman.pose(500, "thrust", chest=[("x", 11)], head=[("x", 24)], ease="in_out3")
    disney.overlap(newman, "heavy", scale=0.8, exclude=("hand.L", "hand.R"))
    disney.alive(newman, 426, 500, style="newman", amp=0.85, arms=0.0, hips=0.2, seed=10)
    run_through(opener, 435)
    grip(c, newman, 435, opener)
    c.camera.key(435, pos=(0.36, 0.08, 0.34), target=(-0.12, 1.0, 1.42), zoom=250)
    c.camera.key(500, pos=(0.35, 0.06, 0.34), target=(-0.12, 1.0, 1.43))
    # the skylight is behind and above him: a silhouette with a cold edge
    c.sun(az=175, el=70, strength=3.0, color=(0.85, 0.97, 1.0))
    c.sun(az=20, el=-20, strength=0.5, color=(0.6, 0.8, 1.0), angle=25)       # the water's light from under him
    c.ambient(0.2, (0.45, 0.68, 1.0))

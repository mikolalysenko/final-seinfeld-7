"""Shot 2 (f84-154): Jerry looks down at Susan, dazed, still half under Newman's control.
The light behind him comes up through the shot, as it does on Cloud."""
import disney
from common import cast

CUT = {
    "shot": 2, "frames": [84, 154],
    "note": "Jerry looks down at her, dazed",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 84, "pan": [[84, 1.04, 4, 0], [154, 1.06, -4, 0]]},
}


def build(c):
    jerry = cast(c, "jerry")
    jerry.place(84, pos=(0, -2.6, 0), yaw=180)
    jerry.pose(84, "look_down")
    jerry.pose(116, "look_down", spine=[("y", -2)], chest=[("x", 6)], head=[("x", 18), ("z", -2), ("y", 2)], ease="spline")
    jerry.pose(154, "look_down", spine=[("y", 2)], chest=[("x", 7)], head=[("x", 19), ("z", -4), ("y", -2)], ease="spline")
    disney.overlap(jerry, "solemn", scale=0.85)
    disney.alive(jerry, 84, 154, style="solemn", amp=0.95, sway=1.35, head=1.15, seed=2)
    c.camera.key(84, pos=(0.0, -1.35, 1.2), target=(0.0, -2.6, 1.5), zoom=330)
    c.camera.key(154, pos=(-0.04, -1.4, 1.2), target=(0.0, -2.6, 1.5))
    key = c.sun(az=150, el=55, strength=2.2, color=(0.9, 0.95, 1.0))
    key.key(84, energy=2.2)
    key.key(154, energy=4.2)
    c.sun(az=215, el=30, strength=1.2, color=(0.6, 0.85, 1.0), angle=12)
    c.sun(az=-15, el=5, strength=0.9, color=(0.75, 0.88, 1.0), angle=25)     # the altar's light on his face
    c.ambient(0.5, (0.5, 0.65, 1.0))
    c.plate(84, 1.0)
    c.plate(154, 1.7)
    c.flash(110, 0.0)
    c.flash(154, 0.16)

"""Shot 6 (f501-560): close on Newman looking down at her: calm, satisfied, a man who has
finally delivered something. No more of a smirk than Sephiroth has."""
import disney
from common import OPENER, altar_light, cast, grip, run_through, NEWMAN_STANDS

CUT = {
    "shot": 6, "frames": [501, 560],
    "note": "Newman looks down at her, satisfied",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 501, "pan": [[501, 1.06, -6, 0], [560, 1.1, 6, 0]], "match": [501, 0, 0, 70, 60]},
}


def build(c):
    newman = cast(c, "newman", head="calm")
    opener = c.prop("opener", **OPENER)
    newman.place(501, pos=NEWMAN_STANDS, yaw=0)
    newman.pose(501, "thrust", chest=[("x", 11), ("z", -3)], head=[("x", 24), ("z", -6)])
    newman.pose(532, "thrust", chest=[("x", 10), ("z", 1)], head=[("x", 20), ("z", 0)], ease="in_out3")
    newman.pose(560, "thrust", chest=[("x", 9), ("z", 4)], head=[("x", 22), ("z", 10), ("y", 4)], ease="in_out3")
    disney.overlap(newman, "heavy", scale=0.85, exclude=("hand.L", "hand.R"))
    disney.alive(newman, 501, 560, style="newman", amp=0.9, arms=0.0, hips=0.2, seed=11)
    run_through(opener, 501)
    grip(c, newman, 501, opener)
    face = lambda f: newman.where(f, "head", local=newman.face(0, 0.0, 0.05))
    c.camera.key(501, pos=(0.14, 0.42, 1.2), target=face(501), zoom=400)
    c.camera.key(560, pos=(0.2, 0.44, 1.2), target=face(560))
    altar_light(c, shaft=0.8, face=(10, -10, 1.5))

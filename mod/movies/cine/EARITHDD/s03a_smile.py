"""Shot 3, first part (f155-230): a slow push from the wide shot of Susan in the shaft of light
to her face. She holds the sealed envelope between her palms and smiles up at Jerry: the
Return to Sender order is done. Then the camera tips up into the light."""
import disney
from common import altar_light, cast, hold_envelope, press_envelope

from stationery import invitation

CUT = {
    "shot": 3, "frames": [155, 230],
    "note": "push in on Susan: the envelope between her palms, the smile",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 155,
              "pan": [[155, 1.0, 0, 0], [200, 1.8, -40, 38], [222, 1.86, -40, 40], [230, 1.86, -40, 96]]},
}


def build(c):
    susan = cast(c, "susan", head="gentle")
    susan.place(155, pos=(0, 0, 0), yaw=0)
    susan.pose(155, "kneel_look", chest=[("x", -1)], head=[("x", -4)])
    susan.pose(200, "kneel_look", chest=[("x", -3)], neck=[("x", -4)], head=[("x", -10), ("y", 2)], ease="in_out3")
    susan.pose(230, "kneel_look", chest=[("x", -3)], neck=[("x", -5)], head=[("x", -12), ("y", 1)], ease="smooth")
    disney.overlap(susan, "solemn", scale=0.85, exclude=("hand.L", "hand.R"))
    disney.alive(susan, 155, 230, style="susan", amp=0.9, arms=0.0, hips=0.15, seed=3)
    env = invitation(c)
    for f in (155, 204):
        env.key(f, pos=(0.0, -0.24, 0.865), rot=(-11, 0, 26), on=susan)
        hold_envelope(c, susan, f, env)
    press_envelope(c, susan, 225, env)

    c.camera.key(155, pos=(0.0, -2.4, 1.2), target=(0.0, 0.0, 0.6), zoom=300)
    c.camera.key(200, pos=(0.0, -0.8, 1.0), target=(0.0, -0.02, 0.98), ease="out")
    c.camera.key(222, pos=(0.0, -0.76, 1.0), target=(0.0, -0.02, 0.99), ease="linear")
    c.camera.key(230, pos=(0.0, -0.76, 1.0), target=(0.0, -0.02, 1.42), ease="in")
    c.floor()
    altar_light(c, shaft=1.15)
    c.flash(220, 0.0)
    c.flash(230, 0.4, ease="in")
    c.plate(220, 1.0)
    c.plate(230, 1.5)

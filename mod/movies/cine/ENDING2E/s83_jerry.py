"""The native shot 83 camera and the crew around the jerry mark."""

CUT = {
    "shot": 83,
    "frames": [6400, 6444],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

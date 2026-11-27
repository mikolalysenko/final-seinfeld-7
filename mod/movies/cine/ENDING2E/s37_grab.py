"""The native shot 37 camera and the crew around the grab mark."""

CUT = {
    "shot": 37,
    "frames": [3020, 3064],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

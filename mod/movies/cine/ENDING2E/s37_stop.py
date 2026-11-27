"""The native shot 37 camera and the crew around the stop mark."""

CUT = {
    "shot": 37,
    "frames": [3110, 3124],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

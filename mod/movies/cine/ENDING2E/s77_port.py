"""The native shot 77 camera and the crew around the port mark."""

CUT = {
    "shot": 77,
    "frames": [5850, 5894],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

"""The native shot 37 camera and the crew around the deck mark."""

CUT = {
    "shot": 37,
    "frames": [2990, 3019],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

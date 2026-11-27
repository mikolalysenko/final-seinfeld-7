"""The native shot 37 camera and the crew around the throttle mark."""

CUT = {
    "shot": 37,
    "frames": [3065, 3109],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

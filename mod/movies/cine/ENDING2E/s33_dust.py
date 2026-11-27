"""The native shot 33 camera and the crew around the dust mark."""

CUT = {
    "shot": 33,
    "frames": [2375, 2404],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

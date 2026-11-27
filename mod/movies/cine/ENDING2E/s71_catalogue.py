"""The native shot 71 camera and the crew around the catalogue mark."""

CUT = {
    "shot": 71,
    "frames": [5298, 5432],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

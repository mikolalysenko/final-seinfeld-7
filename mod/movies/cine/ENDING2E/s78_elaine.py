"""The native shot 78 camera and the crew around the elaine mark."""

CUT = {
    "shot": 78,
    "frames": [5895, 5919],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

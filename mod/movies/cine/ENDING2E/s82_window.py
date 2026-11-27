"""The native shot 82 camera and the crew around the window mark."""

CUT = {
    "shot": 82,
    "frames": [6320, 6399],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

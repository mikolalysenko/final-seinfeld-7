"""The native shot 69 camera and the crew around the window mark."""

CUT = {
    "shot": 69,
    "frames": [5110, 5162],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

"""The native shot 70 camera and the crew around the george mark."""

CUT = {
    "shot": 70,
    "frames": [5163, 5297],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

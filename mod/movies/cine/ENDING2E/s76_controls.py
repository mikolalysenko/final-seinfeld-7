"""The native shot 76 camera and the crew around the controls mark."""

CUT = {
    "shot": 76,
    "frames": [5805, 5849],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

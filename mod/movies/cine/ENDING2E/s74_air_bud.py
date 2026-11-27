"""The native shot 74 camera and the crew around Air Bud's mark."""

CUT = {
    "shot": 74,
    "frames": [5643, 5712],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

"""The native shot 72 camera and the crew around Air Bud's mark."""

CUT = {
    "shot": 72,
    "frames": [5433, 5572],
    "samples": 48,
    "plate": {"fn": "bridge_plate:cabin", "over": "bridge_plate:fittings"},
}


def build(c):
    from bridge import build as stage

    stage(c)

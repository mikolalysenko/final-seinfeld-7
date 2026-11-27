"""The held ledge performance from the original shot 20 camera."""

CUT = {
    "shot": 20,
    "frames": [1393, 1531],
    "samples": 64,
    "plate": {"fn": "ledge_plate:wall", "over": "performance:band"},
}


def build(c):
    from hanging import build as stage

    stage(c)

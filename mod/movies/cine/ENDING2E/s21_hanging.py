"""The held ledge performance from the original shot 21 camera."""

CUT = {
    "shot": 21,
    "frames": [1532, 1574],
    "samples": 64,
    "plate": {"fn": "ledge_plate:wall", "over": "performance:band"},
}


def build(c):
    from hanging import build as stage

    stage(c)

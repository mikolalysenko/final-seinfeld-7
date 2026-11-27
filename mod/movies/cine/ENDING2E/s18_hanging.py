"""The held ledge performance from the original shot 18 camera."""

CUT = {
    "shot": 18,
    "frames": [1192, 1290],
    "samples": 64,
    "plate": {"fn": "ledge_plate:wall", "over": "performance:band"},
}


def build(c):
    from hanging import build as stage

    stage(c)

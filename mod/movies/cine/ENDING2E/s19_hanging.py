"""The held ledge performance from the original shot 19 camera."""

CUT = {
    "shot": 19,
    "frames": [1291, 1392],
    "samples": 64,
    "plate": {"fn": "ledge_plate:wall", "over": "performance:band"},
}


def build(c):
    from hanging import build as stage

    stage(c)

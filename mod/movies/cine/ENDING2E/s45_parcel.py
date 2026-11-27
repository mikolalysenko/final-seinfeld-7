"""The wrapped Final Package within the disc's original shot 45 lighting."""

CUT = {
    "shot": 45,
    "frames": [3946, 3949],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

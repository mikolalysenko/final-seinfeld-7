"""The wrapped Final Package within the disc's original shot 43 lighting."""

CUT = {
    "shot": 43,
    "frames": [3918, 3921],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

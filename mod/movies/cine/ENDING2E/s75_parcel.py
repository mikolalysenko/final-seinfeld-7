"""The wrapped Final Package within the disc's original shot 75 lighting."""

CUT = {
    "shot": 75,
    "frames": [5713, 5804],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

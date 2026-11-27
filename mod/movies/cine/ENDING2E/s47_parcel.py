"""The wrapped Final Package within the disc's original shot 47 lighting."""

CUT = {
    "shot": 47,
    "frames": [3971, 3975],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

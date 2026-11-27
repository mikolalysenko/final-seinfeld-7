"""The wrapped Final Package within the disc's original shot 41 lighting."""

CUT = {
    "shot": 41,
    "frames": [3901, 3908],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

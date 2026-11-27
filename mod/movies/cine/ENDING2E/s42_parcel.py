"""The wrapped Final Package within the disc's original shot 42 lighting."""

CUT = {
    "shot": 42,
    "frames": [3909, 3917],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

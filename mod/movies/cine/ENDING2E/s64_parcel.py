"""The wrapped Final Package within the disc's original shot 64 lighting."""

CUT = {
    "shot": 64,
    "frames": [4668, 4787],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

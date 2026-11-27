"""The wrapped Final Package within the disc's original shot 44 lighting."""

CUT = {
    "shot": 44,
    "frames": [3922, 3945],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

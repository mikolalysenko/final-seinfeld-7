"""The wrapped Final Package within the disc's original shot 40 lighting."""

CUT = {
    "shot": 40,
    "frames": [3798, 3900],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

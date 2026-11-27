"""The wrapped Final Package within the disc's original shot 91 lighting."""

CUT = {
    "shot": 91,
    "frames": [7291, 7670],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

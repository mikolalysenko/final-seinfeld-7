"""The wrapped Final Package within the disc's original shot 65 lighting."""

CUT = {
    "shot": 65,
    "frames": [4788, 4863],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

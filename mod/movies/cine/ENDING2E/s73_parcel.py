"""The wrapped Final Package within the disc's original shot 73 lighting."""

CUT = {
    "shot": 73,
    "frames": [5573, 5642],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

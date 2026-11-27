"""The wrapped Final Package within the disc's original shot 62 lighting."""

CUT = {
    "shot": 62,
    "frames": [4589, 4603],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

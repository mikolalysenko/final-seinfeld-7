"""The wrapped Final Package within the disc's original shot 98 lighting."""

CUT = {
    "shot": 98,
    "frames": [7716, 7732],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

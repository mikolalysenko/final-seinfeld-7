"""The wrapped Final Package within the disc's original shot 46 lighting."""

CUT = {
    "shot": 46,
    "frames": [3950, 3970],
    "samples": 1,
    "plate": {"fn": "parcel_surface:picture"},
}


def build(c):
    from parcel_surface import build as stage

    stage(c)

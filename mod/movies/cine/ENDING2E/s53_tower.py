"""Vandelay Tower in the original twisting storm."""

CUT = {
    "shot": 53,
    "frames": [4111, 4120],
    "samples": 1,
    "plate": {"fn": "tower:lettering"},
}


def build(c):
    from tower import build as stage

    stage(c)

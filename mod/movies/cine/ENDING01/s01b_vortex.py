"""The light closes into a turning vortex in the original camera."""

CUT = {
    "shot": 1,
    "frames": [181, 310],
    "note": "The light closes into a turning vortex",
    "plate": {"ff7": True},
    "samples": 1,
    "bloom": 0,
}


def build(c):
    import flight

    flight.drift(c)

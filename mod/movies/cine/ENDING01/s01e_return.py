"""The tunnel closes and flares white in the original camera."""

CUT = {
    "shot": 1,
    "frames": [566, 681],
    "note": "The tunnel closes and flares white",
    "plate": {"ff7": True},
    "samples": 1,
    "bloom": 0,
}


def build(c):
    import flight

    flight.drift(c)

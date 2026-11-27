"""The still starfield and gathering Lifestream in the original camera."""

CUT = {
    "shot": 1,
    "frames": [396, 565],
    "note": "The still starfield and gathering Lifestream",
    "plate": {"ff7": True},
    "samples": 1,
    "bloom": 0,
}


def build(c):
    import flight

    flight.drift(c)

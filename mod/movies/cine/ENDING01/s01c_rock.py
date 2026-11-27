"""Through the rock toward the stars in the original camera."""

CUT = {
    "shot": 1,
    "frames": [311, 395],
    "note": "Through the rock toward the stars",
    "plate": {"ff7": True},
    "samples": 1,
    "bloom": 0,
}


def build(c):
    import flight

    flight.drift(c)

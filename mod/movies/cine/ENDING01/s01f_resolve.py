"""Jerry steadies and faces the last confrontation in the original camera."""

CUT = {
    "shot": 1,
    "frames": [682, 768],
    "note": "Jerry steadies and faces the last confrontation",
    "plate": {"fn": "flight_plate:picture", "over": "flight_plate:foreground"},
    "samples": 16,
    "bloom": 0.055,
}


def build(c):
    import flight

    flight.flight(c, returning=True)

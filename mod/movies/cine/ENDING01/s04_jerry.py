"""Jerry looks back in the original camera."""

CUT = {
    "shot": 4,
    "frames": [822, 851],
    "note": "Jerry looks back",
    "plate": {"fn": "flight_plate:picture", "over": "flight_plate:foreground"},
    "samples": 16,
    "bloom": 0.055,
}


def build(c):
    import flight

    flight.flight(c, returning=True)

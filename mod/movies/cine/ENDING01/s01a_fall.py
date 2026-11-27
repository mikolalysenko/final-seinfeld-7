"""Jerry falls through undelivered mail and light in the original camera."""

CUT = {
    "shot": 1,
    "frames": [0, 180],
    "note": "Jerry falls through undelivered mail and light",
    "plate": {"fn": "flight_plate:picture", "over": "flight_plate:foreground"},
    "samples": 16,
    "bloom": 0.055,
}


def build(c):
    import flight

    flight.flight(c)

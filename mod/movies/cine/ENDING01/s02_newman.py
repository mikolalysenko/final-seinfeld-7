"""Newman alone with the mail still undelivered in the original camera."""

CUT = {
    "shot": 2,
    "frames": [769, 788],
    "note": "Newman alone with the mail still undelivered",
    "plate": {"fn": "flight_plate:picture", "over": "flight_plate:foreground"},
    "samples": 16,
    "bloom": 0.055,
}


def build(c):
    import flight

    flight.courier(c)

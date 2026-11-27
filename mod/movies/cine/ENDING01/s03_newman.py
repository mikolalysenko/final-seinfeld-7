"""Newman waits, perfectly calm in the original camera."""

CUT = {
    "shot": 3,
    "frames": [789, 821],
    "note": "Newman waits, perfectly calm",
    "plate": {"fn": "flight_plate:picture", "over": "flight_plate:foreground"},
    "samples": 16,
    "bloom": 0.055,
}


def build(c):
    import flight

    flight.courier(c)

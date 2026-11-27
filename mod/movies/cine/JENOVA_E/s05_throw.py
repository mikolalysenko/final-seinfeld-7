"""The heavy cover goes through the reverse shot."""

CUT = {
    "shot": 5, "frames": [405, 408],
    "note": "The heavy cover goes through the reverse shot",
    "plate": {"fn": "doorway:throw"},
}


def build(c):
    import handling

    handling.throw(c)

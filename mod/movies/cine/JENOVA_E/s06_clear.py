"""He follows through across the glass."""

CUT = {
    "shot": 6, "frames": [409, 413],
    "note": "He follows through across the glass",
    "plate": {"fn": "doorway:throw"},
}


def build(c):
    import handling

    handling.throw(c)

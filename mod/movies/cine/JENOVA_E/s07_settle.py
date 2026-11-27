"""Newman drops through the near edge as the chamber opens up."""

CUT = {
    "shot": 7, "frames": [414, 444],
    "note": "Newman drops through the near edge as the chamber opens up",
    "plate": {"fn": "doorway:throw"},
}


def build(c):
    import handling

    handling.throw(c)

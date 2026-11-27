"""Newman follows the original arc and heaves the silver cover loose."""

CUT = {
    "shot": 3, "frames": [285, 314],
    "note": "Newman follows the original arc and heaves the silver cover loose",
    "plate": {"fn": "doorway:pull"},
}


def build(c):
    import handling

    handling.pull(c)

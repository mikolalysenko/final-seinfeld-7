"""Newman braces beside the tank while the cover swings out."""

CUT = {
    "shot": 4, "frames": [375, 404],
    "note": "Newman braces beside the tank while the cover swings out",
    "plate": {"fn": "doorway:throw", "front": "doorway:tank_rim"},
}


def build(c):
    import handling

    handling.throw(c)

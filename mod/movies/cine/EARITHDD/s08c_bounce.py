"""The marked seal bounces across the polished dais."""

CUT = {
    "shot": 8, "frames": [761, 857],
    "note": "The marked seal bounces across the polished dais.",
    "plate": {"fn": "postmark:picture"},
}


def build(c):
    import postmark
    postmark.camera(c, 761)

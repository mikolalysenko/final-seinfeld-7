"""The postage seal comes free and falls past the railing."""

CUT = {
    "shot": 8, "frames": [669, 760],
    "note": "The postage seal comes free and falls past the railing.",
    "plate": {"fn": "postmark:picture"},
    "fade_in": 11,
}


def build(c):
    import postmark
    postmark.camera(c, 669)

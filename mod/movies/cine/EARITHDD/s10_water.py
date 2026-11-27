"""The seal drops between the piers and the water closes over it."""

CUT = {
    "shot": 10, "frames": [993, 1041],
    "note": "The seal drops between the piers and the water closes over it.",
    "plate": {"ff7": True},
}


def build(c):
    import postmark
    postmark.camera(c, 993)

"""The seal passes the illuminated pavilion and its stone piers."""

CUT = {
    "shot": 9, "frames": [858, 992],
    "note": "The seal passes the illuminated pavilion and its stone piers.",
    "plate": {"ff7": True},
}


def build(c):
    import postmark
    postmark.camera(c, 858)

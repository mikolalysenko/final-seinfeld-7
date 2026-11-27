"""The dissolve back to the field panorama."""

CUT = {
    "shot": 1, "frames": [102, 143], "samples": 48,
    "plate": {"fn": "view:wide"}, "fade_in": 40,
}


def build(c):
    from sanctuary import build
    build(c, profile=False)

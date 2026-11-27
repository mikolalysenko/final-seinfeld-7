"""The low profile of the petrified guardian."""

CUT = {
    "shot": 1, "frames": [73, 141], "samples": 48,
    "plate": {"fn": "view:close"}, "fade_in": 22,
}


def build(c):
    from sanctuary import build
    build(c, profile=True)

"""The sanctuary orbit from the side of the ledge to the moon behind Seto."""

CUT = {
    "shot": 1, "frames": [0, 94], "samples": 48,
    "plate": {"fn": "view:wide"},
}


def build(c):
    from sanctuary import build
    build(c)

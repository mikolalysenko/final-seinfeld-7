"""The final view of Jerry before the booth coda."""

CUT = {
    "shot": 98,
    "frames": [7710, 7715],
    "samples": 48,
    "plate": {"fn": "bridge_light:portrait", "over": "performance:band"},
    "bloom": 0.12,
}


def build(c):
    from portraits import stage

    stage(c, "jerry")

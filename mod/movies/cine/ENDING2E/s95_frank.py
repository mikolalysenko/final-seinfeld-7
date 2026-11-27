"""The final view of Frank before the booth coda."""

CUT = {
    "shot": 95, "frames": [7695, 7699], "samples": 48,
    "plate": {"fn": "bridge_light:portrait", "over": "performance:band"}, "bloom": .12,
}


def build(c):
    from portraits import stage
    stage(c, "frank")

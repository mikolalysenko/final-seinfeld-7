"""The final view of George before the booth coda."""

CUT = {
    "shot": 92, "frames": [7671, 7680], "samples": 48,
    "plate": {"fn": "bridge_light:portrait", "over": "performance:band"}, "bloom": .12,
}


def build(c):
    from portraits import stage
    stage(c, "george")

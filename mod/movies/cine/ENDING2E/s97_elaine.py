"""The final view of Elaine before the booth coda."""

CUT = {
    "shot": 97, "frames": [7705, 7709], "samples": 48,
    "plate": {"fn": "bridge_light:portrait", "over": "performance:band"}, "bloom": .12,
}


def build(c):
    from portraits import stage
    stage(c, "elaine")

"""The final view of Air Bud before the booth coda."""

CUT = {
    "shot": 93, "frames": [7681, 7688], "samples": 48,
    "plate": {"fn": "bridge_light:portrait", "over": "performance:band"}, "bloom": .12,
}


def build(c):
    from portraits import stage
    stage(c, "lil_jerry")

"""The final view of Peterman before the booth coda."""

CUT = {
    "shot": 94, "frames": [7689, 7694], "samples": 48,
    "plate": {"fn": "bridge_light:portrait", "over": "performance:band"}, "bloom": .12,
}


def build(c):
    from portraits import stage
    stage(c, "peterman")

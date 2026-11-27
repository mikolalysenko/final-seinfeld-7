"""The final view of Susan before the booth coda."""

CUT = {
    "shot": 98, "frames": [7744, 7787], "samples": 48,
    "plate": {"color": [0, 0, 0], "over": "bridge_light:motes"}, "bloom": .12,
}


def build(c):
    from portraits import stage
    stage(c, "susan")

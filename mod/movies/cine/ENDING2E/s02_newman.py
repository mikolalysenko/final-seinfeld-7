"""The newman performance in shot 2 of the finale."""

from performance import stage

CUT = {
    "shot": 2,
    "frames": [15, 18],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "newman", 0, 150)

"""The lifestream performance in shot 7 of the finale."""

from performance import stage

CUT = {
    "shot": 7,
    "frames": [675, 754],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "lifestream", 151, 794)

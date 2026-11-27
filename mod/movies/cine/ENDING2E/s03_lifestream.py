"""The lifestream performance in shot 3 of the finale."""

from performance import stage

CUT = {
    "shot": 3,
    "frames": [151, 314],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "lifestream", 151, 794)

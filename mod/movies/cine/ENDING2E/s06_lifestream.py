"""The lifestream performance in shot 6 of the finale."""

from performance import stage

CUT = {
    "shot": 6,
    "frames": [568, 674],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "lifestream", 151, 794)

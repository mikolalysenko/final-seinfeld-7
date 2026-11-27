"""The lifestream performance in shot 4 of the finale."""

from performance import stage

CUT = {
    "shot": 4,
    "frames": [315, 563],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "lifestream", 151, 794)

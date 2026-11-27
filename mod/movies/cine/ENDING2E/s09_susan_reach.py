"""The susan reach performance in shot 9 of the finale."""

from performance import stage

CUT = {
    "shot": 9,
    "frames": [795, 824],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "susan_reach", 795, 914)

"""The susan reach performance in shot 10 of the finale."""

from performance import stage

CUT = {
    "shot": 10,
    "frames": [825, 914],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "susan_reach", 795, 914)

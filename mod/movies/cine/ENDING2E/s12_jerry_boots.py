"""The jerry boots performance in shot 12 of the finale."""

from performance import stage

CUT = {
    "shot": 12,
    "frames": [970, 991],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "jerry_boots", 970, 991)

"""The jerry fall performance in shot 13 of the finale."""

from performance import stage

CUT = {
    "shot": 13,
    "frames": [1006, 1022],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "jerry_fall", 991, 1022)

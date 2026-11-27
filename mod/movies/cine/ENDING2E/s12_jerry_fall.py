"""The jerry fall performance in shot 12 of the finale."""

from performance import stage

CUT = {
    "shot": 12,
    "frames": [991, 1005],
    "fade_in": 1,
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "jerry_fall", 991, 1022)

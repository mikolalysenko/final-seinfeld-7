"""The cliff rescue in shot 15 of the finale."""

from performance import stage

CUT = {
    "shot": 15,
    "frames": [1039, 1132],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "rescue_sequence", 1023, 1191)

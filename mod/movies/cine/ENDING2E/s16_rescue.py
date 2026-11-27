"""The cliff rescue in shot 16 of the finale."""

from performance import stage

CUT = {
    "shot": 16,
    "frames": [1133, 1145],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "rescue_sequence", 1023, 1191)

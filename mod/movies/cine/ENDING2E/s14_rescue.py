"""The cliff rescue in shot 14 of the finale."""

from performance import stage

CUT = {
    "shot": 14,
    "frames": [1023, 1038],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "rescue_sequence", 1023, 1191)

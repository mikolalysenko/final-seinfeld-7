"""The elaine ledge performance in shot 11 of the finale."""

from performance import stage

CUT = {
    "shot": 11,
    "frames": [915, 969],
    "samples": 96,
    "bloom": 0.26,
    "plate": {"color": [0, 0, 0], "over": "performance:band"},
}


def build(c):
    stage(c, "elaine_ledge", 915, 969)

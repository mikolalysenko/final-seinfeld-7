"""The original crater view in shot 27 with the regrouping party."""

CUT = {
    "shot": 27,
    "frames": [1895, 1964],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "performance:band"},
}


def build(c):
    from company import build as stage

    stage(c)

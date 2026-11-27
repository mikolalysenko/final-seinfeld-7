"""The original crater view in shot 30 with the regrouping party."""

CUT = {
    "shot": 30,
    "frames": [2105, 2194],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "performance:band"},
}


def build(c):
    from company import build as stage

    stage(c)

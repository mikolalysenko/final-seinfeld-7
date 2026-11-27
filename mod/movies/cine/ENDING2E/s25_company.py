"""The original crater view in shot 25 with the regrouping party."""

CUT = {
    "shot": 25,
    "frames": [1750, 1854],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "performance:band"},
}


def build(c):
    from company import build as stage

    stage(c)

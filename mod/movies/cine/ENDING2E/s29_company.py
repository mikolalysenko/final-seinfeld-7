"""The original crater view in shot 29 with the regrouping party."""

CUT = {
    "shot": 29,
    "frames": [2025, 2104],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "performance:band"},
}


def build(c):
    from company import build as stage

    stage(c)

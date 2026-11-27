"""The original crater view in shot 32 with the regrouping party."""

CUT = {
    "shot": 32,
    "frames": [2315, 2374],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "performance:band"},
}


def build(c):
    from company import build as stage

    stage(c)

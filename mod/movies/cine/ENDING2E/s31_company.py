"""The original crater view in shot 31 with the regrouping party."""

CUT = {
    "shot": 31,
    "frames": [2195, 2314],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "performance:band"},
}


def build(c):
    from company import build as stage

    stage(c)

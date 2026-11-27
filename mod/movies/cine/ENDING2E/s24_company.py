"""The original crater view in shot 24 with the regrouping party."""

CUT = {
    "shot": 24,
    "frames": [1715, 1749],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "company_plate:foreground"},
}


def build(c):
    from company import build as stage

    stage(c)

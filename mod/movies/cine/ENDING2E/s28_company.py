"""The original crater view in shot 28 with the regrouping party."""

CUT = {
    "shot": 28,
    "frames": [1965, 2024],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "company_plate:foreground"},
}


def build(c):
    from company import build as stage

    stage(c)

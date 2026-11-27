"""The original crater view in shot 22 with the regrouping party."""

CUT = {
    "shot": 22,
    "frames": [1575, 1594],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "company_plate:foreground"},
}


def build(c):
    from company import build as stage

    stage(c)

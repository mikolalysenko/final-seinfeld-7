"""The original crater view in shot 26 with the regrouping party."""

CUT = {
    "shot": 26,
    "frames": [1855, 1894],
    "samples": 48,
    "plate": {"fn": "company_plate:rock", "over": "company_plate:foreground"},
}


def build(c):
    from company import build as stage

    stage(c)

"""Elaine faints and George kneels beside her before looking toward the crater."""

CUT = {
    "shot": 6,
    "frames": [661, 796],
    "engine": "eevee",
    "samples": 32,
    "plate": {"fn": "collapse:eruption", "over": "collapse:glare"},
    "note": "Elaine faints and George kneels beside her before looking toward the crater",
}


def build(c):
    import study

    study.build(c)

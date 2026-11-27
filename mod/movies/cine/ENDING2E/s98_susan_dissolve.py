"""The parcel and its light dissolve into Susan before her eyes open."""

CUT = {
    "shot": 98,
    "frames": [7733, 7743],
    "samples": 48,
    "plate": {"fn": "parcel_surface:dissolve", "over": "bridge_light:motes"},
}


def build(c):
    from portraits import stage

    stage(c, "susan")
    c.opacity(7733, 0)
    c.opacity(7743, 0.22, ease="smooth")

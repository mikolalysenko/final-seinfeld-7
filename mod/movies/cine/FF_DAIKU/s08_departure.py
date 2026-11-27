"""The gallery passes between the camera and the erupting crater."""

CUT = {
    "shot": 8,
    "frames": [928, 964],
    "engine": "eevee",
    "samples": 24,
    "plate": {"fn": "gallery:background", "front": "gallery:rail"},
    "note": "The crew passes behind the brass rail as the Highwind clears the crater",
}


def build(c):
    import gallery

    gallery.pass_camera(c)

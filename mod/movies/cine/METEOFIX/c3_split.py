"""f114-156: through FF7's flash, close over the splits in the Package's face: the paper torn
and burning along them, taped across, stumps poking out, FF7's lightning crackling over it."""
import common

CUT = {
    "shot": 1, "frames": [114, 155],
    "note": "close over the burning, taped splits in the face",
    "plate": {"ff7": True, "front": "mattes:discharge"},
    "fade_in": 8, "bloom": 0.15,
}


def build(c):
    first, last = CUT["frames"]
    common.package(c)
    common.debris(c, first, last)
    c.camera.key(first, pos=(6.0, -56.0, -16.0), target=(-4.0, -20.0, -2.0), zoom=420, ease="linear")
    c.camera.key(last, pos=(0.0, -54.0, -12.0), target=(-8.0, -20.0, 0.0), zoom=420, ease="linear")
    common.lights(c, first, last)

"""f84-120: low over the Package's face near its top edge, space above it, where FF7's column of
blue energy strikes (FF7's lightning, over the render); stumps, torn kraft and peanuts drift
above. Dissolves in from the turn (f84-90) and out through FF7's flash (f114-120)."""
import common

CUT = {
    "shot": 1, "frames": [84, 120],
    "note": "low over the face near its top edge where FF7's energy column strikes",
    "plate": {"ff7": True, "front": "mattes:discharge"},
    "fade_in": 6, "bloom": 0.15,
}


def build(c):
    first, last = CUT["frames"]
    common.package(c)
    common.debris(c, first, last)
    c.camera.key(first, pos=(-22.0, -62.0, -4.0), target=(-14.0, -20.0, 24.0), zoom=360, ease="linear")
    c.camera.key(last, pos=(-17.0, -60.0, -2.0), target=(-10.0, -20.0, 25.0), zoom=360, ease="linear")
    common.lights(c, first, last)

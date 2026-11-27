"""Shot 1, Jerry's part (f0-132): he climbs the tower's ladder toward FF7's camera with the
microphone stand across his back, stops and looks up over his shoulder with his mouth falling
open as the airship comes, flattens himself against the ladder as its hull goes over, peeks, and
climbs on, small at the bottom of the picture as FF7's camera rises away (common.staging). From
f133 the airship, Junon and the searchlights are FF7's.

Plate: FF7's frames with Cloud (body, hair, boots) taken out as SAM 2 silhouettes and filled with the
tower from other frames of FF7's move (s01_climb.clean.json, T290; it was backs.smudged's column fill,
which streaked)."""
from common import staging

CUT = {
    "shot": 1, "frames": [0, 132],
    "note": "Jerry climbs the ladder, gapes up at the airship, ducks flat as it goes over, peeks and climbs on",
    "plate": {"fn": "tower:backdrop", "clean": True},
}


def build(c):
    staging(c)

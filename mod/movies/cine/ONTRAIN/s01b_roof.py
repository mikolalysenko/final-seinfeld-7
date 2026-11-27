"""Shot 1, second part (f60-92): close on the car's roof (common.roof). Jerry on one knee tugs
his lapels straight; he sees the tunnel and ducks his head; the microphone over his shoulder
meets the lintel in a burst of sparks and lays him flat on his back, feet up; in the dark he
sits up and feels for his hair as the roof carries him out of the picture. F59 (bare roof) and f93-104
(the dark) are FF7's.

Plate: FF7's frames with Cloud wiped out row by row (wipes.roof)."""
from common import roof

CUT = {
    "shot": 1, "frames": [60, 92],
    "note": "Jerry straightens his jacket, ducks for the tunnel; the microphone does not: sparks, and he is flat on his back",
    "plate": {"fn": "wipes:roof"},
    "bloom": 0.6,
}


def build(c):
    roof(c)

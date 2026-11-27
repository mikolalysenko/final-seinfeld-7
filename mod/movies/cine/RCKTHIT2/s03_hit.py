"""Shot 3 (f369-372): the rocket goes into the ring: the flash. The staging is one move across three shots (common.approach)."""
from common import approach

CUT = {
    "shot": 3, "frames": [369, 372],
    "note": "the rocket goes into the ring: the flash",
    "plate": {"ff7": True, "over": "mattes:atmosphere"},
    "bloom": 0.035,
}


def build(c):
    approach(c)

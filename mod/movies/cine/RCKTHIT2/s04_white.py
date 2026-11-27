"""Shot 4 (f373-383): the flash takes the picture. The staging is one move across three shots (common.approach)."""
from common import approach

CUT = {
    "shot": 4, "frames": [373, 383],
    "note": "the flash takes the picture",
    "plate": {"ff7": True, "over": "mattes:atmosphere"},
    "bloom": 0.035,
}


def build(c):
    approach(c)

"""Shot 2 (f240-368): the Final Package dead ahead, growing until its cancellation ring fills the frame. The staging is one move across three shots (common.approach)."""
from common import approach

CUT = {
    "shot": 2, "frames": [240, 368],
    "note": "the Final Package dead ahead, growing until its cancellation ring fills the frame",
    "plate": {"ff7": True, "over": "mattes:atmosphere"},
    "bloom": 0.035,
}


def build(c):
    approach(c)

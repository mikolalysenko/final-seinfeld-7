"""Shot 1 (f769-838): Elaine chews by the Mako pipe, the stump in her other hand; a nibble as the camera comes round.
One staging with the cuts beside it (common.alley)."""
from common import alley

CUT = {
    "shot": 1, "frames": [769, 838],
    "note": "Elaine chews by the Mako pipe, the stump in her other hand; a nibble as the camera comes round",
    # the clean plate (T288, s01b_top.clean.json): her silhouette filled with the alley from other
    # frames, as in the walk out after it, so the set is the same across the cuts of the one camera move
    "plate": {"ff7": True, "clean": True},
}


def build(c):
    alley(c)

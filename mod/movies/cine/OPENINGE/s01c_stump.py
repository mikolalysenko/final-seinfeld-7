"""Shot 1 (f839-884): chewing; the stump goes over her shoulder; the last of the top.
One staging with the cuts beside it (common.alley)."""
from common import alley

CUT = {
    "shot": 1, "frames": [839, 884],
    "note": "chewing; the stump goes over her shoulder; the last of the top",
    # the clean plate (T288, s01c_stump.clean.json): her silhouette filled with the alley from other
    # frames, as in the walk out after it, so the set is the same across the cuts of the one camera move
    "plate": {"ff7": True, "clean": True},
}


def build(c):
    alley(c)

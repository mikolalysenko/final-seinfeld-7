"""Shot 1 (f885-990): she walks out to the street with the bag, licks her thumb, takes out the next one. One staging with the cuts beside it (common.alley)."""
from common import alley

CUT = {
    "shot": 1, "frames": [885, 990],
    "note": "she walks out to the street with the bag, licks her thumb, takes out the next one",
    # the clean plate (T288, s01d_walk.clean.json): her silhouette filled with the street from other
    # frames, where the keyed box smudge blurred the pillar, the awning and the rope posts
    "plate": {"ff7": True, "clean": True},
}


def build(c):
    alley(c)

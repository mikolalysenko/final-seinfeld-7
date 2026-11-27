"""Shot 2 (f998-1014): across the street as the truck's wheel clears: Elaine at the kerb with
her bag, until the truck's front covers her (f1015-1027 are FF7's: the truck fills them)."""
from common import kerb

CUT = {
    "shot": 2, "frames": [998, 1014],
    "note": "Elaine at the kerb with her bag, before the truck passes",
    # no "front" here: the doorway behind her head is as dark as a silhouette
    # FF7's girl smudged out inside her own SAM silhouette, not the whole box (kerb.py, T305)
    "plate": {"fn": "kerb:silhouette", "grow": 3, "near": 8, "feather": 2,
              "box": [[998, 178, 44, 232, 223], [1000, 176, 52, 226, 210], [1004, 174, 58, 222, 199], [1014, 174, 70, 218, 187]]},
}


def build(c):
    kerb(c)

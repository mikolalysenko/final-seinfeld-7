"""Shot 6 (f145-190): straight down from above. Jerry goes past the lens and away into the fog
on his back, looking up at us and still giving the shrug from the girder, turning slowly, until
he is a speck and gone (common.fog_scene). The original fog continues after he disappears.

The fog and reactor remain in the native aerial view as Jerry recedes."""
from common import fog_scene

CUT = {
    "shot": 6, "frames": [145, 190],
    "note": "Jerry falls away into the fog on his back, shrugging, until he is a speck",
    "plate": {"fn": "backs:fog"},
}


def build(c):
    fog_scene(c)

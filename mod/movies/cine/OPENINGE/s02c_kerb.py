"""Shot 2 (f1084-1112): the camera is far up the street and rising; Elaine is twenty pixels
of the crowd at the kerb, where FF7's girl was a sliver of pink dress. After f1112 nothing of
her can be told from the street and the frames are FF7's."""
from common import kerb

CUT = {
    "shot": 2, "frames": [1084, 1112],
    "note": "Elaine, small, still at the kerb as the camera leaves the street",
    # FF7's girl smudged out inside her own SAM silhouette, not the whole box (kerb.py, T305)
    "plate": {"fn": "kerb:silhouette", "grow": 2, "near": 4, "feather": 1.5, "front": 4.5,
              "box": [[1084, 180, 144, 195, 180], [1094, 179, 144, 194, 180], [1104, 171, 146, 186, 180], [1108, 164, 140, 180, 172],
                        [1112, 158, 134, 174, 164]]},
}


def build(c):
    kerb(c)

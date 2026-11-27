"""Shot 1, first part (f0-58): the wall, the jump and the landing, in FF7's one camera move
(common.leap). Jerry walks up to the edge of the overpass wall with the stand across his back,
looks over and teeters, shrugs, pinches his nose and goes off like a man into a pool; at the
top of the jump the pose goes and he comes down flailing; he lands on a car's roof, wobbles and
has it as the camera sweeps in past him.

Plate: FF7's frames with Cloud smudged out, in a box that follows him (his hair tracked by
colour, f0-43; read off the frames after that, where he is in shadow). The lit wall he walks
up behind stays in front of Jerry's legs (f0-12, wipes.wall). The shadow that falls down the
wall (f35-42) is outside the box and stays: it is Jerry's now."""
from common import leap

CUT = {
    "shot": 1, "frames": [0, 58],
    "note": "Jerry at the wall's edge with his microphone stand: a shrug, the pool jump, the wobble on the car's roof",
    "plate": {"ff7": True, "feather": 2, "front": "wipes:wall",
              "erase": [[0, 121, 0, 169, 45], [2, 119, 0, 167, 44], [4, 118, 0, 166, 45], [6, 119, 0, 167, 46], [8, 118, 0, 166, 45],
                        [10, 118, 0, 166, 45], [12, 117, 0, 165, 50], [14, 116, 0, 164, 55], [16, 115, 5, 163, 60], [18, 114, 10, 162, 65],
                        [20, 114, 14, 162, 69], [22, 113, 18, 161, 73], [24, 112, 22, 160, 77], [26, 112, 26, 160, 81], [28, 114, 30, 162, 85],
                        [30, 112, 23, 166, 86], [32, 112, 12, 166, 75], [34, 111, 5, 165, 68], [36, 113, 0, 167, 62], [38, 116, 2, 170, 65],
                        [40, 118, 16, 172, 79], [42, 122, 47, 176, 110], [43, 125, 66, 179, 129],
                        [44, 126, 92, 172, 134], [45, 122, 100, 170, 144], [46, 118, 104, 168, 153], [47, 116, 100, 168, 151],
                        [48, 112, 86, 164, 147], [49, 110, 80, 162, 143], [50, 104, 70, 160, 141], [51, 94, 60, 154, 141],
                        [52, 90, 50, 152, 136], [53, 76, 42, 148, 146], [54, 56, 32, 144, 158], [55, 20, 20, 126, 178],
                        [56, 0, 10, 114, 178], [57, 0, 10, 98, 178], [58, 0, 14, 62, 178]]},
}


def build(c):
    leap(c)

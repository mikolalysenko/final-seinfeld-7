"""Shot 2 (f1028-1066): the truck has gone; Elaine bites the next top while FF7's passers-by
cross in front of her (their silhouettes stay in front: the plate's "front"). F1067-1083 are
FF7's: a man walking toward the camera covers her."""
from common import kerb

CUT = {
    "shot": 2, "frames": [1028, 1066],
    "note": "Elaine bites the next top; FF7's passers-by cross in front of her",
    # "front": the passers-by are black (1-3 of 255); the doorway behind her head is 5-10 and must not count
    # FF7's girl smudged out inside her own SAM silhouette, not the whole box (kerb.py, T305)
    "plate": {"fn": "kerb:silhouette", "grow": 3, "near": 8, "feather": 2, "front": 4.5,
              "box": [[1028, 166, 80, 208, 182], [1030, 166, 82, 208, 180], [1042, 172, 92, 206, 165], [1054, 174, 100, 204, 163],
                        [1066, 180, 106, 204, 161]]},
}


def build(c):
    kerb(c)

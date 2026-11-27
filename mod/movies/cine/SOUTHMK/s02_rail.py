"""Shot 2 (f50-64): close on Elaine at the railing, the reactor's tank with its big 05 beside her.
She is looking down where Jerry went when the tank goes up; she looks round at it, the fire
lights her face, her head snaps away and her forearm comes up, and the blast shoves her back
(common.railing_scene).

The original reactor flashes through the railing as Elaine recoils."""
from common import railing_scene

CUT = {
    "shot": 2, "frames": [50, 64],
    "note": "Elaine at the railing; the tank blows behind her and she turns away, arm over her face",
    "plate": {"fn": "backs:rail"},
}


def build(c):
    railing_scene(c)

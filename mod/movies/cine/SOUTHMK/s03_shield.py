"""Shot 3 (f65-119): the blast. Elaine is down on the catwalk facing the fire; George scurries
in bent double, pulls her up onto her knees and crouches behind her, so she is between him and
the fire. He peeks over her shoulder; she turns round and glares at him; he swings the two of
them round so his back is to the fire and hunches over her as it washes past (common.blast_scene).
The story's facts stand (George gets Elaine out, docs/STORY.md ch. 3): it just takes him a moment.

The two figures turn between the original steelwork and the moving fire."""
from common import blast_scene

CUT = {
    "shot": 3, "frames": [65, 119],
    "note": "George hides behind Elaine from the blast; she glares; he swings round and shields her",
    "plate": {"fn": "shelter_plate:blast"},
}


def build(c):
    from shelter import fit
    george, elaine = blast_scene(c)
    fit(c, george, elaine)

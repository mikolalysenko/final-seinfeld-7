"""Shot 1, first part (f660-768): the stars go out and Elaine's face comes up out of the dark,
green in the light of the Mako drifting past it, chewing. What is left of a muffin's top comes
up into the picture; she bites it, crumbs fall, and she chews on with her cheek full
(common.closeup: one head, a jaw and a cheek that work)."""
from common import closeup

CUT = {
    "shot": 1, "frames": [660, 768],
    "note": "the stars become Elaine's face in the Mako light: a bite of the top, and she chews",
    "plate": {"color": [0, 0, 0]},
    "fade_in": 8,
    "bloom": 0.0,             # as the alley after it (T305: the grade does not change at the cut)
}


def build(c):
    closeup(c)

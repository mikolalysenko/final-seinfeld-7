"""Shot 1 (f88-198): the cell's window. As FF7's camera comes round to it, the Final Package
slides into view from behind the window's top frame where FF7's Meteor does, its address label
first, and hangs there in its ring of fire, the frame still across its top. The cell, the
window, the red sky and the black moon are FF7's frames; before f88 nothing of the Meteor is
in the picture and the frames are FF7's."""
from common import hang, sunset
from mattes import SKY

CUT = {
    "shot": 1, "frames": [88, 198],
    "note": "the Final Package comes into the cell window from behind its top frame",
    "plate": {"fn": "mattes:plate", "front": "mattes:wall"},
    "bloom": 0.2,
}


def build(c):
    pk, fl, cams = hang(c, 88, 198, SKY, 0.1113, {88: (0.55, 0.12), 198: (0.3, 0.05)})
    sunset(c, cams[150][1])

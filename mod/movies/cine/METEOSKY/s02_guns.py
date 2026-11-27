"""Shot 2 (f199-260): Junon's wall. A guard at a gun emplacement, the Final Package burning in
the top left corner of the red sky above him, half out of the picture, where FF7's Meteor is.
The camera does not move. The sky, the pale moon, the guns and the guard are FF7's frames."""
from common import hang, sunset
from mattes import SKY2

CUT = {
    "shot": 2, "frames": [199, 260],
    "note": "the Final Package over Junon's guns",
    "plate": {"ff7": True},
    "bloom": 0.2,
}


def build(c):
    pk, fl, cams = hang(c, 199, 260, SKY2, 0.105, {199: (0.45, 0.1), 260: (0.36, 0.06)})
    sunset(c, cams[199][1])

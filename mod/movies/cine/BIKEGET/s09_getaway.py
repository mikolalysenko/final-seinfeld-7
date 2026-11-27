"""The door opens; Jerry advances into close-up while Susan swings wide beside him."""
from route import coverage

CUT = {"shot": 9, "frames": [456, 516], "note": "Escape from the service door into the display corridor",
       "plate": {"fn": "lobby_plates:corridor", "front": "lobby_plates:doorway"}, "samples": 48}

SCOOTER = [(456, 45, 133, 6, 24, 0), (466, 65, 133, 8, 24, 0), (471, 88, 139, 17, 24, 0),
           (477, 112, 145, 24, 18, 0), (482, 126, 165, 38, 10, -2),
           (486, 127, 215, 68, -12, 1), (491, 115, 277, 115, -24, 3),
           (495, 138, 281, 125, -26, 0), (501, 132, 281, 124, -24, 0),
           (516, 132, 281, 124, -24, 0)]
CART = [(456, 43, 133, 6, 18, 0), (469, 65, 133, 6, 18, 0), (475, 90, 137, 11, 24, 0),
        (483, 136, 148, 19, 27, 0), (490, 185, 157, 26, 45, 0),
        (496, 248, 170, 35, 48, 0), (502, 282, 177, 40, 46, 0),
        (506, 287, 177, 40, 44, 0), (516, 287, 177, 40, 44, 0)]


def build(c):
    coverage(c, 456, 516, SCOOTER, CART, 9)

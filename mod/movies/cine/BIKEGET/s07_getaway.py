"""Scooter first, then the loaded cart climbs the brass-sided stair flight."""
from route import coverage

CUT = {"shot": 7, "frames": [401, 430], "note": "Climbing the lobby stairs",
       "plate": {"fn": "lobby_plates:ascent", "front": "lobby_plates:near_balustrade"}, "samples": 48}

SCOOTER = [(401, 37, 205, 65, 135, -16), (404, 103, 189, 52, 138, -17),
           (409, 181, 159, 39, 140, -18), (415, 242, 125, 26, 146, -18),
           (423, 281, 96, 16, 150, -14), (430, 307, 73, 10, 152, -6)]
CART = [(401, -340, 308, 145, 132, -8), (406, -108, 262, 103, 134, -12),
        (409, 6, 234, 76, 137, -15), (412, 88, 205, 61, 140, -17),
        (418, 176, 166, 40, 142, -18), (424, 211, 137, 29, 145, -18),
        (430, 239, 113, 23, 147, -15)]


def build(c):
    coverage(c, 401, 430, SCOOTER, CART, 7, tilt=9, jolt=.032)

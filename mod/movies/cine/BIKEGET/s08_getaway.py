"""From the foot of the next flight, Jerry drops past the lens and Susan follows."""
from route import coverage

CUT = {"shot": 8, "frames": [431, 455], "note": "Scooter and loaded cart descend on separate tracks",
       "plate": {"fn": "lobby_plates:descent"}, "samples": 48}

SCOOTER = [(431, 148, 53, 15, -3, 13), (437, 145, 70, 21, -4, 15),
           (442, 137, 102, 34, -5, 15), (446, 120, 149, 54, -6, 16),
           (450, 94, 245, 91, -7, 18), (453, 45, 454, 155, -7, 16),
           (455, -26, 740, 235, -8, 12)]
CART = [(431, 182, 12, 8, 4, 9), (436, 183, 33, 13, 4, 12),
        (442, 194, 54, 17, 5, 16), (448, 202, 72, 24, 5, 16),
        (452, 213, 93, 32, 5, 17), (455, 231, 118, 42, 6, 16)]


def build(c):
    coverage(c, 431, 455, SCOOTER, CART, 8, tilt=7, jolt=.021)

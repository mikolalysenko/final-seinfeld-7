"""Jerry accelerates away and the cart sweeps past the same low lens."""
from route import coverage

CUT = {"shot": 14, "frames": [660,681], "note": "The scooter recedes as the cart overtakes the camera",
       "plate": {"fn": "highway_plate:launch"}, "samples": 48}
SCOOTER = [(660,167,225,280,-157,0),(662,112,146,81,-159,0),(665,74,110,34,-163,0),
           (670,61,98,21,-168,0),(677,52,96,15,-171,0),(681,49,93,11,-174,0)]
CART = [(660,1150,620,250,-151,0),(670,1100,450,230,-151,0),(674,610,215,185,-151,0),
        (678,466,174,164,-150,0),(681,325,153,148,-145,0)]


def build(c):
    coverage(c,660,681,SCOOTER,CART,14,tilt=1.5)

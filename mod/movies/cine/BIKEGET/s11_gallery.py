"""The vehicles head for the giant showroom window, over the low rear camera."""
from route import coverage

CUT = {"shot": 11, "frames": [564,586], "note": "Scooter and cart race past the low gallery lens",
       "plate": {"fn": "lobby_plates:gallery"}, "samples": 48}
SCOOTER=[(564,186,228,128,-163,0),(568,158,213,116,-165,0),(573,124,196,91,-169,0),
         (578,120,178,43,-176,0),(584,120,163,22,-178,0),(586,120,159,17,-178,0)]
CART=[(564,1100,520,230,-151,0),(580,800,395,200,-154,0),(583,484,290,159,-153,0),
      (586,268,229,116,-153,0)]


def build(c):
    coverage(c,564,586,SCOOTER,CART,11)

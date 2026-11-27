"""The cart breaks the glazed display; Jerry swerves around the debris after it."""
from route import coverage

CUT = {"shot": 6, "frames": [360,400], "note": "Court-side camera at the breaking glass display",
       "plate": {"fn": "showcase:plate", "over": "showcase:glass"}, "samples": 48}

CART = [(360,104,112,2,-5,0),(368,112,119,9,-5,0),(373,102,139,23,-11,-4),
        (379,82,166,38,-13,7),(383,66,192,52,-17,0),(388,4,250,88,-23,0),
        (392,-74,331,132,-17,0),(395,-214,424,152,-18,0),(400,-390,520,160,-20,0)]
SCOOTER = [(360,108,111,1,12,0),(371,126,120,6,27,0),(376,152,134,13,37,0),(381,192,143,18,33,0),
           (385,200,149,20,34,1),(389,241,171,29,13,-2),(393,257,202,45,-8,0),
           (397,245,252,68,-22,-3),(400,223,315,97,-22,0)]


def build(c):
    coverage(c,360,400,SCOOTER,CART,6)
    # The shots before impact see the passengers through the intact display pane.
    # Its original reflection is laid back over them by the plate's foreground pass.

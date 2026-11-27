"""Susan glances through the near side of the windscreen as Elaine looks over."""
import math

import gang
import vehicles
from sequence import passengers

CUT = {"shot": 10, "frames": [517, 532], "note": "Driver-side window reaction",
       "plate": {"fn": "lobby_plates:cab_wall"}, "samples": 48}


def build(c):
    cart = c.prop(vehicles.cart, name="golf cart")
    cart.key(517)
    passengers(c, cart, 517, 532, 10)
    for f in range(517, 533):
        eye = c.actors["susan"].where(f, "head", .43)
        gang.frame_point(c, f, eye, -48, 5, 1.88, (113,77+1.2*math.sin(f*.4)), zoom=285)
    c.sun(az=-42, el=34, strength=1.8, color=(.92,.93,1), angle=17)
    c.ambient(.34,(.60,.64,.78))
    c.lamp((-.9,-1.8,1.8), 48,(.80,.88,1),radius=.6)
    c.lamp((1.3,.9,2.4), 115,(1,.79,.60),radius=.55)

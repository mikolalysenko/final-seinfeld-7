"""The loaded tailgate passes the lens and recedes under the native highway gantries."""
import gang
import vehicles
from sequence import passengers
from contact import ground
from route import key_path

CUT = {"shot": 15, "frames": [682,750], "note": "The cart's overloaded rack recedes down the highway",
       "plate": {"fn": "convoy_plate:background"}, "samples": 48}

# The first axle stays beyond the near plane. Measure its hub and apparent
# radius in the original, then place the whole cart behind that contact.
CART = [(682, 178.9, 169.2, 110.6, -141, 0),
        (683, 158.4, 156.4, 94.5, -149, 0),
        (684, 135.1, 148.1, 82.6, -153, 0),
        (685, 116.8, 143.5, 72.2, -156, 0),
        (686, 94.4, 141.5, 61.7, -159, 0),
        (689, 56.2, 142.3, 43.5, -165, 0),
        (695,13,147,29,-171,0),(701,31,147,23,-167,0),
        (707,69,146,18,-164,0),(715,91,144,13,-167,0),(721,79,142,9,-172,0),
        (729,89,138,5.5,-167,0),(733,98,135,3,-160,0),(740,114,132,1,-157,0),
        (750,132,130,.7,-157,0)]


def build(c):
    c.camera.key(682,pos=(0,0,.34),target=(0,10,.66),zoom=285)
    cart=c.prop(vehicles.cart,name="golf cart")
    key_path(cart,c,CART,682,750)
    ground(c,cart,cart=True,lamp=False)
    passengers(c,cart,682,750,15)
    c.sun(az=-137,el=48,strength=2,color=(.69,.80,1),angle=13)
    c.ambient(.33,(.58,.69,.87))
    c.lamp((-1.3,4.7,3.8),380,(.93,.80,.62),radius=.7)
    # The roadway bends behind the right parapet. Preserve the original clear tail.
    c.opacity(731,1)
    c.opacity(734,0)

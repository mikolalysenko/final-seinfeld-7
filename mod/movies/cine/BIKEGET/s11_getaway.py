"""Low mechanical insert on the motor under the scooter, ending on its throttle cable."""
import math
import gang
import vehicles
from sequence import rider


CUT = {"shot": 11, "frames": [533,548], "note": "Motor, ribs and axle in extreme close-up",
       "plate": {"color": [8,10,14]}, "samples": 48}


def build(c):
    scooter = c.prop(vehicles.scooter,name="mobility scooter")
    scooter.key(533)
    rider(c,scooter,533,548,11)
    for f in range(533,549):
        t=(f-533)/15
        gang.frame_point(c,f,(-.10,.48,.25),-143+3*t,-4,.59,(157,125+2*math.sin(f*.6)),zoom=280)
    c.ambient(.20,(.54,.64,.80))
    c.lamp((-.8,.64,.58),56,(.73,.82,1),radius=.22)
    c.lamp((.32,.98,.36),37,(1,.73,.43),radius=.14)

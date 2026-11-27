"""Jerry heads straight through the display glass at the lens."""
from contact import ground
from route import key_path
from sequence import rider
import vehicles
from breakaway import glass

CUT = {"shot": 12, "frames": [587,596], "note": "Low glass-side view of the scooter's takeoff",
       "plate": {"fn": "lobby_plates:launch_hall"}, "samples": 48}


def build(c):
    c.camera.key(587,pos=(0,0,.25),target=(0,10,.79),zoom=280)
    scooter=c.prop(vehicles.scooter,name="mobility scooter")
    key_path(scooter,c,[(587,41,177,24,12,-5),(590,65,162,34,14,-15),
                        (593,118,133,65,16,-24),(596,222,89,130,22,-26)],587,596)
    rider(c,scooter,587,596,12)
    glass(c,(0,3,-.05),5.5,3.3,593)
    c.sun(az=-40,el=45,strength=1.5,color=(.8,.88,1),angle=14)
    c.ambient(.33,(.55,.65,.79))
    c.lamp((0,2,3.5),160,(1,.86,.70),radius=.45)

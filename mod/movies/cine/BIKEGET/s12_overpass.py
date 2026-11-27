"""Look up from the crowd under the overpass: Jerry passes the lamp and drops behind the parapet."""
from route import key_path
from sequence import rider
import vehicles

CUT = {"shot": 12, "frames": [610,626], "note": "Scooter silhouetted over the original overpass",
       "plate": {"fn": "lobby_plates:overpass", "front": "lobby_plates:parapet"}, "samples": 48}


def build(c):
    c.camera.key(610,pos=(0,0,0),target=(0,10,2),zoom=285)
    scooter=c.prop(vehicles.scooter,name="mobility scooter")
    key_path(scooter,c,[(610,-9,88,5,55,-15),(615,27,85,10,50,-16),
                        (620,86,74,16,50,-12),(626,149,95,24,53,2)],610,626)
    rider(c,scooter,610,626,12)
    c.sun(az=-140,el=33,strength=1.2,color=(.65,.77,1),angle=10)
    c.ambient(.13,(.52,.57,.71))
    c.lamp((-.5,13,5),130,(.79,.89,1),radius=.6)

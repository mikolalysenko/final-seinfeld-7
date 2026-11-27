"""Jerry drops off the stairs, skids across the foreground and turns back into the hall."""
from route import key_path
from sequence import rider
from contact import ground
import vehicles

CUT = {"shot": 4, "frames": [215, 255], "note": "Scooter descends the display stair and fishtails",
       "plate": {"fn": "stair_pan:pan"}, "samples": 48}

PATH = [(215,285,108,48,-12,-12),(219,287,140,60,-16,9),(223,266,197,77,-27,4),
        (227,211,205,99,-52,-6),(232,121,219,118,-82,-2),(236,78,199,106,-130,6),
        (240,82,165,75,-165,2),(246,66,145,51,-178,0),(255,22,129,29,-152,0)]


def build(c):
    c.camera.key(215,pos=(0,0,.32),target=(0,10,1.14),zoom=280)
    scooter = c.prop(vehicles.scooter,name="mobility scooter")
    key_path(scooter,c,PATH,215,255)
    ground(c,scooter)
    rider(c,scooter,215,255,4)
    c.sun(az=-37,el=46,strength=1.85,color=(.88,.91,1),angle=12)
    c.ambient(.29,(.63,.65,.72))
    c.lamp((1.8,.5,2.5),220,(1,.85,.59),radius=.6)

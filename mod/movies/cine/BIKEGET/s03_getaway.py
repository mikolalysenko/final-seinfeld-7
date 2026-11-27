"""The camera settles on the empty courtesy cart before the passengers board."""
import podium

CUT = {"shot": 3, "frames": [193, 214], "note": "Finish the pan onto the turntable",
       "plate": {"fn": "podium:reveal"}, "samples": 48}


def build(c):
    from common import showroom
    c.camera.key(193,pos=(0,0,1.2),target=(0,10,1.2),zoom=300)
    podium.parked(c,193,214)
    showroom(c,key=(-30,35,1.75),fill=.32)

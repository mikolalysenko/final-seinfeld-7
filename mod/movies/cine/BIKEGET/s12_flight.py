"""Exterior reverse angle. Jerry clears the broken window and crosses the night sky."""
from breakaway import glass
from geometry import Mesh
from route import key_path
from sequence import rider
import vehicles

CUT = {"shot": 12, "frames": [597,609], "note": "Exterior window pass and airborne scooter",
       "plate": {"fn": "lobby_plates:storm"}, "samples": 48}


def build(c):
    c.camera.key(597,pos=(0,0,1),target=(0,10,1.0),zoom=285)
    scooter=c.prop(vehicles.scooter,name="mobility scooter")
    key_path(scooter,c,[(597,44,164,39,56,-24),(600,67,175,57,65,-30),
                        (602,36,168,67,72,-26),(605,151,184,69,80,-19),
                        (609,248,186,55,100,9)],597,609)
    rider(c,scooter,597,609,12)
    m=Mesh(c)
    stone=m.material("exterior basalt",(.033,.045,.056),metallic=.15)
    trim=m.material("anodised frame",(.30,.32,.32),metallic=.62)
    # The camera pans off the jamb in the reverse view.
    m.box((-4.0,0,1), (4.5,.3,5.1),stone)
    m.box((-1.66,0,1), (.18,.34,5.2),trim)
    m.box((0,0,-1.45),(4.3,.33,.26),trim)
    shell=c.prop(lambda stage:(m.object("window surround"),{}),name="facade")
    for f in range(597,610):
        t=(f-597)/12
        shell.key(f,pos=(-.8-5.8*t,5,1),ease="linear")
    glass(c,(-1,4.4,-.2),3.5,3,597,age=3)
    c.sun(az=-120,el=44,strength=2.25,color=(.72,.82,1),angle=12)
    c.ambient(.24,(.53,.6,.75))
    c.lamp((-1.8,4.5,3.3),175,(1,.84,.63),radius=.6)

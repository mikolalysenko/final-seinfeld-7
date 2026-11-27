"""The low lens travels up the display scooter to reveal Jerry behind its controls."""
import gang
import vehicles
from sequence import rider
import display
from geometry import Mesh, label

CUT = {"shot": 2, "frames": [78, 138], "note": "From chrome and rubber up to Jerry's face",
       "plate": {"color": [11, 13, 16]}, "samples": 48}


def build(c):
    display.build(c)
    scooter = c.prop(vehicles.scooter, name="mobility scooter")
    scooter.key(78)
    # Showroom exposure of the maker's side plate. At road-camera scale the
    # embossed lettering collapses to the gold and blue fleet badge.
    badge = Mesh(c)
    enamel = badge.material("fleet badge navy", (.019, .052, .13), roughness=.32)
    ivory = badge.material("fleet badge lettering", (.98, .87, .62), roughness=.5)
    badge.box((-.292, -.26, .461), (.022, .63, .143), enamel, .009)
    badge.object("Vandelay scooter maker plate")
    label(c, "VANDELAY", (-.305, -.26, .484), .087, badge.mats[ivory], rot=(90, 0, -90))
    label(c, "M O B I L I T Y", (-.305, -.26, .427), .045, badge.mats[ivory], rot=(90, 0, -90))
    jerry = rider(c, scooter, 78, 138, 2)
    # The polished front wheel fills the opening. Lift the sightline with the
    # original unveiling, keeping the controls in front of his hands.
    wheel = scooter.point(78, (-.32,-.57,.22))
    eye = jerry.where(138, "head", .48)
    for f in range(78, 139):
        t = max(0, (f-84)/54)
        u = t*t*(3-2*t)
        point = wheel.lerp(eye, u)
        gang.frame_point(c, f, point, -66+25*u, -4-9*u, .66+2.10*u,
                         (160-23*u, 127-77*u), zoom=285, ease="linear")

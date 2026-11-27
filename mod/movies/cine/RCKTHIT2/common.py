"""Fit the cancelled face of the parcel to the rocket's actual flight path."""
import math

from mathutils import Euler, Vector

import final_package as fp


def approach(c):
    from impact import placement

    screen = fp.Screen(c, c.first, dist=200, zoom=2000)
    parcel = c.prop(fp.package, name="Final Package", glow=.65)
    ring = Vector(parcel.points["ring"])
    for f in range(c.first, c.last + 1):
        width, ring_x, ring_y, yaw = placement(f)
        scale = screen.units(width) / 1.5
        rotation = (12 - (f - 240) * .035, 7, yaw)
        orientation = Euler(tuple(math.radians(v) for v in rotation), "XYZ").to_matrix()
        centre = Vector(screen.pos(ring_x, ring_y)) - orientation @ (ring * scale)
        parcel.key(f, pos=centre, rot=rotation, ease="linear")
        parcel.size(f, (scale,) * 3, ease="linear")
    c.sun(az=-38, el=26, strength=1.5, color=(1, .64, .43))
    c.sun(az=149, el=12, strength=1.9, color=(1, .19, .07))
    c.ambient(.105, (.71, .40, .34))
    fp.flicker(c, parcel, glow=.60)

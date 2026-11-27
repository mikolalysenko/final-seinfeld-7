"""METEOSKY's staging, shared by its two cuts: the Final Package far off on a fixed line of
sight under FF7's own camera (Blender's side)."""
from mathutils import Vector

import final_package as fp

DIST = 300.0                 # how far off it hangs, in stage units: far enough that the camera's walk through the cell does not shift it
UNIT = 1.0 / 57.0


def hang(c, first, last, sky, radius, turn, glow=2.2, size=2.9, flames=1.42):
    """The Package and its fire on the line of sight `sky` (the field's axes) for frames
    first..last. `radius`: FF7's Meteor's flame ring as an angle (pixels / zoom). `turn`:
    {frame: (to the right, down)}: how far its far side swings to the picture's right (showing
    its right end) and down (showing its top), about facing us squarely."""
    cams = c.movie_camera(first, last, unit=UNIT)
    sky = Vector(sky).normalized()
    pk = c.prop(fp.package, name="package", glow=glow)
    fl = c.prop(fp.fire, name="fire", inner=0.2, peak=0.62)
    s = radius * DIST * size / 1.78                              # 1.78: the box's width as it is turned
    keys = sorted(turn)
    for f in range(first, last + 1):
        pos, fwd, up, zoom = cams[f]
        right = fwd.cross(up).normalized()
        at = pos + sky * DIST
        a, b = keys[0], keys[-1]
        t = min(max((f - a) / max(b - a, 1), 0.0), 1.0)
        tr = [turn[a][i] + (turn[b][i] - turn[a][i]) * t for i in range(2)]
        aim = at + (sky + right * tr[0] - up * tr[1]) * 10.0
        pk.key(f, pos=at, aim=aim, ease="linear")
        pk.size(f, (s, s, s), ease="linear")
        behind = at + sky * 0.55 * s
        fp.facing(fl, f, behind, pos, radius * (DIST + 0.55 * s) * flames, ease="linear")
    fp.flicker(c, pk, glow=glow)
    return pk, fl, cams


def sunset(c, fwd):
    """The red sky's light on it: from our side and above, and its own fire from behind."""
    import math
    az = math.degrees(math.atan2(-fwd.x, fwd.y))
    c.sun(az=az - 35, el=38, strength=2.4, color=(1.0, 0.78, 0.6))
    c.sun(az=az + 180, el=-20, strength=2.2, color=(1.0, 0.35, 0.12))
    c.ambient(0.32, (1.0, 0.55, 0.4))

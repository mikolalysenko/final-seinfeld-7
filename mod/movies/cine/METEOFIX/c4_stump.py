"""f150-196: a giant stump tumbles past close (where FF7's big rock does), its torn crumb and pleated paper
turning toward us; the Package's face and the debris beyond it."""
import math

from mathutils import Matrix, Vector

import common
import props

CUT = {
    "shot": 1, "frames": [150, 196],
    "note": "a giant stump tumbles past close",
    "plate": {"ff7": True, "front": "mattes:discharge"},
    "fade_in": 6, "bloom": 0.15,
}


def build(c):
    first, last = CUT["frames"]
    common.package(c)
    common.debris(c, first, last)
    cam, tgt = (48.0, -86.0, -14.0), (22.0, -20.0, 2.0)
    c.camera.key(first, pos=cam, target=tgt, zoom=360, ease="linear")
    c.camera.key(last, pos=(44.0, -88.0, -12.0), target=(18.0, -20.0, 3.0), zoom=360, ease="linear")
    big = c.prop(props.stump, name="giant stump", seed=40, glow=2.4)
    big.size(first, (49.0,) * 3)
    a, b = common.along(cam, tgt, 32, right=-3, up=2), common.along(cam, tgt, 32, right=-8, up=3)
    for f in range(first, last + 1):                 # its three blueberries toward us, three-quarters on, rolling
        t = (f - first) / (last - first)
        pos = a.lerp(b, t)
        toward_camera = (Vector(cam) - pos).normalized()
        screen_up = Vector((0, 0, 1)) - toward_camera * toward_camera.z
        tilt = math.radians(43 + 12 * t)
        top = toward_camera * math.cos(tilt) + screen_up.normalized() * math.sin(tilt)
        face = top.to_track_quat("Z", "Y").to_matrix()
        rot = face @ Matrix.Rotation(math.radians(40 + 50 * t), 3, "Z")
        big.key(f, pos=tuple(pos), rot=[math.degrees(v) for v in rot.to_euler("XYZ")], ease="linear")
    common.lights(c, first, last)
    c.sun(az=45, el=25, strength=1.8, color=(1, .93, .81))

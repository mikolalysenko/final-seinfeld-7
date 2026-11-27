"""f190-280: over the Package's split, taped face, its shipping label's corner in view, stumps
and torn kraft drifting above it in FF7's lightning. The Festivus Pole cartwheels across close
(where FF7's dark rock crosses, f210-228); the pickup slip Vandelay never left flutters past
(f232-262). Dissolves in from the giant stump (FF7's own dissolve, f190-197)."""
import math

from mathutils import Matrix, Vector

import common
import props

CUT = {
    "shot": 1, "frames": [190, 280],
    "note": "the split, taped face and its label; the Festivus Pole and the pickup slip tumble past",
    "plate": {"ff7": True, "front": "mattes:discharge"},     # T354: no dark blobs in the fire
    "fade_in": 8, "bloom": 0.15,
}


CAM = ((-4.0, -72.0, -20.0), (-12.0, -78.0, -16.0))       # the camera at the cut's first and last frames
AIM = ((8.0, -20.0, 9.0), (4.0, -20.0, 10.0))


def view(f):
    """(position, forward, right, up) of the camera at frame f (its keys are eased smooth)."""
    first, last = CUT["frames"]
    t = (f - first) / (last - first)
    t = t * t * (3 - 2 * t)
    cam = Vector(CAM[0]).lerp(Vector(CAM[1]), t)
    fwd = (Vector(AIM[0]).lerp(Vector(AIM[1]), t) - cam).normalized()
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    return cam, fwd, right, right.cross(fwd)


def build(c):
    first, last = CUT["frames"]
    common.package(c)
    common.debris(c, first, last)
    for f, pos, tgt in ((first, CAM[0], AIM[0]), (last, CAM[1], AIM[1])):
        c.camera.key(f, pos=pos, target=tgt, zoom=430, ease="smooth")
    pole = c.prop(props.festivus_pole, r=0.055)
    up = Matrix.Rotation(math.radians(90), 3, "X")
    common.spin_along(pole, 200, 240, (-40, -52, 6), (34, -58, 2), (0.15, 1, 0.1), 0.9, size=11.0, upright=up)
    pole.visible(first, False)
    pole.visible(200, True)
    pole.visible(241, False)
    slip = c.prop(props.notice)
    slip.visible(first, False)
    slip.visible(232, True)
    for f in range(232, last + 1):                                 # it flutters past on the line of sight, its lettering to us
        t = (f - 232) / (last - 232)
        cam, fwd, right, up = view(f)
        pos = cam + fwd * 24 + right * (9 - 20 * t) + up * (3 - 4 * t + 1.2 * math.sin(t * 9))
        wobble = right * 0.25 * math.sin(t * 7) + up * 0.2 * math.cos(t * 5)
        slip.key(f, pos=tuple(pos), aim=tuple(pos + fwd + wobble), roll=10 * math.sin(t * 6), ease="linear")
    slip.size(232, (6.0,) * 3)
    common.lights(c, first, last)

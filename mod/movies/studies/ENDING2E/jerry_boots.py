"""Boot insert through the outgoing half of the f991 face dissolve."""

from mathutils import Vector
import rescue_motion
from susan_reach import hand_camera


def build(c):
    jerry = rescue_motion.build(c)
    origin = Vector((*rescue_motion.ROOT, rescue_motion.UPPER))
    rotation = jerry.root(970).to_3x3()
    for f in range(970, 992):
        target = origin + Vector((0, 0, 0.12 - 0.08 * max(0, (f - 985) / 6)))
        eye = target + rotation @ Vector((0.20, -0.80, 0.25))
        hand_camera(c, f, eye, target, zoom=270, roll=3)
    c.notes["dissolve"] = (
        "f991 is the outgoing boot view; blend 50% with jerry_fall f991 after raw render compositing."
    )

"""Incoming face dissolve, loss of footing and high view of Jerry landing."""

from mathutils import Vector
import common
import rescue_motion
from susan_reach import hand_camera


def build(c):
    jerry = rescue_motion.build(c)
    rotation = jerry.root(991).to_3x3()
    for f in range(991, 1006):
        t = common.smooth((f - 991) / 14)
        close_at = jerry.where(f, "head", local=jerry.face(0, 0, 0.02 - 0.07 * t))
        close_eye = close_at + rotation @ Vector(
            (-0.08, -1.05 + 0.35 * t, -0.12 - 0.09 * t)
        )
        hand_camera(c, f, close_eye, close_at, zoom=250, roll=-4 + 12 * t)
    for f in range(1006, 1023):
        target = Vector((*rescue_motion.ROOT, -1.25))
        eye = target + Vector((2.5, -1.1, 2.3))
        hand_camera(c, f, eye, target, zoom=245, roll=0)
    c.notes["dissolve"] = (
        "f991 is the incoming face view; blend 50% with jerry_boots f991."
    )

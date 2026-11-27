"""Rescue development cameras over one shared two-character performance."""

from mathutils import Vector
import common
import rescue_action
from susan_reach import hand_camera


def build(c):
    jerry, elaine = rescue_action.build(c)
    initial_face = jerry.where(1084, "head", local=jerry.face(0, 0, 0.01))
    initial_eye = initial_face + jerry.root(1084).to_3x3() @ Vector(
        (-0.08, -1.05, -0.05)
    )
    for f in range(1023, 1192):
        if f <= 1038:
            t = common.smooth((f - 1023) / 15)
            target = elaine.where(f, "head", local=elaine.face(0, 0, -0.025))
            eye = target + Vector((-0.15, -1.15, 0.08))
            zoom, roll = 235, -12 - 6 * t
        elif f <= 1073:
            target = Vector((-0.10, -0.10, 0.55))
            eye = Vector((-1.9, -3.8, -1.5))
            zoom, roll = 180, 0
        elif f <= 1083:
            t = common.smooth((f - 1074) / 9)
            target = elaine.where(f, "head", local=elaine.face(0, 0, -0.03))
            eye = target + Vector((-0.10, -1.15 + 0.20 * t, 0.15))
            zoom, roll = 235, -10
        elif f <= 1100:
            target, eye = initial_face, initial_eye
            zoom, roll = 250, -3
        elif f <= 1110:
            target = (
                Vector(jerry.place_keys.at(f)[:3]) + Vector(elaine.place_keys.at(f)[:3])
            ) / 2 + Vector((0, 0, 0.95))
            eye = target + Vector((3.2, -2, 1.5))
            zoom, roll = 205, 0
        elif f <= 1125:
            target = (
                Vector(jerry.place_keys.at(f)[:3]) + Vector(elaine.place_keys.at(f)[:3])
            ) / 2 + Vector((0, 0, 1))
            eye = target + Vector((2.6, -3, 1.0))
            zoom, roll = 230, -3
        elif f <= 1132:
            target = (
                jerry.where(f, "head", local=jerry.face())
                + elaine.where(f, "head", local=elaine.face())
            ) / 2
            eye = target + Vector((0, -1.45, 0.10))
            zoom, roll = 220, 6
        elif f <= 1145:
            target = rescue_action.GRIP + Vector((0, 0, 0.07))
            eye = target + Vector((0.65, -0.80, 0.35))
            zoom, roll = 290, 0
        else:
            t = common.smooth((f - 1146) / 45)
            target = Vector((-0.1, -1.95, -2.2))
            eye = target + Vector((1.2, -5, 0.25)) * (1 + 0.3 * t)
            zoom, roll = 230, 0
        hand_camera(c, f, eye, target, zoom=zoom, roll=roll)

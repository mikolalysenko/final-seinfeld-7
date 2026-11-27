"""Continuous gallery fly-past, then the airship recedes into the sky."""

import math
from mathutils import Matrix, Vector

# Ship-local eye, point of interest and camera roll. The close pass keeps the
# gallery visible at the original story beat instead of losing the cast early.
KEYS = [
    (875, (60, -50, 36), (0, 0, 3), 0),
    (900, (45, -36, 26), (0, 0, 3), 0),
    (920, (25, -18, 12), (0, 0, 3), 0),
    (932, (13.166, -5.207, 7.236), (1.513, 0, 1.284), 10.48),
    (938, (9.67, -4.751, 4.992), (1.804, 0, 1.279), 7.83),
    (944, (6.468, -7.237, 4.479), (1.259, 0, 1.582), 0.44),
    (950, (1.804, -9.047, 1.8), (0.909, 0, 1.6), -2.96),
    (956, (2.386, -10.031, -0.427), (1.283, 0, 0.991), -0.18),
    (962, (3.973, -10.633, -4.111), (1.242, 0, 2.227), -12.89),
    (970, (10, -19, -16), (0, 0, 3), 0),
    (990, (26, -80, -55), (0, 0, 3), 0),
    (1030, (100, -300, -180), (0, 0, 3), 0),
    (1070, (350, -900, -300), (0, 0, 3), 0),
]


def pose(frame):
    rows = [(f, (*p, *target, roll)) for f, p, target, roll in KEYS]
    for i in range(len(rows) - 1):
        f0, a = rows[i]
        f1, b = rows[i + 1]
        if frame > f1:
            continue
        t = max(0, (frame - f0) / (f1 - f0))
        fp, previous = rows[max(0, i - 1)]
        fn, following = rows[min(len(rows) - 1, i + 2)]
        values = []
        for j in range(7):
            m0 = (b[j] - previous[j]) / (f1 - fp)
            m1 = (following[j] - a[j]) / (fn - f0)
            values.append(
                (2 * t**3 - 3 * t**2 + 1) * a[j]
                + (t**3 - 2 * t**2 + t) * (f1 - f0) * m0
                + (-2 * t**3 + 3 * t**2) * b[j]
                + (t**3 - t**2) * (f1 - f0) * m1
            )
        p, target = Vector(values[:3]), Vector(values[3:6])
        q = (target - p).to_track_quat("-Z", "Y")
        return (
            Matrix.Translation(p)
            @ q.to_matrix().to_4x4()
            @ Matrix.Rotation(math.radians(-values[6]), 4, "Z")
        )
    raise ValueError(f"frame outside camera range: {frame}")


def build(c, ship):
    c.camera.obj.data.clip_end = 30000
    for frame in range(c.first, c.last + 1):
        c.scene.frame_set(frame)
        desired = ship.matrix_world @ pose(frame)
        position, rotation, _ = desired.decompose()
        direction = rotation @ Vector((0, 0, -1))
        upright = direction.to_track_quat("-Z", "Y")
        roll = -math.degrees((upright.inverted() @ rotation).to_euler().z)
        settle = min(1, max(0, (frame - 962) / 28))
        roll *= 1 - settle * settle * (3 - 2 * settle)
        c.camera.key(
            frame, pos=position, target=position + direction * 10, zoom=200, roll=roll
        )

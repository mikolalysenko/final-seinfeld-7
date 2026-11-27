"""Skeleton maths for PS1 field models, and the glTF coordinate frame.

A bone's matrix relative to its parent is ``T(t + (0, 0, length)) . Ry . Rx . Rz``:
`length` is the bone's (negative) s16 from the BCX/BSX, `t` the animation's
translation for that bone (only the root has one in practice: the hip
height), and the angles are the animation's bytes (256 = one turn). Parts are
rigid: their vertices are in their bone's frame. Checked against the game by
rendering the exported glTF next to emulator screenshots (docs/FORMATS.md).

glTF is y-up; the PS1 data is y-down. The export maps (x, y, z) to
(x, -y, -z) / SCALE (a rotation, so handedness and winding are kept): 512
units = 1 m, so Cloud is about 2 m tall in Blender.
"""

from __future__ import annotations

import math

import numpy as np

SCALE = 512.0
FPS = 30.0
C = np.diag([1.0, -1.0, -1.0])
TURN = 2 * math.pi / 256


def rotation(rx: int, ry: int, rz: int) -> np.ndarray:
    """Ry . Rx . Rz for byte angles, in the PS1 frame."""
    def r(axis, a):
        c, s = math.cos(a * TURN), math.sin(a * TURN)
        if axis == 0:
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == 1:
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return r(1, ry) @ r(0, rx) @ r(2, rz)


def local(length: int, rot: tuple[int, int, int], trans: tuple[int, int, int]) -> np.ndarray:
    """4x4 bone-to-parent matrix in the PS1 frame."""
    m = np.eye(4)
    m[:3, :3] = rotation(*rot)
    m[:3, 3] = (trans[0], trans[1], trans[2] + length)
    return m


def to_gltf(m: np.ndarray) -> np.ndarray:
    """A PS1-frame 4x4 transform as the same transform in glTF space."""
    out = np.eye(4)
    out[:3, :3] = C @ m[:3, :3] @ C
    out[:3, 3] = C @ m[:3, 3] / SCALE
    return out


def point_to_gltf(p) -> np.ndarray:
    return (np.asarray(p, float) @ C) / SCALE


def point_from_gltf(p) -> np.ndarray:
    return (np.asarray(p, float) * SCALE) @ C


def globals_(bones: list[tuple[int, int, int]], pose) -> list[np.ndarray]:
    """Bone-to-model matrices (PS1 frame) for a pose [(rot, trans)] per bone."""
    out: list[np.ndarray] = []
    for i, (length, parent, _) in enumerate(bones):
        rot, trans = pose[i] if i < len(pose) else ((0, 0, 0), (0, 0, 0))
        m = local(length, rot, trans)
        out.append(m if parent < 0 else out[parent] @ m)
    return out


def quaternion(m: np.ndarray) -> list[float]:
    """Rotation part of a 3x3/4x4 matrix as a glTF quaternion (x, y, z, w)."""
    r = m[:3, :3]
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return list(q / np.linalg.norm(q))


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = min(max(c, 0.0), 1.0)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055

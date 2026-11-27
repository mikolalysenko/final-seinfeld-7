"""Where FF7's Masamune is in WH2E2, in the field's own space (numpy only: the plate functions and
the cut both use it).

WH2E2 carries FF7's movie camera on every frame (camera.bin: a field point p is at R p + T in the
camera's space, x right, y down, z forward; picture = 160 + zoom x/z, 112 + zoom y/z). The sword's
band was measured on f25 (its axis from (41, 44) to (83, 119), 35 pixels wide) and put back into
the field, its upper end at a depth of 700 units and its lower end at 600 (and 2 pixels right):
through every other frame's camera that line lands on the band's middle from f0 to f42 within
4.5 pixels (a grid search of the two depths against the band's dark pixels on nine frames, the
depths kept within 1.3 of each other so a blade of one width keeps the band's width all along;
one depth for both ends drifted 25 pixels by f42, free depths ran the blade at the camera).
`s` is the distance along the sword from its upper end (A, where the dark band starts under the
flare) toward the glass shell, in field units; the band crosses the shell's rim at B (s = RIM).
"""
import struct
from pathlib import Path

import numpy as np

REF = 25
REF_TOP, REF_BOTTOM = (43.0, 44.0), (85.0, 119.0)       # on f25: the band's upper end, and where it meets the rim
DEPTH_TOP, DEPTH_BOTTOM = 700.0, 600.0
BAND_PX = 35.0                  # the band's width on f25, pixels


def _camera_file():
    from fs7 import config
    return config.WORK / "movies" / "WH2E2" / "camera.bin"


_RAW = {}


def camera(f, path=None):
    """(R, T, zoom) of FF7's movie camera at frame f."""
    p = str(path or _camera_file())
    if p not in _RAW:
        _RAW[p] = Path(p).read_bytes()
    b = _RAW[p][f * 40:f * 40 + 40]
    R = np.array(struct.unpack_from("<9h", b, 0), float).reshape(3, 3) / 4096.0
    T = np.array(struct.unpack_from("<3i", b, 20), float)
    return R, T, float(struct.unpack_from("<H", b, 36)[0])


def project(f, p, path=None):
    """A field point -> ((x, y) in the 320x224 picture, depth in front of the camera)."""
    R, T, z = camera(f, path)
    c = R @ np.asarray(p, float) + T
    return np.array((160 + z * c[0] / c[2], 112 + z * c[1] / c[2])), c[2]


def back(f, px, depth, path=None):
    R, T, z = camera(f, path)
    c = np.array([(px[0] - 160) / z * depth, (px[1] - 112) / z * depth, depth])
    return R.T @ (c - T)


def line(path=None):
    """(A, unit direction toward the shell, the band's width in field units, RIM: s at the rim)."""
    a = back(REF, REF_TOP, DEPTH_TOP, path)
    b = back(REF, REF_BOTTOM, DEPTH_BOTTOM, path)
    d = (b - a) / np.linalg.norm(b - a)
    _, z = project(REF, (a + b) / 2, path)
    width = BAND_PX * z / camera(REF, path)[2]
    return a, d, width, float(np.linalg.norm(b - a))


def band_polygon(f, s0, s1, extra_px=5.0, path=None):
    """The band between s0 and s1 as a picture polygon at frame f, widened by `extra_px` each side."""
    a, d, width, _ = line(path)
    R, _, _ = camera(f, path)
    view = R[2]                                     # the camera's forward, in the field
    side = np.cross(d, view)
    side /= np.linalg.norm(side)
    pts = []
    for s, sgn in ((s0, 1), (s1, 1), (s1, -1), (s0, -1)):
        c = a + d * s
        p, z = project(f, c, path)
        q, _ = project(f, c + side * width / 2, path)
        half = np.linalg.norm(q - p) + extra_px
        n = (q - p) / max(np.linalg.norm(q - p), 1e-6)
        pts.append(tuple(p + n * half * sgn))
    return pts

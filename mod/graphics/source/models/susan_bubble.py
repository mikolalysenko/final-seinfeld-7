"""Bubble Boy (Susan 3-1, T408): a giant clear plastic bubble dropped over the party.

Two meshes for an effect-file prop (susan_props), y down, the origin on the floor at the dome's middle:

* `glass`: the dome's panels, pale blue, drawn semi-transparent (render flags 0x28): the party shows through, tinted;
* `frame`: what makes it read as a thing at 320x240: a blue-white rim on the floor, a collar ring, four ribs (the
  plastic's seams) and two white glints on the front, drawn solid.
"""
from __future__ import annotations

import math

import numpy as np

import cameo_kit as C

R, H = 2300.0, 1900.0          # the dome's radius and height: over all three party places (x -1600, 0, 1600)
SIDES = 10
GLASS, RIM, SEAM, GLINT = (40, 66, 96), (190, 225, 250), (150, 200, 240), (255, 255, 255)


def ring(t: float, k: float) -> np.ndarray:
    """A point on the dome: t 0 (floor) .. 1 (top), k the side (0..SIDES)."""
    a = 2 * math.pi * k / SIDES
    r = R * math.cos(t * math.pi / 2)
    return np.array([r * math.cos(a), -H * math.sin(t * math.pi / 2), r * math.sin(a)])


def glass_soup():
    ts = [0.0, 0.4, 0.75]
    tris, cols = [], []
    for i in range(len(ts) - 1):
        for k in range(SIDES):
            q = [ring(ts[i], k), ring(ts[i], k + 1), ring(ts[i + 1], k + 1), ring(ts[i + 1], k)]
            tris += C.quad(*q)
            cols += [GLASS, GLASS]
    top = np.array([0.0, -H, 0.0])
    for k in range(SIDES):
        tris.append((ring(ts[-1], k), ring(ts[-1], k + 1), top))
        cols.append(GLASS)
    return C.facets(tris, cols, centre=(0, 0, 0), lit=(.3, .2))


def strip(points, width, colour, out=1.0):
    """A band along `points` on the dome's surface, `width` wide, standing a little proud of the glass."""
    tris, cols = [], []
    pts = [np.asarray(p, float) for p in points]
    for a, b in zip(pts, pts[1:]):
        d = b - a
        n = np.array([a[0], 0, a[2]]) if abs(a[0]) + abs(a[2]) > 1 else np.array([1.0, 0, 0])
        side = np.cross(d, n)
        side = side / (np.linalg.norm(side) or 1) * width / 2
        lift = lambda p: p * (1 + 0.01 * out)       # noqa: E731
        q = [lift(a - side), lift(a + side), lift(b + side), lift(b - side)]
        tris += C.quad(*q)
        cols += [colour, colour]
    return C.facets(tris, cols, centre=(0, 300, 0), lit=None)


def frame_soup():
    parts = []
    # the rim: a band standing on the floor
    for k in range(SIDES):
        a, b = ring(0, k), ring(0, k + 1)
        q = [a * 1.01, b * 1.01, b * 1.01 + [0, -110, 0], a * 1.01 + [0, -110, 0]]
        parts.append(C.facets(C.quad(*q), [RIM, RIM], centre=(0, 0, 0), lit=None))
    # a collar ring high up and four seams
    parts.append(strip([ring(0.75, k / 2) for k in range(2 * SIDES + 1)][::2], 70, SEAM))
    for k in (1.25, 3.75, 6.25, 8.75):
        parts.append(strip([ring(t, k) for t in (0.0, 0.4, 0.75)], 26, SEAM))      # thin: T412's closer camera
    # two glints on the front (-z: the camera's side), upper left
    for t0, t1, k0, w in ((0.66, 0.8, 7.9, 40), (0.82, 0.88, 7.7, 28)):     # high up and thin: clear of her
        parts.append(strip([ring(t, k0 + (t - t0) * 1.2) for t in np.linspace(t0, t1, 3)], w, GLINT, out=3))
    return C.Soup.join(parts)


def mesh_bytes(soup) -> bytes:
    import snap_kit as K
    return bytes.fromhex(K.mesh_json(soup)["hex"])


if __name__ == "__main__":
    for s in (glass_soup(), frame_soup()):
        print(len(mesh_bytes(s)))

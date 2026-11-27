"""Cut colour regions into a rigid mesh surface without floating decal polygons."""
import numpy as np


def paint_front(part, origin, axes, outline, colour, front_z=.03):
    """Paint a convex XY outline on the front of one uniformly coloured Part.

    Every new triangle stays on its original surface. The cut shares boundary
    positions, so finishing can weld matching corners without hiding colour seams.
    """
    base = part.col[0, 0]
    if not np.allclose(part.col, base):
        raise ValueError('Start with an unshaded, uniformly coloured part')
    polygon = np.asarray(outline, float)
    area = sum(p[0]*q[1]-q[0]*p[1]
               for p, q in zip(polygon, np.roll(polygon, -1, axis=0)))
    if area < 0:
        polygon = polygon[::-1]
    planes = [(p, np.array([-(q-p)[1], (q-p)[0]]))
              for p, q in zip(polygon, np.roll(polygon, -1, axis=0))]

    def split(vertices, point, normal):
        yes, no = [], []
        for a, b in zip(vertices, vertices[1:]+vertices[:1]):
            da, db = (a[:2]-point)@normal, (b[:2]-point)@normal
            (yes if da >= 0 else no).append(a)
            if (da >= 0) != (db >= 0):
                at = a+(b-a)*da/(da-db)
                yes.append(at)
                no.append(at)
        return yes, no

    positions, colours = [], []
    def emit(vertices, rgb):
        for i in range(1, len(vertices)-1):
            t = np.asarray([vertices[0], vertices[i], vertices[i+1]])
            if np.linalg.norm(np.cross(t[1]-t[0], t[2]-t[0])) < 1e-10:
                continue
            positions.append(t@axes.T+origin)
            colours.append(np.tile(rgb, (3, 1)))

    for triangle in (part.pos-origin)@axes:
        vertices = list(triangle)
        if triangle[:, 2].mean() <= front_z:
            emit(vertices, base)
            continue
        for point, normal in planes:
            if not vertices:
                break
            vertices, outside = split(vertices, point, normal)
            emit(outside, base)
        emit(vertices, colour)
    part.pos = np.asarray(positions)
    part.col = np.asarray(colours)

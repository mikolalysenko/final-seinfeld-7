"""Native face textures on a cut skull surface, without long cheek overdraw."""
import numpy as np
from fs7 import intake


def eye_panel(skull, origin, axes, scale, rect, uv_rect=(4/32, 16/32, 27/32, 29/32),
              mirror=False, offset=.006, front_z=.03):
    """Cut an XY rectangle into the skull and return its head-bound eye Part.

    Base corners keep interpolated colours. The texture lies just in front of
    matching small skin polygons, preserving transparent corners of FIELD.TDB.
    rect is (left, bottom, right, top) in the author's head coordinates.
    """
    x0, y0, x1, y1 = rect
    u0, v0, u1, v1 = uv_rect
    skin, colours, eye, uv = [], [], [], []

    def triangles(vertices):
        for i in range(1, len(vertices)-1):
            t = np.array([vertices[0], vertices[i], vertices[i+1]])
            if np.linalg.norm(np.cross(t[1, :3]-t[0, :3], t[2, :3]-t[0, :3])) > 1e-10:
                yield t

    local = (skull.pos-origin) @ axes / scale
    for pos, col in zip(local, skull.col):
        t = np.column_stack([pos, col])
        if (pos[:, 2].mean() <= front_z or pos[:, 0].max() < x0 or pos[:, 0].min() > x1
                or pos[:, 1].max() < y0 or pos[:, 1].min() > y1):
            skin.append(pos); colours.append(col)
            continue
        remaining, outside = list(t), []
        for axis, bound, sign in [(0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)]:
            yes, no = [], []
            for a, b in zip(remaining, remaining[1:]+remaining[:1]):
                da, db = (a[axis]-bound)*sign, (b[axis]-bound)*sign
                (yes if da >= 0 else no).append(a)
                if (da >= 0) != (db >= 0):
                    at = a+(b-a)*da/(da-db)
                    yes.append(at); no.append(at)
            outside.append(no)
            remaining = yes
        for polygon in outside+[remaining]:
            for tri in triangles(polygon):
                skin.append(tri[:, :3]); colours.append(tri[:, 3:])
        for tri in triangles(remaining):
            p = tri[:, :3]
            u = (p[:, 0]-x0)/(x1-x0)
            if mirror:
                u = 1-u
            uv.append(np.column_stack([u0+u*(u1-u0), v1-(p[:, 1]-y0)/(y1-y0)*(v1-v0)]))
            eye.append(p+[0, 0, offset])
    if not eye:
        raise ValueError(f'Eye bounds miss the front of the skull: {rect}')
    skull.pos = np.asarray(skin)*scale @ axes.T + origin
    skull.col = np.asarray(colours)
    eye = np.asarray(eye)*scale @ axes.T + origin
    return intake.Part(skull.bone, eye, np.full(eye.shape, 255.), np.asarray(uv), 'eye')

"""Original book and carried Babs head for Newman's native field hand slots.

The book is a closed red hardcover with ivory page blocks. The carried head
follows CA-45's blonde bob and pearl earrings. Its painted eyes are fixed prop
details; Newman's face still uses the engine's face21 eye panels and blink.
All positions are in the left hand's glTF-local frame, then ride bone10.
Colours contain painted material/contact detail, with no directional bake.
"""
import numpy as np

from elaine_combat import mesh, ring_mesh


def slab(parts, corners, bottom, top, colour):
    """A closed prism; corners are the four X/Z points of its top outline."""
    vertices = [[x, bottom(x), z] for x, z in corners]
    vertices += [[x, top(x), z] for x, z in corners]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([(i, j, j + 4), (i, j + 4, i + 4)])
    p = mesh(10, vertices, faces, np.asarray(colour, float), parts)
    volume = np.einsum('ij,ij->i', p.pos[:, 0], np.cross(p.pos[:, 1], p.pos[:, 2])).sum()
    if volume < 0:
        p.pos = p.pos[:, [0, 2, 1]]
    return p


def book():
    parts = []
    for sign in [-1, 1]:
        x0, x1 = sorted([0, sign * .31])
        slope = lambda x: abs(x) * .25
        cover = slab(parts, [(x0, .01), (x1, .01), (x1, .415), (x0, .415)],
                     lambda x: slope(x) - .055, lambda x: slope(x) - .035,
                     [123, 37, 30])
        cover.col *= (1 - .20 * (1 - abs(cover.pos[:, :, 0]) / .31))[:, :, None]
        a, b = sorted([sign * .008, sign * .292])
        pages = slab(parts, [(a, .027), (b, .027), (b, .397), (a, .397)],
                     lambda x: slope(x) - .034, lambda x: slope(x) + .015,
                     [221, 207, 168])
        # A dark gutter, brighter page centres and muted outside page edges.
        x = abs(pages.pos[:, :, 0])
        pages.col *= (.75 + .25 * np.clip(x / .08, 0, 1))[:, :, None]
        top = pages.pos[:, :, 1] > np.abs(pages.pos[:, :, 0]) * .25
        pages.col *= np.where(top, 1., .84)[:, :, None]
        # Two inset printed blocks, deliberately broad enough for field pixels.
        for z in [.115, .245]:
            xx = sorted([sign * .065, sign * .23])
            v = [[x, slope(x) + .016, zz] for x, zz in
                 [(xx[0], z), (xx[1], z), (xx[1], z + .025), (xx[0], z + .025)]]
            mesh(10, v, [(0, 2, 1), (0, 3, 2)], [116., 104., 79.], parts)
    return parts


def carried_head():
    parts = []
    skin = np.array([227., 176., 141.])
    hair = np.array([190., 143., 74.])
    outline = np.array([[-.7, 1], [.7, 1], [1, .5], [1, -.5],
                        [.7, -1], [-.7, -1], [-1, -.5], [-1, .5]])
    rings = [np.column_stack([outline[:, 0] * rx, np.full(8, y), outline[:, 1] * rz])
             for y, rx, rz in [(-.17, .09, .08), (-.12, .15, .11),
                               (0, .18, .14), (.13, .17, .13), (.23, .12, .10)]]
    skull = ring_mesh(10, rings, skin, parts)
    skull.col *= (1 - .18 * np.clip((-.02 - skull.pos[:, :, 1]) / .15, 0, 1))[:, :, None]

    def front(vertices, lift=.003):
        points = np.asarray(vertices, float).copy()
        for point in points.reshape(-1, 3):
            hits = []
            for tri in skull.pos:
                a = np.column_stack([tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]])
                if abs(np.linalg.det(a)) < 1e-10:
                    continue
                u, v = np.linalg.solve(a, point[:2] - tri[0, :2])
                if min(u, v) >= -1e-7 and u + v <= 1 + 1e-7:
                    hits.append(tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2]))
            if not hits:
                raise ValueError('Carried-head face detail falls outside the skull')
            point[2] = max(hits) + lift
        return points

    for sign in [-1, 1]:
        x = sign * .078
        eye = [[x - .043, .064, 0], [x, .086, 0], [x + .043, .064, 0], [x, .039, 0]]
        mesh(10, front(eye), [(0, 2, 1), (0, 3, 2)], [237., 228., 211.], parts)
        iris = [[x - .018, .071, 0], [x + .018, .071, 0], [x + .014, .043, 0], [x - .014, .043, 0]]
        mesh(10, front(iris, .005), [(0, 2, 1), (0, 3, 2)], [61., 91., 85.], parts)
        pupil = [[x - .006, .070, 0], [x + .006, .070, 0], [x + .006, .047, 0], [x - .006, .047, 0]]
        mesh(10, front(pupil, .007), [(0, 2, 1), (0, 3, 2)], [29., 28., 27.], parts)
        brow = [[x - .044, .108, 0], [x + .043, .113, 0], [x + .043, .119, 0], [x - .044, .116, 0]]
        mesh(10, front(brow), [(0, 1, 2), (0, 2, 3)], hair * .55, parts)
        # Pearl earrings are closed octahedra, six shared positions each.
        c = np.array([sign * .188, -.038, .07])
        v = c + np.array([[.022, 0, 0], [-.022, 0, 0], [0, .026, 0],
                          [0, -.026, 0], [0, 0, .021], [0, 0, -.021]])
        mesh(10, v, [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
                     (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)],
             [228., 218., 191.], parts)
    nose = list(front([[-.018, .046, 0], [.018, .046, 0], [-.025, -.005, 0], [.025, -.005, 0]]))
    nose.append([0, .003, .181])
    mesh(10, nose, [(0, 4, 1), (0, 2, 4), (1, 4, 3), (2, 3, 4)], skin, parts)
    mesh(10, front([[-.048, -.064, 0], [0, -.056, 0], [.048, -.064, 0], [0, -.082, 0]]),
         [(0, 2, 1), (0, 3, 2)], [141., 67., 53.], parts)
    rings = []
    for row, (y, rx, rz) in enumerate([(-.11, .23, .18), (.23, .22, .17), (.30, .12, .10)]):
        ring = []
        for a in np.arange(12) * 2 * np.pi / 12:
            yy = y + (.30 * max(0, np.sin(a)) ** .3 if row == 0 else 0)
            ring.append([rx * np.cos(a), yy, rz * np.sin(a) - .015])
        rings.append(np.array(ring))
    bob = ring_mesh(10, rings, hair, parts, caps=False)
    # Close the crown; the lower bob remains open around the face.
    mesh(10, rings[-1], [(0, i + 1, i) for i in range(1, 11)], hair, parts)
    angle = np.arctan2(bob.pos[:, :, 2] + .015, bob.pos[:, :, 0])
    bob.col *= (.82 + .18 * (.5 + .5 * np.cos(6 * angle)))[:, :, None]
    axes = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    for part in parts:
        part.pos = part.pos @ axes.T + [.14, .035, .32]
    return parts


def attach(ref, variant):
    parts = book() if variant == 'book' else carried_head() if variant == 'fire' else []
    frame = ref.bones[10]
    for part in parts:
        part.pos = part.pos @ frame[:3, :3].T + frame[:3, 3]
        part.material = 'vertex colour'
    return parts

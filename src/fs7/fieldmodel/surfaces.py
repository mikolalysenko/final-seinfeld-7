"""Keep native polygon depth and back-face tests consistent on an authored field mesh."""

from __future__ import annotations

import math
from collections import defaultdict

from .psx import KIND, KINDS, Poly


FOLD_COS = math.cos(math.radians(12))
FIRST = (0, 1, 2)
SECOND = (1, 3, 2)


def _corners(p: Poly, order: tuple[int, ...]) -> Poly:
    kind = KINDS[p.kind]
    return Poly(KIND[kind.name[:-1] + str(len(order))], tuple(p.v[i] for i in order),
                tuple(p.colors[i] for i in order) if kind.gouraud else p.colors,
                tuple(p.uv[i] for i in order) if kind.textured else (), p.control)


def normal(a, b, c):
    x, y, z = (b[i] - a[i] for i in range(3))
    u, v, w = (c[i] - a[i] for i in range(3))
    return (y * w - z * v, z * u - x * w, x * v - y * u)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def flat_pair(first, second):
    return _dot(first, second) >= FOLD_COS * math.sqrt(_dot(first, first) * _dot(second, second))


def visible_halves(polys, verts):
    """Work in the game's integer coordinates. FF7 culls the entire strip by its first three corners."""
    for p in polys:
        a, b, c = (verts[k] for k in p.v[:3])
        first = normal(a, b, c)
        area1 = _dot(first, first)
        if len(p.v) == 3:
            if area1:
                yield p
            continue
        d = verts[p.v[3]]
        second = normal(b, d, c)
        area2 = _dot(second, second)
        if not area1 or not area2 or not flat_pair(first, second):
            if area1:
                yield _corners(p, FIRST)
            if area2:
                yield _corners(p, SECOND)
        elif area2 > area1 or (area2 == area1 and d[:3] < a[:3]):
            yield _corners(p, (3, 2, 1, 0))
        else:
            yield p


def triangle_keys(p, verts):
    """Triangle footprints up to cyclic rotation. Opposite-facing sheets are separate."""
    points = tuple(verts[i][:3] for i in p.v)
    for order in ((FIRST, SECOND) if len(points) == 4 else (FIRST,)):
        a, b, c = (points[i] for i in order)
        yield min((a, b, c), (b, c, a), (c, a, b))


def layered_caps(faces: set) -> set:
    """Back-to-back triangle keys covered by a third opaque face on the same plane."""
    layered = set()
    for tri in faces:
        if (tri[0], tri[2], tri[1]) not in faces:
            continue
        n = normal(*tri)
        if not any(n):
            continue
        height = _dot(n, tri[0])
        for other in faces:
            if other == tri or any(_dot(n, p) != height for p in other) or _dot(n, normal(*other)) <= 0:
                continue
            # Convex triangle interiors intersect if neither has an edge
            # separating it from every corner of the other. Shared edges are OK.
            if all(any(_dot(n, normal(a, b, p)) > 0 for p in corners)
                   for sides, corners in ((tri, other), (other, tri))
                   for a, b in zip(sides, sides[1:] + sides[:1])):
                layered.add(tri)
                break
    return layered


def _split_edge(tri, edge, vertex, verts, normals):
    """Split a boundary triangle at its neighbour's corner, interpolating the lighting."""
    points = [verts[i][:3] for i in tri.v]
    for k in range(3):
        j, h = (k + 1) % 3, (k + 2) % 3
        if (points[k], points[j]) == edge:
            break
    else:
        return [tri]
    a, b = edge
    c, opposite = verts[vertex][:3], points[h]
    plane = normal(a, b, opposite)
    # Quantization can put a midpoint across the tip of a very thin face.
    if _dot(plane, normal(a, c, opposite)) <= 0 or _dot(plane, normal(c, b, opposite)) <= 0:
        return [tri]
    indices = [(tri.v[k], vertex, tri.v[h]), (vertex, tri.v[j], tri.v[h])]
    if not KINDS[tri.kind].gouraud:
        return [Poly(tri.kind, v, tri.colors) for v in indices]
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    t = _dot(ab, ac) / _dot(ab, ab)
    left, right = tri.colors[k], tri.colors[j]
    rgb = tuple(round(u + t * (v - u)) for u, v in zip(left[:3], right[:3]))
    ni = left[3] if t < 0.5 else right[3]
    if normals is not None and left[3] != right[3] and max(left[3], right[3]) < len(normals):
        ni = int((normals @ ((1 - t) * normals[left[3]] + t * normals[right[3]])).argmax())
    middle = (*rgb, ni)
    return [Poly(tri.kind, indices[0], (left, middle, tri.colors[h])),
            Poly(tri.kind, indices[1], (middle, right, tri.colors[h]))]


def boundary_cuts(edges, outgoing):
    """Unique opposite boundary chains passing within one native unit of the long edge."""
    cuts = defaultdict(dict)
    for (a, b), owners in edges.items():
        if len(owners) != 1 or (b, a) in edges:
            continue
        i, _ = owners[0]
        ab = tuple(y - x for x, y in zip(a, b))
        length2 = _dot(ab, ab)
        candidates = []
        for c in outgoing[b]:
            if ((c, a) not in edges or (a, c) in edges or (c, b) in edges
                    or len(edges[b, c]) != 1 or len(edges[c, a]) != 1):
                continue
            j, vertex = edges[c, a][0]
            if i in (j, edges[b, c][0][0]):
                continue
            ac = tuple(y - x for x, y in zip(a, c))
            along = _dot(ab, ac)
            if 0 < along < length2 and _dot(ac, ac) * length2 - along * along <= length2:
                candidates.append(vertex)
        if len(candidates) == 1:
            cuts[i][a, b] = candidates[0]
    return cuts


def _stitch_edges(polys, verts, normals):
    """Join a long edge A-B to two open edges B-C, C-A in the same rigid part.

    C must lie on A-B to within integer coordinate rounding. Test native
    winding and edge incidence, so a nearby prop or an interior point on a
    closed surface cannot pull the edge off its contour.
    """
    edges = defaultdict(list)
    outgoing = defaultdict(set)
    textured = {key for p in polys if KINDS[p.kind].textured for key in triangle_keys(p, verts)}
    for i, p in enumerate(polys):
        if KINDS[p.kind].textured:
            continue
        order = FIRST if len(p.v) == 3 else (0, 1, 3, 2)
        for k, j in zip(order, order[1:] + order[:1]):
            a, b = verts[p.v[k]][:3], verts[p.v[j]][:3]
            edges[a, b].append((i, p.v[k]))
            outgoing[a].add(b)
    cuts = boundary_cuts(edges, outgoing)
    for i, p in enumerate(polys):
        if i not in cuts or textured.intersection(triangle_keys(p, verts)):
            yield p
            continue
        for order in ((FIRST, SECOND) if len(p.v) == 4 else (FIRST,)):
            parts = [_corners(p, order)]
            for edge, vertex in cuts[i].items():
                parts = [new for tri in parts for new in _split_edge(tri, edge, vertex, verts, normals)]
            yield from parts


def stitched(polys, verts, normals=None):
    # Closing one open seam can expose the adjoining edge of a divided strip.
    # Each successful pass replaces a long edge with shorter existing edges.
    while True:
        result = list(_stitch_edges(polys, verts, normals))
        if len(result) == len(polys):
            return result
        polys = result


def _aligned_layers(safe, verts):
    if not any(KINDS[p.kind].textured for p in safe):
        return safe
    keys = [frozenset(triangle_keys(p, verts)) for p in safe]
    layers = [defaultdict(list), defaultdict(list)]
    for i, (p, halves) in enumerate(zip(safe, keys)):
        for key in halves:
            layers[KINDS[p.kind].textured][key].append(i)
    split = set()
    for key in layers[0].keys() & layers[1].keys():
        packets = layers[0][key] + layers[1][key]
        if len({keys[i] for i in packets}) > 1:
            split.update(packets)
    out = []
    for i, p in enumerate(safe):
        if i in split and len(p.v) == 4:
            out.extend((_corners(p, FIRST), _corners(p, SECOND)))
        else:
            out.append(p)
    return out


def coherent_polys(polys, verts, normals=None, *, orient=True):
    """Retain native packets, splitting only where two halves need different repairs."""
    from ..battlemodel import _repair_winding

    packets = []
    triangles = []
    planes = {}
    seen = set()
    for poly in polys:
        layer = "tex" if KINDS[poly.kind].textured else "color"
        halves = []
        for order in ((FIRST, SECOND) if len(poly.v) == 4 else (FIRST,)):
            corners = tuple((verts[poly.v[k]][:3], poly.corner_colors()[k]) for k in order)
            points = tuple(p for p, _ in corners)
            key = min(points, points[1:] + points[:1], points[2:] + points[:2])
            n = normal(*points)
            if not any(n) or (layer == "color" and key in seen):
                halves.append(None)
                continue
            if layer == "color":
                seen.add(key)
            halves.append(len(triangles))
            triangles.append((layer, 0, corners))
            planes[corners] = n, _dot(n, n)
        packets.append((poly, halves))

    oriented = _repair_winding(triangles, planes, repaint=False) if orient else triangles
    result = []
    for poly, halves in packets:
        flip = [None if i is None else triangles[i] != oriented[i] for i in halves]
        if all(value is False for value in flip):
            result.append(poly)
            continue
        orders = (FIRST, SECOND) if len(halves) == 2 else (FIRST,)
        if all(value is True for value in flip) and len(halves) == 2:
            orders, flip = ((0, 1, 2, 3),), (True,)
        for order, reverse in zip(orders, flip):
            if reverse is None:
                continue
            if reverse:
                order = (order[0], order[2], order[1], *order[3:])
            face = _corners(poly, order)
            if reverse and normals is not None:
                # Clockwise model faces have outward lighting opposite their cross product.
                n = normal(*(verts[k] for k in face.v[:3]))
                face.colors = tuple((*c[:3], int((normals @ -normals[c[3]]).argmax()))
                                    if c[3] < len(normals) and _dot(n, normals[c[3]]) > 0 else c
                                    for c in face.colors)
            result.append(face)
    return result


def stable_polys(polys: list[Poly], verts: list, normals=None) -> list[Poly]:
    """A texture cutout and its opaque backing must get the same native depth.

    A textured triangle may be paired with the next eye triangle while its skin
    backing was paired with a cheek outside the eye. Even though the triangles
    coincide, their packets then sort on different points. Keep matched strips
    compact and split only incompatible strips. FF7 links plain packets ahead of
    texture packets at the same depth, so the skin shows through transparent texels.
    """
    safe = list(visible_halves(polys, verts))
    return coherent_polys(stitched(_aligned_layers(safe, verts), verts, normals), verts, normals)

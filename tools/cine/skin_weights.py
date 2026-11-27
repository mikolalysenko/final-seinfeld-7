"""Continuous movie skin weights for dense meshes with split UV vertices.

Sampling a volumetric field avoids abrupt nearest-surface changes around coat
folds. Trilinear interpolation keeps adjacent points together; retaining every
influence at float precision avoids the former four-weight/1/64 steps.
"""
import bmesh
import numpy as np
from mathutils.kdtree import KDTree


def volume(points, proxy, weights, spacing):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("continuous_weights: spacing must be positive")
    origin = np.floor(points.min(0) / spacing) * spacing - spacing
    shape = np.ceil((points.max(0) - origin) / spacing).astype(int) + 2
    if np.prod(shape) > 2_000_000:
        raise ValueError("continuous_weights: spacing creates too many grid samples")
    good = np.flatnonzero(weights.sum(1) > 1e-4)
    if not len(good):
        raise ValueError("continuous_weights: proxy has no solved weights")
    tree = KDTree(len(good))
    for index in good:
        tree.insert(proxy[index], int(index))
    tree.balance()
    field = np.zeros((*shape, weights.shape[1]), dtype=np.float32)
    for cell in np.ndindex(*shape):
        point = origin + np.array(cell) * spacing
        samples = tree.find_n(point, min(24, len(good)))
        ids = np.array([index for _, index, _ in samples])
        influence = np.array([1.0 / max(distance, 0.005) ** 2 for _, _, distance in samples])
        field[cell] = np.sum(weights[ids] * influence[:, None], axis=0) / influence.sum()
    location = (points - origin) / spacing
    cell = np.floor(location).astype(int)
    fraction = location - cell
    result = np.zeros((len(points), weights.shape[1]), dtype=np.float32)
    for corner in np.ndindex(2, 2, 2):
        index = cell + np.array(corner)
        factor = np.prod(np.where(np.array(corner), fraction, 1 - fraction), axis=1)
        result += field[index[:, 0], index[:, 1], index[:, 2]] * factor[:, None]
    return result


def write(obj, weights, bones):
    weights = np.maximum(weights, 0)
    weights[weights < 1e-8] = 0
    totals = weights.sum(1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("continuous_weights: a vertex has no bone influence")
    weights /= totals
    groups = [obj.vertex_groups.new(name=name) for name in bones]
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.index_update()
    layer = mesh.verts.layers.deform.verify()
    for vertex in mesh.verts:
        row = weights[vertex.index]
        for group in np.flatnonzero(row):
            vertex[layer][groups[group].index] = float(row[group])
    mesh.to_mesh(obj.data)
    mesh.free()

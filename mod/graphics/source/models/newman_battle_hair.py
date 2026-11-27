"""Replace Newman's separate combat curl balls with a shared painted shell.

Only the untextured head primitive changes geometry. Body, glasses, facial
features, eye atlas, rig, animation and weapon accessors are copied. The new
hair receives one directional bake; the separate vertex_ambient pass then
adds same-bone AO to the previously unoccluded body without relighting it.
"""
import argparse
import copy
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf, Writer, FLOAT, UINT, ELEMENT_ARRAY_BUFFER
from surface_finish import corner_normals


def curl_shell():
    """The field r07 curl design, at combat-head scale and with a closed crown."""
    n = 12
    vertices, faces, centres = [], [], []
    for row, (y, rx, rz) in enumerate([(.30, .255, .19), (.415, .26, .195),
                                      (.475, .21, .16), (.51, .12, .09)]):
        for a in np.arange(n) * 2 * np.pi / n:
            yy = y + (.09 * max(0, np.sin(a)) + .06 * min(0, np.sin(a))
                      if row == 0 else .009 * np.sin(6 * a + row * .8))
            lobe = 1 if row == 0 else 1 + .07 * np.cos(6 * a + .85 * row)
            vertices.append([rx * np.cos(a) * lobe, yy, rz * np.sin(a) * lobe - .015])
    vertices = [np.array(v) for v in vertices]
    for row in range(3):
        for i in range(n):
            a = row * n + i
            b = row * n + (i + 1) % n
            c, d = b + n, a + n
            if row == 1 or (row == 2 and i % 2 == 0):
                centre = (vertices[a] + vertices[b] + vertices[c] + vertices[d]) / 4
                normal = centre - [0, .35, 0]
                normal /= np.linalg.norm(normal)
                at = len(vertices)
                vertices.append(centre + normal * .030)
                centres.append(vertices[-1])
                faces.extend([(a, b, at), (b, c, at), (c, d, at), (d, a, at)])
            else:
                faces.extend([(a, b, c), (a, c, d)])
    faces.extend((3 * n, 3 * n + i, 3 * n + i + 1) for i in range(1, n - 1))
    pos = np.asarray(vertices)[faces]
    if np.einsum('ij,ij->i', pos[:, 0], np.cross(pos[:, 1], pos[:, 2])).sum() < 0:
        pos = pos[:, [0, 2, 1]]
    crown = pos[-(n - 2):]
    assert np.all(np.cross(crown[:, 1] - crown[:, 0], crown[:, 2] - crown[:, 0])[:, 1] > 0)
    x, y, z = np.moveaxis(pos, -1, 0)
    theta = np.arctan2((z + .015) / .18, x / .245)
    shade = .72 + .16 * (.5 + .5 * np.cos(6 * theta + .8 * (y - .30) / .07))
    shade += .12 * np.sin(np.pi * np.clip((y - .30) / .21, 0, 1))
    crowns = np.min(np.linalg.norm(pos[:, :, None] - np.array(centres), axis=-1), axis=-1) < 1e-7
    shade[crowns] = 1.28
    return pos * .65, shade[:, :, None] * np.array([60., 35., 23.])


def components(tris):
    _, indices = np.unique(np.round(tris.reshape(-1, 3), 6), axis=0, return_inverse=True)
    indices = indices.reshape(-1, 3)
    parent = np.arange(len(indices))
    owners = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(indices):
        for vertex in row:
            if vertex in owners:
                parent[root(i)] = root(owners[vertex])
            else:
                owners[vertex] = i
    groups = {}
    for i in range(len(indices)):
        groups.setdefault(root(i), []).append(i)
    return [np.array(group) for group in groups.values()]


def build(source, out):
    source, out = Path(source), Path(out)
    g = Gltf(source)
    name = g.doc.get('extras', {}).get('fs7', {}).get('model')
    if name not in ('SEFIROS', 'ENEMY332'):
        raise ValueError('Expected Newman guest or final-duel source')
    if 'fs7_newman_battle_hair' in g.doc.get('extras', {}) or 'fs7_vertex_ambient' in g.doc.get('extras', {}):
        raise ValueError('Use the frozen pre-hair, unoccluded source')
    ref = intake.load_reference(intake.resolve('battle-' + name))
    lengths, _, _ = intake.input_lengths(intake.read_scene(source), ref)
    intake.reproportion(ref, lengths)
    frame = ref.bones[2]
    axes = np.column_stack([frame[:3, 0], frame[:3, 2], -frame[:3, 1]])
    origin = ref.joint(2) + axes @ np.array([0, -.025, 0])
    mi = next(i for i, mesh in enumerate(g.doc['meshes']) if mesh.get('name') == 'bone02_mesh')
    ni = next(i for i, node in enumerate(g.doc['nodes']) if node.get('mesh') == mi)
    worlds, _ = intake.node_worlds(g.doc)
    world = worlds[ni]
    primitives = g.doc['meshes'][mi]['primitives']
    pi = next(i for i, prim in enumerate(primitives) if 'TEXCOORD_0' not in prim['attributes'])
    prim = primitives[pi]
    attrs = {k: g.accessor(a) for k, a in prim['attributes'].items()}
    if set(attrs) != {'POSITION', 'COLOR_0', 'NORMAL'}:
        raise ValueError('Inspect unexpected head attributes before editing')
    ix = g.accessor(prim['indices']).reshape(-1).astype(int)
    old = {k: value[ix] for k, value in attrs.items()}
    tris = old['POSITION'].reshape(-1, 3, 3)
    rgb = intake.linear_to_srgb(old['COLOR_0'][:, :3]).reshape(-1, 3, 3)
    hue = rgb / np.maximum(np.linalg.norm(rgb, axis=2, keepdims=True), 1e-10)
    hair_hue = np.array([60., 35., 23.]) / np.linalg.norm([60., 35., 23.])
    hair = np.max(abs(hue - hair_hue), axis=(1, 2)) < .02
    remove = np.zeros(len(tris), bool)
    groups = []
    for group in components(tris):
        if np.all(hair[group]):
            groups.append(group)
            remove[group] = True
    if len(groups) != 8 or sorted(map(len, groups)) != [36] * 8:
        raise ValueError('Expected eight separate 36-triangle curl balls: ' + str(list(map(len, groups))))
    pos, colour = curl_shell()
    worldpos = pos @ axes.T + origin
    normals = corner_normals(worldpos.reshape(-1, 3))
    light = intake.LIGHT / np.linalg.norm(intake.LIGHT)
    colour = colour.reshape(-1, 3) * (.64 + .36 * np.maximum(0, normals @ light))[:, None]
    local = (worldpos.reshape(-1, 3) - world[:3, 3]) @ np.linalg.inv(world[:3, :3]).T
    new = {'POSITION': local, 'NORMAL': corner_normals(local),
           'COLOR_0': intake.srgb_to_linear(np.clip(colour / 255, 0, 1))}
    if old['COLOR_0'].shape[1] == 4:
        new['COLOR_0'] = np.c_[new['COLOR_0'], np.ones(len(local))]
    joined = {k: np.concatenate([value[np.repeat(~remove, 3)], new[k]]) for k, value in old.items()}
    keys = np.column_stack([np.round(joined[k], 7) for k in sorted(joined)])
    _, keep, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    doc = copy.deepcopy(g.doc)
    w = Writer()
    intake._compact(doc, g.buffer(0), w)
    target = doc['meshes'][mi]['primitives'][pi]
    target['attributes'] = {k: w.accessor(a[keep], 'VEC' + str(a.shape[1]), FLOAT,
                                         minmax=k == 'POSITION') for k, a in joined.items()}
    target['indices'] = w.accessor(index, 'SCALAR', UINT, ELEMENT_ARRAY_BUFFER)
    info = {'recipe': 'newman_battle_hair.py', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'removed_hair_triangles': int(remove.sum()), 'new_hair_triangles': len(pos),
            'old_head_untextured_triangles': len(tris), 'new_head_untextured_triangles': len(index) // 3,
            'body_geometry_changed': False, 'existing_colours_relit': False}
    doc.setdefault('extras', {})['fs7_newman_battle_hair'] = info
    for key, value in doc.items():
        if key not in ('buffers', 'bufferViews', 'accessors'):
            w.doc[key] = value
    compact = Writer()
    intake._compact(w.doc, bytes(w.bin), compact)
    for key, value in w.doc.items():
        if key not in ('buffers', 'bufferViews', 'accessors'):
            compact.doc[key] = value
    compact.save(out)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(build(args.source, args.out))

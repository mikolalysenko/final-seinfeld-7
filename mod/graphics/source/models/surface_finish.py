"""Finish authored intake meshes: corner normals, optional battle light, indexed vertices.

Battle relighting requires flat base colours at authoring time and exactly one
intake lighting pass. Native retained weapons are deliberately excluded.
"""
from pathlib import Path
import argparse
import copy
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf, Writer, FLOAT, USHORT, UINT, ELEMENT_ARRAY_BUFFER


def corner_normals(pos, joints=None, crease=65):
    tri = pos.reshape(-1, 3, 3).astype(float)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError('Remove degenerate triangles before surface finishing')
    face = cross / lengths[:, None]
    angles = np.zeros((len(tri), 3))
    for k in range(3):
        a, b = tri[:, (k+1)%3] - tri[:, k], tri[:, (k+2)%3] - tri[:, k]
        angles[:, k] = np.arccos(np.clip(np.einsum('ij,ij->i', a, b) /
                                       (np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)), -1, 1))
    buckets = {}
    for i, p in enumerate(pos):
        key = tuple(np.round(p, 6)) + (() if joints is None else tuple(joints[i]))
        buckets.setdefault(key, []).append(i)
    result = np.zeros_like(pos)
    limit = np.cos(np.deg2rad(crease))
    for indices in buckets.values():
        for i in indices:
            adjacent = [j for j in indices if face[i//3] @ face[j//3] >= limit]
            n = sum((face[j//3] * angles[j//3, j%3] for j in adjacent), np.zeros(3))
            result[i] = n / np.linalg.norm(n)
    return result


def finish(source, destination, battle_relight=False, crease=65):
    g = Gltf(Path(source))
    if g.doc.get('extras', {}).get('fs7_surface_finish'):
        raise ValueError('Already finished: start from the unmodified intake output')
    doc = copy.deepcopy(g.doc)
    w = Writer()
    intake._compact(doc, g.buffer(0), w)
    worlds, _ = intake.node_worlds(g.doc)
    mesh_nodes = {n['mesh']: i for i, n in enumerate(g.doc['nodes']) if 'mesh' in n}
    counts = {'triangles': 0, 'corners': 0, 'indexed_vertices': 0}
    for mi, mesh in enumerate(doc['meshes']):
        node = g.doc['nodes'][mesh_nodes[mi]]
        if node.get('name', '').startswith('weapon'):
            continue
        for pi, prim in enumerate(mesh['primitives']):
            original = g.doc['meshes'][mi]['primitives'][pi]
            if original.get('mode', 4) != 4:
                raise ValueError('Triangle primitives required')
            attrs = {k: g.accessor(a) for k, a in original['attributes'].items()}
            ix = (g.accessor(original['indices']).reshape(-1).astype(int) if 'indices' in original
                  else np.arange(len(attrs['POSITION'])))
            attrs = {k: v[ix] for k, v in attrs.items()}
            pos = attrs['POSITION']
            normals = corner_normals(pos, attrs.get('JOINTS_0'), crease)
            attrs['NORMAL'] = normals
            if battle_relight:
                world = worlds[mesh_nodes[mi]]
                wp = pos @ world[:3, :3].T + world[:3, 3]
                wn = normals @ np.linalg.inv(world[:3, :3])
                wn /= np.linalg.norm(wn, axis=1)[:, None]
                old_factor = intake.bake_light(wp.reshape(-1, 3, 3), np.ones((len(pos)//3, 3, 3))).reshape(-1, 3)
                base = intake.linear_to_srgb(attrs['COLOR_0'][:, :3]) / old_factor
                light = intake.LIGHT / np.linalg.norm(intake.LIGHT)
                shaded = base * (.64 + .36*np.maximum(0, wn @ light))[:, None]
                attrs['COLOR_0'][:, :3] = intake.srgb_to_linear(np.clip(shaded, 0, 1))
            # Weld only matching corners. UV, colour, skin and hard-normal seams survive.
            keys = np.column_stack([np.round(attrs[k], 6) for k in sorted(attrs)])
            lookup, keep, indices = {}, [], []
            for i, row in enumerate(keys):
                key = tuple(row)
                if key not in lookup:
                    lookup[key] = len(keep)
                    keep.append(i)
                indices.append(lookup[key])
            prim['attributes'] = {}
            for k, arr in attrs.items():
                typ = 'VEC' + str(arr.shape[1])
                prim['attributes'][k] = w.accessor(arr[keep], typ, USHORT if k.startswith('JOINTS') else FLOAT,
                                                  minmax=k == 'POSITION')
            prim['indices'] = w.accessor(np.asarray(indices), 'SCALAR', UINT, ELEMENT_ARRAY_BUFFER)
            counts['triangles'] += len(pos)//3
            counts['corners'] += len(pos)
            counts['indexed_vertices'] += len(keep)
    for k in ('nodes', 'scenes', 'scene', 'skins', 'animations', 'meshes', 'materials', 'textures',
              'samplers', 'images', 'extras', 'asset'):
        if k in doc:
            w.doc[k] = doc[k]
    w.doc.setdefault('extras', {})['fs7_surface_finish'] = dict(counts, battle_relight=battle_relight, crease=crease)
    # Drop the superseded soup buffers rather than merely adding indexed copies.
    compact = Writer()
    intake._compact(w.doc, bytes(w.bin), compact)
    for k, v in w.doc.items():
        if k not in ('buffers', 'bufferViews', 'accessors'):
            compact.doc[k] = v
    compact.save(Path(destination))
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--battle-relight', action='store_true')
    parser.add_argument('--crease', type=float, default=65)
    args = parser.parse_args()
    print(json.dumps(finish(args.source, args.destination, args.battle_relight, args.crease), indent=2))

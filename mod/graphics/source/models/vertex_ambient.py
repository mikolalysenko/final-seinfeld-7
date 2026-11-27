"""Paint local ambient occlusion into vertex colours; repair shared corner normals.

No directional light is added. Existing battle light is retained, and field
light remains dynamic. Occluders ride the same rigid bone, so a transient arm
pose cannot leave a permanent shadow across the chest. Native texture pixels,
UVs, texture modulation, equipped weapon meshes, skeletons and animation buffers
are preserved. Split meshes by rigid bone before using this finisher.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'src'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf, Writer, FLOAT, UINT, USHORT, ELEMENT_ARRAY_BUFFER
from surface_finish import corner_normals


def obscurance(vertices, normals, triangles, radius=.16, samples=32):
    """Cosine-weighted hemisphere rays, with finite-distance contact falloff."""
    unique, inverse = np.unique(np.round(np.c_[vertices, normals], 7), axis=0, return_inverse=True)
    values = []
    centre = triangles.mean(1)
    extent = np.linalg.norm(triangles-centre[:, None], axis=2).max(1)
    phase = np.arange(samples)+.5
    radial = np.sqrt(phase/samples)
    angle = phase*(np.pi*(3-np.sqrt(5)))
    hemi = np.c_[radial*np.cos(angle), radial*np.sin(angle), np.sqrt(1-phase/samples)]
    eps = .0015
    for row in unique:
        point, n = row[:3], row[3:]
        n = n/max(np.linalg.norm(n), 1e-10)
        tangent = np.cross(n, [0, 1, 0] if abs(n[1]) < .9 else [1, 0, 0])
        tangent /= max(np.linalg.norm(tangent), 1e-10)
        rays = hemi @ np.array([tangent, np.cross(n, tangent), n])
        nearby = np.linalg.norm(centre-point, axis=1) < radius+extent
        tri = triangles[nearby]
        # Incident triangles share this point and cannot occlude it.
        tri = tri[np.linalg.norm(tri-point, axis=2).min(1) > eps]
        if not len(tri):
            values.append(0.)
            continue
        origin = point+n*eps
        edge1, edge2 = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        h = np.cross(rays[:, None], edge2[None])
        det = np.einsum('tj,stj->st', edge1, h)
        inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det)>1e-10)
        s = origin-tri[:, 0]
        u = np.einsum('tj,stj->st', s, h)*inv
        q = np.cross(s, edge1)
        v = np.einsum('sj,tj->st', rays, q)*inv
        dist = np.einsum('tj,tj->t', edge2, q)[None]*inv
        hit = (np.abs(det)>1e-10)&(u>=0)&(v>=0)&(u+v<=1)&(dist>eps)&(dist<radius)
        nearest = np.min(np.where(hit, dist, radius), axis=1)
        values.append(float(np.mean((1-nearest/radius)**.65)))
    return np.asarray(values)[inverse]


def build(source, out, strength=.65, radius=.16, samples=32, *, clothing=()):
    source, out = Path(source), Path(out)
    g = Gltf(source)
    if 'fs7_vertex_ambient' in g.doc.get('extras', {}):
        raise ValueError('Start from the unoccluded source; do not multiply the bake twice')
    doc = copy.deepcopy(g.doc)
    w = Writer()
    intake._compact(doc, g.buffer(0), w)
    report = []
    weapons = {n['mesh'] for n in g.doc.get('nodes', [])
               if 'mesh' in n and n.get('name', '').startswith('weapon')}
    for mi, mesh in enumerate(g.doc['meshes']):
        if mi in weapons or (clothing and mesh.get('name') not in clothing):
            continue
        records = []
        for pi, prim in enumerate(mesh['primitives']):
            mat = g.doc['materials'][prim['material']]
            if mat.get('pbrMetallicRoughness', {}).get('baseColorTexture'):
                continue
            attrs = {k: g.accessor(a) for k, a in prim['attributes'].items()}
            ix = g.accessor(prim['indices']).reshape(-1).astype(int) if 'indices' in prim else np.arange(len(attrs['POSITION']))
            attrs = {k: v[ix] for k, v in attrs.items()}
            if 'COLOR_0' not in attrs:
                continue
            records.append((pi, attrs))
        if not records:
            continue
        skin_bones=set()
        for _,a in records:
            if 'JOINTS_0' in a:
                weights=a.get('WEIGHTS_0')
                if weights is None:
                    raise ValueError('Skinned AO meshes require explicit rigid weights')
                if np.any(np.count_nonzero(weights>1e-6,axis=1)!=1):
                    raise ValueError('Split blended skin weights into rigid bone meshes before AO')
                skin_bones.update(int(j) for j in a['JOINTS_0'][weights>1e-6])
        if len(skin_bones)>1:
            raise ValueError('Split each mesh by rigid bone before AO; posed limbs must not shadow each other')
        pos = np.concatenate([a['POSITION'] for _, a in records])
        tri = pos.reshape(-1, 3, 3)
        valid = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)>1e-10
        # Zero-area native placeholders retain their data and get neutral factors.
        normal = np.zeros_like(pos)
        normal[np.repeat(valid, 3)] = corner_normals(pos[np.repeat(valid, 3)], crease=65)
        ao = obscurance(pos, normal, tri[valid], radius, samples)
        factors = 1-strength*np.clip(ao, 0, .75)
        offset = 0
        for pi, attrs in records:
            n = len(attrs['POSITION'])
            newnorm = normal[offset:offset+n]
            if not clothing and 'NORMAL' in attrs:
                good = np.linalg.norm(newnorm, axis=1)>.9
                attrs['NORMAL'][good] = newnorm[good]
            elif not clothing and valid.all():
                attrs['NORMAL'] = newnorm
            rgb = intake.linear_to_srgb(attrs['COLOR_0'][:, :3])
            attrs['COLOR_0'][:, :3] = intake.srgb_to_linear(np.clip(rgb*factors[offset:offset+n, None], 0, 1))
            key = np.column_stack([np.round(attrs[k], 7) for k in sorted(attrs)])
            _, keep, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
            prim = doc['meshes'][mi]['primitives'][pi]
            prim['attributes'] = {k: w.accessor(a[keep], 'VEC'+str(a.shape[1]),
                USHORT if k.startswith('JOINTS') else FLOAT, minmax=k=='POSITION') for k, a in attrs.items()}
            prim['indices'] = w.accessor(index, 'SCALAR', UINT, ELEMENT_ARRAY_BUFFER)
            offset += n
        report.append({'mesh': mesh.get('name', str(mi)), 'triangles': len(tri),
                       'min_factor': float(factors.min()), 'mean_factor': float(factors.mean()),
                       'shaded_corners': int(np.count_nonzero(factors<.985))})
    if clothing:
        missing = set(clothing) - {row['mesh'] for row in report}
        if missing:
            raise ValueError(f'No painted clothing mesh for {sorted(missing)}')
    info = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'strength': strength,
            'radius': radius, 'samples': samples, 'method': 'same-bone cosine-ray ambient occlusion',
            'directional_light_added': False, 'meshes': report}
    doc.setdefault('extras', {})['fs7_vertex_ambient'] = info
    for k, value in doc.items():
        if k not in ('buffers', 'bufferViews', 'accessors'):
            w.doc[k] = value
    compact = Writer()
    intake._compact(w.doc, bytes(w.bin), compact)
    for k, value in w.doc.items():
        if k not in ('buffers', 'bufferViews', 'accessors'):
            compact.doc[k] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    compact.save(out)
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--strength', type=float, default=.65)
    ap.add_argument('--radius', type=float, default=.16)
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--clothing', action='append', default=[], metavar='MESH',
                    help='paint only this garment and retain its authored field lighting normals (repeatable)')
    args = ap.parse_args()
    print(json.dumps(build(args.source, args.out, args.strength, args.radius, args.samples, clothing=args.clothing), indent=2))

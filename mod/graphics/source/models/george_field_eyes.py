"""Enlarge George's native field eyes inside open, surface-fitted glasses.

Start with the frozen shortened BALLET master. Preserve its skull, body,
colours and skeleton; only eye panels and wire frames are replaced. The native
face ID and independent FIELD.TDB eye banks remain unchanged.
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
from fs7.fieldmodel.gltf import Gltf, Writer
from fs7.modelkit import sculpt as S
from jerry_field_family import bones
from native_face_panels import eye_panel


def preserve_body_attributes(reference, finished):
    """Keep the frozen body's exact normals and indexed attributes after a head edit."""
    old, new = Gltf(Path(reference)), Gltf(Path(finished))
    doc = copy.deepcopy(new.doc)
    writer = Writer()
    intake._compact(doc, new.buffer(0), writer)
    old_worlds, _ = intake.node_worlds(old.doc)
    new_worlds, _ = intake.node_worlds(new.doc)
    targets = {n['name']: (i, n) for i, n in enumerate(new.doc['nodes']) if 'mesh' in n}
    materials = {m['name']: i for i, m in enumerate(doc['materials'])}

    def accessor(index):
        acc = copy.deepcopy(old.doc['accessors'][index])
        view = old.doc['bufferViews'][acc['bufferView']]
        offset = view.get('byteOffset', 0)
        raw = old.buffer(view['buffer'])[offset:offset + view['byteLength']]
        acc['bufferView'] = writer.view(raw, view.get('target'))
        if 'byteStride' in view:
            writer.doc['bufferViews'][acc['bufferView']]['byteStride'] = view['byteStride']
        writer.doc['accessors'].append(acc)
        return len(writer.doc['accessors']) - 1

    for oi, node in enumerate(old.doc['nodes']):
        if 'mesh' not in node or node.get('name') == 'part03':
            continue
        ni, target = targets[node['name']]
        if not np.allclose(old_worlds[oi], new_worlds[ni], atol=1e-7):
            raise ValueError('Body mesh transforms differ')
        names = lambda g, n: [g.doc['nodes'][i]['name']
                             for i in g.doc['skins'][n['skin']]['joints']]
        if names(old, node) != names(new, target):
            raise ValueError('Body skin joint ordering differs')
        prims = []
        for original in old.doc['meshes'][node['mesh']]['primitives']:
            prim = copy.deepcopy(original)
            prim['attributes'] = {k: accessor(v) for k, v in original['attributes'].items()}
            prim['indices'] = accessor(original['indices'])
            prim['material'] = materials[old.doc['materials'][original['material']]['name']]
            prims.append(prim)
        doc['meshes'][target['mesh']]['primitives'] = prims
    for k, value in doc.items():
        if k not in ('buffers', 'bufferViews', 'accessors'):
            writer.doc[k] = value
    finish = writer.doc['extras']['fs7_surface_finish']
    finish['indexed_vertices'] = sum(
        writer.doc['accessors'][p['attributes']['POSITION']]['count']
        for m in writer.doc['meshes'] for p in m['primitives'])
    writer.doc['extras']['body_attributes_from_sha256'] = hashlib.sha256(
        Path(reference).read_bytes()).hexdigest()
    compact = Writer()
    intake._compact(writer.doc, bytes(writer.bin), compact)
    for k, value in writer.doc.items():
        if k not in ('buffers', 'bufferViews', 'accessors'):
            compact.doc[k] = value
    compact.save(Path(finished))


def build(source, out):
    source, out = Path(source), Path(out)
    scene = intake.read_scene(source)
    ids = bones(scene)
    ref = intake.load_reference(intake.resolve('field-BALLET'))
    lengths, _, _ = intake.input_lengths(scene, ref)
    if not lengths:
        raise ValueError('Use the saved shortened George master')
    intake.reproportion(ref, lengths)
    origin, scale = ref.joint(3) + [0, -.10, .02], 2.2
    colours = intake.linear_to_srgb(scene.tris.col) * 255
    head = ids == 3
    skin = head & np.all(np.abs(colours - [238, 182, 140]) < .6, axis=(1, 2))
    frames = head & np.all(np.abs(colours - [80, 55, 31]) < .6, axis=(1, 2))
    eye = np.array([scene.materials[i].name == 'eye' for i in scene.tris.mat])
    if skin.sum() <= 40 or frames.sum() != 38:
        raise ValueError('Input does not match the frozen field head and glasses')

    skull = intake.Part(3, scene.tris.pos[skin].copy(), colours[skin].copy(),
                        None, 'vertex colour')
    eyes = []
    for sign in [-1, 1]:
        x0, x1 = (.023, .082) if sign > 0 else (-.082, -.023)
        eyes.append(eye_panel(
            skull, origin, np.eye(3), scale, (x0, .139, x1, .183),
            uv_rect=(5/32 + (sign > 0), 17/32, 26/32 + (sign > 0), 30/32),
            mirror=sign > 0, offset=.004))

    # Only the textured surfaces need the new clipping boundaries. Retaining
    # the opaque skull avoids unnecessary vertices under transparent eye pixels
    # and keeps the native part below its 255-position index limit.
    skull.pos, skull.col = scene.tris.pos[skin].copy(), colours[skin].copy()
    local = (skull.pos - origin) / scale

    def front(vertices, lift):
        vertices = np.asarray(vertices).copy()
        for point in vertices.reshape(-1, 3):
            hits = []
            for tri in local:
                mat = np.column_stack([tri[1, :2] - tri[0, :2],
                                       tri[2, :2] - tri[0, :2]])
                if abs(np.linalg.det(mat)) < 1e-12:
                    continue
                u, v = np.linalg.solve(mat, point[:2] - tri[0, :2])
                if min(u, v) >= -1e-7 and u + v <= 1 + 1e-7:
                    hits.append(tri[0, 2] + u * (tri[1, 2] - tri[0, 2])
                                + v * (tri[2, 2] - tri[0, 2]))
            if not hits:
                raise ValueError('Glasses extend beyond the existing skull')
            point[2] = max(hits) + lift
        return vertices

    rims = np.concatenate([
        S.rim((sign * .0525, .162, .12), .039, .030, .0035, 8)[:16]
        for sign in [-1, 1]
    ] + [S.strip([(-.014, .166, .13), (.014, .166, .13)], .004)[:2]])
    rims = front(rims, .009)
    arms = np.concatenate([
        S.strip([(sign * .091, .166, .10), (sign * .116, .158, 0)], .004)[:2]
        for sign in [-1, 1]
    ])
    positions = origin + np.concatenate([rims, arms]) * scale
    parts = [skull, *eyes, intake.Part(
        3, positions, np.broadcast_to([80, 55, 31], positions.shape).copy(),
        None, 'vertex colour')]
    keep = ~(skin | frames | eye)
    for bone, mi in sorted(set(zip(ids[keep].tolist(), scene.tris.mat[keep].tolist()))):
        selected = keep & (ids == bone) & (scene.tris.mat == mi)
        material = scene.materials[mi].name
        textured = material in ('eye', 'mouth')
        parts.append(intake.Part(
            bone, scene.tris.pos[selected].copy(), colours[selected].copy(),
            scene.tris.uv[selected].copy() if textured else None, material))
    out.parent.mkdir(parents=True, exist_ok=True)
    return intake.write_gltf(ref, parts, out, None, {
        'author': 'codex-models', 'status': 'WIP',
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source': 'Existing George skull with fitted native eyes and open rims',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--restore-body', type=Path,
                        help='Finished candidate whose body attributes should match --source')
    args = parser.parse_args()
    if args.restore_body:
        preserve_body_attributes(args.source, args.restore_body)
    else:
        if args.out is None:
            parser.error('--out is required when authoring the replacement head')
        print(build(args.source, args.out))

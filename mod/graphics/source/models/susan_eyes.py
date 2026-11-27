"""Fit Susan's native eye pixels to her existing sculpt, preserving all other data.

The old retained Aerith panels converged on the nose and protruded in profile.
These independent eye surfaces follow the actual skin triangles. The face is
retopologized along the eye boundaries without changing its surface shape.
Hair, mouth, body, animations, materials and embedded images are preserved.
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
from fs7.fieldmodel.gltf import Gltf, Writer, FLOAT, UINT, USHORT, ELEMENT_ARRAY_BUFFER
from native_face_panels import eye_panel
from surface_finish import corner_normals


def build(source, kind, out):
    source, out = Path(source), Path(out)
    scene = intake.read_scene(source)
    ref = intake.load_reference(intake.resolve(kind + '-EARITH'))
    ids = scene.skeleton.bone_numbers()
    head = scene.tris.joint[:, 0] == ids[3]
    rgb = intake.linear_to_srgb(scene.tris.col) * 255
    hue = rgb.mean(1)
    hue /= np.maximum(np.linalg.norm(hue, axis=1)[:, None], 1e-9)
    skin_colour = np.array([242, 192, 156.])
    skin = head & (np.linalg.norm(hue-skin_colour/np.linalg.norm(skin_colour), axis=1) < .025)
    if skin.sum() < 30:
        raise ValueError('Input does not match Susan\'s existing skin')
    origin = ref.joint(3)
    # The frozen kit sculpt was authored in model/world axes, not head axes.
    axes = np.eye(3)
    skull = intake.Part(3, scene.tris.pos[skin].copy(), rgb[skin].copy(), None, 'skin')
    scale = 2.0 if kind == 'field' else 1.08
    # The original sculpt's authoring origin is displaced along world Y.
    origin = origin + [0, -.02, 0]
    eyes = []
    for sign in [-1, 1]:
        x0, x1 = sorted([sign*.015, sign*.061])
        bank = int(sign > 0)
        uv = (4/32+bank, 16/32, 27/32+bank, 29/32) if kind == 'field' else (0, 0, 1, 1)
        if kind == 'battle':
            # Inspected 176x64 native Aerith pal0: iris/lashes below the brow.
            uv = (12/176, 29/64, 51/176, 57/64)
        eyes.append(eye_panel(skull, origin, axes, scale, (x0, .138, x1, .173),
                              uv_rect=uv, mirror=sign > 0, offset=.008, front_z=.04))
    g = Gltf(source)
    doc = copy.deepcopy(g.doc)
    w = Writer()
    intake._compact(doc, g.buffer(0), w)
    names = {m['name']: i for i, m in enumerate(doc['materials'])}
    eye_name = 'eye' if kind == 'field' else 'ff7_tex_pal0'
    material = names[eye_name]
    target = next(n for n in doc['nodes'] if n.get('name') == ('part03' if kind == 'field' else 'bone03_mesh'))
    prims = doc['meshes'][target['mesh']]['primitives']
    old_eye = [p for p in prims if p['material'] == material]
    if len(old_eye) != 1:
        raise ValueError('Expected one head eye primitive')
    inv = np.linalg.inv(ref.bind[3] if kind == 'field' else ref.bones[3])
    pos = np.concatenate([p.pos for p in eyes]).reshape(-1, 3)
    pos = pos @ inv[:3, :3].T + inv[:3, 3]
    attrs = {'POSITION': pos, 'NORMAL': corner_normals(pos),
             'COLOR_0': np.ones_like(pos), 'TEXCOORD_0': np.concatenate([p.uv for p in eyes]).reshape(-1, 2)}
    for key in ('JOINTS_0', 'WEIGHTS_0'):
        if key in old_eye[0]['attributes']:
            values = g.accessor(old_eye[0]['attributes'][key])
            if not np.all(values == values[0]):
                raise ValueError('Eyes must be rigidly head bound')
            attrs[key] = np.repeat(values[:1], len(pos), axis=0)
    keys = np.column_stack([np.round(attrs[k], 7) for k in sorted(attrs)])
    _, keep, indices = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    eye_vertices = len(keep)
    replacement = {'material': material, 'attributes': {
        k: w.accessor(v[keep], 'VEC'+str(v.shape[1]), USHORT if k == 'JOINTS_0' else FLOAT,
                      minmax=k == 'POSITION') for k, v in attrs.items()},
        'indices': w.accessor(indices, 'SCALAR', UINT, ELEMENT_ARRAY_BUFFER)}
    doc['meshes'][target['mesh']]['primitives'] = [replacement if p['material'] == material else p for p in prims]
    # Split the opaque skin at the same boundaries. Long original cheek polygons
    # otherwise sort over a fitted eye in the PS1 ordering table.
    colour_name = 'vertex colour' if kind == 'field' else 'ff7_color'
    coloured = next(p for p in prims if p['material'] == names[colour_name])
    attr = {k: g.accessor(a) for k, a in coloured['attributes'].items()}
    ix = g.accessor(coloured['indices']).reshape(-1).astype(int)
    attr = {k: v[ix] for k, v in attr.items()}
    cc = intake.linear_to_srgb(attr['COLOR_0'][:, :3]).reshape(-1, 3, 3).mean(1)
    cc /= np.maximum(np.linalg.norm(cc, axis=1)[:, None], 1e-9)
    selected = np.linalg.norm(cc-skin_colour/np.linalg.norm(skin_colour), axis=1) < .025
    local = skull.pos.reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]
    new_attr = {'POSITION': local, 'COLOR_0': intake.srgb_to_linear(skull.col.reshape(-1, 3)/255),
                'NORMAL': corner_normals(local)}
    if 'NORMAL' not in attr:
        new_attr.pop('NORMAL')  # Preserve the existing combat lighting verbatim.
    for key in ('JOINTS_0', 'WEIGHTS_0'):
        if key in attr:
            new_attr[key] = np.repeat(attr[key][:1], len(local), axis=0)
    # Source templates can contain bookkeeping attributes; new triangles must not
    # inherit native polygon IDs. Retained visible head attributes stay exact.
    joined = {k: np.concatenate([attr[k][np.repeat(~selected, 3)], v])
              for k, v in new_attr.items()}
    keys = np.column_stack([np.round(joined[k], 7) for k in sorted(joined)])
    _, keep, indices = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    colour_prim = {'material': names[colour_name], 'attributes': {
        k: w.accessor(v[keep], 'VEC'+str(v.shape[1]), USHORT if k == 'JOINTS_0' else FLOAT,
                      minmax=k == 'POSITION') for k, v in joined.items()},
        'indices': w.accessor(indices, 'SCALAR', UINT, ELEMENT_ARRAY_BUFFER)}
    doc['meshes'][target['mesh']]['primitives'] = [colour_prim if p['material'] == names[colour_name]
                                                 else p for p in doc['meshes'][target['mesh']]['primitives']]
    doc.setdefault('extras', {})['fs7_susan_eyes'] = {
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'method': 'native eyes fitted to existing skin, independent banks', 'status': 'WIP'}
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
    return {'eye_triangles': len(pos)//3, 'indexed_eye_vertices': eye_vertices}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--kind', choices=['field', 'battle'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    print(build(args.source, args.kind, args.out))

"""Repair a field replacement that samples the first bank with both eyes.

Use the original model's eye surfaces to identify its two face sides. Change
only the right eye's UV bytes; geometry, vertex lighting and animation stay
untouched. The authoring recipe must also add U+1 when generating that eye.
"""
import argparse
import hashlib
import struct
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import templates
from fs7.fieldmodel.gltf import Gltf
from fs7.modelkit import Kit
from jerry_field_family import in_bone, eye_frame


def repair(source, name, destination):
    g = Gltf(Path(source))
    native = Kit('field-' + name)
    eye = native.native_material == 'eye'
    heads = np.unique(native.bone[eye])
    if len(heads) != 1:
        raise ValueError('A single native eye-bearing head is required')
    head = int(heads[0])
    center, axes, _ = eye_frame(in_bone(native.pos[eye], native.ref.bones[head]), native.uv[eye])
    doc, original = templates._read_glb(source)
    blob = bytearray(original)
    changed, banks = [], set()
    for mesh in g.doc['meshes']:
        for primitive in mesh['primitives']:
            if g.doc['materials'][primitive['material']].get('name') != 'eye':
                continue
            attrs = primitive['attributes']
            pos = g.accessor(attrs['POSITION'])
            joints = g.accessor(attrs['JOINTS_0'])
            weights = g.accessor(attrs['WEIGHTS_0'])
            if not np.all(joints[:, 0] == native.ref.skin_joint[head]) or not np.allclose(weights, [1, 0, 0, 0]):
                raise ValueError('Eye surfaces must ride the native head rigidly')
            bind = native.ref.bind[head]
            world = pos @ bind[:3, :3].T + bind[:3, 3]
            side = (in_bone(world, native.ref.bones[head]) - center) @ axes[:, 0]
            if np.any(np.abs(side) < 1e-5):
                raise ValueError('Eye vertices intersect the face midline')
            right = side > 0
            banks.update(right.tolist())
            indices = (g.accessor(primitive['indices']).reshape(-1).astype(int)
                       if 'indices' in primitive else np.arange(len(pos)))
            if not np.isin(right[indices].reshape(-1, 3).sum(1), [0, 3]).all():
                raise ValueError('An eye triangle spans both face sides')
            if not right.any():
                continue
            accessor = attrs['TEXCOORD_0']
            if accessor in changed:
                raise ValueError('Eye UV accessor is shared between primitives')
            acc = doc['accessors'][accessor]
            view = doc['bufferViews'][acc['bufferView']]
            if acc['componentType'] != 5126 or acc['type'] != 'VEC2' or view.get('buffer', 0) != 0:
                raise ValueError('Expected embedded float32 UVs')
            offset = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
            stride = view.get('byteStride', 8)
            for i in np.flatnonzero(right):
                at = offset + int(i) * stride
                u = struct.unpack_from('<f', blob, at)[0]
                if not 0 <= u < 1:
                    raise ValueError('Right eye is already banked or has unexpected UVs')
                struct.pack_into('<f', blob, at, u + 1)
            changed.append(accessor)
    if banks != {False, True} or not changed:
        raise ValueError('Both eye surfaces are required')
    templates._write_glb(destination, doc, bytes(blob))
    return {'name': name, 'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'changed_uv_accessors': changed}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    print(repair(args.source, args.model, args.destination))

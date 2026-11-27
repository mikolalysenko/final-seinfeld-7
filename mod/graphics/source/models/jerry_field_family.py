"""One Jerry head across field costumes, fitted to the original FF7 eye landmarks.

Generate the canonical head with jerry_field_fidelity.py; keep that input fixed
when rebuilding a batch. The installed costume contributes only its body/props.
The target's own starter supplies its rig, animations and FIELD.TDB binding.
"""
from pathlib import Path
import argparse
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from fs7.modelkit import Kit


def bones(scene):
    ids = np.array([int(n.removeprefix('bone')) for n in scene.skeleton.names])
    if np.any(scene.tris.joint != scene.tris.joint[:, :1]):
        raise ValueError('Field costume must be rigidly skinned')
    return ids[scene.tris.joint[:, 0]]


def in_bone(pos, matrix):
    inv = np.linalg.inv(matrix)
    return pos @ inv[:3, :3].T + inv[:3, 3]


def eye_frame(pos, uv):
    """Face axes and span from the two native eye banks, in head-bone space."""
    p, t = pos.reshape(-1, 3), uv.reshape(-1, 2)
    _, unique = np.unique(np.round(np.c_[p, t], 6), axis=0, return_index=True)
    p, t = p[unique], t[unique]
    left, right = p[t[:, 0] < 1], p[t[:, 0] >= 1]
    if not len(left) or not len(right):
        raise ValueError('Both native eye banks are required')
    x = right.mean(0) - left.mean(0)
    x /= np.linalg.norm(x)
    # V increases toward the bottom of a FIELD.TDB image. Remove the lateral
    # component before normalizing: the native eye polygons are not symmetric.
    fit = np.linalg.lstsq(np.c_[np.ones(len(p)), p @ x, t[:, 1] % 1], p, rcond=None)[0]
    up = -fit[2]
    up -= (up @ x) * x
    up /= np.linalg.norm(up)
    front = np.cross(x, up)
    return (left.mean(0) + right.mean(0)) / 2, np.column_stack([x, up, front]), np.ptp(p @ x)


def build(head_path, body_path, name, age='adult'):
    native = Kit('field-' + name)
    ref = native.ref
    eye_bones = np.unique(native.bone[native.native_material == 'eye'])
    if len(eye_bones) != 1:
        raise ValueError('Target needs one native eye-bearing head bone')
    hb = int(eye_bones[0])
    donor_ref = intake.load_reference(intake.resolve('field-CLOUD'))
    donor = intake.read_scene(head_path)
    body = intake.read_scene(body_path)
    db, bb = bones(donor), bones(body)
    base = Kit('field-CLOUD')
    de = base.bones(3) & (base.native_material == 'eye')
    ne = native.bones(hb) & (native.native_material == 'eye')
    # Compare original FF7 faces to each other. Our cropped iris panels are
    # flatter than FF7's whole-eye surfaces: treating their slope as a skull
    # axis would tilt the entire replacement head forward.
    dc, da, ds = eye_frame(in_bone(base.pos[de], donor_ref.bones[3]), base.uv[de])
    nc, na, ns = eye_frame(in_bone(native.pos[ne], ref.bones[hb]), native.uv[ne])
    factor = ns / ds
    donor_axes = np.column_stack([donor_ref.bones[3][:3, 0],
                                 donor_ref.bones[3][:3, 2],
                                 -donor_ref.bones[3][:3, 1]])
    target_up = ref.bones[hb][:3, :3] @ na[:, 1]
    neck_corners = 0
    parts = []
    for scene, bone_ids, take in [(body, bb, bb != hb), (donor, db, db == 3)]:
        for b, mi in sorted(set(zip(bone_ids[take].tolist(), scene.tris.mat[take].tolist()))):
            sel = take & (bone_ids == b) & (scene.tris.mat == mi)
            pos = scene.tris.pos[sel].copy()
            if scene is donor:
                # Eye fitting can translate the head relative to its pivot,
                # especially on the small childhood rigs. Keep the bottom of
                # the authored neck at that pivot so it still meets the collar.
                author = (pos - donor_ref.joint(3)) @ donor_axes
                neck_bottom = author[..., 1] < -.005
                local = (in_bone(pos, donor_ref.bones[3]) - dc) @ da
                if age != 'adult':
                    # A younger jaw and shorter pompadour; the eye landmarks
                    # stay fixed, with no independent eye scale or placement.
                    jaw = .88 if age == 'child' else .96
                    local[..., 1] = np.where(local[..., 1] < 0, local[..., 1] * jaw, local[..., 1])
                    above = np.maximum(local[..., 1] - .10, 0)
                    local[..., 1] -= above * (.24 if age == 'child' else .10)
                    local[..., 0] *= 1 + (.035 if age == 'child' else .01) * np.clip(-local[..., 1] / .15, 0, 1)
                local = nc + (local * factor) @ na.T
                pos = local @ ref.bones[hb][:3, :3].T + ref.bones[hb][:3, 3]
                if neck_bottom.any():
                    height = (pos[neck_bottom] - ref.joint(hb)) @ target_up
                    pos[neck_bottom] += (-.025 * factor - height)[:, None] * target_up
                    neck_corners += int(neck_bottom.sum())
                b = hb
            mat = scene.materials[mi].name if mi >= 0 else 'vertex colour'
            tex = mat in ('eye', 'mouth')
            parts.append(intake.Part(int(b), pos, intake.linear_to_srgb(scene.tris.col[sel]) * 255,
                                     scene.tris.uv[sel] if tex else None, mat if tex else 'vertex colour'))
    report = {'head_bone': hb, 'native_eye_span': float(ns), 'reference_eye_span': float(ds),
              'head_scale': float(factor), 'target_eye_center': nc.tolist(), 'age': age,
              'neck_bottom_corners_fitted_to_joint': neck_corners,
              'body_triangles': int(np.count_nonzero(bb != hb)),
              'head_triangles': int(np.count_nonzero(db == 3))}
    return ref, parts, report


if __name__ == '__main__':
    import json
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--head', type=Path, required=True)
    ap.add_argument('--body', type=Path, required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--age', choices=['adult', 'teen', 'child'], default='adult')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    ref, parts, report = build(a.head, a.body, a.model, a.age)
    print(intake.write_gltf(ref, parts, a.out, None,
                           {'author': 'codex-models', 'status': 'WIP', 'concept': 'CA-10-jerry',
                            'source': 'shared Jerry head fitted to native FF7 face landmarks', 'face_fit': report}))
    print(json.dumps(report))

"""Native eyes for Jerry's train/bike heads and Lil Jerry's sailor disguise.

Use the saved pre-repair replacement as --source. Jerry also needs the current
CLOUD master. The native target supplies the skeleton, animation template and
head proportions. Run surface_finish.py on the output to weld attribute seams.
The starter beside the output is scratch data and must stay outside git.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake, templates
from fs7.fieldmodel import Library, gltf, views
from fs7.fieldmodel.scene import FACE_FLAG, TexMap
from fs7.modelkit import Kit
from fs7.preview.sources import _DISCS
from jerry_field_family import bones, in_bone
from native_face_panels import eye_panel


def bind_face(ref, name, face, starter):
    """Bind both the BSX header and runtime DAT face via the explicit override."""
    lib = Library(_DISCS.get(None, 1))
    [view] = views(lib, name)
    view.face = face
    for i, material in enumerate(['eye', 'mouth']):
        view.texmaps[FACE_FLAG | i] = TexMap(
            material, lib.tdb.image(lib.tdb.images_for(face)[i], face), wrap=32)
    gltf.export(view, starter, lib.normals)
    doc, blob = templates._read_glb(starter)
    doc['nodes'][0]['extras']['fs7']['face_override'] = face
    templates._write_glb(starter, doc, blob)
    ref.starter = starter


def skin_bounds(kit, head):
    """Measure native skin, excluding Cloud's long blond hair spikes."""
    colour = kit.col.mean(1)
    take = ((kit.bone == head) & (kit.native_material == '') &
            (colour[:, 2] > .6 * colour[:, 1]) & (colour[:, 0] > 1.1 * colour[:, 1]))
    pos = in_bone(kit.pos[take], kit.ref.bones[head]).reshape(-1, 3)
    if not len(pos):
        raise ValueError('Native skin landmarks are missing')
    return (pos.min(0) + pos.max(0)) / 2, float(np.ptp(pos[:, 0]))


def jerry_parts(source, master, name):
    head = {'ROOTMAP-00': 3, 'BLACKBGB-02': 7}[name]
    target = Kit('field-' + name)
    native = Kit('field-CLOUD')
    donor = intake.read_scene(master)
    body = intake.read_scene(source)
    donor_bones, body_bones = bones(donor), bones(body)
    center, width = skin_bounds(target, head)
    donor_center, donor_width = skin_bounds(native, 3)
    scale = width / donor_width
    donor_up = native.ref.bones[3][:3, 2]
    target_up = target.ref.bones[head][:3, 2]
    parts = []
    for scene, ids, take in [(body, body_bones, body_bones != head),
                             (donor, donor_bones, donor_bones == 3)]:
        for bone, material in sorted(set(zip(ids[take].tolist(), scene.tris.mat[take].tolist()))):
            selected = take & (ids == bone) & (scene.tris.mat == material)
            pos = scene.tris.pos[selected].copy()
            if scene is donor:
                neck_bottom = (pos - native.ref.joint(3)) @ donor_up < -.005
                local = center + (in_bone(pos, native.ref.bones[3]) - donor_center) * scale
                frame = target.ref.bones[head]
                pos = local @ frame[:3, :3].T + frame[:3, 3]
                if neck_bottom.any():
                    height = (pos[neck_bottom] - target.ref.joint(head)) @ target_up
                    pos[neck_bottom] += (-.025 * scale - height)[:, None] * target_up
                bone = head
            mat = scene.materials[material]
            textured = mat.name == 'eye'
            if mat.image is not None and not textured:
                raise ValueError('Unexpected source texture; preserve its binding explicitly')
            col = intake.linear_to_srgb(scene.tris.col[selected]) * 255
            uv = scene.tris.uv[selected] if textured else None
            good = np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1) > 1e-12
            if not good.any():
                raise ValueError('A retained part contains only degenerate triangles')
            parts.append(intake.Part(bone, pos[good], col[good], uv[good] if textured else None,
                                     'eye' if textured else 'vertex colour'))
    return target.ref, parts, {'head_scale': scale, 'native_head_bone': head,
                               'master_sha256': hashlib.sha256(Path(master).read_bytes()).hexdigest()}


def sailor_parts(source):
    """Keep the rooster and uniform; expose native eyes below the sailor helmet."""
    scene = intake.read_scene(source)
    ids = bones(scene)
    if any(mat.image is not None for mat in scene.materials):
        raise ValueError('Use the original sailor source with geometric eyes')
    rgb = intake.linear_to_srgb(scene.tris.col) * 255
    mean = rgb.mean(1)
    unit = mean / np.maximum(np.linalg.norm(mean, axis=1)[:, None], 1e-9)

    def colour(value):
        return np.linalg.norm(unit - np.array(value) / np.linalg.norm(value), axis=1) < .025

    skull_selected = (ids == 3) & colour((153, 62, 31))
    old_eyes = ((ids == 3) & (colour((28, 29, 32)) |
                (colour((231, 169, 48)) & (abs(scene.tris.pos.mean(1)[:, 0]) > .10))))
    if skull_selected.sum() != 32 or old_eyes.sum() != 4:
        raise ValueError('Source does not match the authored rooster skull and four eye triangles')
    parts = []
    for bone in np.unique(ids):
        take = (ids == bone) & ~skull_selected & ~old_eyes
        if take.any():
            pos = scene.tris.pos[take].copy()
            if bone == 3:
                # The old brim projected far beyond the skull and hid the eyes
                # from the elevated field camera. Fit the helmet around the
                # actual head; retain the existing topology, colours and comb.
                dome = colour((35, 63, 125))[take]
                brim = colour((20, 37, 79))[take]
                pos[dome | brim, :, 0] *= .8
                pos[dome, :, 2] = .02 + (pos[dome, :, 2] - .02) * .8
                pos[brim, :, 2] = .02 + (pos[brim, :, 2] - .02) * .62
            parts.append(intake.Part(int(bone), pos, rgb[take], None, 'vertex colour'))
    skull = intake.Part(3, scene.tris.pos[skull_selected].copy(), rgb[skull_selected].copy(),
                        None, 'vertex colour')
    eyes = []
    origin = np.array([0, 1.36132813, .0390625])
    for side in [-1, 1]:
        axes = np.column_stack([[.8, 0, -side * .6], [0, 1, 0], [side * .6, 0, .8]])
        eye = eye_panel(skull, origin, axes, 1, (-.055, -.005, .055, .07),
                        uv_rect=(0, 0, 31/32, 31/32), mirror=side < 0, offset=.003, front_z=.06)
        eye.uv[:, :, 0] += side > 0
        eyes.append(eye)
    return intake.load_reference(intake.resolve('field-SHIP_1-10')), parts + [skull] + eyes, {}


def build(source, name, out, master=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if name == 'SHIP_1-10':
        ref, parts, details = sailor_parts(source)
        face = 4
    elif name in ('ROOTMAP-00', 'BLACKBGB-02') and master is not None:
        ref, parts, details = jerry_parts(source, master, name)
        face = 0
    else:
        raise ValueError('Choose a supported field slot; Jerry requires --master')
    bind_face(ref, name, face, out.with_name(out.stem + '-starter.glb'))
    return intake.write_gltf(ref, parts, out, None, {
        'author': 'codex-models', 'status': 'WIP', 'native_face': face,
        'source': 'native proportions and textured eyes on the authored character head',
        'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(), **details})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model', choices=['ROOTMAP-00', 'BLACKBGB-02', 'SHIP_1-10'], required=True)
    parser.add_argument('--master', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.model, args.out, args.master))

"""Shared Newman field body on each map's own native rig and animation template.

Normal, drawn-letter-opener, carried-head and book variants keep their own
native hand slots. Start from the unoccluded field master; apply vertex AO once
after transferring and adding the props.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from jerry_field_family import bones
from george_field_family import transfer
from newman_letter_opener import design
from surface_finish import finish


def build(master, name, variant, raw, out):
    families = {'normal': 'SEPHIROTH', 'letter-opener': 'SEPHIROTH-MASAMUNE',
                'fire': 'SEPHIROTH-FIRE', 'book': 'SEPHIROTH-BOOK'}
    if variant not in families:
        raise ValueError('Choose normal, letter-opener, fire or book')
    family = families[variant]
    if name not in intake.resolve('newman/field/' + family).instances:
        raise ValueError('Target does not belong to the requested native family')
    scene = intake.read_scene(master)
    if 'fs7_vertex_ambient' in scene.doc.get('extras', {}):
        raise ValueError('Use an unoccluded master; apply AO once after prop assembly')
    ids = bones(scene)
    donor = intake.load_reference(intake.resolve('field-NIVL-03'))
    target = intake.load_reference(intake.resolve('field-' + name))
    old = intake.target_model(donor.target).bones
    new = intake.target_model(target.target).bones
    if [x[:2] for x in old] != [x[:2] for x in new]:
        raise ValueError('Native hierarchy/lengths differ; inspect before transferring')
    lengths, _, _ = intake.input_lengths(scene, donor)
    if not lengths:
        raise ValueError('Use the shortened Newman field master')
    intake.reproportion(donor, lengths)
    intake.reproportion(target, lengths)
    parts = []
    for bone, material in sorted(set(zip(ids.tolist(), scene.tris.mat.tolist()))):
        take = (ids == bone) & (scene.tris.mat == material)
        mat = scene.materials[material].name
        textured = mat in ('eye', 'mouth')
        parts.append(intake.Part(
            bone, transfer(scene.tris.pos[take], donor, target, bone),
            intake.linear_to_srgb(scene.tris.col[take]) * 255,
            scene.tris.uv[take].copy() if textured else None,
            mat if textured else 'vertex colour'))
    if variant in ('letter-opener', 'fire'):
        positions, colours = design('letter-opener', 0, lit=False)
        # Native field Masamune runs along hand-local +Y. Preserve handedness
        # when converting the combat design's +Z blade axis into that frame.
        local = positions[:, :, [0, 2, 1]].copy()
        local[:, :, 2] *= -1
        local = local * .8 + [0, .105, .0605]
        frame = target.bones[15]
        positions = local @ frame[:3, :3].T + frame[:3, 3]
        parts.append(intake.Part(15, positions, colours, None, 'vertex colour'))
    if variant in ('fire', 'book'):
        from newman_field_props import attach
        parts.extend(attach(target, variant))
    intake.write_gltf(target, parts, Path(raw), None, {
        'author': 'codex-models', 'status': 'WIP', 'variant': variant,
        'source': 'Shared Newman field body, head and native eye banks',
        'master_sha256': hashlib.sha256(Path(master).read_bytes()).hexdigest(),
    })
    return finish(raw, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master', required=True, type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--variant', required=True, choices=['normal', 'letter-opener', 'fire', 'book'])
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(build(args.master, args.model, args.variant, args.raw, args.out))

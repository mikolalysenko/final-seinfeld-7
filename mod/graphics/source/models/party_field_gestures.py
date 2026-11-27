"""Sparse character idle gestures without changing field mesh or eye data.

Jerry opens a questioning palm, Elaine shifts her shoulders with a head tilt,
and George adjusts his glasses. A four-second loop leaves most of each pause
in the native resting pose. Walking and running remain exactly unchanged.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import copy
import hashlib
import json
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7.fieldmodel import Library, rig
from fs7.fieldmodel.gltf import Gltf, export
from fs7.fieldmodel.importer import import_all
from fs7.fieldmodel.animation_import import angles, encode_field
from fs7.preview.sources import _DISCS, _field_view
from fs7.preview.model import from_field
from fs7.preview.render import posed
from party_battle_gestures import transfer, blend, smooth
from kramer_motion import align


def two_link(shoulder, target, upper, lower):
    direction = target - shoulder
    distance = np.linalg.norm(direction)
    direction /= distance
    if not abs(upper - lower) < distance < upper + lower:
        raise ValueError('Glasses adjustment target is outside the arm reach')
    pole = np.array([1., .2, 0.])
    pole -= direction * (direction @ pole)
    pole /= np.linalg.norm(pole)
    cosine = (upper * upper + distance * distance - lower * lower) / (2 * upper * distance)
    return shoulder + upper * (direction * cosine + pole * np.sqrt(1 - cosine * cosine))


def build(source, destination):
    source, destination = Path(source), Path(destination)
    # Field metadata uses BCX member names; validate against the canonical source filename.
    name = source.stem
    if name not in ('CLOUD', 'TIFA', 'BALLET'):
        raise ValueError('Use a source named CLOUD.glb, TIFA.glb or BALLET.glb')
    if 'fs7_party_gesture' in Gltf(source).doc.get('extras', {}):
        raise ValueError('Use the frozen source before this gesture pass')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='field-gesture-', dir=destination.parent) as scratch:
        p = Path(scratch)
        canonical = p / (name + '.glb')
        shutil.copyfile(source, canonical)
        base = _DISCS.get(None, 1)
        result = import_all(Library(base), [canonical], party_maps=[])
        lib = Library(base, overrides=result.files)
        view = copy.deepcopy(_field_view(lib, name, 'own'))
        model = from_field(view, lib.normals)
        old = view.animations[0]
        original = old.pose(0)
        reference = np.asarray(rig.globals_(view.bones, original))
        rotations, translations = [], []
        for f in range(120):
            # Return exactly to rest for the long pause and loop seam.
            amount = float(smooth((f - 55) / 14) * smooth((105 - f) / 14))
            directions, turns = {}, {}
            if name == 'CLOUD':
                directions = {6: [-.42, -.86, .12], 7: [-.7, .55, .5]}
                turns[3] = (0, 7 * np.sin((f - 55) / 50 * np.pi), -2)
            elif name == 'TIFA':
                directions = {8: [-.35, -.94, .08], 10: [.25, -.75, .6],
                              14: [.35, -.94, .08], 15: [-.25, -.75, .6]}
                turns[3] = (1, -4, 3)
            else:
                # Wrist stays outside/below the lens; the hand aims toward the temple.
                target = reference[3, :3, 3] + [175, -60, -125]
                shoulder = reference[6, :3, 3]
                elbow = two_link(shoulder, target, abs(view.bones[6][0]), abs(view.bones[7][0]))
                directions = {6: shoulder - elbow, 7: elbow - target, 8: [.55, .7, -.06]}
            world, pose = [], []
            for i, (_, parent, _) in enumerate(view.bones):
                pr = np.eye(3) if parent < 0 else world[parent]
                rotation, tr = original[i]
                matrix = pr @ rig.rotation(*rotation)
                target = reference[i, :3, :3]
                if i in directions:
                    target = align(target, directions[i])
                if i in turns:
                    target = rig.rotation(*(round(x) for x in turns[i])) @ target
                if i in directions or i in turns:
                    matrix = blend(reference[i, :3, :3], target, amount)
                r = angles(pr.T @ matrix, 256, rotation, 1) if amount else rotation
                pose.append((r, tr))
                world.append(pr @ rig.rotation(*r))
            matrices = np.asarray(rig.globals_(view.bones, pose))
            difference = float(posed(model, reference)[:, :, 1].max() - posed(model, matrices)[:, :, 1].max())
            r, tr = pose[0]
            pose[0] = (r, (tr[0], tr[1] + round(difference), tr[2]))
            rotations.append([x[0] for x in pose])
            translations.append([x[1] for x in pose])
        view.animations[0] = encode_field(rotations, translations, old)
        authored = p / 'authored.glb'
        export(view, authored, lib.normals)
        clip = view.anim_names[0]
        transfer(source, authored, destination, [clip], recipe='party_field_gestures.py')
        # Explicit retiming is required for a native single-frame idle.
        from fs7.fieldmodel.animation_import import select_clips
        select_clips(destination, destination, [clip], retime=[clip])
    return {'model': name, 'clip': clip, 'frames': 120,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'output_sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.source, args.destination), indent=2))
    finally:
        _DISCS.close()

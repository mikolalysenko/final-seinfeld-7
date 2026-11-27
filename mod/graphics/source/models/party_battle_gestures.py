"""Character victory gestures on the final native bodies and equipment.

Only anim02 changes. Source meshes, native eye atlases, vertex lighting, rig,
all equipment and every other animation remain intact. Endpoint poses and
duration match the source clip; the weapon follows the authored holding hand.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import battlemodel as bm, intake
from fs7.fieldmodel.animation_import import angles
from fs7.fieldmodel.gltf import Gltf, Writer
from fs7.preview.gltfmodel import quat_matrix, sample
from fs7.preview.model import from_battle
from fs7.preview.render import posed
from fs7.preview.sources import _DISCS
from kramer_motion import align

CAST = {'CLOUD': ('jerry', 13), 'HICLOUD': ('jerry', 13),
        'TIFA': ('elaine', 32), 'YUFI': ('kramer', 19),
        **{name: ('george', 12) for name in ('BARRETT', 'BARRETT2', 'BARRETT3', 'BARRETT4')}}


def smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def blend(a, b, amount):
    q = np.array([bm._quat(a), bm._quat(b)])
    return quat_matrix(sample(np.array([0., 1.]), q, np.array([amount]), 'LINEAR', True))[0]


def character_pose(model, rest, character, phase, step):
    """Aim native limb frames; keep limb lengths and the established foot stance."""
    pos, rotations = rest
    original = model.skeleton.rest(rotations, pos)
    directions, turns = {}, {}
    beat = np.sin(2 * np.pi * phase)
    if character == 'jerry':
        # Open questioning palm, microphone raised, then a small audience look.
        shrug = .5 - .5 * np.cos(2 * np.pi * phase)
        directions = {2: [.06 * beat, 1, -.025], 3: [0, 1, .035],
                      6: [-.25 - .55 * shrug, -.82, .1],
                      7: [-.65, .15 + .7 * shrug, .45],
                      11: [.2, -.97, .1], 12: [.12, .7, .7]}
        turns[3] = (0, 180 * beat, -60 * shrug)
    elif character == 'elaine':
        # Stiff alternating elbows and shoulder pulses: deliberately awkward dance.
        beat = np.sin(6 * np.pi * phase)
        directions = {1: [.18 * beat, 1, .025], 2: [-.16 * beat, 1, .025],
                      26: [-.65, -.6, .2 + .55 * beat],
                      27: [-.3, .55 + .35 * beat, .6],
                      31: [.65, -.6, .2 - .55 * beat],
                      32: [.3, .55 - .35 * beat, .6]}
        turns[2] = (40 * beat, 60 * beat, -80 * beat)
        turns[13] = (180 * max(0, beat), 0, 0)
        turns[20] = (180 * max(0, -beat), 0, 0)
    elif character == 'george':
        # Both arms complain while the head emphatically refuses the result.
        shrug = .5 - .5 * np.cos(2 * np.pi * phase)
        directions = {2: [.04, 1, -.04], 3: [0, 1, .02],
                      6: [-.3 - .5 * shrug, -.7, .12], 7: [-.15, .15 + .65 * shrug, .65],
                      11: [.3 + .5 * shrug, -.7, .12], 12: [.2, .2 + .5 * shrug, .8]}
        turns[3] = (15, 230 * np.sin(4 * np.pi * phase), 0)
    else:
        # A delayed head snap, raised shoulders and the opposite arm thrown out.
        snap = float(np.interp(phase, [0, .22, .32, .48, .58, .78, 1],
                               [0, 0, 1, 1, -.7, -.7, 0]))
        directions = {1: [.13 * beat, 1, .025], 2: [-.25 * snap, 1, -.04],
                      3: [.16 * snap, 1, .04],
                      7: [-.42, .91, .2 * snap], 15: [.42, .91, -.2 * snap],
                      9: [-.45 - .55 * abs(snap), -.5, .25],
                      10: [-.35 - .35 * abs(snap), .25 + .45 * abs(snap), .6],
                      17: [.35, -.9, .18], 18: [-.12, .1, .97]}
        turns[3] = (70 * snap, 380 * snap, 120 * snap)
    out, world = [], []
    for i, bone in enumerate(model.skeleton.bones):
        parent = world[bone.parent] if i else np.eye(3)
        matrix = parent @ bm.rotation(rotations[i])
        if i in directions:
            matrix = align(original[i][:3, :3], directions[i])
        if i in turns:
            matrix = bm.rotation(tuple(round(x) for x in turns[i])) @ matrix
        r = angles(parent.T @ matrix, 4096, rotations[i], step)
        r = tuple(round(x / step) * step for x in r)
        out.append(r)
        world.append(parent @ bm.rotation(r))
    return tuple(pos), out


def encode(frames, key):
    continuous = []
    for pos, rot in frames:
        if not continuous:
            rot = [tuple((x + 2048) % 4096 - 2048 for x in r) for r in rot]
        else:
            rot = [tuple(p + (x - p + 2048) % 4096 - 2048 for p, x in zip(prev, r))
                   for prev, r in zip(continuous[-1][1], rot)]
        continuous.append((pos, rot))
    return bm.Animation(key, continuous, len(continuous)).encode()


def transfer(source, authored, destination, names, recipe='party_battle_gestures.py'):
    """Copy channels onto the original GLB, retaining every equipped weapon mesh."""
    g, a = Gltf(source), Gltf(authored)
    doc, w = copy.deepcopy(g.doc), Writer()
    intake._compact(doc, g.buffer(0), w)
    node_of = {node.get('name'): i for i, node in enumerate(doc['nodes'])}
    for name in names:
        dst = copy.deepcopy(next(an for an in a.doc['animations'] if an['name'] == name))
        for sampler in dst['samplers']:
            for key in ('input', 'output'):
                index = sampler[key]
                sampler[key] = w.accessor(a.accessor(index), a.doc['accessors'][index]['type'], target=None)
        for ch in dst['channels']:
            ch['target']['node'] = node_of[a.doc['nodes'][ch['target']['node']]['name']]
        slot = next(i for i, an in enumerate(doc['animations']) if an['name'] == name)
        doc['animations'][slot] = dst
    selection = doc.setdefault('extras', {}).setdefault('fs7_animation_import', {'version': 1, 'clips': []})
    selection['clips'] = sorted(set(selection['clips']) | set(names))
    doc['extras']['fs7_party_gesture'] = {
        'recipe': recipe, 'revision': 2,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'clips': names}
    for key, value in doc.items():
        if key not in ('buffers', 'bufferViews', 'accessors'):
            w.doc[key] = value
    w.save(destination)


def build(source, destination):
    source, destination = Path(source), Path(destination)
    g = Gltf(source)
    if 'fs7_party_gesture' in g.doc.get('extras', {}):
        raise ValueError('Use the frozen source before this gesture pass')
    name = g.doc['extras']['fs7']['model']
    character, hand = CAST[name]
    base = bm.load(_DISCS.get(None, 1), name)
    native, _ = bm.import_gltf(base, source)
    model = copy.deepcopy(native)
    body, weapon, errors = native.clips()
    if errors:
        raise ValueError(errors)
    section, old = body[2]
    wi, wa = weapon[2]
    if len(old.frames) != len(wa.frames):
        raise ValueError('Inspect differing body and weapon frame counts')
    preview = from_battle(native, weapon=None)
    rest = body[0][1].frames[0]
    rest_joints = np.asarray(native.skeleton.rest(rest[1], rest[0]))
    rest_floor = float(posed(preview, rest_joints)[:, :, 1].max())
    grip = bm._weapon_attachment_offset(native, hand)
    frames, weapons, max_floor_error = [], [], 0.
    for f, (old_pos, old_rot) in enumerate(old.frames):
        if f in (0, len(old.frames) - 1):
            frames.append((old_pos, old_rot))
            weapons.append(wa.frames[f])
            continue
        phase = f / (len(old.frames) - 1)
        weight = float(smooth(f / 6) * smooth((len(old.frames) - 1 - f) / 6))
        pos, rot = character_pose(native, rest, character, phase, 1 << old.key)
        rot = [angles(blend(bm.rotation(a), bm.rotation(b), weight), 4096, a, 1 << old.key)
               for a, b in zip(old_rot, rot)]
        pos = np.round(np.array(old_pos) * (1 - weight) + np.array(pos) * weight).astype(int)
        original = np.asarray(native.skeleton.rest(old_rot, old_pos))
        mats = np.asarray(native.skeleton.rest(rot, pos))
        floor = float(posed(preview, mats)[:, :, 1].max())
        target_floor = (1 - weight) * float(posed(preview, original)[:, :, 1].max()) + weight * rest_floor
        pos[1] += round(target_floor - floor)
        mats = np.asarray(native.skeleton.rest(rot, pos))
        max_floor_error = max(max_floor_error, abs(float(posed(preview, mats)[:, :, 1].max()) - target_floor))
        wp, wr = wa.frames[f]
        original_weapon = np.eye(4)
        original_weapon[:3, :3], original_weapon[:3, 3] = bm.rotation(wr[0]), wp
        # Blend the original weapon's hand-local offset into the fixed rest grip.
        local = np.linalg.inv(original[hand]) @ original_weapon
        local[:3, :3] = blend(local[:3, :3], grip[:3, :3], weight)
        local[:3, 3] = (1 - weight) * local[:3, 3] + weight * grip[:3, 3]
        wm = mats[hand] @ local
        wrot = angles(wm[:3, :3], 4096, wr[0], 1 << wa.key)
        frames.append((tuple(int(x) for x in pos), rot))
        weapons.append((tuple(round(x) for x in wm[:3, 3]), [wrot]))
    model.sections[section], model.sections[wi] = encode(frames, old.key), encode(weapons, wa.key)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='gesture-', dir=destination.parent) as scratch:
        exported = bm.export(model, Path(scratch), glb=True)
        transfer(source, exported, destination, ['anim02'])
    rebuilt, report = bm.import_gltf(base, destination)
    problems = bm.budget_problems(base, rebuilt)
    if problems:
        raise ValueError(problems)
    rb, rw, errors = rebuilt.clips()
    assert not errors, errors
    for slot, (_, clip) in body.items():
        if slot != 2:
            assert rb[slot][1].encode() == clip.encode(), (name, slot, 'body changed')
            assert rw[slot][1].encode() == weapon[slot][1].encode(), (name, slot, 'weapon changed')
    assert rebuilt.sections[rebuilt.tim_index] == native.sections[native.tim_index]
    assert all(rebuilt.weapons[k].encode() == w.encode() for k, w in native.weapons.items())
    return {'model': name, 'character': character, 'hand': hand, 'frames': len(frames),
            'max_floor_error': max_floor_error, 'changed_clips': report.animations,
            'other_native_clips_exact': True, 'weapons_and_tim_exact': True,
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

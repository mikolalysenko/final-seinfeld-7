"""Explicit glTF animation import for native field and battle clips.

Legacy mesh-only assets keep their original animation behaviour. An author
opts selected clips in with extras.fs7_animation_import = {version: 1,
clips: [exact animation names]}. Unselected clips retain their native bytes.
"""
from __future__ import annotations

import math
import numpy as np


def selection(doc):
    spec = doc.get('extras', {}).get('fs7_animation_import')
    if spec is None:
        return None
    if not isinstance(spec, dict) or spec.get('version') != 1:
        raise ValueError('fs7_animation_import requires version 1')
    clips = spec.get('clips')
    if not isinstance(clips, list) or not clips or any(not isinstance(x, str) for x in clips):
        raise ValueError('fs7_animation_import.clips must list exact animation names')
    if len(set(clips)) != len(clips):
        raise ValueError('Duplicate selected animation name')
    retime = spec.get('retime', [])
    if not isinstance(retime, list) or any(x not in clips for x in retime):
        raise ValueError('retime must be a subset of selected clips')
    if type(spec.get('map_only', False)) is not bool:
        raise ValueError('map_only must be a boolean')
    return spec


def author_rig(g, kind, parents, names):
    from ..preview.gltfmodel import load_rig
    spec = selection(g.doc)
    if spec is None:
        return None, {}
    rig = load_rig(g.path, kind)
    if rig.bones != list(range(len(parents))) or rig.parents != list(parents):
        raise ValueError('Animation import requires the target bone hierarchy')
    expected_fps = 30 if kind == 'field' else 15
    if rig.fps != expected_fps:
        raise ValueError(f'{kind} animations must be sampled at {expected_fps} fps')
    if any('two nodes are called' in note for note in rig.notes):
        raise ValueError('Animation import requires unique bone node names')
    relevant = set(rig.joint_nodes)
    for node in list(relevant):
        parent = rig.parent_node.get(node)
        while parent is not None:
            relevant.add(parent)
            parent = rig.parent_node.get(parent)
    by_name = {}
    for i, a in enumerate(rig.anims):
        if a.name in by_name:
            raise ValueError(f'Duplicate animation {a.name!r}')
        by_name[a.name] = i
    for name in spec['clips']:
        if name not in names or name not in by_name:
            raise ValueError(f'Selected animation {name!r} is missing from the target or glTF')
        a = rig.anims[by_name[name]]
        targets = set()
        for channel in g.doc['animations'][by_name[name]]['channels']:
            target = channel.get('target', {})
            key = (target.get('node'), target.get('path'))
            if key in targets or key[0] not in relevant or key[1] not in ('translation', 'rotation', 'scale'):
                raise ValueError(f'{name}: duplicate or unsupported animation target {target}')
            targets.add(key)
        if not targets:
            raise ValueError(f'{name}: selected clip has no channels')
        if not 1 <= a.frames <= 65535:
            raise ValueError(f'{name}: native frame count out of range')
        for _, path, times, values, interpolation in a.channels:
            if interpolation not in ('LINEAR', 'STEP'):
                raise ValueError(f'{name}: bake {interpolation} keys to LINEAR or STEP first')
            if (not len(times) or not np.isfinite(times).all() or not np.isfinite(values).all()
                    or np.any(np.diff(times) <= 0) or abs(times[0]) > 1e-5):
                raise ValueError(f'{name}: finite, increasing keys starting at zero are required')
            if len(times) != len(values):
                raise ValueError(f'{name}: sampler key/value counts differ')
            if path == 'rotation' and np.any(np.linalg.norm(values, axis=1) < 1e-8):
                raise ValueError(f'{name}: zero quaternion')
    return rig, {n: by_name[n] for n in spec['clips']}


def local_matrices(rig, index):
    world = rig.joint_matrices(index)[:, :len(rig.bones)]
    local = world.copy()
    for b, parent in enumerate(rig.parents):
        if parent >= 0:
            local[:, b] = np.linalg.inv(world[:, parent]) @ world[:, b]
    rot = local[:, :, :3, :3]
    if (not np.isfinite(local).all() or not np.allclose(np.swapaxes(rot, -1, -2) @ rot, np.eye(3), atol=2e-5)
            or not np.allclose(np.linalg.det(rot), 1, atol=2e-5)):
        raise ValueError('Native animations support rigid transforms, not animated scale/shear')
    return local


def angles(matrix, turn, reference, step=1):
    """Ry Rx Rz, preserving equivalent native angles and their continuous branch."""
    from ..preview.model import rotations
    ref = np.asarray(reference, float)
    if np.allclose(matrix, rotations(ref, turn), atol=2e-6):
        return tuple(int(x) for x in ref)
    x = math.asin(float(np.clip(-matrix[1, 2], -1, 1)))
    if abs(math.cos(x)) > 1e-7:
        y, z = math.atan2(matrix[0, 2], matrix[2, 2]), math.atan2(matrix[1, 0], matrix[1, 1])
    else:
        y, z = math.atan2(-matrix[2, 0], matrix[0, 0]), 0.
    branches = np.array([[x, y, z], [math.pi-x, y+math.pi, z+math.pi]])*turn/math.tau
    branches = ref+(branches-ref+turn/2)%turn-turn/2
    best = branches[np.argmin(np.square(branches-ref).sum(1))]
    return tuple(int(round(v/step))*step for v in best)


def encode_field(rot, trans, original):
    from .psx import Animation
    rot, trans = np.asarray(rot), np.asarray(trans)
    if rot.shape != trans.shape or rot.ndim != 3 or rot.shape[2] != 3:
        raise ValueError('Expected frame/bone/axis arrays')
    if np.any(trans < -32768) or np.any(trans > 32767):
        raise ValueError('Animation translation exceeds signed 16-bit range')
    channels, rotations, translations, statics = [], [], [], []
    for bone in range(rot.shape[1]):
        flags, values = 0, []
        for axis in range(3):
            track = bytes(int(x)%256 for x in rot[:, bone, axis])
            if len(set(track)) == 1:
                values.append(track[0])
            else:
                if track not in rotations:
                    rotations.append(track)
                values.append(rotations.index(track)); flags |= 1 << axis
        for axis in range(3):
            track = [int(x) for x in trans[:, bone, axis]]
            if len(set(track)) == 1:
                if track[0] == 0:
                    values.append(255)
                else:
                    if track[0] not in statics:
                        statics.append(track[0])
                    values.append(statics.index(track[0]))
            else:
                if track not in translations:
                    translations.append(track)
                values.append(translations.index(track)); flags |= 0x10 << axis
        channels.append((flags, *values, original.channels[bone][7] if bone < len(original.channels) else 0))
    if max(len(rotations), len(translations), len(statics)) > 254:
        raise ValueError('Animation has more than 254 tracks/constants')
    return Animation(len(rot), channels, translations, statics, rotations, original.head)


def import_field(view, mf, g):
    parents = [p for _, p, _ in view.bones]
    rig, chosen = author_rig(g, 'field', parents, view.anim_names)
    if not chosen:
        return []
    spec = selection(g.doc)
    model = mf.models[view.index]
    map_only = spec.get('map_only', False)
    if map_only:
        from .psx import PARTY_FILES
        if not view.source.endswith('.BSX') or view.character not in PARTY_FILES:
            raise ValueError('map_only requires a party member in a named BSX map instance')
        offset = len(view.model.animations)
        bones = view.bones
    else:
        offset = 0
        bones = model.bones
    changed = []
    for name, index in chosen.items():
        slot = view.anim_names.index(name) - offset
        if slot < 0:
            raise ValueError(f'{name}: BCX clips must be edited in the party model, not map_only')
        if slot >= len(model.animations):
            raise ValueError(f'{name}: export the owning map instance to edit its map animation')
        old = mf.animations[model.animations[slot]]
        local = local_matrices(rig, index)
        rot, trans = [], []
        for f, frame in enumerate(local):
            reference = old.pose(min(f, old.frames-1))
            rot.append([angles(m[:3, :3], 256, reference[b][0] if b < len(reference) else (0, 0, 0))
                        for b, m in enumerate(frame)])
            tr = np.rint(frame[:, :3, 3]).astype(int)
            tr[:, 2] -= [ln for ln, _, _ in bones]
            trans.append(tr)
        new = encode_field(rot, trans, old)
        if old.frames == new.frames and all(old.pose(f) == new.pose(f) for f in range(old.frames)):
            continue
        expected_frames = model.frames.get(slot, old.frames)
        if new.frames != expected_frames and name not in spec.get('retime', []):
            raise ValueError(f'{name}: native slot has {expected_frames} frames; explicitly select it in retime')
        # Never overwrite a shared block, and never leave an unreachable block:
        # the native file stores contiguous blocks reachable from its headers.
        block = model.animations[slot]
        uses = sum(m.animations.count(block) for m in mf.models)
        if uses == 1:
            mf.animations[block] = new
        else:
            mf.animations.append(new)
            model.animations[slot] = len(mf.animations)-1
        model.frames.pop(slot, None)
        changed.append(name)
    return changed


def same_battle_frames(a, b):
    """Native Euler angles wrap; preserve the original bytes for equivalent poses."""
    return len(a) == len(b) and all(
        pa == pb and np.array_equal((np.asarray(ra)-np.asarray(rb)) % 4096, np.zeros_like(ra))
        for (pa, ra), (pb, rb) in zip(a, b))


def import_battle(model, g):
    from .. import battlemodel as bm
    if selection(g.doc) is None:
        return []
    if selection(g.doc).get('map_only', False):
        raise ValueError('map_only requires a field party map instance, not a battle model')
    parents = [b.parent if i else -1 for i, b in enumerate(model.skeleton.bones)]
    body, weapon, problems = model.clips()
    if problems:
        raise ValueError('; '.join(problems))
    names = {f'anim{s:02d}': s for s in body}
    rig, chosen = author_rig(g, 'battle', parents, names)
    if not chosen:
        return []
    spec = selection(g.doc)
    changed = []
    for name, index in chosen.items():
        slot = names[name]
        section, old = body[slot]
        local = local_matrices(rig, index)
        if len(local) != len(old.frames) and name not in spec.get('retime', []):
            raise ValueError(f'{name}: frame count changed; explicitly select it in retime')
        frames = []
        for f, frame in enumerate(local):
            expected = np.array([[0, 0, 0] if b == 0 else [0, 0, model.skeleton.bones[parents[b]].length]
                                 for b in range(len(parents))])
            if not np.allclose(frame[1:, :3, 3], expected[1:], atol=.51):
                raise ValueError(f'{name}: battle limbs cannot have animated translation')
            reference = old.frames[min(f, len(old.frames)-1)][1]
            rots = [angles(m[:3, :3], 4096, reference[b], 1 << old.key) for b, m in enumerate(frame)]
            if not frames:
                rots = [tuple((x+2048)%4096-2048 for x in r) for r in rots]
            else:
                rots = [tuple(p+(x-p+2048)%4096-2048 for x,p in zip(r,prev))
                        for r,prev in zip(rots,frames[-1][1])]
            frames.append((tuple(int(round(x)) for x in frame[0, :3, 3]), rots))
        if not same_battle_frames(frames, old.frames):
            model.sections[section] = bm.Animation(old.key, frames, len(frames)).encode()
            changed.append(name)
        if slot in weapon:
            animated = {node for node, _, _, _, _ in rig.anims[index].channels if node in rig.weapons}
            if len(animated) != 1:
                raise ValueError(f'{name}: equipped weapon requires exactly one animated weapon node')
            wi, wa = weapon[slot]
            weapon_index = rig.weapons.index(next(iter(animated)))
            mats = rig.joint_matrices(index)[:, len(rig.bones)+weapon_index]
            rot = mats[:, :3, :3]
            if (not np.isfinite(mats).all() or
                    not np.allclose(np.swapaxes(rot, -1, -2) @ rot, np.eye(3), atol=2e-5) or
                    not np.allclose(np.linalg.det(rot), 1, atol=2e-5)):
                raise ValueError(f'{name}: weapon animation must use rigid transforms')
            wf = []
            for f, m in enumerate(mats):
                ref = wa.frames[min(f, len(wa.frames)-1)][1][0]
                r = angles(m[:3, :3], 4096, ref, 1 << wa.key)
                r = tuple((x+2048)%4096-2048 for x in r) if not wf else tuple(
                    p+(x-p+2048)%4096-2048 for x,p in zip(r,wf[-1][1][0]))
                wf.append((tuple(int(round(x)) for x in m[:3, 3]), [r]))
            if not same_battle_frames(wf, wa.frames):
                model.sections[wi] = bm.Animation(wa.key, wf, len(wf)).encode()
                if name not in changed:
                    changed.append(name)
    return changed


def select_clips(source, output, clips, retime=(), map_only=False):
    """Mark exact clip names for native import; leave all glTF payloads intact."""
    from pathlib import Path
    from .gltf import Gltf, Writer
    source, output = Path(source), Path(output)
    if output.suffix.lower() != '.glb':
        raise ValueError('Write an embedded .glb so image and buffer paths remain valid')
    g = Gltf(source)
    names = {a.get('name') for a in g.doc.get('animations', [])}
    spec = {'version': 1, 'clips': list(clips)}
    if retime:
        spec['retime'] = list(retime)
    if map_only:
        spec['map_only'] = True
    g.doc.setdefault('extras', {})['fs7_animation_import'] = spec
    selection(g.doc)
    if not set(clips) <= names:
        raise ValueError('Selected clips must use exact names from the exported file')
    # Preserve all accessors, including custom attributes and sparse data.
    images = [g.image_bytes(i) for i in range(len(g.doc.get('images', [])))]
    w = Writer()
    w.doc = g.doc
    offsets = []
    for i in range(len(g.doc.get('buffers', []))):
        while len(w.bin) % 4:
            w.bin += b'\0'
        offsets.append(len(w.bin))
        w.bin += g.buffer(i)
    for bv in w.doc.get('bufferViews', []):
        bv['byteOffset'] = bv.get('byteOffset', 0) + offsets[bv.get('buffer', 0)]
        bv['buffer'] = 0
    for im, data in zip(w.doc.get('images', []), images):
        im.pop('uri', None)
        im['bufferView'] = w.view(data)
        if 'mimeType' not in im:
            im['mimeType'] = 'image/png' if data.startswith(b'\x89PNG') else 'image/jpeg'
    w.save(output)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Select authored glTF clips for native FF7 animation import')
    parser.add_argument('source')
    parser.add_argument('output')
    parser.add_argument('--clip', action='append', required=True, help='Exact exported clip name; repeat for each clip')
    parser.add_argument('--retime', action='append', default=[], help='Selected clip allowed to change frame count')
    parser.add_argument('--map-only', action='store_true',
                        help='Import only party map-specific BSX clips; geometry/textures remain in the BCX')
    args = parser.parse_args()
    try:
        select_clips(args.source, args.output, args.clip, args.retime, args.map_only)
    except (ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()

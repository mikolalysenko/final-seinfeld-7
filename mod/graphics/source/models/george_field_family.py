"""George's field costumes share his short body, head and native eye panels.

Each target keeps its own rest pose and animation template. The source is the
finished BALLET master; identical original skeletons are required. Young George
has a fuller horseshoe fringe, and the sailor has a cream uniform and cap.
Run surface_finish.py on the output to weld matching corners.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from jerry_field_family import bones, in_bone

PALETTE = np.array([(200, 152, 92), (54, 64, 112), (156, 72, 52), (178, 152, 106),
                    (240, 238, 230), (238, 182, 140), (150, 108, 66), (70, 48, 32)], float)
SAILOR = np.array([(225, 226, 213), (40, 57, 91), (156, 72, 52), (225, 226, 213),
                   (240, 238, 230), (238, 182, 140), (225, 226, 213), (40, 57, 91)], float)
HAIR = (54, 36, 28)


def transfer(pos, donor, target, bone):
    local = in_bone(pos, donor.bones[bone])
    frame = target.bones[bone]
    return local @ frame[:3, :3].T + frame[:3, 3]


def young_hair(origin):
    rings = []
    angles = np.linspace(-np.radians(112), np.radians(112), 9)
    for y in [.119, .19, .255]:
        radius = np.sqrt(1 - ((y - .162) / .112) ** 2)
        rings.append(np.array([[np.sin(a) * (.112 * radius + .006), y,
                                -np.cos(a) * (.106 * radius + .006)] for a in angles]))
    triangles = []
    for lower, upper in zip(rings[:-1], rings[1:]):
        for i in range(8):
            for t in [[lower[i], upper[i], upper[i + 1]], [lower[i], upper[i + 1], lower[i + 1]]]:
                t = np.asarray(t)
                normal = np.cross(t[1] - t[0], t[2] - t[0])
                center = t.mean(0)
                triangles.append(t if normal @ [center[0], 0, center[2]] > 0 else t[[0, 2, 1]])
    return origin + [0, -.1, .02] + np.array(triangles) * 2.2


def sailor_cap(origin):
    rings = []
    for y, rx, rz in [(.40, .245, .245), (.455, .245, .245), (.55, .27, .25)]:
        rings.append(origin + np.array([[np.cos(t) * rx, y, np.sin(t) * rz + .02]
                                        for t in np.linspace(0, 2 * np.pi, 9)[:-1]]))
    triangles, colours = [], []
    for j in range(2):
        for i in range(8):
            q = (i + 1) % 8
            for t in [[rings[j][i], rings[j + 1][i], rings[j + 1][q]],
                      [rings[j][i], rings[j + 1][q], rings[j][q]]]:
                t = np.asarray(t)
                normal = np.cross(t[1] - t[0], t[2] - t[0])
                center = t.mean(0) - origin
                triangles.append(t if normal @ [center[0], 0, center[2] - .02] > 0 else t[[0, 2, 1]])
                colours.append((40, 57, 91) if j == 0 else (225, 226, 213))
    # The top is a six-triangle fan; the invisible bottom stays open.
    for i in range(1, 7):
        t = np.array([rings[2][0], rings[2][i], rings[2][i + 1]])
        triangles.append(t if np.cross(t[1] - t[0], t[2] - t[0])[1] > 0 else t[[0, 2, 1]])
        colours.append((225, 226, 213))
    return np.array(triangles), np.repeat(np.array(colours)[:, None, :], 3, axis=1)


def build(master, name, variant, out):
    if variant not in ('closeup', 'young', 'sailor'):
        raise ValueError('Choose closeup, young or sailor')
    donor = intake.read_scene(master)
    donor_bones = bones(donor)
    donor_ref = intake.load_reference(intake.resolve('field-BALLET'))
    lengths, _, _ = intake.input_lengths(donor, donor_ref)
    if not lengths:
        raise ValueError('Use the shortened George master')
    ref = intake.load_reference(intake.resolve('field-' + name))
    if intake.target_model(ref.target).bones != intake.target_model(donor_ref.target).bones:
        raise ValueError('Costume and master require identical original skeletons')
    intake.reproportion(donor_ref, lengths)
    intake.reproportion(ref, lengths)
    parts = []
    for bone, material in sorted(set(zip(donor_bones.tolist(), donor.tris.mat.tolist()))):
        take = (donor_bones == bone) & (donor.tris.mat == material)
        pos = transfer(donor.tris.pos[take], donor_ref, ref, bone)
        colour = intake.linear_to_srgb(donor.tris.col[take]) * 255
        mat = donor.materials[material].name
        textured = mat == 'eye'
        if variant == 'young' and bone == 3 and not textured:
            keep = np.max(np.abs(colour.mean(1) - HAIR), axis=1) > 1
            pos, colour = pos[keep], colour[keep]
        if variant == 'sailor' and bone != 3:
            rgb = colour.reshape(-1, 3)
            unit = rgb / np.maximum(np.linalg.norm(rgb, axis=1, keepdims=True), 1e-8)
            palette_unit = PALETTE / np.linalg.norm(PALETTE, axis=1, keepdims=True)
            ids = ((unit[:, None] - palette_unit) ** 2).sum(2).argmin(1)
            light = np.linalg.norm(rgb, axis=1) / np.linalg.norm(PALETTE[ids], axis=1)
            colour = (SAILOR[ids] * light[:, None]).reshape(colour.shape)
        parts.append(intake.Part(bone, pos, colour, donor.tris.uv[take] if textured else None,
                                 mat if textured else 'vertex colour'))
    if variant == 'young':
        pos = transfer(young_hair(donor_ref.joint(3)), donor_ref, ref, 3)
        parts.append(intake.Part(3, pos, np.broadcast_to(HAIR, pos.shape).copy(), None, 'vertex colour'))
    if variant == 'sailor':
        pos, colour = sailor_cap(donor_ref.joint(3))
        parts.append(intake.Part(3, transfer(pos, donor_ref, ref, 3), colour, None, 'vertex colour'))
    return intake.write_gltf(ref, parts, out, None,
                             {'author': 'codex-models', 'status': 'WIP', 'variant': variant,
                              'source': 'shared George body and native-eye head',
                              'master_sha256': hashlib.sha256(Path(master).read_bytes()).hexdigest()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--variant', choices=['closeup', 'young', 'sailor'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.master, args.model, args.variant, args.out))

"""Kramer's close-up and Junon travel disguise on their own native templates.

The normal tall master supplies geometry. The disguise retains its original
cap-and-vest role, with raised open goggles that leave the native eyes visible.
Each variant transfers through bone-local coordinates and keeps its own clips.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from fs7.modelkit import sculpt as S
from jerry_field_family import bones
from george_field_family import transfer
from elaine_combat import mesh, ring_mesh
from surface_finish import finish


def build(master, name, raw, out):
    if name not in ('FSHIP_12-05', 'JUNONE2-05'):
        raise ValueError('Expected a Kramer close-up or Junon disguise')
    donor = intake.read_scene(master)
    ids = bones(donor)
    source = intake.load_reference(intake.resolve('field-YUFI'))
    target = intake.load_reference(intake.resolve('field-' + name))
    a, b = intake.target_model(source.target), intake.target_model(target.target)
    if [x[:2] for x in a.bones] != [x[:2] for x in b.bones]:
        raise ValueError('Variant requires the same original joint hierarchy and lengths')
    lengths, _, _ = intake.input_lengths(donor, source)
    if not lengths:
        raise ValueError('Use the tall Kramer master')
    intake.reproportion(source, lengths)
    intake.reproportion(target, lengths)
    disguise = name == 'JUNONE2-05'
    origin = source.joint(3) + [0, -.025, 0]
    parts = []
    for bone, material in sorted(set(zip(ids.tolist(), donor.tris.mat.tolist()))):
        take = (ids == bone) & (donor.tris.mat == material)
        pos = donor.tris.pos[take].copy()
        colour = intake.linear_to_srgb(donor.tris.col[take]) * 255
        mat = donor.materials[material].name
        uv = donor.tris.uv[take].copy() if mat in ('eye', 'mouth') else None
        if disguise and bone == 3 and uv is None:
            # The cap replaces the tall curl shell; retain brows and side hair.
            hair = np.max(abs(colour - [84, 52, 34]), axis=(1, 2)) < .6
            keep = ~(hair & ((pos - origin)[:, :, 1].max(1) > .425))
            pos, colour = pos[keep], colour[keep]
        if disguise and bone != 3:
            for old, new in [([114,67,42],[151,49,38]),
                             ([59,35,22],[84,30,26]),
                             ([122,69,30],[92,37,28]),
                             ([222,126,54],[38,47,80])]:
                selected = np.max(abs(colour - old), axis=2) < .6
                colour[selected] = new
        parts.append(intake.Part(bone, transfer(pos, source, target, bone), colour,
                                 uv, mat if uv is not None else 'vertex colour'))
    if disguise:
        local = []
        n = 12
        angles = np.arange(n)*2*np.pi/n
        fringe = np.array([[np.cos(t)*.18, .335+.10*max(0,np.sin(t))+.085*min(0,np.sin(t)), np.sin(t)*.15] for t in angles])
        upper = np.array([[np.cos(t)*.19, .45, np.sin(t)*.15] for t in angles])
        ring_mesh(3, [fringe,upper], [84,52,34], local, caps=False)
        rings = [np.array([[np.cos(t)*rx, y, np.sin(t)*rz] for t in np.arange(n)*2*np.pi/n])
                 for y, rx, rz in [(.425,.19,.15),(.49,.205,.16),(.60,.13,.12)]]
        cap = ring_mesh(3, rings, [110,70,45], local, caps=False)
        mesh(3, rings[-1], [(0,i+1,i) for i in range(1,n-1)], [110,70,45], local)
        # Broad flat visor, with shared corners and no hidden underside shell.
        mesh(3, [[-.17,.438,.08],[.17,.438,.08],[.16,.43,.25],[-.16,.43,.25]],
             [(0,2,1),(0,3,2)], [72,45,29], local)
        # Open goggles pushed up over the cap brim, not across the eyes.
        goggles = np.concatenate([S.rim((sign*.072,.478,.17),.055,.029,.005,8)[:16]
                                  for sign in [-1,1]] +
                                 [S.strip([(-.017,.48,.17),(.017,.48,.17)],.006)[:2]])
        local.append(intake.Part(3,goggles,np.broadcast_to([42,67,71],goggles.shape).copy(),None,'vertex colour'))
        for part in local:
            part.pos = transfer(part.pos + origin, source, target, 3)
            part.material = 'vertex colour'
        parts.extend(local)
    intake.write_gltf(target, parts, Path(raw), None, {
        'author': 'codex-models', 'status': 'WIP',
        'source': 'Shared tall Kramer with native anime eyes',
        'variant': 'travel disguise' if disguise else 'close-up',
        'master_sha256': hashlib.sha256(Path(master).read_bytes()).hexdigest(),
    })
    return finish(raw, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.master, args.model, args.raw, args.out))

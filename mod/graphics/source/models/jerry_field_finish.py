"""Consistent Jerry field heads, tailored standard outfits and vertex cloth paint.

Use frozen, unoccluded bodies. The generated head donor has painted facial/curl
colours but no AO; each finished model receives one local AO pass. Every target
keeps its native skeleton, motion and eye binding. Standard outfits share the
main body, fitted bone by bone; costumes retain their own bodies and props.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf
from player_field_heads import head
from jerry_field_family import build as family_parts, bones
from exceptional_field_faces import jerry_parts, bind_face
from player_battle_finish import cut_rows
from surface_finish import finish
from vertex_ambient import build as ambient


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def head_donor(out):
    ref = intake.load_reference(intake.resolve('field-CLOUD'))
    return intake.write_gltf(ref, head('jerry', ref), Path(out), None,
                            {'author': 'codex-models', 'source': 'Unoccluded canonical Jerry head'})


def scene_parts(path):
    scene = intake.read_scene(path)
    ids = bones(scene)
    parts = []
    for b, mi in sorted(set(zip(ids.tolist(), scene.tris.mat.tolist()))):
        take = (ids == b) & (scene.tris.mat == mi)
        material = scene.materials[mi].name
        parts.append(intake.Part(b, scene.tris.pos[take].copy(),
            intake.linear_to_srgb(scene.tris.col[take])*255,
            scene.tris.uv[take].copy() if material in ('eye', 'mouth') else None,
            material if material in ('eye', 'mouth') else 'vertex colour'))
    return parts


def standard_body(master, ref, old):
    """Retarget the current jacket/jeans to original target joint lengths."""
    donor = intake.load_reference(intake.resolve('field-CLOUD'))
    lateral = np.linalg.norm(ref.joint(6)-ref.joint(11))/np.linalg.norm(donor.joint(6)-donor.joint(11))
    child = {1: 2, 2: 3, 6: 7, 7: 8, 11: 12, 12: 13, 15: 16, 16: 17, 19: 20, 20: 21}
    parts = []
    for p in scene_parts(master):
        if p.bone == 3:
            continue
        b = int(p.bone)
        local = (p.pos-donor.joint(b))@donor.bones[b][:3, :3]
        scale = np.full(3, lateral)
        if b in child:
            c = child[b]
            scale[2] = np.linalg.norm(ref.joint(c)-ref.joint(b))/np.linalg.norm(donor.joint(c)-donor.joint(b))
        p.pos = (local*scale)@ref.bones[b][:3, :3].T+ref.joint(b)
        if b == 1:
            # The chest now owns the jacket hem. The pelvis underneath is
            # denim, so the old coat flap cannot protrude between the thighs.
            p.col[:] = [115, 143, 171]
        parts.append(p)
    # Sword variants carry the mic in the hand mesh; retain only its non-skin
    # triangles, not the older mitten beneath the new hand.
    prop_count = 0
    for p in old:
        if p.bone not in (8, 13):
            continue
        colour = p.col.mean(1)
        skin = (colour[:, 0] > colour[:, 1]*1.2) & (colour[:, 2] < colour[:, 1]*.9)
        take = ~skin
        if take.any():
            parts.append(intake.Part(p.bone, p.pos[take].copy(), p.col[take].copy(),
                         p.uv[take].copy() if p.uv is not None else None, p.material))
            prop_count += int(take.sum())
    return parts, {'width_scale': float(lateral), 'preserved_prop_triangles': prop_count}


def integrated_lapels(part, ref):
    """A planned collar/lapel grid shares the closed six-sided jacket surface."""
    b = int(part.bone); M = ref.bones[b]
    axes = np.column_stack([M[:3, 0], M[:3, 2], -M[:3, 1]])
    old = (part.pos-ref.joint(b))@axes
    width_scale = np.ptp(old[:, :, 0])/.55
    height = float((ref.joint(3)-ref.joint(2))@axes[:, 1])
    height_scale = height/.30859375
    specs = [(-.14, .258, .165), (.025, .225, .14),
             (.16, .245, .125), (.235, .235, .105), (.30859375, .105, .065)]
    fronts, rings = [], []
    for row, (y, rx, rz) in enumerate(specs):
        y *= height_scale; rx *= width_scale; rz *= width_scale
        width = rx*.5; z = rz*np.sqrt(3)/2
        shirt = min(width*.82, (.045 if row < 3 else .041)*width_scale)
        lapel = shirt if row < 2 else width*.94
        inner = shirt if row < 4 else .014*width_scale
        fronts.append(np.array([[x, y, z] for x in [-width, -lapel, -shirt, -inner,
                                                   inner, shirt, lapel, width]]))
        rings.append(np.array([[rx, y, 0], [width, y, z], [-width, y, z],
                               [-rx, y, 0], [-width, y, -z], [width, y, -z]]))
    pos, colours = [], []
    coat, lapel, shirt, collar = ([57, 47, 52], [81, 69, 73], [118, 153, 186], [150, 179, 205])
    def triangle(t, colour, outward):
        t = np.asarray(t); normal = np.cross(t[1]-t[0], t[2]-t[0])
        if np.linalg.norm(normal) < 1e-10:
            return
        if normal@outward < 0:
            t = t[[0, 2, 1]]
        pos.append(t); colours.append(np.tile(colour, (3, 1)))
    for row in range(4):
        for cell in range(7):
            colour = coat if cell in (0, 6) else lapel if cell in (1, 5) else shirt
            if row == 3 and cell in (2, 4):
                colour = collar
            a, d = fronts[row][cell:cell+2]; c, e = fronts[row+1][cell:cell+2]
            triangle([a, d, e], colour, [0, 0, 1]); triangle([a, e, c], colour, [0, 0, 1])
        for edge in (0, 2, 3, 4, 5):
            nxt = (edge+1)%6
            a, d, e, c = rings[row][edge], rings[row][nxt], rings[row+1][nxt], rings[row+1][edge]
            outward = (a+d+e+c)/4; outward[1] = 0
            triangle([a, d, e], coat, outward); triangle([a, e, c], coat, outward)
    # Caps include every painted front boundary vertex: no T-junctions at the
    # collar or hem, and no open neckline through which the body is visible.
    for row in (0, 4):
        boundary = np.concatenate([rings[row][:1], fronts[row][::-1], rings[row][3:]])
        centre = np.array([0, rings[row][0, 1], 0])
        for a, d in zip(boundary, np.roll(boundary, -1, axis=0)):
            triangle([centre, a, d], shirt if row == 4 else coat, [0, 1 if row == 4 else -1, 0])
    return intake.Part(b, np.asarray(pos)@axes.T+ref.joint(b), np.asarray(colours, float),
                       None, 'vertex colour')


def cloth_paint(parts, ref, head_bone, standard=False, train=False):
    """Paint seams and folds; native field directional lighting stays dynamic."""
    output, counts = [], []
    for original in parts:
        p = copy.deepcopy(original)
        b = int(p.bone)
        if b == head_bone or p.uv is not None:
            output.append(p)
            continue
        before = len(p.pos)
        if standard and b == 2:
            p = integrated_lapels(p, ref)
        col = p.col.mean(1)
        blue = (col[:, 2] > col[:, 0]*1.13) & (col[:, 2] > col[:, 1]*1.07)
        coat = (col.max(1) < 100) & (col[:, 0] > col[:, 1]*1.08) & (col[:, 2] > col[:, 1]*1.04)
        fabric = blue | coat
        # Keep footwear, props and skin unchanged. The train recipe already
        # paints its shirt and sleeves; only jeans receive this extra fold pass.
        eligible = {6, 7, 11, 12, 15, 16, 19, 20} if standard else set()
        if train:
            eligible = {15, 16, 20, 21}
        if b in eligible and fabric.any():
            local = (p.pos-ref.joint(b))@ref.bones[b][:3, :3]
            lo, hi = local[:, :, 2].min(), local[:, :, 2].max()
            attrs = cut_rows({'POSITION': local.reshape(-1, 3), 'COLOR_0': p.col.reshape(-1, 3)},
                             [lo+(hi-lo)*.76])
            q, rgb = attrs['POSITION'], attrs['COLOR_0']
            t = (q[:, 2]-lo)/max(hi-lo, 1e-9)
            crease = np.exp(-((t-.76)/.07)**2)
            rgb *= (1-.24*crease-.12*np.exp(-((t-.02)/.12)**2))[:, None]
            # Existing end-ring corners carry a faded centre ridge; the new
            # ring supplies the narrow fold. No directional key light is added.
            denim = (rgb[:, 2] > rgb[:, 0]*1.13) & (rgb[:, 2] > rgb[:, 1]*1.07)
            ridge = np.exp(-(q[:, 0]/max(np.ptp(q[:, 0])*.35, 1e-6))**2)
            rgb[denim] += ridge[denim, None]*[7, 6, 5]
            p.pos = (q@ref.bones[b][:3, :3].T+ref.joint(b)).reshape(-1, 3, 3)
            p.col = rgb.reshape(-1, 3, 3)
        elif fabric.any() and (b in (1, 2) or not standard):
            # Preserve costume geometry. Broad waist/edge shading uses its
            # existing vertices, so dress folds and chair/prop outlines survive.
            q = (p.pos-ref.joint(b))@ref.bones[b][:3, :3]
            z = q[:, :, 2]
            t = (z-z.min())/max(float(np.ptp(z)), 1e-9)
            edge = np.clip(abs(q[:, :, 0])/max(float(np.abs(q[:, :, 0]).max()), 1e-9), 0, 1)
            factor = 1-.15*edge**2-.16*np.exp(-((t-.05)/.13)**2)
            p.col[fabric] *= factor[fabric, :, None]
        p.col = np.clip(p.col, 0, 255)
        output.append(p)
        counts.append({'bone': b, 'triangles_before': before, 'triangles_after': len(p.pos)})
    return output, counts


def build(name, family, body, master_body, donor, out, age='adult'):
    body, master_body, donor, out = map(Path, (body, master_body, donor, out))
    for source in (body, master_body, donor):
        extras = Gltf(source).doc.get('extras', {})
        if 'fs7_vertex_ambient' in extras or 'fs7_jerry_field_finish' in extras:
            raise ValueError('Start from frozen unoccluded inputs, not a finished output')
    standard = family in ('CLOUD', 'CLOUD-SWORD', 'CLOUD-CLOSEUP')
    train = family == 'CLOUD-TRAIN'
    out.parent.mkdir(parents=True, exist_ok=True)
    raw, lit = out.with_suffix('.raw.glb'), out.with_suffix('.normals.glb')
    detail = {}
    if train:
        from jerry_train import build as train_build
        train_build(body, donor, raw)
        info = Gltf(raw).doc['extras']['fs7_intake']
        detail = {k: info[k] for k in ('head_scale', 'native_head_bone')}
        ref = intake.load_reference(intake.resolve('field-'+name))
        bind_face(ref, name, 0, raw.with_name(raw.stem+'-bound.glb'))
        parts = scene_parts(raw)
        hb = 3
    elif family == 'CLOUD-BIKE':
        ref, parts, detail = jerry_parts(body, donor, name)
        bind_face(ref, name, 0, raw.with_name(raw.stem+'-bound.glb'))
        hb = 7
    else:
        ref, parts, detail = family_parts(donor, body, name, age)
        hb = detail['head_bone']
    if standard:
        torso, fit = standard_body(master_body, ref, parts)
        parts = torso+[p for p in parts if p.bone == hb]
        detail.update(fit)
    parts, counts = cloth_paint(parts, ref, hb, standard, train)
    intake.write_gltf(ref, parts, raw, None, {'author': 'codex-models', 'status': 'WIP',
        'fs7_jerry_field_finish': {'recipe': 'mod/graphics/source/models/jerry_field_finish.py',
            'family': family, 'age': age, 'body_sha256': sha(body), 'master_body_sha256': sha(master_body),
            'head_sha256': sha(donor), 'fit': detail, 'cloth': counts, 'directional_bakes_added': 0}})
    finish(raw, lit)
    result = ambient(lit, out, strength=.65, radius=.16*detail.get('head_scale', 1.))
    raw.unlink(); lit.unlink()
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name'); ap.add_argument('family')
    ap.add_argument('body', type=Path); ap.add_argument('master_body', type=Path)
    ap.add_argument('donor', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--age', choices=['adult', 'teen', 'child'], default='adult')
    a = ap.parse_args()
    print(build(a.name, a.family, a.body, a.master_body, a.donor, a.out, a.age))

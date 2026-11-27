"""Fit George below Jerry with a round head, open glasses and native anime eyes.

Apply once to a saved T168 model. Scale the skeleton and body together and
replace the head at a separately authored size. Preserve the body's baked
colours, native eye textures and authored equipment.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake, templates
from fs7.modelkit import sculpt as S, shade
from native_face_panels import eye_panel


def head_parts(ref, work):
    """Round bald head, open wire frames, cropped native irises on the actual skin."""
    battle = ref.target.kind == 'battle'
    scale = 1.38 if battle else 2.2
    origin = ref.joint(3) + np.array([0, -.07, .01] if battle else [0, -.10, .02])
    skin = (238, 182, 140)
    elements = [S.ellipsoid((0, .162, 0), (.112, .112, .106)),
                S.ellipsoid((0, .105, .026), (.096, .065, .086), k=.035),
                S.ellipsoid((0, .071, .04), (.075, .04, .06), k=.028),
                S.ellipsoid((0, .14, .117), (.024, .027, .026), k=.012),
                S.capsule((0, -.025, -.01), (0, .07, -.01), .056, k=.025)]
    elements += [S.ellipsoid((sign*.111, .15, -.002), (.018, .03, .022), k=.012)
                 for sign in (-1, 1)]
    tris = S.mesh(elements, 180 if battle else 100, work=work)
    world = origin + tris * scale
    skull = intake.Part(3, world, np.broadcast_to(skin, world.shape).copy(), None,
                        'ff7_color' if battle else 'vertex colour')
    eyes = []
    for sign in (-1, 1):
        x0, x1 = (.021, .073) if sign > 0 else (-.073, -.021)
        uv = (18/220, 31/128, 49/220, 45/128) if battle else (5/32+(sign>0), 17/32, 26/32+(sign>0), 30/32)
        eye = eye_panel(skull, origin, np.eye(3), scale, (x0, .148, x1, .177),
                        uv_rect=uv, mirror=sign > 0, offset=.004)
        eye.material = 'ff7_tex_pal0' if battle else 'eye'
        eyes.append(eye)

    # Project the wire frames and lips onto the exported low-poly skin, not
    # a separate high-resolution surface that can disagree after decimation.
    skin_local = (skull.pos-origin)/scale
    def front(points, lift):
        p = np.asarray(points, float).copy()
        for row in p.reshape(-1, 3):
            hits = []
            for t in skin_local:
                a = np.column_stack([t[1,:2]-t[0,:2], t[2,:2]-t[0,:2]])
                if abs(np.linalg.det(a)) < 1e-12:
                    continue
                u, v = np.linalg.solve(a, row[:2]-t[0,:2])
                if min(u,v) >= -1e-7 and u+v <= 1+1e-7:
                    hits.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
            if not hits:
                raise ValueError('Face feature falls outside the skull')
            row[2] = max(hits)+lift
        return p

    # These frames sit against an opaque skull: rear copies are invisible.
    rims = np.concatenate([S.rim((sign*.047, .163, .12), .034, .025, .0035, 8)[:16]
                           for sign in (-1, 1)] +
                          [S.strip([(-.013,.166,.13),(.013,.166,.13)],.004)[:2]])
    rims = front(rims, .009)
    arms = np.concatenate([S.strip([(sign*.08,.166,.10),(sign*.116,.158,.0)], .004)[:2]
                           for sign in (-1, 1)])
    mouth = front(S.strip([(-.026,.087,0),(0,.083,0),(.026,.088,0)],.003)[[0,1,4,5]], .003)
    brows = front(np.concatenate([S.strip([(sign*.025,.199,0),(sign*.066,.203,0)],.005)[:2]
                                  for sign in (-1, 1)]), .003)

    # A continuous horseshoe fringe. Its sparse triangles follow the scalp;
    # no disconnected large curls or pointed temple clumps.
    angles = np.linspace(-np.radians(112), np.radians(112), 13 if battle else 9)
    rings = []
    for y in [.119,.177,.228]:
        radius = np.sqrt(1-((y-.162)/.112)**2)
        rings.append(np.array([[np.sin(a)*(.112*radius+.006),y,-np.cos(a)*(.106*radius+.006)] for a in angles]))
    hair = []
    for lower, upper in zip(rings[:-1],rings[1:]):
        for i in range(len(angles)-1):
            for t in [[lower[i],upper[i],upper[i+1]],[lower[i],upper[i+1],lower[i+1]]]:
                t=np.asarray(t);n=np.cross(t[1]-t[0],t[2]-t[0]);c=t.mean(0)
                hair.append(t if n @ [c[0],0,c[2]] > 0 else t[[0,2,1]])
    parts = [skull]
    for geom, colour in [(np.asarray(hair),(54,36,28)),(np.concatenate([rims,arms]),(80,55,31)),
                         (mouth,(132,64,49)),(brows,(65,40,28))]:
        p = origin + geom*scale
        parts.append(intake.Part(3,p,np.broadcast_to(colour,p.shape).copy(),None,skull.material))
    if battle:
        for part in parts:
            part.col = shade(part.pos,part.col)
    return parts+eyes


def build(source, target, out, body_scale):
    ref = intake.load_reference(intake.resolve(target))
    scene = intake.read_scene(source)
    found, _, _ = intake.input_lengths(scene, ref)
    if found:
        raise ValueError('Use the saved unscaled T168 input, not an already resized model')
    model = intake.target_model(ref.target)
    original = ([b[0] for b in model.bones] if ref.target.kind == 'field'
                else [b.length for b in model.skeleton.bones])
    lengths = {b: round(v * body_scale) for b, v in enumerate(original) if v}
    problems = intake.length_problems(ref.target, lengths)
    if problems:
        raise ValueError('; '.join(problems))
    joints = scene.skeleton.bone_numbers()
    intake.reproportion(ref, lengths)
    parts = []
    for bone, joint in joints.items():
        if bone == 3:
            continue
        take = scene.tris.joint[:, 0] == joint
        if not take.any():
            continue
        if np.any(scene.tris.joint[take] != joint):
            raise ValueError('George must keep rigid native skinning')
        inv = np.linalg.inv(scene.skeleton.world[joint])
        local = (scene.tris.pos[take] @ inv[:3, :3].T + inv[:3, 3]) * body_scale
        frame = ref.bones[bone]
        pos = local @ frame[:3, :3].T + frame[:3, 3]
        for mi in np.unique(scene.tris.mat[take]):
            sel = scene.tris.mat[take] == mi
            mat = scene.materials[mi]
            textured = mat.image is not None or mat.name in ('eye', 'mouth')
            parts.append(intake.Part(bone, pos[sel], intake.linear_to_srgb(scene.tris.col[take][sel]) * 255,
                                     scene.tris.uv[take][sel] if textured else None, mat.name))
    parts += head_parts(ref, Path(out).parent / ('sculpt-'+ref.target.kind))
    # Retained kit seams can contain zero-area triangles. They do not render
    # and must not enter the normal/welding pass.
    for part in parts:
        t = part.pos
        keep = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1) > 1e-12
        part.pos, part.col = part.pos[keep], part.col[keep]
        if part.uv is not None:
            part.uv = part.uv[keep]
    # Keep authored equipment, eye images and metadata from this exact input.
    ref.starter = Path(source)
    info = intake.write_gltf(ref, parts, out, None,
                            {'author': 'codex-models', 'status': 'WIP',
                             'source': 'T168 George resized around native joints',
                             'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                             'body_scale': body_scale})
    doc, blob = templates._read_glb(out)
    doc.setdefault('extras', {})['fs7_kit'] = {'lit': ref.target.kind != 'field'}
    templates._write_glb(out, doc, blob)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--body-scale', type=float, required=True)
    args = parser.parse_args()
    print(build(args.source, args.target, args.out, args.body_scale))

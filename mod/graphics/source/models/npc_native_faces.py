"""Native anime eyes for Cedric/RUDE, Kramer's father/GODO and Poppie/BUGEN.

Start from a saved pre-repair installed GLB, never from an already repaired
output. Bodies, bone lengths and native animations stay with their own slot.
The field engine supplies face0's open/blink images; geometry supplies placement.
Finish the raw result with surface_finish.py to weld matching attribute corners.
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
from exceptional_field_faces import bind_face
from jerry_field_family import bones, in_bone
from native_face_panels import eye_panel


def front_surface(tris, xy):
    """Frontmost skin Z under each XY point; NaN outside the skull."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1 = (b-a)[:, :2], (c-a)[:, :2]
    den = v0[:, 0]*v1[:, 1] - v0[:, 1]*v1[:, 0]
    valid = abs(den) > 1e-12
    out = []
    for p in xy:
        v2 = p-a[:, :2]
        u = (v2[:, 0]*v1[:, 1]-v2[:, 1]*v1[:, 0])/np.where(valid, den, 1)
        v = (v0[:, 0]*v2[:, 1]-v0[:, 1]*v2[:, 0])/np.where(valid, den, 1)
        hit = valid & (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
        z = a[:, 2]+u*(b-a)[:, 2]+v*(c-a)[:, 2]
        out.append(z[hit].max() if hit.any() else np.nan)
    return np.array(out)


def conform_edges(part):
    """Split neighbouring skin edges at panel cuts before PS1 quantization.

    T-junctions leave one-pixel cracks after rounding bone-local vertices.
    Ear clipping retains every boundary segment without adding center vertices.
    """
    verts = np.unique(np.round(part.pos.reshape(-1, 3), 9), axis=0)
    positions, colours = [], []
    for tri, rgb in zip(part.pos, part.col):
        if np.linalg.norm(np.cross(tri[1]-tri[0], tri[2]-tri[0])) < 1e-10:
            continue
        polygon = []
        for i in range(3):
            a, b = tri[i], tri[(i+1) % 3]
            edge = b-a
            den = edge @ edge
            if den < 1e-18:
                continue
            ts = (verts-a) @ edge/den
            dist = np.linalg.norm(verts-a-ts[:, None]*edge, axis=1)
            use = (ts > 1e-7) & (ts < 1-1e-7) & (dist < 1e-7)
            for t in [0, *sorted(set(np.round(ts[use], 8)))]:
                polygon.append(np.r_[a+t*edge, rgb[i]+t*(rgb[(i+1) % 3]-rgb[i])])
        unique = []
        for vertex in polygon:
            if not unique or np.linalg.norm(vertex[:3]-unique[-1][:3]) > 1e-7:
                unique.append(vertex)
        if len(unique) > 1 and np.linalg.norm(unique[0][:3]-unique[-1][:3]) < 1e-7:
            unique.pop()
        polygon = unique
        while len(polygon) > 3:
            for i in range(len(polygon)):
                t = np.array([polygon[i-1], polygon[i], polygon[(i+1) % len(polygon)]])
                if np.linalg.norm(np.cross(t[1, :3]-t[0, :3], t[2, :3]-t[0, :3])) < 1e-10:
                    continue
                rest = np.delete(np.array(polygon), i, axis=0)
                area = sum(np.linalg.norm(np.cross(rest[j, :3]-rest[0, :3],
                                                  rest[j+1, :3]-rest[0, :3]))
                           for j in range(1, len(rest)-1))
                if area < 1e-10:
                    continue
                positions.append(t[:, :3])
                colours.append(t[:, 3:])
                polygon.pop(i)
                break
            else:
                raise ValueError('Cannot conform skin edge')
        if len(polygon) == 3:
            t = np.array(polygon)
            positions.append(t[:, :3])
            colours.append(t[:, 3:])
    part.pos, part.col = np.array(positions), np.array(colours)


def spectacles(skull, origin):
    """Open octagonal tortoiseshell rims on outward-facing lens planes."""
    rims, ends, inner = [], [], []
    for side in [-1, 1]:
        x, slope = side*.084, side*.6
        grid = np.array([[xx, yy] for xx in np.linspace(x-.06, x+.06, 9)
                         for yy in np.linspace(.276, .372, 9)])
        z = front_surface(skull.pos, origin[:2]+grid)
        plane = np.nanmax(z+slope*(grid[:, 0]-x))+.014
        rim = origin+S.rim((x, .324, 0), .060, .048, .008, 8, depth=.004)
        rim[:, :, 2] = plane-slope*(rim[:, :, 0]-origin[0]-x)
        # A tangent lens stays outside the cheek; projecting individual rim
        # vertices onto curved skin lets the connecting chords sink into it.
        rims.append(rim)
        ends.append(origin+[side*.144, .33, plane-origin[2]-slope*(side*.144-x)])
        inner.append(origin+[side*.024, .33, plane-origin[2]-slope*(side*.024-x)])
    rims.append(S.strip(inner, .008))
    for side, end in zip([-1, 1], ends):
        rims.append(S.strip([end, origin+[side*.2, .32, .06]], .008))
    pos = np.concatenate(rims)
    return intake.Part(skull.bone, pos, np.broadcast_to((130, 90, 50), pos.shape).copy(),
                       None, 'vertex colour')


def build(source, name, family, out):
    if family not in ('cedric', 'father', 'poppie'):
        raise ValueError('Choose cedric, father or poppie')
    source, out = Path(source), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = intake.read_scene(source)
    ids = bones(scene)
    rgb = intake.linear_to_srgb(scene.tris.col)*255
    ref = intake.load_reference(intake.resolve('field-'+name))
    lengths, _, _ = intake.input_lengths(scene, ref)
    if lengths:
        intake.reproportion(ref, lengths)
    from fs7.preview.sources import load_field
    loaded = load_field(name, source)
    if loaded.errors:
        raise ValueError(loaded.errors)
    original = loaded.model.tris
    head = 3
    frames = {int(n.removeprefix('bone')): scene.skeleton.world[i]
              for i, n in enumerate(scene.skeleton.names)}
    origin = frames[head][:3, 3]+[0, -.02, 0]
    unit = rgb.mean(1)
    unit /= np.maximum(np.linalg.norm(unit, axis=1)[:, None], 1e-9)

    def colour(value):
        return np.linalg.norm(unit-np.array(value)/np.linalg.norm(value), axis=1) < .022

    skin = (46, 40, 40) if family == 'father' else (236, 182, 144)
    selected = (ids == head) & colour(skin)
    old_eyes = (ids == head) & colour((40, 30, 26))
    old_frames = ((ids == head) & colour((130, 90, 50)) if family == 'cedric'
                  else np.zeros(len(ids), bool))
    if selected.sum() <= 25 or old_eyes.sum() != 12:
        raise ValueError('Source is not the expected original kit skull and twelve eye triangles')
    parts = []
    for bone in np.unique(ids):
        take = (ids == bone) & ~selected & ~old_eyes & ~old_frames
        if take.any():
            parts.append(intake.Part(int(bone), scene.tris.pos[take].copy(), rgb[take].copy(),
                                     None, 'vertex colour'))
    skull = intake.Part(head, scene.tris.pos[selected].copy(), rgb[selected].copy(), None, 'vertex colour')
    eyes, rectangles = [], []
    for side in [-1, 1]:
        x = side*(.084 if family == 'cedric' else .072)
        w, h = (.040, .024) if family == 'cedric' else (.048, .032)
        rect = (x-w, .324-h, x+w, .324+h)
        eye = eye_panel(skull, origin, np.eye(3), 1, rect,
                        uv_rect=(4/32, 16/32, 27/32, 29/32), mirror=side < 0,
                        offset=.006, front_z=.07)
        eye.uv[:, :, 0] += side > 0
        if family == 'father':
            eye.col[:] = 160  # readable eyes while retaining the dark silhouette
        eyes.append(eye)
        rectangles.append((x, w, h))
    conform_edges(skull)
    local = skull.pos.mean(1)-origin
    for x, w, h in rectangles:
        patch = ((abs(local[:, 0]-x) < w+1e-7) & (abs(local[:, 1]-.324) < h+1e-7)
                 & (local[:, 2] > .07))
        # Prevent the importer pairing an under-eye patch with a long cheek:
        # their combined depth would cover the eye in the PS1 ordering table.
        # A two-level blue seam is imperceptible; other triangles still pair.
        skull.col[patch, :, 2] = np.minimum(skull.col[patch, :, 2]+2, 255)
    if family == 'cedric':
        parts.append(spectacles(skull, origin))
    parts += [skull]+eyes
    for part in parts:
        local = in_bone(part.pos, frames[part.bone])
        if part.bone != head:
            # Preserve the installed PS1 coordinates, including half-unit
            # authoring values whose second float round-trip can round away.
            native = np.unique(original.pos[original.bone == part.bone].reshape(-1, 3), axis=0)
            raw = local.reshape(-1, 3)*[512, -512, -512]
            distances = np.linalg.norm(raw[:, None]-native, axis=2)
            match = distances.argmin(1)
            if distances[np.arange(len(raw)), match].max() > 1.0:
                raise ValueError('Retained body no longer matches its installed bone coordinates')
            local = (native[match]/[512, -512, -512]).reshape(local.shape)
        frame = ref.bones[part.bone]
        part.pos = local @ frame[:3, :3].T+frame[:3, 3]
        good = np.linalg.norm(np.cross(part.pos[:, 1]-part.pos[:, 0],
                                      part.pos[:, 2]-part.pos[:, 0]), axis=1) > 1e-10
        part.pos, part.col = part.pos[good], part.col[good]
        if part.uv is not None:
            part.uv = part.uv[good]
    bind_face(ref, name, 0, out.with_name(out.stem+'-starter.glb'))
    return intake.write_gltf(ref, parts, out, None, {
        'author': 'codex-models', 'status': 'WIP', 'family': family, 'native_face': 0,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source': 'native eyes on the authored skull; original body, bone lengths and slot animations'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--family', choices=['cedric', 'father'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.model, args.family, args.out))

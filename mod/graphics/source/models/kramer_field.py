"""Angular Kramer field head with native eyes and an upright continuous curl shell.

Use the frozen tall YUFI master as input. All non-head indexed attributes and
joints are retained exactly. The face is split at eye boundaries to prevent
large opaque polygons from sorting over native eye packets in oblique views.
Field colours are unbaked; finish indexes matching corners without erasing seams.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from fs7 import intake
from jerry_field_family import bones
from elaine_combat import mesh, loft, ring_mesh
from native_face_panels import eye_panel
from surface_finish import finish
from george_field_eyes import preserve_body_attributes


def build(source, raw, out):
    source, raw, out = Path(source), Path(raw), Path(out)
    s = intake.read_scene(source)
    ids = bones(s)
    ref = intake.load_reference(intake.resolve('field-YUFI'))
    lengths, _, _ = intake.input_lengths(s, ref)
    assert lengths
    intake.reproportion(ref, lengths)
    parts = []
    for b, mi in sorted(set(zip(ids[ids != 3].tolist(), s.tris.mat[ids != 3].tolist()))):
        take = (ids == b) & (s.tris.mat == mi)
        mat = s.materials[mi].name
        parts.append(intake.Part(b, s.tris.pos[take].copy(), intake.linear_to_srgb(s.tris.col[take]) * 255, s.tris.uv[take].copy() if mat in ('eye', 'mouth') else None, mat))
    origin = ref.joint(3) + [0, -0.025, 0]
    local = []
    skin = np.array([238, 184, 142.0])
    hair = np.array([84, 52, 34.0])
    b = 3
    outline = np.array([[-0.7, 1], [0.7, 1], [1, 0.5], [1, -0.45], [0.65, -1], [-0.65, -1], [-1, -0.45], [-1, 0.5]])
    rings = [np.column_stack([outline[:, 0] * rx, np.full(8, y), outline[:, 1] * rz]) for y, rx, rz in [(0.02, 0.1, 0.08), (0.12, 0.145, 0.11), (0.23, 0.17, 0.13), (0.35, 0.17, 0.13), (0.42, 0.15, 0.12), (0.46, 0.12, 0.09)]]
    skull = ring_mesh(b, rings, skin, local)
    keep = skull.pos[:, :, 1].min(1) < 0.459
    skull.pos, skull.col = (skull.pos[keep], skull.col[keep])
    for sign in [-1, 1]:
        eye = eye_panel(skull, np.zeros(3), np.eye(3), 1, (sign * 0.066 - 0.043, 0.272, sign * 0.066 + 0.043, 0.34), uv_rect=(4 / 32 + (sign > 0), 16 / 32, 27 / 32 + (sign > 0), 29 / 32), mirror=sign < 0, offset=0.008)
        local.append(eye)

    def front(x, y, lift=0.01):
        hits = []
        for tri in skull.pos:
            a = np.column_stack([tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]])
            if abs(np.linalg.det(a)) < 1e-10:
                continue
            u, v = np.linalg.solve(a, np.array([x, y]) - tri[0, :2])
            if min(u, v) >= -1e-07 and u + v <= 1 + 1e-07:
                hits.append(tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2]))
        return [x, y, max(hits) + lift]
    for sign in [-1, 1]:
        xy = [(sign * 0.025, 0.39), (sign * 0.105, 0.4), (sign * 0.1, 0.418), (sign * 0.025, 0.408)]
        if sign < 0:
            xy = [(x, y + 0.006) for x, y in xy]
        mesh(b, [front(x, y) for x, y in xy], [(0, 1, 2), (0, 2, 3)] if sign > 0 else [(0, 2, 1), (0, 3, 2)], hair, local)
        c = np.array([sign * 0.175, 0.275, 0])
        v = [c + [0, -0.045, 0], c + [0, 0.045, 0], c + [sign * 0.026, 0, 0.025], c + [0, 0, -0.025]]
        mesh(b, v, [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)], skin, local)
    v = [front(-0.02, 0.34), front(0.02, 0.34), front(-0.035, 0.22), front(0.035, 0.22), [-0.02, 0.26, 0.205], [0.02, 0.26, 0.205]]
    mesh(b, v, [(0, 2, 4), (0, 4, 5), (0, 5, 1), (1, 5, 3), (2, 3, 5), (2, 5, 4)], skin, local)
    mesh(b, [front(x, y, 0.014) for x, y in [(-0.055, 0.16), (0.06, 0.171), (0.045, 0.153), (-0.05, 0.15)]], [(0, 2, 1), (0, 3, 2)], [132, 65, 48], local)
    loft(b, [[0, -0.04, 0], [0, 0.08, 0]], [(0.06, 0.055), (0.07, 0.06)], skin, local, 6, ([1, 0, 0], [0, 0, 1]))
    rings = []
    n = 16
    for row, (fraction, radius) in enumerate([(0, 1), (0.18, 1.08), (0.4, 1.13), (0.62, 1.12), (0.82, 0.9), (1, 0.42)]):
        ring = []
        for i in range(n):
            theta = i * 2 * np.pi / n
            base_y = 0.335 + 0.1 * max(0, np.sin(theta)) + 0.085 * min(0, np.sin(theta))
            lobes = 1 if row == 0 else 1 + 0.15 * np.cos(4 * theta + np.pi * row)
            y = base_y * (1 - fraction) + 0.685 * fraction
            if row:
                y += 0.025 * np.sin(4 * theta + 0.8 * row)
            ring.append([np.cos(theta) * 0.18 * radius * lobes, y, -0.04 * fraction + np.sin(theta) * 0.15 * radius * lobes])
        rings.append(np.asarray(ring))
    h = ring_mesh(b, rings, hair, local, caps=False)
    mesh(b, rings[-1], [(0, i + 1, i) for i in range(1, n - 1)], hair, local)
    for part in local:
        part.pos += origin
        if part.uv is None:
            part.material = 'vertex colour'
    parts += local

    raw.parent.mkdir(parents=True, exist_ok=True)
    intake.write_gltf(ref, parts, raw, None, {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source": "Upright lobed hair and angular long face on preserved tall Kramer body",
        "author": "codex-models", "status": "WIP",
    })
    finish(raw, out)
    preserve_body_attributes(source, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.source, args.raw, args.out))

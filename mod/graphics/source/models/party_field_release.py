"""Rebuild the map costumes from George's party head and finish the field cast.

Run this after the character recipes and map-specific RAM reductions.
"""

from __future__ import annotations

import argparse
import copy
import itertools
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import face_pass as fp
import jerry_ff7 as jf
import numpy as np

from fs7.fieldmodel.cast import COSTUMES
from fs7.fieldmodel.gltf import Gltf, Writer
from fs7.fieldmodel.scene import FACE_FLAG

FIELD = fp.FIELD
PLAIN = "vertex colour"


def inverse_bind(g, bone):
    skin = g.doc["skins"][0]
    index = next(i for i, node in enumerate(skin["joints"]) if g.doc["nodes"][node]["name"] == bone)
    return g._acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4)[index].T


def move_to(head, donor, target):
    # Positions in the GLB are already posed. JUNONL1's sailor looks over a shoulder.
    matrix = np.linalg.inv(inverse_bind(target, "bone03")) @ inverse_bind(donor, "bone03")
    head.pos = head.pos @ matrix[:3, :3].T + matrix[:3, 3]
    head.nrm = head.nrm @ matrix[:3, :3].T
    return head


def reduced_head(src, work):
    # Use the same reducer as the map assets; it locks skin twins underneath transparent decals.
    import sys

    sys.path.insert(0, str(FIELD))
    from ram_lod import reduce_part

    gltf = Gltf(src)
    writer = Writer()
    writer.doc = copy.deepcopy(gltf.doc)
    writer.bin = bytearray(gltf.glb_bin)
    mesh = next(m for m in writer.doc["meshes"] if m["name"] == "part03")
    reduce_part(gltf, writer, mesh, 1, 0.73)
    writer.save(work)
    return fp.Glb(work)


def sailor_hat():
    # The cap sits on the scalp, with a low navy band and an overhanging cloth crown.
    rows = []
    for y, rx, rz in [
        (1.795, 0.187, 0.177),
        (1.847, 0.199, 0.185),
        (1.90, 0.226, 0.204),
        (1.949, 0.178, 0.166),
    ]:
        a = np.arange(10) * (2 * np.pi / 10)
        rows.append(np.stack([rx * np.sin(a), y + 0.015 * np.cos(a), -0.025 + rz * np.cos(a)], axis=1))
    tris, colours = [], []
    for k, (low, high) in enumerate(itertools.pairwise(rows)):
        for i in range(10):
            j = (i + 1) % 10
            tris.extend([[low[i], low[j], high[j]], [low[i], high[j], high[i]]])
            rgb = (44, 59, 83) if k == 0 else (221, 222, 202)
            colours.extend([rgb, rgb])
    for i in range(1, 9):
        tris.append([rows[-1][0], rows[-1][i], rows[-1][i + 1]])
        colours.append((234, 233, 213))
    pos = np.array(tris)
    light = 0.89 + 0.12 * np.clip((pos[..., 1] - 1.78) / 0.17, 0, 1)
    cap = jf.facets(pos, np.array(colours)[:, None] * light[..., None], [0, 1.86, -0.025])
    cap.mat[:] = PLAIN
    return cap


def george(master, variant, dest):
    g = fp.Glb(dest)
    head = master.soup("part03")
    if variant == "BARRET-YOUNG":
        # Paint the fuller horseshoe into the same scalp, from temple to temple.
        cen = head.pos.mean(1)
        fringe = (
            (head.mat == PLAIN)
            & (cen[:, 2] < 0.065)
            & (cen[:, 1] > 1.57)
            & (cen[:, 1] < 1.78 - 0.52 * np.maximum(cen[:, 2], 0))
        )
        light = np.clip((head.pos[fringe, :, 1] - 1.57) / 0.22, 0, 1)
        head.col[fringe] = jf.linear(np.array([52, 34, 25]) + light[..., None] * [31, 23, 19])
    if variant == "BARRET-SAILOR":
        head = fp.Soup.join([head, sailor_hat()])
    move_to(head, master, g)
    mouth = BytesIO()
    master.image("mouth").save(mouth, "PNG")
    g.material("mouth", FACE_FLAG | 1, mouth.getvalue())
    g.set_soup("part03", head)
    g.save(dest)


def painted_mesh(triangles, colours, center):
    pos = np.asarray(triangles, float)
    rgb = np.broadcast_to(colours, pos.shape)
    mesh = jf.facets(pos, rgb, np.asarray(center))
    mesh.mat[:] = PLAIN
    return mesh


def rings(rows, colour, center, cap=True):
    triangles, paint = [], []
    count = len(rows[0])
    for low, high in itertools.pairwise(rows):
        for i in range(count):
            j = (i + 1) % count
            triangles.extend([[low[i], low[j], high[j]], [low[i], high[j], high[i]]])
    if cap:
        for row in (rows[0], rows[-1]):
            for i in range(1, count - 1):
                triangles.append([row[0], row[i], row[i + 1]])
    for tri in triangles:
        paint.append([colour(p) for p in tri])
    return painted_mesh(triangles, paint, center)


def round_row(cx, y, cz, rx, rz, count):
    a = np.arange(count) * 2 * np.pi / count
    return np.stack([cx + rx * np.sin(a), np.full(count, y), cz + rz * np.cos(a)], axis=1)


def face_tile(mesh, selected, uv, material):
    tile = mesh.take(selected)
    tile.uv = uv(tile.pos)
    tile.col[:] = 1
    tile.mat[:] = material
    return tile


def peterman_head():
    # At the bridge and the cheek each eye shares the exact skin triangles
    # that support it. The nose starts between the eyes, below the brow.
    shape = np.array(
        [
            (0, 1),
            (0.72, 0.84),
            (1, 0.27),
            (0.95, -0.64),
            (0.5, -1),
            (-0.5, -1),
            (-0.95, -0.64),
            (-1, 0.27),
            (-0.72, 0.84),
        ]
    )
    rows = []
    for y, rx, rz, cz in [
        (1.285, 0.078, 0.092, -0.27),
        (1.394, 0.132, 0.145, -0.264),
        (1.513, 0.162, 0.172, -0.257),
        (1.678, 0.159, 0.165, -0.266),
    ]:
        row = np.column_stack([rx * shape[:, 0], np.full(len(shape), y), cz + rz * shape[:, 1]])
        if y == 1.678:
            row[:, 1] -= np.maximum(0.65 - shape[:, 1], 0) * 0.10
        rows.append(row)
    skin = lambda p: np.array([233, 184, 152]) * (0.86 + 0.14 * np.clip((p[1] - 1.28) / 0.35, 0, 1))
    face = rings(rows, skin, [0, 1.50, -0.27], cap=False)
    # Preserve the jaw underside, where it overhangs the collar; the scalp joins the hairline.
    jaw = painted_mesh(
        [[rows[0][0], rows[0][i], rows[0][i + 1]] for i in range(1, len(shape) - 1)],
        np.array([179, 129, 106]),
        [0, 1.44, -0.27],
    )
    eyes, center = [], face.pos.mean(1)
    for sign in (-1, 1):
        take = (center[:, 1] > 1.52) & (center[:, 2] > -0.133) & (center[:, 0] * sign > 0)

        def eye_uv(pos, sign=sign):
            width = 0.159 * 0.72
            u = np.clip(1 - sign * pos[..., 0] / width, 0, 1)
            x = 2 + 27 * u + (32 if sign > 0 else 0)
            y = 30 - 28 * np.clip((pos[..., 1] - 1.513) / (1.678 - 1.513), 0, 1)
            return np.stack([x, y], axis=-1) / 32

        eyes.append(face_tile(face, take, eye_uv, "eye"))
    mouth = (center[:, 1] > 1.395) & (center[:, 1] < 1.513) & (center[:, 2] > -0.13)

    def mouth_uv(pos):
        x = np.clip(15.5 + 15 * pos[..., 0] / 0.109, 0, 31)
        y = 160 + 15 * np.clip((1.513 - pos[..., 1]) / 0.119, 0, 1)
        return np.stack([x, y], axis=-1) / 32

    lips = face_tile(face, mouth, mouth_uv, "mouth")
    tip = [0, 1.514, -0.022]
    left, right, brow, base = (
        [-0.040, 1.50, -0.094],
        [0.040, 1.50, -0.094],
        [0, 1.597, -0.10],
        [0, 1.486, -0.095],
    )
    nose = painted_mesh(
        [[brow, left, tip], [brow, tip, right], [left, base, tip], [tip, base, right]],
        [
            [skin(v) for v in tri]
            for tri in ([brow, left, tip], [brow, tip, right], [left, base, tip], [tip, base, right])
        ],
        [0, 1.53, -0.13],
    )
    hairline = rows[-1]
    roll = hairline.copy()
    roll[:, 0] *= 1.14
    roll[:, 1] += 0.058 + 0.035 * (shape[:, 1] + 0.4 * shape[:, 0])
    roll[:, 2] += 0.032 * shape[:, 1]
    top = roll.copy()
    top[:, 0] = 0.72 * roll[:, 0] - 0.025
    top[:, 1] = 1.808 + 0.027 * shape[:, 1] + 0.013 * shape[:, 0]
    top[:, 2] = -0.305 + 0.73 * (roll[:, 2] + 0.266)

    def silver(p):
        t = np.clip((p[1] - 1.54) * 3.7, 0, 1)
        return (1 - t) * np.array([89, 87, 86]) + t * np.array([217, 216, 205])

    hair = rings([hairline, roll, top], silver, [0, 1.65, -0.27], cap=False)
    crown = painted_mesh(
        [[top[0], top[i], top[i + 1]] for i in range(1, len(top) - 1)], [silver(top[0])], [0, 1.66, -0.27]
    )
    return fp.Soup.join([jaw, face, *eyes, lips, nose, hair, crown])


def tiger():
    body_rows = []
    for y, rx, rz in [
        (0.10, 0.29, 0.32),
        (0.35, 0.45, 0.47),
        (0.48, 0.50, 0.49),
        (0.54, 0.51, 0.50),
        (0.75, 0.52, 0.50),
        (0.82, 0.51, 0.49),
        (1.03, 0.37, 0.37),
        (1.11, 0.25, 0.23),
    ]:
        row = round_row(0, y, -0.10, rx, rz, 8)
        row[:, 1] += 0.035 * np.cos(np.arange(8) * np.pi / 4)
        body_rows.append(row)

    def fur(p):
        x, y, z = p
        if z > 0.25 and abs(x) < 0.36:
            return [228, 197, 143]
        height = y - 0.035 * (z + 0.10) / 0.5
        stripe = min(abs(height - 0.48), abs(height - 0.75)) < 0.025 and z < 0.23
        return np.array([61, 45, 36] if stripe else [219, 134, 53]) * (0.86 + 0.15 * np.clip(y, 0, 1))

    body = rings(body_rows, fur, [0, 0.66, -0.10])
    # Give each stripe its own edge. Blending through a shared ring can make
    # both stripes disappear in the maps' dimmed lighting.
    mid = body.pos.mean(1)
    height = mid[:, 1] - 0.035 * (mid[:, 2] + 0.10) / 0.5
    stripe = ((abs(height - 0.51) < 0.033) | (abs(height - 0.785) < 0.038)) & (mid[:, 2] < 0.25)
    body.col[stripe] = jf.linear([63, 40, 29])

    def patch(cx, cy, cz, rx, ry, rz, colour, count=6):
        return rings(
            [
                round_row(cx, cy - ry, cz, rx * 0.48, rz * 0.48, count),
                round_row(cx, cy, cz, rx, rz, count),
                round_row(cx, cy + ry, cz, rx * 0.48, rz * 0.48, count),
            ],
            colour,
            [cx, cy, cz],
        )

    def headcoat(p):
        x, y, z = p
        if y < 1.08 and z > 0.28:
            return [237, 205, 152]
        if abs(x) > 0.12 and z > 0.14 and y > 1.30:
            return [72, 47, 28]
        return [217, 131, 53]

    head = patch(0, 1.18, 0.26, 0.31, 0.204, 0.24, headcoat, 8)
    from peterman_ff7 import band

    for side in (-1, 1):
        mid = head.pos.mean(1)
        marked = (mid[:, 0] * side > 0.035) & (mid[:, 2] > 0.27)
        head, stripe = band(head, [-0.50 * side, 1, 0], 1.107, 1.134, marked)
        head.col[stripe] = jf.linear([54, 36, 30])
    parts = [body, head]
    # The nose and eyes read as upholstery buttons, warm glass with a light upper facet.
    muzzle = patch(0, 1.10, 0.48, 0.162, 0.076, 0.12, lambda p: [242, 212, 158], 6)
    nose = patch(0, 1.15, 0.568, 0.061, 0.029, 0.036, lambda p: [57, 35, 26], 4)
    parts.extend([muzzle, nose])
    for sign in (-1, 1):
        parts.append(
            patch(
                sign * 0.211,
                1.365,
                0.22,
                0.070,
                0.075,
                0.046,
                lambda p: [91, 56, 35] if p[2] > 0.225 else [203, 120, 46],
                6,
            )
        )
        eye = patch(
            sign * 0.127,
            1.223,
            0.452,
            0.043,
            0.040,
            0.025,
            lambda p: [246, 206, 135] if p[1] > 1.24 else [43, 30, 22],
            4,
        )
        parts.append(eye)
    return fp.Soup.join(parts)


def finish_peterman(dest):
    from PIL import Image

    g = fp.Glb(dest)
    with Image.open(FIELD / "faces" / "peterman.png") as sheet:
        for material, slot in (("eye", 0), ("mouth", 5)):
            buf = BytesIO()
            sheet.crop((slot * 32, 0, (slot + 1) * 32, 32)).save(buf, "PNG")
            g.material(material, FACE_FLAG | int(material == "mouth"), buf.getvalue())
    g.set_soup("part10", peterman_head())
    g.set_soup("part01", tiger())
    g.save(dest)


def finish_leo(dest):
    """Cut Leo's silver fringe into the skull so the old wedge-shaped tufts cannot flash through."""
    from peterman_ff7 import split

    g = fp.Glb(dest)
    if g.doc.get("extras", {}).get("fs7_leo_fringe"):
        return
    h = g.soup("part03")
    mean = h.srgb.mean(1)
    old_tufts = (h.mat == PLAIN) & (mean[:, 0] < 1.15 * mean[:, 2])
    skin = h.take((h.mat == PLAIN) & ~old_tufts)
    decals = h.take(h.mat != PLAIN)

    # Clip the hairline above the nape, behind the temples, then along the receding crown.
    def cut(mesh, normal, level):
        # Keep the diagonal in the original cheek triangles. Their textured
        # twins share it, and the rider's quad cutter ordinarily re-pairs faces.
        dist = mesh.pos @ normal - level
        below = (dist <= 1e-6).all(1)
        above = (dist >= -1e-6).all(1) & ~below
        lo, hi = [mesh.take(below)], [mesh.take(above)]
        for i in np.flatnonzero(~(below | above)):
            a, b = split(mesh.take([i]), normal, level)
            lo.append(a)
            hi.append(b)
        return fp.Soup.join(lo), fp.Soup.join(hi)

    back, front = cut(skin, [0, 0, 1], 0.085)
    nape, upper = cut(back, [0, 1, -0.30], 1.435)
    fringe, scalp = cut(upper, [0, 1, 0.28], 1.70)
    t = np.clip((fringe.pos[..., 1] - 1.41) / 0.35, 0, 1)
    fringe.col = jf.linear(np.array([102, 97, 93]) + t[..., None] * [85, 84, 77])
    g.set_soup("part03", fp.Soup.join([front, nape, scalp, fringe, decals]))
    g.doc.setdefault("extras", {})["fs7_leo_fringe"] = True
    g.save(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIELD)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=opts.out) as tmp:
        master = reduced_head(FIELD / "BALLET.glb", Path(tmp) / "head.glb")
        for c in COSTUMES:
            if c.subject != "george":
                continue
            for name in c.instances:
                source, dest = FIELD / f"{name}.glb", opts.out / f"{name}.glb"
                if not source.is_file():
                    continue
                if source != dest:
                    dest.write_bytes(source.read_bytes())
                george(master, c.key, dest)
    peterman = opts.out / "KETCY.glb"
    if peterman != FIELD / peterman.name:
        peterman.write_bytes((FIELD / peterman.name).read_bytes())
    finish_peterman(peterman)
    leo = opts.out / "VINCENT.glb"
    if leo != FIELD / leo.name:
        leo.write_bytes((FIELD / leo.name).read_bytes())
    finish_leo(leo)


if __name__ == "__main__":
    main()

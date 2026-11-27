"""Finish the kit-built supporting cast and the giant chickens on their installed field rigs.

Run after intake: uv run python mod/graphics/source/models/supporting_field_finish.py
Use --source and --output directories to reproduce a pass from saved input GLBs.
The train close-up borrows Sidra's native face bank from her regular map model.
"""

import argparse
from collections import defaultdict
import hashlib
import io
from pathlib import Path
import shutil

import numpy as np

from face_pass import FIELD, Glb, Soup
from fs7 import intake
from fs7.fieldmodel.cast import COSTUMES
from fs7.fieldmodel.scene import FACE_FLAG
from npc_native_faces import front_surface
from surface_finish import corner_normals


# Subjects built from the field kit's head primitives. The chin, eyes and hair
# are edited together so each feature stays seated on its own skull.
SKIN = {
    "mickey": (236, 182, 144),
    "sidra": (236, 182, 144),
    "babu": (186, 128, 88),
    "puddy": (236, 182, 144),
    "mrs-ross": (236, 182, 144),
    "maestro": (236, 182, 144),
    "davola": (240, 210, 190),
    "poppie": (236, 182, 144),
    "estelle": (236, 182, 144),
}


def rgb_to_linear(rgb):
    return intake.srgb_to_linear(np.clip(rgb, 0, 255) / 255)


def unit_colour(rgb):
    return rgb / np.maximum(np.linalg.norm(rgb, axis=-1, keepdims=True), 1e-12)


def hair_shell(head, plain, pigment, lips):
    """Retain the hairstyle's connected pieces, excluding the old sub-pixel brows and facial dots."""
    candidates = np.flatnonzero(plain & ~pigment & ~lips)
    at = defaultdict(list)
    for i in candidates:
        for corner in head.pos[i].round(5):
            at[tuple(corner)].append(i)
    keep = []
    remaining = set(candidates)
    while remaining:
        pending = [remaining.pop()]
        group = []
        while pending:
            i = pending.pop()
            group.append(i)
            for corner in head.pos[i].round(5):
                for j in at[tuple(corner)]:
                    if j in remaining:
                        remaining.remove(j)
                        pending.append(j)
        if np.ptp(head.pos[group].reshape(-1, 3), axis=0).max() > 0.14:
            keep.extend(group)
    return head.take(sorted(keep))


def painted_head(g, subject, train, donor):
    """A connected jaw, cheek and eye socket on the original head bone.

    Face polygons repeat the skin's edges exactly, like CLOUD.BCX. The eye and
    cheek now have the same ordering depth from every field camera angle.
    """
    part = "part06" if train else "part03"
    head = g.soup(part)
    plain = head.mat == "vertex colour"
    rgb = head.srgb.mean(1)
    pigment = plain & (
        np.linalg.norm(unit_colour(rgb) - unit_colour(np.array(SKIN[subject])), axis=1) < 0.016
    )
    skull = head.pos[pigment]
    lips = plain & (rgb[:, 0] > rgb[:, 1] * 1.8) & (rgb[:, 2] > rgb[:, 1] * 0.81)
    if len(skull) < 30 or lips.sum() != 2:
        raise ValueError(f"{subject}: could not identify the kit skull and lips")
    hair = hair_shell(head, plain, pigment, lips)
    if not len(hair):
        raise ValueError(f"{subject}: hairstyle missing")
    if train:
        eyes = head.pos[plain & (np.max(np.abs(rgb - (40, 30, 26)), axis=1) < 2)]
        for flag, mat in enumerate(("eye", "mouth")):
            png = io.BytesIO()
            donor.image(mat).save(png, "PNG")
            g.material(mat, FACE_FLAG | flag, png.getvalue())
        g.doc["nodes"][0]["extras"]["fs7"]["face_override"] = 12
    else:
        eyes = head.pos[head.mat == "eye"]
    cx, cy, _ = (eyes.reshape(-1, 3).min(0) + eyes.reshape(-1, 3).max(0)) * 0.5
    z = front_surface(skull, np.array([[cx - 0.06, cy], [cx + 0.06, cy]])).mean()
    if not np.isfinite(z):
        raise ValueError(f"{subject}: no skin behind the original eye")
    mouth_y = float(np.median(head.pos[lips, ..., 1]))
    neck_y = skull[..., 1].min()
    # The characters keep their own faces: jaw width, cheek width, nose, and chin
    # height are independent. Mickey's small jaw and Babu's moustache survive
    # side-by-side with Puddy's boxy brow, Poppie's jowls and Estelle's bouffant.
    cheek, jaw, nose, chin = {
        "mickey": (0.171, 0.115, 0.050, 0.219),
        "sidra": (0.177, 0.112, 0.046, 0.224),
        "babu": (0.184, 0.140, 0.053, 0.220),
        "puddy": (0.191, 0.151, 0.056, 0.228),
        "mrs-ross": (0.172, 0.125, 0.044, 0.220),
        "maestro": (0.178, 0.129, 0.060, 0.214),
        "davola": (0.165, 0.105, 0.061, 0.235),
        "estelle": (0.186, 0.125, 0.046, 0.216),
        "poppie": (0.190, 0.152, 0.052, 0.226),
    }[subject]
    cy_mouth = max(mouth_y, cy - chin + 0.044)
    # Four eye vertices and their matching face vertices lie on each orbital
    # band. A forward centre ridge makes the nose visible in profile without
    # placing a separate mesh against the skin.
    outline = np.array(
        [
            [-0.84, -0.025],
            [-0.20, 0.001],
            [0.0, 0.009],
            [0.20, 0.001],
            [0.84, -0.025],
            [1.0, -0.120],
            [0.73, -0.265],
            [0.0, -0.315],
            [-0.73, -0.265],
            [-1.0, -0.120],
        ]
    )
    bands = [
        (neck_y, 0.071, -0.078),
        (cy - chin, jaw * 0.84, -0.044),
        (cy_mouth - 0.012, jaw, -0.006),
        (cy_mouth + 0.013, jaw * 1.04, -0.001),
        (cy - 0.061, cheek * 0.96, -0.001),
        (cy - 0.043, cheek, 0.001),
        (cy + 0.045, cheek, 0.0),
        (cy + 0.104, cheek * 0.95, -0.012),
        (cy + 0.172, cheek * 0.70, -0.057),
    ]
    rings = []
    for row, (y, rx, depth) in enumerate(bands):
        ring = np.column_stack(
            [cx + rx * outline[:, 0], np.full(len(outline), y), z + outline[:, 1] + depth]
        )
        if row == 0:
            # The neck rises from the old joint, not out of the front of the shirt.
            neck = skull.reshape(-1, 3)
            neck = neck[neck[:, 1] < neck_y + 0.068]
            ring[:, 2] = neck[:, 2].mean() + (outline[:, 1] + 0.153) * 0.44
        if row == 4:
            ring[2, 2] += nose
            ring[2, 1] -= 0.010
        if row == 5:
            ring[2, 2] += nose * 0.62
        if row in (2, 3):
            ring[[1, 3], 0] = cx + rx * np.array([-0.44, 0.44])
        if row == 8:
            ring[5:, 1] -= 0.060
            ring[:, 2] -= 0.025
        rings.append(ring)
    neck = rings[0].copy()
    neck[:, 1] = cy - chin - 0.015
    # The underside of the chin meets a narrower neck behind the jaw.
    rings.insert(1, neck)

    pos, tags, tex, texuv, materials = [], [], [], [], []
    for row in range(len(rings) - 1):
        low, high = rings[row : row + 2]
        for j in range(4):
            k = j + 1
            quad = np.array([low[j], low[k], high[k], high[j]])
            ix = [[0, 1, 2], [0, 2, 3]]
            if subject == "babu" and row == 4:
                base, top = np.array([low[j], low[k]]), np.array([high[j], high[k]])
                for start, end, is_hair in ((0.0, 0.13, False), (0.13, 0.34, True), (0.34, 1.0, False)):
                    bottom = base + (top - base) * start
                    upper = base + (top - base) * end
                    band = np.array([*bottom, upper[1], upper[0]])
                    pos.extend(band[ix])
                    tags.extend([("moustache" if is_hair and j in (1, 2) else row - 1, j)] * 2)
            else:
                pos.extend(quad[ix])
                tags.extend([(row - 1, j)] * 2)
            if row == 6 and j in (0, 3):
                mat = "eye"
                a, b, c, d = g.image(mat).convert("RGBA").getbbox()
                # Sample transparent margins while keeping every coordinate in
                # its own 32-pixel FIELD.TDB tile, including at the blink boundary.
                u0, v0, u1, v1 = max(a - 1, 0), max(b - 1, 0), min(c, 31), min(d, 31)
                if j == 3:
                    u0, u1 = u1 + 32, u0 + 32
            elif row == 3 and j in (1, 2) and "mouth" in {m["name"] for m in g.doc["materials"]}:
                mat = "mouth"
                a, b, c, d = g.image(mat).convert("RGBA").getbbox()
                mid = (a + c) * 0.5
                u0, u1 = (a - 1, mid) if j == 1 else (mid, c + 1)
                v0, v1 = b - 1, d + 1
                u0, u1, v0, v1 = np.clip([u0, u1, v0, v1], 0, 31)
                v0, v1 = v0 + 160, v1 + 160
            else:
                continue
            tex.extend(quad[ix])
            texuv.extend(np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])[ix] / 32)
            materials.extend([mat, mat])
    # The lip and eye rows only articulate the front of the face. Behind the
    # jaw and forehead three broad bands carry the silhouette into the hair,
    # instead of repeating all those fine rows on the back of the skull.
    for lo, hi in ((0, 2), (2, 6), (6, len(rings) - 1)):
        for front, side, flip in ((4, 5, False), (0, 9, True)):
            strip = [[rings[i][front], rings[lo][side], rings[i + 1][front]] for i in range(lo, hi)]
            strip.append([rings[hi][front], rings[lo][side], rings[hi][side]])
            pos.extend(np.asarray(strip)[:, [0, 2, 1]] if flip else strip)
            tags.extend([(-1, -1)] * len(strip))
        for j in range(5, 9):
            quad = np.array([rings[lo][j], rings[lo][j + 1], rings[hi][j + 1], rings[hi][j]])
            pos.extend(quad[[[0, 1, 2], [0, 2, 3]]])
            tags.extend([(-1, -1)] * 2)
    # Cap chin/neck and crown without an interior sheet at the joint.
    for ring, rev in ((rings[0], False), (rings[-1], True)):
        mid = ring.mean(0)
        for j in range(len(ring)):
            a, b = ring[j], ring[(j + 1) % len(ring)]
            pos.append([mid, a, b] if rev else [mid, b, a])
            tags.append((-1, -1))
    p = np.array(pos)
    n = corner_normals(p.reshape(-1, 3), crease=63).reshape(p.shape)
    tone = np.asarray(SKIN[subject], float)
    vertical = np.clip((p[..., 1] - cy + 0.2) / 0.34, 0, 1)
    front = np.clip((p[..., 2] - z + 0.10) / 0.13, 0, 1)
    side = (p[..., 0] - cx) / cheek
    pigment = (0.87 + 0.10 * vertical + 0.055 * front - 0.025 * side)[..., None] * tone
    pigment[..., 2] += (1 - vertical) * 5
    # A soft crease is part of the skin, beneath the animated mouth. It changes
    # expression with the real FIELD.TDB image in maps that enable speech.
    for i, (row, j) in enumerate(tags):
        if row == 2 and j in (1, 2):
            # Darken just the lower edge of the lip, avoiding a rectangle of lipstick.
            weight = np.maximum(0, 1 - abs(p[i, :, 1] - (cy_mouth - 0.012)) / 0.025)
            pigment[i] *= 1 - weight[:, None] * np.array([0.08, 0.22, 0.19])
        if row == "moustache":
            pigment[i] = [70.0, 46.0, 31.0]
    skin = Soup(
        p,
        n,
        rgb_to_linear(pigment),
        np.zeros(p.shape[:2] + (2,)),
        np.full(len(p), "vertex colour", object),
    )
    eye_pos = np.array(tex)
    # Identical coordinate and colour ordering to FF7's original eye/skin twins.
    lookup = {tuple(pt): normal for tri, col in zip(p, n) for pt, normal in zip(tri, col)}
    normals = np.array([[lookup[tuple(pt)] for pt in tri] for tri in eye_pos])
    native = Soup(
        eye_pos, normals, np.ones(eye_pos.shape), np.asarray(texuv), np.array(materials, object)
    )
    crown = hair.pos[..., 1] - cy
    sheen = np.clip(0.38 + crown * 1.8 - (hair.pos[..., 0] - cx) * 0.8, 0, 0.9)
    hair.col = rgb_to_linear(hair.srgb + sheen[..., None] * [14, 12, 10])
    g.set_soup(part, Soup.join([skin, hair, native]))


def replace_values(g, index, values):
    """Replace a tightly packed accessor while preserving the original primitive and its seams."""
    accessor = g.doc["accessors"][index]
    view = g.doc["bufferViews"][accessor["bufferView"]]
    if "byteStride" in view:
        raise ValueError("Expected tightly packed field intake data")
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    data = values.astype(g._acc(index).dtype).tobytes()
    g.bin[start : start + len(data)] = data
    if "min" in accessor:
        accessor["min"] = values.min(0).tolist()
        accessor["max"] = values.max(0).tolist()


def mail_carrier(g):
    """The reduced field meshes have patches of Newman's curl shell facing inward."""
    for m in g.doc["meshes"]:
        for prim in m["primitives"]:
            if g.doc["materials"][prim["material"]]["name"] != "vertex colour":
                continue
            attrs = prim["attributes"]
            rgb = 255 * intake.linear_to_srgb(g._acc(attrs["COLOR_0"])[:, :3])
            if m["name"] == "part03":
                idx = g._acc(prim["indices"]).reshape(-1, 3).copy()
                pos = g._acc(attrs["POSITION"])[idx]
                nrm = g._acc(attrs["NORMAL"])[idx].mean(1)
                n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
                cosine = (n * nrm).sum(1) / np.maximum(
                    np.linalg.norm(n, axis=1) * np.linalg.norm(nrm, axis=1), 1e-12
                )
                hair = (
                    np.linalg.norm(
                        unit_colour(rgb[idx].mean(1)) - unit_colour(np.array([60, 35, 23])), axis=1
                    )
                    < 0.065
                )
                invert = (cosine < -0.7) & hair
                if invert.any():
                    idx[invert] = idx[invert][:, [0, 2, 1]]
                    replace_values(g, prim["indices"], idx.reshape(-1, 1))
            if m["name"] != "part03":
                # Blue-grey peak light separates the coat from the trousers and
                # preserves the shaded folds already painted along the hem.
                cloth = (rgb[:, 2] > rgb[:, 0] * 1.28) & (rgb[:, 1] < rgb[:, 0] * 1.17)
                if cloth.any():
                    col = g._acc(attrs["COLOR_0"]).copy()
                    pos = g._acc(attrs["POSITION"])[cloth]
                    peak = np.clip((pos[:, 1] - 0.3) * 0.58 - pos[:, 0] * 0.12, 0, 0.75)
                    rgb[cloth] += peak[:, None] * [4.0, 8.0, 13.0]
                    col[:, :3] = rgb_to_linear(rgb)
                    replace_values(g, attrs["COLOR_0"], col)


def plumage(g, mascot):
    """Paint feather edges and the crest and open up the black eye on the round mascot's head."""
    head = "part09" if mascot else "part05"
    for mesh in g.doc["meshes"]:
        for prim in mesh["primitives"]:
            at = prim["attributes"]
            color = g._acc(at["COLOR_0"]).copy()
            rgb = intake.linear_to_srgb(color[:, :3]) * 255
            p = g._acc(at["POSITION"]).copy()
            feather = (np.ptp(rgb, axis=1) < 30) & (rgb[:, 0] > 135)
            red = (rgb[:, 0] > rgb[:, 1] * 3) & (rgb[:, 1] < 85)
            if feather.any():
                layer = p[feather]
                height = (layer[:, 1] - layer[:, 1].min()) / max(np.ptp(layer[:, 1]), 0.08)
                # Cream at the top of the wing and a cool blue-white underside.
                rgb[feather] += (height - 0.46)[:, None] * [13.0, 8.0, -2.0] + [0.0, 1.0, 6.0]
            if red.any():
                points = p[red]
                height = (points[:, 1] - points[:, 1].min()) / max(np.ptp(points[:, 1]), 0.05)
                rgb[red] += height[:, None] * [20.0, 12.0, 9.0]
            if mesh["name"] == head:
                # The old dark diamonds were so thin that their frontal width was
                # less than a field pixel. Move them to the surface of each cheek.
                dark = rgb.max(1) < 55
                for side in (-1, 1):
                    eye = dark & (p[:, 0] * side > 0)
                    if not eye.any():
                        continue
                    center = (p[eye].max(0) + p[eye].min(0)) * 0.5
                    p[eye] = center + (p[eye] - center) * (
                        [2.2, 0.73, 1.22] if mascot else [1.25, 1.75, 1.75]
                    )
                    p[eye] += [side * (-0.012 if mascot else 0.004), 0.0, 0.001 if mascot else 0.003]
                # Widen the comb across its edge-on axis, keeping both wattles
                # and the animal's skull width on their own landmarks.
                crest = (
                    red
                    & (abs(p[:, 0]) < (0.032 if mascot else 0.022))
                    & (p[:, 1] > p[:, 1].max() - 0.29)
                )
                p[crest, 0] *= 1.4
                replace_values(g, at["POSITION"], p)
            color[:, :3] = rgb_to_linear(rgb)
            replace_values(g, at["COLOR_0"], color)


def finish(src, out, subject, donor):
    g = Glb(src)
    if "fs7_supporting_field_finish" in g.doc.get("extras", {}):
        if src != out:
            shutil.copyfile(src, out)
        return
    if subject == "newman":
        mail_carrier(g)
    elif subject == "chicken":
        plumage(g, len(g.doc["meshes"]) == 7)
    else:
        painted_head(g, subject, src.stem == "ROOTMAP-01", donor)
    g.doc.setdefault("extras", {})["fs7_supporting_field_finish"] = {"source_sha256": g.sha}
    g.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FIELD)
    parser.add_argument("--output", type=Path, default=FIELD)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    donor = Glb(args.source / "MD1STIN-05.glb")
    done = {}
    for costume in COSTUMES:
        if costume.subject not in {*SKIN, "newman", "chicken"}:
            continue
        for name in costume.instances:
            src = args.source / (name + ".glb")
            if not src.is_file():
                continue
            dst = args.output / src.name
            key = (costume.key, hashlib.sha256(src.read_bytes()).digest())
            if key in done:
                if dst != done[key]:
                    shutil.copyfile(done[key], dst)
            else:
                finish(src, dst, costume.subject, donor)
                done[key] = dst


if __name__ == "__main__":
    main()

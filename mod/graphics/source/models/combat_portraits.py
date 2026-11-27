"""Fit the seven sculpted story opponents' hair and native face panels to their skulls.

Use the original intake GLB at b5fe72cc:mod/models/battle/NAME/NAME.glb as
the source argument. Keep its NAME.glb filename. The fitting frame is the
artist's standing pose, and each result stays on the original head bone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import math

import numpy as np
from PIL import Image, ImageDraw

import battle_face_pass as bp
import face_pass as fp
import face_sheets as fs
import jerry_ff7 as jf
from fs7 import intake, modelkit
from fs7.preview.gltfmodel import load_rig


@dataclass(frozen=True)
class Portrait:
    name: str
    hair: tuple
    iris: tuple
    # Hairline height at the forehead, temple and nape, then height of crown.
    heights: tuple
    sweep: float
    eye: tuple  # lid rise, lid tilt, brow tilt, mouth curve
    bald: bool = False
    glasses: bool = False


CAST = {
    "ENEMY048": Portrait(
        "Bob", (45, 37, 35), (77, 47, 31), (0.236, 0.137, 0.073, 0.308), -0.011, (4.2, -1.0, 3.0, 0.0)
    ),
    "ENEMY128": Portrait(
        "Cedric",
        (139, 118, 93),
        (85, 66, 45),
        (0.266, 0.142, 0.071, 0.322),
        0.010,
        (4.3, 0.0, -0.8, 0.6),
        glasses=True,
    ),
    "ENEMY296": Portrait(
        "Mulva", (123, 69, 47), (96, 66, 46), (0.215, 0.105, 0.039, 0.318), 0.022, (6.1, 1.0, -0.3, 1.7)
    ),
    "ENEMY068": Portrait(
        "Mr. Pitt",
        (177, 178, 186),
        (82, 112, 132),
        (0.255, 0.138, 0.071, 0.309),
        -0.008,
        (4.4, -0.6, 1.6, -1.0),
        bald=True,
    ),
    "ENEMY111": Portrait(
        "Lloyd", (63, 43, 31), (98, 66, 47), (0.213, 0.130, 0.072, 0.333), -0.018, (4.5, 0.8, 0.8, 1.9)
    ),
    "ENEMY164": Portrait(
        "Kruger",
        (166, 146, 105),
        (100, 80, 54),
        (0.248, 0.131, 0.078, 0.283),
        0.0,
        (4.6, -0.3, -1.8, 0.9),
        bald=True,
    ),
    "ENEMY305": Portrait(
        "Whatley", (143, 77, 51), (74, 102, 78), (0.221, 0.140, 0.079, 0.311), 0.013, (5.0, 1.0, -0.5, 2.1)
    ),
}
PLAIN = "ff7_color"


def clipped_scalp(skin, spec):
    """Cut the skull at one continuous hairline. Retain the original cheeks, ears and neck."""
    front, temple, nape, top = spec.heights

    def distance(p):
        x, y, z = p.T
        angle = np.arctan2(x, z + 0.010)
        line = np.interp(
            abs(angle),
            [0, 0.52, 1.15, 1.59, 2.5, np.pi],
            [front, front + 0.005, front - 0.026, temple, nape, nape],
        )
        return y - line - spec.sweep * np.sin(2 * angle)

    pts, colours, rim = [], [], []
    for p, c in zip(skin.pos, skin.col):
        d = distance(p)
        poly = []
        for i, a in enumerate(p):
            j = (i + 1) % 3
            if d[i] <= 0:
                poly.append((a, c[i], False))
            if (d[i] <= 0) != (d[j] <= 0):
                f = d[i] / (d[i] - d[j])
                poly.append((np.round(a + f * (p[j] - a), 9), c[i] + f * (c[j] - c[i]), True))
        for a, b in zip(poly, poly[1:] + poly[:1]):
            if a[2] and b[2]:
                rim.append((b[0], a[0]))  # cap traverses the skin edge the other way
        for j in range(1, len(poly) - 1):
            tri = [poly[k] for k in (0, j, j + 1)]
            pts.append([v[0] for v in tri])
            colours.append([v[1] for v in tri])
    return plain(pts, colours), rim


def plain(pts, colours):
    pos = np.asarray(pts)
    s = fp.Soup(
        pos,
        np.zeros_like(pos),
        np.asarray(colours),
        np.zeros(pos.shape[:2] + (2,)),
        np.full(len(pos), PLAIN, object),
    )
    s.nrm = np.repeat(s.normal[:, None], 3, axis=1)
    return s


def outer_radius(point, origin, triangles):
    """Intersect a ray from inside the skull with the artist's original locks."""
    direction = point - origin
    a, b, c = triangles.transpose(1, 0, 2)
    e, f = b - a, c - a
    h = np.cross(direction, f)
    det = np.einsum("ij,ij->i", e, h)
    inv = np.divide(1, det, out=np.zeros_like(det), where=abs(det) > 1e-12)
    v = origin - a
    u = np.einsum("ij,ij->i", v, h) * inv
    q = np.cross(v, e)
    w = (q @ direction) * inv
    hit = np.einsum("ij,ij->i", f, q) * inv
    valid = (u >= 0) & (w >= 0) & (u + w <= 1) & (hit > 0)
    return max(1.0, hit[valid].max(initial=0))


def crown(rim, spec, skin, original):
    top = spec.heights[-1]
    centre = np.array([0.0, 0.164, -0.012])
    peak = np.array([spec.sweep * 0.6, top, -0.022])

    def at(p, t):
        if t == 0:
            return p
        angle = math.atan2(p[0], p[2] - centre[2])
        r = math.hypot(p[0], p[2] - centre[2])
        # The forehead recedes toward the temples. The crown keeps its breadth above them.
        wide = 0.112 + 0.013 * (1 - math.cos(angle)) / 2
        radius = math.cos(t * math.pi / 2) * (r + (wide - r) * math.sin(t * math.pi))
        dy = top - p[1]
        point = np.array(
            [
                radius * math.sin(angle) + t * peak[0],
                p[1] + dy * math.sin(t * math.pi / 2),
                centre[2] + radius * math.cos(angle) + t * (peak[2] - centre[2]),
            ]
        )

        if spec.name == "Mulva":
            # Her bob hangs past the jaw at the sides and nape. The first ring
            # forms the underside of the hem before the outer locks rise.
            fall = min(1.0, max(0.0, (0.86 - math.cos(angle)) / 0.60))
            if t == 0.24:
                point[1] = point[1] * (1 - fall) - 0.068 * fall
                point[0] *= 1 + 0.28 * fall
                point[2] = centre[2] + (point[2] - centre[2]) * (1 + 0.28 * fall)
        radius = outer_radius(point, centre, original)
        return centre + (point - centre) * radius

    pts, bases, scalp = [], [], []
    levels = (0.0, 0.24, 0.60, 1.0) if spec.name in ("Mulva", "Lloyd") else (0.0, 0.24, 0.53, 0.78, 1.0)
    for a, b in rim:
        for lo, hi in zip(levels, levels[1:]):
            c, d = at(b, hi), at(a, hi)
            tris = [(at(a, lo), at(b, lo), peak)] if hi == 1 else [(at(a, lo), at(b, lo), c), (at(a, lo), c, d)]
            for tri in tris:
                p = np.mean(tri, axis=0)
                angle = math.atan2(p[0], p[2] - centre[2])
                bald = spec.bald and (hi > 0.53 or math.cos(angle) > 0.57)
                # Combed locks change tone gently in the light, radiating from the side part.
                tone = 1 + 0.08 * math.cos(5 * angle + lo * 1.4) if not bald else 1
                pts.append(tri)
                scalp.append(bald)
                bases.append(np.asarray(spec.hair) * tone)
    pos = np.array(pts)
    col = jf.linear(modelkit.shade(pos, np.array(bases), ambient=0.60))
    # The balding crown continues the same painted skin as the temples.
    if any(scalp):
        vertices = skin.pos.reshape(-1, 3)
        nearest = np.linalg.norm(pos[scalp, :, None] - vertices, axis=-1).argmin(-1)
        col[scalp] = skin.col.reshape(-1, 3)[nearest]
    return plain(pos, col)


def atlas(spec, size, bounds):
    """One native palette row for both eyes and the mouth, with transparent skin between them."""
    width, height = size
    w = min(128, width)
    left, bottom, right, top = bounds

    def xy(x, y):
        return ((x - left) / (right - left) * (w - 1), (top - y) / (top - bottom) * (height - 1))

    sheet = Image.new("RGBA", (w * 4, height * 4))
    up, tilt, brow, curve = spec.eye
    look = fs.Look(
        0,
        fs.Eye(
            spec.iris,
            half_width=9.2,
            up=up,
            down=3.6,
            tilt=tilt,
            iris_r=3.6,
            pupil_r=1.6,
            lash_w=1.6,
            lower=(115, 75, 62),
            flick=1.8 if spec.name == "Mulva" else 0,
        ),
        fs.Brow(tuple(int(v * 0.75) for v in spec.hair), outer=(4, 11 - brow), inner=(26, 10 + brow)),
        fs.Mouth(
            (89, 46, 41),
            width=10.2,
            curve=curve,
            skew=1.1,
            weight=1.8,
            lower_lip=(177, 103, 94) if spec.name == "Mulva" else None,
        ),
    )

    def paste(pic, rect):
        x0, y0 = xy(rect[0], rect[3])
        x1, y1 = xy(rect[2], rect[1])
        box = tuple(round(v * 4) for v in (x0, y0, x1, y1))
        sheet.alpha_composite(pic.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS), box[:2])

    eye = fs.eye_frame(look).crop((2, 4, 29, 30))
    paste(eye, (-0.085, 0.125, -0.008, 0.204))
    paste(eye.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (0.008, 0.125, 0.085, 0.204))
    paste(fs.mouth_frame(look).crop((2, 3, 30, 14)), (-0.036, 0.048, 0.036, 0.081))
    if spec.glasses:
        pen = ImageDraw.Draw(sheet)

        def coords(a, b, c, d):
            return tuple(round(4 * v) for v in (*xy(a, d), *xy(c, b)))

        for side in (-1, 1):
            cx = side * 0.046
            pen.ellipse(coords(cx - 0.039, 0.128, cx + 0.039, 0.183), outline=(100, 65, 40), width=4)
        pen.line(coords(-0.009, 0.159, 0.009, 0.159), fill=(100, 65, 40), width=4)
        for side in (-1, 1):
            pen.line(
                [tuple(v * 4 for v in xy(side * x, y)) for x, y in ((0.084, 0.158), (0.112, 0.163))],
                fill=(100, 65, 40),
                width=4,
            )
    out = Image.new("RGBA", size)
    out.paste(sheet.resize((w, height), Image.Resampling.LANCZOS), (0, 0))
    return out, w


def face_panels(head, spec, material, size, bank):
    """Give each inked facet exactly its skin backing's native corners and depth."""
    p = head.pos
    x, y, z = p.transpose(2, 0, 1)
    front = (head.normal[:, 2] > 0.1) & (z.mean(1) > 0.015)
    eyes = (y.max(1) > 0.125) & (y.min(1) < 0.204) & (abs(x.mean(1)) < 0.112)
    mouth = (y.max(1) > 0.048) & (y.min(1) < 0.081) & (x.max(1) > -0.036) & (x.min(1) < 0.036)
    face = head.take(front & (eyes | mouth))
    lo = np.minimum(face.pos.min((0, 1))[:2], [-0.09, 0.045])
    hi = np.maximum(face.pos.max((0, 1))[:2], [0.09, 0.207])
    art, width = atlas(spec, size, (*lo, *hi))
    uv = (face.pos[..., :2] - lo) / (hi - lo)
    uv[..., 1] = 1 - uv[..., 1]
    face.uv = uv * [width - 1, size[1] - 1] / size + bank
    face.mat[:] = material
    face.col[:] = 1
    return face, art


def light_costume(g, rig, head_node):
    """Restore shape in the flat colour floors of the sculpted suits and dresses.

    The kit's recolour clamps many differently oriented faces to the same
    shadow colour. Retain the lit folds and skin tones and place a soft key
    on those flat regions in the character's standing frame.
    """
    matrices = rig.node_matrices(None)[0]
    light = modelkit.LIGHT / np.linalg.norm(modelkit.LIGHT)
    for node in g.doc["nodes"]:
        name = node.get("name", "")
        if "mesh" not in node or not name.startswith("bone") or name == head_node:
            continue
        axes = matrices[rig.bone_node[int(name[4:6])], :3, :3]
        for primitive in g.doc["meshes"][node["mesh"]]["primitives"]:
            attrs = primitive["attributes"]
            if "COLOR_0" not in attrs or "TEXCOORD_0" in attrs:
                continue
            old = g._acc(attrs["COLOR_0"]).astype(float)
            rgb = intake.linear_to_srgb(old[:, :3]) * 255
            idx = g._acc(primitive["indices"]).reshape(-1, 3)
            flat = np.rint(rgb[idx]).astype(int)
            flat = flat[(flat == flat[:, :1]).all((1, 2)), 0]
            tones, count = np.unique(flat, axis=0, return_counts=True)
            plateaus = tones[count >= 6]
            if not len(plateaus):
                continue
            pos = g._acc(attrs["POSITION"]).astype(float) @ axes.T
            normals = intake.smooth_normals(pos[idx], crease=180)
            # Keep the same scalar for a shared vertex, including colour seams.
            intensity = np.zeros(len(rgb))
            intensity[idx.ravel()] = (normals @ light).ravel()
            influence = np.zeros(len(rgb))
            for tone in plateaus:
                distance = np.max(np.abs(rgb - tone), axis=1)
                influence = np.maximum(influence, np.clip(1 - distance / max(5, tone.mean() * 0.20), 0, 1))
            gain = 1 + influence * (0.08 + 0.27 * intensity)
            old[:, :3] = jf.linear(np.clip(rgb * gain[:, None], 0, 255))
            attrs["COLOR_0"] = g._new(old, "VEC" + str(old.shape[1]), 5126)


def build(src, dst):
    g = fp.Glb(src)
    spec = CAST[src.stem]
    nodes = [
        n
        for n in g.doc["nodes"]
        if "mesh" in n
        and any("TEXCOORD_0" in p["attributes"] for p in g.doc["meshes"][n["mesh"]]["primitives"])
    ]
    (node,) = nodes
    name = node["name"]
    rig = load_rig(src, "battle")
    axes = rig.node_matrices(None)[0, rig.bone_node[int(name[4:6])], :3, :3]
    s = jf.read(g, name, axes)
    tex = s.take(s.mat != PLAIN)
    material = "ff7_tex_pal0"
    old = g.image(material)
    c = s.srgb.mean(1)
    hue = c / np.maximum(c[:, :1], 1)
    skin = s.take((s.mat == PLAIN) & (np.abs(hue - [1, 0.774, 0.612]).max(1) < 0.045))
    if not 70 <= len(skin) <= 130:
        raise ValueError(f"{src.stem}: unexpected skull ({len(skin)} triangles)")
    lower, rim = clipped_scalp(skin, spec)
    # Original hair is the only non-skin shape that reaches behind the ears.
    hair = s.take((s.mat == PLAIN) & (np.abs(hue - [1, 0.774, 0.612]).max(1) >= 0.045))
    cap = crown(rim, spec, skin, hair.pos)
    bank = np.floor(tex.uv.min((0, 1)))
    face, art = face_panels(lower, spec, material, old.size, bank)
    head = fp.Soup.join([lower, face, cap])
    g.set_soup(name, head, axes, plain=(PLAIN,))
    g.material(material, None, bp.indexed(art, 16))
    light_costume(g, rig, name)
    g.save(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.source, args.dest)

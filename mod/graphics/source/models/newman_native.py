"""Newman's shared sculpt for the field, flashback, duel and postal bosses.

Pass --field-source with the pre-T376 field directory (see docs/MODELS.md).
Field placement is registered to the T207 heads in their own map rest poses.
The battle and boss heads use the same geometry with each slot's own TIM.
"""
import argparse
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import battle_face_pass as bp
import face_pass as fp
import face_sheets as fs
import george_ff7 as george
import jerry_ff7 as jf
from fs7.fieldmodel.scene import FACE_FLAG
from jerry_field_family import eye_frame
from fs7.modelkit import Kit

ROOT = jf.ROOT
FIELD = ROOT / 'mod/models/field'
BATTLE = ROOT / 'mod/models/battle'
INVENTORY = Path(__file__).with_name('newman_finish.json')
LOOK = fs.LOOKS['newman']
TEX = 'ff7_tex_pal0'


def curls(field=False):
    """A scalloped hairline and staggered curl ridges on one closed scalp."""
    rows, crown = george._rings()
    tris, cols = [], []
    rings = []
    for j, row in enumerate(rows):
        ring = []
        for i, point in enumerate(row):
            d = point - george.DOME_C
            d /= np.linalg.norm(d)
            crest = (1 + np.cos(i * np.pi + j * 2.0)) / 2
            p = point + d * ((.010 + .018 * crest) if j else 0)
            tone = (0.55 + .28 * j / 3 + .31 * crest) * (.93 + .07 * d[0])
            ring.append((p, np.array([76, 46, 31]) * tone))
        rings.append(ring)
    for j, row in enumerate(rings):
        for i, a in enumerate(row):
            k = (i + 1) % len(row)
            if j + 1 < len(rings):
                c, d = rings[j + 1][k], rings[j + 1][i]
                quad = (a, row[k], c, d)
                center = np.mean([v for v, colour in quad], axis=0)
                outward = center - george.DOME_C
                curl = (center + outward / np.linalg.norm(outward) * (.012 if j < 2 else .007),
                        np.array([92, 56, 37]) * (1 + .10 * np.sin(i*2+j)))
                if field and (j != 1 or i % 3):
                    faces = [(a, row[k], c), (a, c, d)]
                else:
                    faces = [(quad[n], quad[(n+1) % 4], curl) for n in range(4)]
            else:
                faces = [(a, row[k], (crown + [0, .014, 0], (82, 52, 36)))]
            for tri in faces:
                tris.append([p for p, colour in tri])
                cols.append([colour for p, colour in tri])
    return jf.facets(tris, cols, george.DOME_C)


def sculpt(cid, field=False):
    skin, eyes, mouth, base, _ = jf.cid_face(cid, jaw=-.27, nose=(.012, .006))
    tone = [1.22, 1.24, 1.24]
    skin.col = jf.linear(skin.srgb * tone)
    rims = george.glasses()
    # Flatten the lower rims into Newman's broad, brass aviators.
    rims.pos[..., 1] = .09 + (rims.pos[..., 1] - .09) * .83
    head = fp.Soup.join([skin, jf.forehead(base * tone), jf.sideburns((53, 33, 22)),
                         curls(field), rims, eyes, mouth])
    # Carry the lower cheek out to a soft jowl and roll the chin underneath the mouth.
    x, y, z = np.moveaxis(head.pos.copy(), -1, 0)
    cheek = np.clip(1 - abs(y-.025)/.085, 0, 1) * np.clip(z/.08, 0, 1)
    head.pos[..., 0] += .013 * np.sign(x) * cheek * np.clip(abs(x)/.06, 0, 1)
    head.pos[..., 1] -= .013 * cheek
    head.pos[..., 2] += .013 * np.clip((.026-y)/.065, 0, 1) * np.clip(z/.065, 0, 1)
    head.pos *= [1.22, .95, 1.08]
    head.nrm /= [1.22, .95, 1.08]
    head.nrm /= np.maximum(np.linalg.norm(head.nrm, axis=2, keepdims=True), 1e-9)
    eye = head.mat == 'ff7_tex_pal0'
    lip = head.mat == 'ff7_tex_pal1'
    # Map Cid's 64px cells to a single tile each; the field artist draws nose-right.
    head.uv[eye] *= [3, 1]
    head.uv[eye, :, 0] = 63/64 - head.uv[eye, :, 0]
    head.uv[lip] = head.uv[lip] * [3, 1] - [1, 0]
    head.mat[eye], head.mat[lip] = 'eye', 'mouth'
    return head


def battle_head(head, size, bank=(0, 0), colours=16, cheerful=False):
    head = head.take(slice(None))
    head.uv = head.uv.copy()
    head.mat = head.mat.copy()
    eyes, mouth = head.mat == 'eye', head.mat == 'mouth'
    canvas = fs.Canvas((64, 64), (2, 2), (0, -LOOK.shift[1]))
    eye = fs.eye_frame(LOOK, canvas=canvas, openness=1.2 if cheerful else 1)
    lips = fs.mouth_frame(LOOK, open_=cheerful, canvas=fs.Canvas((64, 64), (2, 2)), bold=.8)
    atlas = Image.new('RGBA', size)
    atlas.paste(bp._stored(eye), (0, 0))
    atlas.paste(bp._stored(lips), (64, 0))
    head.uv[eyes] = head.uv[eyes] * 64 / size + bank
    head.uv[mouth] = (head.uv[mouth] * 64 + [64, 0]) / size + bank
    head.mat[eyes | mouth] = TEX
    return head, bp.indexed(atlas, colours)


class PostalKit(Kit):
    """A creature kit with a repainted native TIM for its face polygons."""

    def add_face(self, bone, origin, scale, rotation, cheerful=False, crown_cut=None):
        with tempfile.TemporaryDirectory() as tmp:
            head = sculpt(jf.ff7_model(Path(tmp), 'CID'))
        starter = fp.Glb(self.ref.starter)
        head, self.face_png = battle_head(head, starter.image(TEX).size, cheerful=cheerful)
        points = (head.pos * scale + origin) @ rotation.T
        plain = head.mat == jf.PLAIN
        skin, rgb = points[plain], head.srgb[plain]
        if crown_cut is not None:
            # Clip at the underside of the cap in model space. A whole hidden
            # scalp can sort over the brass band when the camera is near the face.
            below = skin[:, :, 1] <= crown_cut
            faces, colours = list(skin[below.all(1)]), list(rgb[below.all(1)])
            for tri, paint in zip(skin[below.any(1) & ~below.all(1)], rgb[below.any(1) & ~below.all(1)]):
                loop = []
                for i in range(3):
                    a, b = tri[i - 1], tri[i]
                    if (a[1] <= crown_cut) != (b[1] <= crown_cut):
                        t = (crown_cut - a[1]) / (b[1] - a[1])
                        loop.append((a + t * (b - a), paint[i - 1] + t * (paint[i] - paint[i - 1])))
                    if b[1] <= crown_cut:
                        loop.append((b, paint[i]))
                for j in range(1, len(loop) - 1):
                    pos, col = zip(loop[0], loop[j], loop[j + 1])
                    faces.append(pos)
                    colours.append(col)
            skin, rgb = np.array(faces), np.array(colours)
        self.add(bone, skin, rgb)
        self.add_textured(bone, points[~plain], head.uv[~plain], TEX)

    def write(self, out, provenance=None, weapons_from=None):
        result = super().write(out, provenance, weapons_from)
        glb = fp.Glb(out)
        glb.material(TEX, png=self.face_png)
        glb.save(out)
        return result


def png(image):
    buf = io.BytesIO()
    image.save(buf, 'PNG')
    return buf.getvalue()


def field_models(head, source):
    sheet = fs.paint(LOOK)
    # Reference placement in NIVL-03. Other maps include turned and leaning heads.
    base = fp.Glb(source / 'NIVL-03.glb').soup('part03')
    if 'mouth' in base.mat:
        raise ValueError('Use the pre-T376 field directory for --field-source')
    sheet.save(FIELD / 'faces/newman.png')
    eyes = base.take(base.mat == 'eye')
    center, axes, _ = eye_frame(eyes.pos, eyes.uv)
    placed = head.take(np.ones(len(head), bool))
    placed.pos = placed.pos * [1.75, 1.72, 1.72] + [0, 1.383, -.112]
    for name in json.loads(INVENTORY.read_text())['field']:
        path = FIELD / (name + '.glb')
        glb = fp.Glb(path)
        old = fp.Glb(source / path.name).soup('part03')
        if 'mouth' in old.mat:
            raise ValueError(f'Rebuild from the pre-pass {name} field model')
        eye = old.take(old.mat == 'eye')
        at, frame, _ = eye_frame(eye.pos, eye.uv)
        s = placed.take(np.ones(len(placed), bool))
        s.pos = (s.pos - center) @ axes @ frame.T + at
        s.nrm = s.nrm @ axes @ frame.T
        s.mat[s.mat == jf.PLAIN] = 'vertex colour'
        s.uv = np.clip(np.rint(s.uv * 31), 0, 31) / 32
        right = (s.mat == 'eye') & (head.pos[..., 0].mean(1) > 0)
        s.uv[right, :, 0] += 1
        s.uv[s.mat == 'mouth', :, 1] += 5
        if fp.vertices(s) > fp.LIMIT:
            raise ValueError(f'{name} head uses {fp.vertices(s)} vertices')
        for i, mat in enumerate(('eye', 'mouth')):
            glb.material(mat, FACE_FLAG | i, png(sheet.crop((32*i, 0, 32*i+32, 32))))
        glb.set_soup('part03', s)
        glb.save(path)


def fit_uniform_collar(head):
    """Raise the chin for the duel camera and connect the jaw to the greatcoat."""
    angle = np.radians(-12)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    pivot = np.array([0, 0, -.035])
    head.pos = (head.pos - pivot) @ rotation.T + pivot + [0, .048, .018]
    head.nrm = head.nrm @ rotation.T

    rings = []
    angles = np.arange(8) * np.pi / 4
    for y, width, depth, z in ((-.052, .072, .068, -.045), (.078, .080, .085, -.028)):
        rings.append(np.column_stack((width*np.cos(angles), np.full(8, y), z+depth*np.sin(angles))))
    low, high = rings
    tris = []
    for i in range(8):
        j = (i+1) % 8
        tris.extend([(low[i], low[j], high[j]), (low[i], high[j], high[i])])
    pos = np.array(tris)
    colour = np.array([150, 102, 79]) * (.78 + 1.3*pos[..., 1:2])
    neck = jf.facets(pos, colour, [0, .01, -.045])
    return fp.Soup.join([head, neck])


def human_battles(head):
    for name, bank, colours in [('SEFIROS', (0, 0), 16), ('ENEMY332', (1, 0), 256)]:
        path = BATTLE / name / (name + '.glb')
        g = fp.Glb(path)
        s, art = battle_head(head, g.image(TEX).size, bank, colours)
        s.pos = s.pos * 1.10 + [0, .025, -.045]
        g.material(TEX, png=art)
        g.set_soup('bone02_mesh', fit_uniform_collar(s), jf.AX, plain=fp.PLAIN)
        g.save(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field-source', type=Path, required=True,
                        help='field model directory before T376, with the T207 eye placements')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        cid = jf.ff7_model(Path(d), 'CID')
        head = sculpt(cid)
        field_models(sculpt(cid, field=True), args.field_source)
    human_battles(head)

"""Playable highway models (MINI/H_KAWAI.BIN), loaded at 0x801A0000.

This is an array of runtime FieldModel records with absolute pointers, not a
BCX/BSX archive. Preserve animation slots; Disc relocates its overlay file-table entry.
The authored geometry and passenger face tiles are built from the cast sources.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from .fieldmodel import psx, rig, surfaces, faces as fieldfaces
from .fieldmodel.scene import Library, View
from .fieldmodel.runtime import runtime_models
from .fieldmodel.importer import import_all
from .tim import Tim, to_rgba

BASE = 0x801A0000
MODEL = 'MINI/H_KAWAI.BIN'
TEXTURES = 'MINI/H_TEX.BIN'
CHASE_RESULTS = 'MENU/BGINMENU.MNU'
# The rider uses the upper 32 rows of these native pages. The four cart
# portraits occupy two 16px tiles apiece directly below his UVs.
FACE_PAGES = ((0x674C0, 0x7BC10F02, 224), (0x67800, 0x7BC50F02, 0))
PURSUIT_SCOOTERS = (3, 4, 5, 9, 10, 11, 14, 15, 16)
MAX_VERTICES = 126  # projection scratchpad: 0x1F800008 + 8 bytes per vertex
MAX_DATA = 0x20000  # packet pool begins at 0x801C0000
MAX_PACKETS = 0x3E000  # preserve 8 KiB below the top of RAM for the stack


@dataclass
class Highway:
    file: psx.ModelFile
    source_size: int

    @classmethod
    def parse(cls, blob: bytes) -> Highway:
        if len(blob) < 12 or not 1 <= struct.unpack_from('<I', blob)[0] <= 24:
            raise ValueError('invalid highway model count')
        _, pointer, size = struct.unpack_from('<III', blob)
        if pointer != BASE + 12 or size != len(blob) or size > MAX_DATA:
            raise ValueError('invalid highway model header or load address')
        return cls(runtime_models(blob, BASE), len(blob))

    def build(self, *, fit=True) -> bytes:
        mf = self.file
        if any(len(mf.meshes[p.mesh].vertices) > MAX_VERTICES for m in mf.models for p in m.parts):
            raise ValueError('highway part exceeds projection scratchpad vertex limit')
        out = bytearray(12+36*len(mf.models))
        blocks = []
        for model in mf.models:
            blocks.append(len(out))
            out += bytes(4*len(model.bones)+32*len(model.parts)+16*len(model.animations))
        mesh_at, anim_at, shared = {}, {}, {}
        # Drop unreferenced replaced data. Preserve sharing and deduplicate identical blobs.
        for mi in sorted({p.mesh for m in mf.models for p in m.parts}):
            raw = psx._mesh_bytes(mf.meshes[mi])
            if raw not in shared:
                shared[raw] = len(out)
                out += raw
            mesh_at[mi] = shared[raw]
        shared = {}
        for ai in sorted({a for m in mf.models for a in m.animations}):
            raw = psx._anim_bytes(mf.animations[ai])
            if raw not in shared:
                shared[raw] = len(out)
                out += raw
            anim_at[ai] = shared[raw]
        packets = sum(32*len(m.bones)+2*sum(mf.meshes[p.mesh].buffer_size for p in m.parts) for m in mf.models)
        if packets > MAX_PACKETS:
            raise ValueError(f'highway packet pool overflow: {packets} > {MAX_PACKETS}')
        if len(out) > MAX_DATA or (fit and len(out) > self.source_size):
            raise ValueError(f'highway geometry exceeds fixed load: {len(out)} > {self.source_size}')
        for i, (model, at) in enumerate(zip(mf.models, blocks)):
            header = bytearray(model.header)
            header[2:5] = bytes((len(model.bones), len(model.parts), len(model.animations)))
            po = 4*len(model.bones)
            ao = po+32*len(model.parts)
            struct.pack_into('<HHI', header, 24, po, ao, BASE+at)
            out[12+36*i:48+36*i] = header
            for j, b in enumerate(model.bones):
                struct.pack_into('<hbB', out, at+4*j, *b)
            for j, part in enumerate(model.parts):
                h = psx._part_header(mf.meshes[part.mesh], part.lighting, part.bone,
                                     BASE-psx.PTR+mesh_at[part.mesh], part.prec)
                out[at+po+32*j:at+po+32*(j+1)] = h
            for j, ai in enumerate(model.animations):
                h = psx._anim_header(mf.animations[ai], BASE-psx.PTR+anim_at[ai])
                out[at+ao+16*j:at+ao+16*(j+1)] = h
        if fit:
            out += bytes(self.source_size-len(out))
        struct.pack_into('<III', out, 0, len(mf.models), BASE+12, len(out))
        return bytes(out)

    def view(self, index: int) -> View:
        m = self.file.models[index]
        return View(f'highway-{index}', MODEL, index, self.file, m,
                    [self.file.animations[a] for a in m.animations],
                    [str(i) for i in range(len(m.animations))], None)


def flat(mesh):
    """Keep UV face features; reduce untextured faces to the PS1's flat-colour packets."""
    m = deepcopy(mesh)
    for p in m.polys:
        if psx.KINDS[p.kind].textured:
            continue
        cols = p.corner_colors()
        color = tuple(round(sum(c[i] for c in cols)/len(cols)) for i in range(3))+(cols[0][3],)
        p.kind = psx.KIND['f3' if len(p.v) == 3 else 'f4']
        p.colors = (color,)
    m.sort()
    return m


def install_passenger_tiles(atlas: bytearray, tiles: list) -> None:
    """Extend the two rider palettes while preserving every index used by Jerry."""
    pixels = np.asarray(tiles, dtype=np.uint8)
    if pixels.shape != (4, 16, 16, 3):
        raise ValueError('expected four 16px cart passenger portraits')
    for page, (offset, _, _) in enumerate(FACE_PAGES):
        tim = Tim.parse(atlas, offset)
        image = tim.to_image()
        tile = np.concatenate(pixels[2*page:2*page+2], axis=1)
        used = set(image.get_flattened_data())
        palette = np.array([to_rgba(c) for c in tim.palette()], dtype=int)
        # Fit new colours to the passengers while keeping the rider's original
        # colours exact. The PS1 represents each RGB component with five bits.
        free = [i for i in range(16) if i not in used]
        opaque = [i for i in sorted(used) if palette[i, 3]]
        shades, counts = np.unique(tile.reshape(-1, 3).astype(int) >> 3, axis=0, return_counts=True)
        shades = (shades << 3) | (shades >> 2)
        for i in free:
            errors = (((shades[:, None] - palette[opaque, :3])**2).sum(axis=2).min(axis=1)
                      if opaque else np.ones(len(shades)))
            best = np.argmax(errors * counts)
            if not errors[best]:
                break
            palette[i] = [*shades[best], 255]
            opaque.append(i)
        distances = ((tile[:, :, None].astype(int) - palette[opaque, :3])**2).sum(axis=3)
        ids = np.array(opaque, dtype=np.uint8)[distances.argmin(axis=2)]
        # Write indices directly so the rider and passengers keep a shared CLUT.
        indices = np.array(image)
        indices[32:48, :] = ids
        updated = Image.frombytes('P', image.size, indices.tobytes())
        updated.putpalette(palette[:, :3].astype(np.uint8).tobytes())
        updated.info['transparency'] = palette[:, 3].astype(np.uint8).tobytes()
        atlas[offset:tim.end] = tim.import_image(updated)



def passenger_polygon(vertices, mapping, flags, coords):
    """Bind a flat textured triangle to its passenger's tile in this part."""
    slot, uv = mapping
    if len(vertices) != 3 or len(uv) != 3 or slot not in range(4):
        raise ValueError('invalid cart face triangle')
    _, flag, x = FACE_PAGES[slot // 2]
    if flag not in flags:
        flags.append(flag)
    indices = []
    for u, v in uv:
        if not (0 <= u < 16 and 0 <= v < 16):
            raise ValueError('cart portrait UV outside its tile')
        point = (x + 16 * (slot % 2) + u, 112 + v)
        if point not in coords:
            coords.append(point)
        indices.append(coords.index(point))
    return psx.Poly(psx.KIND['ft3'], tuple(vertices), ((255, 255, 255, 0),),
                    uv=tuple(indices), control=flags.index(flag), pad=bytes(2))


def replace_static(h: Highway, index: int, triangles: list, scale=1., shift=(0, 0, 0), bone=1):
    """Authored triangle/quad faces in PS1 space, split within native part limits."""
    replace_vehicle(h.file, index, triangles, scale, shift, bone)


def replace_vehicle(file: psx.ModelFile, index: int, triangles: list, scale=1., shift=(0, 0, 0), bone=1, *, append=False):
    """Bind vehicle geometry to the original field or highway animation skeleton."""
    model = file.models[index]
    matrix = rig.globals_(model.bones, file.animations[model.animations[0]].pose(0))[bone]
    inverse = np.linalg.inv(matrix)
    parts, verts, faces, lookup = [], [], [], {}
    flags, coords = [], []

    def flush():
        if not faces:
            return
        mesh = psx.Mesh(list(verts), surfaces.coherent_polys(faces, verts, orient=False), list(flags), list(coords))
        mesh.sort()
        parts.append(psx.Part(len(file.meshes), bone, lighting=1))
        file.meshes.append(mesh)
        verts.clear(); faces.clear(); lookup.clear(); flags.clear(); coords.clear()

    for tri in triangles:
        xyz, rgb, *texture = tri
        points = []
        for p in xyz:
            world = np.asarray(p)*scale+shift
            local = inverse @ np.r_[world, 1.]
            q = tuple(int(round(v)) for v in local[:3])+(0,)
            if any(abs(v) > 32767 for v in q[:3]):
                raise ValueError('highway vertex outside s16 range')
            points.append(q)
        # Vertex and UV references are bytes. A face can add three new UVs.
        if (len(verts) + len(set(points) - lookup.keys()) > MAX_VERTICES or len(faces) >= 250
                or (texture and len(coords) + 3 > 255)):
            flush()
        ids = []
        for p in points:
            if p not in lookup:
                lookup[p] = len(verts); verts.append(p)
            ids.append(lookup[p])
        if len(set(ids)) == len(points) and len(points) in (3,4):
            if len(ids)==4: ids=[ids[i] for i in (0,1,3,2)]
            if texture:
                faces.append(passenger_polygon(ids, texture[0], flags, coords))
            else:
                faces.append(psx.Poly(psx.KIND['f3' if len(ids)==3 else 'f4'], tuple(ids), (tuple(rgb)+(0,),), pad=bytes(1)))
    flush()
    if append:
        model.parts.extend(parts)
    else:
        model.parts = parts



def tutorial_vehicles(bsx_raw: bytes, dat_raw: bytes, data: dict) -> tuple[bytes, bytes]:
    """The instructions draw field actors byke and bcloud before MINI is loaded."""
    from .field import FieldDat
    from .fieldmodel.lod import _section7
    from .storyinserts import Insert, apply

    file = psx.ModelFile.parse(bsx_raw)
    vehicle = file.models[1]
    original_cost = file.model_buffer(vehicle)
    # Display the escort vehicle behind the seated rider, clear of the controls.
    cart = []
    for points, colour in data['arcade_cart']:
        placed = np.asarray(points) * .74 + (1400, 0, 630)
        cart.append([placed.tolist(), colour])
    replace_vehicle(file, 1, data['scooter'] + cart)
    file.buffer += file.model_buffer(vehicle) - original_cost
    used = sorted({p.mesh for model in file.models for p in model.parts})
    remap = {old: new for new, old in enumerate(used)}
    for model in file.models:
        for part in model.parts:
            part.mesh = remap[part.mesh]
    file.meshes = [file.meshes[i] for i in used]

    dat = bytearray(dat_raw)
    section, _ = _section7(dat_raw)
    dat[section + 4 + 8 + 2] = len(vehicle.parts)
    # FMOVE turns both actors toward their destination. Turn them together
    # after arriving so the stationary demonstration shows the wheels and seat.
    arrival = bytes.fromhex('ad 00 00 00 40 ff')
    edits = []
    for actor in ('byke', 'bcloud'):
        edits.append(Insert('BLACKBGB', arrival, bytes.fromhex('b3 00 58'), after=True, entity=actor))
        edits.append(Insert('BLACKBGB', arrival, bytes.fromhex('ad 00 00 00 a0 ff'),
                            replace=True, entity=actor))
    for actor, y, window in [('mes1', 130, '50 01 d4 00 64 00 6c 00 29 00'),
                             ('mes2', 130, '50 02 08 00 64 00 66 00 29 00'),
                             ('mes3', 172, '50 03 48 00 a7 00 b0 00 39 00')]:
        previous = bytes.fromhex(window)
        moved = bytearray(previous)
        struct.pack_into('<h', moved, 4, y)
        edits.append(Insert('BLACKBGB', previous, bytes(moved), replace=True, entity=actor))
    return file.build(), apply(FieldDat.parse(bytes(dat)), edits).raw


def apply_tutorial(lib: Library, result, mod: Path) -> None:
    from . import lzss
    source = mod/'models/highway/getaway.json'
    if not source.exists():
        return
    data = json.loads(source.read_text())
    if data['version'] < 3:
        return
    bsx, dat = 'FIELD/BLACKBGB.BSX', 'FIELD/BLACKBGB.DAT'

    def current(path):
        if path in result.files:
            return result.files[path]
        if path in lib.overrides:
            return lib.overrides[path]
        return lzss.decompress(lib.disc.read(path))

    result.files[bsx], result.files[dat] = tutorial_vehicles(current(bsx), current(dat), data)


def split_large_parts(h: Highway) -> None:
    """The highway projects vertices into the 1 KiB scratchpad, unlike field rendering.

    Preserve each polygon, UV binding and bone while dividing imported field heads
    into parts that fit the smaller projection buffer.
    """
    for model in h.file.models:
        parts = []
        for part in model.parts:
            mesh = h.file.meshes[part.mesh]
            if len(mesh.vertices) <= MAX_VERTICES:
                parts.append(part)
                continue
            vertices, polygons, lookup = [], [], {}

            def flush():
                if not polygons:
                    return
                chunk = psx.Mesh(list(vertices), list(polygons), list(mesh.flags),
                                 list(mesh.texcoords), head=mesh.head)
                chunk.sort()
                parts.append(psx.Part(len(h.file.meshes), part.bone, part.lighting, part.prec))
                h.file.meshes.append(chunk)
                vertices.clear(); polygons.clear(); lookup.clear()

            for polygon in mesh.polys:
                if len(vertices)+len(set(polygon.v)-lookup.keys()) > MAX_VERTICES or len(polygons) >= 250:
                    flush()
                indices = []
                for index in polygon.v:
                    if index not in lookup:
                        lookup[index] = len(vertices)
                        vertices.append(mesh.vertices[index])
                    indices.append(lookup[index])
                copied = deepcopy(polygon)
                copied.v = tuple(indices)
                polygons.append(copied)
            flush()
        model.parts = parts


def kramer_chase_damage(menu: bytes) -> bytes:
    """Apply the five gauges to character records 0, 1, 2, 3 and 5.

    BGINMENU's post-chase loop multiplies the current HP of each rider by
    their gauge fraction and clamps it to at least one. Keep that arithmetic
    and the five input gauges. Advance past the rooster after the fourth HP
    write. The loop counter runs from -3 to 1, so zero marks that one skip.
    """
    result = bytearray(menu)
    edits = {
        0x284: (0x00009021, 0x2412FFFD),  # counter = -3
        0x2E4: (0x00000000, 0x26310002),  # next gauge, in the HP clamp's delay slot
        0x2F0: (0x26100084, 0x16400002),  # bnez counter, 0x2fc
        0x2F4: (0x26520001, 0x26100084),  # next HP record, in the branch delay slot
        0x2F8: (0x2A420005, 0x26100084),  # extra record when counter == 0
        0x2FC: (0x1440FFEC, 0x1A40FFEC),  # blez counter, 0x2b0
        0x300: (0x26310002, 0x26520001),  # counter++, in the loop's delay slot
    }
    for at, (original, new) in edits.items():
        if struct.unpack_from('<I', menu, at)[0] != original:
            raise ValueError(f'{CHASE_RESULTS}: unexpected chase results instruction at {at:#x}')
        struct.pack_into('<I', result, at, new)
    return bytes(result)


def patch(disc, mod: Path) -> dict[str, bytes]:
    """Return native MINI replacements, preserving controls, collision and course data."""
    source = mod/'models/highway/getaway.json'
    if not source.exists():
        return {}
    data = json.loads(source.read_text())
    if data.get('version') not in (1, 2, 3, 4):
        raise ValueError('unknown highway getaway geometry version')
    h = Highway.parse(disc.read(MODEL))
    tex = bytearray(disc.read(TEXTURES))
    # Chase health portraits live in a separate atlas from the menu portraits.
    hud_at = 0x5E660
    hud = Tim.parse(tex, hud_at)
    picture = hud.to_image().convert('RGBA')
    relocated = (mod/'story/lab.toml').is_file()
    fourth_passenger = 'YUFI' if relocated else 'RED'
    for row, name in enumerate(('BARRE', 'TIFA', 'EARITH', fourth_passenger, 'CLOUD')):
        size = 22 if name == 'CLOUD' else 14
        portrait = Image.open(mod/f'graphics/menu/{name}.png').convert('RGBA').resize((size, size), Image.Resampling.LANCZOS)
        for column in range(3):
            picture.paste(portrait, (92+size*column, 56 if name == 'CLOUD' else 14*row))
    tex[hud_at:hud.end] = hud.import_image(picture)
    lib = Library(disc)
    imported = import_all(lib, [mod/'models/field/BLACKBGB-02.glb'], party_maps=[])
    face_sheets, problems = fieldfaces.load(mod)
    if problems:
        raise ValueError('; '.join(problems))
    imported.files[fieldfaces.TDB] = fieldfaces.write(
        imported.files.get(fieldfaces.TDB) or lib.tdb.raw, face_sheets)
    jerry = Library(disc, overrides=imported.files).map_views('BLACKBGB')[2]
    rider = h.file.models[0]
    rider.bones = deepcopy(jerry.bones)
    rider.parts = []
    for part in jerry.model.parts:
        mesh = flat(jerry.file.meshes[part.mesh])
        # The highway has its own atlas; never carry a FIELD.TDB binding into it.
        for k, flag in enumerate(mesh.flags):
            if not any(psx.KINDS[p.kind].textured and (p.control & 15) == k for p in mesh.polys):
                continue
            tm = jerry.texmaps[flag]
            mouth = 'mouth' in tm.name.lower()
            off, new_flag, uv = (0x67800, 0x7BC50F02, (0, 80)) if mouth else (0x674C0, 0x7BC10F02, (224, 80))
            tim = Tim.parse(tex, off)
            picture = Image.new('RGBA', (tim.width, tim.height))
            if tm.image is None:
                raise ValueError('Jerry highway face texture missing')
            picture.paste(tm.image.convert('RGBA').resize((32, 32)), (0, 0))
            tex[off:tim.end] = tim.import_image(picture)
            used = {u for p in mesh.polys if psx.KINDS[p.kind].textured and (p.control & 15) == k for u in p.uv}
            for u in used:
                x, y = mesh.texcoords[u]
                mesh.texcoords[u] = (x % 32+uv[0], y % 32+uv[1])
            mesh.flags[k] = new_flag
        rider.parts.append(psx.Part(len(h.file.meshes), part.bone, part.lighting))
        h.file.meshes.append(mesh)
    if data['version'] >= 2:
        install_passenger_tiles(tex, data['face_tiles'])
    refit = imported.refits.get('BLACKBGB-02')
    if refit:
        for ai in rider.animations:
            fitted = refit.apply(h.file.animations[ai])
            if fitted:
                h.file.animations[ai] = fitted
    replace_static(h, 1, data['scooter'])
    replace_static(h, 2, data['cart'])
    replace_static(h, 17, data['arcade_cart'])  # Gold Saucer variant uses the same vehicle design.
    # The four occupants ride in the cart mesh. Hide the original separate Red XIII model.
    h.file.models[13].parts = []
    if data['version'] >= 3:
        for slot in PURSUIT_SCOOTERS:
            replace_static(h, slot, data['pursuit_scooter'], bone=5)
    if data['version'] >= 4:
        from .cine import pursuit
        pursuit.fit(h.file, data['pursuit_uniform'])
    split_large_parts(h)
    files = {MODEL: h.build(fit=False), TEXTURES: bytes(tex)}
    if data['version'] >= 3:
        from .cine.getaway_fields import parked_getaway
        files['FIELD/ROADEND.MIM'] = parked_getaway(disc, h)
    if relocated:
        files[CHASE_RESULTS] = kramer_chase_damage(disc.read(CHASE_RESULTS))
    return files

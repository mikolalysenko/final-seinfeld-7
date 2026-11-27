"""Field model directories that the engine loads at fixed RAM addresses."""
from __future__ import annotations

import struct

from .. import lzss
from . import psx


def runtime_models(blob: bytes, base: int) -> psx.ModelFile:
    """Read an already-relocated field-model array (highway, world map and Chocobo racing)."""
    if len(blob) < 12:
        raise ValueError('truncated runtime model directory')
    count, pointer, size = struct.unpack_from('<III', blob)
    if not count or 12 + count * 36 > size or size != len(blob) or pointer != base + 12:
        raise ValueError('invalid runtime model directory')
    mf = psx.ModelFile('bcx', [], [], [])
    meshes, animations = {}, {}

    def offset(pointer, size):
        at = pointer - base
        if at < 12 or at+size > len(blob):
            raise ValueError(f'model pointer outside file: {pointer:#x}')
        return at

    for i in range(count):
        h = blob[12+36*i:48+36*i]
        nb, np_, na = h[2:5]
        po, ao, pointer = struct.unpack_from('<HHI', h, 24)
        if po != 4*nb or ao != po+32*np_:
            raise ValueError('runtime model tables are not contiguous')
        at = offset(pointer, ao+16*na)
        bones = [struct.unpack_from('<hbB', blob, at+4*j) for j in range(nb)]
        if any(parent >= j or parent < -1 for j, (_, parent, _) in enumerate(bones)):
            raise ValueError('invalid runtime bone hierarchy')
        parts, slots = [], []
        for j in range(np_):
            ph = blob[at+po+32*j:at+po+32*(j+1)]
            target = offset(struct.unpack_from('<I', ph, 24)[0], 4)
            if ph[1] >= nb:
                raise ValueError('model part uses a missing bone')
            if target not in meshes:
                mesh, n = psx._parse_mesh(blob, target, ph)
                offset(base+target, n)
                meshes[target] = len(mf.meshes)
                mf.meshes.append(mesh)
            parts.append(psx.Part(meshes[target], ph[1], ph[0], struct.unpack_from('<I', ph, 28)[0]))
        for j in range(na):
            ah = blob[at+ao+16*j:at+ao+16*(j+1)]
            target = offset(struct.unpack_from('<I', ah, 12)[0], 4)
            if target not in animations:
                anim, n = psx._parse_anim(blob, target, ah)
                offset(base+target, n)
                animations[target] = len(mf.animations)
                mf.animations.append(anim)
            slots.append(animations[target])
        mf.models.append(psx.Model(bones, parts, slots, h))
    return mf


def pack_runtime_models(mf: psx.ModelFile, base: int, size: int) -> tuple[bytes, int]:
    """Write a runtime model directory at fixed RAM address `base`, zero-padded to `size`.

    Meshes and animations are emitted in first-use order across `mf.models` (matching FF7's own
    layout, so an untouched directory round-trips byte-for-byte identical). Returns `(blob, used)`."""
    out = bytearray(12 + 36 * len(mf.models))
    blocks = []
    for model in mf.models:
        blocks.append(len(out))
        out += bytes(4 * len(model.bones) + 32 * len(model.parts) + 16 * len(model.animations))
    mesh_at: dict[int, int] = {}
    for model in mf.models:
        for part in model.parts:
            if part.mesh not in mesh_at:
                mesh_at[part.mesh] = len(out)
                out += psx._mesh_bytes(mf.meshes[part.mesh])
    anim_at: dict[int, int] = {}
    for model in mf.models:
        for ai in model.animations:
            if ai not in anim_at:
                anim_at[ai] = len(out)
                out += psx._anim_bytes(mf.animations[ai])
    used = len(out)
    if used > size:
        raise ValueError(f'runtime model directory needs {used} bytes, fixed slot holds {size}')
    for i, (model, at) in enumerate(zip(mf.models, blocks)):
        header = bytearray(model.header)
        header[2:5] = bytes((len(model.bones), len(model.parts), len(model.animations)))
        po = 4 * len(model.bones)
        ao = po + 32 * len(model.parts)
        struct.pack_into('<HHI', header, 24, po, ao, base + at)
        out[12 + 36 * i:48 + 36 * i] = header
        for j, b in enumerate(model.bones):
            struct.pack_into('<hbB', out, at + 4 * j, *b)
        for j, part in enumerate(model.parts):
            out[at + po + 32 * j:at + po + 32 * (j + 1)] = psx._part_header(
                mf.meshes[part.mesh], part.lighting, part.bone, base - psx.PTR + mesh_at[part.mesh], part.prec)
        for j, ai in enumerate(model.animations):
            out[at + ao + 16 * j:at + ao + 16 * (j + 1)] = psx._anim_header(
                mf.animations[ai], base - psx.PTR + anim_at[ai])
    out += bytes(size - used)
    struct.pack_into('<III', out, 0, len(mf.models), base + 12, size)
    return bytes(out), used


def minigame_banks(blob: bytes, *, world: bool) -> list[psx.ModelFile]:
    if world:
        raw = lzss.decompress(blob)
        if struct.unpack_from("<II", raw) != (2, 8):
            raise ValueError("unexpected world bank header")
        _, pointer, size = struct.unpack_from("<III", raw, 12)
        banks = [runtime_models(raw[12:12 + size], pointer - 12)]
    else:
        # Race and short-course model arrays live among sector-aligned LZSS chunks.
        # Patched chunks keep their original sector slots (MINI/CHOCOBO.BIN addresses each
        # stream by fixed disc LBA), so a smaller recompressed stream leaves zero-filled sectors.
        banks = []
        at = 0
        while at < len(blob):
            length, = struct.unpack_from("<I", blob, at)
            if length == 0 and not any(blob[at:at + 2048]):
                at += 2048
                continue
            if not 0 < length <= len(blob) - at - 4:
                raise ValueError(f"invalid racing chunk size at {at:#x}")
            raw = lzss.decompress(blob[at:at + 4 + length])
            if len(raw) >= 12 and struct.unpack_from("<II", raw, 4) == (0x8019000c, len(raw)):
                banks.append(runtime_models(raw, 0x80190000))
            at += (length + 4 + 2047) // 2048 * 2048
        if len(banks) != 2:
            raise ValueError("expected both racing model banks")
    return banks

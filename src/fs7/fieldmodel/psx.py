"""PS1 field models: FIELD/*.BCX (party) and FIELD/*.BSX (per map), LZSS.

Layout of the decompressed files (verified by rebuilding every BCX and BSX
on the disc byte for byte, `tests/test_fieldmodel.py`; summary in
docs/FORMATS.md "Field models")::

    0x00  u32 file size, u32 offset of the model section
    0x08  mesh blocks, one per distinct part mesh, each padded to 4 bytes
    ...   animation blocks, one per distinct animation, each padded to 4
    ...   model section (BCX: one 36-byte header; BSX: 16-byte header and
          48-byte model headers), then per model: bones, part headers,
          animation headers
    ...   BSX only: texture section (VRAM uploads), sometimes trailing bytes

Pointers inside the file (part -> mesh, animation -> data) are stored as
0x80000000 | file offset; the loader relocates them. Vertices are s16
(x, y, z, pad) in the coordinate frame of the part's bone, PS1 style (y
down). Each polygon corner carries an RGB colour plus a fourth byte that
indexes a table of normals (the same vertex always has the same index), used
for the field's lighting.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from .. import lzss

PTR = 0x80000000
BCX_HEADER = 36
BSX_MODEL = 48
PART_HEADER = 32
ANIM_HEADER = 16
BONE = 4


@dataclass(frozen=True)
class Kind:
    name: str
    corners: int
    textured: bool
    gouraud: bool       # one colour per corner (else one per face)
    size: int           # record size in the file
    packet: int         # GPU packet size (POLY_GT4 …): what the part's buffer size counts


# file order of the polygon lists in a mesh (and of the counts in the part header)
KINDS = [
    Kind("gt4", 4, True, True, 0x18, 52),
    Kind("gt3", 3, True, True, 0x14, 40),
    Kind("ft4", 4, True, False, 0x0C, 40),
    Kind("ft3", 3, True, False, 0x0C, 32),
    Kind("f3", 3, False, False, 0x08, 20),
    Kind("f4", 4, False, False, 0x08, 24),
    Kind("g3", 3, False, True, 0x10, 28),
    Kind("g4", 4, False, True, 0x14, 36),
]
KIND = {k.name: i for i, k in enumerate(KINDS)}

# Party models: the character byte of a model id (BSX header, DAT section 7)
PARTY_FILES = {1: "CLOUD", 2: "EARITH", 3: "BALLET", 4: "TIFA", 5: "RED", 6: "CID", 7: "YUFI",
               8: "KETCY", 9: "VINCENT"}


def _u16(b, o):
    return int.from_bytes(b[o:o + 2], "little")


def _u32(b, o):
    return int.from_bytes(b[o:o + 4], "little")


def _pad4(n: int) -> int:
    return (n + 3) & ~3


@dataclass
class Poly:
    kind: int                                   # index into KINDS
    v: tuple[int, ...]                          # vertex indices (3 or 4)
    colors: tuple[tuple[int, int, int, int], ...]  # (r, g, b, normal index); 1 (flat) or one per corner
    uv: tuple[int, ...] = ()                    # texcoord indices (textured kinds)
    control: int = 0                            # textured: texture-setting index (low 4 bits) | blend << 4
    pad: bytes = b""                            # triangles: the unused 4th vertex (and texcoord) byte

    def corner_colors(self) -> list[tuple[int, int, int, int]]:
        return list(self.colors) if len(self.colors) > 1 else [self.colors[0]] * len(self.v)


@dataclass
class Mesh:
    """One part's geometry block (shared when several part headers point to it)."""
    vertices: list[tuple[int, int, int, int]]   # x, y, z, pad
    polys: list[Poly]                           # in file order (grouped by kind, KINDS order)
    flags: list[int]                            # u32 texture settings (tpage/CLUT), indexed by Poly.control
    texcoords: list[tuple[int, int]]            # u, v bytes
    head: bytes = b"\0\0\0\0"                   # 4 leading bytes (always zero on the discs)
    tail: bytes = b""                           # alignment padding as stored (not always zero)
    offset: int = 0                             # where it was in the source file (informative)

    def counts(self) -> list[int]:
        c = [0] * len(KINDS)
        for p in self.polys:
            c[p.kind] += 1
        return c

    @property
    def buffer_size(self) -> int:
        """Bytes of GPU packets the engine builds for this part (header field)."""
        return sum(KINDS[p.kind].packet for p in self.polys)

    def sort(self) -> None:
        """Group polygons by kind, the order the file stores them in."""
        self.polys.sort(key=lambda p: p.kind)


@dataclass
class Part:
    mesh: int           # index into ModelFile.meshes
    bone: int
    lighting: int = 1   # header byte 0: 1 = lit by the field lights, 0 = not
    prec: int = 0       # last u32 of the header (always 0 on the discs)


@dataclass
class Animation:
    frames: int
    channels: list[tuple[int, ...]]   # per bone: flag, rx, ry, rz, tx, ty, tz, pad
    translations: list[list[int]]     # animated translation tracks: s16 per frame
    statics: list[int]                # constant translations (s16)
    rotations: list[bytes]            # animated rotation tracks: u8 per frame (256 = 360 degrees)
    head: bytes = b"\0\0\0\0"
    tail: bytes = b""                 # alignment padding as stored (not always zero)
    offset: int = 0

    def pose(self, frame: int) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
        """((rx, ry, rz) in 1/256 turns, (tx, ty, tz)) per bone for one frame."""
        out = []
        for flag, *vals in self.channels:
            rot = []
            for axis in range(3):
                v = vals[axis]
                rot.append(self.rotations[v][frame] if flag & (1 << axis) else v)
            tr = []
            for axis in range(3):
                v = vals[3 + axis]
                if flag & (0x10 << axis):
                    tr.append(self.translations[v][frame])
                elif v != 0xFF:
                    tr.append(self.statics[v])
                else:
                    tr.append(0)
            out.append((tuple(rot), tuple(tr)))
        return out


@dataclass
class Model:
    bones: list[tuple[int, int, int]]   # length (s16), parent (-1 = root), flag byte (1 = has a part)
    parts: list[Part]
    animations: list[int]               # indices into ModelFile.animations
    header: bytes = b""                 # BSX: the 48-byte model header; BCX: the 36-byte info header
    frames: dict[int, int] = field(default_factory=dict)   # slot -> frame count, where the header
    # differs from the shared data's (only for animations without tracks: BLINELE)

    # -- BSX model header fields ------------------------------------------
    @property
    def model_id(self) -> int:
        return _u16(self.header, 0)

    @property
    def face(self) -> int:
        return self.header[0]

    @property
    def character(self) -> int:
        """1-9 for party members (whose bones, parts and first animations are in the BCX)."""
        return self.header[1]

    @property
    def scale(self) -> int:
        return _u16(self.header, 2) if len(self.header) == BSX_MODEL else _u16(self.header, 0x16)

    @property
    def light(self) -> dict:
        h = self.header
        if len(h) != BSX_MODEL:
            return {}
        out = {"global": tuple(h[8:11])}
        for i, base in enumerate((12, 24, 36)):
            out["dir%d" % i] = struct.unpack_from("<3h", h, base)
            out["color%d" % i] = tuple(h[base + 8:base + 11])
        return out

    @property
    def first(self) -> tuple[int, int, int]:
        """BSX: index of the first bone, part and animation stored here (0xFF = none);
        party models number theirs after the BCX's."""
        h = self.header
        return h[18], h[30], h[42]


@dataclass
class Texture:
    """A BSX VRAM upload: w is in 16-bit units, like the PS1's LoadImage."""
    x: int
    y: int
    w: int
    h: int
    data: bytes
    pad: bytes = b""     # alignment padding after the data, as stored


@dataclass
class ModelFile:
    kind: str                       # "bcx" or "bsx"
    meshes: list[Mesh]
    animations: list[Animation]
    models: list[Model]
    textures: list[Texture] = field(default_factory=list)
    tex_header: bytes = b""         # BSX texture section: bytes 5-7 of its header and the padding after the entries
    tex_size: int | None = None     # BSX texture section size as stored (None = derive)
    tail: bytes = b""               # bytes after the texture section (7 BSX files)
    buffer: int = 0                 # BSX: runtime buffer size, as stored (see own_buffer)
    share_rotations: bool = False   # animation blocks with the same rotation tracks store them once (T470)

    # -- reading ------------------------------------------------------------
    @classmethod
    def parse(cls, raw: bytes, kind: str | None = None) -> "ModelFile":
        if len(raw) < 8 or _u32(raw, 0) != len(raw):
            raise ValueError("not a field model file (size field does not match)")
        om = _u32(raw, 4)
        if kind is None:
            kind = "bcx" if _u16(raw, om) == 0xFF01 else "bsx"
        models: list[Model] = []
        part_headers: list[tuple[int, list[bytes]]] = []    # (model, raw part headers)
        anim_headers: list[tuple[int, list[bytes]]] = []
        if kind == "bcx":
            h = raw[om:om + BCX_HEADER]
            nb, np_, na = h[2], h[3], h[4]
            base = om + BCX_HEADER
            if _u32(h, 0x1C) & ~PTR != base or _u16(h, 0x18) != BONE * nb or \
                    _u16(h, 0x1A) != BONE * nb + PART_HEADER * np_:
                raise ValueError("BCX: unexpected model header offsets")
            blocks = [(base, nb, np_, na, h)]
            end = base + BONE * nb + PART_HEADER * np_ + ANIM_HEADER * na
        else:
            psx, n, texp, _buf = struct.unpack_from("<IIII", raw, om)
            if psx != PTR | om:
                raise ValueError("BSX: model section pointer does not match")
            blocks = []
            end = om + 16 + BSX_MODEL * n
            for i in range(n):
                ho = om + 16 + BSX_MODEL * i
                h = raw[ho:ho + BSX_MODEL]
                at = ho + _u32(h, 4)
                nb, np_, na = h[23], h[35], h[47]
                if at != end:
                    raise ValueError(f"BSX: model {i} block at {at:#x}, expected {end:#x}")
                blocks.append((at, nb, np_, na, h))
                end = at + BONE * nb + PART_HEADER * np_ + ANIM_HEADER * na
            if om + texp != end:
                raise ValueError(f"BSX: texture section at {om + texp:#x}, model blocks end at {end:#x}")
        for i, (at, nb, np_, na, h) in enumerate(blocks):
            bones = []
            for b in range(nb):
                length, parent, flag = struct.unpack_from("<hbB", raw, at + BONE * b)
                bones.append((length, parent, flag))
            o = at + BONE * nb
            part_headers.append((i, [raw[o + PART_HEADER * p:o + PART_HEADER * (p + 1)] for p in range(np_)]))
            o += PART_HEADER * np_
            anim_headers.append((i, [raw[o + ANIM_HEADER * a:o + ANIM_HEADER * (a + 1)] for a in range(na)]))
            models.append(Model(bones, [], [], bytes(h)))

        # meshes: distinct targets of the part headers, in file order
        mesh_at = sorted({_u32(ph, 0x18) & ~PTR for _, phs in part_headers for ph in phs})
        mesh_hdr = {}
        for _, phs in part_headers:
            for ph in phs:
                mesh_hdr.setdefault(_u32(ph, 0x18) & ~PTR, ph)
        anim_at = sorted({_u32(ah, 12) & ~PTR for _, ahs in anim_headers for ah in ahs})
        anim_hdr = {}
        for _, ahs in anim_headers:
            for ah in ahs:
                anim_hdr.setdefault(_u32(ah, 12) & ~PTR, ah)
        cursor = 8
        meshes = []
        for at in mesh_at:
            if at != cursor:
                raise ValueError(f"mesh block at {at:#x}, expected {cursor:#x}")
            m, size = _parse_mesh(raw, at, mesh_hdr[at])
            meshes.append(m)
            cursor = at + size
        anims = []
        shared = False
        for at in anim_at:
            if at != cursor:
                raise ValueError(f"animation block at {at:#x}, expected {cursor:#x}")
            a, size = _parse_anim(raw, at, anim_hdr[at])
            shared = shared or _anim_offsets(a)[2] != _u16(anim_hdr[at], 10)
            anims.append(a)
            cursor = at + size
        if cursor != om:
            raise ValueError(f"data ends at {cursor:#x}, model section at {om:#x}")
        mesh_index = {at: i for i, at in enumerate(mesh_at)}
        anim_index = {at: i for i, at in enumerate(anim_at)}
        for (i, phs), (_, ahs) in zip(part_headers, anim_headers):
            for ph in phs:
                at = _u32(ph, 0x18) & ~PTR
                if _part_header(meshes[mesh_index[at]], ph[0], ph[1], at, _u32(ph, 0x1C)) != ph:
                    raise ValueError(f"model {i}: part header does not match its mesh")
                models[i].parts.append(Part(mesh_index[at], ph[1], ph[0], _u32(ph, 0x1C)))
            for slot, ah in enumerate(ahs):
                at = _u32(ah, 12) & ~PTR
                a = anims[anim_index[at]]
                frames = _u16(ah, 0)
                if frames != a.frames and not a.translations and not a.rotations:
                    models[i].frames[slot] = frames
                if _anim_header(a, at, frames, _u16(ah, 10) if shared else None) != ah:
                    raise ValueError(f"model {i}: animation header does not match its data")
                models[i].animations.append(anim_index[at])
        mf = cls(kind, meshes, anims, models)
        if kind == "bsx":
            mf.buffer = _u32(raw, om + 12)
            to = end
            size, count = _u32(raw, to), raw[to + 4]
            mf.tex_size = size
            o = to + 8
            heads = []
            for t in range(count):
                w, h_, x, y, off = struct.unpack_from("<4HI", raw, o)
                heads.append((w, h_, x, y, off))
                o += 12
            # texture data offsets are relative to the texture section start
            first = to + heads[0][4] if heads else to + size
            mf.tex_header = bytes(raw[to + 5:to + 8]) + bytes(raw[o:first])
            stop = to + size
            for i, (w, h_, x, y, off) in enumerate(heads):
                at = to + off
                nxt = to + heads[i + 1][4] if i + 1 < len(heads) else stop
                end_ = at + 2 * w * h_
                if nxt - end_ != _pad4(end_ - to) - (end_ - to):
                    raise ValueError(f"BSX: texture {i} data ends at {end_:#x}, next at {nxt:#x}")
                mf.textures.append(Texture(x, y, w, h_, bytes(raw[at:end_]), bytes(raw[end_:nxt])))
            mf.tail = bytes(raw[stop:])
        if shared:
            # blocks that borrow another's rotation tracks (T470): only the layout build() writes
            mf.share_rotations = True
            if mf.build() != raw:
                raise ValueError("animation blocks share rotation tracks in a layout this tool does not write")
        return mf

    @classmethod
    def from_file(cls, blob: bytes) -> "ModelFile":
        return cls.parse(lzss.decompress(blob))

    # -- writing ------------------------------------------------------------
    def build(self) -> bytes:
        out = bytearray(8)
        mesh_at = []
        for m in self.meshes:
            mesh_at.append(len(out))
            out += _mesh_bytes(m)
        anim_at: list[int] = [0] * len(self.animations)
        rot_off: dict[int, int] = {}            # borrower -> its header's rotation offset
        lender = self.rotation_lenders()
        borrowers: dict[int, list[int]] = {}
        for b, a in sorted(lender.items()):
            borrowers.setdefault(a, []).append(b)
        for i, a in enumerate(self.animations):
            if i in lender:
                continue                        # written just before its lender
            for b in borrowers.get(i, []):
                anim_at[b] = len(out)
                out += _anim_bytes(self.animations[b], rotations=False)
            anim_at[i] = len(out)
            out += _anim_bytes(a)
        for b, a in lender.items():
            rot_off[b] = anim_at[a] + _anim_offsets(self.animations[a])[2] - anim_at[b]
            if rot_off[b] > 0xFFFF:
                raise ValueError(f"animation {b}: rotation tracks {rot_off[b]:#x} bytes away (u16 offset)")
        om = len(out)

        def model_block(m: Model) -> bytes:
            blk = bytearray()
            for length, parent, flag in m.bones:
                blk += struct.pack("<hbB", length, parent, flag)
            for p in m.parts:
                blk += _part_header(self.meshes[p.mesh], p.lighting, p.bone, mesh_at[p.mesh], p.prec)
            for slot, a in enumerate(m.animations):
                blk += _anim_header(self.animations[a], anim_at[a], m.frames.get(slot), rot_off.get(a))
            return bytes(blk)

        if self.kind == "bcx":
            m = self.models[0]
            h = bytearray(m.header)
            h[2], h[3], h[4] = len(m.bones), len(m.parts), len(m.animations)
            struct.pack_into("<HHI", h, 0x18, BONE * len(m.bones),
                             BONE * len(m.bones) + PART_HEADER * len(m.parts), PTR | (om + BCX_HEADER))
            out += h + model_block(m)
        else:
            n = len(self.models)
            blocks = [model_block(m) for m in self.models]
            texp = 16 + BSX_MODEL * n + sum(len(b) for b in blocks)
            out += struct.pack("<IIII", PTR | om, n, texp, self.buffer)
            at = 16 + BSX_MODEL * n
            for i, (m, blk) in enumerate(zip(self.models, blocks)):
                h = bytearray(m.header)
                struct.pack_into("<I", h, 4, at - 16 - BSX_MODEL * i)
                h[23], h[35], h[47] = len(m.bones), len(m.parts), len(m.animations)
                # first/last index of the bones, parts and animations stored here (0xFF = none):
                # party members number theirs after the BCX's
                for o, n, base in ((18, len(m.bones), h[18]), (30, len(m.parts), h[30]),
                                   (42, len(m.animations), h[42])):
                    h[o:o + 2] = bytes((base, base + n - 1)) if n else b"\xff\xff"
                out += h
                at += len(blk)
            for blk in blocks:
                out += blk
            to = len(out)
            entries = 12 * len(self.textures)
            pad = self.tex_header[3:]
            off = 8 + entries + len(pad)
            heads = bytearray()
            data = bytearray()
            for t in self.textures:
                if len(t.data) != 2 * t.w * t.h:
                    raise ValueError(f"texture at ({t.x}, {t.y}): {len(t.data)} bytes for {t.w}x{t.h}")
                heads += struct.pack("<4HI", t.w, t.h, t.x, t.y, off + len(data))
                data += t.data + _padding(off + len(data) + len(t.data), t.pad)
            size = 8 + entries + len(pad) + len(data)
            if self.tex_size is not None and not self.textures:
                size = self.tex_size     # 0-texture sections keep their stored size (20)
            out += struct.pack("<IB", size, len(self.textures)) + self.tex_header[:3] + heads + pad + data
            out += self.tail
        struct.pack_into("<II", out, 0, len(out), om)
        return bytes(out)

    def rotation_lenders(self) -> dict[int, int]:
        """With `share_rotations`: animation -> the animation whose rotation tracks it reads instead
        of storing its own (the same frames and rotation tracks, byte for byte). The lender is the
        last of such a group in list order; build() writes the others' blocks without their
        rotation tracks just before it, their headers' rotation offset pointing into it (u16 from
        the block, so forward only). The rule makes parse() -> build() a fixed point."""
        if not self.share_rotations:
            return {}
        groups: dict[tuple, list[int]] = {}
        for i, a in enumerate(self.animations):
            if a.rotations and a.frames > 0:
                groups.setdefault((a.frames, tuple(a.rotations)), []).append(i)
        return {i: g[-1] for g in groups.values() for i in g[:-1]}

    def model_buffer(self, m: Model) -> int:
        """Runtime buffer for one model's own bones and parts: 2 x (16 per bone +
        the GPU packets of every part), double-buffered."""
        return 2 * (16 * len(m.bones) + sum(self.meshes[p.mesh].buffer_size for p in m.parts))

    def own_buffer(self) -> int:
        return sum(self.model_buffer(m) for m in self.models)

    def pack(self) -> bytes:
        return lzss.compress(self.build())


def _parse_mesh(raw: bytes, at: int, ph: bytes) -> tuple[Mesh, int]:
    nv, nt = ph[2], ph[3]
    counts = list(ph[4:12])
    nflags, ncontrol = ph[12], ph[13]
    off_poly, off_tex, off_flags, off_ctrl, _buf = struct.unpack_from("<5H", ph, 14)
    if ncontrol != sum(counts[:4]):
        raise ValueError(f"mesh at {at:#x}: {ncontrol} control bytes for {sum(counts[:4])} textured polygons")
    head = bytes(raw[at:at + 4])
    verts = [struct.unpack_from("<4h", raw, at + 4 + 8 * i) for i in range(nv)]
    if off_poly != 4 + 8 * nv:
        raise ValueError(f"mesh at {at:#x}: polygons at +{off_poly:#x}, expected +{4 + 8 * nv:#x}")
    o = at + off_poly
    control = raw[at + off_ctrl:at + off_ctrl + ncontrol]
    polys: list[Poly] = []
    ci = 0
    for k, n in zip(range(len(KINDS)), counts):
        kd = KINDS[k]
        for _ in range(n):
            rec = raw[o:o + kd.size]
            c = kd.corners
            v = tuple(rec[:c])
            pad = b""
            if c == 3:
                pad = rec[3:4]
            p = 4
            ncol = c if kd.gouraud else 1
            colors = tuple(tuple(rec[p + 4 * j:p + 4 * j + 4]) for j in range(ncol))
            p += 4 * ncol
            uv = ()
            ctl = 0
            if kd.textured:
                uv = tuple(rec[p:p + c])
                if c == 3:
                    pad += rec[p + 3:p + 4]
                ctl = control[ci]
                ci += 1
            polys.append(Poly(k, v, colors, uv, ctl, pad))
            o += kd.size
    poly_end = o - at
    flags = [_u32(raw, at + off_flags + 4 * i) for i in range(nflags)]
    texcoords = [(raw[at + off_tex + 2 * i], raw[at + off_tex + 2 * i + 1]) for i in range(nt)]
    m = Mesh([tuple(v) for v in verts], polys, flags, texcoords, head, b"", at)
    expect = _mesh_offsets(m)
    if (off_poly, off_tex, off_flags, off_ctrl) != expect[:4] or poly_end != expect[4]:
        raise ValueError(f"mesh at {at:#x}: section offsets {off_poly, off_tex, off_flags, off_ctrl} "
                         f"differ from the usual layout {expect[:4]}")
    m.tail = bytes(raw[at + expect[5]:at + _pad4(expect[5])])
    return m, _pad4(expect[5])


def _mesh_offsets(m: Mesh) -> tuple[int, int, int, int, int, int]:
    """(poly, texcoord, flags, control, end of polygons, end) offsets inside a mesh block:
    vertices, polygons, texture settings, texcoords, control bytes."""
    off_poly = 4 + 8 * len(m.vertices)
    poly_end = off_poly + sum(KINDS[p.kind].size for p in m.polys)
    off_flags = poly_end
    off_tex = off_flags + 4 * len(m.flags)
    off_ctrl = off_tex + 2 * len(m.texcoords)
    end = off_ctrl + sum(1 for p in m.polys if KINDS[p.kind].textured)
    return off_poly, off_tex, off_flags, off_ctrl, poly_end, end


def _mesh_bytes(m: Mesh) -> bytes:
    out = bytearray(m.head)
    for v in m.vertices:
        out += struct.pack("<4h", *v)
    last = -1
    control = bytearray()
    for p in m.polys:
        if p.kind < last:
            raise ValueError("mesh polygons must be grouped by kind (Mesh.sort())")
        last = p.kind
        kd = KINDS[p.kind]
        c = kd.corners
        rec = bytearray(p.v)
        if c == 3:
            rec += p.pad[:1] or b"\0"
        for col in p.colors:
            rec += bytes(col)
        if kd.textured:
            rec += bytes(p.uv)
            if c == 3:
                rec += p.pad[1:2] or b"\0"
            control.append(p.control)
        out += rec
    for f in m.flags:
        out += f.to_bytes(4, "little")
    for u, v in m.texcoords:
        out += bytes((u, v))
    out += control
    out += _padding(len(out), m.tail)
    return bytes(out)


def _padding(n: int, stored: bytes) -> bytes:
    need = _pad4(n) - n
    return stored if len(stored) == need else b"\0" * need


def _part_header(m: Mesh, lighting: int, bone: int, at: int, prec: int) -> bytes:
    counts = m.counts()
    off_poly, off_tex, off_flags, off_ctrl, _, _ = _mesh_offsets(m)
    if len(m.vertices) > 255 or len(m.texcoords) > 255 or any(c > 255 for c in counts) or len(m.flags) > 16:
        raise ValueError(f"part on bone {bone}: over the format's limits (255 vertices, texcoords and "
                         f"polygons of each kind, 16 texture settings)")
    return bytes([lighting, bone & 0xFF, len(m.vertices), len(m.texcoords)] + counts +
                 [len(m.flags), sum(counts[:4])]) + \
        struct.pack("<5HII", off_poly, off_tex, off_flags, off_ctrl, m.buffer_size, PTR | at, prec)


def _parse_anim(raw: bytes, at: int, ah: bytes) -> tuple[Animation, int]:
    frames, nb, ntr, nst, nrot, off_tr, off_st, off_rot, _ = struct.unpack_from("<HBBBBHHHI", ah, 0)
    head = bytes(raw[at:at + 4])
    channels = [tuple(raw[at + 4 + 8 * b:at + 12 + 8 * b]) for b in range(nb)]
    tr = [list(struct.unpack_from(f"<{frames}h", raw, at + off_tr + 2 * frames * i)) for i in range(ntr)]
    st = list(struct.unpack_from(f"<{nst}h", raw, at + off_st))
    rot = [bytes(raw[at + off_rot + frames * i:at + off_rot + frames * (i + 1)]) for i in range(nrot)]
    a = Animation(frames, channels, tr, st, rot, head, b"", at)
    off = _anim_offsets(a)
    if off[:2] == (off_tr, off_st) and nrot and off_rot > _pad4(off[2]):
        # its rotation tracks are another block's, further on (T470: ModelFile.rotation_lenders)
        a.tail = bytes(raw[at + off[2]:at + _pad4(off[2])])
        return a, _pad4(off[2])
    if off[:3] != (off_tr, off_st, off_rot):
        raise ValueError(f"animation at {at:#x}: unusual layout")
    a.tail = bytes(raw[at + off[3]:at + _pad4(off[3])])
    return a, _pad4(off[3])


def _anim_offsets(a: Animation) -> tuple[int, int, int, int]:
    off_tr = 4 + 8 * len(a.channels)
    off_st = off_tr + 2 * a.frames * len(a.translations)
    off_rot = off_st + 2 * len(a.statics)
    end = off_rot + a.frames * len(a.rotations)
    return off_tr, off_st, off_rot, end


def _anim_bytes(a: Animation, rotations: bool = True) -> bytes:
    """The data block; `rotations=False`: without its rotation tracks (a borrower's, T470)."""
    out = bytearray(a.head)
    for ch in a.channels:
        out += bytes(ch)
    for t in a.translations:
        out += struct.pack(f"<{a.frames}h", *t)
    out += struct.pack(f"<{len(a.statics)}h", *a.statics)
    for r in (a.rotations if rotations else ()):
        out += r
    out += _padding(len(out), a.tail)
    return bytes(out)


def _anim_header(a: Animation, at: int, frames: int | None = None, off_rot: int | None = None) -> bytes:
    off_tr, off_st, own_rot, _ = _anim_offsets(a)
    off_rot = own_rot if off_rot is None else off_rot
    return struct.pack("<HBBBBHHHI", a.frames if frames is None else frames, len(a.channels), len(a.translations), len(a.statics),
                       len(a.rotations), off_tr, off_st, off_rot, PTR | at)

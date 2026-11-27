"""Battle models (ENEMY1-6/*.LZS): parse, export to glTF 2.0, import from glTF.

After LZSS a model file is a list of sections: u32 count N, N x u32 offsets
(the first right after the table), then the sections back to back.

    0       skeleton: u32 bone count B, then B+1 records of 8 bytes
            (u16 parent, s16 length, u32 offset of the bone's mesh from the
            section start, 0 = no mesh). Record 0 is the root; parents index
            this table. Meshes follow the table (layout below).
    1       settings and animation scripts (kept as is)
    2..     animation slots: body animations, then for models with weapons
            the weapon animations (same order, same frame counts); a 4-byte
            zero section is an empty slot
    ...     a TIM (texture, or only a 16-colour palette when the model is
            untextured) and the weapon models (party: 16, after the TIM;
            enemies such as the MP: 1, before it). A weapon is a skeleton
            section with B = 0 whose root record has the mesh.

Mesh: u32 vertex-pool size, vertices as 4 x s16 (x, y, z, 0), then four
groups, each u16 count + u16 texture page and `count` polygons:

    tt textured triangle 16 B: 4 x u16 vertex byte offsets (4th = 0x80),
       u0 v0, u16 CLUT, u1 v1, u2 v2
    tq textured quad     20 B: 4 x u16, u0 v0, u16 CLUT, u1 v1, u2 v2, u3 v3, u16 0x80
    ct gouraud triangle  20 B: 4 x u16 (4th = 0), 3 x (r, g, b, x): x of the
       first colour is the GPU command (0x30 opaque, 0x32 semi-transparent)
    cq gouraud quad      24 B: 4 x u16, 4 x (r, g, b, x) (0x38 / 0x3A)

Quads are PSX order (triangles 0-1-2 and 1-3-2). Front faces wind clockwise
in FF7's Y-down space. UVs are texture-page texels: the TIM's VRAM position
inside its page (x % 64 halfwords, y % 256) is the offset to the image.

Pose: bone i starts at the end of its parent (translate 0, 0, parent length
in the parent's frame) and rotates by Ry * Rx * Rz (4096 = 360 degrees);
the root takes the frame's position and the first rotation. Animations are
the PC battle format without its 12-byte header: u16 frames, u16 size,
u8 key, then a bit stream (see `Animation`). The game's decoder (BATTLE.X
0x800D376C) never reads the u16: a clip plays until its bit stream ends.
The u16 is right in every ENEMY model; the KOTR knights' is stale, so their
frame count comes from the stream (`BattleModel.stream_frames`, T138).

glTF layout (`export`): node <NAME> > bone00 (root) > bone01 ...; every bone
with geometry has a child node boneNN_mesh holding its mesh in the bone's
own space, so editing in Blender stays rigid per bone. Coordinates are
(x, -y, -z) / SCALE (Y up). Weapon N hangs from <NAME> as weaponNN >
weaponNN_mesh. Materials: ff7_color, ff7_color_semi, ff7_tex_palR (textured
with CLUT row R, PNG next to the glTF). The rest pose is animation 0,
frame 0; every body animation is exported, sampled at FPS.
"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .tim import Tim

SCALE = 512           # FF7 units per glTF unit (metre): Cloud stands ~1.6 m
FPS = 15              # battle animation frame rate: one frame per battle frame, 4 vsyncs (T079)
ORDER = ("tt", "tq", "ct", "cq")
SIZE = {"tt": 16, "tq": 20, "ct": 20, "cq": 24}
CORNERS = {"tt": 3, "tq": 4, "ct": 3, "cq": 4}
SEMI = {0x32, 0x3A}
MAX_VERTICES = 0x10000 // 8      # vertex references are u16 byte offsets
BIGGEST = 2809                   # polygons in the game's largest models (Bizarro Sephiroth)
HANGS = 4800                     # a solo Cloud this big hung the battle (3,639 was fine; docs/FORMATS.md)


class ModelError(ValueError):
    pass


# -- meshes -------------------------------------------------------------------

@dataclass
class Poly:
    kind: str                                   # tt, tq, ct, cq
    v: tuple[int, ...]                          # vertex numbers
    uv: tuple[tuple[int, int], ...] = ()        # textured: texel per corner
    rgb: tuple[tuple[int, int, int], ...] = ()  # gouraud: colour per corner
    clut: int = 0                               # textured: CLUT field
    code: int = 0                               # gouraud: GPU command byte
    extra: int = 0                              # tt: 4th index slot, tq: last u16, ct: 4th index


@dataclass
class Mesh:
    vertices: list[tuple[int, int, int]]
    polys: list[Poly]
    pages: tuple[int, int, int, int] = (0, 0, 0, 0)

    @classmethod
    def parse(cls, b: bytes, o: int) -> tuple["Mesh", int]:
        size = struct.unpack_from("<I", b, o)[0]
        o += 4
        if size % 8 or o + size > len(b):
            raise ModelError(f"bad vertex pool size {size}")
        verts = [struct.unpack_from("<3h", b, o + 8 * i) for i in range(size // 8)]
        o += size
        polys, pages = [], []
        for kind in ORDER:
            if o + 4 > len(b):
                raise ModelError("mesh runs past its section")
            count, page = struct.unpack_from("<HH", b, o)
            o += 4
            pages.append(page)
            if o + count * SIZE[kind] > len(b):
                raise ModelError("mesh runs past its section")
            n = CORNERS[kind]
            for _ in range(count):
                r = b[o:o + SIZE[kind]]
                o += SIZE[kind]
                idx = struct.unpack_from("<4H", r, 0)
                if any(x % 8 for x in idx[:n]):
                    raise ModelError("vertex offset not a multiple of 8")
                v = tuple(x // 8 for x in idx[:n])
                if kind in ("tt", "tq"):
                    clut = struct.unpack_from("<H", r, 10)[0]
                    uv = ((r[8], r[9]), (r[12], r[13]), (r[14], r[15])) + (((r[16], r[17]),) if n == 4 else ())
                    extra = idx[3] if kind == "tt" else struct.unpack_from("<H", r, 18)[0]
                    polys.append(Poly(kind, v, uv=uv, clut=clut, extra=extra))
                else:
                    rgb = tuple(tuple(r[8 + 4 * i:11 + 4 * i]) for i in range(n))
                    polys.append(Poly(kind, v, rgb=rgb, code=r[11], extra=idx[3] if kind == "ct" else 0))
        return cls(verts, polys, tuple(pages)), o

    def encode(self) -> bytes:
        if len(self.vertices) > MAX_VERTICES:
            raise ModelError(f"{len(self.vertices)} vertices in one bone (max {MAX_VERTICES})")
        out = bytearray(struct.pack("<I", 8 * len(self.vertices)))
        for x, y, z in self.vertices:
            out += struct.pack("<4h", x, y, z, 0)
        for kind, page in zip(ORDER, self.pages):
            group = [p for p in self.polys if p.kind == kind]
            if len(group) > 0xFFFF:
                raise ModelError(f"{len(group)} {kind} polygons in one bone (max 65535)")
            out += struct.pack("<HH", len(group), page)
            for p in group:
                idx = [8 * x for x in p.v]
                if kind == "tt":
                    out += struct.pack("<4H", *idx, p.extra)
                    out += bytes(p.uv[0]) + struct.pack("<H", p.clut) + bytes(p.uv[1]) + bytes(p.uv[2])
                elif kind == "tq":
                    out += struct.pack("<4H", *idx)
                    out += (bytes(p.uv[0]) + struct.pack("<H", p.clut) + bytes(p.uv[1]) + bytes(p.uv[2])
                            + bytes(p.uv[3]) + struct.pack("<H", p.extra))
                else:
                    out += struct.pack("<4H", *idx, p.extra) if kind == "ct" else struct.pack("<4H", *idx)
                    for i, c in enumerate(p.rgb):
                        out += bytes(c) + bytes([p.code if i == 0 else 0])
        return bytes(out)

    def triangles(self) -> list[tuple[str, int, tuple[tuple, tuple, tuple]]]:
        """(kind group, tag, 3 corners) per drawn triangle, FF7 winding. The
        group is "color", "semi" or "tex"; the tag the CLUT (tex) or 0;
        corners are ((x, y, z), attribute) with the colour or the UV."""
        out = []
        for p in self.polys:
            attrs = p.uv if p.kind[0] == "t" else p.rgb
            group = "tex" if p.kind[0] == "t" else ("semi" if p.code in SEMI else "color")
            tag = p.clut if group == "tex" else 0
            c = [(self.vertices[v], a) for v, a in zip(p.v, attrs)]
            out.append((group, tag, (c[0], c[1], c[2])))
            if len(c) == 4:
                out.append((group, tag, (c[1], c[3], c[2])))
        return out


def _canonical(tris) -> Counter:
    """Order-free view of a triangle list (rotation of corners ignored)."""
    out = Counter()
    for group, tag, c in tris:
        rots = [c[i:] + c[:i] for i in range(3)]
        out[(group, tag, min(rots))] += 1
    return out


# -- skeletons ------------------------------------------------------------------

@dataclass
class Bone:
    parent: int
    length: int
    mesh: Mesh | None


@dataclass
class Skeleton:
    """Section 0 (or a weapon section). `layout` is the order of the data
    after the record table: ("mesh", bone) or ("raw", bytes) for data no
    record points at (some files keep unused meshes); kept so an unchanged
    skeleton encodes byte for byte."""
    bones: list[Bone]
    layout: list[tuple[str, object]] = field(default_factory=list)

    @classmethod
    def parse(cls, sec: bytes) -> "Skeleton":
        if len(sec) < 12:
            raise ModelError("skeleton section too short")
        count = struct.unpack_from("<I", sec, 0)[0]
        table = 4 + 8 * (count + 1)
        if count > 255 or table > len(sec):
            raise ModelError(f"bad bone count {count}")
        recs = [struct.unpack_from("<HhI", sec, 4 + 8 * i) for i in range(count + 1)]
        bones = [Bone(p, ln, None) for p, ln, _ in recs]
        layout: list[tuple[str, object]] = []
        pos = table
        for off, i in sorted((off, i) for i, (_, _, off) in enumerate(recs) if off):
            if off < pos:
                raise ModelError(f"bone {i}'s mesh overlaps the one before it")
            if off > pos:
                layout.append(("raw", sec[pos:off]))
            bones[i].mesh, pos = Mesh.parse(sec, off)
            layout.append(("mesh", i))
        if pos < len(sec):
            layout.append(("raw", sec[pos:]))
        for i, b in enumerate(bones):
            if i and not b.parent < i:
                raise ModelError(f"bone {i} has parent {b.parent}")
        return cls(bones, layout)

    def encode(self) -> bytes:
        placed = {i for kind, i in self.layout if kind == "mesh"}
        layout = [(k, x) for k, x in self.layout if k == "raw" or self.bones[x].mesh is not None]
        new = [("mesh", i) for i, b in enumerate(self.bones) if b.mesh is not None and i not in placed]
        if new:   # meshes for bones that had none go after the last mesh
            last = max((n for n, (k, _) in enumerate(layout) if k == "mesh"), default=-1)
            layout = layout[:last + 1] + new + layout[last + 1:]
        offsets = [0] * len(self.bones)
        body = bytearray()
        table = 4 + 8 * len(self.bones)
        for kind, x in layout:
            if kind == "raw":
                body += x
            else:
                offsets[x] = table + len(body)
                body += self.bones[x].mesh.encode()
        head = struct.pack("<I", len(self.bones) - 1)
        for b, off in zip(self.bones, offsets):
            head += struct.pack("<HhI", b.parent, b.length, off)
        return head + bytes(body)

    def rest(self, rots=None, pos=(0, 0, 0)) -> list[np.ndarray]:
        """4x4 FF7-space matrix of every bone (root first) for one frame."""
        out = []
        for i, b in enumerate(self.bones):
            r = rotation(rots[i] if rots is not None else (0, 0, 0))
            m = np.eye(4)
            m[:3, :3] = r
            if i == 0:
                m[:3, 3] = pos
                out.append(m)
            else:
                t = np.eye(4)
                t[2, 3] = self.bones[b.parent].length
                out.append(out[b.parent] @ t @ m)
        return out


# -- animations --------------------------------------------------------------

class _Bits:
    def __init__(self, data: bytes):
        self.data = data + b"\0\0\0\0"
        self.pos = 0

    def get(self, n: int) -> int:
        """n bits, MSB first, sign-extended."""
        v = 0
        data, pos = self.data, self.pos
        for _ in range(n):
            v = (v << 1) | ((data[pos >> 3] >> (7 - (pos & 7))) & 1)
            pos += 1
        self.pos = pos
        if n and v & (1 << (n - 1)):
            v -= 1 << n
        return v

    def offset(self) -> int:
        """Position delta: flag bit, then 7 or 16 signed bits."""
        return self.get(16) if self.get(1) & 1 else self.get(7)

    def delta(self, key: int) -> int:
        """Rotation delta (Qhimm's notes in the PC battle animation docs):
        0 = none; else 3 bits t: 0 = -1, 7 = raw (12 - key bits), 1-6 =
        t bits with the magnitude bit implied."""
        if not self.get(1) & 1:
            return 0
        t = self.get(3) & 7
        if t == 0:
            return -1 << key
        if t == 7:
            return self.get(12 - key) << key
        v = self.get(t)
        v += -(1 << (t - 1)) if v < 0 else 1 << (t - 1)
        return v << key


@dataclass
class Animation:
    key: int
    frames: list[tuple[tuple[int, int, int], list[tuple[int, int, int]]]]   # (position, rotation per track)
    header: int = 0       # the u16 the clip stores as its frame count (stale in the KOTR knights)

    @classmethod
    def parse(cls, sec: bytes, tracks: int, to_end: bool = False) -> "Animation":
        """Decode with `tracks` rotation tracks (bones + 1 for a body, 1 for a
        weapon). Raises ModelError unless the stream ends in its last byte.

        By default the clip has the u16's frame count. `to_end` ignores it and
        decodes frames until the stream ends, as the game does (BATTLE.X
        0x800D376C stops a clip once the bit position reaches its last byte).
        Every frame takes more than 8 bits, so at most one count ends there;
        but a wrong track count can land there by chance (a 1-track weapon
        clip often does), so only use it where the tracks are known."""
        if len(sec) < 5:
            raise ModelError("empty animation slot")
        count, size, key = struct.unpack_from("<HHB", sec, 0)
        if key not in (0, 2, 4) or 5 + size > len(sec):
            raise ModelError("not an animation")
        b = _Bits(bytes(sec[5:5 + size]))
        end = size * 8
        try:
            pos = [b.get(16) for _ in range(3)]
            rots = [[b.get(12 - key) << key for _ in range(3)] for _ in range(tracks)]
            frames = [(tuple(pos), [tuple(r) for r in rots])]
            while (len(frames) < count) if not to_end else (b.pos <= end - 8):
                pos = [p + b.offset() for p in pos]
                rots = [[r + b.delta(key) for r in rr] for rr in rots]
                frames.append((tuple(pos), [tuple(r) for r in rots]))
        except IndexError:
            raise ModelError("animation runs past its data") from None
        if not 0 <= end - b.pos < 8:
            raise ModelError(f"{tracks} tracks leave {end - b.pos} bits"
                             + (f" after {len(frames)} frames" if to_end else ""))
        return cls(key, frames, count)

    def encode(self) -> bytes:
        """The section bytes (u16 frames, u16 size, u8 key, the bit stream), as
        the game reads them: the stream ends in its last byte, so the game's
        decoder plays exactly these frames. Inverse of `parse`."""
        if not self.frames:
            raise ModelError("an animation needs a frame")
        key = self.key
        w = _BitWriter()
        pos, rots = self.frames[0]
        for v in pos:
            w.put(_s16(v, "root position"), 16)
        for rr in rots:
            for v in rr:
                if v % (1 << key):
                    raise ModelError(f"rotation {v} is not a multiple of {1 << key} (key {key})")
                w.put(_fits(v >> key, 12 - key, "rotation"), 12 - key)
        for (p0, r0), (p1, r1) in zip(self.frames, self.frames[1:]):
            for a, b in zip(p0, p1):
                d = b - a             # positions add up past 16 bits in some clips: the game's s16 wraps
                if -64 <= d <= 63:
                    w.put(0, 1)
                    w.put(d, 7)
                else:
                    w.put(1, 1)
                    w.put(_fits(d, 16, "root position step"), 16)
            if len(r1) != len(r0):
                raise ModelError("every frame needs the same tracks")
            for ra, rb in zip(r0, r1):
                for a, b in zip(ra, rb):
                    w.delta(b - a, key)
        data = w.bytes()
        if len(self.frames) > 0xFFFF or len(data) > 0xFFFF:
            raise ModelError(f"animation too long ({len(self.frames)} frames, {len(data)} bytes)")
        return struct.pack("<HHB", len(self.frames), len(data), key) + data


class _BitWriter:
    """MSB-first bits, the inverse of `_Bits`."""

    def __init__(self):
        self.value = 0
        self.n = 0

    def put(self, v: int, n: int) -> None:
        self.value = (self.value << n) | (v & ((1 << n) - 1))
        self.n += n

    def delta(self, d: int, key: int) -> None:
        """A rotation delta in `_Bits.delta`'s scheme, the shortest code."""
        if d % (1 << key):
            raise ModelError(f"rotation step {d} is not a multiple of {1 << key} (key {key})")
        u = d >> key
        if u == 0:
            self.put(0, 1)
            return
        self.put(1, 1)
        if u == -1:
            self.put(0, 3)
            return
        for t in range(1, 7):
            if (1 << (t - 1)) <= u < (1 << t):
                self.put(t, 3)
                self.put(u - (1 << (t - 1)), t)
                return
            if -(1 << t) <= u < -(1 << (t - 1)):
                self.put(t, 3)
                self.put(u + (1 << (t - 1)), t)
                return
        self.put(7, 3)
        self.put(_fits(u, 12 - key, "rotation step"), 12 - key)

    def bytes(self) -> bytes:
        pad = -self.n % 8
        return (self.value << pad).to_bytes((self.n + pad) // 8, "big")


def _fits(v: int, n: int, what: str) -> int:
    if not -(1 << (n - 1)) <= v < (1 << (n - 1)):
        raise ModelError(f"{what} {v} does not fit {n} bits")
    return v


def _s16(v: int, what: str) -> int:
    return _fits(v, 16, what)


def rotation(r) -> np.ndarray:
    """FF7 bone rotation (x, y, z in 1/4096 turns) as Ry @ Rx @ Rz."""
    ax, ay, az = (v * math.tau / 4096 for v in r)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return ry @ rx @ rz


# -- the file ---------------------------------------------------------------

def _kind(sec: bytes, i: int) -> str:
    if i == 0:
        return "skeleton"
    if i == 1:
        return "settings"
    if len(sec) == 4:
        return "empty"      # an empty animation slot (zero, or junk such as 0D 0A 00 00)
    if len(sec) >= 20 and struct.unpack_from("<I", sec, 0)[0] == 0x10 and struct.unpack_from("<I", sec, 4)[0] < 16:
        return "tim"
    if len(sec) >= 16 and struct.unpack_from("<I", sec, 0)[0] == 0 and struct.unpack_from("<I", sec, 8)[0] == 12:
        try:
            Skeleton.parse(sec)
            return "weapon"
        except ModelError:
            pass
    if len(sec) >= 5:
        _, size, key = struct.unpack_from("<HHB", sec, 0)
        if key in (0, 2, 4) and 5 + size <= len(sec) <= 5 + size + 4:
            return "anim"
    return "data"


@dataclass
class BattleModel:
    name: str
    sections: list[bytes]
    skeleton: Skeleton
    kinds: list[str]
    weapons: dict[int, Skeleton] = field(default_factory=dict)   # section index -> weapon
    stream_frames: bool = False   # body clips run to the end of their stream (the KOTR knights, T138)

    @classmethod
    def parse(cls, data: bytes, name: str = "") -> "BattleModel":
        if len(data) < 8:
            raise ModelError("too short")
        n = struct.unpack_from("<I", data, 0)[0]
        if not 2 <= n <= 1024 or 4 + 4 * n > len(data):
            raise ModelError(f"bad section count {n}")
        offs = list(struct.unpack_from(f"<{n}I", data, 4))
        if offs[0] != 4 + 4 * n or offs != sorted(offs) or offs[-1] > len(data):
            raise ModelError("section offsets out of order")
        ends = offs[1:] + [len(data)]
        sections = [data[o:e] for o, e in zip(offs, ends)]
        kinds = [_kind(s, i) for i, s in enumerate(sections)]
        model = cls(name, sections, Skeleton.parse(sections[0]), kinds)
        model.weapons = {i: Skeleton.parse(s) for i, (s, k) in enumerate(zip(sections, kinds)) if k == "weapon"}
        return model

    def encode(self) -> bytes:
        sections = list(self.sections)
        sections[0] = self.skeleton.encode()
        for i, w in self.weapons.items():
            sections[i] = w.encode()
        for i, s in enumerate(sections):
            if len(s) % 4:
                sections[i] = s + b"\0" * (-len(s) % 4) if i != len(sections) - 1 else s
        out = bytearray(struct.pack("<I", len(sections)))
        pos = 4 + 4 * len(sections)
        for s in sections:
            out += struct.pack("<I", pos)
            pos += len(s)
        return bytes(out) + b"".join(sections)

    # -- parts
    @property
    def tim_index(self) -> int | None:
        return next((i for i, k in enumerate(self.kinds) if k == "tim"), None)

    def texture(self) -> tuple[Tim, int, int, int, int] | None:
        """(TIM, u offset, v offset, CLUT x, CLUT y) when the model has a
        texture (most enemies only carry a palette).

        These offsets retain the existing glTF authoring convention. For
        physical image sampling, use texture_image_offset(): the two 8bpp
        final-duel models keep a U128 page bank in their exported UVs.
        """
        i = self.tim_index
        if i is None:
            return None
        try:
            t = Tim.parse(self.sections[i])
        except (ValueError, KeyError):
            return None
        if t.clut_off is None:
            return None
        img_x, img_y = struct.unpack_from("<HH", t.blob, t.img_off - 8)
        clut_x, clut_y = struct.unpack_from("<HH", t.blob, t.clut_off - 8)
        return t, (img_x % 64) * (16 // t.bpp), img_y % 256, clut_x, clut_y

    def texture_image_offset(self) -> tuple[int, int]:
        """Native page UV origin of the TIM image, for decoded model previews.

        HICLOUD and ENEMY332 use page0xA4 (word X256) with their 8bpp image
        at X320: its first texel is U128. Zero page words on empty/quad
        groups are placeholders; the populated 8bpp page supplies the base.
        Export/import retain their established UV convention and bytes.
        """
        tex = self.texture()
        if tex is None:
            return 0, 0
        tim, du, dv, _, _ = tex
        if tim.bpp != 8:
            return du, dv
        pages = {page for sk in [self.skeleton, *self.weapons.values()]
                 for bone in sk.bones if bone.mesh is not None
                 for kind, page in zip(ORDER[:2], bone.mesh.pages[:2])
                 if page & 0x180 == 0x80 and any(p.kind == kind for p in bone.mesh.polys)}
        origins = {((page & 15) * 64, (page & 16) * 16) for page in pages}
        if len(origins) != 1:
            raise ModelError(f"{self.name}: expected one populated 8bpp texture page, found {sorted(pages)}")
        x, y = struct.unpack_from("<HH", tim.blob, tim.img_off - 8)
        px, py = origins.pop()
        return (x - px) * 2, y - py

    def weapon_list(self) -> list[int]:
        """Section indices of the weapon models, in order."""
        return sorted(self.weapons)

    def animation_slots(self) -> list[int]:
        """Section indices of the animation slots (including empty ones)."""
        end = min([i for i, k in enumerate(self.kinds) if k in ("tim", "weapon")] or [len(self.kinds)])
        return list(range(2, end))

    def animations(self) -> tuple[dict[int, Animation], dict[int, Animation], list[str]]:
        """Body animations and weapon animations by slot number (weapon slot
        k + H moves the weapon during body slot k), plus decode problems."""
        body, weapon, problems = self.clips()
        return {k: a for k, (_, a) in body.items()}, {k: a for k, (_, a) in weapon.items()}, problems

    def clips(self) -> tuple[dict[int, tuple[int, Animation]], dict[int, tuple[int, Animation]], list[str]]:
        """`animations` with each clip's section index: {slot: (section, Animation)}."""
        tracks = len(self.skeleton.bones)
        body: dict[int, tuple[int, Animation]] = {}
        weapon: dict[int, tuple[int, Animation]] = {}
        problems = []
        for slot, i in enumerate(self.animation_slots()):
            if self.kinds[i] != "anim":
                continue
            try:
                body[slot] = (i, Animation.parse(self.sections[i], tracks, to_end=self.stream_frames))
                continue
            except ModelError as e:
                err = e
            if self.weapons and tracks != 1:
                try:
                    weapon[slot] = (i, Animation.parse(self.sections[i], 1))
                    continue
                except ModelError:
                    pass
            problems.append(f"animation slot {slot}: {err}")
        if weapon:
            first = min(weapon)
            weapon = {s - first: a for s, a in weapon.items() if s - first in body}
        return body, weapon, problems


# -- glTF export --------------------------------------------------------------

C = np.diag([1.0, -1.0, -1.0])      # FF7 (Y down) <-> glTF (Y up): a 180-degree turn about X


def _to_gltf(p) -> list[float]:
    return [p[0] / SCALE, -p[1] / SCALE, -p[2] / SCALE]


def _quat(m: np.ndarray) -> list[float]:
    """Rotation matrix -> glTF quaternion (x, y, z, w)."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def _gl_rot(r) -> list[float]:
    return _quat(C @ rotation(r) @ C)


def srgb_to_linear(c: int) -> float:
    x = c / 255
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def linear_to_srgb(x: float) -> int:
    x = min(max(float(x), 0.0), 1.0)
    s = x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
    return int(round(s * 255))


class _Gltf:
    """Minimal glTF 2.0 writer: one buffer, accessors appended as needed."""

    def __init__(self):
        self.doc = {"asset": {"version": "2.0", "generator": "fs7 battlemodel"}, "scenes": [], "nodes": [],
                    "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": []}
        self.bin = bytearray()

    def view(self, data: bytes, target: int | None = None) -> int:
        self.bin += b"\0" * (-len(self.bin) % 4)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.bin += data
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, values, kind: str, ctype: int = 5126, target: int | None = 34962, minmax: bool = False) -> int:
        fmt = {5126: "f", 5123: "H", 5125: "I"}[ctype]
        flat = [x for v in values for x in (v if isinstance(v, (list, tuple)) else [v])]
        a = {"bufferView": self.view(struct.pack(f"<{len(flat)}{fmt}", *flat), target), "componentType": ctype,
             "count": len(values), "type": kind}
        if minmax:
            width = len(values[0]) if isinstance(values[0], (list, tuple)) else 1
            cols = [[v[j] if width > 1 else v for v in values] for j in range(width)]
            a["min"] = [min(c) for c in cols]
            a["max"] = [max(c) for c in cols]
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def node(self, **kw) -> int:
        self.doc["nodes"].append({k: v for k, v in kw.items() if v is not None})
        return len(self.doc["nodes"]) - 1


def _material_name(group: str, clut: int, tex) -> str:
    if group == "color":
        return "ff7_color"
    if group == "semi":
        return "ff7_color_semi"
    if tex is not None:
        row = ((clut >> 6) & 0x1FF) - tex[4]
        if (clut & 0x3F) * 16 == tex[3] and 0 <= row < max(1, tex[0].clut_h):
            return f"ff7_tex_pal{row}"
    return f"ff7_tex_clut{clut:04x}"


def _mesh_primitives(g: _Gltf, mesh: Mesh, tex, materials: dict[str, int]) -> list[dict]:
    groups: dict[str, list] = {}
    for group, clut, corners in mesh.triangles():
        groups.setdefault(_material_name(group, clut, tex), []).append(corners)
    prims = []
    for name, tris in groups.items():
        textured = name.startswith("ff7_tex")
        verts: dict[tuple, int] = {}
        pos, attr, index = [], [], []
        for corners in tris:
            for p, a in (corners[0], corners[2], corners[1]):     # clockwise FF7 -> counter-clockwise glTF
                k = (p, a)
                if k not in verts:
                    verts[k] = len(pos)
                    pos.append(_to_gltf(p))
                    if textured:
                        w, h = (tex[0].width, tex[0].height) if tex else (256, 256)
                        du, dv = (tex[1], tex[2]) if tex else (0, 0)
                        attr.append([(a[0] - du) / w, (a[1] - dv) / h])
                    else:
                        attr.append([srgb_to_linear(c) for c in a] + [1.0])
                index.append(verts[k])
        prim = {"attributes": {"POSITION": g.accessor(pos, "VEC3", minmax=True)},
                "indices": g.accessor(index, "SCALAR", 5125 if len(pos) > 0xFFFF else 5123, 34963),
                "material": materials[name], "mode": 4}
        prim["attributes"]["TEXCOORD_0" if textured else "COLOR_0"] = g.accessor(attr, "VEC2" if textured else "VEC4")
        prims.append(prim)
    return prims


def export(model: BattleModel, out: Path, weapon: int | None = 0, glb: bool = False,
           animations: bool = True) -> Path:
    """Write <out>/<NAME>.gltf (+ .bin and one PNG per palette row), or a
    .glb with everything inside. Returns the main file."""
    name = model.name or "MODEL"
    wl = model.weapon_list()
    if weapon is not None and wl and not 0 <= weapon < len(wl):
        raise ModelError(f"{name} has weapons 0-{len(wl) - 1}")
    out.mkdir(parents=True, exist_ok=True)
    g = _Gltf()
    doc = g.doc
    tex = model.texture()
    body, wanims, _ = model.animations() if animations else ({}, {}, [])
    rest = body.get(0) or (body[min(body)] if body else None)
    pos0, rots0 = rest.frames[0] if rest else ((0, 0, 0), [(0, 0, 0)] * len(model.skeleton.bones))

    # materials and textures (only those used)
    used = set()
    meshes = [model.skeleton] + ([model.weapons[wl[weapon]]] if weapon is not None and wl else [])
    for sk in meshes:
        for b in sk.bones:
            if b.mesh:
                used |= {_material_name(gr, c, tex) for gr, c, _ in b.mesh.triangles()}
    materials: dict[str, int] = {}
    for mname in sorted(used):
        mat: dict = {"name": mname, "doubleSided": False,
                     "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
        m = re.fullmatch(r"ff7_tex_pal(\d+)", mname)
        if m and tex:
            png = f"{name}-pal{m.group(1)}.png"
            img = tex[0].to_image(int(m.group(1)))
            if glb:
                import io
                buf = io.BytesIO()
                img.save(buf, "PNG")
                doc.setdefault("images", []).append({"name": png[:-4], "mimeType": "image/png",
                                                     "bufferView": g.view(buf.getvalue())})
            else:
                img.save(out / png)
                doc.setdefault("images", []).append({"name": png[:-4], "uri": png})
            doc.setdefault("samplers", [{"magFilter": 9728, "minFilter": 9728}])
            doc.setdefault("textures", []).append({"sampler": 0, "source": len(doc["images"]) - 1})
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(doc["textures"]) - 1}
            mat["alphaMode"] = "MASK"
        elif mname == "ff7_color_semi":
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, 0.5]
            mat["alphaMode"] = "BLEND"
        materials[mname] = len(doc["materials"])
        doc["materials"].append(mat)

    # skeleton
    top = g.node(name=name, children=[])
    joints = []
    for i, b in enumerate(model.skeleton.bones):
        t = _to_gltf(pos0) if i == 0 else _to_gltf((0, 0, model.skeleton.bones[b.parent].length))
        joints.append(g.node(name=f"bone{i:02d}", translation=t, rotation=_gl_rot(rots0[i]), children=[]))
        parent = top if i == 0 else joints[b.parent]
        doc["nodes"][parent]["children"].append(joints[-1])
        if b.mesh is not None and b.mesh.polys:
            doc["meshes"].append({"name": f"bone{i:02d}", "primitives": _mesh_primitives(g, b.mesh, tex, materials)})
            doc["nodes"][joints[-1]]["children"].append(g.node(name=f"bone{i:02d}_mesh", mesh=len(doc["meshes"]) - 1))
    wnode = None
    if weapon is not None and wl:
        w = model.weapons[wl[weapon]]
        wpos, wrot = wanims[0].frames[0] if 0 in wanims else ((0, 0, 0), [(0, 0, 0)])
        wnode = g.node(name=f"weapon{weapon:02d}", translation=_to_gltf(wpos), rotation=_gl_rot(wrot[0]), children=[])
        doc["nodes"][top]["children"].append(wnode)
        if w.bones[0].mesh is not None:
            doc["meshes"].append({"name": f"weapon{weapon:02d}",
                                  "primitives": _mesh_primitives(g, w.bones[0].mesh, tex, materials)})
            doc["nodes"][wnode]["children"].append(g.node(name=f"weapon{weapon:02d}_mesh", mesh=len(doc["meshes"]) - 1))
    for n in doc["nodes"]:
        if not n.get("children"):
            n.pop("children", None)
    doc["scenes"].append({"name": name, "nodes": [top]})
    doc["scene"] = 0

    # animations
    times: dict[int, int] = {}
    for slot, anim in sorted(body.items()):
        count = len(anim.frames)
        if count not in times:
            times[count] = g.accessor([f / FPS for f in range(count)], "SCALAR", target=None, minmax=True)
        samplers, channels = [], []

        def channel(node: int, path: str, values: list, kind: str):
            samplers.append({"input": times[count], "output": g.accessor(values, kind, target=None),
                             "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})

        channel(joints[0], "translation", [_to_gltf(f[0]) for f in anim.frames], "VEC3")
        for j in range(len(joints)):
            channel(joints[j], "rotation", _continuous([_gl_rot(f[1][j]) for f in anim.frames]), "VEC4")
        wa = wanims.get(slot)
        if wnode is not None and wa is not None:
            wf = [wa.frames[min(f, len(wa.frames) - 1)] for f in range(count)]
            channel(wnode, "translation", [_to_gltf(f[0]) for f in wf], "VEC3")
            channel(wnode, "rotation", _continuous([_gl_rot(f[1][0]) for f in wf]), "VEC4")
        doc.setdefault("animations", []).append({"name": f"anim{slot:02d}", "samplers": samplers, "channels": channels})

    doc["extras"] = {"fs7": {"model": name, "scale": SCALE, "fps": FPS, "weapon": weapon,
                             "note": "fs7 battlemodel export; edit meshes, keep the bone nodes (docs/FORMATS.md)"}}
    if len(model.sections) > 1 and len(model.sections[1]) >= 0x68:
        focus = model.sections[1][0x12]
        if focus < len(model.skeleton.bones):
            doc["extras"]["fs7"]["focus_bone"] = f"bone{focus:02d}"
    for key in [k for k, v in doc.items() if v == []]:
        del doc[key]
    if glb:
        g.bin += b"\0" * (-len(g.bin) % 4)
        doc["buffers"] = [{"byteLength": len(g.bin)}]
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        path = out / f"{name}.glb"
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(g.bin))
                         + struct.pack("<I4s", len(js), b"JSON") + js
                         + struct.pack("<I4s", len(g.bin), b"BIN\0") + bytes(g.bin))
        return path
    (out / f"{name}.bin").write_bytes(bytes(g.bin))
    doc["buffers"] = [{"byteLength": len(g.bin), "uri": f"{name}.bin"}]
    path = out / f"{name}.gltf"
    path.write_text(json.dumps(doc, indent=1))
    return path


def _continuous(quats: list[list[float]]) -> list[list[float]]:
    out = []
    for q in quats:
        if out and sum(a * b for a, b in zip(out[-1], q)) < 0:
            q = [-x for x in q]
        out.append(q)
    return out


# -- glTF import --------------------------------------------------------------

_CTYPE = {5120: ("b", 127), 5121: ("B", 255), 5122: ("h", 32767), 5123: ("H", 65535), 5125: ("I", None),
          5126: ("f", None)}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Gltf:
    """Just enough of a glTF 2.0 reader for meshes, nodes and images."""

    def __init__(self, path: Path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        glb_bin = None
        if raw[:4] == b"glTF":
            length = struct.unpack_from("<I", raw, 12)[0]
            self.doc = json.loads(raw[20:20 + length])
            o = 20 + length
            if o + 8 <= len(raw):
                blen = struct.unpack_from("<I", raw, o)[0]
                glb_bin = raw[o + 8:o + 8 + blen]
        else:
            self.doc = json.loads(raw)
        self.buffers = []
        for b in self.doc.get("buffers", []):
            uri = b.get("uri")
            if uri is None:
                self.buffers.append(glb_bin or b"")
            else:
                self.buffers.append(self._uri(uri))

    def _uri(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            return base64.b64decode(uri.split(",", 1)[1])
        from urllib.parse import unquote
        return (self.path.parent / unquote(uri)).read_bytes()

    def view(self, i: int) -> bytes:
        v = self.doc["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return self.buffers[v["buffer"]][o:o + v["byteLength"]]

    def accessor(self, i: int) -> list:
        a = self.doc["accessors"][i]
        if "sparse" in a:
            raise ModelError("sparse accessors are not supported (export without them)")
        fmt, norm = _CTYPE[a["componentType"]]
        width = _WIDTH[a["type"]]
        size = struct.calcsize(fmt)
        count = a["count"]
        if "bufferView" not in a:
            return [[0] * width for _ in range(count)] if width > 1 else [0] * count
        data = self.view(a["bufferView"])
        stride = self.doc["bufferViews"][a["bufferView"]].get("byteStride") or size * width
        base = a.get("byteOffset", 0)
        out = []
        for n in range(count):
            vals = struct.unpack_from(f"<{width}{fmt}", data, base + n * stride)
            if a.get("normalized") and norm:
                vals = tuple(max(v / norm, -1.0) for v in vals)
            out.append(list(vals) if width > 1 else vals[0])
        return out

    def image(self, i: int) -> Image.Image:
        import io
        img = self.doc["images"][i]
        data = self.view(img["bufferView"]) if "bufferView" in img else self._uri(img["uri"])
        return Image.open(io.BytesIO(data))

    def local(self, n: int) -> np.ndarray:
        node = self.doc["nodes"][n]
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, :3] *= np.array(node.get("scale", [1, 1, 1]))
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m


_JOINT = re.compile(r"^(bone|weapon)(\d+)$")


def _base_name(s: str) -> str:
    return re.sub(r"\.\d{3}$", "", s or "")


@dataclass
class ImportReport:
    changed: list[str] = field(default_factory=list)     # bones / weapon with new geometry
    kept: list[str] = field(default_factory=list)        # bones in the glTF whose geometry matched
    textures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    lengths: dict[str, tuple[int, int]] = field(default_factory=dict)   # boneNN: (FF7's, the file's) (T141)
    root: dict = field(default_factory=dict)             # how the clips were refitted to new lengths (refit_clips)
    weapon_attachment: dict = field(default_factory=dict)
    animations: list[str] = field(default_factory=list)
    focus_bone: tuple[int, int] | None = None

    def proportions(self) -> str:
        """One line on the bone lengths and the clips refitted to them, or ''."""
        if not self.lengths and not self.weapon_attachment and not self.animations and self.focus_bone is None:
            return ""
        r = self.root
        bits = [f"{len(self.lengths)} bone lengths from the file"] if self.lengths else []
        if r.get("body_clips"):
            lo, hi = r.get("range", (0, 0))
            bits.append(f"root {r.get('shift', 0):+d} units at rest ({lo:+d} to {hi:+d} over {r['body_clips']} "
                        "clips) to keep the feet on FF7's floor")
        if r.get("weapon_clips"):
            bits.append(f"{r['weapon_clips']} weapon clips follow the hand")
        if self.weapon_attachment:
            a = self.weapon_attachment
            bits.append(f"{a['clips']} weapon clips attached to {a['bone']} (rest offset retained)")
        if self.animations:
            bits.append("authored animations: " + ", ".join(self.animations))
        if self.focus_bone is not None:
            before, after = self.focus_bone
            bits.append(f"native focus bone{before:02d} -> bone{after:02d}")
        return "; ".join(bits)


def _material_key(name: str, tex) -> tuple[str, int]:
    """Material name -> (group, CLUT field)."""
    name = _base_name(name)
    if name == "ff7_color":
        return "color", 0
    if name == "ff7_color_semi":
        return "semi", 0
    m = re.fullmatch(r"ff7_tex_pal(\d+)", name)
    if m:
        if tex is None:
            raise ModelError(f"material {name}: the model has no texture")
        row = int(m.group(1))
        if row >= max(1, tex[0].clut_h):
            raise ModelError(f"material {name}: the texture has {tex[0].clut_h} palettes")
        return "tex", ((tex[4] + row) << 6) | (tex[3] >> 4)
    m = re.fullmatch(r"ff7_tex_clut([0-9a-f]{4})", name)
    if m:
        return "tex", int(m.group(1), 16)
    raise ModelError(f"unknown material {name!r} (use ff7_color, ff7_color_semi or ff7_tex_palN)")


def read_gltf(model: BattleModel, path) -> tuple[dict[str, list], dict[int, Image.Image], list[str]]:
    """Triangles per joint name ("bone03", "weapon00") in FF7 bone space and
    winding, the edited texture images by palette row, and warnings. `path` may
    be an open Gltf."""
    g = path if isinstance(path, Gltf) else Gltf(path)
    nodes = g.doc.get("nodes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    tex = model.texture()
    out: dict[str, list] = {}
    warnings = []
    for n, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        if _base_name(node.get("name", "")).lower().startswith("ref_"):
            continue                  # a template's reference layer (fs7 template, docs/ART.md)
        if "skin" in node:
            raise ModelError(f"node {node.get('name')}: skinned meshes are not supported; parent each part "
                             "to its boneNN node instead")
        m = np.eye(4)
        j = n
        while _JOINT.match(_base_name(nodes[j].get("name", ""))) is None:
            m = g.local(j) @ m
            if j not in parent:
                break
            j = parent[j]
        joint = _base_name(nodes[j].get("name", ""))
        if _JOINT.match(joint) is None:
            warnings.append(f"mesh node {node.get('name')!r} is not under a boneNN/weaponNN node; ignored")
            continue
        tris = out.setdefault(joint, [])
        for prim in g.doc["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ModelError(f"{node.get('name')}: only triangle primitives are supported")
            mat = g.doc["materials"][prim["material"]]["name"] if "material" in prim else "ff7_color"
            group, clut = _material_key(mat, tex)
            attrs = prim["attributes"]
            pos = g.accessor(attrs["POSITION"])
            idx = g.accessor(prim["indices"]) if "indices" in prim else list(range(len(pos)))
            pts = []
            for p in pos:
                q = m @ np.array([p[0], p[1], p[2], 1.0])
                v = [int(round(q[0] * SCALE)), int(round(-q[1] * SCALE)), int(round(-q[2] * SCALE))]
                if any(not -32768 <= c <= 32767 for c in v):
                    raise ModelError(f"{joint}: vertex {v} outside FF7's 16-bit range")
                pts.append(tuple(v))
            if group == "tex":
                if "TEXCOORD_0" not in attrs:
                    raise ModelError(f"{joint}: material {mat} needs UVs")
                w, h = (tex[0].width, tex[0].height) if tex else (256, 256)
                du, dv = (tex[1], tex[2]) if tex else (0, 0)
                uvs = []
                for u, v in g.accessor(attrs["TEXCOORD_0"]):
                    tu, tv = int(round(u * w)) + du, int(round(v * h)) + dv
                    if not (0 <= tu <= 255 and 0 <= tv <= 255):
                        warnings.append(f"{joint}: UV ({u:.3f}, {v:.3f}) is outside the texture page; clamped")
                        tu, tv = min(max(tu, 0), 255), min(max(tv, 0), 255)
                    uvs.append((tu, tv))
                attr = uvs
            else:
                if "COLOR_0" in attrs:
                    attr = [tuple(linear_to_srgb(c) for c in col[:3]) for col in g.accessor(attrs["COLOR_0"])]
                else:
                    warnings.append(f"{joint}: no vertex colours on a {mat} primitive; using grey")
                    attr = [(128, 128, 128)] * len(pts)
            mirrored = np.linalg.det(m[:3, :3]) < 0      # a negative scale flips the winding back
            for t in range(0, len(idx) - 2, 3):
                a, b, c = idx[t], idx[t + 1], idx[t + 2]
                if mirrored:
                    b, c = c, b
                # glTF counter-clockwise -> FF7 clockwise
                tris.append((group, clut, ((pts[a], attr[a]), (pts[c], attr[c]), (pts[b], attr[b]))))
    images = {}
    for mat in g.doc.get("materials", []):
        m = re.fullmatch(r"ff7_tex_pal(\d+)", _base_name(mat.get("name", "")))
        t = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if m and t is not None:
            src = g.doc["textures"][t["index"]].get("source")
            if src is not None:
                images[int(m.group(1))] = g.image(src)
    return out, images, warnings


# -- proportions: bone lengths from the glTF (T141) ----------------------------------
# Animations are rotations (plus the root's position), so a bone's length is model
# data: the s16 in its skeleton record. The exporter writes it as the translation of
# each child node, (0, 0, -length / SCALE); the importer reads it back from there.

LENGTH_RATIO = 3.0     # a bone may become at most this many times longer or shorter than FF7's
HEIGHT_RATIO = 2.0     # the rest pose's height against FF7's, either way
SMALL_BONE = 16        # units: an FF7 length this short (a joint at its parent) may change by up to 0.1 H
OFF_AXIS = 0.05        # a child joint this far off its parent's axis (of the length, at least 4 units): warned


def gltf_lengths(model: BattleModel, g: "Gltf") -> tuple[dict[int, int], list[str]]:
    """Bone number -> the length the glTF gives it (bones with a child joint in the file),
    and warnings. Raises ModelError when a bone's children disagree on where it ends."""
    nodes = g.doc.get("nodes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    num = {}
    for i, n in enumerate(nodes):
        m = _JOINT.match(_base_name(n.get("name", "")))
        if m and m.group(1) == "bone":
            num[i] = int(m.group(2))
    bones = model.skeleton.bones
    seen: dict[int, list[tuple[int, float, float]]] = {}
    for i, b in num.items():
        if not 0 < b < len(bones):
            continue
        chain = [i]
        j = parent.get(i)
        while j is not None and j not in num:
            chain.append(j)
            j = parent.get(j)
        if j is None or num[j] != bones[b].parent:
            continue                  # hierarchy changed: the build keeps FF7's (the template check says so)
        m = np.eye(4)
        for k in reversed(chain):
            m = m @ g.local(k)
        x, y, z = m[:3, 3] * SCALE
        seen.setdefault(num[j], []).append((b, -z, math.hypot(x, y)))
    out, warnings = {}, []
    for p, kids in sorted(seen.items()):
        vals = [ln for _, ln, _ in kids]
        if max(vals) - min(vals) > 2:
            raise ModelError(f"bone{p:02d}'s children start at different points ("
                             + ", ".join(f"bone{b:02d} at {ln:.0f}" for b, ln, _ in kids)
                             + " units along it): FF7 bones all start at the end of their parent, so move "
                               "them together (along the parent's axis)")
        ln = int(round(sum(vals) / len(vals)))
        off = max(o for _, _, o in kids)
        if off > max(4.0, OFF_AXIS * abs(ln)):
            warnings.append(f"bone{p:02d}'s children sit {off:.0f} units off its axis; FF7 bones only extend "
                            f"along it, so only the length ({ln}) is kept (move joints along the parent's local "
                            "axis in Blender)")
        out[p] = ln
    return out, warnings


def _rest_clip(model: BattleModel) -> tuple[tuple[int, int, int], list]:
    body, _, _ = model.animations()
    rest = body.get(0) or (body[min(body)] if body else None)
    return rest.frames[0] if rest else ((0, 0, 0), [(0, 0, 0)] * len(model.skeleton.bones))


def _posed_points(sk: Skeleton, pos, rots) -> np.ndarray:
    """Every mesh vertex of `sk` at a pose (FF7 model space); the joints if it has none."""
    mats = sk.rest(rots, pos)
    pts = [(m[:3, :3] @ np.asarray(b.mesh.vertices, float).T).T + m[:3, 3]
           for b, m in zip(sk.bones, mats) if b.mesh is not None and b.mesh.vertices]
    return np.vstack(pts) if pts else np.array([m[:3, 3] for m in mats])


def length_problems(model: BattleModel, lengths: dict[int, int]) -> list[str]:
    """Why these bone lengths are not sane for `model` (empty: fine)."""
    out = []
    bones = model.skeleton.bones
    pos, rots = _rest_clip(model)
    pts = _posed_points(model.skeleton, pos, rots)
    h = float(np.ptp(pts[:, 1])) or 1.0
    for b, ln in sorted(lengths.items()):
        old = bones[b].length
        if ln == old:
            continue
        if not -32768 <= ln <= 32767:
            out.append(f"bone{b:02d}: length {ln} is outside FF7's 16-bit range")
        elif abs(old) >= SMALL_BONE:
            if ln == 0 or (ln > 0) != (old > 0):
                out.append(f"bone{b:02d}: length {ln} points the other way from FF7's {old}")
            elif not 1 / LENGTH_RATIO <= abs(ln) / abs(old) <= LENGTH_RATIO:
                out.append(f"bone{b:02d}: length {ln} is {abs(ln) / abs(old):.2f}x FF7's {old} "
                           f"(the limit is {1 / LENGTH_RATIO:.2f}x-{LENGTH_RATIO:.0f}x)")
        elif abs(ln - old) > 0.1 * h:
            out.append(f"bone{b:02d}: FF7's joint sits at its parent ({old}); {ln} moves it more than 0.1 of "
                       f"the height ({h:.0f} units)")
    if not out:
        sk = Skeleton([replace(b, length=lengths.get(i, b.length)) for i, b in enumerate(bones)], [])
        joints = np.array([m[:3, 3] for m in sk.rest(rots, pos)])
        ref = np.array([m[:3, 3] for m in model.skeleton.rest(rots, pos)])
        hn, ho = float(np.ptp(joints[:, 1])), float(np.ptp(ref[:, 1]))
        if ho > 0 and not 1 / HEIGHT_RATIO <= hn / ho <= HEIGHT_RATIO:
            out.append(f"the skeleton stands {hn / ho:.2f}x FF7's height (the limit is "
                       f"{1 / HEIGHT_RATIO:.2f}x-{HEIGHT_RATIO:.0f}x)")
    return out


def _lowest(sk: Skeleton, g: np.ndarray) -> np.ndarray:
    """(F,) the lowest point (largest y: y is down) of `sk`'s meshes posed by bone matrices
    g (F, B, 4, 4); the lowest joint where there are no meshes."""
    rows = [(i, np.asarray(b.mesh.vertices, float)) for i, b in enumerate(sk.bones)
            if b.mesh is not None and b.mesh.vertices]
    if not rows:
        return g[:, :, 1, 3].max(1)
    out = np.full(len(g), -np.inf)
    for i, v in rows:
        y = np.einsum("fj,vj->fv", g[:, i, 1, :3], v) + g[:, i, 1, 3][:, None]
        out = np.maximum(out, y.max(1))
    return out


def refit_clips(old: BattleModel, new: BattleModel) -> dict:
    """After `new` got other bone lengths than `old`: rewrite its clips so it stays on
    the floor and holds its weapon as FF7's does. Returns what was done.

    * Feet: in every frame of every body clip the root moves up or down so the lowest
      point of the model drawn (new meshes on the new lengths) is where FF7's lowest
      point is in that frame (FF7's meshes on FF7's lengths). Standing, crouching and
      lying down keep their floor contact; a jump lifts the feet as high as FF7's.
      Root travel across the floor (x, z) is kept: an attack still has to reach its target.
    * Weapons are posed in model space by their own clips (docs/FORMATS.md), so each
      weapon clip moves with the bone that holds it (`_holding_bones`): the bone whose
      frame the weapon is most nearly fixed in, in FF7's clip; W' = W + (o' - o), its
      origin's move.
    Clips are re-encoded (Animation.encode); the game's decoder reads them the same way."""
    from .preview.model import battle_globals, battle_tracks
    body, weapon, problems = old.clips()
    parents = [b.parent if i else -1 for i, b in enumerate(old.skeleton.bones)]
    l_old = [b.length for b in old.skeleton.bones]
    l_new = [b.length for b in new.skeleton.bones]
    pos0, rots0 = _rest_clip(old)
    h = float(np.ptp(_posed_points(old.skeleton, pos0, rots0)[:, 1])) or 1.0
    out = {"shift": 0, "range": [0, 0], "body_clips": 0, "weapon_clips": 0, "hands": {}, "problems": problems}
    moved, lift = {}, []
    for slot, (i, a) in sorted(body.items()):
        pos, rot = battle_tracks(a)
        dy = _lowest(old.skeleton, battle_globals(parents, l_old, pos, rot)) - \
            _lowest(new.skeleton, battle_globals(parents, l_new, pos, rot))
        dy = np.round(dy).astype(int)
        frames = [((p[0], p[1] + int(d), p[2]), r) for (p, r), d in zip(a.frames, dy)]
        if frames != a.frames:
            new.sections[i] = Animation(a.key, frames, len(frames)).encode()
            out["body_clips"] += 1
        moved[slot] = (a, Animation(a.key, frames, len(frames)))
        lift.append(dy)
    if lift:                      # lift is in slot order; the rest pose is slot 0's (or the first) frame 0
        every = np.concatenate(lift)
        out["range"] = [int(every.min()), int(every.max())]
        out["shift"] = int(lift[0][0])
    posed, spreads = {}, {}
    for slot, (i, wa) in sorted(weapon.items()):
        a, b = moved[slot]
        pos, rot = battle_tracks(a)
        g_old = battle_globals(parents, l_old, pos, rot)
        g_new = battle_globals(parents, l_new, battle_tracks(b)[0], rot)
        k = np.minimum(np.arange(len(wa.frames)), len(a.frames) - 1)
        w = np.array([f[0] for f in wa.frames], float)
        o, r = g_old[k, :, :3, 3], g_old[k, :, :3, :3]          # (F, B, 3), (F, B, 3, 3)
        local = np.einsum("fbji,fbj->fbi", r, w[:, None, :] - o)  # the weapon's origin in each bone's frame
        spreads[slot] = np.median(np.linalg.norm(local - np.median(local, axis=0), axis=-1), axis=0)
        posed[slot] = (g_new[k, :, :3, 3], o)
    holds = _holding_bones(spreads, {slot: len(wa.frames) for slot, (_, wa) in weapon.items()}, HOLD_TOLERANCE * h)
    for slot, (i, wa) in sorted(weapon.items()):
        hold = holds[slot]
        o_new, o = posed[slot]
        d = o_new[:, hold] - o[:, hold]
        if not np.abs(d).max() >= 0.5:
            continue
        frames = [(tuple(int(round(v)) for v in np.asarray(f[0]) + dd), f[1]) for f, dd in zip(wa.frames, d)]
        new.sections[i] = Animation(wa.key, frames, len(frames)).encode()
        out["weapon_clips"] += 1
        out["hands"][slot] = {"bone": hold, "spread": round(float(spreads[slot][hold]) / h, 3)}
    return out


HOLD_TOLERANCE = 0.03   # of the model's height: how much looser than a clip's steadiest bone the usual hand may be and still hold


def _holding_bones(spreads: dict[int, np.ndarray], frames: dict[int, int], tolerance: float) -> dict[int, int]:
    """The bone that holds the weapon in each clip. `spreads[slot][bone]`: how far the weapon's origin
    strays in that bone's frame over the clip (the median distance from its median place, so the
    frames of a throw, where the weapon is drawn far off, do not count while it is held in most).

    A clip of one frame says nothing (every bone is steady in it), and in a short clip a forearm
    is as steady as the hand it carries, so the model's usual hand is found first: the bone
    steadiest in the most frames over the clips of more than one frame. A clip follows it unless
    another bone is steadier there by more than `tolerance` (the weapon changed hands)."""
    best = {}
    for slot, s in spreads.items():
        s = np.array(s, float)
        if len(s) > 1:
            s[0] = np.inf                                        # the root holds nothing in a hand
        spreads[slot], best[slot] = s, int(np.argmin(s))
    votes: dict[int, int] = {}
    for slot, b in best.items():
        if frames[slot] > 1:
            votes[b] = votes.get(b, 0) + frames[slot]
    if not votes:
        return best
    usual = max(sorted(votes), key=votes.get)
    return {slot: usual if frames[slot] <= 1 or spreads[slot][usual] <= spreads[slot][b] + tolerance else b
            for slot, b in best.items()}


def _pair(t1: tuple, t2: tuple) -> tuple | None:
    """The PSX quad (a, b, c, d) drawn as t1 = (a, b, c) and t2 = (b, d, c), if there is one."""
    for r1 in range(3):
        a, b, c = t1[r1:] + t1[:r1]
        for r2 in range(3):
            x, d, y = t2[r2:] + t2[:r2]
            if x == b and y == c:
                return (a, b, c, d)
    return None


QUAD_FOLD = math.cos(math.radians(12))      # two triangles this close to one plane may share a quad
QUAD_SLIVER = 4.0                           # model units squared: below this a triangle has no plane to speak of


def _flat_pair(t1: tuple, t2: tuple, as_given: bool = False) -> tuple | None:
    """The quad of two triangles that may be one polygon in the battle engine, larger triangle first, or None.

    The engine culls a quad by its first three corners (T232: a hole at a knee; the field engine does the same,
    T220/T224). FF7's own battle models keep to that: nearly all triangles, and their few quads flat (CLOUD 80
    quads, 4 of them folded more than 12 degrees; TIFA 156, none). So a pair is joined only if the two triangles
    lie within 12 degrees of one plane, or one of them is a sliver with no plane of its own; and the larger one
    gives the first three corners, so a sliver cannot take the visible half with it (`as_given`: two triangles
    that came in a row, an exported FF7 quad, keep their order unless the first is such a sliver)."""
    def plane(t):
        a, b, c = (np.array(p, float) for p, _ in t)
        n = np.cross(b - a, c - a)
        area = float(np.linalg.norm(n)) / 2
        return (n / (2 * area) if area > 0 else n), area

    (n1, a1), (n2, a2) = plane(t1), plane(t2)
    if min(a1, a2) >= QUAD_SLIVER and float(n1 @ n2) < QUAD_FOLD:
        return None
    if a2 > a1 and not (as_given and a1 >= QUAD_SLIVER):
        return _pair(t2, t1) or _pair(t1, t2)
    return _pair(t1, t2)


def _quads(tris: list, flat: bool = True, *, join=None) -> list[tuple[str, int, tuple]]:
    """Pair triangles (a, b, c) + (b, d, c) into PSX quads (a, b, c, d); the
    corners shared must agree on colour/UV too. Consecutive triangles first
    (an exported FF7 quad comes back as two triangles in a row), then any two
    left over with the same material that share an edge. The quad draws
    exactly those two triangles (the GPU splits it 0-1-2, 1-3-2) in 24 bytes
    instead of 40 (gouraud; textured 20 instead of 32) and one GPU packet:
    T159's 216-triangle microphone went from 4,208 to 3,632 bytes, inside
    the 4,096 the battle engine copies of an equipped weapon (`WEAPON_COPY`).
    Only flat pairs are joined (`_flat_pair`, T238): the engine culls a quad
    by its first three corners. `flat=False` joins every pair as before T238:
    `import_gltf` falls back to it for a model that would not fit its slot
    otherwise (two triangles take 40 bytes where their quad takes 24)."""
    if join is None:
        join = _flat_pair if flat else (lambda a, b, as_given=False: _pair(a, b))
    out: list = []
    i = 0
    while i < len(tris):
        g1, c1, t1 = tris[i]
        if i + 1 < len(tris) and tris[i + 1][:2] == (g1, c1):
            found = join(t1, tris[i + 1][2], as_given=True)
            if found:
                out.append((g1, c1, found))
                i += 2
                continue
        out.append((g1, c1, t1))
        i += 1
    # any two leftover triangles sharing an edge (b, c) with matching corners
    single = [k for k, x in enumerate(out) if len(x[2]) == 3]
    edges: dict[tuple, list[int]] = {}
    for k in single:
        g, c, t = out[k]
        for r in range(3):
            edges.setdefault((g, c, t[(r + 1) % 3], t[(r + 2) % 3]), []).append(k)
    gone: set[int] = set()
    for k in single:
        if k in gone:
            continue
        g, c, t2 = out[k]
        for r in range(3):
            # t2 rotated to (x, d, y) shares edge x-y with a t1 that has it as (b, c)
            x, y = t2[r], t2[(r + 2) % 3]
            mate = next((j for j in edges.get((g, c, x, y), ()) if j != k and j not in gone), None)
            if mate is None:
                continue
            quad = join(out[mate][2], t2)
            if quad is None:
                continue
            first, second = min(mate, k), max(mate, k)
            out[first] = (g, c, quad)
            gone |= {mate, k}
            out[second] = None
            break
    return [x for x in out if x is not None]


def _compact_pairs(tris, join, planes):
    """Fit tight native slots by pairing the least-connected triangles first.

    Taking an easy pair in file order can strand both of its neighbours.
    Prefer the flattest available mate when the number of choices ties.
    """
    from collections import defaultdict
    import heapq

    edges = defaultdict(list)
    mates = [dict() for _ in tris]
    for i, (group, tag, t) in enumerate(tris):
        for a, b in zip(t, t[1:] + t[:1]):
            for j in edges[group, tag, b, a]:
                u = tris[j][2]
                quad = join(t, u)
                if quad:
                    n, a2 = planes[t]
                    m, b2 = planes[u]
                    cosine = sum(x * y for x, y in zip(n, m)) / math.sqrt(a2 * b2)
                    mates[i][j] = mates[j][i] = (cosine, quad)
            edges[group, tag, a, b].append(i)
    order = [(len(m), i) for i, m in enumerate(mates) if m]
    heapq.heapify(order)
    packets = list(tris)
    while order:
        degree, i = heapq.heappop(order)
        if degree != len(mates[i]):
            continue
        j = max(mates[i], key=lambda k: (mates[i][k][0], -len(mates[k]), -k))
        a, b = sorted((i, j))
        packets[a] = (*tris[a][:2], mates[i][j][1])
        packets[b] = None
        for k in (i, j):
            for neighbour in list(mates[k]):
                del mates[neighbour][k]
                if mates[neighbour]:
                    heapq.heappush(order, (len(mates[neighbour]), neighbour))
            mates[k].clear()
    return [p for p in packets if p is not None]


def _surface_rims(tris, parity):
    """Simple directed boundary loops after propagating a consistent winding."""
    edges = Counter()
    for i, flip in parity.items():
        tri = tris[i][2][::-1] if flip else tris[i][2]
        points = [p for p, _ in tri]
        edges.update(zip(points, points[1:] + points[:1]))
    rim = [(a, b) for a, b in edges if (b, a) not in edges]
    following = dict(rim)
    if len(following) != len(rim) or set(following) != set(following.values()):
        return []
    loops = []
    while following:
        a = next(iter(following))
        loop = []
        while a in following:
            loop.append(a)
            a = following.pop(a)
        loops.append(loop)
    return loops


def _painted_strip(faces, rim, planes):
    """Untwist crossed sections of a narrow painted stroke after integer rounding."""
    from .fieldmodel.surfaces import normal

    if len(faces) < 4 or len(faces) % 2:
        return None
    points = [set(p for p, _ in face) for face in faces]
    neighbours = [[j for j, other in enumerate(points) if j != i and len(row & other) == 2]
                  for i, row in enumerate(points)]
    ends = [i for i, ns in enumerate(neighbours) if len(ns) == 1]
    if len(ends) != 2 or any(len(ns) > 2 for ns in neighbours):
        return None
    path = [ends[0]]
    while len(path) < len(faces):
        next_face = next((j for j in neighbours[path[-1]] if j not in path), None)
        if next_face is None:
            return None
        path.append(next_face)
    quads = [points[a] | points[b] for a, b in zip(path[::2], path[1::2])]
    joints = [a & b for a, b in zip(quads, quads[1:])]
    rows = [quads[0] - joints[0], *joints, quads[-1] - joints[-1]]
    if any(len(r) != 2 for r in rows) or any(len(a | b) != 4 for a, b in zip(rows, rows[1:])):
        return None
    row = list(sorted(rows[0]))
    pairs = [row]
    boundary = {frozenset((a, b)) for a, b in zip(rim, rim[1:] + rim[:1])}
    for section in rows[1:]:
        a, b = sorted(section)
        if frozenset((row[0], b)) in boundary:
            a, b = b, a
        if frozenset((row[0], a)) not in boundary or frozenset((row[1], b)) not in boundary:
            return None
        row = [a, b]
        pairs.append(row)
    pairs = np.asarray(pairs, float)
    centres = pairs.mean(1)
    span = pairs[:, 1] - pairs[:, 0]
    widths = np.linalg.norm(span, axis=1)
    if widths.max() > .25 * np.linalg.norm(centres[-1] - centres[0]):
        return None
    # Restore the transverse direction where a strip has collapsed or turned
    # inside out. Keep the artist's centreline and the local brush width.
    facing = np.sum([planes[face][0] for face in faces], axis=0)
    tangent = np.gradient(centres, axis=0)
    across = np.cross(facing, tangent)
    lengths = np.linalg.norm(across, axis=1)
    if not lengths.min():
        return None
    across = across / lengths[:, None]
    if np.sum(across * span) < 0:
        across = -across
    off = across * (widths / 2)[:, None]
    pairs = np.rint(np.stack([centres-off, centres+off], axis=1)).astype(int).tolist()
    rgb = faces[0][0][1]
    rebuilt = []
    front = None
    for (a,b), (c,d) in zip(pairs, pairs[1:]):
        for corners in ((a,b,d), (a,d,c)):
            tri = tuple((tuple(p), rgb) for p in corners)
            n = normal(*(p for p, _ in tri))
            dot = sum(x*y for x,y in zip(n,facing))
            if not dot or (front is not None and front != (dot > 0)):
                return None
            front = dot > 0
            if dot < 0:
                tri = tri[::-1]
                n = tuple(-v for v in n)
            planes[tri] = (n, sum(v*v for v in n))
            rebuilt.append(tri)
    return rebuilt


def _painted_fan(tris, parity, rim, planes):
    """Ear-clip a folded fan (e.g. an eyebrow) inside its actual painted outline."""
    from .fieldmodel.surfaces import normal

    faces = [tris[i][2] for i in parity]
    if len(rim) != len(faces) + 2 or len({rgb for tri in faces for _, rgb in tri}) != 1:
        return None
    common = set(p for p, _ in faces[0])
    for tri in faces[1:]:
        common.intersection_update(p for p, _ in tri)
    if not common:
        return _painted_strip(faces, rim, planes)
    normals = [planes[tri][0] for tri in faces]
    summed = [sum(n[k] for n in normals) for k in range(3)]
    axis = max(range(3), key=lambda k: abs(summed[k]))
    side = 1 if summed[axis] > 0 else -1
    if any(side*n[axis] <= 0 for n in normals):
        return None
    # Input triangles all face the camera, but an outside diagonal makes
    # some of them cover the same pixels twice. Compare projected areas.
    area = sum(normal(rim[0], rim[j], rim[j+1])[axis] for j in range(1, len(rim)-1))
    if not area or abs(summed[axis]) <= abs(area):
        return None
    ring = rim.copy() if area * side > 0 else rim[::-1]
    rgb = faces[0][0][1]
    painted = []
    while len(ring) > 3:
        for j, b in enumerate(ring):
            a, c = ring[j-1], ring[(j+1) % len(ring)]
            if normal(a, b, c)[axis] * side <= 0:
                continue
            if any(min(normal(x, y, p)[axis]*side for x, y in ((a,b),(b,c),(c,a))) >= 0
                   for p in ring if p not in (a,b,c)):
                continue
            painted.append(tuple((p, rgb) for p in (a,b,c)))
            ring.pop(j)
            break
        else:
            return None
    painted.append(tuple((p, rgb) for p in ring))
    # Every ear must face out of the same patch, including the last three
    # vertices of a concave outline.
    for tri in painted:
        n = normal(*(p for p, _ in tri))
        if n[axis]*side <= 0:
            return None
        planes[tri] = (n, sum(v*v for v in n))
    return painted


def _tube_volume(tris, parity, loops, planes):
    """Signed volume of an open tube, using its two planar ends as virtual caps."""
    from .fieldmodel.surfaces import normal

    if len(loops) != 2:
        return None
    caps = 0
    centres = []
    for ring in loops:
        if len(ring) < 3:
            return None
        centre = tuple(sum(p[k] for p in ring)/len(ring) for k in range(3))
        centres.append(centre)
        normals = [normal(ring[0], ring[j+1], ring[j]) for j in range(1, len(ring)-1)]
        n = tuple(map(sum, zip(*normals)))
        length = math.sqrt(sum(x*x for x in n))
        if not length or any(abs(sum((x-y)*v for x,y,v in zip(p,centre,n))) > length for p in ring):
            return None
        caps += sum(x*v for x,v in zip(ring[0],n))
    # Two coplanar rims can be the inside and outside edges of a flat annulus.
    if abs(sum((a-b)*v for a,b,v in zip(*centres,n))) <= 2*length:
        return None
    return caps + _shell_volume(tris, parity, planes)


def _shell_volume(tris, parity, planes):
    return sum((-1 if flip else 1) * sum(x*y for x, y in zip(
        tris[i][2][0][0], planes[tris[i][2]][0])) for i, flip in parity.items())


def _repair_winding(tris, planes, *, repaint=True):
    """Orient connected opaque patches in FF7 clockwise order after native rounding.

    A manifold edge must be traversed once in each direction. A closed shell
    also has a known outside (negative signed volume). For an open patch use
    the prevailing painted surface only when both area and face count agree.
    Disconnected decals and intentional back-to-back sheets keep their sides.
    """
    from collections import defaultdict

    edges = defaultdict(list)
    layers = defaultdict(list)
    point_users = defaultdict(set)
    for i, (group, _, tri) in enumerate(tris):
        points = tuple(p for p, _ in tri)
        layers[frozenset(points)].append(i)
        for point in points:
            point_users[point].add(i)
        if group == "color":
            for a, b in zip(points, points[1:] + points[:1]):
                edges[min(a, b), max(a, b)].append((i, a < b))

    graph = defaultdict(list)
    boundary = set()
    for incident in edges.values():
        if len(incident) == 2:
            (i, a), (j, b) = incident
            graph[i].append((j, a == b))
            graph[j].append((i, a == b))
        else:
            boundary.update(i for i, _ in incident)

    result = list(tris)
    seen = set()
    for seed in graph:
        if seed in seen:
            continue
        parity = {seed: False}
        stack = [seed]
        consistent = True
        while stack:
            i = stack.pop()
            for j, same in graph[i]:
                reverse = parity[i] ^ same
                if j in parity:
                    consistent &= parity[j] == reverse
                else:
                    parity[j] = reverse
                    stack.append(j)
        seen.update(parity)
        if not consistent or len(parity) < 3:
            continue
        volume = None
        if boundary.isdisjoint(parity):
            volume = _shell_volume(tris, parity, planes)
        elif any(parity.values()):
            rims = _surface_rims(tris, parity)
            if repaint and len(rims) == 1 and all(point_users[p].issubset(parity) for p in rims[0]):
                painted = _painted_fan(tris, parity, rims[0], planes)
                if painted:
                    for i, tri in zip(sorted(parity), painted):
                        result[i] = (*tris[i][:2], tri)
                    continue
            volume = _tube_volume(tris, parity, rims, planes)
        if volume is not None:
            if not volume:
                continue
            invert = volume > 0
        else:
            count = sum(parity.values())
            if count in (0, len(parity)) or 2 * count == len(parity):
                continue
            invert = 2 * count > len(parity)
            # On an open sheet a crease can also be an intentionally turned
            # flap. Only repair a minority surrounded by a clear majority.
            area = [0., 0.]
            for i, reverse in parity.items():
                area[reverse ^ invert] += math.sqrt(planes[tris[i][2]][1])
            if area[1] >= area[0] or min(count, len(parity) - count) * 3 > len(parity):
                continue
        for i, reverse in parity.items():
            if reverse == invert:
                continue
            tri = tris[i][2]
            n, _ = planes[tri]
            for j in layers[frozenset(p for p, _ in tri)]:
                group, tag, corners = tris[j]
                m, size = planes[corners]
                if j != i and (group != "tex" or m != n):
                    continue
                flipped = (corners[0], corners[2], corners[1])
                result[j] = (group, tag, flipped)
                planes[flipped] = (tuple(-x for x in m), size)
    return result


def _split_combat_edge(t, edge, c, planes):
    from .fieldmodel.surfaces import normal

    for k in range(3):
        left, right, tip = t[k:] + t[:k]
        a, b = left[0], right[0]
        if (a, b) != edge:
            continue
        ab = tuple(y - x for x, y in zip(a, b))
        frac = sum((z - x) * v for z, x, v in zip(c, a, ab)) / sum(v * v for v in ab)
        mid = (c, tuple(round(x + frac * (y - x)) for x, y in zip(left[1], right[1])))
        pieces = [(left, mid, tip), (mid, right, tip)]
        norms = [normal(*(p for p, _ in piece)) for piece in pieces]
        if all(sum(x * y for x, y in zip(n, planes[t][0])) > 0 for n in norms):
            for piece, n in zip(pieces, norms):
                planes[piece] = (n, sum(v * v for v in n))
            return pieces
    return [t]


def _stitch_combat_edges(tris, planes):
    """Split a painted edge at the same integer corner as its two neighbours."""
    from collections import defaultdict

    from .fieldmodel.surfaces import boundary_cuts

    while True:
        edges = defaultdict(list)
        outgoing = defaultdict(set)
        overlays = set()
        for i, (group, _, t) in enumerate(tris):
            if group != "color":
                overlays.add(frozenset(p for p, _ in t))
                continue
            for (a, _), (b, _) in zip(t, t[1:] + t[:1]):
                edges[a, b].append((i, a))
                outgoing[a].add(b)
        cuts = boundary_cuts(edges, outgoing)
        if not cuts:
            return tris
        out = []
        for i, (group, tag, tri) in enumerate(tris):
            parts = [tri]
            if i in cuts and frozenset(p for p, _ in tri) not in overlays:
                for edge, vertex in cuts[i].items():
                    parts = [piece for t in parts for piece in _split_combat_edge(t, edge, vertex, planes)]
            out.extend((group, tag, p) for p in parts)
        if len(out) == len(tris):
            return tris
        tris = out


def _projected_fold(area2, other2, dot):
    """Twice the maximum projected area culled incorrectly with the larger half leading."""
    return math.sqrt(max(0, min(area2, other2) - max(0, dot) ** 2 / max(area2, other2)))


def _combat_packets(tris, min_cos, max_fold_area=math.inf):
    """Pack authored geometry after integer rounding, before FF7 sorts and culls it."""
    from .fieldmodel.surfaces import normal

    def footprint(t):
        points = tuple(p for p, _ in t)
        return min(points, points[1:] + points[:1], points[2:] + points[:2])

    opaque = set()
    visible = []
    planes = {}
    for group, tag, t in tris:
        n = normal(*(p for p, _ in t))
        if not any(n):
            continue
        key = footprint(t)
        if group == "color":
            # Two opaque surfaces on the same pixels compete in the ordering
            # table. Keep the author's first surface (drawn last on a depth tie).
            if key in opaque:
                continue
            opaque.add(key)
        planes[t] = (n, sum(v * v for v in n))
        visible.append((group, tag, t))
    if not visible:
        return tris[:1]   # authored empty-bone marker, including its vertex

    visible = _stitch_combat_edges(_repair_winding(visible, planes), planes)

    def join(a, b, as_given=False):
        quad = _pair(a, b)
        if quad is None:
            return None
        n, area = planes[a]
        m, other = planes[b]
        cosine = sum(x * y for x, y in zip(n, m))
        if cosine <= 0 or cosine < min_cos * math.sqrt(area * other):
            return None
        if max_fold_area < math.inf and _projected_fold(area, other, cosine) > 2 * max_fold_area:
            return None
        # Both layers of a face must use the same plane for back-face tests.
        if other > area or (area == other and quad[3][0] < quad[0][0]):
            return quad[::-1]
        return quad

    packets = _quads(visible, join=join)
    if min_cos < QUAD_FOLD:
        compact = _compact_pairs(visible, join, planes)
        if len(compact) < len(packets):
            packets = compact
    if not any(group == "tex" for group, _, _ in visible):
        return packets
    # Matching eye/mouth cutouts and their skin must sort at the same
    # depth. Only split a quad if the other layer took a different mate.
    halves = []
    layers = {}
    for group, _, corners in packets:
        pairs = [corners[:3]]
        if len(corners) == 4:
            pairs.append((corners[1], corners[3], corners[2]))
        halves.append(pairs)
        shape = frozenset(map(footprint, pairs))
        if group in ("color", "tex"):
            for key in shape:
                layers.setdefault((group, key), set()).add(shape)
    out = []
    for packet, pairs in zip(packets, halves):
        group, tag, corners = packet
        if len(corners) == 4 and group in ("color", "tex"):
            shape = frozenset(map(footprint, pairs))
            across = "tex" if group == "color" else "color"
            if any(layers.get((across, key), set()) - {shape} for key in shape):
                out.extend((group, tag, t) for t in pairs)
                continue
        out.append(packet)
    return out


def build_mesh(tris: list, like: Mesh | None, flat: bool = True, *, min_cos=None, max_fold_area=math.inf) -> Mesh:
    """FF7 mesh from triangles (group, CLUT, corners); page fields and the
    fixed per-polygon words come from the mesh it replaces."""
    verts: dict[tuple, int] = {}
    polys = []
    tt_extra = Counter(p.extra for p in (like.polys if like else []) if p.kind == "tt").most_common(1)
    tq_extra = Counter(p.extra for p in (like.polys if like else []) if p.kind == "tq").most_common(1)
    for group, clut, corners in (_quads(tris, flat) if min_cos is None else _combat_packets(tris, min_cos, max_fold_area)):
        v = []
        for p, _ in corners:
            if p not in verts:
                verts[p] = len(verts)
            v.append(verts[p])
        attrs = tuple(a for _, a in corners)
        quad = len(corners) == 4
        if group == "tex":
            kind = "tq" if quad else "tt"
            extra = (tq_extra or [(0x80,)])[0][0] if quad else (tt_extra or [(0x80,)])[0][0]
            polys.append(Poly(kind, tuple(v), uv=attrs, clut=clut, extra=extra))
        else:
            code = (0x38 if quad else 0x30) | (2 if group == "semi" else 0)
            polys.append(Poly("cq" if quad else "ct", tuple(v), rgb=attrs, code=code))
    pages = like.pages if like else (0x25, 0, 0, 0)
    return Mesh(list(verts), polys, pages)


def _ultima_weapon_mesh(mesh: Mesh, original: Mesh) -> Mesh:
    """Cloud's HP effect edits fixed offsets in this one weapon's native polygon groups."""
    triangles = [p for p in mesh.polys if p.kind == "ct"]
    quads = [p for p in mesh.polys if p.kind == "cq"]
    quad_count = sum(p.kind == "cq" for p in original.polys)
    triangle_count = len(original.polys) - quad_count
    if (len(mesh.vertices) > len(original.vertices) or len(triangles) + len(quads) != len(mesh.polys)
            or len(quads) < quad_count or len(triangles) + 2 * (len(quads) - quad_count) != triangle_count):
        raise ModelError(f"weapon15: Ultima Weapon's HP effect needs {triangle_count} coloured triangles, "
                         f"{quad_count} coloured quads and at most {len(original.vertices)} vertices")

    # Split spare quads along their drawn diagonal. Keep the original group
    # starts and GPU command bytes, including the HP-dependent transparent faces.
    for quad in quads[quad_count:]:
        for corners in ((0, 1, 2), (1, 3, 2)):
            triangles.append(Poly("ct", tuple(quad.v[i] for i in corners), rgb=tuple(quad.rgb[i] for i in corners)))
    packets = [replace(template, v=face.v, rgb=face.rgb)
               for template, face in zip(original.polys, triangles + quads[:quad_count], strict=True)]
    vertices = mesh.vertices + [mesh.vertices[-1]] * (len(original.vertices) - len(mesh.vertices))
    return Mesh(vertices, packets, original.pages)


def _weapon_attachment_offset(model: BattleModel, bone: int) -> np.ndarray:
    """Keep the rest-frame placement shared by stored and limit weapon clips."""
    from .preview.model import battle_globals, battle_tracks
    body, weapon, problems = model.clips()
    if problems or not model.weapons or not body or set(body) != set(weapon):
        raise ModelError("weapon attachment needs a decoded weapon clip for every stored body clip")
    if not 0 <= bone < len(model.skeleton.bones):
        raise ModelError(f"weapon attachment bone{bone:02d} is outside the skeleton")
    if any(len(body[s][1].frames) != len(a.frames) for s, (_, a) in weapon.items()):
        raise ModelError("weapon attachment needs matching body/weapon frame counts")
    parents = [b.parent if i else -1 for i, b in enumerate(model.skeleton.bones)]
    lengths = [b.length for b in model.skeleton.bones]
    rest = 0 if 0 in body else min(body)
    pos, rot = battle_tracks(body[rest][1])
    head = battle_globals(parents, lengths, pos[:1], rot[:1])[0, bone]
    wp, wr = weapon[rest][1].frames[0]
    wm = np.eye(4)
    wm[:3, :3], wm[:3, 3] = rotation(wr[0]), wp
    return np.linalg.inv(head) @ wm


def _attached_weapon_clip(model: BattleModel, bone: int, body: Animation,
                          offset: np.ndarray, key: int = 0) -> bytes:
    """Encode a rigid attachment, quantized to the requested supported key."""
    from .preview.model import battle_globals, battle_tracks
    parents = [b.parent if i else -1 for i, b in enumerate(model.skeleton.bones)]
    lengths = [b.length for b in model.skeleton.bones]
    pos, rot = battle_tracks(body)
    matrices = battle_globals(parents, lengths, pos, rot)[:, bone] @ offset
    frames = []
    step = 1 << key
    for mat in matrices:
        r = mat[:3, :3]
        x = math.asin(float(np.clip(-r[1, 2], -1, 1)))
        if abs(math.cos(x)) > 1e-7:
            y, z = math.atan2(r[0, 2], r[2, 2]), math.atan2(r[1, 0], r[1, 1])
        else:
            y, z = math.atan2(-r[2, 0], r[0, 0]), 0.0
        angles = tuple((round(a * 4096 / math.tau / step) * step + 2048) % 4096 - 2048
                       for a in (x, y, z))
        if frames:
            previous = frames[-1][1][0]
            angles = tuple(p + (a - p + 2048) % 4096 - 2048 for a, p in zip(angles, previous))
        frames.append((tuple(round(float(v)) for v in mat[:3, 3]), [angles]))
    return Animation(key, frames, len(frames)).encode()


def attach_weapon_clips(model: BattleModel, bone: int) -> dict:
    """Retarget stored clips; disc callers also apply weapon_limit_patches."""
    offset = _weapon_attachment_offset(model, bone)
    body, weapon, _ = model.clips()
    replacements = {section: _attached_weapon_clip(model, bone, body[slot][1], offset)
                    for slot, (section, _) in weapon.items()}
    for section, raw in replacements.items():
        model.sections[section] = raw
    return {"bone": f"bone{bone:02d}", "clips": len(replacements)}


# USA RED13 limit overlays: body offset/size, weapon offset/capacity, frames,
# SHA256 of the body stream. The executable and all non-weapon bytes stay put.
# Sled Fang and Blood Fang share SLDFANG; Lunatic High and Cosmo share a clip.
_RED13_LIMIT_CLIPS = {
    "SLDFANG": [
        (38168, 4394, 51636, 210, 48,
         "7f8ebd8251b5a9508009b03695d1a39f2efc4c81e4f9ec285df5d187f5e52d41"),
        (42564, 4174, 51848, 162, 25,
         "b87c2a4397b085b6fa5f55e1337cf40741dd9f14a1ea6966659a8736e4a20e8b"),
        (46740, 697, 52012, 37, 5,
         "066b247e69e60773faa529cad16210e990a770a87ee735469fd1d5b752524080"),
        (47440, 1950, 52052, 107, 12,
         "737117837d8a358fef7c3f41f5a390793b98235d4c8d073207408fd6d216dfc6"),
        (49392, 2231, 52160, 110, 12,
         "2e2c3dc149625df9f16d569b0e43aab9c54e41d869e0660ffd754dbc684b3cd2"),
    ],
    "LUNATIC": [
        (104228, 2986, 107244, 184, 29,
         "ea5419c5976c7a129fba70d0eb99a08fbfc0156f3631b641629501dd0935a36e"),
    ],
    "SDUST": [
        (31300, 2946, 36964, 138, 29,
         "df036d08178abb629f17b937566caa27082e72c76ac16c5f9b010977fdc72fde"),
        (34248, 1457, 37104, 93, 13,
         "fa61514bfbc3a973927cfae9971d28087fe4b9db75499811cdbc491e6dfb9b8e"),
        (35708, 1234, 37200, 60, 8,
         "8a646dcb0b5c2bd70502a4ecff9a526466279ac86e9245f6b320dbb5b0d53d67"),
    ],
    "COSMO": [
        (179200, 2986, 182216, 184, 29,
         "ea5419c5976c7a129fba70d0eb99a08fbfc0156f3631b641629501dd0935a36e"),
    ],
    "HMOON": [
        (103448, 2420, 111936, 100, 21,
         "b432f7f1ef968863ea7cad65b4edb33016540f18b4b2905b11419df08a7869c5"),
        (105868, 6042, 112036, 343, 45,
         "393aea093336863b3e9e407f3ca004aa5a00ea21ca4cdc03fd382ff0832834bf"),
    ],
    "ERAVE": [
        (114104, 20808, 134940, 1031, 126,
         "db07cc043f513ab4e309385211cf5f340a939d46d112aa42eaf2d7f437c63fd0"),
    ],
}


def weapon_limit_patches(disc, model: BattleModel, report: ImportReport) -> dict[str, bytes]:
    """Prepare all limit patches before writing anything. No declaration = no reads.

    Only RED13's USA overlays are mapped. Its bone lengths must be unchanged:
    refitting the limit body clips needs separate space/ground-contact work.
    Weapon clips use key0 when it fits, otherwise key2 (at most 2/4096 turn
    error per Euler component); reject overflow rather than moving code/data.
    """
    import hashlib
    if not report.weapon_attachment or model.name != "RED13":
        return {}
    if report.lengths:
        raise ModelError("RED13 limit weapon attachment requires unchanged bone lengths")
    bone = int(report.weapon_attachment["bone"][4:])
    offset = _weapon_attachment_offset(model, bone)
    patches = {}
    for name, pairs in _RED13_LIMIT_CLIPS.items():
        path = f"MAGIC/{name}.BIN"
        original = disc.read(path)
        out = bytearray(original)
        for at, size, wat, capacity, count, digest in pairs:
            body_raw = original[at:at + size]
            if hashlib.sha256(body_raw).hexdigest() != digest or wat + capacity > len(original):
                raise ModelError(f"{path}: unrecognized limit animation layout at {at:#x}")
            body = Animation.parse(body_raw, 47)
            weapon = Animation.parse(original[wat:wat + capacity], 1)
            if len(body.frames) != count or len(weapon.frames) != count:
                raise ModelError(f"{path}: limit body/weapon frame counts differ at {wat:#x}")
            for key in (0, 2):
                raw = _attached_weapon_clip(model, bone, body, offset, key)
                if len(raw) <= capacity:
                    break
            else:
                raise ModelError(f"{path}: attached weapon at {wat:#x} needs {len(raw)} bytes; "
                                 f"capacity {capacity} at key2 precision")
            out[wat:wat + capacity] = raw.ljust(capacity, b"\0")
        if out != original:
            patches[path] = bytes(out)
    return patches


def _split_visible_folds(original, model, changed, extra_body_bytes=0):
    """Spend spare body-slot bytes on the largest culling errors at any view angle."""
    from .fieldmodel.surfaces import normal

    joints = [int(j[4:]) for j in changed if j.startswith("bone")]
    if not joints:
        return
    old, now = footprint(original), footprint(model)
    if now.role == "party":
        body_limit = max(PARTY_SLOT, old.heap)
    else:
        body_limit = old.heap
    room = min(body_limit - now.heap, max(LOAD_BUFFER, old.file) - now.file)
    room -= extra_body_bytes
    cost = 2 * SIZE["ct"] - SIZE["cq"]
    if room < cost:
        return

    span = np.ptp(_posed_points(model.skeleton, *_rest_clip(model)), axis=0).max()
    # At 120 screen pixels across the character, skip subpixel differences.
    min_area = (span / 120) ** 2
    ranked = []
    for joint in joints:
        mesh = model.skeleton.bones[joint].mesh
        if mesh is None:
            continue
        # Keep cutouts and their skin at the same ordering-table depth.
        layers = {frozenset(p for p, _ in t) for g, _, t in mesh.triangles() if g != "color"}
        for i, poly in enumerate(mesh.polys):
            if poly.kind != "cq" or poly.code in SEMI:
                continue
            a, b, c, d = (mesh.vertices[k] for k in poly.v)
            if frozenset((a, b, c)) in layers or frozenset((b, d, c)) in layers:
                continue
            n, m = normal(a, b, c), normal(b, d, c)
            first = sum(v * v for v in n)
            second = sum(v * v for v in m)
            if not first or not second:
                continue
            # With the first half edge-on, the second can still cover this
            # much area. The rigid bone's rotation cannot change the bound.
            area = .5 * _projected_fold(first, second, sum(x * y for x, y in zip(n, m)))
            if area > min_area:
                ranked.append((-area, joint, i))

    split = {(joint, i) for _, joint, i in sorted(ranked)[:room // cost]}
    for joint in sorted({j for j, _ in split}):
        mesh = model.skeleton.bones[joint].mesh
        polys = []
        for i, p in enumerate(mesh.polys):
            if (joint, i) in split:
                for order in ((0, 1, 2), (1, 3, 2)):
                    polys.append(Poly("ct", tuple(p.v[k] for k in order),
                                      rgb=tuple(p.rgb[k] for k in order), code=0x30))
            else:
                polys.append(p)
        mesh.polys = polys


def import_gltf(model: BattleModel, path: Path, lengths: bool = True, *, extra_body_bytes: int = 0) -> tuple[BattleModel, ImportReport]:
    """A copy of `model` with the geometry, textures and (T141) bone lengths of the
    glTF at `path`. Bones missing from the glTF keep their mesh; a bone whose
    triangles match the original (in any order) keeps its exact bytes. New bone
    lengths (within LENGTH_RATIO and HEIGHT_RATIO, else ModelError) go into the
    skeleton, and the clips are refitted to them (`refit_clips`).

    Fit authored packets to their native slot, relaxing the fold limit only
    as far as the file budget requires. extra_body_bytes reserves measured growth
    from scripts and clips that the caller installs after the geometry."""
    new, rep = _import_gltf(model, path, lengths)
    tight = budget_problems(model, new, extra_body_bytes=extra_body_bytes)
    if tight:
        span = np.ptp(_posed_points(new.skeleton, *_rest_clip(new)), axis=0).max()
        unit = max(1., (span / 120) ** 2)
        # Permit sharp folds on tiny facets before merging large silhouette panels.
        for pixels in (1, 2, 4, 8, 16, 32, 64, math.inf):
            other, report = _import_gltf(model, path, lengths, min_cos=0., max_fold_area=pixels * unit)
            remaining = budget_problems(model, other, extra_body_bytes=extra_body_bytes)
            if len(remaining) < len(tight):
                report.warnings.append(f"folded quads kept to fit the native slot: {tight[0]}")
                new, rep, tight = other, report, remaining
            if not tight:
                break
    if not tight:
        _split_visible_folds(model, new, rep.changed, extra_body_bytes)
    return new, rep


def _import_gltf(model: BattleModel, path: Path, lengths: bool, *,
                 min_cos: float = QUAD_FOLD, max_fold_area=math.inf) -> tuple[BattleModel, ImportReport]:
    g = Gltf(path)
    tris, images, warnings = read_gltf(model, g)
    rep = ImportReport(warnings=list(warnings))
    opts = g.doc.get("extras")
    opts = opts.get("fs7") if isinstance(opts, dict) and isinstance(opts.get("fs7"), dict) else {}
    page = opts.get("texture_page")
    if page is not None and (not isinstance(page, int) or isinstance(page, bool) or not 0 <= page <= 0xFFFF):
        raise ModelError("extras.fs7.texture_page must be a texture page word, e.g. 37 (0x25: 4bpp at VRAM x 320)")
    new = replace(model, sections=list(model.sections),
                  skeleton=Skeleton([replace(b) for b in model.skeleton.bones], list(model.skeleton.layout)),
                  weapons={i: Skeleton([replace(b) for b in w.bones], list(w.layout)) for i, w in model.weapons.items()})
    if lengths:
        found, warn = gltf_lengths(model, g)
        changed = {b: ln for b, ln in found.items() if ln != model.skeleton.bones[b].length}
        if changed:
            bad = length_problems(model, changed)
            if bad:
                raise ModelError("bone lengths out of bounds: " + "; ".join(bad[:4])
                                 + (f" (+{len(bad) - 4} more)" if len(bad) > 4 else ""))
            rep.warnings += warn
            for b, ln in changed.items():
                new.skeleton.bones[b].length = ln
            rep.lengths = {f"bone{b:02d}": (model.skeleton.bones[b].length, ln) for b, ln in sorted(changed.items())}
    wl = model.weapon_list()
    for joint, t in sorted(tris.items()):
        kind, num = _JOINT.match(joint).groups()
        num = int(num)
        if kind == "bone":
            if num >= len(new.skeleton.bones):
                raise ModelError(f"{joint}: the model has bones 0-{len(new.skeleton.bones) - 1}")
            bone = new.skeleton.bones[num]
        else:
            if num >= len(wl):
                raise ModelError(f"{joint}: the model has {len(wl)} weapons")
            bone = new.weapons[wl[num]].bones[0]
        old = bone.mesh
        if old is not None and _canonical(old.triangles()) == _canonical(t):
            rep.kept.append(joint)
            continue
        if not t and old is None:
            continue
        bone.mesh = build_mesh(t, old, min_cos=min_cos, max_fold_area=max_fold_area) if t else None
        if model.name == "CLOUD" and joint == "weapon15" and bone.mesh is not None and old is not None:
            bone.mesh = _ultima_weapon_mesh(bone.mesh, old)
        if page is not None and bone.mesh is not None and any(p.kind[0] == "t" for p in bone.mesh.polys) \
                and not (old is not None and any(p.kind[0] == "t" for p in old.polys)):
            # FF7's mesh drew no texture here, so its page word says nothing (0x20 on the limit forms: the frame
            # buffer); the textured polygons this mesh gains sample the page the glTF names (T239)
            bone.mesh.pages = (page,) + tuple(bone.mesh.pages[1:])
        rep.changed.append(joint)
    tex = model.texture()
    if images and tex is not None:
        tim = tex[0]
        blob = bytes(model.sections[model.tim_index])
        for row, img in sorted(images.items()):
            if _same_image(img, tim.to_image(row)):
                continue
            current = Tim.parse(blob)
            blob = current.import_image(img, palette=row)
            rep.textures.append(f"palette {row}")
        if len(rep.textures) > 1:
            rep.warnings.append("several palette images changed; they share pixels, the last one wins")
        new.sections[model.tim_index] = blob
    if opts.get("palette") is not None:
        if model.tim_index is None:
            raise ModelError("extras.fs7.palette: the model has no TIM section")
        new.sections[model.tim_index] = palette_only_tim(bytes(model.sections[model.tim_index]), opts["palette"])
        rep.textures.append("palette (the model has no image)")
    if rep.lengths:
        rep.root = refit_clips(model, new)
    from .fieldmodel.animation_import import import_battle
    try:
        rep.animations = import_battle(new, g)
    except ValueError as e:
        raise ModelError(f"animation import: {e}") from e
    extras = g.doc.get("extras")
    fs7 = extras.get("fs7") if isinstance(extras, dict) else None
    if isinstance(fs7, dict) and "focus_bone" in fs7:
        anchor = fs7["focus_bone"]
        if not isinstance(anchor, str) or re.fullmatch(r"bone\d{1,3}", anchor) is None:
            raise ModelError("extras.fs7.focus_bone must name a skeleton bone, e.g. bone04")
        bone = int(anchor[4:])
        if not 0 <= bone < min(256, len(new.skeleton.bones)):
            raise ModelError("extras.fs7.focus_bone is outside the native skeleton")
        if len(new.sections) < 2 or len(new.sections[1]) < 0x68:
            raise ModelError("extras.fs7.focus_bone requires a complete native settings header")
        # Attachment slot zero is read by the native camera (and shared effect
        # paths). Keep the other fifteen anchors and all scripts byte-exact.
        settings = bytearray(new.sections[1])
        if settings[0x12] != bone:
            rep.focus_bone = (settings[0x12], bone)
            settings[0x12] = bone
            new.sections[1] = bytes(settings)
    if isinstance(fs7, dict) and "weapon_attachment" in fs7:
        anchor = fs7["weapon_attachment"]
        if not isinstance(anchor, str) or re.fullmatch(r"bone\d+", anchor) is None:
            raise ModelError("extras.fs7.weapon_attachment must name a skeleton bone, e.g. bone05")
        rep.weapon_attachment = attach_weapon_clips(new, int(anchor[4:]))
    return new, rep


def palette_only_tim(sec: bytes, colours) -> bytes:
    """A palette-only TIM section (the limit forms and most enemies: a CLUT block and no picture) with its first
    palette row set to `colours`: up to 16 of [r, g, b] or [r, g, b, a], a below 128 = the PS1's transparent 0x0000.

    Such a model can still draw textured polygons: a limit form is drawn in a party member's place while that
    member's texture is in video memory, and the engine loads the form's palette over the member's
    (`extras.fs7.palette` with `extras.fs7.texture_page`; docs/FORMATS.md, T239)."""
    from .tim import from_rgba
    what = "extras.fs7.palette"
    if len(sec) < 20 or struct.unpack_from("<I", sec, 0)[0] != 0x10 or not struct.unpack_from("<I", sec, 4)[0] & 8:
        raise ModelError(f"{what}: the model's texture section is not a TIM with a palette")
    length, _, _, w, h = struct.unpack_from("<I4H", sec, 8)
    if length != 12 + 2 * w * h or len(sec) not in (8 + length, 8 + length + 12) or \
            (len(sec) == 8 + length + 12 and struct.unpack_from("<I", sec, 8 + length)[0] != 12):      # an image block of no pixels
        raise ModelError(f"{what} is for a model whose TIM is a palette without a picture; this one has a picture: "
                         "paint its ff7_tex_palN image instead")
    if not isinstance(colours, list) or not 1 <= len(colours) <= w or any(
            not isinstance(c, list) or len(c) not in (3, 4) or any(not isinstance(v, int) or isinstance(v, bool)
                                                                 or not 0 <= v <= 255 for v in c) for c in colours):
        raise ModelError(f"{what} must be 1-{w} colours, each [r, g, b] or [r, g, b, a] of 0-255")
    out = bytearray(sec)
    for i, c in enumerate(colours):
        struct.pack_into("<H", out, 20 + 2 * i, from_rgba(c[0], c[1], c[2], c[3] if len(c) == 4 else 255))
    return bytes(out)


def _same_image(a: Image.Image, b: Image.Image) -> bool:
    if a.size != b.size:
        return False
    return list(a.convert("RGBA").get_flattened_data()) == list(b.convert("RGBA").get_flattened_data())


# -- RAM and VRAM footprint (T159) --------------------------------------------
#
# BATTLE.X reads a battle model's file whole into the load buffer at
# 0x801B0000, then copies parts of it to fixed places (docs/FORMATS.md,
# "Battle models in RAM"):
#
#   party member in slot k (0x800B5C1C; ENEMY6 files whose TIM is the 17th
#   section from the end, the 16 weapons after it):
#       file[0 : TIM]                        -> 0x80103200 + k * 0xF000
#       the equipped weapon's first 0x1000   -> 0x80163F34 + k * 0x100C
#       the TIM                              -> VRAM, placed for the slot
#   enemy model j of the scene (0x800B5CD4):
#       file[0 : last section]               -> back to back from 0x80130200
#
# A weapon longer than 0x1000 bytes is cut short in RAM and its last polygons
# are read from the next slot: Jerry's 4,208-byte microphone drew the next
# member's weapon as gouraud quads whose command byte was 0x02 (a VRAM fill
# rectangle, which ignores the drawing area) and wiped the field font (T159).
# The limits below are what FF7 itself proves: a model within them uses no
# byte of RAM or VRAM that FF7's own model didn't.

LOAD_BUFFER = 161768          # FF7's largest battle model file (HICLOUD): the load buffer is proven this big
PARTY_BASE, PARTY_SLOT = 0x80103200, 0xF000
WEAPON_BASE, WEAPON_SLOT, WEAPON_COPY = 0x80163F34, 0x100C, 0x1000
ENEMY_HEAP = 0x80130200
TRIANGLE_BYTES = 26           # a gouraud triangle (20 bytes) and its share of 8-byte vertices, roughly
PACKET_BYTES = {"tt": 32, "tq": 40, "ct": 28, "cq": 36}  # GPU tag included; unlike file polygon sizes


def polygon_packet_bytes(skeleton: Skeleton) -> int:
    """Base polygon cost before culling, excluding extra passes/state packets."""
    return sum(PACKET_BYTES[p.kind] for b in skeleton.bones if b.mesh for p in b.mesh.polys)


@dataclass
class Footprint:
    """What a battle model takes in RAM and VRAM once BATTLE.X has loaded it."""
    role: str                 # "party", "enemy" or "other" (an ENEMY6 file without the party layout)
    file: int                 # decompressed bytes, all in the load buffer at once
    heap: int                 # bytes copied to the battle heap: party the body (before the TIM), enemy all
    #                           but the last section, other the whole file
    weapons: list[int] = field(default_factory=list)   # party: bytes of each of the 16 weapon sections
    tim: tuple | None = None  # (bpp, CLUT x y w h, image x y w h, bytes): the VRAM it is uploaded as
    body_packets: int = 0
    weapon_packets: list[int] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"file {self.file} bytes (load buffer: {LOAD_BUFFER})"]
        if self.role == "party":
            out.append(f"body {self.heap} bytes (party slot: {PARTY_SLOT})")
            out.append(f"weapons up to {max(self.weapons, default=0)} bytes (copied: {WEAPON_COPY})")
        elif self.role == "enemy":
            out.append(f"enemy data {self.heap} bytes (copied to the enemy heap)")
        out.append(f"base polygon packets before culling: body {self.body_packets} bytes, "
                   f"equipped weapon up to {max(self.weapon_packets, default=0)}; "
                   "the 114688-byte frame buffer also holds other actors, stage, UI and effects")
        if self.tim:
            bpp, clut, img, size = self.tim
            out.append(f"texture {bpp} bpp, image at VRAM {img[:2]} {img[2]}x{img[3]} halfwords"
                       + (f", CLUT {clut[:2]} {clut[2]}x{clut[3]}" if clut else ""))
        return out


def _tim_footprint(sec: bytes) -> tuple | None:
    try:
        t = Tim.parse(sec)
    except (ValueError, KeyError):
        return None
    clut = struct.unpack_from("<4H", t.blob, t.clut_off - 8) if t.clut_off is not None else None
    img = struct.unpack_from("<4H", t.blob, t.img_off - 8)
    return t.bpp, clut, img, len(sec)


def footprint(model: "BattleModel | bytes", name: str = "") -> Footprint:
    """The RAM and VRAM a battle model (or its decompressed file) takes in battle."""
    raw = bytes(model) if isinstance(model, (bytes, bytearray)) else model.encode()
    m = BattleModel.parse(raw, name or getattr(model, "name", ""))
    n = len(m.sections)
    offs = list(struct.unpack_from(f"<{n}I", raw, 4))
    tim_i = m.tim_index
    tim = _tim_footprint(m.sections[tim_i]) if tim_i is not None else None
    packets = {"body_packets": polygon_packet_bytes(m.skeleton),
               "weapon_packets": [polygon_packet_bytes(m.weapons[i]) for i in m.weapon_list()]}
    if not m.name.upper().startswith("ENEMY") and n >= 17 and m.kinds[n - 17] == "tim":
        ends = offs[1:] + [len(raw)]
        return Footprint("party", len(raw), offs[n - 17], [ends[i] - offs[i] for i in range(n - 16, n)], tim, **packets)
    if m.name.upper().startswith("ENEMY"):
        return Footprint("enemy", len(raw), offs[-1], [], tim, **packets)
    return Footprint("other", len(raw), len(raw), [], tim, **packets)


def _span(idx: list[int]) -> str:
    if len(idx) > 2 and idx == list(range(idx[0], idx[-1] + 1)):
        return f"weapon{idx[0]:02d}-weapon{idx[-1]:02d}"
    return ", ".join(f"weapon{i:02d}" for i in idx)


def _cut(over: int) -> str:
    return (f"cut {over} bytes: about {max(1, -(-over // TRIANGLE_BYTES))} triangles with their vertices "
            "(a gouraud triangle is 20 bytes, two that share an edge and its colours pack into a 24-byte quad, "
            "a vertex is 8)")


def budget_problems(original: "BattleModel", new: "BattleModel | bytes", *, extra_body_bytes: int = 0) -> list[str]:
    """Why `new` (an import of `original`) would use RAM or VRAM FF7's model
    doesn't: the build refuses it and `make check` (art lint) names what to
    change. Empty when it fits."""
    old, now = footprint(original), footprint(new, original.name)
    if extra_body_bytes < 0:
        raise ValueError("extra body bytes must be nonnegative")
    if extra_body_bytes:
        now = replace(now, file=now.file + extra_body_bytes, heap=now.heap + extra_body_bytes)
    out = []
    if now.tim != old.tim:
        def show(t):
            if not t:
                return "no texture"
            return (f"{t[0]} bpp, image {t[2][2]}x{t[2][3]} halfwords at {t[2][:2]}"
                    + (f", CLUT {t[1][2]}x{t[1][3]} at {t[1][:2]}" if t[1] else "") + f", {t[3]} bytes")
        out.append(f"its texture would take different VRAM than FF7's ({show(now.tim)} instead of {show(old.tim)}): "
                   "the battle engine uploads it where FF7's goes, next to the field font and window graphics; "
                   f"keep the starter's texture page ({show(old.tim)}) and its palette rows")
    room = max(LOAD_BUFFER, old.file)
    if now.file > room:
        out.append(f"the file is {now.file} bytes decompressed, its slot holds {room}: the battle load buffer "
                   f"(0x801B0000) is proven only up to FF7's largest model file (HICLOUD); {_cut(now.file - room)}")
    if old.role == "party":
        room = max(PARTY_SLOT, old.heap)       # HICLOUD's body is bigger than a slot: FF7 loads it solo
        if now.heap > room:
            out.append(f"the body (skeleton, meshes and animations: everything before the texture) is {now.heap} "
                       f"bytes, its slot holds {room}: BATTLE.X copies it to 0x80103200 + slot x 0xF000 and the "
                       f"next party member's body follows; {_cut(now.heap - room)}, or drop vertices no polygon "
                       "shares")
        big = [i for i, n in enumerate(now.weapons) if n > WEAPON_COPY]
        for size in sorted({now.weapons[i] for i in big}, reverse=True):
            idx = [i for i in big if now.weapons[i] == size]
            out.append(f"{_span(idx)} {'is' if len(idx) == 1 else 'are'} {size} bytes: BATTLE.X copies only the "
                       f"first {WEAPON_COPY} bytes of the equipped weapon (to 0x80163F34 + slot x 0x100C), so the "
                       "rest of its polygons are read from the next party member's weapon, garbage colours and GPU "
                       "commands (T159: VRAM fills that wiped the field font). Make the prop smaller: "
                       f"{_cut(size - WEAPON_COPY)} (for scale: 216 triangles paired into 108 quads take 3632 bytes)")
    elif old.role == "enemy":
        if now.heap > old.heap:
            out.append(f"the enemy data (everything before its last section) is {now.heap} bytes, its slot holds "
                       f"{old.heap}: BATTLE.X copies it into the enemy heap from 0x80130200, back to back with the "
                       "scene's other enemy models, and no room past FF7's own size is proven; "
                       f"{_cut(now.heap - old.heap)}")
    elif now.file > old.file:
        out.append(f"the file is {now.file} bytes decompressed, its slot holds {old.file}: no room past FF7's own "
                   f"size is proven for this model; {_cut(now.file - old.file)}")
    return out


# -- disc helpers -------------------------------------------------------------

def model_paths(disc) -> dict[str, str]:
    """NAME -> disc path of every battle model (ENEMY1-6, minus SEFFECT)."""
    out = {}
    for e in disc.iso.entries():
        m = re.fullmatch(r"(ENEMY\d)/(\w+)\.LZS", e.path)
        if m and m.group(2) != "SEFFECT":
            out[m.group(2)] = e.path
    return out


def resolve(disc, name: str) -> str:
    """'CLOUD', 'cloud', 'ENEMY016', '16' or 'ENEMY1/ENEMY016.LZS' -> disc path."""
    paths = model_paths(disc)
    key = name.upper().removesuffix(".LZS").rsplit("/", 1)[-1]
    if key.isdigit():
        key = f"ENEMY{int(key):03d}"
    if key not in paths:
        raise KeyError(f"no battle model {name!r} (fs7 battlemodel list)")
    return paths[key]


def load(disc, name: str) -> BattleModel:
    from . import lzss
    path = resolve(disc, name)
    return BattleModel.parse(lzss.decompress(disc.read(path)), path.rsplit("/", 1)[-1][:-4])


MOD_DIR = ("models", "battle")


def mod_models(mod: Path) -> tuple[dict[str, Path], list[str]]:
    """mod/models/battle/<NAME>/<file>.gltf|.glb -> {NAME: glTF path}."""
    root = mod.joinpath(*MOD_DIR)
    out, problems = {}, []
    if not root.exists():
        return out, problems
    for folder in sorted(p for p in root.glob("[!.]*") if p.is_dir()):
        files = sorted(list(folder.glob("[!.]*.gltf")) + list(folder.glob("[!.]*.glb")))
        if len(files) != 1:
            problems.append(f"mod/{folder.relative_to(mod).as_posix()}: needs exactly one .gltf or .glb "
                            f"(has {len(files)})")
            continue
        out[folder.name.upper()] = files[0]
    for p in sorted(root.glob("[!.]*")):
        if p.is_file() and p.name != "README.md":
            problems.append(f"mod/{p.relative_to(mod).as_posix()}: put each model in its own folder, "
                            "mod/models/battle/<NAME>/")
    return out, problems


def apply_mod(disc, mod: Path, log=print, dry_run: bool = False) -> list[str]:
    """Import every mod/models/battle/<NAME>/ glTF into its model file on
    `disc` (recompressed; Disc.replace relocates a file that grew). Returns
    problems; raises nothing for a bad model when dry_run. A model that
    would use RAM or VRAM FF7's doesn't (`budget_problems`, T159) is not
    installed: a problem for the build (`make check` reports the same in its
    art lint, so the dry run leaves it out)."""
    from . import lzss
    found, problems = mod_models(mod)
    for name, gltf in found.items():
        try:
            path = resolve(disc, name)
            data = disc.read(path)
            model = BattleModel.parse(lzss.decompress(data), name)
            new, rep = import_gltf(model, gltf)
            limits = weapon_limit_patches(disc, new, rep)
        except (KeyError, ModelError, ValueError, OSError) as e:
            problems.append(f"mod/models/battle/{name}: {e.args[0] if isinstance(e, KeyError) else e}")
            continue
        for w in rep.warnings:
            log(f"warning: {name}: {w}")
        polys = sum(len(b.mesh.polys) for b in new.skeleton.bones if b.mesh)
        if polys >= HANGS:
            log(f"warning: {name}: {polys} polygons; a solo Cloud with {HANGS} hung battle 300 (docs/FORMATS.md)")
        elif polys > BIGGEST:
            log(f"warning: {name}: {polys} polygons, more than any model in the game ({BIGGEST}); "
                "check it in battle with the full party")
        if dry_run:
            try:
                new.encode()
            except ModelError as e:
                problems.append(f"mod/models/battle/{name}: {e}")
            continue
        raw = new.encode()
        over = budget_problems(model, raw)
        if over:
            problems += [f"mod/models/battle/{name}: {p}" for p in over]
            continue
        for limit_path, limit_raw in limits.items():
            disc.replace(limit_path, limit_raw, "battle model: RED13 limit weapon attachment")
        if raw == lzss.decompress(data):
            continue
        what = []
        if rep.changed:
            what.append("geometry " + " ".join(rep.changed))
        if rep.textures:
            what.append("texture " + ", ".join(rep.textures))
        if rep.lengths or rep.weapon_attachment or rep.animations or rep.focus_bone is not None:
            what.append(rep.proportions())
        disc.replace(path, lzss.compress(raw), "battle model: " + "; ".join(what))
    return problems


def summary(model: BattleModel) -> dict:
    meshes = [b.mesh for b in model.skeleton.bones if b.mesh]
    count = Counter(p.kind for m in meshes for p in m.polys)
    body, weapon, problems = model.animations()
    tex = model.texture()
    return {"bones": len(model.skeleton.bones) - 1, "meshes": len(meshes),
            "vertices": sum(len(m.vertices) for m in meshes),
            "polygons": dict(count), "animations": len(body), "weapon_animations": len(weapon),
            "weapons": len(model.weapons),
            "texture": f"{tex[0].width}x{tex[0].height} {tex[0].bpp}bpp x{tex[0].clut_h}" if tex else None,
            "unused_bytes": sum(len(x) for k, x in model.skeleton.layout if k == "raw"),
            "problems": problems}


# -- command line (`fs7 battlemodel`) -------------------------------------------

def _enemy_names(disc) -> dict[int, set[str]]:
    from . import battle, text
    names: dict[int, set[str]] = {}
    try:
        for sc in battle.scenes(disc.read("BATTLE/SCENE.BIN"))[3:]:
            ids = [i for i in sc.enemy_ids() if i != 0xFFFF]
            for i, raw in zip(ids, sc.enemy_names()):
                names.setdefault(i, set()).add(text.decode(raw, stop_at_end=False).strip())
    except (KeyError, ValueError):
        pass
    return names


def cli(args) -> None:
    import sys

    from . import config, lzss
    from .disc import Disc
    if args.action == "try":
        from .preview.cli import run_try
        return run_try("battle", args)
    path = config.base_bin(args.disc)
    if not config.readable(path):
        sys.exit(f"fs7 battlemodel: base disc {args.disc} not readable (make discs, or the NAS is not responding)")
    disc = Disc.open(path)
    try:
        if args.action == "list":
            names = _enemy_names(disc)
            for name, p in sorted(model_paths(disc).items(), key=lambda kv: kv[1]):
                m = BattleModel.parse(lzss.decompress(disc.read(p)), name)
                meshes = [b.mesh for b in m.skeleton.bones if b.mesh]
                polys = sum(len(x.polys) for x in meshes)
                anims = sum(1 for i in m.animation_slots() if m.kinds[i] == "anim")
                tex = m.texture()
                who = ", ".join(sorted(names.get(int(name[5:]), ()))) if name[5:].isdigit() else "party/guest"
                print(f"{p:22} {len(m.skeleton.bones) - 1:3} bones {polys:5} polys {anims:3} anims "
                      f"{len(m.weapons):2} weapons {'tex ' + str(tex[0].width) + 'x' + str(tex[0].height) if tex else '':12} {who}")
            return
        if not args.names:
            sys.exit("fs7 battlemodel: name a model (CLOUD, ENEMY016, 16; `fs7 battlemodel list`)")
        for name in args.names:
            model = load(disc, name)
            if args.action == "info":
                print(f"{resolve(disc, name)}: {json.dumps(summary(model), indent=1)}")
                for i, b in enumerate(model.skeleton.bones):
                    mesh = f"{len(b.mesh.vertices):4} vertices {len(b.mesh.polys):4} polygons" if b.mesh else "joint"
                    print(f"  bone{i:02d} parent {b.parent:2} length {b.length:5}  {mesh}")
            elif args.action == "export":
                out = Path(args.out) / model.name if args.out else config.WORK / "extract" / "battle" / model.name
                weapon = args.weapon if model.weapons else None
                print(export(model, out, weapon=weapon, glb=args.glb))
            elif args.action == "import":
                gltf = Path(args.gltf) if args.gltf else None
                if gltf is None:
                    found, _ = mod_models(config.MOD)
                    gltf = found.get(model.name)
                    if gltf is None:
                        sys.exit(f"fs7 battlemodel: no mod/models/battle/{model.name}/ (or pass --gltf)")
                new, rep = import_gltf(model, gltf)
                raw = new.encode()
                original = disc.read(resolve(disc, name))
                packed = original if raw == lzss.decompress(original) else lzss.compress(raw)
                print(f"{model.name}: geometry changed in {' '.join(rep.changed) or 'nothing'}; "
                      f"{len(rep.kept)} bones unchanged; textures {', '.join(rep.textures) or 'unchanged'}")
                if rep.animations:
                    print("authored animations: " + ", ".join(rep.animations))
                if rep.lengths:
                    print(f"proportions: {rep.proportions()}: "
                          + ", ".join(f"{k} {a}->{b}" for k, (a, b) in rep.lengths.items()))
                for w in rep.warnings:
                    print(f"warning: {w}")
                print(f"decompressed {len(model.encode())} -> {len(raw)} bytes, "
                      f"on disc {len(original)} -> {len(packed)} bytes"
                      + (" (identical)" if packed == original else ""))
                print("in battle: " + "; ".join(footprint(raw, model.name).lines()))
                over = budget_problems(model, raw)
                for p in over:
                    print(f"REFUSED: {p}")
                if over:
                    sys.exit(1)
                if args.out:
                    Path(args.out).write_bytes(packed)
                    print(f"wrote {args.out}")
    except (KeyError, ModelError) as e:
        sys.exit(f"fs7 battlemodel: {e.args[0] if isinstance(e, KeyError) else e}")
    finally:
        disc.close()

"""Field IDs, map names and warp entry points.

FIELD/FIELD.BIN is the field module: an 8-byte header (u32 raw size, u32
unknown) followed by gzip data. Inside it, at TABLE_OFFSET, is the file
table the game really uses: for each field ID three (u32 LBA, u32 size)
records for its .DAT, .MIM and .BSX. The ISO 9660 directory is not consulted.

Warp entry points come from three places, in this order per map (so a
map's first entry, the one scenarios and warps use, is stable):

* "mapjump": MAPJUMP (opcode 0x60) instructions in every field script. A
  candidate is accepted only if its (x, y) lies inside the named walkmesh
  triangle of the destination map, which rules out false hits on data that
  merely contains the byte 0x60.
* "gateway": the 12 gateways of DAT section 5 (triggers), the exits the
  player walks through (T010). Each names the destination field, x, y,
  walkmesh triangle and direction; all of them land inside their triangle on
  all three discs (field ids below 64 are world-map exits and are skipped).
* "walkmesh": maps nothing leads to (debug rooms, story-only flashbacks)
  get the centre of walkmesh triangle 0, so every map can be warped to.

`pc_characters` lists the characters a map has a player entity for (the PC
opcode in an entity's script 0): the ones that can lead there (T087,
fs7.emu.leader).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import asdict, dataclass, field as dataclass_field

from .field import FieldDat, u16, u32
from .iso9660 import Iso

TABLE_OFFSET = 239032
MAPJUMP = 0x60
PC = 0xA0                 # PC <character>: this entity is that character's player entity
GATEWAYS = 0x38           # section 5: 12 gateways of 24 bytes from here
GATEWAY_SIZE = 24
NO_GATEWAY = 0x7FFF
WORLD_MAP_IDS = 64        # destination ids below this are world-map exits


def field_module(iso: Iso) -> bytes:
    blob = iso.read(iso.find("FIELD/FIELD.BIN"))
    return zlib.decompressobj(31).decompress(blob[8:])


def field_table(iso: Iso) -> dict[int, dict]:
    """field id -> {"name", "dat": (lba, size), "mim": ..., "bsx": ...}"""
    module = field_module(iso)
    by_lba = {e.lba: e for e in iso.entries() if e.path.startswith("FIELD/")}
    out = {}
    fid = 0
    while True:
        rec = TABLE_OFFSET + 24 * fid
        if rec + 24 > len(module):
            break
        parts = [(u32(module, rec + 8 * k), u32(module, rec + 8 * k + 4)) for k in range(3)]
        dat = by_lba.get(parts[0][0])
        if dat is None or not dat.path.endswith(".DAT"):
            if fid > 1000:
                break
            fid += 1
            continue
        out[fid] = {"name": dat.path[6:-4], "dat": parts[0], "mim": parts[1], "bsx": parts[2]}
        fid += 1
    return out


def walkmesh(f: FieldDat) -> list[tuple[tuple[int, int], ...]]:
    w = f.sections[1]
    n = u32(w, 0)
    tris = []
    for t in range(n):
        base = 4 + 24 * t
        verts = []
        for v in range(3):
            o = base + 8 * v
            verts.append((int.from_bytes(w[o:o + 2], "little", signed=True),
                          int.from_bytes(w[o + 2:o + 4], "little", signed=True)))
        tris.append(tuple(verts))
    return tris


def _inside(p, tri) -> bool:
    (x, y) = p
    def cross(a, b):
        return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
    c1, c2, c3 = cross(tri[0], tri[1]), cross(tri[1], tri[2]), cross(tri[2], tri[0])
    return (c1 >= 0 and c2 >= 0 and c3 >= 0) or (c1 <= 0 and c2 <= 0 and c3 <= 0)


@dataclass
class Entry:
    field_id: int
    field: str
    x: int
    y: int
    triangle: int
    direction: int
    source: str
    kind: str = "mapjump"          # mapjump | gateway | walkmesh (see the module docstring)

    # Other source maps can share this exact landing with a different facing.
    also_from: dict[str, int] = dataclass_field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Gateway:
    """One exit of DAT section 5: the line the player crosses (two x, y, z
    points) and where it leads (field, x, y, walkmesh triangle, direction)."""
    index: int
    line: tuple[tuple[int, int, int], tuple[int, int, int]]
    field_id: int
    x: int
    y: int
    triangle: int
    direction: int


def gateways(f: FieldDat) -> list[Gateway]:
    """The used gateways of a map (section 5; 0x7FFF = unused slot). Layout
    as the PC .INF: name[9], control, camera, ranges ... then at 0x38 twelve
    records of s16 line[2][3], s16 x, y, u16 triangle, u16 field, u8
    direction x 4 (all four equal)."""
    s = f.sections[4]
    out = []
    for g in range(12):
        o = GATEWAYS + GATEWAY_SIZE * g
        if o + GATEWAY_SIZE > len(s):
            break
        v = struct.unpack_from("<6h2hHH4B", s, o)
        if v[9] == NO_GATEWAY:
            continue
        out.append(Gateway(g, (tuple(v[0:3]), tuple(v[3:6])), v[9], v[6], v[7], v[8], v[10]))
    return out


def script0_ranges(s: bytes) -> list[tuple[int, int]]:
    """(start, end) of every entity's script 0 in section 1."""
    t = 32 + 8 * s[2] + 4 * u16(s, 6)
    starts = sorted({u16(s, t + 64 * e + 2 * k) for e in range(s[2]) for k in range(32)})
    out = []
    for e in range(s[2]):
        a = u16(s, t + 64 * e)
        b = next((x for x in starts if x > a), len(s))
        out.append((a, b))
    return out


def pc_characters(f: FieldDat) -> dict[int, int]:
    """character id -> entity index, for every PC opcode in an entity's
    script 0 (where FF7 puts it): the characters that can lead on this map."""
    from .dialog import instruction_length
    s = f.script
    out: dict[int, int] = {}
    try:
        ranges = script0_ranges(s)
    except IndexError:
        return out
    for e, (a, b) in enumerate(ranges):
        o = a
        while o < min(b, len(s)):
            n = instruction_length(s, o)
            if n <= 0:
                break
            if s[o] == PC and o + 1 < len(s):
                out.setdefault(s[o + 1], e)
            o += n
    return out


def load_fields(iso: Iso, table: dict[int, dict]) -> dict[int, FieldDat]:
    fields: dict[int, FieldDat] = {}
    for fid, info in table.items():
        lba, size = info["dat"]
        try:
            fields[fid] = FieldDat.from_file(iso.image.read_form1(lba, size))
        except ValueError:
            pass
    return fields


def harvest_entries(iso: Iso, table: dict[int, dict] | None = None,
                    fields: dict[int, FieldDat] | None = None) -> dict[int, list[Entry]]:
    """field id -> entry points: MAPJUMP targets first, then section 5
    gateways, then (for a map with neither) the middle of triangle 0."""
    table = table or field_table(iso)
    fields = fields if fields is not None else load_fields(iso, table)
    meshes = {fid: walkmesh(f) for fid, f in fields.items()}
    entries: dict[int, list[Entry]] = {}
    def add(entry: Entry) -> None:
        bucket = entries.setdefault(entry.field_id, [])
        for existing in bucket:
            if (existing.x, existing.y, existing.triangle) == (entry.x, entry.y, entry.triangle):
                if existing.source != entry.source:
                    existing.also_from.setdefault(entry.source, entry.direction)
                return
        bucket.append(entry)

    for fid, f in fields.items():
        s = f.script
        code_end = u16(s, 4)
        for o in range(32, code_end - 9):
            if s[o] != MAPJUMP:
                continue
            target = u16(s, o + 1)
            mesh = meshes.get(target)
            if not mesh:
                continue
            x = int.from_bytes(s[o + 3:o + 5], "little", signed=True)
            y = int.from_bytes(s[o + 5:o + 7], "little", signed=True)
            tri = u16(s, o + 7)
            if tri >= len(mesh) or not _inside((x, y), mesh[tri]):
                continue
            e = Entry(target, table[target]["name"], x, y, tri, s[o + 9], table[fid]["name"])
            add(e)
    for fid, f in sorted(fields.items()):
        for g in gateways(f):
            mesh = meshes.get(g.field_id)
            if g.field_id < WORLD_MAP_IDS or not mesh or not 0 <= g.triangle < len(mesh) \
                    or not _inside((g.x, g.y), mesh[g.triangle]):
                continue
            e = Entry(g.field_id, table[g.field_id]["name"], g.x, g.y, g.triangle, g.direction,
                      table[fid]["name"], "gateway")
            add(e)
    for fid in sorted(fields):
        if entries.get(fid) or not meshes.get(fid) or fid == 0:    # 0 = DUMMY: a black screen
            continue
        tri = meshes[fid][0]
        entries[fid] = [Entry(fid, table[fid]["name"], sum(v[0] for v in tri) // 3, sum(v[1] for v in tri) // 3,
                              0, 0, "", "walkmesh")]
    return entries


def mapjump(entry: Entry) -> bytes:
    return (bytes([MAPJUMP]) + entry.field_id.to_bytes(2, "little")
            + entry.x.to_bytes(2, "little", signed=True)
            + entry.y.to_bytes(2, "little", signed=True)
            + entry.triangle.to_bytes(2, "little") + bytes([entry.direction & 0xFF]))

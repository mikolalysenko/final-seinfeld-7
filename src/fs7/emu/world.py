"""The world map in the emulator (T342): where the leader is, what ground he stands on, walking
him there with the pad, and random battles on the way (docs/FORMATS.md "World map").

Found with the headless driver on FF7's layout (disc 1):

* A field jump to ids 1-64 (MAPJUMP, `ram.jump_request`) lands on the world map at
  WORLD/FIELD.TBL's entry for that id. On that path the module byte keeps reading 7 and the field's request
  byte 1 while it runs; the field id byte changes as the leader moves.
* The active world-map position is s32 x at 0x80109D44 and z at +8, on foot or mounted: a mesh is 8192 units
  square, a block 4 x 4 meshes, the map 9 x 7 blocks (294,912 x 229,376). Up on the pad is -z,
  right is +x, with the camera FF7 starts with.
* WORLD/WM0.MAP: 63 blocks of 0xB800 bytes (then 6 replacement blocks), each 16 LZSS meshes:
  u16 triangles, u16 vertices; 12-byte triangles (3 vertex indices, walkmap type in the low 5
  bits of byte 3, UVs, texture); 8-byte vertices (s16 x, y, z, pad, relative to the mesh), then
  normals. Walkmap type 1 is forest, 0x19 jungle (`TYPES`).
* A random battle overwrites the world map's memory: the position reads 0 or garbage until the
  map is back. The battle id is at fs7.emu.battle.BATTLE_ID, as for a field battle. The field id
  byte is not 1-64 while the leader walks (it follows the area: 39 by Kalm, 69 by Junon).
* The forest's Mystery Ninja (battles 268-279, by party level from a table at 0x800BD948) is
  rolled in WORLD.BIN at file offset 0x17E40 on forest and jungle ground only while B3[0x85]
  bit 0 is set (savemap +0xD29), with a per-region chance (Junon's area 32/256). Field scripts
  set and clear that bit (PSDUN_1, JUMIN, SHPIN_2, COS_BTM, YOUGAN2); docs/KRAMER_SWAP.md.
"""

from __future__ import annotations

import math
import random
import struct

from .. import worldtext
from . import ram as R

WORLD_MESSAGES = 0x800A0000 + worldtext.TABLE
POS = 0x80109D44                 # s32 x, then (+8) s32 z of the leader
MESH = 8192
BLOCK = 4 * MESH
SIZE = (9 * BLOCK, 7 * BLOCK)
TYPES = ["grass", "forest", "mountain", "sea", "river crossing", "river", "water", "swamp", "desert",
         "wasteland", "snow", "riverside", "cliff", "corel bridge", "wutai bridge", "unused 15", "hill side",
         "beach", "sub pen", "canyon", "mountain pass", "unknown 21", "waterfall", "unused 23",
         "gold saucer desert", "jungle", "sea 2", "northern cave", "gold saucer border", "bridgehead",
         "back entrance", "unused 31"]
_MESHES: dict[str, list] = {}


def triangles(image) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """Every walkable triangle of WM0.MAP on this image: (walkmap type, block, corners in world x, z)."""
    from .. import lzss
    from ..disc import Disc
    key = str(image)
    if key not in _MESHES:
        path = str(image)
        if path.endswith(".cue"):
            path = path[:-4] + ".bin"
        d = Disc.open(path)
        try:
            raw = d.read("WORLD/WM0.MAP")
        finally:
            d.close()
        out = []
        for bi in range(63):
            blk = raw[bi * 0xB800:(bi + 1) * 0xB800]
            bx, bz = bi % 9, bi // 9
            for mi, o in enumerate(struct.unpack("<16I", blk[:64])):
                n = struct.unpack_from("<I", blk, o)[0]
                mesh = lzss.decompress(blk[o:o + 4 + n])
                nt, nv = struct.unpack_from("<HH", mesh)
                vb = 4 + 12 * nt
                ox, oz = bx * BLOCK + (mi % 4) * MESH, bz * BLOCK + (mi // 4) * MESH
                vs = [struct.unpack_from("<hhh", mesh, vb + 8 * i) for i in range(nv)]
                for t in range(nt):
                    a, b, c, ty = mesh[4 + 12 * t:8 + 12 * t]
                    out.append((ty & 0x1F, bi, [(ox + vs[v][0], oz + vs[v][2]) for v in (a, b, c)]))
        _MESHES[key] = out
    return _MESHES[key]


def _inside(p, tri) -> bool:
    def d(a, b, c):
        return (a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1])
    d1, d2, d3 = d(p, tri[0], tri[1]), d(p, tri[1], tri[2]), d(p, tri[2], tri[0])
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


def terrain(image, p) -> str | None:
    """The walkmap type under world point p = (x, z), or None off the map."""
    if not (0 <= p[0] < SIZE[0] and 0 <= p[1] < SIZE[1]):
        return None
    for ty, _, tri in triangles(image):
        if _inside(p, tri):
            return TYPES[ty]
    return None


def _s32(m, a: int) -> int:
    v = m.u32(a)
    return v - (1 << 32) if v >= 1 << 31 else v


def pos(m) -> tuple[int, int]:
    return _s32(m, POS), _s32(m, POS + 8)


def on_map(m) -> bool:
    """The world map runs (not a field, not a battle over it)."""
    x, z = pos(m)
    if not (0 < x < SIZE[0] and 0 < z < SIZE[1]) or R.field_loaded(m):
        return False
    module = m.u8(R.MODULE)
    if module == 7:
        return True
    # A title-screen Continue straight to the overworld leaves the module byte
    # at zero. WORLD.BIN's resident message table distinguishes it from the title.
    return (module == 0 and m.u16(WORLD_MESSAGES) == worldtext.COUNT
            and m.u16(WORLD_MESSAGES + 2) == 2 * (1 + worldtext.COUNT))


def enter(m, stub: int, limit: int = 1500) -> dict:
    """From an idle field, jump to world-map entry `stub` (1-64, WORLD/FIELD.TBL) and wait until
    the leader can walk; Circle closes the first-visit tutorial window."""
    if m.u8(R.MODULE) != 7 or m.u8(R.REQUEST) != 0:
        raise RuntimeError(f"a world-map jump needs an idle field ({R.snapshot(m)})")
    for addr, data in R.jump_request(stub, 0, 0, 0, 0):
        m.poke(addr, data)
    start = m.frames
    m.run_until(lambda: on_map(m), limit, what=f"the world map at entry {stub}")
    m.run(120)
    from . import field as F
    for _ in range(6):
        if not F.windows(m):
            break
        m.tap("circle", 6, 30)
    m.run(30)
    return {"frames": m.frames - start, "at": pos(m)}


def pad_toward(dx: float, dz: float) -> str:
    k = int(round(math.atan2(-dz, dx) / (math.pi / 4))) % 8
    return ["right", "right+up", "up", "up+left", "left", "left+down", "down", "down+right"][k]


def finish_battle(m, limit: int = 6000) -> int:
    """A random battle is up or coming: kill the enemies, Circle through the spoils, and wait
    until the world map runs again (or a field: the Mystery Ninja's leads to YOUGAN2). Returns
    the battle id."""
    from . import battle as B
    b = B.Battle(m)
    b.in_battle = lambda: not on_map(m)
    start = m.frames
    while not any(k >= 4 for k in B.present(m)) or m.brightness() < 10:
        if m.frames - start > limit:
            raise RuntimeError(f"no battle came up in {limit} frames ({R.snapshot(m)})")
        m.run(10)
    bid = m.u16(B.BATTLE_ID)
    m.run(60)
    b.kill()
    i = 0
    while not (on_map(m) or R.field_loaded(m)) or m.brightness() < 20:
        if m.frames - start > limit:
            raise RuntimeError(f"battle {bid} did not end in {limit} frames ({R.snapshot(m)})")
        m.run(4, "circle" if i % 8 == 7 else None)
        i += 1
    m.run(30)
    return bid


def walk_to(m, x: float, z: float, limit: int = 20000, near: float = 300) -> dict:
    """Steer the leader to (x, z); random battles on the way are won (their ids in `battles`).
    Stops at the target, when a field loads (a town, a scene) or at the frame limit."""
    start, fought = m.frames, []
    while m.frames - start < limit:
        if R.field_loaded(m):
            return {"stopped": "field", "field": m.u16(R.FIELD_ID), "battles": fought, "frames": m.frames - start}
        if not on_map(m):
            fought.append(finish_battle(m))
            continue
        px, pz = pos(m)
        if abs(x - px) + abs(z - pz) < near:
            return {"stopped": "reached", "at": [px, pz], "battles": fought, "frames": m.frames - start}
        m.run(6, buttons=pad_toward(x - px, z - pz))
    return {"stopped": "limit", "at": list(pos(m)), "battles": fought, "frames": m.frames - start}


def wander(m, image, battles: int, box, ground: str = "forest", seed: int = 1, limit: int = 200000) -> dict:
    """Walk about the `ground` triangles inside box (x0, z0, x1, z1) until `battles` random battles
    have been fought (each won). Returns {battles: [ids], on: [ground under the leader when each
    started], frames}."""
    want = TYPES.index(ground)
    rnd = random.Random(seed)
    cent = [(sum(p[0] for p in t) / 3, sum(p[1] for p in t) / 3) for ty, _, t in triangles(image)
            if ty == want and all(box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3] for p in t)]
    if not cent:
        raise ValueError(f"no {ground} inside {box}")
    out, on, start = [], [], m.frames
    tx, tz = rnd.choice(cent)
    last, stuck = None, 0
    while len(out) < battles and m.frames - start < limit:
        if R.field_loaded(m):
            break                                    # a field took over (after the Mystery Ninja: YOUGAN2)
        if not on_map(m):
            out.append(finish_battle(m))
            on.append(terrain(image, last) if last else None)
            tx, tz = rnd.choice(cent)
            continue
        x, z = pos(m)
        last = (x, z)
        if abs(tx - x) + abs(tz - z) < 600 or stuck > 12:
            tx, tz = rnd.choice(cent)
            stuck = 0
        m.run(8, buttons=pad_toward(tx - x, tz - z))
        nx, nz = pos(m)
        stuck = stuck + 1 if abs(nx - x) + abs(nz - z) < 40 else 0
    return {"battles": out, "on": on, "frames": m.frames - start, "field": m.u16(R.FIELD_ID)}

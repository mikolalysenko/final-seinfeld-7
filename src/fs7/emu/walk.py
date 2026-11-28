"""Walk the leader on a field's walkmesh, face and talk to entities (T105).

    from fs7.emu import walk
    walk.entities(m)                       # every entity: name, model, x/y/z, triangle, script running
    walk.walk_to(m, x=-120, y=40)          # path over the walkmesh, then steer the pad there
    walk.walk_to(m, triangle=12)           # the middle of triangle 12
    walk.walk_to(m, to="save point")       # onto a LINE entity (the save point's, by name or index)
    w = walk.talk(m, "boy")                # walk up to entity "boy", face him, press Circle
    walk.place(m, x, y)                    # poke the leader there (no walking: no lines crossed)

Walking drives the pad like a player: the path is planned over the loaded
map's walkmesh (section 2 of the field DAT in RAM: triangles and the access
table that says which edge leads where), then each frame the pad direction
(8 ways, the field's control direction from section 5 turns them) that keeps
the leader on the path is held. Lines and gateways the path crosses fire as
they would in play. Talking walks to a spot within talk range of the
entity's model, turns the leader toward it with the pad, presses Circle and
checks that the entity's talk script (script 1) started.

RAM (docs/FORMATS.md "RAM map", found on MD1_1/TIN_2/MDS7 with this module):
field models at 0x80074EA4 + 0x84 * model (the CHAR id): +0x0C x, +0x10 y,
+0x14 z (s32, 20.12 fixed), +0x38 u8 facing, +0x57 u8 the entity that owns
it, +0x6C u16 talk range?, +0x72 u16 walkmesh triangle. Entity script
positions (u16 offsets into section 1) at 0x800831FC + 2 * entity. The
leader is the entity that owns the player's model (*0x8009C6E0 + 0x2A); the
u8 per character at 0x8009AD30 is the entity that ran PC <character>, so
its first byte is Cloud's, not the leader's (T150: walks drove Cloud with
Tifa leading, T143).
"""

from __future__ import annotations

import heapq
import math
import struct
from dataclasses import dataclass, field

from . import ram as R

MODELS = 0x80074EA4
MODEL_SIZE = 0x84
M_X, M_DIR, M_ENTITY, M_RADIUS, M_TALK, M_TRIANGLE = 0x0C, 0x38, 0x57, 0x6C, 0x6E, 0x72
M_NOT_SOLID, M_NO_TALK, M_VISIBLE = 0x59, 0x5B, 0x5C   # SOLID 1, TLKON 1, VISI 1 (u8 flags)
SCRIPT_POS = 0x800831FC        # u16 per entity: the offset its running script is at
SECTION = 0x80114FE4           # the field DAT's 7 section pointers (RAM addresses)
TALK_SCRIPT = 1
AVOID_COST = 400.0               # route round other models: a portal inside one's bump circle costs this much more
LOCK_COST = 5000.0               # route round triangles a script may have locked
CROSS = 40.0                     # a walk onto a LINE goes on this far past it
WALK_STEP, RUN_STEP = 4.0, 12.0  # units per frame, walking / running (Cross held), measured on MD1_1

# pad direction -> facing offset from the field's control direction (Up)
PAD = {"up": 0, "up+left": 32, "left": 64, "down+left": 96, "down": 128,
       "down+right": 160, "right": 192, "up+right": 224}


class WalkError(AssertionError):
    pass


# -- entities and the leader ------------------------------------------------------------

@dataclass
class Entity:
    index: int
    name: str
    model: int | None = None
    x: float | None = None
    y: float | None = None
    z: float | None = None
    triangle: int | None = None
    direction: int | None = None
    radius: int = 0                        # collision radius (people bump at the sum of two; walls at this)
    talk: int = 0                          # talk radius (TALKR)
    solid: bool = False
    talkable: bool = False
    visible: bool = False
    script_pos: int = 0
    scripts: list[int] | None = None       # the 32 entry points (section 1 offsets)
    line: tuple | None = None              # (x1, y1, z1, x2, y2, z2) for a LINE entity

    @property
    def running(self) -> int | None:
        """The script slot its current position falls in (None: past them all)."""
        if not self.scripts:
            return None
        starts = sorted(set(self.scripts))
        slot = None
        for s in starts:
            if s <= self.script_pos:
                slot = s
        if slot is None:
            return None
        return min(k for k, p in enumerate(self.scripts) if p == slot)

    def as_dict(self) -> dict:
        d = {"index": self.index, "name": self.name, "model": self.model, "script": self.running}
        if self.model is not None:
            d.update(x=round(self.x), y=round(self.y), z=round(self.z), triangle=self.triangle,
                     direction=self.direction, visible=self.visible, solid=self.solid, talkable=self.talkable)
        if self.line:
            d["line"] = list(self.line)
        return d


def _header(m) -> bytes:
    return m.read(R.FIELD_SCRIPT, 0x20)


def entity_names(m) -> list[str]:
    h = _header(m)
    n = h[2]
    raw = m.read(R.FIELD_SCRIPT + 0x20, 8 * n)
    return [raw[8 * i:8 * i + 8].split(b"\0")[0].decode("ascii", "replace") for i in range(n)]


def entry_points(m) -> list[list[int]]:
    h = _header(m)
    n, akao = h[2], struct.unpack_from("<H", h, 6)[0]
    table = R.FIELD_SCRIPT + 0x20 + 8 * n + 4 * akao
    raw = m.read(table, 64 * n)
    return [list(struct.unpack_from("<32H", raw, 64 * e)) for e in range(n)]


def model(m, k: int) -> dict:
    b = m.read(MODELS + MODEL_SIZE * k, MODEL_SIZE)
    x, y, z = struct.unpack_from("<3i", b, M_X)
    return {"model": k, "entity": b[M_ENTITY], "x": x / 4096, "y": y / 4096, "z": z / 4096,
            "direction": b[M_DIR], "triangle": struct.unpack_from("<H", b, M_TRIANGLE)[0],
            "radius": struct.unpack_from("<H", b, M_RADIUS)[0], "talk": struct.unpack_from("<H", b, M_TALK)[0],
            "solid": not b[M_NOT_SOLID], "talkable": not b[M_NO_TALK], "visible": bool(b[M_VISIBLE])}


def models(m) -> list[dict]:
    return [model(m, k) for k in range(_header(m)[3])]


def entities(m) -> list[Entity]:
    """Every entity of the loaded map: its model (if it has one) and where
    its script is. LINE entities carry their line (from script 0's LINE)."""
    names = entity_names(m)
    eps = entry_points(m)
    pos = struct.unpack(f"<{len(names)}H", m.read(SCRIPT_POS, 2 * len(names)))
    out = [Entity(i, n, script_pos=pos[i], scripts=eps[i]) for i, n in enumerate(names)]
    for md in models(m):
        e = md["entity"]
        if e < len(out) and out[e].model is None:
            out[e].model = md["model"]
            out[e].x, out[e].y, out[e].z = md["x"], md["y"], md["z"]
            out[e].triangle, out[e].direction = md["triangle"], md["direction"]
            out[e].radius, out[e].talk = md["radius"], md["talk"]
            out[e].solid, out[e].talkable, out[e].visible = md["solid"], md["talkable"], md["visible"]
    for e in out:
        at = R.FIELD_SCRIPT + e.scripts[0]
        if m.u8(at) == 0xD0:                      # LINE x1 y1 z1 x2 y2 z2 (s16)
            e.line = struct.unpack("<6h", m.read(at + 1, 12))
    return out


def entity(m, who: str | int) -> Entity:
    """An entity by index or name (case-insensitive; "save point" = the
    save point's LINE, see fs7.fieldmusic.save_point)."""
    ents = entities(m)
    if isinstance(who, int) or str(who).lstrip("-").isdigit():
        i = int(who)
        if not 0 <= i < len(ents):
            raise WalkError(f"no entity {i} (the map has {len(ents)})")
        return ents[i]
    if str(who).lower() == "save point":
        return ents[save_point_entity(m)]
    hits = [e for e in ents if e.name.lower() == str(who).lower()]
    if len(hits) != 1:
        raise WalkError(f"entity {who!r} matches {len(hits)} entities ({[e.name for e in ents]}); "
                        "give its index")
    return hits[0]


def save_point_entity(m) -> int:
    from .. import fieldmusic
    from ..field import FieldDat
    s = m.read(R.FIELD_SCRIPT, section_addr(m, 1) - R.FIELD_SCRIPT)
    f = FieldDat(b"", [], [s, b"", b"", b"", b"", b"", b""])
    try:
        return fieldmusic.save_point(f)
    except Exception as e:   # noqa: BLE001
        raise WalkError(f"no save point on this map: {e}") from None


def leader_entity(m) -> int:
    """The entity the pad moves: the one whose model is the player's
    (R.PLAYER_INFO + 0x2A), else the field party leader's PC entity."""
    info = m.u32(R.PLAYER_INFO)
    if 0x80000000 <= info < 0x80200000:
        model = m.u16(info + 0x2A)
        owners = m.read(R.ENTITY_MODEL, m.u8(R.FIELD_SCRIPT + 2))     # section 1 byte 2: the entity count
        e = next((i for i, x in enumerate(owners) if x == model), None)
        if e is not None:
            return e
    lead = m.u8(R.FIELD_PARTY)
    return m.u8(R.CHAR_ENTITY + (lead if lead < 12 else 0))


def leader(m) -> Entity:
    """The entity the pad moves (the party leader's on this map)."""
    e = leader_entity(m)
    for ent in entities(m):
        if ent.index == e:
            if ent.model is None:
                raise WalkError(f"the leader's entity {e} ({ent.name}) has no model")
            return ent
    raise WalkError(f"leader entity {e} not on this map ({R.snapshot(m)})")


def position(m) -> tuple[float, float, int]:
    p = leader(m)
    return p.x, p.y, p.triangle


# -- the walkmesh -------------------------------------------------------------------

def section_addr(m, n: int) -> int:
    """RAM address of section n (0-6) of the loaded field DAT."""
    return m.u32(SECTION + 4 * n)


def no_encounters(m) -> list[int]:
    """Turn the loaded map's random battles off: the "on" byte of both
    encounter tables in its section 6 (2 x 24 bytes: on, rate, 6 battles,
    the special formations) in RAM. The next map loads its own. Returns
    the bytes as they were."""
    base = section_addr(m, 5)
    was = [m.u8(base), m.u8(base + 24)]
    m.poke(base, b"\0")
    m.poke(base + 24, b"\0")
    return was


IDLCK = 0x6D                    # u16 triangle, u8 1 lock / 0 unlock


def locked_triangles(m) -> set[int]:
    """Triangles the map's scripts may lock as it starts: IDLCK (u16 triangle,
    u8 on) anywhere in an entity's script 0 (IFs not evaluated: MDS7_W2 locks
    triangle 24 or 64 by the moment) and never unlocked there. Where the game
    keeps the locks at run time is not known (no per-triangle array showed
    up in RAM on MDS7_W2), so routes only avoid these where they can, and a
    triangle the leader can't enter is closed for the rest of the walk."""
    from .. import dialog
    end = section_addr(m, 1) - R.FIELD_SCRIPT
    if not 0 < end < 0x20000:
        return set()
    s = m.read(R.FIELD_SCRIPT, end)
    on: set[int] = set()
    off: set[int] = set()
    try:
        ranges = {a: b for a, b in dialog.script_ranges(s)}
        for ent in entry_points(m):
            a = ent[0]
            b = ranges.get(a)
            ins = dialog.disassemble(s, a, b) if b else None
            for o in ins or []:
                if s[o] == IDLCK:
                    t = struct.unpack_from("<H", s, o + 1)[0]
                    (on if s[o + 3] else off).add(t)
    except Exception:          # noqa: BLE001 (a map whose scripts don't decode: no locks known)
        return set()
    return on - off


def control_direction(m) -> int:
    """The facing Up gives on this map (section 5's header, byte 9)."""
    return m.u8(section_addr(m, 4) + 9)


@dataclass
class Mesh:
    verts: list[tuple[tuple[int, int, int], ...]]
    access: list[tuple[int, int, int]]          # neighbour across edge (v0v1, v1v2, v2v0); -1: wall
    closed: set = field(default_factory=set)    # triangles not to walk into (found blocked on the way)
    locked: set = field(default_factory=set)    # triangles a script may have locked (IDLCK): avoided if possible

    @classmethod
    def read(cls, m, locks: bool = True) -> "Mesh":
        """The loaded map's walkmesh; with `locks`, the triangles its entities'
        script 0 lock (IDLCK t 1, and not unlocked there) are closed."""
        mesh = cls._read(m)
        if locks:
            mesh.locked = locked_triangles(m)
        return mesh

    @classmethod
    def _read(cls, m) -> "Mesh":
        base = section_addr(m, 1)
        n = m.u32(base)
        if not 0 < n < 4096:
            raise WalkError(f"no walkmesh at {base:#x} ({n} triangles)")
        raw = m.read(base + 4, 30 * n)
        verts = [tuple(struct.unpack_from("<3h", raw, 24 * t + 8 * v) for v in range(3)) for t in range(n)]
        access = [struct.unpack_from("<3h", raw, 24 * n + 6 * t) for t in range(n)]
        return cls(verts, access)

    @classmethod
    def parse(cls, raw: bytes) -> "Mesh":
        """From a field DAT's section 2 (fs7.field.FieldDat.sections[1])."""
        n = struct.unpack_from("<I", raw, 0)[0]
        verts = [tuple(struct.unpack_from("<3h", raw, 4 + 24 * t + 8 * v) for v in range(3)) for t in range(n)]
        access = [struct.unpack_from("<3h", raw, 4 + 24 * n + 6 * t) for t in range(n)]
        return cls(verts, access)

    def __len__(self) -> int:
        return len(self.verts)

    def part_of(self) -> list[int]:
        """For each triangle, the index of the connected part it is in."""
        part = [-1] * len(self)
        k = 0
        for t0 in range(len(self)):
            if part[t0] >= 0:
                continue
            part[t0] = k
            stack = [t0]
            while stack:
                t = stack.pop()
                for _, n in self.neighbours(t):
                    if part[n] < 0:
                        part[n] = k
                        stack.append(n)
            k += 1
        return part

    def centroid(self, t: int) -> tuple[float, float]:
        v = self.verts[t]
        return (sum(p[0] for p in v) / 3, sum(p[1] for p in v) / 3)

    def edge(self, t: int, i: int) -> tuple[tuple[int, int], tuple[int, int]]:
        v = self.verts[t]
        return v[i][:2], v[(i + 1) % 3][:2]

    def contains(self, t: int, x: float, y: float, eps: float = 0.5) -> bool:
        a, b, c = (p[:2] for p in self.verts[t])
        def cr(p, q):
            return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
        c1, c2, c3 = cr(a, b), cr(b, c), cr(c, a)
        return (c1 >= -eps and c2 >= -eps and c3 >= -eps) or (c1 <= eps and c2 <= eps and c3 <= eps)

    def locate(self, x: float, y: float, z: float | None = None) -> int | None:
        """The triangle under (x, y); with several (floors over floors), the one nearest z."""
        hits = [t for t in range(len(self)) if self.contains(t, x, y)]
        if not hits:
            return None
        if z is None or len(hits) == 1:
            return hits[0]
        return min(hits, key=lambda t: abs(self.height(t, x, y) - z))

    def distance(self, t: int, x: float, y: float) -> float:
        """How far (x, y) is from triangle t (0 inside)."""
        if self.contains(t, x, y):
            return 0.0
        best = float("inf")
        for i in range(3):
            (ax, ay), (bx, by) = self.edge(t, i)
            dx, dy = bx - ax, by - ay
            f = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / ((dx * dx + dy * dy) or 1)))
            best = min(best, math.hypot(x - ax - f * dx, y - ay - f * dy))
        return best

    def inside(self, x: float, y: float, hint: int | None = None) -> bool:
        """(x, y) is on the walkmesh (looking round `hint` first)."""
        if hint is not None and 0 <= hint < len(self):
            near = [hint] + [n for _, n in self.neighbours(hint)]
            near += [k for t in near[1:] for _, k in self.neighbours(t)]
            if any(self.contains(t, x, y) for t in near):
                return True
        return self.locate(x, y) is not None

    def height(self, t: int, x: float, y: float) -> float:
        (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = self.verts[t]
        d = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if d == 0:
            return (z1 + z2 + z3) / 3
        a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / d
        b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / d
        return a * z1 + b * z2 + (1 - a - b) * z3

    def neighbours(self, t: int, blocked: set | None = None):
        for i, n in enumerate(self.access[t]):
            if 0 <= n < len(self) and n not in self.closed and not (blocked and ((t, n) in blocked or (n, t) in blocked)):
                yield i, n

    def portal(self, t: int, n: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """The edge shared by t and its neighbour n (by vertices, not trusting the edge order)."""
        vt = [p[:2] for p in self.verts[t]]
        vn = {p[:2] for p in self.verts[n]}
        shared = [p for p in vt if p in vn]
        if len(shared) >= 2:
            return shared[0], shared[1]
        i = list(self.access[t]).index(n)
        return self.edge(t, i)

    def route(self, t0: int, p0, t1: int, p1, blocked: set | None = None, avoid=()) -> list[int] | None:
        """Triangles from t0 to t1 (A* over portal midpoints). Portals
        inside an (x, y, r) circle of `avoid` (other entities' models, r the
        two radii together) cost extra, so the path goes round people where
        it can."""
        if t0 == t1:
            return [t0]
        def mid(t, n):
            a, b = self.portal(t, n)
            return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        def extra(q):
            return sum(AVOID_COST for ax, ay, ar in avoid if math.dist(q, (ax, ay)) < ar)
        best = {t0: 0.0}
        prev: dict[int, int] = {}
        heap = [(0.0, t0, tuple(p0))]
        while heap:
            _, t, p = heapq.heappop(heap)
            if t == t1:
                out = [t]
                while out[-1] != t0:
                    out.append(prev[out[-1]])
                return out[::-1]
            for _, n in self.neighbours(t, blocked):
                q = mid(t, n) if n != t1 else tuple(p1)
                g = best[t] + math.dist(p, q) + extra(q) + (LOCK_COST if n in self.locked else 0.0)
                if g < best.get(n, float("inf")):
                    best[n], prev[n] = g, t
                    heapq.heappush(heap, (g + math.dist(q, p1), n, q))
        return None

    def parts(self) -> list[int]:
        """Sizes of the walkmesh's connected parts (the access table's)."""
        seen: dict[int, int] = {}
        sizes = []
        for t0 in range(len(self)):
            if t0 in seen:
                continue
            seen[t0] = len(sizes)
            stack, n = [t0], 0
            while stack:
                t = stack.pop()
                n += 1
                for _, k in self.neighbours(t):
                    if k not in seen:
                        seen[k] = len(sizes)
                        stack.append(k)
            sizes.append(n)
        return sorted(sizes, reverse=True)

    def ring(self, tris, n: int = 2) -> set[int]:
        """`tris` and their neighbours `n` steps out."""
        out = set(tris)
        edge = set(tris)
        for _ in range(n):
            edge = {k for t in edge for _, k in self.neighbours(t)} - out
            out |= edge
        return out

    def path(self, p0, t0: int, p1, t1: int, radius: float = 68.0, avoid=(), cell: float = 12.0,
             widen: int = 3) -> list[tuple[float, float]] | None:
        """Waypoints from p0 (on triangle t0) to p1 (on t1), or None; a finer
        grid is tried when the squares miss a narrow way (GAIIN_7's slivers)."""
        tris = self.route(t0, p0, t1, p1, avoid=avoid)
        self.last_route = tris
        if tris is None:
            raise WalkError(f"triangle {t1} is in another part of the walkmesh than {t0} "
                            f"(parts: {self.parts()}): warp nearer, or walk to a gateway or line first")
        got = self._path(p0, p1, tris, radius, avoid, cell, widen)
        if got is None and cell > 6:
            got = self._path(p0, p1, tris, radius, avoid, cell / 2, widen)
        return got

    def _path(self, p0, p1, tris, radius, avoid, cell, widen) -> list[tuple[float, float]] | None:
        """One try of `path` at one grid size.

        The triangle route (A*, round people where it can) picks the corridor;
        the corridor and `widen` rings of neighbours are rasterised into
        `cell`-unit squares (each keeps its triangle and floor height; where
        floors overlap the route's own triangles win), the (x, y, r) circles
        of `avoid` (people, r = both radii) are cut out, and A* over the
        squares finds the way. A step between squares of different triangles
        needs the triangles to be the same, neighbours or neighbours of one
        triangle in the access table, so walls between floors and edges
        without access hold. Squares at least `radius` from any such edge are
        preferred (the game stops the leader that far from a wall it walks
        at). The squares are then joined into straight runs (string pulling)."""
        import numpy as np
        t0, t1 = tris[0], tris[-1]
        on_route = set(tris)
        region = self.ring(tris, widen)
        xs = [v[0] for t in region for v in self.verts[t]] + [p0[0], p1[0]]
        ys = [v[1] for t in region for v in self.verts[t]] + [p0[1], p1[1]]
        x0, y0 = min(xs) - 2 * cell, min(ys) - 2 * cell
        w, h = int((max(xs) - x0) / cell) + 3, int((max(ys) - y0) / cell) + 3
        if w * h > 1_500_000:
            cell *= math.sqrt(w * h / 1_500_000)
            w, h = int((max(xs) - x0) / cell) + 3, int((max(ys) - y0) / cell) + 3
        tid = np.full((h, w), -1, np.int32)
        zs = np.zeros((h, w), np.float32)
        cx = x0 + (np.arange(w) + 0.5) * cell
        cy = y0 + (np.arange(h) + 0.5) * cell
        for t in tris + sorted(region - on_route):
            (ax, ay, az), (bx, by, bz), (qx, qy, qz) = self.verts[t]
            i0, i1 = int((min(ax, bx, qx) - x0) / cell), int((max(ax, bx, qx) - x0) / cell) + 1
            j0, j1 = int((min(ay, by, qy) - y0) / cell), int((max(ay, by, qy) - y0) / cell) + 1
            gx, gy = np.meshgrid(cx[i0:i1 + 1], cy[j0:j1 + 1])
            c1 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
            c2 = (qx - bx) * (gy - by) - (qy - by) * (gx - bx)
            c3 = (ax - qx) * (gy - qy) - (ay - qy) * (gx - qx)
            inside = ((c1 >= 0) & (c2 >= 0) & (c3 >= 0)) | ((c1 <= 0) & (c2 <= 0) & (c3 <= 0))
            ids = tid[j0:j1 + 1, i0:i1 + 1]
            heights = zs[j0:j1 + 1, i0:i1 + 1]
            d = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy) or 1
            la = ((by - qy) * (gx - qx) + (qx - bx) * (gy - qy)) / d
            lb = ((qy - ay) * (gx - qx) + (ax - qx) * (gy - qy)) / d
            z = la * az + lb * bz + (1 - la - lb) * qz
            if t in on_route and len(tris) > 2 and (inside & (ids >= 0) & (abs(heights - z) > 24)).any():
                # A spiral can pass over its own route. Each grid cell holds one
                # floor, so plan the two halves separately and walk both in order.
                middle = len(tris) // 2
                for mid in sorted(range(1, len(tris) - 1), key=lambda i: abs(i - middle)):
                    join = self.centroid(tris[mid])
                    if all(math.dist(join, (x, y)) > r + cell for x, y, r in avoid):
                        break
                else:
                    return None
                before = self._path(p0, join, tris[:mid + 1], radius, avoid, cell, widen)
                if before is None:
                    return None
                after = self._path(join, p1, tris[mid:], radius, avoid, cell, widen)
                return before + after[1:] if after is not None else None
            new = inside & (ids < 0)
            heights[new] = z[new]
            ids[new] = t
        walk = tid >= 0
        adj = {t: {n for _, n in self.neighbours(t)} for t in region}
        links: dict[tuple[int, int], bool] = {}

        def linked(a: int, b: int) -> bool:
            if a == b:
                return True
            key = (a, b) if a < b else (b, a)
            if key not in links:
                na, nb = adj.get(a, set()), adj.get(b, set())
                links[key] = b in na or bool(na & nb)
            return links[key]

        # squares beside an edge without access (a wall, or a drop to another floor)
        edge = ~walk
        for da, db in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                       ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
            ta, tb = tid[da], tid[db]
            diff = (ta >= 0) & (tb >= 0) & (ta != tb)
            if diff.any():
                pairs = np.unique(np.stack([ta[diff], tb[diff]], 1), axis=0)
                bad = {(int(u), int(v)) for u, v in pairs if not linked(int(u), int(v))}
                if bad:
                    mark = np.zeros_like(diff)
                    mark[diff] = [(int(u), int(v)) in bad for u, v in zip(ta[diff], tb[diff])]
                    edge[da] |= mark
                    edge[db] |= mark
        k = max(1, int(radius / cell))
        clear = np.where(edge, 0, k).astype(np.int16)
        cur = edge.copy()
        for d in range(1, k):
            grow = cur.copy()
            grow[1:, :] |= cur[:-1, :]
            grow[:-1, :] |= cur[1:, :]
            grow[:, 1:] |= cur[:, :-1]
            grow[:, :-1] |= cur[:, 1:]
            clear[grow & ~cur] = d
            cur = grow
        if avoid:
            gx, gy = np.meshgrid(cx, cy)
            for ox, oy, r in avoid:
                walk &= (gx - ox) ** 2 + (gy - oy) ** 2 > r * r

        def at(p, t):
            c = (min(max(int((p[1] - y0) / cell), 0), h - 1), min(max(int((p[0] - x0) / cell), 0), w - 1))
            if tid[c] < 0 or not linked(int(tid[c]), t):
                tid[c], zs[c] = t, self.height(t, *p)
            return c
        s, g = at(p0, t0), at(p1, t1)
        if not walk[g]:
            return None
        walk[s] = True
        cost = 1.0 + 4.0 * (k - clear.clip(0, k)) / k
        zstep = max(24.0, 3 * cell)                 # height change between squares on one floor (stairs)

        def step_ok(c, n) -> bool:
            return bool(walk[n]) and abs(float(zs[n]) - float(zs[c])) <= zstep and linked(int(tid[c]), int(tid[n]))
        best = {s: 0.0}
        prev = {}
        heap = [(0.0, s)]
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while heap:
            f, c = heapq.heappop(heap)
            if c == g:
                break
            gc = best[c]
            if f - math.hypot(c[0] - g[0], c[1] - g[1]) > gc + 1e-6:
                continue
            for dj, di, ln in steps:
                n = (c[0] + dj, c[1] + di)
                if not (0 <= n[0] < h and 0 <= n[1] < w) or not step_ok(c, n):
                    continue
                if dj and di and not (step_ok(c, (c[0] + dj, c[1])) and step_ok(c, (c[0], c[1] + di))):
                    continue                       # no cutting corners
                ng = gc + ln * cost[n]
                if ng < best.get(n, float("inf")):
                    best[n], prev[n] = ng, c
                    heapq.heappush(heap, (ng + math.hypot(n[0] - g[0], n[1] - g[1]), n))
        if g not in best:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(prev[cells[-1]])
        cells.reverse()

        def clear_line(a, b) -> bool:
            n = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
            need = min(clear[a], clear[b], k)
            q0 = a
            for i in range(1, n + 1):
                q = (round(a[0] + (b[0] - a[0]) * i / n), round(a[1] + (b[1] - a[1]) * i / n))
                if not step_ok(q0, q) or (i < n and clear[q] < need):
                    return False
                q0 = q
            return True
        keep = [0]
        while keep[-1] < len(cells) - 1:
            i = keep[-1]
            j = len(cells) - 1
            while j > i + 1 and not clear_line(cells[i], cells[j]):
                j -= 1
            keep.append(j)
        pts = [tuple(p0)] + [(x0 + (cells[i][1] + 0.5) * cell, y0 + (cells[i][0] + 0.5) * cell) for i in keep[1:-1]]
        return pts + [tuple(p1)]


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


# -- moving ---------------------------------------------------------------------------

def heading(dx: float, dy: float) -> float:
    """Field facing (0-256) of a step (dx, dy): 64 = +x, 128 = +y."""
    return (math.degrees(math.atan2(dx, -dy)) / 360 * 256) % 256


def pad_for(m, dx: float, dy: float, ctrl: int | None = None) -> str:
    """The pad direction whose facing is nearest the heading of (dx, dy)."""
    ctrl = control_direction(m) if ctrl is None else ctrl
    h = heading(dx, dy)
    return min(PAD, key=lambda k: abs(((ctrl + PAD[k]) - h + 128) % 256 - 128))


def _pads_around(ctrl: int, h: float) -> tuple[str, str, float]:
    """The two pad directions either side of heading h, and how far h is
    from the first (0-32)."""
    rel = (h - ctrl) % 256
    lo = int(rel // 32) * 32
    names = {v: k for k, v in PAD.items()}
    return names[lo % 256], names[(lo + 32) % 256], rel - lo


def line_target(mesh: Mesh, line, leader: Entity):
    """Aim at the authored midpoint, or the widest stretch on the leader’s floor."""
    (x1, y1, z1), (x2, y2, z2) = line
    dx, dy = x2 - x1, y2 - y1

    def target(t):
        x, y = x1 + t * dx, y1 + t * dy
        return x, y, mesh.locate(x, y, z1 + t * (z2 - z1))

    middle = target(0.5)
    origin = getattr(leader, "triangle", None)
    if origin is None or not 0 <= origin < len(mesh):
        return middle
    parts = mesh.part_of()
    reachable = parts[origin]
    if middle[2] is not None and parts[middle[2]] == reachable:
        return middle

    # Each crossing of a triangle edge divides the line into spans on which
    # the set of floors is constant. Its middle can be off the mesh or on another floor.
    cuts = {0.0, 1.0}
    for vertices in mesh.verts:
        for a, b in zip(vertices, (*vertices[1:], vertices[0])):
            ex, ey = b[0] - a[0], b[1] - a[1]
            det = dx * ey - dy * ex
            if det:
                ax, ay = a[0] - x1, a[1] - y1
                t = (ax * ey - ay * ex) / det
                u = (ax * dy - ay * dx) / det
                if 0 < t < 1 and 0 <= u <= 1:
                    cuts.add(t)

    spans = []
    boundaries = sorted(cuts)
    for start, end in zip(boundaries, boundaries[1:]):
        triangle = target((start + end) / 2)[2]
        if triangle is None or parts[triangle] != reachable:
            continue
        if spans and spans[-1][1] == start:
            start = spans.pop()[0]
        spans.append((start, end))
    if not spans:
        return middle
    start, end = max(spans, key=lambda span: span[1] - span[0])
    return target((start + end) / 2)


def _goal(m, mesh: "Mesh", x, y, triangle, to) -> tuple[float, float, int]:
    line_z = None
    if to is not None:
        ent = entity(m, to)
        if ent.line:
            x1, y1, z1, x2, y2, z2 = ent.line
            if triangle is None:
                x, y, triangle = line_target(mesh, (ent.line[:3], ent.line[3:]), leader(m))
                if triangle is None:
                    raise WalkError(f"({x:.0f}, {y:.0f}) is not on the walkmesh")
                return x, y, triangle
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            line_z = (z1 + z2) / 2
        elif ent.model is not None:
            x, y = ent.x, ent.y
        else:
            raise WalkError(f"entity {ent.name or ent.index} has neither a model nor a line")
    if x is None:
        if triangle is None:
            raise WalkError("walk needs x, y, a triangle or an entity")
        x, y = mesh.centroid(triangle)
    if triangle is None or not mesh.contains(triangle, x, y, eps=2):
        triangle = mesh.locate(x, y, line_z if line_z is not None else leader(m).z)
        if triangle is None:
            raise WalkError(f"({x:.0f}, {y:.0f}) is not on the walkmesh")
    return x, y, triangle


def interrupted(m) -> str | None:
    """Why the pad no longer walks the leader: a window, a request (map
    jump, battle, movie, menu) the field is acting on, or a scene moving the
    leader (its entity runs a script other than its script 0)."""
    from . import field as F
    if not R.field_loaded(m):
        return "no field"
    req = m.u8(R.REQUEST)
    if req:
        return R.REQUESTS.get(req, f"request {req}")
    if F.windows(m):
        return "dialog"
    try:
        me = leader(m)
    except WalkError:
        return "no leader"
    slot = me.running
    if slot not in (0, None):
        info = m.u32(R.PLAYER_INFO)
        if 0x80000000 <= info < 0x80200000 and m.u8(info + 0x32) == 0:
            code = m.read(R.FIELD_SCRIPT + me.script_pos, 6)
            if code[:2] == b"\x12\x00":  # JMPB 0 parks the leader at Monk's.
                return None
            # A standing pose can outlive its script's control of the pad. The
            # tailor and the lift use one animation followed by RET. The tower
            # guards wait for the previous animation (ANIMW) before their pose.
            if code[0] in (0xA3, 0xBA, 0xBB, 0xBC):  # ANIME1, ANIM!2, CANIM2, CANM!2
                start = me.scripts[slot]
                after_wait = (code[0] == 0xBA and me.script_pos == start + 1
                              and m.u8(R.FIELD_SCRIPT + start) == 0xAC)
                length = 5 if code[0] in (0xBB, 0xBC) else 3
                if (me.script_pos == start or after_wait) and code[length] == 0:
                    return None
        return f"scene (the leader runs its script {slot})"
    return None


def ready(m, limit: int = 900) -> int:
    """Run until the map is up: a field loaded with nothing requested and the
    leader's model shown, standing inside its own walkmesh triangle (after a
    warp, big maps take a few hundred frames). Returns the frames it took."""
    start = m.frames
    seen = 0
    while True:
        try:
            ok = False
            if R.field_loaded(m) and not m.u8(R.REQUEST):
                me = leader(m)
                mesh = Mesh._read(m)
                ok = (me.visible and me.triangle < len(mesh) and mesh.distance(me.triangle, me.x, me.y) <= 24
                      and (abs(mesh.height(me.triangle, me.x, me.y) - me.z) <= 64 or free(m)))
            seen = seen + 1 if ok else 0
            if seen >= 3:                            # three looks, 4 frames apart
                return m.frames - start
        except WalkError:
            seen = 0
        if m.frames - start > limit:
            raise WalkError(f"the map is not ready after {limit} frames ({R.snapshot(m)})")
        m.run(4)


def free(m, frames: int = 6) -> bool:
    """The player has control: a field is up with nothing requested, no
    window is open, and pressing a direction changes the leader's position
    compared with leaving the pad alone. Both trials use the same saved state."""
    from .boot import mask
    if interrupted(m):
        return False
    from .boot import Machine
    if isinstance(m, Machine):
        m = m.movement_copy()
    try:
        me = leader(m)
        mesh = Mesh.read(m)
    except WalkError:
        return False
    ctrl = control_direction(m)
    pads = []
    for pad, angle in PAD.items():
        radians = (ctrl + angle) * math.pi / 128
        reach = me.radius + 8
        if mesh.inside(me.x + math.sin(radians) * reach, me.y - math.cos(radians) * reach, me.triangle):
            pads.append(pad)

    # A direction can be on the walkmesh but blocked by a person. Try each
    # direction from the same state, keeping speculative frames out of captures.
    state = m.save_state()
    core = m.core
    display = core.frame, core.frame_serial, core.frame_count
    audio, button = core.audio, core.buttons[0]
    core.audio = bytearray()
    try:
        # A jump or ladder script can move the leader even in script zero.
        core.buttons[0] = 0
        core.run(frames)
        idle = leader(m)
        if idle.index != me.index or idle.model != me.model:
            return False
        for pad in pads or PAD:
            m.load_state(state)
            core.buttons[0] = mask(pad)
            core.run(frames)
            now = leader(m)
            if now.index == idle.index and now.model == idle.model and math.dist((now.x, now.y), (idle.x, idle.y)) > 1:
                return True
        return False
    except WalkError:
        return False
    finally:
        m.load_state(state)
        core.frame, core.frame_serial, core.frame_count = display
        core.audio, core.buttons[0] = audio, button


def until_free(m, limit: int = 6000, every: int = 10) -> int:
    """Run (Circle on finished windows) until the player has control again
    (`free`). Returns the frames it took. A choice stops it: answer those
    with field.converse / the scenario's `dialog` step."""
    from . import field as F
    start = m.frames
    while True:
        ws = F.windows(m)
        if not ws and free(m):
            return m.frames - start
        if m.frames - start > limit:
            raise WalkError(f"no control after {limit} frames ({[w.as_dict() for w in ws]}, {R.snapshot(m)})")
        if any(w.state == 6 and w.cursor is not None for w in ws):
            raise WalkError(f"a choice is up ({ws[0].lines}): answer it with a dialog step")
        if any(w.state in F.WAITING for w in ws):
            m.run(F.HAND_SETTLE)        # a choice's hand is placed a few frames after its text
            if any(w.state == 6 and w.cursor is not None for w in F.windows(m)):
                continue
            m.tap("circle", 4, 10)
        else:
            m.run(every)


def _people_near(m, me, radius: float, slack: float = 16) -> list:
    return [e for e in entities(m) if e.model is not None and e.index != me.index and e.solid and e.visible
            and e.x is not None and math.dist((e.x, e.y), (me.x, me.y)) <= radius + e.radius + slack]


def _at_feet(m, me, x: float, y: float, radius: float) -> bool:
    return any(math.dist((e.x, e.y), (x, y)) <= radius + e.radius + 8 for e in _people_near(m, me, radius))


def _walker_near(m, me, radius: float, frames: int = 30) -> bool:
    """Someone touching the leader moves within `frames` (runs them)."""
    near = _people_near(m, me, radius)
    if not near:
        return False
    m.run(frames)
    now = {e.index: e for e in entities(m)}
    return any(e.index in now and now[e.index].x is not None
               and math.dist((e.x, e.y), (now[e.index].x, now[e.index].y)) > 4 for e in near)


def _line_waits_for_pad(m, ent: Entity) -> bool:
    # The Gold Saucer tubes poll the pad while standing on the line (slot 4).
    # With empty touch and crossing scripts, stepping past it loses the Circle prompt.
    return (all(m.u8(R.FIELD_SCRIPT + ent.scripts[i]) == 0 for i in (2, 3))
            and m.u8(R.FIELD_SCRIPT + ent.scripts[4]) in (0x30, 0x31, 0x32))  # IFKEY, IFKEYON, IFKEYOFF


def walk_to(m, x: float | None = None, y: float | None = None, triangle: int | None = None,
            to=None, run: bool = False, near: float = 8.0, limit: int = 3600, margin: float | None = None,
            stop: bool = True) -> dict:
    """Walk the leader to (x, y), the middle of `triangle`, or onto entity
    `to` (a reachable point on a LINE, a model's spot), holding the pad along a path
    over the walkmesh.

    The game moves the leader only if the point its collision radius ahead
    (model +0x6C: 68 for Cloud) is still on the walkmesh, so walls stop it
    that far off and turn a push into a slide. The path therefore keeps
    `margin` (default: that radius) off wall ends, and each frame, of the
    two pad directions either side of the next waypoint, the one that keeps
    the leader on the line and whose look-ahead point is on the walkmesh is
    held (another one sliding along the wall if neither is).

    With `stop` (default) the walk ends when the field takes over: a window
    opens (a line or an NPC started a scene), or a map jump, battle or movie
    is requested; the result's `stopped` says which. Blocked by someone
    standing in the way it backs off, side-steps and plans again round
    them. Raises WalkError if the spot is off the walkmesh or not reached
    in `limit` frames. Returns {frames, path, at, goal, reached, stopped, replans}."""
    ready(m)
    mesh = Mesh.read(m)
    x, y, goal_t = _goal(m, mesh, x, y, triangle, to)
    ctrl = control_direction(m)
    step = RUN_STEP if run else WALK_STEP
    me = leader(m)
    radius = me.radius or 60
    margin = radius if margin is None else margin
    start = m.frames
    replans = 0
    waits = 0
    stopped = None
    hold = "+cross" if run else ""
    facing = {p: (ctrl + v) % 256 * math.pi / 128 for p, v in PAD.items()}

    grow: dict[int, float] = {}                # extra bump radius for people that blocked the way
    closed: list[int] = []                     # triangles found locked on the way

    def plan():
        me = leader(m)
        others = []
        for e in entities(m):
            if e.model is None or e.index == me.index or not (e.radius and e.solid and e.visible):
                continue
            r = radius + e.radius + 4 + grow.get(e.index, 0.0)
            r = min(r, math.dist((e.x, e.y), (me.x, me.y)) - 2)    # never wall the leader in
            if math.dist((e.x, e.y), (x, y)) > radius + e.radius and r > 0:
                others.append((e.x, e.y, r))
        got = mesh.path((me.x, me.y), me.triangle, (x, y), goal_t, margin, others)
        if got is None:                        # people stand in every way: they may move, so walk at them
            got = mesh.path((me.x, me.y), me.triangle, (x, y), goal_t, margin)
        if got is None:
            who = [e.name or str(e.index) for e in entities(m) if e.model is not None and e.index != me.index
                   and e.solid and e.visible and math.dist((e.x, e.y), (x, y)) <= radius + e.radius]
            way = [e.name or str(e.index) for e in entities(m) if e.index in grow]
            raise WalkError(f"no way over the walkmesh from triangle {me.triangle} to {goal_t}"
                            + (f" (the spot is inside {who}'s bump circle)" if who else "")
                            + (f" (blocked by {way})" if way else ""))
        return got, (me.x, me.y)

    def free(p, me) -> bool:
        f = facing[p]
        return mesh.inside(me.x + math.sin(f) * radius, me.y - math.cos(f) * radius, me.triangle)

    pts, seg_from = plan()
    route = [[round(v) for v in p] for p in pts]
    wi = 1
    best, best_at = float("inf"), m.frames       # progress toward the current waypoint
    while True:
        me = leader(m)
        if stop and m.frames > start:
            stopped = interrupted(m)
            if stopped:
                break
        if m.frames - start > limit:
            raise WalkError(f"not at ({x:.0f}, {y:.0f}) after {limit} frames: at ({me.x:.0f}, {me.y:.0f}) "
                            f"triangle {me.triangle}, path {route}")
        tx, ty = pts[wi]
        d = math.dist((me.x, me.y), (tx, ty))
        last = wi == len(pts) - 1
        if last and d <= near:
            break
        if not last and d <= max(12.0, 3 * step):
            seg_from, wi = (tx, ty), wi + 1
            best, best_at = float("inf"), m.frames
            continue
        if d < best - 1:
            best, best_at = d, m.frames
        elif m.frames - best_at > 30:               # no closer for half a second
            if stop and interrupted(m):
                continue                             # caught at the top of the loop
            if last and (d <= near + 2 * radius or _at_feet(m, me, x, y, radius)):
                # as near as walls and people let it get, or the spot is at someone's feet (a save point's
                # crystal). Someone touching the leader who walks about (Kalm's man on the upper walkway,
                # where the load time puts him: T497) is waited out first, then the walk goes on.
                if waits < 20 and _walker_near(m, me, radius):
                    waits += 1
                    best, best_at = float("inf"), m.frames
                    continue
                break
            if not last and d <= 2 * radius:
                seg_from, wi = (tx, ty), wi + 1      # a corner the walls keep it off: on to the next
                best, best_at = float("inf"), m.frames
                continue
            replans += 1
            if replans > 8:
                raise WalkError(f"stuck at ({me.x:.0f}, {me.y:.0f}) triangle {me.triangle} on the way to "
                                f"({x:.0f}, {y:.0f}); path {route}")
            # someone in the way (or a part of the walkmesh a script locked): give
            # whoever is touching a wider berth, back off, step aside, plan again
            near_people = False
            for e in entities(m):
                if (e.model is not None and e.index != me.index and e.solid and e.visible
                        and math.dist((e.x, e.y), (me.x, me.y)) <= radius + e.radius + 16):
                    grow[e.index] = grow.get(e.index, 0.0) + 16.0
                    near_people = True
            route_tris = getattr(mesh, "last_route", None) or []
            if not near_people and me.triangle in route_tris:
                k = route_tris.index(me.triangle)
                ahead = route_tris[k + 1] if k + 1 < len(route_tris) else None
                if ahead is not None and ahead != goal_t:
                    mesh.closed.add(ahead)                 # locked by a script after all: go round,
                    if mesh.route(me.triangle, (me.x, me.y), goal_t, (x, y)) is None:
                        mesh.closed.discard(ahead)         # unless that was the only way
                    else:
                        closed.append(ahead)
            back = {v: k for k, v in PAD.items()}[(PAD[pad] + 128) % 256]
            m.run(8, back + hold)
            m.run(12, (a, b)[replans % 2] + hold)
            pts, seg_from = plan()
            route = [[round(v) for v in p] for p in pts]
            wi = 1
            best, best_at = float("inf"), m.frames
            continue
        h = heading(tx - me.x, ty - me.y)
        a, b, off = _pads_around(ctrl, h)
        # At the destination a wall slide can put the leader beside the planned
        # line. Steer toward the actual goal for the final two collision radii.
        if d < 3 * step or (last and d <= near + 2 * radius):
            order = [a, b] if off < 16 else [b, a]
        else:                                        # the one that ends nearer the line first
            seg = math.dist(seg_from, (tx, ty)) or 1.0
            def dev(p):
                f = facing[p]
                return abs(_cross(seg_from, (tx, ty), (me.x + math.sin(f) * step, me.y - math.cos(f) * step))) / seg
            order = sorted((a, b), key=dev)
        order += sorted((p for p in PAD if p not in (a, b)),
                        key=lambda p: abs((facing[p] / math.pi * 128 - h + 128) % 256 - 128))
        pad = next((p for p in order[:4] if free(p, me)), order[0])
        m.run(1, pad + hold)
    crossed = None
    line_entity = entity(m, to) if to is not None and stopped is None else None
    if line_entity and line_entity.line and not _line_waits_for_pad(m, line_entity):
        # Cross the trigger in the direction of approach (e.g. MTNVL3's bridge).
        x1, y1, _, x2, y2, _ = line_entity.line
        ln = math.hypot(x2 - x1, y2 - y1) or 1.0
        nx, ny = (y2 - y1) / ln, -(x2 - x1) / ln
        me = leader(m)
        sx, sy = pts[-2] if len(pts) > 1 else (me.x, me.y)
        if (sx - x) * nx + (sy - y) * ny > 0:
            nx, ny = -nx, -ny                        # away from the side the walk came from
        pad = pad_for(m, nx, ny, ctrl)
        for _ in range(int(CROSS / step) * 2 + 4):
            m.run(1, pad + hold)
            stopped = interrupted(m) if stop else None
            if stopped:
                break
        me = leader(m)
        crossed = round((me.x - x) * nx + (me.y - y) * ny)
    me = leader(m)
    return {"frames": m.frames - start, "path": route, "at": [round(me.x), round(me.y), me.triangle],
            "goal": [round(x), round(y), goal_t], "reached": math.dist((me.x, me.y), (x, y)) <= near,
            "distance": round(math.dist((me.x, me.y), (x, y))), "stopped": stopped, "replans": replans,
            "closed": sorted(mesh.closed), "locked": sorted(mesh.locked), "crossed": crossed}


def place(m, x: float | None = None, y: float | None = None, triangle: int | None = None,
          direction: int | None = None) -> dict:
    """Put the leader at (x, y) (or the middle of `triangle`) by poking its
    model: no walking, so no line or gateway on the way fires."""
    mesh = Mesh.read(m)
    me = leader(m)
    if x is None:
        x, y = mesh.centroid(triangle)
    t = triangle if triangle is not None else mesh.locate(x, y, me.z)
    if t is None:
        raise WalkError(f"({x:.0f}, {y:.0f}) is not on the walkmesh")
    z = mesh.height(t, x, y)
    base = MODELS + MODEL_SIZE * me.model
    m.poke(base + M_X, struct.pack("<3i", int(x * 4096), int(y * 4096), int(z * 4096)))
    m.poke(base + M_TRIANGLE, struct.pack("<H", t))
    if direction is not None:
        m.poke(base + M_DIR, bytes([direction & 0xFF]))
    m.run(2)
    me = leader(m)
    return {"at": [round(me.x), round(me.y), me.triangle], "z": round(z)}


def face(m, x: float, y: float, frames: int = 2) -> str:
    """Turn the leader toward (x, y) with a short press of the nearest pad direction."""
    me = leader(m)
    pad = pad_for(m, x - me.x, y - me.y)
    want = (control_direction(m) + PAD[pad]) & 0xFF
    for _ in range(30):
        m.run(frames, pad)
        m.run(2)
        now = leader(m).direction
        # the leader turned (or already faced that way); a press in the map's first frames after a
        # warp is ignored, so press again until it takes (T497: kramer-gbike-arcade)
        if now != me.direction or now == want:
            break
        m.run(4)
    return pad


def _talk_requests(m, talk_at: int) -> list[tuple[int, int, int]]:
    """Program counter and script bounds for entities called by this talk script."""
    from .. import dialog
    script = m.read(R.FIELD_SCRIPT, m.u16(R.FIELD_SCRIPT + 4))
    bounds = dict(dialog.script_ranges(script))
    entries = entry_points(m)
    requests = set()
    for offset in dialog.disassemble(script, talk_at, bounds.get(talk_at, talk_at)) or ():
        if script[offset] in (1, 2, 3):  # REQ, REQSW, REQEW
            entity_id = script[offset + 1]
            if entity_id < len(entries):
                start = entries[entity_id][script[offset + 2] & 31]
                if start in bounds:
                    requests.add((SCRIPT_POS + 2 * entity_id, start, bounds[start]))
    return sorted(requests)


def talk(m, who: str | int, limit: int = 2400, wait: int = 120, run: bool = False) -> dict:
    """Walk up to entity `who` (name or index), face it and press Circle,
    like a player. Passes once its talk script (script 1) starts; then waits
    up to `wait` frames for the window it opens. People who walk about are
    followed (the spot is chosen again from where they are now). Returns
    {entity, spot, frames, script_pos, windows, tries}; raises WalkError if
    talking did nothing within `limit` frames."""
    from . import field as F
    ready(m)
    target = entity(m, who)
    if target.model is None:
        raise WalkError(f"entity {target.name or target.index} has no model to talk to"
                        + (" (a LINE: walk onto it)" if target.line else ""))
    # Some interactive props are painted on the background and hide their model.
    if not target.talkable:
        raise WalkError(f"{target.name or target.index} can't be talked to now (talkable={target.talkable}, "
                        f"visible={target.visible}): its scripts turned it off")
    mesh = Mesh.read(m)
    start = m.frames
    talk_at = target.scripts[TALK_SCRIPT]
    talk_end = min([p for p in set(target.scripts) if p > talk_at], default=0xFFFF)
    if talk_at == talk_end or m.u8(R.FIELD_SCRIPT + talk_at) == 0:
        raise WalkError(f"{target.name or target.index} has no talk script (script 1 is empty)")
    tries = []
    requests = _talk_requests(m, talk_at)

    def started() -> int | None:
        pos = m.u16(SCRIPT_POS + 2 * target.index)
        return pos if talk_at <= pos < talk_end else None

    def press(tgt) -> bool:
        face(m, tgt.x, tgt.y)
        # A switch can request the lift director and return within one frame.
        # Only count a callee that was outside the requested script before Circle.
        idle = [(pc, lo, hi) for pc, lo, hi in requests if not lo <= m.u16(pc) < hi]
        m.run(4, "circle")
        for _ in range(20):
            m.run(1)
            if started() is not None or F.windows(m) or any(lo <= m.u16(pc) < hi for pc, lo, hi in idle):
                return True
        return False

    was = None
    last_error = ""
    activated = False
    while m.frames - start < limit:
        me, tgt = leader(m), entity(m, target.index)
        bump = me.radius + tgt.radius
        moving = was is not None and math.dist(was, (tgt.x, tgt.y)) > 4
        was = (tgt.x, tgt.y)
        # A counter can stop the leader's centre outside TALKR while Circle
        # still reaches the person from the front of the leader's model.
        reach = max(bump + 16, tgt.talk + me.radius)
        if math.dist((me.x, me.y), (tgt.x, tgt.y)) <= reach and press(tgt):
            activated = True
            break
        if interrupted(m):
            raise WalkError(f"something else took over on the way to {target.name}: {interrupted(m)}")
        # a spot just outside the person's bump circle (or further, up to their talk
        # radius: an innkeeper behind a counter), on the leader's part of the walkmesh,
        # nearest the leader
        part = mesh.part_of()
        spots = []
        for r in sorted({bump + 6, bump + 30, tgt.talk - 24, tgt.talk - 8, reach}):
            if not bump + 6 <= r <= reach:
                continue
            for a in range(0, 256, 16):
                sx = tgt.x + math.sin(a * math.pi / 128) * r
                sy = tgt.y - math.cos(a * math.pi / 128) * r
                t = mesh.locate(sx, sy, tgt.z)
                if t is not None and part[t] == part[me.triangle]:
                    spots.append((r, math.dist((sx, sy), (me.x, me.y)), sx, sy, t))
            if spots:
                break
        if not spots:
            raise WalkError(f"no walkable spot within talking distance of {tgt.name} at ({tgt.x:.0f}, {tgt.y:.0f}) "
                            f"on the leader's part of the walkmesh (talk radius {tgt.talk})")
        r, _, sx, sy, t = min(spots, key=lambda q: q[1])
        tries.append([round(sx), round(sy)])
        try:                                    # someone walking about: short legs, then look again
            walk_to(m, sx, sy, triangle=t, near=6, run=run,
                    limit=max(60, min(90 if moving else 900, limit - (m.frames - start))))
        except WalkError as e:
            last_error = str(e)
            m.run(15)                           # let people move on before choosing again
    pos = started()
    if activated or pos is not None or F.windows(m):
        for _ in range(wait):                   # until the window has something in it
            ws = F.windows(m)
            if ws and any(w.text.strip() for w in ws):
                break
            m.run(1)
        return {"entity": target.as_dict(), "spot": tries[-1] if tries else None, "frames": m.frames - start,
                "script_pos": pos, "windows": [w.as_dict() for w in F.windows(m)], "tries": len(tries)}
    tgt = entity(m, target.index)
    raise WalkError(f"talking to {target.name or target.index} did nothing in {limit} frames ({len(tries)} spots "
                    f"tried, last {tries[-1:]}; entity at ({tgt.x:.0f}, {tgt.y:.0f}), talk radius {tgt.talk}; "
                    f"last walk: {last_error or 'reached'}; {R.snapshot(m)})")

"""Per-map lighter versions of field models (T345, docs/MODELS.md "Field-model RAM per map").

A map whose models end past the gateway preload (`budget.LIMIT`) gets lighter copies of the models
it loads for its own scenes, made at build time. Jerry's BCX stays as it is everywhere; the party
BCX files themselves never change. A converted party member who leads on such a map (Frank,
Elaine) walks with that map's lighter model there (checked in the emulator: Frank and Elaine
leading on CONVIL_1, Elaine on UJUNON1: stand, walk, run, face).

* **The cast the map loads itself** (DAT section 7 byte 5: a group scene's party members, not
  Jerry) becomes map-owned models in its BSX, the way FF7 keeps costume models there: the party
  member's bones, his BCX's stand, walk and run followed by the map's own clips for him (the
  scripts' animation numbers stay), and his parts decimated (`decimate`). Section 7 byte 7 (the
  character) and the BSX header's character byte become 0, so the loader takes the model from the
  BSX and stops loading his BCX there. His face byte stays: eyes and mouth are still the engine's
  FIELD.TDB overlays, and textured polygons (the eye and mouth polygons) are never touched.
* If that is not enough, **the map's own models** (the named cast, NPCs) are decimated in place.
* A map that is still past the limit after the heaviest cut is fitted again with **shared rotation
  tracks** (`ModelFile.share_rotations`, T470): animation blocks with the same rotation tracks store
  them once and the others' headers point into them. Lossless (the engine reads the rotations at
  the header's offset; checked on NVMKIN22's flashback, frame for frame), and it saves the most where
  a re-proportioned party member's refitted clips are copies of blocks NPCs also play (the copy
  differs only in the hip height). Only maps that cannot fit without it get it, so a build whose
  maps all fit lays out its files as before.

`fit(...)` picks the lightest change for which the map's worst case (`budget.live_end`) ends
`RESERVE` bytes below the limit: a polygon cap on the cast (the heaviest lose the most) down to
about FF7's own party models, then the map's own models, then both further (see `fit`).

`decimate` is a quadric edge collapse per part: an edge collapses to the quadric's best point
near it, triangle corners keep their own colour and normal index (gouraud stays gouraud),
vertices on a part's open edges, on colour seams (a collar's outline) and on textured polygons
never move (no cracks at the joints, outlines and eyes untouched), collapses that flip or sliver a
triangle are refused, and small parts (under 12 triangles) are kept whole. Afterwards triangle
pairs that form one of the GPU's quads with the same corner colours become a quad again, and a
polygon whose corners share one colour and normal becomes flat.
"""

from __future__ import annotations

import heapq
import math
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import budget, surfaces
from .psx import KIND, KINDS, PARTY_FILES, Animation, Mesh, Model, ModelFile, Part, Poly, _mesh_bytes

RESERVE = 4096            # bytes kept free under the limit after a fit
STEPS = [round(1 - 0.05 * i, 2) for i in range(1, 14)]   # 0.95 … 0.35 (the map's own models)
FLOOR = 240               # the lowest polygon cap for the cast
FF7_LEVEL = 360           # caps down to about FF7's own party models come first ...
OWN_FIRST = 0.7           # ... then the map's own models down to this, then both further


def castable(e: budget.Entry) -> bool:
    """A party member the map loads itself, other than Jerry (the player walks with him: he keeps
    his BCX everywhere)."""
    return e.enabled and e.party and e.character != 1
SMALL = 12                # parts with fewer triangles stay whole
SEAM = 24                 # corner colours further apart than this (any channel) mark a seam that stays
MIN_COS = 0.6             # a collapse may turn a triangle's normal by at most ~53 degrees
SLIVER = 0.15             # nor leave a triangle thinner than this (2 x area / longest edge squared)


# -- decimation ---------------------------------------------------------------------------------

def _tris(mesh: Mesh) -> tuple[list[tuple[tuple[int, int, int], tuple]], list[Poly]]:
    """Triangles eligible for reduction, plus textured polygons and their skin backings."""
    tris, keep = [], []
    # Keep the cutout and its skin backing in the same depth bucket at every LOD.
    textured_halves = {t for p in mesh.polys if KINDS[p.kind].textured
                       for t in surfaces.triangle_keys(p, mesh.vertices)}
    for p in mesh.polys:
        k = KINDS[p.kind]
        if k.textured or (textured_halves and textured_halves.issuperset(surfaces.triangle_keys(p, mesh.vertices))):
            keep.append(p)
            continue
        cols = p.corner_colors()
        if k.corners == 3:
            tris.append((tuple(p.v[:3]), tuple(cols[:3])))
        else:                                        # strips: 0 1 2, 1 3 2
            tris.append(((p.v[0], p.v[1], p.v[2]), (cols[0], cols[1], cols[2])))
            tris.append(((p.v[1], p.v[3], p.v[2]), (cols[1], cols[3], cols[2])))
    return tris, keep


def _normal(a, b, c) -> np.ndarray:
    return -np.cross(b - a, c - a)       # outward in the model's y-down frame (docs/FORMATS.md)


def decimate(mesh: Mesh, keep: float) -> Mesh:
    """A copy of `mesh` with about `keep` of its untextured triangles (see the module doc)."""
    tris, preserved = _tris(mesh)
    target = max(1, math.ceil(keep * len(tris)))
    if len(tris) < SMALL or target >= len(tris):
        return _copy(mesh)
    pos = np.array([v[:3] for v in mesh.vertices], dtype=np.float64)
    nv = len(pos)
    alive = [True] * len(tris)
    tv = [list(t[0]) for t in tris]
    tc = [list(t[1]) for t in tris]
    # locked: textured polygons' vertices and the open edges of the untextured surface
    locked = np.zeros(nv, bool)
    for p in preserved:
        locked[list(p.v)] = True
    edges: dict[tuple[int, int], int] = {}
    for v in tv:
        for i in range(3):
            e = tuple(sorted((v[i], v[(i + 1) % 3])))
            edges[e] = edges.get(e, 0) + 1
    for (a, b), n in edges.items():
        if n != 2:
            locked[a] = locked[b] = True
    # colour seams: a vertex whose triangles give it clearly different colours (a collar, a cuff)
    seen: dict[int, tuple[int, int, int]] = {}
    for v, cs in zip(tv, tc):
        for x, col in zip(v, cs):
            rgb = col[:3]
            if x in seen and max(abs(p - q) for p, q in zip(seen[x], rgb)) > SEAM:
                locked[x] = True
            seen.setdefault(x, rgb)
    # quadrics
    Q = np.zeros((nv, 4, 4))
    for v in tv:
        a, b, c = pos[v[0]], pos[v[1]], pos[v[2]]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n)
        if area == 0:
            continue
        n = n / area
        plane = np.append(n, -n @ a)
        Q[v] += area * np.outer(plane, plane)          # all three corners
    around: list[set[int]] = [set() for _ in range(nv)]
    for t, v in enumerate(tv):
        for x in v:
            around[x].add(t)

    def place(a: int, b: int) -> tuple[float, np.ndarray] | None:
        """The cost and position of merging edge (a, b) (into a): the quadric's optimum when it is
        well defined and both ends may move, else the better end or the midpoint."""
        if locked[a] and locked[b]:
            return None
        q = Q[a] + Q[b]
        if locked[a] or locked[b]:
            cands = [pos[a] if locked[a] else pos[b]]
        else:
            cands = [pos[a], pos[b], (pos[a] + pos[b]) / 2]
            m = q[:3, :3]
            if abs(np.linalg.det(m)) > 1e-9:
                x = np.linalg.solve(m, -q[:3, 3])
                lo, hi = np.minimum(pos[a], pos[b]), np.maximum(pos[a], pos[b])
                span = np.linalg.norm(pos[a] - pos[b])
                if np.all(x >= lo - span) and np.all(x <= hi + span):    # stays near the edge
                    cands.append(x)
        best = None
        for x in cands:
            h = np.append(x, 1.0)
            c = float(h @ q @ h) + 0.01 * float(np.sum((pos[a] - pos[b]) ** 2))
            if best is None or c < best[0]:
                best = (c, np.round(x))
        return best

    def ok(a: int, b: int, x: np.ndarray) -> bool:
        for t in around[a] | around[b]:
            if not alive[t] or (a in tv[t] and b in tv[t]):
                continue
            pts = [pos[v] for v in tv[t]]
            before = _normal(*pts)
            pts = [x if v in (a, b) else pos[v] for v in tv[t]]
            after = _normal(*pts)
            nb, na = np.linalg.norm(before), np.linalg.norm(after)
            if na == 0 or (nb > 0 and before @ after < MIN_COS * nb * na):
                return False
            longest = max(np.sum((pts[i] - pts[(i + 1) % 3]) ** 2) for i in range(3))
            if na < SLIVER * longest and na < nb:
                return False
        return True

    heap: list[tuple[float, int, int, int]] = []
    stamp = [0] * nv

    def push(a: int, b: int) -> None:
        r = place(a, b)
        if r is not None:
            heapq.heappush(heap, (r[0], stamp[a] + stamp[b], min(a, b), max(a, b)))

    for (a, b) in edges:
        push(a, b)
    count = len(tris)
    gone = np.zeros(nv, bool)
    while count > target and heap:
        c, st, a, b = heapq.heappop(heap)
        if gone[a] or gone[b] or st != stamp[a] + stamp[b]:
            continue                                   # stale entry
        if not any(alive[t] and b in tv[t] for t in around[a]):
            continue                                   # no longer neighbours
        r = place(a, b)
        if r is None or not ok(a, b, r[1]):
            continue
        if locked[b] and not locked[a]:
            a, b = b, a                                # the surviving vertex is the locked one
        pos[a] = r[1]
        for t in list(around[b]):
            if not alive[t]:
                continue
            if a in tv[t]:
                alive[t] = False
                count -= 1
                continue
            tv[t] = [a if x == b else x for x in tv[t]]
            around[a].add(t)
        gone[b] = True
        Q[a] += Q[b]
        stamp[a] += 1
        nbrs = {x for t in around[a] if alive[t] for x in tv[t] if x != a}
        for x in nbrs:
            push(a, x)
    out_tris = [(tuple(tv[t]), tuple(tc[t])) for t in range(len(tris)) if alive[t] and len(set(tv[t])) == 3]
    verts = [(int(pos[i][0]), int(pos[i][1]), int(pos[i][2]), mesh.vertices[i][3]) for i in range(nv)]
    result = _rebuild(mesh, out_tris, preserved, verts)
    # A closed cuff or ankle can flatten against another surface. Either
    # winding alone still passes the normal and sliver tests above.
    sheets = _layered_caps(result)
    if sheets and sheets - _layered_caps(mesh):
        return decimate(mesh, (target + len(tris)) / (2 * len(tris)))
    return result


def _layered_caps(mesh: Mesh) -> set:
    return surfaces.layered_caps({t for p in mesh.polys if not KINDS[p.kind].textured
                                 for t in surfaces.triangle_keys(p, mesh.vertices)})


def _pair(tris: list[tuple[tuple, tuple]], verts: list | None = None) -> tuple[list[tuple[tuple, tuple]], list[tuple[tuple, tuple]]]:
    """Triangle pairs that are one GPU quad with the same corner colours -> quads. A quad (a, b, c, d)
    draws (a, b, c) and (b, d, c): triangle i read as (a, b, c) pairs with a triangle j read as
    (b, d, c), i.e. one that runs c -> b."""
    normals = [surfaces.normal(*(verts[i] for i in v)) for v, _ in tris] if verts is not None else None
    runs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for j, (v, _) in enumerate(tris):
        for k in range(3):                         # rotation k: (v[k], v[k+1], v[k+2]); it runs v[k+2] -> v[k]
            runs.setdefault((v[(k + 2) % 3], v[k]), []).append((j, k))
    used, quads = set(), []
    for i, (v, c) in enumerate(tris):
        if i in used:
            continue
        for r in range(3):
            a, b, cc = v[r], v[(r + 1) % 3], v[(r + 2) % 3]
            ca, cb, ccc = c[r], c[(r + 1) % 3], c[(r + 2) % 3]
            for j, k in runs.get((cc, b), []):
                if j == i or j in used:
                    continue
                if normals is not None and not surfaces.flat_pair(normals[i], normals[j]):
                    continue
                w, d = tris[j]
                x = [(w[(k + m) % 3], d[(k + m) % 3]) for m in range(3)]     # (b, y, c)
                if x[0][0] != b or x[2][0] != cc or x[1][0] in (a, b, cc):
                    continue
                if x[0][1] != cb or x[2][1] != ccc:
                    continue
                quads.append(((a, b, cc, x[1][0]), (ca, cb, ccc, x[1][1])))
                used |= {i, j}
                break
            if i in used:
                break
    rest = [t for i, t in enumerate(tris) if i not in used]
    return rest, quads


def _rebuild(mesh: Mesh, tris: list, preserved: list[Poly], verts: list | None = None) -> Mesh:
    verts = verts or mesh.vertices
    tris, quads = _pair(tris, verts)
    polys = []
    for v, c in tris:
        flat = len(set(c)) == 1
        polys.append(Poly(KIND["f3" if flat else "g3"], tuple(v), (c[0],) if flat else tuple(c)))
    for v, c in quads:
        flat = len(set(c)) == 1
        polys.append(Poly(KIND["f4" if flat else "g4"], tuple(v), (c[0],) if flat else tuple(c)))
    polys = surfaces.stitched(preserved + list(surfaces.visible_halves(polys, verts)), verts)
    polys = surfaces.coherent_polys(polys, verts)
    used = sorted({x for p in polys for x in p.v})
    remap = {old: new for new, old in enumerate(used)}
    polys = [replace(p, v=tuple(remap[x] for x in p.v)) for p in polys]
    out = Mesh([verts[i] for i in used], polys, list(mesh.flags), list(mesh.texcoords))
    out.sort()
    # A near-full reduction can split more strips than it collapses. The
    # original part already fits the native one-byte polygon counts.
    return _copy(mesh) if max(out.counts()) > 255 else out


def _copy(mesh: Mesh) -> Mesh:
    return Mesh(list(mesh.vertices), [Poly(p.kind, p.v, p.colors, p.uv, p.control, p.pad) for p in mesh.polys],
                list(mesh.flags), list(mesh.texcoords), mesh.head, mesh.tail)


# -- a map's lighter cast -----------------------------------------------------------------------

@dataclass
class Plan:
    """What `fit` changed on one map (for the build log and the docs)."""
    name: str
    cap: int | None = None                 # the cast's polygon cap (None: the cast kept whole)
    keep_own: float = 1.0                  # the map's own models: kept fraction
    polygons: dict[str, tuple[int, int]] = field(default_factory=dict)   # party member: before, after
    before: int = 0                        # worst-case margin before / after
    after: int = 0
    shared: int = 0                        # bytes the shared rotation tracks saved (0: not shared)

    def line(self) -> str:
        bits = []
        if self.polygons:
            bits.append("map-owned " + ", ".join(f"{k} {a}->{b}" for k, (a, b) in self.polygons.items())
                        + " polygons")
        if self.keep_own < 1:
            bits.append(f"its own models at {self.keep_own:.0%}")
        if self.shared:
            bits.append(f"shared rotation tracks ({self.shared:,} bytes)")
        detail = '; '.join(bits) or ('shared identical meshes' if self.after > self.before else 'unchanged')
        return (f"{self.name}: {detail}; worst-case margin "
                f"{self.before:,} -> {self.after:,} bytes under {budget.LIMIT:#x}")


def polygons(mf: ModelFile, m: Model) -> int:
    return sum(len(mf.meshes[p.mesh].polys) for p in m.parts)


def load_config(path: Path) -> dict:
    """mod/models/field/lod.toml: [map.NAME] cap (the cast's polygons) / keep_own pin a map's
    change; skip = true leaves a map alone (the budget check then decides)."""
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text()).get("map", {})


_CACHE: dict[tuple, Mesh] = {}


def _decimated(key: tuple, mesh: Mesh, keep: float) -> Mesh:
    """decimate(), remembered per (file, mesh, fraction): fitting tries many caps on the same models.
    The result is shared: nothing downstream edits a mesh in place."""
    k = key + (keep,)
    if k not in _CACHE:
        if len(_CACHE) > 20000:
            _CACHE.clear()
        _CACHE[k] = decimate(mesh, keep)
    return _CACHE[k]


def make_variant(bsx: ModelFile, index: int, bcx: ModelFile, keep: float, key: tuple = ()) -> None:
    """Model `index` of `bsx` (a party member) becomes map-owned: the BCX's bones, decimated parts
    and its three animations ahead of the map's clips for him."""
    m = bsx.models[index]
    b = bcx.models[0]
    parts = []
    for p in b.parts:
        mesh = bcx.meshes[p.mesh]
        bsx.meshes.append(_decimated(key + (p.mesh,), mesh, keep) if key else decimate(mesh, keep))
        parts.append(Part(len(bsx.meshes) - 1, p.bone, p.lighting, p.prec))
    first = len(bsx.animations)
    for a in b.animations:
        src = bcx.animations[a]
        bsx.animations.append(Animation(src.frames, list(src.channels), [list(t) for t in src.translations],
                                        list(src.statics), list(src.rotations), src.head, src.tail))
    anims = list(range(first, first + len(b.animations))) + list(m.animations)
    frames = {k: v for k, v in b.frames.items()}
    frames.update({slot + len(b.animations): n for slot, n in m.frames.items()})
    h = bytearray(m.header)
    h[1] = 0                                   # character: none (the model is the BSX's)
    h[18] = h[30] = h[42] = 0                  # its bones, parts and animations number from 0
    bsx.models[index] = Model(list(b.bones), parts, anims, bytes(h), frames)


def shrink_own(bsx: ModelFile, index: int, keep: float, key: tuple = ()) -> None:
    m = bsx.models[index]
    for p in m.parts:
        users = [x for x in bsx.models for q in x.parts if q.mesh == p.mesh]
        mesh = _decimated(key + (p.mesh,), bsx.meshes[p.mesh], keep) if key else decimate(bsx.meshes[p.mesh], keep)
        if len(users) > 1:                     # shared with another model: give this one its own copy
            bsx.meshes.append(mesh)
            p.mesh = len(bsx.meshes) - 1
        else:
            bsx.meshes[p.mesh] = mesh


def _share_meshes(bsx: ModelFile) -> None:
    """Store identical rigid geometry once, as native BSX part headers permit.

    Each part retains its own bone, lighting, texture setup and runtime packet
    allocation. Only mesh blocks with the same bytes *and* record layout alias.
    """
    unique = []
    index_by_block = {}
    remap = []
    for mesh in bsx.meshes:
        key = (len(mesh.vertices), tuple(mesh.counts()), len(mesh.flags), len(mesh.texcoords), _mesh_bytes(mesh))
        if key not in index_by_block:
            index_by_block[key] = len(unique)
            unique.append(mesh)
        remap.append(index_by_block[key])
    for model in bsx.models:
        for part in model.parts:
            part.mesh = remap[part.mesh]
    bsx.meshes = unique


def runtime_buffer(bsx: ModelFile, bcx: dict[int, ModelFile]) -> int:
    """The BSX header's reservation: every model's packets, party members' from their BCX."""
    total = 0
    for m in bsx.models:
        if m.character in PARTY_FILES:
            b = bcx[m.character]
            total += b.model_buffer(b.models[0])
        else:
            total += bsx.model_buffer(m)
    return total


def movie_packet_buffer(bsx_raw: bytes, dat_raw: bytes, bcx: dict[int, budget.Bcx]) -> bytes:
    """Reserve GPU packets for the largest party that can enter the movie field."""
    from ..field import FieldDat

    bsx = ModelFile.parse(bsx_raw)
    ents = budget.entries(FieldDat.parse(dat_raw).sections[6])
    if len(ents) != len(bsx.models):
        raise ValueError("Movie field DAT and BSX have different model counts")
    required = 0
    conditional: dict[int, int] = {}
    for e in ents:
        if e.enabled:
            required += bcx[e.character].packets if e.party else bsx.model_buffer(bsx.models[e.index])
        elif e.party:
            conditional[e.character] = conditional.get(e.character, 0) + bcx[e.character].packets
    required += sum(sorted(conditional.values(), reverse=True)[:3])
    if required == bsx.buffer:
        return bsx_raw
    header = int.from_bytes(bsx_raw[4:8], "little")
    result = bytearray(bsx_raw)
    result[header + 12:header + 16] = required.to_bytes(4, "little")
    return bytes(result)


def _section7(dat_raw: bytes) -> tuple[int, int]:
    from ..field import FieldDat
    dat = FieldDat.parse(dat_raw)
    return dat.pointers[6] - dat.pointers[0] + 0x1C, int.from_bytes(dat.sections[6][2:4], "little")


def apply_plan(name: str, bsx_raw: bytes, dat_raw: bytes, bcx_raw: dict[int, bytes],
               cap: int | None, keep_own: float,
               bcx: dict[int, ModelFile] | None = None,
               share: bool = False) -> tuple[bytes, bytes, dict[str, tuple[int, int]]]:
    """The map with its cast (the party entries it enables) made map-owned, each cut to about `cap`
    polygons (a model already under it stays the party member's BCX), and its own models at
    `keep_own`: new (BSX, DAT) and the party members' polygon counts. `bcx`: the BCX files parsed
    (shared across calls, so decimations are remembered). `share`: rotation tracks stored once."""
    bsx = ModelFile.parse(bsx_raw)
    bcx = bcx or {k: ModelFile.parse(v) for k, v in bcx_raw.items()}
    at, n = _section7(dat_raw)
    dat = bytearray(dat_raw)
    ents = budget.entries(dat_raw[at:at + 4 + 8 * n])
    changed = {}
    for e in ents:
        if castable(e) and cap is not None and \
                polygons(bcx[e.character], bcx[e.character].models[0]) > cap:
            src = bcx[e.character]
            had = polygons(src, src.models[0])
            keep = min(1.0, cap / had)
            key = ("bcx", e.character, hash(bcx_raw[e.character]))
            while keep > 0.2:                  # the largest kept fraction that gets him under the cap
                got = sum(len(_decimated(key + (p.mesh,), src.meshes[p.mesh], keep).polys)
                          for p in src.models[0].parts)
                if got <= cap:
                    break
                keep = round(keep - 0.03, 2)
            make_variant(bsx, e.index, src, keep, key)
            m = bsx.models[e.index]
            rec = at + 4 + 8 * e.index
            dat[rec + 1], dat[rec + 2], dat[rec + 3] = len(m.bones), len(m.parts), len(m.animations)
            dat[rec + 7] = 0
            changed[PARTY_FILES[e.character]] = (had, polygons(bsx, m))
        elif not e.party and keep_own < 1:
            shrink_own(bsx, e.index, keep_own, (name, len(bsx_raw), hash(bsx_raw)))
    _share_meshes(bsx)
    bsx.buffer = runtime_buffer(bsx, bcx)
    bsx.share_rotations = bsx.share_rotations or share
    return bsx.build(), bytes(dat), changed


def fit(name: str, bsx_raw: bytes, dat_raw: bytes, bcx_raw: dict[int, bytes],
        pinned: dict | None = None, share: bool = False) -> tuple[bytes, bytes, Plan] | None:
    """The lightest change that brings the map's worst case `RESERVE` under the limit, or the pinned
    one; None when the map fits as it is. In order of how much it shows: the cast's polygon cap
    (steps of 10: the heaviest models lose the most, models under the cap stay whole) down to
    about FF7's own models (`FF7_LEVEL`), then the map's own models (steps of 5 %) down to
    `OWN_FIRST`, then the cap down to `FLOOR`, then the map's own models further. `share`: every
    try with shared rotation tracks (`fit_all` asks for it when the heaviest try is still over)."""
    bcx = {k: budget.Bcx.of(v) for k, v in bcx_raw.items()}
    at, n = _section7(dat_raw)

    def margin(bsx: bytes, dat: bytes) -> int:
        return budget.live_end(name, bsx, budget.entries(dat[at:at + 4 + 8 * n]), bcx).margin

    pinned = pinned or {}
    if pinned.get("skip"):
        return None
    before = margin(bsx_raw, dat_raw)
    if "cap" in pinned or "keep_own" in pinned:
        tries = [(pinned.get("cap"), float(pinned.get("keep_own", 1.0)))]
    elif before >= 0:
        return None
    else:
        ents = budget.entries(dat_raw[at:at + 4 + 8 * n])
        cast = [ModelFile.parse(bcx_raw[e.character]) for e in ents if castable(e)]
        top = max((polygons(c, c.models[0]) for c in cast), default=0)
        caps = list(range(top - top % 10, FLOOR - 1, -10))
        if not caps:                 # no cast to lighten, or all of it already under FLOOR (Air Bud's RED, 217: T562)
            tries = [(None, k) for k in STEPS]
        else:
            first = [c for c in caps if c >= FF7_LEVEL] or caps[:1]
            later = [c for c in caps if c < first[-1]]
            own = [k for k in STEPS if k >= OWN_FIRST]
            tries = ([(c, 1.0) for c in first] + [(first[-1], k) for k in own]
                     + [(c, own[-1]) for c in later] + [(caps[-1], k) for k in STEPS if k < own[-1]])
    if not pinned and before < 0:
        tries.insert(0, (None, 1.0))
    parsed = {k: ModelFile.parse(v) for k, v in bcx_raw.items()}
    done: dict[int, tuple] = {}

    def attempt(i: int) -> tuple:
        if i not in done:
            cap, ko = tries[i]
            bsx, dat, changed = apply_plan(name, bsx_raw, dat_raw, bcx_raw, cap, ko, parsed, share)
            done[i] = (bsx, dat, cap, ko, changed, margin(bsx, dat))
        return done[i]

    lo, hi = 0, len(tries) - 1               # tries go from the lightest change to the heaviest
    if attempt(hi)[5] < RESERVE:
        lo = hi                              # nothing fits: the heaviest (the check then decides)
    while lo < hi:                           # the first try that fits (margins grow along the list)
        mid = (lo + hi) // 2
        if attempt(mid)[5] >= RESERVE:
            hi = mid
        else:
            lo = mid + 1
    best = attempt(lo)[:5]
    bsx, dat, cap, ko, changed = best
    plan = Plan(name, cap if changed else None, ko, changed, before, margin(bsx, dat))
    if share:
        plain = ModelFile.parse(bsx)
        plain.share_rotations = False
        plan.shared = len(plain.build()) - len(bsx)
    return bsx, dat, plan


def fit_all(lib, files: dict[str, bytes], config: dict | None = None) -> tuple[dict[str, bytes], list[Plan]]:
    """Every map of the disc whose worst case is past the limit (or that lod.toml pins), fitted:
    the BSX and DAT files that changed (on top of `files`, an import's result) and the plans."""
    from .. import lzss
    config = config or {}

    def raw(path: str) -> bytes:
        if path in files:
            return files[path]
        if path in lib.overrides:
            return lib.overrides[path]
        return lzss.decompress(lib.disc.read(path))

    bcx_raw = {k: raw(f"FIELD/{n}.BCX") for k, n in PARTY_FILES.items()}
    survey = {b.name: b for b in budget.survey(lib, files)}
    out, plans = {}, []
    for name in sorted(survey):
        if name.startswith(budget.EXEMPT_PREFIXES):
            continue
        pinned = config.get(name)
        if survey[name].margin >= 0 and not pinned:
            continue
        r = fit(name, raw(f"FIELD/{name}.BSX"), raw(f"FIELD/{name}.DAT"), bcx_raw, pinned)
        if r is not None and r[2].after < 0:
            # still over at the heaviest cut: fit again with the rotation tracks stored once
            r = fit(name, raw(f"FIELD/{name}.BSX"), raw(f"FIELD/{name}.DAT"), bcx_raw, pinned, share=True)
        if r is None:
            continue
        bsx, dat, plan = r
        out[f"FIELD/{name}.BSX"] = bsx
        if dat != raw(f"FIELD/{name}.DAT"):
            out[f"FIELD/{name}.DAT"] = dat
        plans.append(plan)
    # LAST4_3.BIN plays from RAM on this map. Reserving packets for the entire
    # selectable roster leaves the movie stuck before the Jenova encounter.
    if "LAS4_4" in survey:
        path = "FIELD/LAS4_4.BSX"
        bsx = out[path] if path in out else raw(path)
        dat_path = "FIELD/LAS4_4.DAT"
        dat = out[dat_path] if dat_path in out else raw(dat_path)
        sized = movie_packet_buffer(bsx, dat, {k: budget.Bcx.of(v) for k, v in bcx_raw.items()})
        if sized != bsx:
            out[path] = sized
    return out, plans

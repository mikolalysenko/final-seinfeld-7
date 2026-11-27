"""The world map's party and riding-bird models: WORLD/WM0-3.BSZ and WORLD/WM0-8{,S}.TXZ
(T606, T567; docs/FORMATS.md "Playable highway models").

Each bank is an LZSS file the world map loads at a fixed address. Decoded it starts with a
section table: u32 N (the section count: 2 in WM*.BSZ, 12 in WM*.TXZ), then N u32 offsets from
byte 4 (the first is 4*N, the second 4*N + S), then section 0 — the runtime model array
(u32 count, the absolute pointer to its first 36-byte FieldModel header, u32 S: its byte size) —
followed by the remaining sections (textures / environment data, kept verbatim). The array uses
the field-model layout with absolute pointers: headers, every model's bone/part/animation tables
in turn, every mesh, every animation.

Matched by skeleton and parts against the field party files (`CAST`): WM0.BSZ is Cloud, WM1.BSZ
Tifa, WM2.BSZ Cid (the three leaders FF7 walks the map with), and WM3.BSZ all nine plus the two
riding birds (models 9 and 10, T567). The live overworld riding chocobo loaded at 0x8013A800
actually lives in section 0 of WORLD/WM0-8{,S}.TXZ (`RIDING_BANKS`: model 0 in WM0/WM0S, models
0 and 1 sharing meshes in WM1-8/WM1S-8S, identical across all three discs).

`cast(...)` puts the mod's field model of each party member on its world-map model: its bones
and parts, the world map's own clips refitted to the new bones' height (`proportions.Refit`),
its eye and mouth polygons (FIELD.TDB overlays, which the world map does not load) left out,
decimated (`lod.decimate`) to no more polygons than FF7's model had (fewer where the bank's
slot needs it), and a part over FF7's largest part on the map (103 vertices) split in two on
its bone.

Nothing in FF7's file tables that the build knows points at these files, so they cannot move:
each rebuilt bank must compress to no more than its slot on the disc (`Disc.replace` zero pads),
and its model array stays at its old size (zero padded), so the later sections and the file's
layout in RAM do not move either.
"""
from __future__ import annotations

import hashlib
import re
import struct
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from . import config, lzss
from .fieldmodel import lod, proportions, psx
from .fieldmodel.runtime import runtime_models

BANKS = tuple(f"WORLD/WM{n}.BSZ" for n in range(4))
# The 18 overworld vehicle/entity banks whose section 0 (at 0x8013A800) holds the live riding
# chocobo(s): model 0 in WM0{,S}.TXZ and models 0 & 1 (shared meshes) in WM1-8{,S}.TXZ (T567).
RIDING_BANKS: dict[str, tuple[int, ...]] = {
    "WORLD/WM0.TXZ": (0,),
    "WORLD/WM0S.TXZ": (0,),
    **{f"WORLD/WM{n}{s}.TXZ": (0, 1) for n in range(1, 9) for s in ("", "S")},
}
# the field party file (FIELD/<NAME>.BCX) each world-map model is: same bone tree and part bones
CAST = {
    "WORLD/WM0.BSZ": {0: "CLOUD"},
    "WORLD/WM1.BSZ": {0: "TIFA"},
    "WORLD/WM2.BSZ": {0: "CID"},
    "WORLD/WM3.BSZ": {0: "CLOUD", 1: "BALLET", 2: "TIFA", 3: "EARITH", 4: "RED", 5: "YUFI",
                      6: "KETCY", 7: "VINCENT", 8: "CID"},
}
_WORLD_GLTF = re.compile(r"^(WM[0-3])-(\d+)$", re.IGNORECASE)
_CACHE_VERSION = b"worldmodel-v2"
MAX_VERTICES = 103          # FF7's largest part on the world map (WM3 model 5)
BUDGETS = tuple(1 - 0.02 * i for i in range(25))   # shares of FF7's polygon count tried in turn
UNTEXTURED = {"gt4": "g4", "gt3": "g3", "ft4": "f4", "ft3": "f3"}


@dataclass
class Bank:
    head: bytes                 # header + section table before section 0 (12 B for BSZ, 52 B for TXZ)
    base: int                   # section 0 model array's load address
    size: int                   # section 0 model array's byte slot (later sections follow)
    file: psx.ModelFile
    textures: bytes             # all sections after section 0, kept verbatim
    notes: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, blob: bytes) -> "Bank":
        raw = lzss.decompress(blob)
        if len(raw) < 24:
            raise ValueError("not a world-map model bank")
        n = struct.unpack_from("<I", raw, 0)[0]
        if n < 2 or 4 + 4 * n + 12 > len(raw):
            raise ValueError("not a world-map model bank")
        offs = struct.unpack_from(f"<{n}I", raw, 4)
        start = 4 + offs[0]
        if offs[0] != 4 * n or start + 12 > len(raw):
            raise ValueError("not a world-map model bank")
        count, pointer, size = struct.unpack_from("<III", raw, start)
        if offs[1] != offs[0] + size or start + size > len(raw) or not count:
            raise ValueError("not a world-map model bank")
        base = pointer - 12
        return cls(raw[:start], base, size, runtime_models(raw[start:start + size], base), raw[start + size:])

    def array(self) -> bytes:
        """The model array at its old size: headers, each model's tables, meshes and animations in
        the order the models first use them (FF7's own order, so an untouched bank comes back as
        it was), zero padded to the slot."""
        mf, base = self.file, self.base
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
        if len(out) > self.size:
            raise ValueError(f"world-map models need {len(out)} bytes, the bank's array holds {self.size}")
        for i, (model, at) in enumerate(zip(mf.models, blocks)):
            header = bytearray(model.header)
            header[2:5] = bytes((len(model.bones), len(model.parts), len(model.animations)))
            po = 4 * len(model.bones)
            ao = po + 32 * len(model.parts)
            struct.pack_into("<HHI", header, 24, po, ao, base + at)
            out[12 + 36 * i:48 + 36 * i] = header
            for j, b in enumerate(model.bones):
                struct.pack_into("<hbB", out, at + 4 * j, *b)
            for j, part in enumerate(model.parts):
                out[at + po + 32 * j:at + po + 32 * (j + 1)] = psx._part_header(
                    mf.meshes[part.mesh], part.lighting, part.bone, base - psx.PTR + mesh_at[part.mesh], part.prec)
            for j, ai in enumerate(model.animations):
                out[at + ao + 16 * j:at + ao + 16 * (j + 1)] = psx._anim_header(
                    mf.animations[ai], base - psx.PTR + anim_at[ai])
        used = len(out)
        out += bytes(self.size - len(out))
        struct.pack_into("<III", out, 0, len(mf.models), base + 12, self.size)
        self.used = used
        return bytes(out)

    def raw(self) -> bytes:
        return self.head + self.array() + self.textures

    def pack(self, *, max_chain: int = 256) -> bytes:
        return lzss.compress(self.raw(), max_chain=max_chain)


def polygons(mf: psx.ModelFile, model: psx.Model) -> int:
    return sum(len(mf.meshes[p.mesh].polys) for p in model.parts)


def untextured(mesh: psx.Mesh) -> psx.Mesh:
    """A copy of `mesh` for the world map: no FIELD.TDB eye and mouth polygons (type 0 and 1
    overlays: the map does not load the face sheet, and plain they would be dark quads over the
    face, which is modelled underneath), any other textured polygon plain in its own colours,
    gouraud polygons of one colour flat, colours and positions rounded, unused vertices gone."""
    polys = []
    for p in deepcopy(mesh.polys):
        kind = psx.KINDS[p.kind]
        if kind.textured:
            flag = mesh.flags[p.control & 15] if (p.control & 15) < len(mesh.flags) else 0
            if flag & 0x3F in (0, 1):
                continue
            p = psx.Poly(psx.KIND[UNTEXTURED[kind.name]], p.v, p.colors, (), 0,
                         p.pad[:1] if kind.corners == 3 and p.pad else b"")
            kind = psx.KINDS[p.kind]
        if kind.gouraud and len({c[:3] for c in p.colors}) == 1:
            # one colour on every corner: flat (half the bytes; only the per-corner normals go, which
            # a figure 20 pixels tall on the world map does not show)
            p = psx.Poly(psx.KIND[{"g3": "f3", "g4": "f4"}[kind.name]], p.v, p.colors[:1], (), 0, p.pad[:1])
        # colours to the 5 bits a channel the GPU keeps, positions to even units: the same figure,
        # and data LZSS packs tighter (the banks cannot grow, see the module doc)
        p.colors = tuple((*(min(248, (x + 4) // 8 * 8) for x in c[:3]), c[3]) for c in p.colors)
        polys.append(p)
    used = sorted({i for p in polys for i in p.v})
    remap = {old: new for new, old in enumerate(used)}
    for p in polys:
        p.v = tuple(remap[i] for i in p.v)
    out = deepcopy(mesh)
    out.polys = sorted(polys, key=lambda p: p.kind)      # the file groups polygons by kind
    out.vertices = [(_even(x), _even(y), _even(z), w) for x, y, z, w in (mesh.vertices[i] for i in used)]
    out.flags, out.texcoords = [], []
    return out


def _even(v: int) -> int:
    return 2 * round(v / 2)


def _fit(meshes: list[psx.Mesh], budget: int) -> list[psx.Mesh]:
    """Decimate the parts over `lod.SMALL` polygons by one factor until the model fits `budget`."""
    def total(ms):
        return sum(len(m.polys) for m in ms)
    if total(meshes) <= budget:
        return meshes
    big = [len(m.polys) > lod.SMALL for m in meshes]
    lo, hi, best = 0.05, 1.0, None
    for _ in range(14):
        k = (lo + hi) / 2
        trial = [lod.decimate(m, k) if b else m for m, b in zip(meshes, big)]
        if total(trial) <= budget:
            best, lo = trial, k
        else:
            hi = k
    if best is None:
        raise ValueError(f"cannot fit {total(meshes)} polygons into {budget}")
    return best


def split(mesh: psx.Mesh, max_vertices: int) -> list[psx.Mesh]:
    """`mesh` as meshes of at most `max_vertices` vertices each, polygons in order (the parts go
    on the same bone: FF7's own world-map models have up to 23 parts; highway.split_large_parts)."""
    if not mesh.polys:
        return []                        # a part that was only eye or mouth overlays
    if len(mesh.vertices) <= max_vertices:
        return [mesh]
    out, verts, polys, lookup = [], [], [], {}

    def flush():
        if polys:
            chunk = psx.Mesh(list(verts), sorted(polys, key=lambda p: p.kind), [], [], head=mesh.head)
            out.append(chunk)
        verts.clear(), polys.clear(), lookup.clear()

    for p in mesh.polys:
        if len(verts) + len(set(p.v) - lookup.keys()) > max_vertices:
            flush()
        for i in p.v:
            if i not in lookup:
                lookup[i] = len(verts)
                verts.append(mesh.vertices[i])
        q = deepcopy(p)
        q.v = tuple(lookup[i] for i in p.v)
        polys.append(q)
    flush()
    return out


def cast(bank: Bank, index: int, src: psx.ModelFile, model: psx.Model, *, budget: int | None = None,
         max_vertices: int = MAX_VERTICES) -> dict:
    """Put field model `model` (of `src`) on world-map model `index`: its bones and parts, the
    world map's clips refitted to them. Returns what changed."""
    mf = bank.file
    m = mf.models[index]
    if [b[1] for b in m.bones] != [b[1] for b in model.bones] or \
            [p.bone for p in m.parts] != [p.bone for p in model.parts]:
        raise ValueError(f"world-map model {index}: bone tree or part bones differ from the field model")
    old = proportions.Body.of(mf, m)
    before = polygons(mf, m)
    budget = before if budget is None else budget
    lighting = {p.bone: p.lighting for p in m.parts}
    meshes = _fit([untextured(src.meshes[p.mesh]) for p in model.parts], budget)
    m.parts = []
    for p, mesh in zip(model.parts, meshes):
        for piece in split(mesh, max_vertices):
            m.parts.append(psx.Part(len(mf.meshes), p.bone, lighting.get(p.bone, p.lighting), 0))
            mf.meshes.append(piece)
    m.bones = deepcopy(model.bones)
    refit = proportions.Refit(old, proportions.Body.of(mf, m))
    refitted = 0
    for j, ai in enumerate(list(m.animations)):
        fitted = refit.apply(mf.animations[ai])
        if fitted is not None:
            m.animations[j] = len(mf.animations)
            mf.animations.append(fitted)
            refitted += 1
    return {"polygons": (before, polygons(mf, m)),
            "max_vertices": max(len(mf.meshes[p.mesh].vertices) for p in m.parts),
            "parts": (len(model.parts), len(m.parts)), "refitted": refitted, "clips": len(m.animations)}


def world_sources(mod: Path) -> dict[str, dict[int, Path]]:
    """Standalone world-map glTFs under `mod/models/world/WM<n>-<index>.glb|.gltf` (T567)."""
    folder = mod / "models" / "world"
    out: dict[str, dict[int, Path]] = {}
    if not folder.is_dir():
        return out
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in (".glb", ".gltf"):
            continue
        m = _WORLD_GLTF.fullmatch(p.stem)
        if not m:
            continue
        bank_path = f"WORLD/{m.group(1).upper()}.BSZ"
        out.setdefault(bank_path, {})[int(m.group(2))] = p
    return out


def import_gltf(bank: Bank, index: int, path: Path, normals, *, budget: int | None = None,
                max_vertices: int = MAX_VERTICES, source: str = "WORLD/WM3.BSZ") -> dict:
    """Import a standalone world-map glTF (e.g. mod/models/world/WM3-09.glb, T567) onto
    `bank.file.models[index]`. If the glTF changes nothing, the model stays untouched."""
    from .fieldmodel import importer, scene
    from .fieldmodel.gltf import Gltf

    mf = bank.file
    m = mf.models[index]
    view = scene.View(
        name=path.stem.upper(),
        source=source,
        index=index,
        file=mf,
        model=m,
        animations=[mf.animations[a] for a in m.animations],
        anim_names=[f"anim{k:02d}" for k in range(len(m.animations))],
        face=None,
    )
    changed, _ = importer.import_view(view, Gltf(path), normals)
    before = polygons(mf, m)
    if not changed:
        return {"polygons": (before, before),
                "max_vertices": max(len(mf.meshes[p.mesh].vertices) for p in m.parts),
                "parts": (len(m.parts), len(m.parts)), "refitted": 0, "clips": len(m.animations)}
    budget = before if budget is None else budget
    lighting = {p.bone: p.lighting for p in m.parts}
    raw_meshes = [untextured(changed.get(pi, mf.meshes[p.mesh])) for pi, p in enumerate(m.parts)]
    fitted = _fit(raw_meshes, budget)
    orig_parts = list(m.parts)
    m.parts = []
    for p, mesh in zip(orig_parts, fitted):
        for piece in split(mesh, max_vertices):
            m.parts.append(psx.Part(len(mf.meshes), p.bone, lighting.get(p.bone, p.lighting), 0))
            mf.meshes.append(piece)
    return {"polygons": (before, polygons(mf, m)),
            "max_vertices": max(len(mf.meshes[p.mesh].vertices) for p in m.parts),
            "parts": (len(orig_parts), len(m.parts)), "refitted": 0, "clips": len(m.animations)}


_CACHE: dict[tuple, tuple[dict[str, bytes], list[str]]] = {}


def _cache_dir() -> Path | None:
    d = config.WORK / "cache" / "worldmodel"
    try:
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        return None


def _pack_bank(bank: Bank, slot: int, *, fast_first: bool = False) -> bytes:
    """Compress `bank` to fit `slot`. Large TXZ banks try a shorter LZSS chain first (~4x faster)
    and fall back to full optimal matching (256) only if needed."""
    chains = (32, 256) if fast_first else (256,)
    data = b""
    for mc in chains:
        data = bank.pack(max_chain=mc)
        if len(data) <= slot:
            return data
    return data


def _apply_imported_meshes(bank: Bank, index: int, meshes: list[psx.Mesh], *, max_vertices: int = MAX_VERTICES) -> dict:
    """Install pre-fitted untextured part meshes onto `bank.file.models[index]` (sharing the
    one-time glTF import across all 18 WM*.TXZ riding-bird banks)."""
    mf = bank.file
    m = mf.models[index]
    before = polygons(mf, m)
    orig_parts = list(m.parts)
    if len(orig_parts) != len(meshes):
        raise ValueError(f"world-map model {index}: expected {len(orig_parts)} parts, got {len(meshes)}")
    lighting = {p.bone: p.lighting for p in orig_parts}
    m.parts = []
    for p, mesh in zip(orig_parts, meshes):
        for piece in split(mesh, max_vertices):
            m.parts.append(psx.Part(len(mf.meshes), p.bone, lighting.get(p.bone, p.lighting), 0))
            mf.meshes.append(piece)
    return {"polygons": (before, polygons(mf, m)),
            "max_vertices": max(len(mf.meshes[p.mesh].vertices) for p in m.parts),
            "parts": (len(orig_parts), len(m.parts)), "refitted": 0, "clips": len(m.animations)}


def patch(disc, mod: Path, log=print) -> dict[str, bytes]:
    """The world-map banks with the mod's party field models (WORLD/WM0-3.BSZ) and standalone
    world-map glTFs (mod/models/world/WM<n>-<idx>.glb). When WM3-09.glb (the riding chicken, T567)
    is present, it also replaces the live overworld riding chocobo(s) in section 0 of all 18
    WORLD/WM0-8{,S}.TXZ banks. The three discs carry identical world banks: cached in memory and
    on disk under work/cache/worldmodel/."""
    names = sorted({n for c in CAST.values() for n in c.values()})
    sources = [s for s in (mod / "models" / "field" / f"{n}.glb" for n in names) if s.exists()]
    world = world_sources(mod)
    world_files = [p for slots in world.values() for p in slots.values()]
    riding_src = world.get("WORLD/WM3.BSZ", {}).get(9)
    txz_paths = tuple(p for p in RIDING_BANKS if riding_src is not None and disc.iso.find(p) is not None)
    key = (tuple(hash(disc.read(p)) for p in CAST),
           tuple(hash(disc.read(p)) for p in txz_paths),
           tuple(hash(disc.read(f"FIELD/{s.stem}.BCX")) for s in sources),
           tuple((str(s), s.stat().st_mtime_ns, s.stat().st_size) for s in sources),
           tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in world_files))
    if key not in _CACHE:
        lines: list[str] = []
        _CACHE[key] = (_patch(disc, mod, lines.append), lines)
    files, lines = _CACHE[key]
    for line in lines:
        log(line)
    return dict(files)


def _patch(disc, mod: Path, log) -> dict[str, bytes]:
    from .fieldmodel.importer import import_all
    from .fieldmodel.scene import Library
    names = sorted({n for c in CAST.values() for n in c.values()})
    sources = [mod / "models" / "field" / f"{n}.glb" for n in names]
    sources = [s for s in sources if s.exists()]
    world = world_sources(mod)
    if not sources and not world:
        return {}
    lib = Library(disc)
    imported = import_all(lib, sources, party_maps=[]) if sources else None
    party = Library(disc, overrides=imported.files) if imported is not None else lib
    have = {s.stem for s in sources}
    normals = lib.normals if world else None
    world_digests = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for slots in world.values() for p in slots.values()
    }
    cache_dir = _cache_dir()
    out = {}
    riding_template: list[psx.Mesh] | None = None
    for path, members in CAST.items():
        extra = world.get(path, {})
        if not any(n in have for n in members.values()) and not extra:
            continue
        blob = disc.read(path)
        slot = disc.iso.find(path).size
        # the cast's polygons (and, gouraud, their bytes) as FF7's, less until the array fits
        for share in BUDGETS:
            bank = Bank.parse(blob)
            notes = []
            for index, name in members.items():
                if name not in have:
                    continue
                view = party.party(name)
                budget = int(polygons(bank.file, bank.file.models[index]) * share)
                try:
                    r = cast(bank, index, view.file, view.model, budget=budget)
                except ValueError as e:
                    raise ValueError(f"{path} model {index} ({name}): {e}") from None
                notes.append(f"  {path} model {index} <- {name}: {r['polygons'][0]} -> {r['polygons'][1]} polygons, "
                             f"{r['parts'][1]} parts (largest {r['max_vertices']} vertices), "
                             f"{r['refitted']}/{r['clips']} clips refitted")
            shared: dict[tuple[str, tuple[int, ...], tuple[int, ...]], int] = {}
            for index, gpath in sorted(extra.items()):
                m = bank.file.models[index]
                sig = (world_digests[gpath], tuple(b[1] for b in m.bones), tuple(p.bone for p in m.parts))
                if sig in shared:
                    donor = bank.file.models[shared[sig]]
                    before = polygons(bank.file, m)
                    m.parts = [psx.Part(p.mesh, p.bone, p.lighting, p.prec) for p in donor.parts]
                    m.bones = deepcopy(donor.bones)
                    notes.append(f"  {path} model {index} <- {gpath.name} (shared with model {shared[sig]}): "
                                 f"{before} -> {polygons(bank.file, m)} polygons, {len(m.parts)} parts")
                    continue
                budget = int(polygons(bank.file, m) * share)
                try:
                    r = import_gltf(bank, index, gpath, normals, budget=budget, source=path)
                except ValueError as e:
                    raise ValueError(f"{path} model {index} ({gpath.name}): {e}") from None
                shared[sig] = index
                if path == "WORLD/WM3.BSZ" and index == 9 and share == BUDGETS[0]:
                    riding_template = [deepcopy(bank.file.meshes[p.mesh]) for p in bank.file.models[index].parts]
                notes.append(f"  {path} model {index} <- {gpath.name}: {r['polygons'][0]} -> {r['polygons'][1]} polygons, "
                             f"{r['parts'][1]} parts (largest {r['max_vertices']} vertices)")
            try:
                data = _pack_bank(bank, slot)
            except ValueError:
                continue
            if len(data) <= slot:
                break
        else:
            raise ValueError(f"{path}: the cast does not fit the bank's array and slot ({slot} bytes compressed; "
                             f"nothing in FF7's tables points to it, so it cannot move)")
        for n in notes:
            log(n)
        log(f"  {path}: array {bank.used}/{bank.size} bytes, {len(data)}/{slot} compressed")
        out[path] = data

    # Live overworld riding chocobo(s) in WORLD/WM0-8{,S}.TXZ section 0 (loaded at 0x8013A800; T567).
    riding_src = world.get("WORLD/WM3.BSZ", {}).get(9)
    if riding_src is not None:
        digest = world_digests[riding_src]
        patched_txz = 0
        cached_txz = 0
        for path, bird_indices in RIDING_BANKS.items():
            entry = disc.iso.find(path)
            if entry is None:
                continue
            blob = disc.read(path)
            slot = entry.size
            ckey = hashlib.sha256(_CACHE_VERSION + path.encode() + digest.encode() + blob).hexdigest()[:24]
            cfile = (cache_dir / f"{path.rsplit('/', 1)[-1]}-{ckey}.bin") if cache_dir is not None else None
            if cfile is not None and cfile.exists():
                data = cfile.read_bytes()
                if len(data) <= slot:
                    out[path] = data
                    patched_txz += 1
                    cached_txz += 1
                    continue
            for share in BUDGETS:
                bank = Bank.parse(blob)
                first_idx = bird_indices[0]
                if share == BUDGETS[0] and riding_template is not None and len(riding_template) == len(bank.file.models[first_idx].parts):
                    _apply_imported_meshes(bank, first_idx, [deepcopy(m) for m in riding_template])
                else:
                    budget = int(polygons(bank.file, bank.file.models[first_idx]) * share)
                    import_gltf(bank, first_idx, riding_src, normals, budget=budget, source=path)
                donor = bank.file.models[first_idx]
                for idx in bird_indices[1:]:
                    m = bank.file.models[idx]
                    m.parts = [psx.Part(p.mesh, p.bone, p.lighting, p.prec) for p in donor.parts]
                    m.bones = deepcopy(donor.bones)
                try:
                    data = _pack_bank(bank, slot, fast_first=True)
                except ValueError:
                    continue
                if len(data) <= slot:
                    break
            else:
                raise ValueError(f"{path}: riding chicken does not fit the bank's array and slot ({slot} bytes)")
            if cfile is not None:
                try:
                    tmp = cfile.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(cfile)
                except OSError:
                    pass
            out[path] = data
            patched_txz += 1
        if patched_txz:
            log(f"  WORLD/WM0-8{{,S}}.TXZ: {patched_txz} overworld riding-bird banks <- {riding_src.name} "
                f"({cached_txz} cached)")
    return out

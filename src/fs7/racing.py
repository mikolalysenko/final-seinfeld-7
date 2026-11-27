"""Chocobo racing models: MINI/CHOCOBO.DAT streams 4 and 5 (T568; docs/FORMATS.md).

MINI/CHOCOBO.DAT is 14 sector-aligned, length-prefixed LZSS chunks (568 sectors, identical across
discs 1-3). Streams 4 (short course, 31 models, 35 sectors) and 5 (long course, 35 models, 38
sectors) hold fixed-address runtime field-model arrays loaded at 0x80190000:
  * slots 0-5: the six racing birds (29 bones, 23 parts, 6 clips, 259 polygons, sharing one set of
    23 meshes — the same skeleton as FRCYO-05 / WM3-09).
  * slots 6-15+: jockeys and course props (left byte-for-byte untouched).

Each updated stream keeps its original decompressed RAM size (zero-padded) and compresses inside
its original sector slot, so no chunk offset or file size changes in MINI/CHOCOBO.DAT (keeping
streams 0-3 and 6-13 — including the four AKAO race music chunks in streams 10-13 — untouched).

Sources in `mod/models/race/`:
  * `chicken.glb` (or `.gltf`): replaces all 12 race birds (banks 0 & 1, slots 0-5) from one glTF.
  * `<bank>-<slot>.glb` (e.g. `0-0.glb`..`1-5.glb` or stream indices `4-0.glb`..`5-5.glb`):
    overrides a specific bank/slot.
"""
from __future__ import annotations

import hashlib
import re
import struct
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from . import config, lzss, worldmodel
from .fieldmodel import psx
from .fieldmodel.runtime import pack_runtime_models, runtime_models

PATH = "MINI/CHOCOBO.DAT"
BASE = 0x80190000
MODEL_STREAMS = (4, 5)
BIRD_SLOTS = (0, 1, 2, 3, 4, 5)
MAX_VERTICES = 119           # smallest max vertices/part across FF7's two race banks (119 / 123)
BUDGETS = tuple(1 - 0.02 * i for i in range(25))
_SLOT_RE = re.compile(r"^(\d+)-(\d+)$")
_CACHE_VERSION = b"racing-v2"


@dataclass
class Chunk:
    index: int
    offset: int              # byte offset in MINI/CHOCOBO.DAT (sector-aligned)
    sectors: int             # allocated 2048-byte sectors
    raw_chunk: bytes         # exact bytes from the archive (compressed + zero padding to sectors)

    @property
    def capacity(self) -> int:
        return self.sectors * 2048


@dataclass
class RaceBank:
    bank_index: int          # 0 (stream 4, short) or 1 (stream 5, long)
    stream_index: int        # 4 or 5
    size: int                # fixed decompressed RAM slot size
    sectors: int             # fixed compressed sector slot count
    file: psx.ModelFile
    used: int = 0

    def array(self) -> bytes:
        blob, used = pack_runtime_models(self.file, BASE, self.size)
        self.used = used
        return blob

    def pack(self, *, max_chain: int = 256) -> bytes:
        return lzss.compress(self.array(), max_chain=max_chain)


@dataclass
class Archive:
    chunks: list[Chunk] = field(default_factory=list)

    @classmethod
    def parse(cls, blob: bytes) -> "Archive":
        chunks: list[Chunk] = []
        at, idx = 0, 0
        while at < len(blob):
            if at + 4 > len(blob):
                raise ValueError(f"truncated racing chunk header at {at:#x}")
            length, = struct.unpack_from("<I", blob, at)
            if not 0 < length <= len(blob) - at - 4:
                raise ValueError(f"invalid racing chunk size {length} at {at:#x}")
            used_sectors = (length + 4 + 2047) // 2048
            end = at + used_sectors * 2048
            if end > len(blob):
                raise ValueError(f"racing chunk {idx} extends past end of file")
            # A recompressed stream may use fewer sectors than its fixed LBA slot in CHOCOBO.BIN;
            # trailing zero-filled sectors belong to this chunk's slot.
            while end + 2048 <= len(blob) and not any(blob[end:end + 2048]):
                end += 2048
            chunks.append(Chunk(idx, at, (end - at) // 2048, blob[at:end]))
            at = end
            idx += 1
        if len(chunks) <= max(MODEL_STREAMS):
            raise ValueError(f"expected racing model streams {MODEL_STREAMS}, found {len(chunks)} chunks")
        return cls(chunks)

    def bank(self, bank_index: int) -> RaceBank:
        si = MODEL_STREAMS[bank_index]
        ch = self.chunks[si]
        raw = lzss.decompress(ch.raw_chunk)
        if len(raw) < 12 or struct.unpack_from("<II", raw, 4) != (BASE + 12, len(raw)):
            raise ValueError(f"racing stream {si} is not a runtime model bank at {BASE:#x}")
        return RaceBank(bank_index, si, len(raw), ch.sectors, runtime_models(raw, BASE), len(raw))

    def build(self, updated: dict[int, bytes] | None = None) -> bytes:
        """Repack MINI/CHOCOBO.DAT. `updated` maps stream index (4 or 5) to LZSS bytes."""
        updated = updated or {}
        out = bytearray()
        for ch in self.chunks:
            if ch.index in updated:
                comp = updated[ch.index]
                if len(comp) > ch.capacity:
                    raise ValueError(f"racing stream {ch.index}: compressed {len(comp)} > slot {ch.capacity}")
                out += comp + bytes(ch.capacity - len(comp))
            else:
                out += ch.raw_chunk
        return bytes(out)


def race_sources(mod: Path) -> dict[tuple[int, int], Path]:
    """Resolve `mod/models/race/` glTFs to `(bank_index, slot) -> Path`.

    `chicken.glb` (or `.gltf`) fills all 12 bird slots `(0..1, 0..5)`; explicit `<bank>-<slot>.glb`
    (bank `0`/`1`, or stream `4`/`5`) overrides individual slots."""
    folder = mod / "models" / "race"
    if not folder.is_dir():
        return {}
    out: dict[tuple[int, int], Path] = {}
    shared = next((folder / f"chicken{ext}" for ext in (".glb", ".gltf") if (folder / f"chicken{ext}").exists()), None)
    if shared is not None:
        for bi in range(len(MODEL_STREAMS)):
            for slot in BIRD_SLOTS:
                out[(bi, slot)] = shared
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in (".glb", ".gltf"):
            continue
        m = _SLOT_RE.fullmatch(p.stem)
        if not m:
            continue
        raw_bank, slot = int(m.group(1)), int(m.group(2))
        if raw_bank in (0, 1):
            bi = raw_bank
        elif raw_bank in MODEL_STREAMS:
            bi = MODEL_STREAMS.index(raw_bank)
        else:
            continue
        out[(bi, slot)] = p
    return out


def _prepare_mesh(mesh: psx.Mesh) -> psx.Mesh:
    """Prepare a race bird mesh for MINI/CHOCOBO.DAT.

    Unlike the world map, MINI/CHOCOBO.BIN has no runtime directional lighting — it only adds a
    per-racer RGB tint to each polygon's pre-baked vertex colours, and every native model in
    CHOCOBO.DAT is Gouraud (`g3`/`g4`). Keep per-vertex Gouraud shading intact (promoting any flat
    `f3`/`f4` polygons to `g3`/`g4`), drop any textured overlays, and snap vertices to even units
    so LZSS packs tightly inside the fixed LBA slot.
    """
    promote = {"f3": "g3", "f4": "g4"}
    polys = []
    for p in deepcopy(mesh.polys):
        kind = psx.KINDS[p.kind]
        if kind.textured:
            flag = mesh.flags[p.control & 15] if (p.control & 15) < len(mesh.flags) else 0
            if flag & 0x3F in (0, 1):
                continue
            p = psx.Poly(psx.KIND[worldmodel.UNTEXTURED[kind.name]], p.v, p.colors, (), 0,
                         p.pad[:1] if kind.corners == 3 and p.pad else b"")
            kind = psx.KINDS[p.kind]
        if kind.name in promote:
            p = psx.Poly(psx.KIND[promote[kind.name]], p.v, tuple(p.corner_colors()), (), 0,
                         p.pad[:1] if kind.corners == 3 and p.pad else b"")
        p.colors = tuple((*(min(252, (x + 2) // 4 * 4) for x in c[:3]), c[3]) for c in p.colors)
        polys.append(p)
    used = sorted({i for p in polys for i in p.v})
    remap = {old: new for new, old in enumerate(used)}
    for p in polys:
        p.v = tuple(remap[i] for i in p.v)
    out = deepcopy(mesh)
    out.polys = sorted(polys, key=lambda p: p.kind)
    out.vertices = [(2 * round(x / 2), 2 * round(y / 2), 2 * round(z / 2), w)
                    for x, y, z, w in (mesh.vertices[i] for i in used)]
    out.flags, out.texcoords = [], []
    return out


def _as_gouraud(mesh: psx.Mesh) -> psx.Mesh:
    """Promote any flat polygons produced by decimation back to `g3`/`g4`, matching FF7's race banks."""
    promote = {"f3": "g3", "f4": "g4"}
    out = deepcopy(mesh)
    polys = []
    for p in out.polys:
        k = psx.KINDS[p.kind]
        if k.name in promote:
            p = psx.Poly(psx.KIND[promote[k.name]], p.v, tuple(p.corner_colors()), (), 0,
                         p.pad[:1] if k.corners == 3 and p.pad else b"")
        polys.append(p)
    out.polys = sorted(polys, key=lambda p: p.kind)
    return out


def import_bird(bank: RaceBank, slot: int, path: Path, normals, *, budget: int | None = None,
                max_vertices: int = MAX_VERTICES) -> dict:
    """Import a glTF onto race bird `slot` of `bank`, decimated to fit `budget` (default FF7's 259 polys)."""
    from .fieldmodel import importer, scene
    from .fieldmodel.gltf import Gltf

    mf = bank.file
    m = mf.models[slot]
    view = scene.View(
        name=f"RACE{bank.bank_index}-{slot:02d}",
        source=PATH,
        index=slot,
        file=mf,
        model=m,
        animations=[mf.animations[a] for a in m.animations],
        anim_names=[f"anim{k:02d}" for k in range(len(m.animations))],
        face=None,
    )
    changed, _ = importer.import_view(view, Gltf(path), normals)
    before = worldmodel.polygons(mf, m)
    if not changed:
        return {"polygons": (before, before),
                "max_vertices": max(len(mf.meshes[p.mesh].vertices) for p in m.parts),
                "parts": (len(m.parts), len(m.parts))}
    budget = before if budget is None else budget
    lighting = {p.bone: p.lighting for p in m.parts}
    raw_meshes = [_prepare_mesh(changed.get(pi, mf.meshes[p.mesh])) for pi, p in enumerate(m.parts)]
    fitted = [_as_gouraud(mesh) for mesh in worldmodel._fit(raw_meshes, budget)]
    orig_parts = list(m.parts)
    m.parts = []
    for p, mesh in zip(orig_parts, fitted):
        for piece in worldmodel.split(mesh, max_vertices):
            m.parts.append(psx.Part(len(mf.meshes), p.bone, lighting.get(p.bone, p.lighting), 0))
            mf.meshes.append(piece)
    return {"polygons": (before, worldmodel.polygons(mf, m)),
            "max_vertices": max(len(mf.meshes[p.mesh].vertices) for p in m.parts),
            "parts": (len(orig_parts), len(m.parts))}


def _cache_dir() -> Path | None:
    d = config.WORK / "cache" / "racing"
    try:
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        return None


_CACHE: dict[tuple, tuple[dict[str, bytes], list[str]]] = {}


def patch(disc, mod: Path, log=print) -> dict[str, bytes]:
    """Patch MINI/CHOCOBO.DAT streams 4 and 5 with any race bird glTFs under `mod/models/race/`."""
    sources = race_sources(mod)
    if not sources or disc.iso.find(PATH) is None:
        return {}
    blob = disc.read(PATH)
    uniq = sorted({p for p in sources.values()})
    key = (hash(blob), tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in uniq),
           tuple(sorted((k, str(v)) for k, v in sources.items())))
    if key not in _CACHE:
        lines: list[str] = []
        _CACHE[key] = (_patch(disc, blob, sources, lines.append), lines)
    files, lines = _CACHE[key]
    for line in lines:
        log(line)
    return dict(files)


def _patch(disc, blob: bytes, sources: dict[tuple[int, int], Path], log) -> dict[str, bytes]:
    from .fieldmodel.scene import Library

    archive = Archive.parse(blob)
    digests = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources.values())}
    cache_dir = _cache_dir()
    normals = None
    updated_streams: dict[int, bytes] = {}

    for bi, si in enumerate(MODEL_STREAMS):
        slots = {slot: p for (b, slot), p in sorted(sources.items()) if b == bi}
        if not slots:
            continue
        ch = archive.chunks[si]
        sig_blob = _CACHE_VERSION + f"s{si}".encode() + ch.raw_chunk + "".join(
            f"{slot}:{digests[p]};" for slot, p in sorted(slots.items())).encode()
        ckey = hashlib.sha256(sig_blob).hexdigest()[:24]
        cfile = (cache_dir / f"chocobo-s{si}-{ckey}.bin") if cache_dir is not None else None
        if cfile is not None and cfile.exists():
            comp = cfile.read_bytes()
            if len(comp) <= ch.capacity:
                updated_streams[si] = comp
                log(f"  {PATH} stream {si}: {len(slots)} race birds ({len(comp)}/{ch.capacity} B, cached)")
                continue

        if normals is None:
            normals = Library(disc).normals

        for share in BUDGETS:
            bank = archive.bank(bi)
            notes: list[str] = []
            shared: dict[tuple[str, tuple[int, ...], tuple[int, ...]], int] = {}
            for slot, gpath in sorted(slots.items()):
                m = bank.file.models[slot]
                sig = (digests[gpath], tuple(b[1] for b in m.bones), tuple(p.bone for p in m.parts))
                if sig in shared:
                    donor = bank.file.models[shared[sig]]
                    before = worldmodel.polygons(bank.file, m)
                    m.parts = [psx.Part(p.mesh, p.bone, p.lighting, p.prec) for p in donor.parts]
                    m.bones = deepcopy(donor.bones)
                    notes.append(f"  {PATH} stream {si} slot {slot} <- {gpath.name} (shared with slot {shared[sig]}): "
                                 f"{before} -> {worldmodel.polygons(bank.file, m)} polygons")
                    continue
                budget = int(worldmodel.polygons(bank.file, m) * share)
                r = import_bird(bank, slot, gpath, normals, budget=budget)
                shared[sig] = slot
                notes.append(f"  {PATH} stream {si} slot {slot} <- {gpath.name}: {r['polygons'][0]} -> "
                             f"{r['polygons'][1]} polygons, {r['parts'][1]} parts (largest {r['max_vertices']} vertices)")
            try:
                comp = bank.pack(max_chain=64)
                if len(comp) > ch.capacity:
                    comp = bank.pack(max_chain=256)
            except ValueError:
                continue
            if len(comp) <= ch.capacity:
                break
        else:
            raise ValueError(f"{PATH} stream {si}: race birds do not fit the {ch.capacity}-byte sector slot")

        if cfile is not None:
            try:
                tmp = cfile.with_suffix(".tmp")
                tmp.write_bytes(comp)
                tmp.replace(cfile)
            except OSError:
                pass
        for line in notes:
            log(line)
        log(f"  {PATH} stream {si}: array {bank.used}/{bank.size} bytes, {len(comp)}/{ch.capacity} compressed "
            f"({ch.sectors} sectors)")
        updated_streams[si] = comp

    if not updated_streams:
        return {}
    return {PATH: archive.build(updated_streams)}

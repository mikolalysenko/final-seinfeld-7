"""mod/models/field/: edited field models the build puts back.

Export a model (`fs7 model export CLOUD` or `MD1STIN-03`), edit it in
Blender, export it again as glTF (.glb, or .gltf with its .bin and images),
and save it as `mod/models/field/<NAME>.glb` under the export's name:

* `CLOUD.glb` … `VINCENT.glb` replace the party models (FIELD/*.BCX), used
  on every map;
* `<MAP>-<NN>.glb` replaces an owned model NN of that map's BSX. Party
  instances require explicit animation-import `map_only` metadata; their
  geometry stays in the BCX and only selected extra map clips are imported.

Rules (`fs7 check` runs the import against the base disc): same skeleton
(bones keep their names; joints may move along their parent's axis, which
changes the bone lengths within battle's limits, and the hip height of
every animation the model plays is refitted: fieldmodel.proportions, T145),
geometry only on bones that already carry a part,
at most 255 vertices and texcoords per part and 255 polygons of each kind;
textures keep their size. The build recompresses the file (LZSS) and moves
it if it grew; a party model that needs more GPU packets raises the runtime
buffer of every map it appears on (docs/FORMATS.md "Field models").

A party model past FF7's sectors for its BCX (`room`: 8,192 bytes compressed
for most, 10,240 for TIFA and RED) moves, and with it the other party models
and FIELD.TDB: beside FIELD/ since T488 (no load-time cost while that room
lasts), else to the end of the disc, where every map load seeks, ~0.37 s
slower (T185; docs/MODELS.md "Disc"). The build and `make check` warn.
"""

from __future__ import annotations

import struct
from pathlib import Path

from .. import lzss
from .importer import (
    LIGHTS_REPORT,
    PARTY_BUFFERS,
    RAM_BUDGET,
    ImportError_,
    Report,
    Result,
    apply_lights,
    import_all,
    load_lights,
    target_of,
)
from .psx import ModelFile
from .scene import Library

SUFFIXES = (".glb", ".gltf")
# T145: the build takes the glTF's bone lengths (fieldmodel.proportions), proven in the emulator
# (tools/field_proportions_proof.py); False keeps FF7's (the mesh-only import of before).
LENGTHS = True


def folder(mod: Path) -> Path:
    return mod / "models" / "field"


def sources(mod: Path) -> tuple[list[Path], list[str]]:
    root = folder(mod)
    if not root.exists():
        return [], []
    found, problems = [], []
    seen: dict[str, Path] = {}
    for p in sorted(root.glob("[!.]*")):
        if p.suffix.lower() not in SUFFIXES:
            continue
        try:
            target_of(p.stem)
        except ImportError_ as e:
            problems.append(f"mod/models/field/{p.name}: {e}")
            continue
        key = p.stem.upper()
        if key in seen:
            problems.append(f"mod/models/field/{p.name}: same model as {seen[key].name}; keep one")
            continue
        seen[key] = p
        found.append(p)
    return found, problems


def apply(disc, srcs: list[Path], lengths: bool | None = None,
          overrides: dict[str, bytes] | None = None, fit: bool = False, mod: Path | None = None) -> Result:
    """Import against current decompressed files, including pending DAT edits. `fit` (the build):
    then fit every map into the field-model RAM budget (lod.py, T345) and check it (budget.py);
    a map still past it fails the build unless mod/models/field/budget.toml lists it."""
    lib = Library(disc, overrides=overrides)
    result = import_all(lib, srcs, lengths=LENGTHS if lengths is None else lengths)
    if mod is not None:
        lights = load_lights(folder(mod) / "lights.toml")
        if lights:
            apply_lights(lib, result, lights)
    if fit and mod is not None:
        from .. import highway
        from . import specimen
        specimen.apply(lib, result, mod)
        highway.apply_tutorial(lib, result, mod)
    if fit:
        fit_budget(lib, result, mod)
    return result


def fit_budget(lib: Library, result: Result, mod: Path | None = None) -> None:
    """lod.fit_all over the import's result, then budget.check: raises ImportError_ on a problem."""
    from . import budget, lod
    if not hasattr(lib.disc, "iso"):          # a stand-in disc without a file listing (tests)
        result.reports.append(Report(RAM_BUDGET, notes=["not checked: the disc has no file listing"]))
        return
    root = folder(mod) if mod is not None else Path(__file__).resolve().parents[3] / "mod" / "models" / "field"
    changed, plans = lod.fit_all(lib, result.files, lod.load_config(root / "lod.toml"))
    result.files.update(changed)
    for plan in plans:
        result.reports.append(Report(RAM_BUDGET, notes=[plan.line()]))
    problems, notes = budget.check(budget.survey(lib, result.files), budget.read_baseline(root / "budget.toml"))
    problems += budget.check_sizes(budget.bsx_sizes(lib, result.files))
    for n in notes:
        result.reports.append(Report(RAM_BUDGET, notes=[n]))
    if problems:
        raise ImportError_("field-model RAM budget (docs/MODELS.md \"Field-model RAM per map\"):\n  "
                           + "\n  ".join(problems))


def room(disc, path: str) -> int:
    """Bytes FF7's sectors hold for `path` on `disc` (its place before the build moves it)."""
    return disc.entry(path).sectors * 2048


def over_room(path: str, size: int, room_: int) -> str | None:
    """The load-time warning for a party model (BCX) past FF7's sectors, else None (T185)."""
    if not path.endswith(".BCX") or size <= room_:
        return None
    return (f"{path.split('/')[-1]} is {size:,} bytes compressed, {size - room_:,} over FF7's {room_ // 2048} "
            f"sectors ({room_:,}): the party models and FIELD.TDB move beside FIELD/ (T488: no load-time cost while "
            "the room there lasts, else to the end of the disc, ~0.37 s per map load; docs/MODELS.md \"Disc\")")


# FF7's FIELD.BIN stores four per-vertex scratchpad tables inside the PS1's 1 KiB
# scratchpad (0x1F800000..0x1F8003FF):
#   1. 0x800AE4DC (0x0E4DC): main field projector, 8 B/vert from 0x1F800008 (max 127 verts)
#   2. 0x800B2F40 (0x12F40): KAWAI light/shine #1, 4 B/vert from 0x1F800010, params at 0x200 (max 124 verts)
#   3. 0x800B5504 (0x15504): KAWAI radial light #2, 8 B/vert from 0x1F800040 (max 120 verts)
#   4. 0x800B8CF0 (0x18CF0): KAWAI gradient #3, 8 B/vert from 0x1F800000, params at 0x3EC (max 125 verts)
# Past 0x1F8003FF, PCSX ReARMed silently backed 0x1F800400+ with flat psxH RAM, DuckStation
# and Beetle PSX dropped writes / returned 0 (collapsing v >= 127 to screen center -> spikes),
# and real PS1 hardware (xStation/PicoStation) raised a Data Bus Error (DBE) -> black screen
# right after the opening FMV when MD1STIN rendered Jerry (197 verts) and George (232 verts).
SCRATCHPAD_VERTICES = (0x400 - 0x40) // 8   # 120: tightest of the four routines (0x15504)
GRADIENT_VERTICES = 0x3EC // 8              # 125: kept for existing callers/tests

# (name, stride_bytes, words: (file_offset, original_word, patched_word))
# Every routine is byte-identical across Discs 1, 2, and 3, has a single `jr ra`, reads no
# stack arguments past its stock frame, and reserves enough stack space for all 256 vertices.
FIELD_SCRATCHPAD_PATCHES: tuple[tuple[str, int, tuple[tuple[int, int, int], ...]], ...] = (
    ("main projection", 8, (
        (0x0E4DC, 0x27BDFF90, 0x27BDF790),  # addiu sp, sp, -0x870 (reserve 0x800 bytes at sp+0x70)
        (0x0E518, 0x3C101F80, 0x27B00070),  # addiu s0, sp, 0x70
        (0x0E51C, 0x36100008, 0x00000000),  # nop
        (0x0E538, 0x3C051F80, 0x27A50070),  # addiu a1, sp, 0x70
        (0x0E53C, 0x34A50008, 0x00000000),  # nop
        (0x0EE18, 0x27BD0070, 0x27BD0870),  # addiu sp, sp, +0x870
    )),
    ("KAWAI light #1", 4, (
        (0x12F40, 0x27BDFF50, 0x27BDFB50),  # addiu sp, sp, -0x4b0 (reserve 0x400 bytes at sp+0xb0)
        (0x12F4C, 0x3C0D1F80, 0x27AD00B0),  # addiu t5, sp, 0xb0
        (0x12F90, 0x35AD0010, 0x00000000),  # nop (branch delay slot)
        (0x12F9C, 0x3C041F80, 0x27A400B0),  # addiu a0, sp, 0xb0
        (0x12FA0, 0x34840010, 0x00000000),  # nop
        (0x12FE8, 0x3C041F80, 0x27A400B0),  # addiu a0, sp, 0xb0
        (0x12FEC, 0x34840010, 0x00000000),  # nop
        (0x14800, 0x27BD00B0, 0x27BD04B0),  # addiu sp, sp, +0x4b0
    )),
    ("KAWAI radial light #2", 8, (
        (0x15504, 0x27BDFF50, 0x27BDF750),  # addiu sp, sp, -0x8b0 (reserve 0x800 bytes at sp+0xb0)
        (0x15514, 0x3C181F80, 0x27B800B0),  # addiu t8, sp, 0xb0
        (0x15518, 0x37180040, 0x00000000),  # nop
        (0x155A0, 0x3C131F80, 0x27B300B0),  # addiu s3, sp, 0xb0
        (0x155A4, 0x36730040, 0x00000000),  # nop
        (0x162B8, 0x27BD00B0, 0x27BD08B0),  # addiu sp, sp, +0x8b0
    )),
    ("KAWAI gradient lighting", 8, (
        (0x18CF0, 0x27BDFF90, 0x27BDF790),  # addiu sp, sp, -0x870 (reserve 0x800 bytes at sp+0x70)
        (0x18D2C, 0x3C101F80, 0x27B00070),  # addiu s0, sp, 0x70
        (0x19B00, 0x27BD0070, 0x27BD0870),  # addiu sp, sp, +0x870
    )),
)


def fit_scratchpad_workspaces(disc) -> None:
    """Move all four FIELD.BIN per-vertex scratchpad tables onto stack frames for 255-vertex parts."""
    from ..disc import FIELD_MODULE
    module = disc.field_module()
    for name, _stride, words in FIELD_SCRATCHPAD_PATCHES:
        current = [struct.unpack_from("<I", module, at)[0] for at, _, _ in words]
        if current == [new for _, _, new in words]:
            continue
        if current != [old for _, old, _ in words]:
            raise ValueError(f"unrecognized FIELD.BIN {name} routine")
        for at, _, new in words:
            disc.patch_module(FIELD_MODULE, at, struct.pack("<I", new), f"field {name} workspace")


def fit_gradient_workspace(disc) -> None:
    """Backwards-compatible alias: patch all four FIELD.BIN per-vertex scratchpad workspaces."""
    fit_scratchpad_workspaces(disc)


def write(disc, result: Result, log=print) -> None:
    """Recompress and replace every file the import changed."""
    large_parts = False
    for path, raw in sorted(result.files.items()):
        original = disc.read(path)
        if lzss.decompress(original) == raw:
            continue
        what = ("field models" if path.endswith(".BSX") else "field face binding" if path.endswith(".DAT")
                else "face textures" if path.endswith(".TDB") else "party model")
        if not large_parts and path.endswith((".BCX", ".BSX")):
            large_parts = any(len(m.vertices) > SCRATCHPAD_VERTICES for m in ModelFile.parse(raw).meshes)
            if large_parts:
                fit_scratchpad_workspaces(disc)
        blob = lzss.compress(raw)
        warn = path.endswith(".BCX") and hasattr(disc, "entry") and over_room(path, len(blob), room(disc, path))
        if warn:
            log(f"warning: {warn}")
        disc.replace(path, blob, what)
    for r in result.reports:
        log(f"models: {r.summary()}")
        if r.target not in (PARTY_BUFFERS, RAM_BUDGET, LIGHTS_REPORT):
            for n in r.notes:
                log(f"  {n}")


def validate(mod: Path, disc=None) -> tuple[list[str], list[str]]:
    """Problems and warnings for mod/models/field (the import itself when the disc is there)."""
    srcs, problems = sources(mod)
    warnings: list[str] = []
    lights_path = folder(mod) / "lights.toml"
    lights: dict[str, dict] = {}
    if lights_path.exists():
        try:
            lights = load_lights(lights_path)
        except (ImportError_, ValueError) as e:
            problems.append(f"mod/models/field/lights.toml: {e}")
    if disc is None:
        return problems, warnings
    if lights:
        try:
            apply_lights(Library(disc), Result({}, []), lights)
        except (ImportError_, ValueError, KeyError) as e:
            problems.append(f"mod/models/field/lights.toml: {e}")
    if not srcs:
        return problems, warnings
    for src in srcs:
        try:
            result = apply(disc, [src])
        except (ImportError_, ValueError, KeyError) as e:
            problems.append(f"mod/models/field/{src.name}: {e}")
            continue
        for r in result.reports:
            warnings += [f"mod/models/field/{src.name}: {n}" for n in r.notes]
        for path, raw in result.files.items():
            warn = path.endswith(".BCX") and over_room(path, len(lzss.compress(raw)), room(disc, path))
            if warn:
                warnings.append(f"mod/models/field/{src.name}: {warn}")
    return problems, warnings

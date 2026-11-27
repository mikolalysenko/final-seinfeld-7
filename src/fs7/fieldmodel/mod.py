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


# The KAWAI gradient stores eight bytes per vertex below scratchpad offset
# 0x3ec; the lighting parameters occupy the rest. 126 vertices overwrite them.
GRADIENT_VERTICES = 0x3ec // 8


def fit_gradient_workspace(disc) -> None:
    """Give FIELD.BIN's gradient its own 2 KiB table for the 255-vertex field format."""
    from ..disc import FIELD_MODULE
    # The leaf routine's 0x70 bytes of locals and saved registers keep their
    # offsets. Its table follows them; the caller's matrix and light parameters
    # remain in scratchpad. Each instance releases the table on return.
    words = (
        (0x18CF0, 0x27BDFF90, 0x27BDF790),  # reserve 0x870 stack bytes
        (0x18D2C, 0x3C101F80, 0x27B00070),  # table at sp+0x70
        (0x19B00, 0x27BD0070, 0x27BD0870),  # release the complete frame
    )
    module = disc.field_module()
    current = [struct.unpack_from("<I", module, at)[0] for at, _, _ in words]
    if current == [new for _, _, new in words]:
        return
    if current != [old for _, old, _ in words]:
        raise ValueError("unrecognized FIELD.BIN gradient lighting routine")
    for at, _, new in words:
        disc.patch_module(FIELD_MODULE, at, struct.pack("<I", new), "field gradient lighting workspace")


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
            large_parts = any(len(m.vertices) > GRADIENT_VERTICES for m in ModelFile.parse(raw).meshes)
            if large_parts:
                fit_gradient_workspace(disc)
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

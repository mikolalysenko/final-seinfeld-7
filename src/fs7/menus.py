"""Fixed-width FF7 string tables in the executable, MENU/*.MNU overlays and the
gzip modules (BATTLE/BATTLE.X, FIELD/FIELD.BIN).

These tables are referenced by address, so their files and slot strides must not
change. A table declaration pins the original labels; patching fails if the base
disc differs or a replacement (including its 0xFF terminator) exceeds the slot.

Config: mod/text/menus.toml

    [main]
    file = "SCUS"             # the disc's SCUS_*/SLUS_* boot executable
    offset = 0x39a48
    stride = 12
    labels = ["Item", "Magic", "Materia"]
    [main.replace]
    Magic = "Bits"
    Materia = "Pet Peeve"

A literal MENU path is also accepted, and so are BATTLE/BATTLE.X and
FIELD/FIELD.BIN: their offsets are into the decoded (gunzipped) data, as in
work/assets/common/decoded/, and the build patches them through
`Disc.patch_module`, so the module is re-gzipped once in `Disc.finish()`
together with any file-table changes (and relocated if it outgrows its slot).
Several tables may patch the same file.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import text
from .disc import GZIP_MODULES, Disc

MENU_PATH = re.compile(r"MENU/[A-Z0-9]+\.MNU$")


@dataclass(frozen=True)
class FixedTable:
    name: str
    file: str
    offset: int
    stride: int
    labels: tuple[str, ...]
    replacements: dict[str, str]

    def patch(self, blob: bytes) -> bytes:
        out = bytearray(blob)
        end = self.offset + self.stride * len(self.labels)
        if self.offset < 0 or end > len(blob):
            raise ValueError(f"{self.name}: table 0x{self.offset:x}..0x{end:x} is outside {self.file} ({len(blob)} bytes)")
        for i, old in enumerate(self.labels):
            pos = self.offset + i * self.stride
            expected = text.encode(old)
            if len(expected) > self.stride:
                raise ValueError(f"{self.name}: original label {old!r} does not fit its {self.stride}-byte slot")
            actual = blob[pos:pos + self.stride]
            if actual != expected.ljust(self.stride, b"\x00"):
                raise ValueError(f"{self.name}: {self.file} slot {i} at 0x{pos:x} is not {old!r}; "
                                 f"found {actual.hex(' ')}")
            new = self.replacements.get(old)
            if new is None:
                continue
            encoded = text.encode(new)
            if len(encoded) > self.stride:
                raise ValueError(f"{self.name}: {new!r} needs {len(encoded)} bytes including 0xFF; "
                                 f"slot {i} has {self.stride}")
            out[pos:pos + self.stride] = encoded.ljust(self.stride, b"\x00")
        return bytes(out)


def load(path: Path) -> list[FixedTable]:
    """Parse and validate a menus.toml file."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        tables = []
        for name, spec in data.items():
            if set(spec) != {"file", "offset", "stride", "labels", "replace"}:
                raise ValueError(f"{name}: expected file, offset, stride, labels and replace")
            file = spec["file"]
            if file != "SCUS" and file not in GZIP_MODULES and not MENU_PATH.fullmatch(file):
                raise ValueError(f"{name}: file must be SCUS, MENU/<NAME>.MNU or one of "
                                 f"{', '.join(GZIP_MODULES)}, not {file!r}")
            offset, stride = spec["offset"], spec["stride"]
            if type(offset) is not int or type(stride) is not int or offset < 0 or not 2 <= stride <= 256:
                raise ValueError(f"{name}: bad offset/stride")
            labels = spec["labels"]
            replacements = spec["replace"]
            if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
                raise ValueError(f"{name}: labels must be a string array")
            if not isinstance(replacements, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                              for k, v in replacements.items()):
                raise ValueError(f"{name}: replace must map strings to strings")
            unknown = set(replacements) - set(labels)
            if unknown:
                raise ValueError(f"{name}: replacements absent from labels: {', '.join(sorted(unknown))}")
            for value in [*labels, *replacements.values()]:
                encoded = text.encode(value)
                if len(encoded) > stride:
                    raise ValueError(f"{name}: {value!r} needs {len(encoded)} bytes including 0xFF; stride is {stride}")
            tables.append(FixedTable(name, file, offset, stride, tuple(labels), replacements))
        return tables
    except (tomllib.TOMLDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: {e}") from e


def resolve(disc: Disc, file: str) -> str:
    if file != "SCUS":
        return file
    paths = [e.path for e in disc.iso.root.children if e.path.startswith(("SCUS_", "SLUS_"))]
    if len(paths) != 1:
        raise ValueError(f"expected one boot executable, found {paths}")
    return paths[0]


def read(disc: Disc, file: str) -> bytes:
    """The bytes a table's offsets refer to (decoded data for a gzip module)."""
    if file in GZIP_MODULES:
        return bytes(disc.module(file))
    return disc.read(resolve(disc, file))


def check(disc: Disc, tables: list[FixedTable]) -> None:
    """Validate every table against a base disc without writing it."""
    for table in tables:
        table.patch(read(disc, table.file))


def apply(disc: Disc, tables: list[FixedTable]) -> list[str]:
    """Patch all tables, grouping changes into one replacement per file (gzip
    modules: patched in the decoded copy, re-gzipped by `disc.finish()`)."""
    changed = []
    for file in dict.fromkeys(t.file for t in tables):
        group = [t for t in tables if t.file == file]
        blob = read(disc, file)
        for table in group:
            blob = table.patch(blob)
        note = "fixed menu text: " + ", ".join(t.name for t in group)
        if file in GZIP_MODULES:
            for table in group:
                end = table.offset + table.stride * len(table.labels)
                disc.patch_module(file, table.offset, blob[table.offset:end], note)
        else:
            disc.replace(resolve(disc, file), blob, note)
        changed.extend(t.name for t in group)
    return changed

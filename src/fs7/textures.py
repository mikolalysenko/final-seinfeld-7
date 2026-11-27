"""Replace any TIM image embedded in a game file.

`make unpack` writes every TIM it finds to
`work/assets/common/images/<PATH>/<part>-<offset>-<W>x<H>-<bpp>bpp[-pal<N>].png`:

* `<part>` is empty for the raw file, `decoded` for an LZSS/gzip file, or a
  section of a sectioned container (`01-font.tim` in INIT/WINDOW.BIN)
* `<offset>` is the TIM's byte offset inside that part (6 hex digits)
* `-pal<N>` is the CLUT row the PNG was drawn with (multi-palette TIMs)

To replace one, copy the PNG to `mod/graphics/tim/<PATH>/` **with the same
name**, then edit it. Same size; an indexed PNG keeps its palette exactly,
anything else is quantised to the TIM's 16/256 colours and written into the
named CLUT row. The build splices the new pixels into the part, recompresses
the file the same way, and replaces it (relocating it if it grew). One PNG
per TIM: other palette rows share the same pixels.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import lzss
from .kernel import Kernel, gzip_like
from .tim import Tim

NAME = re.compile(r"^(?:(?P<part>.+)-)?(?P<off>[0-9a-f]{6})-(?P<w>\d+)x(?P<h>\d+)-(?P<bpp>\d+)bpp"
                  r"(?:-pal(?P<pal>\d+))?\.png$")
SECTIONED = ("INIT/WINDOW.BIN",)       # KERNEL.BIN has no images (and the build edits it elsewhere)


@dataclass
class Replacement:
    png: Path
    path: str            # game file, e.g. ENEMY1/ENEMY013.LZS
    part: str            # "", "decoded" or a section name
    offset: int
    width: int
    height: int
    bpp: int
    palette: int


def find(mod: Path) -> tuple[list[Replacement], list[str]]:
    root = mod / "graphics" / "tim"
    out, problems = [], []
    if not root.exists():
        return out, problems
    seen: dict[tuple, Path] = {}
    for png in sorted(root.rglob("*.png")):
        if png.name.startswith("._"):  # macOS AppleDouble metadata on the NAS
            continue
        m = NAME.match(png.name)
        rel = png.parent.relative_to(root).as_posix()
        if not m or rel == ".":
            problems.append(f"{png.relative_to(mod)}: keep the unpacked name and folder "
                            f"(<PATH>/<part>-<offset>-<W>x<H>-<bpp>bpp[-palN].png)")
            continue
        r = Replacement(png, rel, m.group("part") or "", int(m.group("off"), 16), int(m.group("w")),
                        int(m.group("h")), int(m.group("bpp")), int(m.group("pal") or 0))
        key = (r.path, r.part, r.offset)
        if key in seen:
            problems.append(f"{png.relative_to(mod)}: same TIM as {seen[key].name}; keep one palette version")
            continue
        seen[key] = png
        out.append(r)
    return out, problems


class Container:
    """Open a game file's parts, edit them, and pack it the same way."""

    def __init__(self, path: str, data: bytes):
        self.path = path
        self.data = data
        self.kind = "raw"
        self.parts: dict[str, bytearray] = {"": bytearray(data)}
        if path in SECTIONED:
            self.kind = "sections"
            self.kernel = Kernel(data)
            names = _section_names(path)
            for i, sec in enumerate(self.kernel.sections):
                self.parts[f"{i:02d}-{names.get(i, f'type{sec.kind}')}"] = bytearray(sec.raw)
            return
        for off in (0, 8):
            if data[off:off + 2] == b"\x1f\x8b":
                try:
                    self.parts["decoded"] = bytearray(zlib.decompressobj(31).decompress(data[off:]))
                    self.kind, self.gz_at = "gzip", off
                    return
                except zlib.error:
                    pass
        if lzss.looks_compressed(data):
            try:
                self.parts["decoded"] = bytearray(lzss.decompress(data))
                self.kind = "lzss"
            except ValueError:
                pass

    def part(self, name: str) -> bytearray:
        for key in self.parts:
            if key == name or (self.kind == "sections" and name and key.startswith(name.split("-", 1)[0] + "-")):
                return self.parts[key]
        raise KeyError(f"{self.path}: no part {name!r} (has {', '.join(k or 'raw' for k in self.parts)})")

    def pack(self) -> bytes:
        if self.kind == "sections":
            for i, key in enumerate(k for k in self.parts if k):
                self.kernel.replace(i, bytes(self.parts[key]))
            return self.kernel.build()
        if self.kind == "gzip" and "decoded" in self.parts:
            return self.data[:self.gz_at] + gzip_like(bytes(self.parts["decoded"]), self.data[self.gz_at:])
        if self.kind == "lzss" and "decoded" in self.parts:
            if bytes(self.parts["decoded"]) == lzss.decompress(self.data):
                return self.data
            return lzss.compress(bytes(self.parts["decoded"]))
        return bytes(self.parts[""])


def _section_names(path: str) -> dict[int, str]:
    if path == "INIT/WINDOW.BIN":
        return {0: "ui-graphics.tim", 1: "font.tim", 2: "font-widths.bin"}
    from .kernel import SECTION_NAMES
    return dict(SECTION_NAMES)


def apply(container: Container, r: Replacement) -> None:
    blob = container.part(r.part)
    tim = Tim.parse(bytes(blob), r.offset)
    if (tim.width, tim.height, tim.bpp) != (r.width, r.height, r.bpp):
        raise ValueError(f"{r.png.name}: the TIM at {r.offset:#x} is {tim.width}x{tim.height} {tim.bpp}bpp")
    new = tim.import_image(Image.open(r.png), palette=r.palette)
    blob[r.offset:r.offset + len(new)] = new


def validate(mod: Path, disc=None) -> list[str]:
    reps, problems = find(mod)
    for r in reps:
        img = Image.open(r.png)
        if img.size != (r.width, r.height):
            problems.append(f"{r.png.name}: image is {img.size[0]}x{img.size[1]}, the TIM is {r.width}x{r.height}")
        if disc is None:
            continue
        try:
            data = disc.read(r.path)
        except KeyError:
            if not r.path.startswith(("SNOVA/", "MOVIE/")):
                problems.append(f"{r.png.relative_to(mod)}: no file {r.path} on disc 1")
            continue
        try:
            tim = Tim.parse(bytes(Container(r.path, data).part(r.part)), r.offset)
            if (tim.width, tim.height, tim.bpp) != (r.width, r.height, r.bpp):
                problems.append(f"{r.png.name}: {r.path} has a {tim.width}x{tim.height} {tim.bpp}bpp TIM there")
            elif tim.clut_off is not None and r.palette >= max(1, tim.clut_h):
                problems.append(f"{r.png.name}: palette {r.palette} but the TIM has {tim.clut_h}")
        except (KeyError, ValueError) as e:
            problems.append(f"{r.png.name}: {e}")
    return problems

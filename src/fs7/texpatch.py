"""Small pixel patches to FF7's textures, written at build time (T198).

A full replacement (textures.py, mod/graphics/tim/) ships the whole texture
as a PNG, FF7's art included, which can't go in git. For a glyph or an icon
on a UI sheet a patch names the texture and a small rectangle instead, and
the build writes only those texels, from pixels we drew or from a recipe
over FF7's own texels on the disc being built. Nothing of FF7's is in the
mod.

mod/graphics/patches/*.toml, one `[[patch]]` table per rectangle::

    [[patch]]
    name = "tops-T"                                          # default: the image's stem
    texture = "INIT/WINDOW.BIN/00-ui-graphics.tim-000000"    # the unpacked image's path, up to the offset
    at = [248, 17]                                           # top-left, in the texture's pixels
    pixels = '''
    111111f.
    ff11fff.
    '''

and exactly one source:

* `pixels`: rows of texels, one hex digit each (`.` = 0) for 4 bpp, or
  hex numbers separated by spaces (8 bpp CLUT indices, 16 bpp colours).
* `image = "x.png"` (next to the TOML): an indexed PNG's indices are
  written as they are; any other PNG is matched to the nearest colour of
  CLUT row `palette` (default 0), transparent pixels to its 0x0000 entry.
  16 bpp textures take the colours.
* `copy = [x, y, w, h]`: the texels of that rectangle, of this texture (as
  the build has it so far) or of `from` (another texture, same notation,
  read from the disc being built), with `recolour = { 6 = 1 }` mapping
  indices (the others are kept).

The texture string is the unpacked PNG's path under
work/assets/common/images/ (docs/TEXTURES.md) without the size and palette
suffix (they may be given, and are then checked): `<PATH>/<part>-<offset>`,
`<PATH>/<offset>` for a raw TIM. A patch replaces every texel of its
rectangle, so draw the background (index 0) too; at most `MAX_TEXELS`
texels each. The build applies patches after any mod/graphics/tim/ PNG of
the same texture. CLUTs are never changed: patches only use colours the
texture's palettes already have.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .tim import Tim, from_rgba, to_rgba

FOLDER = ("graphics", "patches")
MAX_TEXELS = 64 * 64
TEXTURE = re.compile(r"^(?P<path>.+)/(?:(?P<part>[^/]+)-)?(?P<off>[0-9a-f]{6})"
                     r"(?:-(?P<w>\d+)x(?P<h>\d+)-(?P<bpp>\d+)bpp)?(?:-pal\d+)?(?:\.png)?$")
KEYS = {"name", "texture", "at", "pixels", "image", "copy", "from", "recolour", "palette"}


@dataclass(frozen=True)
class Texture:
    """A TIM inside a game file: file path, part ("" raw, "decoded", or a section) and byte offset."""
    path: str
    part: str
    offset: int
    size: tuple[int, int, int] | None = None     # (w, h, bpp) when the name gave it

    @classmethod
    def parse(cls, spec: str) -> "Texture":
        m = TEXTURE.match(spec.strip())
        if not m:
            raise ValueError(f"texture {spec!r}: want <PATH>/<part>-<offset> as unpacked (docs/TEXTURES.md)")
        size = (int(m["w"]), int(m["h"]), int(m["bpp"])) if m["w"] else None
        return cls(m["path"], m["part"] or "", int(m["off"], 16), size)

    def __str__(self) -> str:
        return f"{self.path}/{self.part + '-' if self.part else ''}{self.offset:06x}"


@dataclass
class Patch:
    name: str
    toml: Path
    texture: Texture
    x: int
    y: int
    pixels: str | None = None
    image: Path | None = None
    copy: tuple[int, int, int, int] | None = None
    copy_from: Texture | None = None
    recolour: dict[int, int] = field(default_factory=dict)
    palette: int = 0

    @property
    def where(self) -> str:
        return f"{self.toml.name} [{self.name}]"


def folder(mod: Path) -> Path:
    return mod.joinpath(*FOLDER)


def load(mod: Path) -> tuple[list[Patch], list[str]]:
    """Every patch under mod/graphics/patches/, and what is wrong with the files."""
    out, problems = [], []
    root = folder(mod)
    if not root.is_dir():
        return out, problems
    for toml in sorted(root.glob("*.toml")):
        try:
            data = tomllib.loads(toml.read_text())
        except tomllib.TOMLDecodeError as e:
            problems.append(f"{toml.name}: {e}")
            continue
        extra = set(data) - {"patch"}
        if extra:
            problems.append(f"{toml.name}: unknown top-level keys {sorted(extra)} (want [[patch]] tables)")
        for i, t in enumerate(data.get("patch", [])):
            try:
                out.append(_patch(toml, i, t))
            except (ValueError, TypeError, KeyError) as e:
                problems.append(f"{toml.name} patch {i + 1}: {e}")
    names: dict[str, Patch] = {}
    for p in out:
        if p.name in names:
            problems.append(f"{p.where}: name used twice (also in {names[p.name].toml.name})")
        names[p.name] = p
    return out, problems


def _patch(toml: Path, i: int, t: dict) -> Patch:
    extra = set(t) - KEYS
    if extra:
        raise ValueError(f"unknown keys {sorted(extra)}")
    missing = [k for k in ("texture", "at") if k not in t]
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")
    sources = [k for k in ("pixels", "image", "copy") if k in t]
    if len(sources) != 1:
        raise ValueError("give exactly one of pixels, image, copy")
    at = t["at"]
    if not (isinstance(at, list) and len(at) == 2 and all(isinstance(v, int) and v >= 0 for v in at)):
        raise ValueError(f"at = {at!r}: want [x, y]")
    p = Patch(name=t.get("name") or (Path(t["image"]).stem if "image" in t else f"{toml.stem}-{i + 1}"),
              toml=toml, texture=Texture.parse(t["texture"]), x=at[0], y=at[1],
              palette=int(t.get("palette", 0)))
    if "pixels" in t:
        p.pixels = str(t["pixels"])
    elif "image" in t:
        p.image = toml.parent / t["image"]
        if not p.image.is_file():
            raise ValueError(f"no image {t['image']} next to {toml.name}")
    else:
        rect = t["copy"]
        if not (isinstance(rect, list) and len(rect) == 4 and all(isinstance(v, int) and v >= 0 for v in rect)):
            raise ValueError(f"copy = {rect!r}: want [x, y, w, h]")
        p.copy = tuple(rect)
        p.copy_from = Texture.parse(t["from"]) if "from" in t else p.texture
        p.recolour = {int(k, 0): int(v) for k, v in t.get("recolour", {}).items()}
    if ("recolour" in t or "from" in t) and p.copy is None:
        raise ValueError("recolour and from only go with copy")
    return p


# -- texels --------------------------------------------------------------------------

def texels(tim: Tim) -> np.ndarray:
    """The TIM's texels (h, w): CLUT indices, or 16 bpp colours."""
    if tim.bpp in (4, 8):
        return np.array(tim.indices(), dtype=np.uint16).reshape(tim.height, tim.width)
    if tim.bpp == 16:
        return np.frombuffer(bytes(tim.blob), dtype="<u2", count=tim.width * tim.height,
                             offset=tim.img_off).reshape(tim.height, tim.width).astype(np.uint16)
    raise ValueError("24 bpp textures can't be patched")


def write(tim: Tim, x: int, y: int, block: np.ndarray) -> None:
    """Put `block` (h, w texels) into the TIM's blob at (x, y)."""
    h, w = block.shape
    if x + w > tim.width or y + h > tim.height:
        raise ValueError(f"{w}x{h} at ({x}, {y}) runs off the {tim.width}x{tim.height} texture")
    if int(block.max(initial=0)) >= (1 << tim.bpp):
        raise ValueError(f"texel value {int(block.max())} doesn't fit {tim.bpp} bpp")
    if tim.bpp == 4:
        row = tim.width // 2
        for j in range(h):
            for i in range(w):
                o = tim.img_off + (y + j) * row + (x + i) // 2
                v = int(block[j, i])
                tim.blob[o] = (tim.blob[o] & 0xF0) | v if (x + i) % 2 == 0 else (tim.blob[o] & 0x0F) | v << 4
    elif tim.bpp == 8:
        for j in range(h):
            o = tim.img_off + (y + j) * tim.width + x
            tim.blob[o:o + w] = bytes(int(v) for v in block[j])
    else:
        for j in range(h):
            o = tim.img_off + 2 * ((y + j) * tim.width + x)
            tim.blob[o:o + 2 * w] = block[j].astype("<u2").tobytes()


def _parse_pixels(text: str, bpp: int) -> np.ndarray:
    rows = [r.strip() for r in text.strip("\n").splitlines()]
    rows = [r for r in rows if r]
    if not rows:
        raise ValueError("pixels is empty")
    if any(" " in r for r in rows):
        grid = [[0 if v == "." else int(v, 16) for v in r.split()] for r in rows]
    else:
        if bpp != 4:
            raise ValueError("one hex digit per texel is for 4 bpp; separate values with spaces")
        grid = [[0 if c == "." else int(c, 16) for c in r] for r in rows]
    if len({len(r) for r in grid}) != 1:
        raise ValueError("pixels rows differ in length")
    return np.array(grid, dtype=np.uint32)


def _from_image(img: Image.Image, tim: Tim, palette: int) -> np.ndarray:
    if tim.bpp == 16:
        rgba = np.array(img.convert("RGBA"))
        return np.array([[from_rgba(*map(int, px)) for px in row] for row in rgba], dtype=np.uint32)
    if img.mode == "P":
        return np.array(img, dtype=np.uint32)
    if tim.clut_off is None or palette >= max(1, tim.clut_h):
        raise ValueError(f"palette {palette}: the texture has {tim.clut_h} CLUT rows")
    pal = tim.palette(palette)[:1 << tim.bpp]
    clear = next((i for i, c in enumerate(pal) if c == 0), None)
    opaque = [(i, to_rgba(c)[:3]) for i, c in enumerate(pal) if c != 0]
    cols = np.array([c for _, c in opaque], dtype=np.int32)
    rgba = np.array(img.convert("RGBA"), dtype=np.int32)
    out = np.zeros(rgba.shape[:2], dtype=np.uint32)
    for (j, i), _ in np.ndenumerate(out):
        r, g, b, a = rgba[j, i]
        if a < 128:
            if clear is None:
                raise ValueError(f"transparent pixel at ({i}, {j}) but CLUT row {palette} has no 0x0000 entry")
            out[j, i] = clear
        else:
            out[j, i] = opaque[int(((cols - (r, g, b)) ** 2).sum(1).argmin())][0]
    return out


def block(p: Patch, tim: Tim, read=None) -> np.ndarray:
    """The texels patch `p` writes (h, w). `read(Texture) -> Tim` opens another texture (copy from)."""
    if p.pixels is not None:
        return _parse_pixels(p.pixels, tim.bpp)
    if p.image is not None:
        return _from_image(Image.open(p.image), tim, p.palette)
    src = tim if p.copy_from == p.texture or read is None else read(p.copy_from)
    x, y, w, h = p.copy
    if x + w > src.width or y + h > src.height:
        raise ValueError(f"copy {list(p.copy)} runs off the {src.width}x{src.height} texture {p.copy_from}")
    out = texels(src)[y:y + h, x:x + w].astype(np.uint32)
    if p.recolour:
        out = np.vectorize(lambda v: p.recolour.get(int(v), int(v)), otypes=[np.uint32])(out)
    return out


def apply(container, patches: list[Patch], read=None) -> None:
    """Write `patches` (all on textures of `container`'s file) into it (textures.Container)."""
    for p in patches:
        blob = container.part(p.texture.part)
        tim = Tim.parse(bytes(blob), p.texture.offset)
        _check_size(p, tim)
        b = block(p, tim, read)     # a copy within the same texture reads it as it is now
        if b.size > MAX_TEXELS:
            raise ValueError(f"{p.where}: {b.shape[1]}x{b.shape[0]} is more than a small patch ({MAX_TEXELS} texels)")
        write(tim, p.x, p.y, b)
        blob[p.texture.offset:p.texture.offset + len(tim.blob)] = tim.blob


def _check_size(p: Patch, tim: Tim) -> None:
    if p.texture.size and p.texture.size != (tim.width, tim.height, tim.bpp):
        w, h, bpp = p.texture.size
        raise ValueError(f"{p.where}: {p.texture} is {tim.width}x{tim.height} {tim.bpp}bpp, not {w}x{h} {bpp}bpp")


def reader(disc):
    """read(Texture) -> Tim from FF7's files on `disc` (copy recipes take FF7's texels)."""
    from .textures import Container
    cache: dict[str, object] = {}

    def read(t: Texture) -> Tim:
        if t.path not in cache:
            cache[t.path] = Container(t.path, disc.read(t.path))
        return Tim.parse(bytes(cache[t.path].part(t.part)), t.offset)
    return read


def by_file(patches: list[Patch]) -> dict[str, list[Patch]]:
    out: dict[str, list[Patch]] = {}
    for p in patches:
        out.setdefault(p.texture.path, []).append(p)
    return out


def validate(mod: Path, disc=None) -> list[str]:
    """The files, and with a disc a dry run of every patch on it."""
    patches, problems = load(mod)
    if disc is None or not patches:
        for p in patches:
            if p.pixels is not None:
                try:
                    _parse_pixels(p.pixels, p.texture.size[2] if p.texture.size else 4)
                except ValueError as e:
                    problems.append(f"{p.where}: {e}")
        return problems
    from .textures import Container
    read = reader(disc)
    for path, items in by_file(patches).items():
        try:
            c = Container(path, disc.read(path))
        except KeyError:
            problems += [f"{p.where}: no file {path} on disc 1" for p in items]
            continue
        for p in items:
            try:
                apply(c, [p], read)
            except (KeyError, ValueError) as e:
                problems.append(f"{p.where}: {e}")
    return problems


# -- on screen (scenarios) -----------------------------------------------------------------

@lru_cache(maxsize=8)
def _glyphs(mod: str, base: str) -> dict[str, dict]:
    """{patch name: {"mod": texels, "ff7": FF7's texels of the rect, "rows": the CLUT rows, "bpp"}}."""
    from .disc import Disc
    patches, problems = load(Path(mod))
    if problems:
        raise ValueError("; ".join(problems))
    d = Disc.open(Path(base))
    try:
        read = reader(d)
        out = {}
        for p in patches:
            tim = read(p.texture)
            b = block(p, tim, read)
            h, w = b.shape
            rows = [tim.palette(r) for r in range(tim.clut_h)] if tim.clut_off is not None else []
            out[p.name] = {"mod": b, "ff7": texels(tim)[p.y:p.y + h, p.x:p.x + w].astype(np.uint32),
                           "rows": rows, "bpp": tim.bpp}
        return out
    finally:
        d.close()


def find(frame: np.ndarray, glyph: np.ndarray, rows: list[list[int]], bpp: int, tol: int = 12) -> list[tuple]:
    """Every (x, y) where `glyph` (texels) is drawn 1:1 in `frame` (h, w, 3 RGB) with one of the CLUT
    `rows`: each opaque texel within `tol` of its colour per channel (the core's RGB565 output rounds
    green). Transparent texels (0x0000) are not compared."""
    f = np.asarray(frame)[..., :3].astype(np.int16)
    gh, gw = glyph.shape
    H, W = f.shape[0] - gh + 1, f.shape[1] - gw + 1
    if H <= 0 or W <= 0:
        return []
    hits: set[tuple[int, int]] = set()
    for pal in (rows if bpp in (4, 8) else [None]):
        ok = np.ones((H, W), bool)
        opaque = 0
        for (j, i), v in np.ndenumerate(glyph):
            c = int(v) if pal is None else pal[int(v)]
            if c == 0:
                continue
            opaque += 1
            rgb = np.array(to_rgba(c)[:3], dtype=np.int16)
            ok &= (np.abs(f[j:j + H, i:i + W] - rgb) <= tol).all(-1)
            if not ok.any():
                break
        if opaque:
            hits |= {(int(x), int(y)) for y, x in zip(*np.nonzero(ok))}
    return sorted(hits)


def on_screen(frame: np.ndarray, name: str, mod: Path | None = None, base: Path | None = None) -> dict:
    """Where patch `name` shows in `frame`: {"mod": [(x, y)…] where the patch's texels are drawn,
    "ff7": […] where FF7's texels of the same rectangle are}."""
    from . import config
    g = _glyphs(str(mod or config.MOD), str(base or config.base_bin(1)))
    if name not in g:
        raise KeyError(f"no texture patch {name!r} (have {', '.join(g) or 'none'})")
    e = g[name]
    return {k: find(frame, e[k], e["rows"], e["bpp"]) for k in ("mod", "ff7")}

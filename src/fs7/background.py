"""Field backgrounds: the tile map in DAT section 3 composed with the MIM's
VRAM pages, layered PNG export, and small edits (logos, signs, lettering)
fitted into FF7's own tiles (docs/ART.md "Small background edits",
docs/FORMATS.md "Field backgrounds").

Tile map (section 3)::

    0x00  4 x u32 offsets (from the section start) of the layer 0 tiles,
          the texture page list, the layer 1 tiles and the layer 2/3 tiles
    0x10  draw lists: runs (s16 y, u16 first tile, u16 count); 0x7FFE g 0
          closes texture page group g; 0x7FFF closes a layer (always 4)
    layer 0     8 bytes: s16 x, y, u8 u, v, u16 CLUT              16 x 16
    pages       u16 GPU texpage per group (layers 0, 2, 3)
    layer 1     14 bytes: + u16 texpage, u16 depth id, u8 param, u8 state
    layer 2, 3  10 bytes: layer 0 + u8 param, u8 state            32 x 32

Tile numbers in the runs count across layers (layer 1 starts after the last
layer 0 tile). `param` bit 7 = semi-transparent; its low bits name a
background animation that scripts drive with BGON/BGOFF (state = one bit).

Small edits (GAME_DESIGN 9.12: logos and lettering, no repaints): a decal
PNG placed on one exported plane goes into the texels of the tiles it
covers, quantised to their palettes: colours the palette already has, plus
new colours in entries no tile uses. Entries the map's scripts load at
runtime (LDPAL) are never used. Nothing moves: tile map, walkmesh and
camera stay FF7's, only the MIM changes. Edits that would need new tiles,
change texels another tile shows too, or are more than small are refused.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import dialog, lzss, mim
from .field import FieldDat, u16

SIZES = (16, 16, 32, 32)
LAYER_DEPTH = {0: 4095, 2: 4096, 3: 0}     # layer 1 tiles carry their own depth id
BLEND_NAMES = ("average", "add", "subtract", "add-quarter")
CLUT_Y = 480                               # palette row 0 of the CLUT strip (field scripts' palette ids)


def _s16(b: bytes, o: int) -> int:
    return int.from_bytes(b[o:o + 2], "little", signed=True)


@dataclass
class Tile:
    layer: int
    index: int          # tile number as the draw lists count them
    record: int         # byte offset of its record in section 3
    x: int              # destination, relative to the background's centre
    y: int
    u: int              # source texel inside the texture page
    v: int
    clut: int           # GPU CLUT word: x / 16 | y << 6
    tpage: int          # GPU texpage word: x / 64 | (y / 256) << 4 | blend << 5 | depth << 7
    group: int = -1     # texture page group (layers 0, 2, 3)
    depth_id: int = 4095
    id_word: int = 0    # layer 1: the raw u16 holding the depth id
    param: int = 0
    state: int = 0
    blend: bool = False

    @property
    def size(self) -> int:
        return SIZES[self.layer]

    @property
    def bpp(self) -> int:
        return (4, 8, 16, 16)[(self.tpage >> 7) & 3]

    @property
    def abr(self) -> int:
        return (self.tpage >> 5) & 3

    @property
    def page(self) -> tuple[int, int]:
        return (self.tpage & 0xF) * 64, ((self.tpage >> 4) & 1) * 256

    @property
    def clut_xy(self) -> tuple[int, int]:
        return (self.clut & 0x3F) * 16, (self.clut >> 6) & 0x1FF

    @property
    def colours(self) -> int:
        return {4: 16, 8: 256}.get(self.bpp, 0)

    def texel_rect(self) -> tuple[int, int, int, int]:
        """(x, y, w, h) in VRAM words of the texels this tile shows."""
        per = 16 // self.bpp
        px, py = self.page
        return px + self.u // per, py + self.v, self.size // per, self.size

    def visible(self, masks: dict[int, int]) -> bool:
        return self.param == 0 or bool(self.state & masks.get(self.param, 0))

    def draw_key(self) -> int:
        return LAYER_DEPTH.get(self.layer, self.depth_id)


@dataclass
class TileMap:
    raw: bytes
    offsets: tuple[int, int, int, int]
    tiles: list[Tile]
    pages: list[int]                       # texpage word per group
    runs: list[list[tuple[int, int, int]]] = field(default_factory=list)   # per layer: (y, first, count)

    @classmethod
    def parse(cls, sec: bytes) -> "TileMap":
        if len(sec) < 16:
            raise ValueError("tile map too short")
        offs = tuple(int.from_bytes(sec[4 * i:4 * i + 4], "little") for i in range(4))
        s1, s2, s3, s4 = offs
        if not 16 <= s1 <= s2 <= s3 <= s4 <= len(sec):
            raise ValueError(f"bad tile map offsets {offs}")
        runs: list[list[tuple[int, int, int]]] = [[]]
        group_end: list[int] = []          # first tile after each texture page group
        last = 0
        o = 16
        while o < s1:
            t = u16(sec, o)
            if t == 0x7FFF:
                runs.append([])
                o += 2
            elif t == 0x7FFE:
                if u16(sec, o + 2) != len(group_end):
                    raise ValueError(f"texture page group {u16(sec, o + 2)} out of order at {o}")
                group_end.append(last)
                o += 6
            else:
                y, first, count = _s16(sec, o), u16(sec, o + 2), u16(sec, o + 4)
                if first != last:
                    raise ValueError(f"draw list run at {o} starts at tile {first}, expected {last}")
                runs[-1].append((y, first, count))
                last = first + count
                o += 6
        if o != s1 or len(runs) != 5 or runs[4]:
            raise ValueError("tile map draw lists do not end in 4 layer markers")
        runs = runs[:4]
        pages = [u16(sec, s2 + 2 * i) for i in range((s3 - s2) // 2)]
        if len(pages) != len(group_end):
            raise ValueError(f"{len(pages)} texture pages for {len(group_end)} groups")
        counts = [sum(c for _, _, c in r) for r in runs]
        n0, n1, n23 = (s2 - s1) // 8, (s4 - s3) // 14, (len(sec) - s4) // 10
        if counts[0] != n0 or counts[1] != n1 or counts[2] + counts[3] != n23:
            raise ValueError(f"draw lists count {counts} tiles, records hold {n0}, {n1}, {n23}")

        def group_of(index: int) -> int:
            for g, end in enumerate(group_end):
                if index < end:
                    return g
            raise ValueError(f"tile {index} is in no texture page group")

        tiles: list[Tile] = []
        for k in range(n0):
            r = s1 + 8 * k
            g = group_of(k)
            tiles.append(Tile(0, k, r, _s16(sec, r), _s16(sec, r + 2), sec[r + 4], sec[r + 5], u16(sec, r + 6),
                              pages[g], group=g))
        for k in range(n1):
            r = s3 + 14 * k
            word = u16(sec, r + 10)
            tiles.append(Tile(1, n0 + k, r, _s16(sec, r), _s16(sec, r + 2), sec[r + 4], sec[r + 5], u16(sec, r + 6),
                              u16(sec, r + 8), depth_id=word & 0xFFF, id_word=word, param=sec[r + 12] & 0x7F,
                              state=sec[r + 13], blend=bool(sec[r + 12] & 0x80)))
        for k in range(n23):
            r = s4 + 10 * k
            index = n0 + n1 + k
            g = group_of(index)
            tiles.append(Tile(2 if k < counts[2] else 3, index, r, _s16(sec, r), _s16(sec, r + 2), sec[r + 4],
                              sec[r + 5], u16(sec, r + 6), pages[g], group=g, param=sec[r + 8] & 0x7F,
                              state=sec[r + 9], blend=bool(sec[r + 8] & 0x80)))
        return cls(sec, offs, tiles, pages, runs)

    def pack(self) -> bytes:
        """Section 3 with the tiles' source, CLUT and page written back (same
        size; destinations, depth ids and animations are kept as they are)."""
        out = bytearray(self.raw)
        pages = list(self.pages)
        for t in self.tiles:
            r = t.record
            out[r + 4] = t.u
            out[r + 5] = t.v
            out[r + 6:r + 8] = t.clut.to_bytes(2, "little")
            if t.layer == 1:
                out[r + 8:r + 10] = t.tpage.to_bytes(2, "little")
            elif pages[t.group] != t.tpage:
                if self.pages[t.group] != pages[t.group]:
                    raise ValueError(f"tiles of texture page group {t.group} disagree on their page")
                pages[t.group] = t.tpage
        s2 = self.offsets[1]
        for g, p in enumerate(pages):
            out[s2 + 2 * g:s2 + 2 * g + 2] = p.to_bytes(2, "little")
        return bytes(out)


# -- VRAM -------------------------------------------------------------------
def vram_of(raw_mim: bytes) -> np.ndarray:
    v = np.zeros((512, 1024), dtype=np.uint16)
    for x, y, w, h, data in mim.blocks(raw_mim):
        v[y:y + h, x:x + w] = np.frombuffer(data, dtype="<u2").reshape(h, w)
    return v


def pack_mim(raw_mim: bytes, vram: np.ndarray) -> bytes:
    """The MIM with every block re-read from `vram` (same blocks, same size)."""
    out = bytearray()
    for x, y, w, h, _ in mim.blocks(raw_mim):
        out += (12 + 2 * w * h).to_bytes(4, "little")
        out += b"".join(v.to_bytes(2, "little") for v in (x, y, w, h))
        out += vram[y:y + h, x:x + w].astype("<u2").tobytes()
    tail = sum(12 + 2 * w * h for _, _, w, h, _ in mim.blocks(raw_mim))
    return bytes(out) + raw_mim[tail:]


def indices(vram: np.ndarray, t: Tile) -> np.ndarray | None:
    """The tile's palette indices (size x size), or None for 16-bit tiles."""
    x, y, w, h = t.texel_rect()
    words = vram[y:y + h, x:x + w].astype(np.uint16)
    if t.bpp == 8:
        out = np.empty((h, w * 2), dtype=np.uint16)
        out[:, 0::2] = words & 0xFF
        out[:, 1::2] = words >> 8
        return out
    if t.bpp == 4:
        out = np.empty((h, w * 4), dtype=np.uint16)
        for k in range(4):
            out[:, k::4] = (words >> (4 * k)) & 0xF
        return out
    return None


def put_indices(vram: np.ndarray, t: Tile, idx: np.ndarray) -> None:
    x, y, w, h = t.texel_rect()
    idx = idx.astype(np.uint16)
    if t.bpp == 8:
        vram[y:y + h, x:x + w] = idx[:, 0::2] | (idx[:, 1::2] << 8)
    elif t.bpp == 4:
        words = np.zeros((h, w), dtype=np.uint16)
        for k in range(4):
            words |= (idx[:, k::4] & 0xF) << (4 * k)
        vram[y:y + h, x:x + w] = words
    else:
        raise ValueError("16-bit tiles have no palette")


def palette(vram: np.ndarray, t: Tile) -> np.ndarray:
    cx, cy = t.clut_xy
    return vram[cy, cx:cx + t.colours]


def texels(vram: np.ndarray, t: Tile) -> np.ndarray:
    """The tile's 15-bit colours (size x size); 0 = transparent."""
    idx = indices(vram, t)
    if idx is None:
        x, y, w, h = t.texel_rect()
        return vram[y:y + h, x:x + w].copy()
    return palette(vram, t)[idx]


def rgb(words: np.ndarray) -> np.ndarray:
    w = words.astype(np.uint16)
    return np.stack([(w & 31) << 3, ((w >> 5) & 31) << 3, ((w >> 10) & 31) << 3], axis=-1).astype(np.uint8)


def rgba(words: np.ndarray) -> np.ndarray:
    out = np.zeros(words.shape + (4,), dtype=np.uint8)
    out[..., :3] = rgb(words)
    out[..., 3] = np.where(words != 0, 255, 0)
    return out


def word(r: int, g: int, b: int, stp: bool = False) -> int:
    w = (r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10)
    return w | 0x8000 if stp or w == 0 else w      # black needs the STP bit, or it is transparent


# -- background ---------------------------------------------------------------
@dataclass
class Background:
    name: str
    tilemap: TileMap
    vram: np.ndarray
    mim_raw: bytes
    masks: dict[int, int]                  # param -> state bits on after the init scripts
    rewrites: dict[int, range] | None = field(default_factory=dict)   # palette_writes()

    @classmethod
    def load(cls, name: str, dat: FieldDat, mim_raw: bytes) -> "Background":
        return cls(name, TileMap.parse(dat.sections[2]), vram_of(mim_raw), mim_raw, initial_states(dat),
                   palette_writes(dat))

    @classmethod
    def from_disc(cls, disc, name: str, dat: FieldDat | None = None) -> "Background":
        if dat is None:
            dat = FieldDat.from_file(disc.read(f"FIELD/{name}.DAT"))
        return cls.load(name, dat, lzss.decompress(disc.read(f"FIELD/{name}.MIM")))

    @property
    def tiles(self) -> list[Tile]:
        return self.tilemap.tiles

    def extent(self) -> tuple[int, int, int, int]:
        """(x0, y0, width, height) covering every tile."""
        if not self.tiles:
            return 0, 0, 0, 0
        x0 = min(t.x for t in self.tiles)
        y0 = min(t.y for t in self.tiles)
        x1 = max(t.x + t.size for t in self.tiles)
        y1 = max(t.y + t.size for t in self.tiles)
        return x0, y0, x1 - x0, y1 - y0

    def draw_order(self, masks: dict[int, int] | None = None, everything: bool = False) -> list[Tile]:
        """Visible tiles back to front: the higher depth first (layer 2 = 4096,
        layer 0 = 4095, layer 1 by id, layer 3 = 0), record order within one."""
        masks = self.masks if masks is None else masks
        shown = [t for t in self.tiles if everything or t.visible(masks)]
        return sorted(shown, key=lambda t: -t.draw_key())

    def compose(self, masks: dict[int, int] | None = None, tiles: list[Tile] | None = None) -> Image.Image:
        """RGBA picture of the background (the extent) with PSX blending."""
        x0, y0, w, h = self.extent()
        acc = np.zeros((h, w, 3), dtype=np.int32)
        alpha = np.zeros((h, w), dtype=bool)
        order = self.draw_order(masks) if tiles is None else tiles
        for t in order:
            col = texels(self.vram, t)
            f = rgb(col).astype(np.int32)
            s = t.size
            sl = (slice(t.y - y0, t.y - y0 + s), slice(t.x - x0, t.x - x0 + s))
            dst = acc[sl]
            drawn = col != 0
            semi = drawn & ((col & 0x8000) != 0) & t.blend
            solid = drawn & ~semi
            dst[solid] = f[solid]
            if semi.any():
                b, ff = dst[semi], f[semi]
                dst[semi] = [(b + ff) // 2, b + ff, b - ff, b + ff // 4][t.abr]
            np.clip(dst, 0, 255, out=dst)
            alpha[sl] |= drawn
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[..., :3] = acc.astype(np.uint8)
        out[..., 3] = np.where(alpha, 255, 0)
        return Image.fromarray(out, "RGBA")

    # -- planes: the layered export -------------------------------------------
    def planes(self) -> dict[str, list[Tile]]:
        """Tiles grouped into PNG planes that stack back to front: one per
        layer, layer 1 split by depth id, animation (param/state) and blend
        mode; a plane never holds two tiles on the same spot."""
        groups: dict[str, list[Tile]] = {}
        for t in self.draw_order(everything=True):
            name = f"layer{t.layer}"
            if t.layer == 1:
                name += f"-z{t.depth_id:04d}"
            if t.param:
                name += f"-p{t.param}s{t.state.bit_length() - 1}"
            if t.blend:
                name += f"-{BLEND_NAMES[t.abr]}"
            k = 0
            while True:
                key = name + (f"-{k}" if k else "")
                spots = groups.setdefault(key, [])
                if all((o.x, o.y) != (t.x, t.y) for o in spots):
                    spots.append(t)
                    break
                k += 1
        return groups

    def plane_image(self, tiles: list[Tile]) -> Image.Image:
        """The plane's raw texel colours (no blending), alpha 0 where nothing is drawn."""
        x0, y0, w, h = self.extent()
        out = np.zeros((h, w, 4), dtype=np.uint8)
        for t in tiles:
            out[t.y - y0:t.y - y0 + t.size, t.x - x0:t.x - x0 + t.size] = rgba(texels(self.vram, t))
        return Image.fromarray(out, "RGBA")

    def export(self, out: Path) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        x0, y0, w, h = self.extent()
        planes = self.planes()
        plane_of = {id(t): name for name, ts in planes.items() for t in ts}
        self.compose().save(out / "flat.png")
        for name, ts in planes.items():
            self.plane_image(ts).save(out / f"{name}.png")
        meta = {
            "map": self.name,
            "origin": [x0, y0],
            "size": [w, h],
            "note": "PNG pixel (px, py) is background (x0 + px, y0 + py); planes stack in the listed order "
                    "(back to front) and flat.png is them composed with the initial animation states",
            "initial_states": {str(p): [b for b in range(8) if m >> b & 1] for p, m in sorted(self.masks.items())},
            "planes": [{"file": f"{n}.png", "tiles": len(ts)} for n, ts in planes.items()],
            "tiles": [{"i": t.index, "layer": t.layer, "plane": plane_of[id(t)], "x": t.x, "y": t.y,
                       "page": list(t.page), "u": t.u, "v": t.v, "bpp": t.bpp, "clut": list(t.clut_xy),
                       "depth": t.draw_key(), "param": t.param, "state": t.state,
                       "blend": BLEND_NAMES[t.abr] if t.blend else None} for t in self.tiles],
        }
        (out / "background.json").write_text(json.dumps(meta, indent=None, separators=(",", ":")) + "\n")
        return meta


# -- initial animation states ---------------------------------------------------
def initial_states(dat: FieldDat) -> dict[int, int]:
    """param -> state bits after every entity's init script ran (constant
    BGON 0xE0, BGOFF 0xE1, BGCLR 0xE4 only; scripts run in entity order)."""
    s = dat.script
    masks: dict[int, int] = {}
    entities = s[2]
    table = 32 + 8 * entities + 4 * u16(s, 6)
    for e in range(entities):
        start = u16(s, table + 64 * e)
        o = start
        end = u16(s, 4)
        while o < end:
            op = s[o]
            n = dialog.instruction_length(s, o)
            if n == 0 or op == 0x00:          # RET ends the init part
                break
            if op in (0xE0, 0xE1) and s[o + 1] == 0:
                bit = 1 << (s[o + 3] & 7)
                p = s[o + 2]
                masks[p] = masks.get(p, 0) | bit if op == 0xE0 else masks.get(p, 0) & ~bit
            elif op == 0xE4 and s[o + 1] == 0:
                masks[s[o + 2]] = 0
            o += n
    return {p: m for p, m in masks.items() if m}




def palette_writes(dat: FieldDat) -> dict[int, range] | None:
    """Palette row -> the entries the map's scripts overwrite at runtime.

    Only LDPAL (0xE6: banks, palette array, row, count - 1) writes VRAM; the
    other palette opcodes work on palette arrays in RAM (STPAL reads a row,
    MPPAL/ADPAL/CPPAL/RTPAL change arrays). MDS7's neon pulse is STPAL row
    14 -> MPPAL -> LDPAL back into row 14 every frame. None when some LDPAL
    takes its row from a variable, or a map uses LDPLS (format unverified):
    then any row may change."""
    s = dat.script
    out: dict[int, range] = {}
    for a, b in dialog.script_ranges(s):
        for o in dialog.disassemble(s, a, b) or []:
            if s[o] == 0xEC:
                return None
            if s[o] == 0xE6:
                if s[o + 1] & 0x0F:
                    return None
                row, count = s[o + 3], s[o + 4] + 1
                out[row] = range(0, max(count, out.get(row, range(0)).stop))
    return out


# -- small edits: mod/backgrounds/<MAP>/edits.toml ------------------------------------
EDITS_TOML = "edits.toml"
MAX_BOX = 128            # an edit's changed pixels fit in MAX_BOX x MAX_BOX
MAX_TILES = 64           # one map's edits touch at most this many tiles,
MAX_SHARE = 0.10         # and at most this share of the map's tiles
KEYS = {"image", "plane", "layer", "at", "note"}


@dataclass
class Edit:
    where: str                             # for messages: "MD8_1/edits.toml edit 1 (vandelay.png)"
    plane: str                             # the exported plane it is painted on (layer0, layer1-z0168, ...)
    at: tuple[int, int]                    # its top-left in the export's PNG pixels
    rgba: np.ndarray                       # alpha >= 128 = paint, below = keep FF7's pixel


@dataclass
class Report:
    tiles: int = 0
    pixels: int = 0
    new_colours: int = 0
    worst: float = 0.0                     # largest RMS colour error after quantising (0-255)
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)   # changed area per edit, x0 y0 x1 y1
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{self.tiles} tiles, {self.pixels} pixels, {self.new_colours} new palette colours, "
                f"worst colour error {self.worst:.0f}/255")


def _box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def load_edits(folder: Path) -> tuple[list[Edit], list[str]]:
    """The [[edit]] tables of `folder`/edits.toml, PNGs loaded; problems
    that need no disc (keys, files, the painted area's size)."""
    path = folder / EDITS_TOML
    if not path.exists():
        return [], [f"{folder.name}: no {EDITS_TOML} (see docs/ART.md, Small background edits)"]
    try:
        doc = tomllib.loads(path.read_text())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        return [], [f"{folder.name}/{EDITS_TOML}: {e}"]
    problems = [f"{folder.name}/{EDITS_TOML}: unknown table {k!r} (only [[edit]])" for k in doc if k != "edit"]
    edits = []
    for k, e in enumerate(doc.get("edit", []), 1):
        where = f"{folder.name}/{EDITS_TOML} edit {k}"
        if not isinstance(e, dict):
            problems.append(f"{where}: must be a [[edit]] table")
            continue
        if set(e) - KEYS:
            problems.append(f"{where}: unknown keys {sorted(set(e) - KEYS)} (keys: {', '.join(sorted(KEYS))})")
        image = e.get("image")
        if not isinstance(image, str) or not image.lower().endswith(".png") or "/" in image:
            problems.append(f"{where}: image = \"NAME.png\" (a PNG next to {EDITS_TOML})")
            continue
        where += f" ({image})"
        plane, layer = e.get("plane"), e.get("layer")
        if plane is None and isinstance(layer, int) and layer in (0, 2, 3):
            plane = f"layer{layer}"
        if not isinstance(plane, str):
            problems.append(f"{where}: plane = \"layer0\" (an exported plane's name; layer 1 is split by depth, "
                            f"e.g. \"layer1-z0168\")")
            continue
        at = e.get("at")
        if not (isinstance(at, list) and len(at) == 2 and all(isinstance(v, int) and v >= 0 for v in at)):
            problems.append(f"{where}: at = [x, y] (the PNG's top-left in the export's pixels)")
            continue
        try:
            rgba = np.asarray(Image.open(folder / image).convert("RGBA"))
        except (OSError, ValueError) as err:
            problems.append(f"{where}: {err}")
            continue
        box = _box(rgba[..., 3] >= 128)
        if box is None:
            problems.append(f"{where}: paints nothing (every pixel is transparent)")
            continue
        w, h = box[2] - box[0], box[3] - box[1]
        if w > MAX_BOX or h > MAX_BOX:
            problems.append(f"{where}: paints {w}x{h} pixels; small edits only (at most {MAX_BOX}x{MAX_BOX} "
                            f"per edit: logos, signs, lettering)")
            continue
        edits.append(Edit(where, plane, (at[0], at[1]), rgba))
    if not doc.get("edit") and not problems:
        problems.append(f"{folder.name}/{EDITS_TOML}: no [[edit]]")
    for png in sorted(folder.glob("*.png")):
        if not any(png.name == e.get("image") for e in doc.get("edit", []) if isinstance(e, dict)):
            problems.append(f"{folder.name}/{png.name}: not used by {EDITS_TOML}")
    return edits, problems


def plan(bg: Background, edits: list[Edit], report: Report, *, tile_limit: int | None = None) -> dict[int, np.ndarray]:
    """tile list position -> the RGBA (size x size) each touched tile should show."""
    x0, y0, w, h = bg.extent()
    planes = bg.planes()
    pos = {id(t): i for i, t in enumerate(bg.tiles)}
    targets: dict[int, np.ndarray] = {}
    for e in edits:
        ts = planes.get(e.plane)
        if ts is None:
            report.problems.append(f"{e.where}: {bg.name} has no plane {e.plane!r} (fs7 background export "
                                   f"{bg.name}: {', '.join(planes)})")
            continue
        ax, ay = e.at
        eh, ew = e.rgba.shape[:2]
        if ax + ew > w or ay + eh > h:
            report.problems.append(f"{e.where}: at {ax},{ay} it reaches past the background ({w}x{h})")
            continue
        old = np.asarray(bg.plane_image(ts))
        new = old.copy()
        paint = e.rgba[..., 3] >= 128
        new[ay:ay + eh, ax:ax + ew][paint] = e.rgba[paint]
        new[ay:ay + eh, ax:ax + ew, 3][paint] = 255
        changed = _changed(old, new)
        box = _box(changed)
        if box is None:
            report.notes.append(f"{e.where}: changes nothing")
            continue
        covered = np.zeros((h, w), dtype=bool)
        for t in ts:
            covered[t.y - y0:t.y - y0 + t.size, t.x - x0:t.x - x0 + t.size] = True
        outside = changed & ~covered
        if outside.any():
            report.problems.append(f"{e.where}: {int(outside.sum())} painted pixels fall where {e.plane} has no "
                                   f"tile; that needs new tiles (refused: small edits keep FF7's tiles)")
            continue
        report.boxes.append(box)
        for t in ts:
            sl = (slice(t.y - y0, t.y - y0 + t.size), slice(t.x - x0, t.x - x0 + t.size))
            mine = changed[sl]
            if not mine.any():
                continue
            i = pos[id(t)]
            tgt = targets.get(i)
            if tgt is None:
                tgt = rgba(texels(bg.vram, t))
            tgt[mine] = new[sl][mine]
            targets[i] = tgt
            if t.blend:
                report.notes.append(f"{e.where}: tile {t.index} is drawn semi-transparently "
                                    f"({BLEND_NAMES[t.abr]}); the decal blends with what is behind it")
    limit = min(MAX_TILES, max(1, int(MAX_SHARE * len(bg.tiles)))) if tile_limit is None else tile_limit
    if len(targets) > limit:
        report.problems.append(f"{bg.name}: the edits touch {len(targets)} of its {len(bg.tiles)} tiles; small "
                               f"edits only (at most {limit}: logos, signs, lettering, no repaints)")
    return targets


def _changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pixels that differ beyond the 5-bit colour precision (or in coverage)."""
    va, vb = a[..., 3] >= 128, b[..., 3] >= 128
    colour = (np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16)) >= 8).any(axis=-1)
    return (va != vb) | (va & vb & colour)


def apply_edits(bg: Background, targets: dict[int, np.ndarray], report: Report) -> None:
    """Write the touched tiles' new texels (and new palette colours) into
    bg.vram. Refuses (report.problems, bg unchanged) texels shared with a
    tile that does not change the same way."""
    rects = {i: t.texel_rect() for i, t in enumerate(bg.tiles)}
    for i in sorted(targets):
        x, y, w, h = rects[i]
        for j, (a, b, c, d) in rects.items():
            if j == i or not (a < x + w and x < a + c and b < y + h and y < b + d):
                continue
            if rects[j] == rects[i] and j in targets and not _changed(targets[j], targets[i]).any():
                continue
            t, o = bg.tiles[i], bg.tiles[j]
            report.problems.append(f"tile {t.index} (layer {t.layer} at {t.x},{t.y}) shares its texels with tile "
                                   f"{o.index} (layer {o.layer} at {o.x},{o.y}), which this edit does not change "
                                   f"the same way; both would change (refused: no new tiles)")
    if report.problems:
        return
    vram = bg.vram.copy()
    groups: dict[tuple[int, int], list[int]] = {}
    for i in sorted(targets):
        t = bg.tiles[i]
        if t.bpp == 16:
            _direct(vram, t, targets[i], report)
        else:
            groups.setdefault((t.clut, t.bpp), []).append(i)
    for members in groups.values():
        _quantise(bg, vram, members, targets, report)
    if not report.problems:
        bg.vram[:] = vram


def _direct(vram: np.ndarray, t: Tile, tgt: np.ndarray, report: Report) -> None:
    x, y, w, h = t.texel_rect()
    words = vram[y:y + h, x:x + w]
    m = _changed(rgba(words), tgt)
    q = (tgt[..., :3] >> 3).astype(np.uint16)
    new = q[..., 0] | q[..., 1] << 5 | q[..., 2] << 10
    stp = (words & 0x8000) | np.where(new == 0, 0x8000, 0).astype(np.uint16)   # black needs STP to show
    words[m] = (new | stp)[m]
    report.tiles += 1
    report.pixels += int(m.sum())


def _quantise(bg: Background, vram: np.ndarray, members: list[int], targets: dict[int, np.ndarray],
              report: Report) -> None:
    t0 = bg.tiles[members[0]]
    cx, cy = t0.clut_xy
    n = t0.colours
    pal = vram[cy, cx:cx + n].copy()
    row = cy - CLUT_Y
    locked = np.zeros(n, dtype=bool)               # entries a script loads at runtime
    if bg.rewrites is None:
        locked[:] = True
    elif row in bg.rewrites:
        r = bg.rewrites[row]
        locked[max(0, r.start - cx):max(0, r.stop - cx)] = True
    edit = {i: _changed(rgba(texels(vram, bg.tiles[i])), targets[i]) for i in members}
    # entries in use: every texel of every tile reading this part of the row, minus the pixels being replaced
    used = np.zeros(n, dtype=bool)
    mine = {bg.tiles[i].texel_rect(): i for i in members}
    for t in bg.tiles:
        if t.bpp == 16 or t.clut_xy[1] != cy or t.clut_xy[0] + t.colours <= cx or t.clut_xy[0] >= cx + n:
            continue
        idx = indices(vram, t)
        i = mine.get(t.texel_rect()) if t.clut == t0.clut else None
        sel = (idx if i is None else idx[~edit[i]]).ravel() + (t.clut_xy[0] - cx)
        used[sel[(sel >= 0) & (sel < n)]] = True
    free = [k for k in range(n) if not used[k] and not locked[k]]
    existing = [k for k in range(n) if used[k] and not locked[k] and pal[k] != 0]
    want = np.concatenate([targets[i][edit[i]][:, :3] for i in members])
    q = (want >> 3).astype(np.int32)
    keys, counts = np.unique(q[:, 0] | q[:, 1] << 5 | q[:, 2] << 10, return_counts=True)

    def as_rgb(words):
        words = np.asarray(words, dtype=np.int32)
        return np.stack([words & 31, (words >> 5) & 31, (words >> 10) & 31], -1)

    cand = as_rgb(keys)
    have = as_rgb(pal[existing] & 0x7FFF) if existing else np.zeros((0, 3), np.int32)
    err = ((cand[:, None, :] - have[None, :, :]) ** 2).sum(-1).min(1) if len(have) else np.full(len(cand), 1 << 20)
    missing = err > 0
    where = f"palette row {row} ({'4' if n == 16 else '8'}-bit, entries {cx}-{cx + n - 1})"
    if locked.any():
        report.notes.append(f"{bg.name} {where}: entries {', '.join(_ranges(np.nonzero(locked)[0]))} are loaded "
                            f"by the map's scripts at runtime (LDPAL); not used")
    stp = bool(t0.blend) and bool((pal[existing] & 0x8000).any()) if existing else False
    added = []
    if missing.any() and free:
        pts, wts = cand[missing], counts[missing] * err[missing]
        centres = pts if len(pts) <= len(free) else _kmeans(pts.astype(np.float64), wts.astype(np.float64),
                                                              len(free))
        for k, c in zip(free, centres):
            r, g, b = (int(round(v)) for v in c)
            pal[k] = word(r << 3, g << 3, b << 3, stp)
            added.append(k)
        vram[cy, cx:cx + n] = pal
        report.new_colours += len(added)
    if missing.sum() > len(added):
        report.notes.append(f"{bg.name} {where}: {int(missing.sum())} colours not in the palette, "
                            f"{len(free)} free entries; the rest map to the nearest colour")
    choices = existing + added
    if not choices:
        report.problems.append(f"{bg.name} {where}: no usable colours (every entry is loaded at runtime)")
        return
    choice_rgb = as_rgb(pal[choices] & 0x7FFF)
    for i in members:
        t = bg.tiles[i]
        idx = indices(vram, t)
        m = edit[i]
        px = (targets[i][m][:, :3] >> 3).astype(np.int32)
        d = ((px[:, None, :] - choice_rgb[None, :, :]) ** 2).sum(-1)
        idx[m] = np.array(choices)[d.argmin(1)]
        report.worst = max(report.worst, float(np.sqrt(d.min(1).max() / 3.0)) * 8)
        put_indices(vram, t, idx)
        report.tiles += 1
        report.pixels += int(m.sum())


def _ranges(ks) -> list[str]:
    out, ks = [], [int(k) for k in ks]
    while ks:
        a = b = ks.pop(0)
        while ks and ks[0] == b + 1:
            b = ks.pop(0)
        out.append(f"{a}-{b}" if b > a else str(a))
    return out


def _kmeans(points: np.ndarray, weights: np.ndarray, k: int, rounds: int = 12) -> np.ndarray:
    """Weighted k-means in 5-bit RGB, seeded with the heaviest points."""
    order = np.argsort(-weights)
    centres = points[order[:k]].copy()
    for _ in range(rounds):
        d = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        near = d.argmin(1)
        for c in range(k):
            sel = near == c
            if sel.any():
                centres[c] = (points[sel] * weights[sel, None]).sum(0) / weights[sel].sum()
    return np.clip(np.round(centres), 0, 31)


def edit(bg: Background, edits: list[Edit]) -> Report:
    """Plan and apply `edits` to bg (in place, only when nothing is refused)."""
    report = Report()
    targets = plan(bg, edits, report)
    if not report.problems:
        apply_edits(bg, targets, report)
    return report


# -- the mod folder and the build ------------------------------------------------------
def mod_maps(mod: Path) -> list[Path]:
    root = mod / "backgrounds"
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def apply_mod(disc, mod: Path, log=print, dry_run: bool = False, only: set[str] | None = None) -> list[str]:
    """Build step: mod/backgrounds/<MAP>/edits.toml -> FIELD/<MAP>.MIM on
    this disc (maps it doesn't have are skipped). Returns the problems;
    dry_run checks without writing."""
    problems: list[str] = []
    for folder in mod_maps(mod):
        name = folder.name.upper()
        if only is not None and name not in only:
            continue
        edits, bad = load_edits(folder)
        problems += [f"mod/backgrounds/{p}" for p in bad]
        if bad:
            continue
        try:
            disc.entry(f"FIELD/{name}.MIM")
        except KeyError:
            continue
        try:
            bg = Background.from_disc(disc, name)
        except (KeyError, ValueError) as e:
            problems.append(f"mod/backgrounds/{folder.name}: {name} has no background to edit ({e})")
            continue
        report = edit(bg, edits)
        problems += [f"mod/backgrounds/{p}" if p.startswith(folder.name) else f"mod/backgrounds/{folder.name}: {p}"
                     for p in report.problems]
        if report.problems:
            continue
        for n in dict.fromkeys(report.notes):
            log(f"  backgrounds {name}: {n}")
        if not dry_run:
            raw = pack_mim(bg.mim_raw, bg.vram)
            if raw != bg.mim_raw:
                disc.replace(f"FIELD/{name}.MIM", lzss.compress(raw), f"background edits: {report.summary()}")
        log(f"backgrounds {name}: {len(edits)} edit(s), {report.summary()}")
    return problems


def preview(disc, name: str, mod: Path, out: Path) -> Report:
    """before.png / after.png / compare.png (the edited areas zoomed) of the
    map's mod edits applied to `disc`'s background, offline."""
    edits, bad = load_edits(mod / "backgrounds" / name)
    report = Report(problems=list(bad))
    if bad:
        return report
    bg = Background.from_disc(disc, name)
    before = bg.compose()
    report = edit(bg, edits)
    if report.problems:
        return report
    after = bg.compose()
    out.mkdir(parents=True, exist_ok=True)
    before.save(out / "before.png")
    after.save(out / "after.png")
    side_by_side([np.asarray(before.convert("RGB"))], [np.asarray(after.convert("RGB"))], report.boxes,
                 ).save(out / "compare.png")
    return report


def side_by_side(befores: list[np.ndarray], afters: list[np.ndarray], boxes, zoom: int = 4,
                 margin: int = 12) -> Image.Image:
    """Rows of before | after (2x), then each box zoomed before | after."""
    from PIL import ImageDraw
    rows = []
    for b, a in zip(befores, afters):
        h, w = b.shape[:2]
        im = Image.new("RGB", (4 * w + 8, 2 * h), (40, 40, 40))
        im.paste(Image.fromarray(b).resize((2 * w, 2 * h), Image.NEAREST), (0, 0))
        im.paste(Image.fromarray(a).resize((2 * w, 2 * h), Image.NEAREST), (2 * w + 8, 0))
        rows.append(im)
        for x0, y0, x1, y1 in boxes:
            x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
            x1, y1 = min(w, x1 + margin), min(h, y1 + margin)
            if x1 <= x0 or y1 <= y0:
                continue
            cw, ch = (x1 - x0) * zoom, (y1 - y0) * zoom
            z = Image.new("RGB", (2 * cw + 8, ch), (40, 40, 40))
            z.paste(Image.fromarray(b[y0:y1, x0:x1]).resize((cw, ch), Image.NEAREST), (0, 0))
            z.paste(Image.fromarray(a[y0:y1, x0:x1]).resize((cw, ch), Image.NEAREST), (cw + 8, 0))
            rows.append(z)
    width = max(r.width for r in rows)
    sheet = Image.new("RGB", (width, sum(r.height + 18 for r in rows)), (24, 24, 24))
    y = 0
    draw = ImageDraw.Draw(sheet)
    for r in rows:
        draw.text((4, y + 3), "before | after", fill=(230, 230, 120))
        sheet.paste(r, (0, y + 18))
        y += r.height + 18
    return sheet


def make_decal(bg: Background, painted: Path, plane: str, folder: Path, name: str) -> str:
    """From a whole exported plane PNG you painted on, keep only what you
    changed: folder/<name>.png (transparent elsewhere, so no FF7 pixels go
    into mod/) plus its [[edit]] in edits.toml. Returns the TOML added."""
    planes = bg.planes()
    if plane not in planes:
        raise ValueError(f"{bg.name} has no plane {plane!r} ({', '.join(planes)})")
    old = np.asarray(bg.plane_image(planes[plane]))
    new = np.asarray(Image.open(painted).convert("RGBA"))
    if new.shape != old.shape:
        raise ValueError(f"{painted.name} is {new.shape[1]}x{new.shape[0]}; the plane is {old.shape[1]}x{old.shape[0]}"
                         f" (paint on the exported {plane}.png itself)")
    box = _box(_changed(old, new))
    if box is None:
        raise ValueError(f"{painted.name} does not differ from {plane}.png")
    x0, y0, x1, y1 = box
    keep = _changed(old, new)[y0:y1, x0:x1]
    decal = new[y0:y1, x0:x1].copy()
    decal[~keep] = 0
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(decal, "RGBA").save(folder / f"{name}.png")
    stanza = f'\n[[edit]]\nimage = "{name}.png"\nplane = "{plane}"\nat = [{x0}, {y0}]\n'
    toml = folder / EDITS_TOML
    toml.write_text((toml.read_text() if toml.exists() else "") + stanza)
    return stanza


# -- in game ----------------------------------------------------------------------------
def locate(frame: np.ndarray, picture: np.ndarray, pad: int = 32) -> tuple[int, int, float]:
    """Where the screen shows the background: (x, y) of the frame's top-left
    in the picture's pixels (the camera scroll), by least squares over every
    offset (FFT), and the mean absolute error there (0-255)."""
    f = frame[..., :3].astype(np.float64).mean(-1)
    c = np.pad(picture[..., :3].astype(np.float64).mean(-1), pad)
    fh, fw = f.shape
    ch, cw = c.shape
    if ch < fh or cw < fw:
        c = np.pad(c, ((0, max(0, fh - ch)), (0, max(0, fw - cw))))
        ch, cw = c.shape
    shape = (ch, cw)
    corr = np.fft.irfft2(np.fft.rfft2(c) * np.conj(np.fft.rfft2(f, shape)), shape)[:ch - fh + 1, :cw - fw + 1]
    sq = np.pad((c ** 2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    win = sq[fh:, fw:] - sq[:-fh, fw:] - sq[fh:, :-fw] + sq[:-fh, :-fw]
    ssd = win - 2 * corr
    oy, ox = np.unravel_index(int(ssd.argmin()), ssd.shape)
    err = float(np.abs(c[oy:oy + fh, ox:ox + fw] - f).mean())
    return int(ox) - pad, int(oy) - pad, err


def try_in_game(name: str, image: str | Path | None = None, out: Path | None = None, settle: int = 240,
                log=print, machine=None, entry: int = 0) -> dict:
    """Patch just this map's edits into a build (as `fs7 model try` does),
    boot it and the unpatched copy headless, New Game, warp to the map's
    entry point `entry` (the first by default; `fs7 scenes` lists them), and
    shoot both after `settle` frames."""
    import time
    from . import config
    from .disc import Disc
    from .emu.boot import Machine
    from .preview import ingame
    name = name.upper()
    t0 = time.time()
    src, what = ingame.find_build(image)
    log(f"base: {src} ({what})")
    base = ingame.local_copy(src)
    after = ingame.clone(base, ingame.try_dir() / f"try-background-{name}.bin")
    notes: list[str] = []
    d = Disc.open(after, writable=True)
    try:
        problems = apply_mod(d, config.MOD, notes.append, only={name})
        if problems:
            raise ValueError("; ".join(problems))
        d.finish()
        changes = [f"{c.path}: {c.old_size} -> {c.new_size} bytes" + (f", moved to LBA {c.moved_to}" if c.moved_to
                                                                       else "") for c in d.changes]
    finally:
        d.close()
    if not changes:
        raise ValueError(f"no mod/backgrounds/{name} edits change {name}")
    d = Disc.open(base)
    try:
        bg = Background.from_disc(d, name)
        before_pic = np.asarray(bg.compose())
        report = edit(bg, load_edits(config.MOD / "backgrounds" / name)[0])
        after_pic = np.asarray(bg.compose())
    finally:
        d.close()
    entry_no = entry
    fid, entry = ingame.entry_point(name, entry_no)
    m = machine or Machine(base.with_suffix(".cue"))
    frames = {}
    try:
        for label, img in (("before", base), ("after", after)):
            ingame.boot(m, img)
            m.warp(fid, *entry, settle=settle)
            frames[label] = m.frame[..., :3].copy()
    finally:
        if machine is None:
            m.close()
    if out is None:
        from .tasks import channel
        out = config.OUT / channel() / "try" / f"background-{name}"
    out.mkdir(parents=True, exist_ok=True)
    for label, fr in frames.items():
        Image.fromarray(fr).save(out / f"{label}.png")
    sx, sy, err = locate(frames["before"], before_pic)
    fh, fw = frames["before"].shape[:2]
    screen_boxes = []
    for x0, y0, x1, y1 in report.boxes:
        b = (x0 - sx, y0 - sy, x1 - sx, y1 - sy)
        if b[2] > 0 and b[3] > 0 and b[0] < fw and b[1] < fh:
            screen_boxes.append(b)
    diff = np.abs(frames["after"].astype(np.int16) - frames["before"].astype(np.int16)).max(-1) > 24
    inside = np.zeros_like(diff)
    for x0, y0, x1, y1 in screen_boxes:
        inside[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    side_by_side([frames["before"]], [frames["after"]], screen_boxes).save(out / "compare.png")
    rep = {
        "map": name, "base": str(src), "field": fid, "entry_no": entry_no, "entry": list(entry), "settle": settle,
        "changes": changes, "notes": notes, "edits": report.summary(),
        "screen_offset": [sx, sy], "match_error": round(err, 1),
        "edit_boxes_on_screen": [list(b) for b in screen_boxes],
        "pixels_changed_in_boxes": int((diff & inside).sum()), "pixels_changed_elsewhere": int((diff & ~inside).sum()),
        "seconds": round(time.time() - t0, 1),
    }
    if not screen_boxes:
        rep["warning"] = "the edits are not on screen at this entry point"
    elif not rep["pixels_changed_in_boxes"]:
        rep["warning"] = "nothing changed on screen where the edits are: the patch did not show"
    (out / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    rep["out"] = str(out)
    return rep


def run_cli(args) -> None:
    """`fs7 background ls|export|preview|try|decal`."""
    import re
    import sys
    from . import config
    from .disc import Disc
    from .tasks import channel
    if args.action == "try":
        if len(args.names) != 1:
            sys.exit("fs7 background try: name one map")
        try:
            rep = try_in_game(args.names[0], args.image, Path(args.out) if args.out else None, args.settle,
                              entry=args.entry)
        except (KeyError, FileNotFoundError, ValueError) as e:
            sys.exit(f"fs7 background try: {e.args[0] if isinstance(e, KeyError) else e}")
        print(f"{rep['map']}: {rep['edits']}; on screen at {rep['edit_boxes_on_screen']} "
              f"(camera {rep['screen_offset']}, match error {rep['match_error']}); "
              f"{rep['pixels_changed_in_boxes']} pixels changed there, "
              f"{rep['pixels_changed_elsewhere']} elsewhere (animation, timing)")
        for c in rep["changes"]:
            print(f"  {c}")
        if rep.get("warning"):
            print(f"WARNING: {rep['warning']}")
        print(f"  {rep['out']}/compare.png, before.png, after.png, report.json ({rep['seconds']} s)")
        return
    d = Disc.open(Path(args.image) if args.image else config.base_bin(args.disc))
    try:
        maps = sorted(e.path[6:-4] for e in d.iso.entries()
                      if e.path.startswith("FIELD/") and e.path.endswith(".MIM"))
        if args.action == "preview" and not args.names:
            names = [f.name.upper() for f in mod_maps(config.MOD)]
        elif args.names:
            pats = [re.compile(n.replace("*", ".*") + "$", re.I) for n in args.names]
            names = [m for m in maps if any(p.match(m) for p in pats)]
        else:
            names = maps if args.action == "ls" else []
        if args.action in ("export", "decal") and not args.names:
            sys.exit(f"name the map(s) to {args.action} (e.g. MD8_1 'MDS7*'); there are {len(maps)}")
        if args.action == "decal" and (len(names) != 1 or not args.painted or not args.name):
            sys.exit("fs7 background decal MAP --painted EDITED.png --plane layer0 --name NAME")
        failed = False
        for name in names:
            try:
                bg = Background.from_disc(d, name)
            except (KeyError, ValueError) as e:
                print(f"{name}: no background ({e})")
                continue
            if args.action == "ls":
                x0, y0, w, h = bg.extent()
                layers = [sum(t.layer == k for t in bg.tiles) for k in range(4)]
                anims = len({t.param for t in bg.tiles if t.param})
                blends = sum(t.blend for t in bg.tiles)
                rows = "unknown" if bg.rewrites is None else ",".join(map(str, sorted(bg.rewrites))) or "-"
                print(f"{name:10s} {w:4d}x{h:<4d} at {x0},{y0}  tiles {'/'.join(map(str, layers))}  "
                      f"animations {anims}  blended {blends}  runtime palette rows {rows}")
            elif args.action == "export":
                dest = Path(args.out) / name if args.out else config.WORK / "extract" / "backgrounds" / name
                meta = bg.export(dest)
                print(f"{name}: {len(meta['planes'])} planes, {len(meta['tiles'])} tiles -> {dest}")
            elif args.action == "decal":
                stanza = make_decal(bg, Path(args.painted), args.plane, config.MOD / "backgrounds" / name, args.name)
                print(f"mod/backgrounds/{name}/{args.name}.png and edits.toml:{stanza}")
            else:
                dest = Path(args.out) / name if args.out else config.OUT / channel() / "backgrounds" / name
                report = preview(d, name, config.MOD, dest)
                for n in dict.fromkeys(report.notes):
                    print(f"{name}: {n}")
                if report.problems:
                    failed = True
                    print("\n".join(f"{name}: problem: {p}" for p in report.problems))
                    continue
                print(f"{name}: {report.summary()} -> {dest}/compare.png")
        if failed:
            sys.exit(1)
    finally:
        d.close()

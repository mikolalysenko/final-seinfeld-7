"""Burnt-in movie subtitles: erase FF7's lettering and draw new lines in
FF7's own font (docs/FMV.md, "Subtitles").

Two FF7 movies carry their English subtitles in the picture itself:

* JENOVA_E (320×224) letters over the picture: white (about 230), centred,
  capitals standing on row 202, typed on at about 17 characters a second,
  then faded out over one frame.
* ENDING2E (640×192) letters in the black letterbox band under the picture
  (rows 152-191): white (about 245), centred, capitals on row 175, whole
  lines on and off. Its pixels are half as wide as they are tall (640 across
  the same screen), so glyphs are drawn twice as wide.

A spec's `[subtitles]` table says how to erase the old lettering and what to
draw instead. `blank = "band"` paints the band black (letterboxed movies);
`blank = "text"` erases only the lettering, filling it in from the pixels
around it, so the picture under it stays. New lines use FF7's dialog font
(`fs7.font`) at its native size: white with the font's own drop shadow, the
way the game prints text.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import font as ff7font
from . import text

FPS = 15                     # = movie.FPS
VERSION = 1                  # bump when drawing or erasing changes (invalidates encode caches)
KEYS = {"blank", "band", "baseline", "scale", "reveal", "fade", "colour", "erase", "line"}
LINE_KEYS = {"frames", "text"}
BLANKS = ("none", "band", "text")
COLOURS = [c.strip("{}").lower() for c in ff7font.COLOURS]     # gray blue red purple green cyan yellow white
CAP = 8                      # rows from a glyph cell's top to the foot of its capitals
LINE_PITCH = 16              # rows between two lines (FF7's dialog windows)
BAND_LETTERING = 80          # blank = "band": anything brighter in the band is lettering
TOPHAT = 40                  # blank = "text": thin strokes this much brighter than their surroundings
MARGIN = 3                   # rows above and below the band that tell lettering from picture
GAP = 16                     # columns between words of one line (wider: picture, not lettering)


class SubtitleError(ValueError):
    pass


@dataclass
class Line:
    first: int               # frames, inclusive
    last: int
    text: str


@dataclass
class Subtitles:
    lines: list[Line] = field(default_factory=list)
    blank: str = "none"                       # none | band | text
    band: tuple[int, int] | None = None       # rows, inclusive
    baseline: int | None = None               # row the capitals stand on
    scale: tuple[int, int] | None = None      # glyph pixel size; None = (width // 320, 1)
    reveal: float = 0.0                       # characters per second; 0 = whole line at once
    fade: int = 0                             # frames the line fades out over at its end
    colour: str = "white"
    erase: list[tuple[int, int]] = field(default_factory=list)

    def key(self) -> str:
        return json.dumps({"v": VERSION, **asdict(self)}, sort_keys=True)

    def erase_ranges(self) -> list[tuple[int, int]]:
        """blank = "text": the frame ranges whose lettering goes, i.e. every
        line's frames and the extra `erase` ranges, overlaps merged."""
        spans = sorted([(ln.first, ln.last) for ln in self.lines] + list(self.erase))
        out: list[list[int]] = []
        for a, b in spans:
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return [(a, b) for a, b in out]


def _pair(value) -> tuple | None:
    if not isinstance(value, list) or len(value) != 2:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return None
    return value[0], value[1]


def parse(data, where: str, problems: list[str]) -> Subtitles | None:
    """The `[subtitles]` table of a mod/movies spec, or None (with problems)."""
    if not isinstance(data, dict):
        problems.append(f"{where}: subtitles must be a table ([subtitles])")
        return None
    bad = len(problems)
    unknown = set(data) - KEYS
    if unknown:
        problems.append(f"{where} subtitles: unknown keys {', '.join(sorted(unknown))}")
    subs = Subtitles(blank=str(data.get("blank", "none")), colour=str(data.get("colour", "white")).lower())
    if subs.blank not in BLANKS:
        problems.append(f"{where} subtitles: blank must be one of {', '.join(BLANKS)}")
    if subs.colour not in COLOURS:
        problems.append(f"{where} subtitles: colour must be one of {', '.join(COLOURS)}")
    if "band" in data:
        subs.band = _pair(data["band"])
        if subs.band is None or not 0 <= subs.band[0] <= subs.band[1]:
            problems.append(f"{where} subtitles: band must be [first row, last row]")
    elif subs.blank != "none":
        problems.append(f"{where} subtitles: blank = \"{subs.blank}\" needs band = [first row, last row]")
    if "baseline" in data:
        if not isinstance(data["baseline"], int) or data["baseline"] < CAP:
            problems.append(f"{where} subtitles: baseline must be a row number (>= {CAP})")
        else:
            subs.baseline = data["baseline"]
    if "scale" in data:
        subs.scale = _pair(data["scale"])
        if subs.scale is None or min(subs.scale) < 1:
            problems.append(f"{where} subtitles: scale must be [x, y], whole numbers >= 1")
    try:
        subs.reveal = float(data.get("reveal", 0))
        subs.fade = data.get("fade", 0)
        if subs.reveal < 0 or not isinstance(subs.fade, int) or subs.fade < 0:
            raise ValueError
    except (TypeError, ValueError):
        problems.append(f"{where} subtitles: reveal (characters a second) and fade (frames) must be >= 0")
    erase = data.get("erase", [])
    if not isinstance(erase, list):
        erase = [erase]
    for r in erase:
        pair = _pair(r)
        if pair is None or not 0 <= pair[0] <= pair[1]:
            problems.append(f"{where} subtitles: erase must be a list of [first, last] frame ranges")
        else:
            subs.erase.append(pair)
    lines = data.get("line", [])
    if not isinstance(lines, list):
        problems.append(f"{where} subtitles: line must be a list of tables ([[subtitles.line]])")
        lines = []
    tok = "" if subs.colour == "white" else "{" + subs.colour.upper() + "}"
    for i, raw in enumerate(lines, 1):
        at = f"{where} subtitle line {i}"
        if not isinstance(raw, dict):
            problems.append(f"{at}: not a table")
            continue
        unknown = set(raw) - LINE_KEYS
        if unknown:
            problems.append(f"{at}: unknown keys {', '.join(sorted(unknown))}")
        frames = _pair(raw.get("frames"))
        if frames is None or not 0 <= frames[0] <= frames[1]:
            problems.append(f"{at}: frames must be [first, last] (inclusive; frame = seconds x 15)")
            continue
        words = raw.get("text")
        if not isinstance(words, str) or not words.strip():
            problems.append(f"{at}: needs text")
            continue
        if "{NEW}" in words:
            problems.append(f"{at}: one page only (no {{NEW}}); use \\n for a second line")
            continue
        try:
            text.encode(tok + words, terminate=False)
        except text.EncodeError as e:
            problems.append(f"{at}: {e}")
            continue
        subs.lines.append(Line(frames[0], frames[1], words))
    subs.lines.sort(key=lambda ln: ln.first)
    for a, b in zip(subs.lines, subs.lines[1:]):
        if b.first <= a.last:
            problems.append(f"{where} subtitles: lines f{a.first}-{a.last} and f{b.first}-{b.last} overlap")
    if subs.lines and subs.baseline is None:
        problems.append(f"{where} subtitles: lines need baseline = <row the capitals stand on>")
    if not subs.lines and subs.blank == "none":
        problems.append(f"{where} subtitles: no lines and blank = \"none\" changes nothing")
    return subs if len(problems) == bad else None


# ---- image helpers -------------------------------------------------------------

def _filter(a: np.ndarray, kh: int, kw: int, op) -> np.ndarray:
    pad = np.pad(a, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="edge")
    return op(sliding_window_view(pad, (kh, kw)), axis=(2, 3))


def grey_open(a: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Morphological opening: what is left after removing bright features
    thinner than the window (letter strokes)."""
    return _filter(_filter(a, kh, kw, np.min), kh, kw, np.max)


def dilate(mask: np.ndarray, ry: int, rx: int) -> np.ndarray:
    return _filter(mask, 2 * ry + 1, 2 * rx + 1, np.max) if ry or rx else mask


def components(mask: np.ndarray) -> np.ndarray:
    """8-connected component labels (0 = background), by propagating the
    smallest label through each component."""
    h, w = mask.shape
    big = h * w + 1
    lab = np.where(mask, np.arange(1, h * w + 1).reshape(h, w), 0)
    for _ in range(h * w):
        pad = np.pad(np.where(mask, lab, big), 1, constant_values=big)
        low = np.min(sliding_window_view(pad, (3, 3)), axis=(2, 3))
        new = np.where(mask, low, 0)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h - max(dy, 0),
                                                                  max(-dx, 0):w - max(dx, 0)]
    return out


def inpaint(rgb: np.ndarray, mask: np.ndarray, smooth: int = 6) -> np.ndarray:
    """Fill the masked pixels from their surroundings: grow inward from the
    edge of the mask (average of the known neighbours), then smooth."""
    if not mask.any():
        return rgb
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    y0, y1 = max(0, ys.min() - 2), min(h, ys.max() + 3)
    x0, x1 = max(0, xs.min() - 2), min(w, xs.max() + 3)
    img = rgb[y0:y1, x0:x1].astype(np.float32)
    hole = mask[y0:y1, x0:x1]
    known = ~hole
    steps = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while not known.all():
        acc = np.zeros_like(img)
        cnt = np.zeros(hole.shape, np.float32)
        for dy, dx in steps:
            k = _shift(known, dy, dx)
            acc += _shift(img, dy, dx) * k[..., None]
            cnt += k
        grow = ~known & (cnt > 0)
        if not grow.any():
            break
        img[grow] = acc[grow] / cnt[grow][:, None]
        known |= grow
    for _ in range(smooth):
        avg = (_shift(img, 1, 0) + _shift(img, -1, 0) + _shift(img, 0, 1) + _shift(img, 0, -1)) / 4
        inner = hole.copy()
        inner[0, :] = inner[-1, :] = inner[:, 0] = inner[:, -1] = False     # _shift pads with zeros
        img[inner] = avg[inner]
    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(np.round(img), 0, 255).astype(rgb.dtype)
    return out


# ---- drawing ---------------------------------------------------------------------

_BASE_FONT: list = []


def base_font():
    """FF7's dialog font from base disc 1 (INIT/WINDOW.BIN)."""
    if not _BASE_FONT:
        from . import config
        from .disc import Disc
        path = config.base_bin(1)
        if not config.readable(path):
            raise SubtitleError("subtitles need FF7's font from base disc 1, which is not readable")
        d = Disc.open(path)
        try:
            _BASE_FONT.append(ff7font.Font.from_disc(d))
        finally:
            d.close()
    return _BASE_FONT[0]


@dataclass
class _Glyph:
    y: int
    x: int
    rgb: np.ndarray          # float (h, w, 3)
    alpha: np.ndarray        # float (h, w)


class Lettering:
    """Erases old lettering and draws `subs` on a movie's frames."""

    def __init__(self, subs: Subtitles, fnt, width: int, height: int, names: dict[str, str] | None = None):
        self.subs = subs
        self.width, self.height = width, height
        self.sx, self.sy = subs.scale or (max(1, width // 320), 1)
        self.problems: list[str] = []
        self.glyphs = [self._layout(ln, fnt, names) for ln in subs.lines]

    def _layout(self, line: Line, fnt, names) -> list[_Glyph]:
        tok = "" if self.subs.colour == "white" else "{" + self.subs.colour.upper() + "}"
        rows = ff7font.layout(tok + line.text, names)[0]
        out: list[_Glyph] = []
        for n, row in enumerate(rows):
            x, placed = 0, []
            for ch, colour in row:
                try:
                    b = text.encode(ch, terminate=False)[0]
                except text.EncodeError:
                    b = 0
                placed.append((x + fnt.pad(b), np.asarray(fnt.glyph(b, colour), np.float32)))
                x += fnt.advance(b)
            if x * self.sx > self.width:
                self.problems.append(f"line f{line.first}-{line.last} is {x * self.sx} px wide, "
                                     f"the movie {self.width}: shorten it or split it with \\n")
            left = (self.width // self.sx - x) // 2 * self.sx
            top = self.subs.baseline - CAP * self.sy - (len(rows) - 1 - n) * LINE_PITCH * self.sy
            if top < 0:
                self.problems.append(f"line f{line.first}-{line.last}: too many lines above row {self.subs.baseline}")
            for gx, cell in placed:
                cell = np.repeat(np.repeat(cell, self.sy, axis=0), self.sx, axis=1)
                out.append(_Glyph(top, left + gx * self.sx, cell[..., :3], cell[..., 3] / 255.0))
        return out

    def check(self, frames: int) -> list[str]:
        """Problems drawing these subtitles on a movie of `frames` frames."""
        out = list(self.problems)
        last = max([ln.last for ln in self.subs.lines] + [b for _, b in self.subs.erase] + [-1])
        if last >= frames:
            out.append(f"subtitles run to frame {last}, the movie has {frames} (0-{frames - 1})")
        if self.subs.baseline is not None and not CAP <= self.subs.baseline < self.height:
            out.append(f"baseline {self.subs.baseline} is outside the picture (0-{self.height - 1})")
        if self.subs.band and self.subs.band[1] >= self.height:
            out.append(f"band {list(self.subs.band)} is outside the picture (0-{self.height - 1})")
        return out

    def active(self, index: int) -> int | None:
        for n, ln in enumerate(self.subs.lines):
            if ln.first <= index <= ln.last:
                return n
        return None

    def draw(self, rgb: np.ndarray, index: int) -> np.ndarray:
        n = self.active(index)
        if n is None:
            return rgb
        line, glyphs = self.subs.lines[n], self.glyphs[n]
        count = len(glyphs)
        if self.subs.reveal:
            count = min(count, 1 + int((index - line.first) * self.subs.reveal / FPS))
        left = line.last - index
        level = 1.0 if left >= self.subs.fade else (left + 1) / (self.subs.fade + 1)
        out = rgb.astype(np.float32)
        for g in glyphs[:count]:
            h = min(g.alpha.shape[0], self.height - g.y)
            w = min(g.alpha.shape[1], self.width - g.x)
            if h <= 0 or w <= 0:
                continue
            a = (g.alpha[:h, :w] * level)[..., None]
            region = out[g.y:g.y + h, g.x:g.x + w]
            out[g.y:g.y + h, g.x:g.x + w] = region * (1 - a) + g.rgb[:h, :w] * a
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    # -- erasing --------------------------------------------------------------

    def lettered(self, rgb: np.ndarray) -> bool:
        y0, y1 = self.subs.band
        return bool(rgb[y0:y1 + 1].max() > BAND_LETTERING)

    def paint_band(self, rgb: np.ndarray) -> np.ndarray:
        y0, y1 = self.subs.band
        out = rgb.copy()
        out[y0:y1 + 1] = 0
        return out

    def lettering_mask(self, frames: list[np.ndarray]) -> np.ndarray:
        """Where the old lettering is over a run of frames that show one
        (typed-on, faded) line: thin bright strokes that stay inside the band
        (picture edges that cross it are not lettering), present in a good
        share of the frames (lettering holds still), in the main cluster of
        columns. Grown by a pixel for the anti-aliased edges."""
        y0, y1 = self.subs.band
        wy0, wy1 = max(0, y0 - MARGIN), min(self.height, y1 + 1 + MARGIN)
        inside = np.zeros(wy1 - wy0, bool)
        inside[y0 - wy0:y1 + 1 - wy0] = True
        acc = np.zeros((wy1 - wy0, self.width), np.int32)
        for rgb in frames:
            lum = rgb[wy0:wy1].max(axis=2).astype(np.int16)
            strokes = (lum - grey_open(lum, 5, 4 * self.sx + 1) > TOPHAT) & (lum > BAND_LETTERING)
            lab = components(strokes)
            crossing = np.unique(lab[~inside])
            acc += strokes & ~np.isin(lab, crossing[crossing > 0])
        still = acc >= max(2, len(frames) // 5)
        cols = still.any(axis=0)
        runs: list[list[int]] = []
        for x in np.nonzero(cols)[0]:
            if runs and x - runs[-1][1] <= GAP * self.sx:
                runs[-1][1] = x
            else:
                runs.append([x, x])
        mask = np.zeros((self.height, self.width), bool)
        if runs:
            a, b = max(runs, key=lambda r: still[:, r[0]:r[1] + 1].sum())
            keep = np.zeros_like(still)
            keep[:, a:b + 1] = still[:, a:b + 1]
            mask[wy0:wy1] = dilate(keep, 1, self.sx)
        return mask

    # -- the whole movie --------------------------------------------------------

    def _finish(self, index: int, rgb: np.ndarray, touched: bool, keep_unchanged: bool) -> np.ndarray | None:
        if self.subs.blank == "band" and (touched or not keep_unchanged or self.lettered(rgb)
                                          or self.active(index) is not None):
            rgb, touched = self.paint_band(rgb), True
        if self.active(index) is not None:
            rgb, touched = self.draw(rgb, index), True
        return None if keep_unchanged and not touched else rgb

    def apply(self, pictures: Iterable[np.ndarray], keep_unchanged: bool = False) -> Iterator[np.ndarray | None]:
        """Each frame erased and lettered. With `keep_unchanged` (the original
        footage), frames that need nothing come out as None, so the encoder
        keeps their original bits."""
        ranges = self.subs.erase_ranges() if self.subs.blank == "text" else []
        held: list[np.ndarray] = []
        start = 0

        def flush():
            mask = self.lettering_mask(held)
            for k, img in enumerate(held):
                yield self._finish(start + k, inpaint(img, mask), True, keep_unchanged)
            held.clear()

        for i, rgb in enumerate(pictures):
            while ranges and ranges[0][1] < i:
                ranges.pop(0)
            if ranges and ranges[0][0] <= i:
                if not held:
                    start = i
                held.append(rgb)
                if i == ranges[0][1]:
                    yield from flush()
                continue
            yield self._finish(i, rgb, False, keep_unchanged)
        if held:
            yield from flush()

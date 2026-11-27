"""Vandelay Industries marks for small background edits (T122, docs/ART.md §7).

Flat pixel art after the picked concept CA-04-vandelay-r01-01 (agent pick,
not reviewed): a heavy navy V whose notch holds a gold muffin cup, with the
gold muffin top above it, and the blocky VANDELAY / INDUSTRIES wordmark.
Everything here is drawn from shapes and pixel fonts, never from FF7's art,
so the decals carry only our own pixels.

    uv run python -I mod/graphics/source/vandelay/vandelay.py   # masters + every map's decal

writes `master-mark.png` / `master-sizes.png` here and the decal PNGs that
mod/backgrounds/<MAP>/edits.toml place (see decals.py next to this file).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

NAVY = (20, 60, 128)
GOLD = (232, 168, 24)
CREAM = (240, 228, 196)
WHITE = (248, 248, 248)
BLACK = (16, 16, 24)

# label values in a mark/label map
CLEAR, INK, ACCENT, PAPER = 0, 1, 2, 3


# -- the mark ----------------------------------------------------------------------------------
def mark_labels(n: int = 400, dome: bool = True) -> np.ndarray:
    """The mark as labels (INK = the V, ACCENT = the muffin, CLEAR around) in an n x n square.
    Proportions from CA-04-vandelay-r01-01: the V fills the lower 70%, the muffin top
    rises above its arms, the cup's pleats sit in the notch."""
    s = n / 100.0
    im = Image.new("L", (n, n), CLEAR)
    d = ImageDraw.Draw(im)
    P = lambda pts: [(x * s, y * s) for x, y in pts]
    # the V: flat-topped arms, a sharp point
    d.polygon(P([(1, 41), (33, 41), (50, 74), (67, 41), (99, 41), (61, 99), (39, 99)]), fill=INK)
    if dome:
        # the muffin top: three low bumps over a flat band, a gap above the V's arms
        for cx, cy, r in ((30, 27, 12), (50, 22, 14), (70, 27, 12)):
            d.ellipse(P([(cx - r, cy - r), (cx + r, cy + r)]), fill=ACCENT)
        d.rectangle(P([(18, 27), (82, 36)]), fill=ACCENT)
        d.rectangle(P([(0, 36), (100, 41)]), fill=CLEAR)
    # the cup filling the notch, joined to the muffin top; INK pleats
    d.polygon(P([(31, 36), (69, 36), (67, 41), (50, 74), (33, 41)]), fill=ACCENT)
    for x in (42, 50, 58):
        d.line(P([(x, 43), (50 + (x - 50) * 0.4, 64)]), fill=INK, width=max(1, int(2.4 * s)))
    return np.asarray(im)


def downsample(labels: np.ndarray, w: int, h: int, keep: tuple[int, ...] = (ACCENT,)) -> np.ndarray:
    """Majority vote per output pixel (flat colours, no in-betweens). Labels in `keep`
    win a pixel when they cover at least a third of it, so thin details survive."""
    H, W = labels.shape
    out = np.zeros((h, w), np.uint8)
    ys = np.linspace(0, H, h + 1).astype(int)
    xs = np.linspace(0, W, w + 1).astype(int)
    for j in range(h):
        for i in range(w):
            cell = labels[ys[j]:ys[j + 1], xs[i]:xs[i + 1]].ravel()
            counts = np.bincount(cell, minlength=4)
            best = int(counts.argmax())
            for k in keep:
                if counts[k] * 3 >= cell.size and best != k and counts[k] > 0:
                    best = k if best == CLEAR or counts[k] * 2 >= counts[best] else best
            out[j, i] = best
    return out


def warp(labels: np.ndarray, quad: list[tuple[float, float]], w: int, h: int, ss: int = 8) -> np.ndarray:
    """Labels mapped onto a quad (top-left, top-right, bottom-right, bottom-left, in output
    pixels of a w x h canvas), supersampled ss x ss and voted down."""
    H, W = labels.shape
    big = np.zeros((h * ss, w * ss), np.uint8)
    q = np.array(quad, float) * ss
    # inverse bilinear by sampling: for every big pixel find (u, v) by Newton on the bilinear map
    ys, xs = np.mgrid[0:h * ss, 0:w * ss].astype(float) + 0.5
    u = np.full(xs.shape, 0.5)
    v = np.full(xs.shape, 0.5)
    p0, p1, p2, p3 = q
    for _ in range(12):
        px = (1 - u) * (1 - v) * p0[0] + u * (1 - v) * p1[0] + u * v * p2[0] + (1 - u) * v * p3[0]
        py = (1 - u) * (1 - v) * p0[1] + u * (1 - v) * p1[1] + u * v * p2[1] + (1 - u) * v * p3[1]
        dxu = (1 - v) * (p1[0] - p0[0]) + v * (p2[0] - p3[0])
        dyu = (1 - v) * (p1[1] - p0[1]) + v * (p2[1] - p3[1])
        dxv = (1 - u) * (p3[0] - p0[0]) + u * (p2[0] - p1[0])
        dyv = (1 - u) * (p3[1] - p0[1]) + u * (p2[1] - p1[1])
        det = dxu * dyv - dxv * dyu
        det[np.abs(det) < 1e-9] = 1e-9
        ex, ey = xs - px, ys - py
        u += (ex * dyv - ey * dxv) / det
        v += (ey * dxu - ex * dyu) / det
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    li = np.clip((v * H).astype(int), 0, H - 1)
    lj = np.clip((u * W).astype(int), 0, W - 1)
    big[inside] = labels[li[inside], lj[inside]]
    big[~inside] = 255
    out = np.zeros((h, w), np.uint8)
    for j in range(h):
        for i in range(w):
            cell = big[j * ss:(j + 1) * ss, i * ss:(i + 1) * ss].ravel()
            cell = cell[cell != 255]
            if cell.size * 2 < ss * ss:
                out[j, i] = 255             # mostly outside the quad: untouched
                continue
            counts = np.bincount(cell, minlength=4)
            out[j, i] = int(counts.argmax())
    return out


# -- pixel fonts -------------------------------------------------------------------------------
FONT5x7 = {   # blocky caps, 5 wide x 7 high, doubled stems where it still reads
    "A": ["01110", "11011", "11011", "11111", "11011", "11011", "11011"],
    "D": ["11110", "11011", "11011", "11011", "11011", "11011", "11110"],
    "E": ["11111", "11000", "11000", "11110", "11000", "11000", "11111"],
    "I": ["11", "11", "11", "11", "11", "11", "11"],
    "K": ["11011", "11011", "11110", "11100", "11110", "11011", "11011"],
    "L": ["11000", "11000", "11000", "11000", "11000", "11000", "11111"],
    "M": ["10001", "11011", "11111", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "11101", "10111", "10011", "10001", "10001"],
    "O": ["01110", "11011", "11011", "11011", "11011", "11011", "01110"],
    "R": ["11110", "11011", "11011", "11110", "11110", "11011", "11011"],
    "S": ["01111", "11000", "11000", "01110", "00011", "00011", "11110"],
    "T": ["11111", "01110", "01110", "01110", "01110", "01110", "01110"],
    "U": ["11011", "11011", "11011", "11011", "11011", "11011", "01110"],
    "V": ["11011", "11011", "11011", "11011", "11011", "01110", "00100"],
    "Y": ["11011", "11011", "11011", "01110", "00100", "00100", "00100"],
    "'": ["11", "11", "10", "00", "00", "00", "00"],
    " ": ["000", "000", "000", "000", "000", "000", "000"],
}
FONT4x7 = {   # condensed caps for signs with little room
    "V": ["1001", "1001", "1001", "1001", "1001", "0110", "0110"],
    "A": ["0110", "1001", "1001", "1111", "1001", "1001", "1001"],
    "N": ["1001", "1101", "1101", "1011", "1011", "1001", "1001"],
    "D": ["1110", "1001", "1001", "1001", "1001", "1001", "1110"],
    "E": ["1111", "1000", "1000", "1110", "1000", "1000", "1111"],
    "L": ["1000", "1000", "1000", "1000", "1000", "1000", "1111"],
    "Y": ["1001", "1001", "1001", "0110", "0110", "0110", "0110"],
    "M": ["1001", "1111", "1111", "1001", "1001", "1001", "1001"],
    "O": ["0110", "1001", "1001", "1001", "1001", "1001", "0110"],
    "K": ["1001", "1010", "1100", "1100", "1010", "1001", "1001"],
    "S": ["0111", "1000", "1000", "0110", "0001", "0001", "1110"],
    "'": ["1", "1", "0", "0", "0", "0", "0"],
    " ": ["00", "00", "00", "00", "00", "00", "00"],
}
FONT3x5 = {   # small caps for INDUSTRIES, 3 wide x 5 high
    "I": ["1", "1", "1", "1", "1"],
    "N": ["101", "111", "111", "111", "101"],
    "D": ["110", "101", "101", "101", "110"],
    "U": ["101", "101", "101", "101", "111"],
    "S": ["111", "100", "111", "001", "111"],
    "T": ["111", "010", "010", "010", "010"],
    "R": ["110", "101", "110", "101", "101"],
    "E": ["111", "100", "110", "100", "111"],
    "A": ["010", "101", "111", "101", "101"],
    "V": ["101", "101", "101", "101", "010"],
    "L": ["100", "100", "100", "100", "111"],
    "Y": ["101", "101", "010", "010", "010"],
    "M": ["101", "111", "111", "101", "101"],
    "O": ["111", "101", "101", "101", "111"],
    "K": ["101", "110", "100", "110", "101"],
    "'": ["1", "1", "0", "0", "0"],
    " ": ["0", "0", "0", "0", "0"],
}


def text_labels(text: str, font: dict, label: int = INK, gap: int = 1) -> np.ndarray:
    glyphs = [font[c] for c in text]
    h = len(glyphs[0])
    w = sum(len(g[0]) for g in glyphs) + gap * (len(glyphs) - 1)
    out = np.zeros((h, w), np.uint8)
    x = 0
    for g in glyphs:
        for j, row in enumerate(g):
            for i, c in enumerate(row):
                if c == "1":
                    out[j, x + i] = label
        x += len(g[0]) + gap
    return out


def shear(labels: np.ndarray, rise: float, fill: int = 255) -> np.ndarray:
    """Shift each column up by round(x * rise) pixels (text rising to the right for rise > 0),
    whole pixels so the font stays crisp."""
    h, w = labels.shape
    lift = [int(round(x * rise)) for x in range(w)]
    top = max(0, max(lift))
    bottom = max(0, -min(lift))
    out = np.full((h + top + bottom, w), fill, np.uint8)
    for x in range(w):
        y0 = top - lift[x]
        out[y0:y0 + h, x] = labels[:, x]
    return out


def to_rgba(labels: np.ndarray, colours: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Labels -> RGBA; labels not in `colours` (and 255) stay transparent (FF7's pixel)."""
    out = np.zeros(labels.shape + (4,), np.uint8)
    for k, rgb in colours.items():
        m = labels == k
        out[m, :3] = rgb
        out[m, 3] = 255
    return out


def masters(folder) -> None:
    """master-mark.png (512 px) and master-sizes.png (the mark at 12-48 px, the wordmark)."""
    from pathlib import Path
    folder = Path(folder)
    big = mark_labels(512)
    Image.fromarray(to_rgba(big, {INK: NAVY, ACCENT: GOLD}), "RGBA").save(folder / "master-mark.png")
    tiles = []
    for size in (12, 16, 20, 24, 32, 48):
        lab = downsample(mark_labels(400), size, size)
        tiles.append(to_rgba(lab, {INK: NAVY, ACCENT: GOLD, CLEAR: WHITE}))
    word = text_labels("VANDELAY", FONT5x7)
    small = text_labels("INDUSTRIES", FONT3x5, ACCENT)
    W = sum(t.shape[1] for t in tiles) + 4 * len(tiles) + 4
    H = max(t.shape[0] for t in tiles) + 24
    sheet = np.zeros((H, max(W, word.shape[1] + 8), 4), np.uint8)
    sheet[..., :3] = WHITE
    sheet[..., 3] = 255
    x = 4
    for t in tiles:
        sheet[4:4 + t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1] + 4
    y = H - 16
    sheet[y:y + 7, 4:4 + word.shape[1]][word == INK] = (*NAVY, 255)
    sheet[y + 9:y + 14, 4 + (word.shape[1] - small.shape[1]) // 2:4 + (word.shape[1] - small.shape[1]) // 2
          + small.shape[1]][small == ACCENT] = (*GOLD, 255)
    Image.fromarray(sheet, "RGBA").resize((sheet.shape[1] * 6, sheet.shape[0] * 6), Image.NEAREST).save(
        folder / "master-sizes.png")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    masters(here)
    sys.path.insert(0, str(here))              # decals.py sits next to this file (python -I drops it)
    import decals
    decals.main(only=sys.argv[1:] or None)

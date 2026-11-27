"""Air Grievances (Frank 2-2, Cid's Dragon: MOD.BIN): the list of grievances as real paper (T372).

Mikola's review: "the concept is good, but it reads as beige rectangles plus green/red rain". So:

* the dragon's twenty body segments (MOD 0x503C-0x8AAC) are sheets of ruled notepaper: a cream slab with blue
  ruled lines and a red margin line inlaid proud of both faces, so the unrolled list reads as written-on paper at
  battle size, not as flat beige cards;
* Dragon's drain rain (the 128 x 240 sheet at 0x13BC: green and red streaks, three palette rows) becomes falling
  pages: small ruled sheets drawn solid (`opaque`), the same in every row, so no green or red is left.

Run through snap_comedy.py (`frank()`), which installs the look; `pages(path)` writes the sheet's PNG.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import cameo_kit as C
import snap_kit as K

PAPER, RULE, MARGIN = (238, 234, 214), (60, 92, 190), (196, 40, 44)
SHEET = "MOD.BIN/0013bc-128x240-4bpp-pal0.png"


def sheet_soup(lo, hi, lines: int, z: float) -> C.Soup:
    """A sheet of notepaper spanning x lo..hi and y lo..hi at depth z, its ruled lines and margin inlaid."""
    x0, y0 = lo
    x1, y1 = hi
    w, h = x1 - x0, y1 - y0
    t = 3.0
    parts = [C.box((x0, y0, z - t), (x1, y1, z + t), PAPER, lit=(.25, .15))]
    ink = max(4.0, h * 0.035)
    for k in range(lines):
        y = y0 + h * (k + 1) / (lines + 1)
        parts.append(C.box((x0 + w * 0.04, y - ink / 2, z - t - 2), (x1 - w * 0.04, y + ink / 2, z + t + 2), RULE,
                           lit=(.1, .05)))
    if w > 40:
        mx = x0 + w * 0.2
        parts.append(C.box((mx - ink / 2, y0 + h * 0.03, z - t - 3), (mx + ink / 2, y1 - h * 0.03, z + t + 3), MARGIN,
                           lit=(.1, .05)))
    return C.Soup.join(parts)


def receipts(mesh) -> dict:
    """{offset: mesh json}: every dragon segment as ruled notepaper, as many lines as its bytes allow."""
    out = {}
    for at, size, m in K.effect_meshes("MOD"):
        if at >= 0x8AAC:
            continue
        v = np.array(m.vertices)
        lo, hi = v.min(axis=0), v.max(axis=0)
        width = max(30.0, float(hi[0] - lo[0]) * 0.9)
        y0, y1 = float(lo[1]), float(hi[1])
        if y1 - y0 < 12:
            y1 = y0 + 12
        z = float((lo[2] + hi[2]) / 2)
        lines = max(1, min(6, int((y1 - y0) / 55)))
        while True:
            soup = sheet_soup((-width / 2, y0), (width / 2, y1), lines, z)
            try:
                out[at] = mesh("MOD", at, soup, "A sheet of the grievance list: ruled notepaper, red margin")
                break
            except ValueError:
                if lines == 0:
                    raise
                lines -= 1
    return out


def pages(path: Path) -> Path:
    """The drain rain as falling pages (indices: 1 paper, 2 ruled line, 3 margin, 4 edge; 0 not drawn)."""
    from PIL import Image, ImageDraw
    w, h = 128, 240
    im = Image.new("P", (w, h), 0)
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(372)
    # Sparse: the effect tiles this sheet over tall columns, and a dense tile became a wall of paper that
    # hid the foes (seen in the engine). Six pages a tile reads as pages falling, the foes still visible.
    for col in range(3):
        for row in range(2):
            cx = 22 + col * 42 + int(rng.integers(-5, 6))
            cy = 50 + row * 120 + (60 if col % 2 else 0) + int(rng.integers(-8, 9))
            pw, ph = 18, 24
            a = float(rng.uniform(-0.35, 0.35))
            ca, sa = np.cos(a), np.sin(a)

            def at(x, y):
                return (cx + x * ca - y * sa, (cy + x * sa + y * ca) % h)

            corners = [at(-pw / 2, -ph / 2), at(pw / 2, -ph / 2), at(pw / 2, ph / 2), at(-pw / 2, ph / 2)]
            if max(p[1] for p in corners) - min(p[1] for p in corners) > ph * 2:
                continue                                   # wrapped across the tile's edge: skip it
            d.polygon(corners, fill=1, outline=4)
            for k in range(1, 5):
                y = -ph / 2 + ph * k / 5
                d.line([at(-pw / 2 + 2, y), at(pw / 2 - 2, y)], fill=2)
            d.line([at(-pw / 2 + 5, -ph / 2 + 1), at(-pw / 2 + 5, ph / 2 - 1)], fill=3)
    pal = [0, 0, 0, *PAPER, *RULE, *MARGIN, 120, 116, 100] + [0] * (3 * 251)
    im.putpalette(pal)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path

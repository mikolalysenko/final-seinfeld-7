"""The Foundation (Susan 4-1, T408): a giant novelty cheque from The Susan Ross Foundation.

One mesh for an effect-file prop (susan_props on GOSPEL), y down, the origin at the card's middle, its face to -z:
mint-green cheque paper with a dark green border, a gold seal, a heading bar (the foundation's name, as a bar: no
readable text), the payee line, a white amount box with a big dollar sign, and a signature scrawl. The features stand
proud of the paper (the PS1 sorts each polygon by its own middle); the back is plain paper (drawn two-sided).
"""
from __future__ import annotations

import math

import cameo_kit as C

W, H = 1900.0, 860.0
PAPER, BORDER, INK, GOLD, BOX, CASH = (196, 232, 196), (36, 110, 60), (30, 40, 40), (226, 182, 58), (252, 252, 246), \
    (20, 120, 50)


def rect(col, x0, y0, x1, y1, z):
    return C.facets(C.quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)), [col, col], centre=(0, 0, 500),
                    lit=None)


def cheque_soup():
    w, h = W / 2, H / 2
    b = 55
    parts = [rect(PAPER, -w + b, -h + b, w - b, h - b, 0),                      # the paper, in a border of four
             rect(BORDER, -w, -h, w, -h + b, 0), rect(BORDER, -w, h - b, w, h, 0),   # strips (none overlaps it: the
             rect(BORDER, -w, -h + b, -w + b, h - b, 0), rect(BORDER, w - b, -h + b, w, h - b, 0),   # PS1 sorts
             rect(PAPER, -w, -h, w, h, 16)]                                      # by middles); the back: paper
    z = -22
    parts.append(rect(GOLD, -w + 110, -h + 110, -w + 290, -h + 290, z))       # the seal
    parts.append(rect(INK, -w + 340, -h + 150, w - 500, -h + 230, z))         # the foundation's name
    parts.append(rect(INK, -w + 340, -h + 270, w - 760, -h + 300, z))
    parts.append(rect(INK, -w + 140, 10, w - 140, 34, z))                     # PAY TO THE ORDER OF ____
    bx0, by0, bx1, by1 = w - 470, -h + 110, w - 110, -h + 330                 # the amount box
    parts.append(rect(BOX, bx0, by0, bx1, by1, z))
    cx, cy, s = (bx0 + bx1) / 2, (by0 + by1) / 2, 72                          # the dollar sign: an S and a bar
    zz = z - 12
    for x0, y0, x1, y1 in ((-1, -1.3, 1, -0.95), (-1, -1.3, -0.62, 0.1), (-1, -0.17, 1, 0.17),
                           (0.62, -0.1, 1, 1.3), (-1, 0.95, 1, 1.3), (-0.15, -1.75, 0.15, 1.75)):
        parts.append(rect(CASH, cx + s * x0, cy + s * y0 * 0.75, cx + s * x1, cy + s * y1 * 0.75, zz))
    # the signature: a looping scrawl over its line, bottom right
    parts.append(rect(INK, 120, h - 150, w - 140, h - 130, z))
    pts = [(180 + 70 * k, h - 190 - 60 * math.sin(k * 1.9) - (40 if k % 3 == 0 else 0)) for k in range(10)]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        n = math.hypot(dx, dy) or 1
        ox, oy = -dy / n * 11, dx / n * 11
        parts.append(C.facets(C.quad((x0 - ox, y0 - oy, z), (x1 - ox, y1 - oy, z), (x1 + ox, y1 + oy, z),
                                     (x0 + ox, y0 + oy, z)), [INK, INK], centre=(0, 0, 500), lit=None))
    return C.Soup.join(parts)


def cheque_bytes() -> bytes:
    import snap_kit as K
    return bytes.fromhex(K.mesh_json(cheque_soup())["hex"])


if __name__ == "__main__":
    print(len(cheque_bytes()))

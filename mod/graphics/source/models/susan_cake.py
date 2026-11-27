"""Wedding Cake (Susan 3-2, Pulse of Life: BEAT.BIN): a real tiered wedding cake (T372).

Mikola's review: "flat beige blocks". BEAT's mesh at 0xB010 is a flat camera-facing card (FF7's beam of light,
x +-1,630, up to 14,750 high, 1,028 bytes), so the cake is drawn as a card: three white tiers, each with a
pink frosting band at its top and rose rosettes on its face, a silver cake board, and a bride and
groom topper. It stands beside Susan (offset sideways) instead of swallowing her.
"""
from __future__ import annotations

import snap_kit as K

WHITE, PINK, ROSE = (250, 248, 240), (236, 112, 158), (200, 54, 104)
BOARD, SUIT, SKIN, VEIL = (170, 176, 184), (28, 28, 34), (236, 196, 166), (255, 255, 255)


def shapes(dx: float = 0.0, s: float = 1.0) -> list:
    out = []

    def r(col, x0, y0, x1, y1):
        out.append(K.rect(col, dx + x0 * s, y0 * s, dx + x1 * s, y1 * s))

    def diamond(col, x, y, w):
        out.append((col, [(dx + (x - w) * s, y * s), (dx + x * s, (y - w) * s), (dx + (x + w) * s, y * s),
                          (dx + x * s, (y + w) * s)]))

    r(BOARD, -660, -50, 660, 0)
    # 1,028 bytes hold about eighteen shapes: tiers, frosting bands, five rosettes, the topper
    for (w, y0, y1, roses) in ((560, 0, 520, 3), (400, 540, 960, 2), (250, 980, 1320, 0)):
        r(WHITE, -w, y0, w, y1)
        r(PINK, -w - 25, y1 - 30, w + 25, y1 + 30)
        for k in range(roses):
            diamond(ROSE, -w * 0.6 + 1.2 * w * k / max(1, roses - 1), (y0 + y1) / 2, 46)
    # the topper: groom and bride
    r(SUIT, -100, 1350, -20, 1530)
    r(SKIN, -88, 1530, -32, 1600)
    r(VEIL, 20, 1350, 100, 1600)
    return out


def card(like, dx: float = -900.0, s: float = 1.0) -> dict:
    return K.card_mesh(shapes(dx, s), like)

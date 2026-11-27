"""Field background data (FIELD/*.MIM, LZSS-compressed).

A MIM is a list of VRAM uploads: u32 block length (12 + 2*w*h), u16 x, y,
w, h (VRAM 16-bit units), then w*h u16 words. The block at y >= 480 is the
CLUT strip (one 256-colour palette per row); the others are texture pages.

`vram_view` renders the texture pages as 8bpp with CLUT row 0. It is a
reference picture of the raw tiles, not the composed background (that needs
the tile map in DAT section 3, see ROADMAP M3).
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def blocks(raw: bytes) -> list[tuple[int, int, int, int, bytes]]:
    out = []
    o = 0
    while o + 12 <= len(raw):
        length = int.from_bytes(raw[o:o + 4], "little")
        x, y, w, h = (int.from_bytes(raw[o + 4 + 2 * i:o + 6 + 2 * i], "little") for i in range(4))
        if length != 12 + 2 * w * h or o + length > len(raw):
            break
        out.append((x, y, w, h, raw[o + 12:o + length]))
        o += length
    return out


def _rgb(words: np.ndarray) -> np.ndarray:
    r = (words & 0x1F) << 3
    g = ((words >> 5) & 0x1F) << 3
    b = ((words >> 10) & 0x1F) << 3
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def vram_view(raw: bytes) -> tuple[Image.Image | None, Image.Image | None]:
    vram = np.zeros((512, 1024), dtype=np.uint16)
    textures = []
    clut = None
    for x, y, w, h, data in blocks(raw):
        words = np.frombuffer(data, dtype="<u2").reshape(h, w)
        vram[y:y + h, x:x + w] = words
        if y >= 480:
            clut = words
        else:
            textures.append((x, y, w, h))
    pal_img = None
    if clut is not None:
        pal_img = Image.fromarray(_rgb(clut[:, :256])).resize((256 * 4, clut.shape[0] * 8), Image.NEAREST)
    if not textures:
        return None, pal_img
    x0 = min(t[0] for t in textures)
    x1 = max(t[0] + t[2] for t in textures)
    y1 = max(t[1] + t[3] for t in textures)
    region = vram[0:y1, x0:x1]
    idx = np.empty((region.shape[0], region.shape[1] * 2), dtype=np.uint8)
    idx[:, 0::2] = region & 0xFF
    idx[:, 1::2] = region >> 8
    palette = _rgb(clut[0, :256]) if clut is not None else np.stack([np.arange(256)] * 3, -1).astype(np.uint8)
    return Image.fromarray(palette[idx]), pal_img

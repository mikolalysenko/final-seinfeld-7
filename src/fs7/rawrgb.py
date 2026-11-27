"""The title logo format inside BATTLE/TITLE.BIN (gzip).

    "RAW RGB "  u16 BE width, u16 BE height, width*height u16 BE pixels
    pixel = r5 | g5 << 5 | b5 << 10 (STP bit unused)

FF7's logo is 320x224 on a white background. 0x0000 (pure black) is the
PlayStation's transparent texel; on import, transparent PNG pixels become
0x0000 and opaque black is nudged to 0x0421 so it stays visible.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

MAGIC = b"RAW RGB "


def decode(blob: bytes) -> Image.Image:
    if blob[:8] != MAGIC:
        raise ValueError("not a RAW RGB image")
    w, h = int.from_bytes(blob[8:10], "big"), int.from_bytes(blob[10:12], "big")
    px = np.frombuffer(blob[12:12 + 2 * w * h], dtype=">u2").reshape(h, w).astype(np.uint32)
    rgb = np.stack([(px & 31) << 3, ((px >> 5) & 31) << 3, ((px >> 10) & 31) << 3], -1)
    rgb |= rgb >> 5
    alpha = np.where(px == 0, 0, 255)[..., None]
    return Image.fromarray(np.concatenate([rgb, alpha], -1).astype(np.uint8), "RGBA")


def encode(img: Image.Image, size: tuple[int, int] | None = None) -> bytes:
    if size and img.size != size:
        raise ValueError(f"image is {img.size}, needs to be {size}")
    rgba = np.asarray(img.convert("RGBA")).astype(np.uint32)
    r, g, b = (rgba[..., i] >> 3 for i in range(3))
    a = rgba[..., 3]
    px = r | (g << 5) | (b << 10)
    px = np.where(px == 0, 0x0421, px)          # opaque black must not become transparent
    px = np.where(a < 128, 0, px)
    w, h = img.size
    return MAGIC + w.to_bytes(2, "big") + h.to_bytes(2, "big") + px.astype(">u2").tobytes()

"""PlayStation TIM images <-> PNG.

TIM: u32 0x10, u32 flags (bits 0-1: 0=4bpp 1=8bpp 2=16bpp 3=24bpp, bit 3: CLUT)
[CLUT block: u32 length, u16 x, y, w, h, w*h u16 colours]
image block: u32 length, u16 x, y, w (in 16-bit units), h, pixels.

Colours are 15-bit BGR plus an STP bit; 0x0000 is transparent on the PS1.
4/8bpp images export as indexed PNGs using CLUT row `palette`; importing an
indexed PNG of the same size writes its indices back (and its palette into
that CLUT row), so art can be drawn directly with the original palette.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

MAGIC = 0x10
BPP = {0: 4, 1: 8, 2: 16, 3: 24}


def _u16(b, o):
    return int.from_bytes(b[o:o + 2], "little")


def _u32(b, o):
    return int.from_bytes(b[o:o + 4], "little")


def to_rgba(c: int) -> tuple[int, int, int, int]:
    r, g, b = c & 0x1F, (c >> 5) & 0x1F, (c >> 10) & 0x1F
    a = 0 if c == 0 else 255
    return (r << 3 | r >> 2, g << 3 | g >> 2, b << 3 | b >> 2, a)


def merge_stp(new: int, old: int) -> int:
    """PNG can't carry the PS1's per-colour STP (semi-transparency) bit: keep
    the original 16-bit value when the colour is unchanged, and the original
    STP flag when an opaque colour is changed."""
    if (new & 0x7FFF) == (old & 0x7FFF) and (new == 0) == (old == 0):
        return old
    if new and old:
        return (new & 0x7FFF) | (old & 0x8000)
    return new


def from_rgba(r: int, g: int, b: int, a: int = 255, stp: int = 0) -> int:
    if a < 128:
        return 0
    c = (r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10) | (stp << 15)
    return c if c else 0x8000  # opaque black needs STP set to stay visible


@dataclass
class Tim:
    blob: bytearray
    bpp: int
    clut_off: int | None   # offset of colour data
    clut_w: int
    clut_h: int
    img_off: int           # offset of pixel data
    width: int             # in pixels
    height: int
    end: int

    @classmethod
    def parse(cls, blob: bytes, offset: int = 0) -> "Tim":
        b = blob
        if _u32(b, offset) != MAGIC:
            raise ValueError("not a TIM")
        flags = _u32(b, offset + 4)
        if flags & ~0xB:
            raise ValueError("unknown TIM flags")
        bpp = BPP[flags & 3]
        o = offset + 8
        clut_off = None
        cw = ch = 0
        if flags & 8:
            length = _u32(b, o)
            cw, ch = _u16(b, o + 8), _u16(b, o + 10)
            if length != 12 + 2 * cw * ch:
                raise ValueError("bad CLUT length")
            clut_off = o + 12
            o += length
        stored = _u32(b, o)
        w16, h = _u16(b, o + 8), _u16(b, o + 10)
        length = 12 + 2 * w16 * h
        # Some of Square's TIMs (e.g. the font in INIT/WINDOW.BIN) store
        # 12 + w*h here, half the real size; accept that and use the real one.
        if w16 == 0 or h == 0 or stored not in (length, 12 + w16 * h) or o + length > len(b):
            raise ValueError("bad image length")
        width = {4: w16 * 4, 8: w16 * 2, 16: w16, 24: (w16 * 2) // 3}[bpp]
        return cls(bytearray(b[offset:o + length]), bpp, None if clut_off is None else clut_off - offset,
                   cw, ch, o + 12 - offset, width, h, o + length)

    def palette(self, row: int = 0) -> list[int]:
        o = self.clut_off + 2 * self.clut_w * row
        return [_u16(self.blob, o + 2 * i) for i in range(self.clut_w)]

    def indices(self) -> list[int]:
        px = self.blob[self.img_off:]
        if self.bpp == 4:
            out = []
            for byte in px[:self.width * self.height // 2]:
                out += (byte & 0xF, byte >> 4)
            return out
        return list(px[:self.width * self.height])

    def to_image(self, palette: int = 0) -> Image.Image:
        if self.bpp in (4, 8):
            pal = [to_rgba(c) for c in self.palette(palette)]
            img = Image.new("P", (self.width, self.height))
            img.putdata(self.indices())
            flat = [v for c in pal for v in c[:3]]
            img.putpalette(flat + [0] * (768 - len(flat)))
            img.info["transparency"] = bytes(c[3] for c in pal)
            return img
        if self.bpp == 16:
            px = self.blob[self.img_off:]
            data = [to_rgba(_u16(px, 2 * i)) for i in range(self.width * self.height)]
            img = Image.new("RGBA", (self.width, self.height))
            img.putdata(data)
            return img
        px = self.blob[self.img_off:]
        img = Image.frombytes("RGB", (self.width, self.height), bytes(px[:self.width * self.height * 3]))
        return img

    def import_image(self, img: Image.Image, palette: int = 0) -> bytes:
        if img.size != (self.width, self.height):
            raise ValueError(f"image is {img.size}, TIM is {(self.width, self.height)}")
        out = bytearray(self.blob)
        if self.bpp in (4, 8):
            ncol = 1 << self.bpp
            if img.mode != "P":
                img = img.convert("RGBA").quantize(colors=ncol, method=Image.Quantize.FASTOCTREE)
            idx = list(img.get_flattened_data())
            if max(idx) >= ncol:
                raise ValueError(f"palette index {max(idx)} exceeds {ncol} colours")
            pal = img.getpalette() or []
            alpha = img.info.get("transparency", b"")
            if isinstance(alpha, int):
                alpha = bytes(0 if i == alpha else 255 for i in range(256))
            o = self.clut_off + 2 * self.clut_w * palette
            for i in range(min(ncol, self.clut_w)):
                r, g, b = (pal[3 * i:3 * i + 3] + [0, 0, 0])[:3]
                a = alpha[i] if i < len(alpha) else 255
                old = _u16(out, o + 2 * i)
                out[o + 2 * i:o + 2 * i + 2] = merge_stp(from_rgba(r, g, b, a), old).to_bytes(2, "little")
            px = self.img_off
            if self.bpp == 4:
                for j in range(0, len(idx), 2):
                    out[px + j // 2] = idx[j] | (idx[j + 1] << 4)
            else:
                out[px:px + len(idx)] = bytes(idx)
            return bytes(out)
        if self.bpp == 16:
            rgba = img.convert("RGBA")
            px = self.img_off
            for i, (r, g, b, a) in enumerate(rgba.get_flattened_data()):
                old = _u16(out, px + 2 * i)
                out[px + 2 * i:px + 2 * i + 2] = merge_stp(from_rgba(r, g, b, a), old).to_bytes(2, "little")
            return bytes(out)
        raise ValueError("24bpp import not supported")


def scan(blob: bytes) -> list[Tim]:
    """Find TIMs embedded anywhere in a blob (aligned to 4 bytes)."""
    found = []
    o = 0
    while True:
        o = blob.find(b"\x10\x00\x00\x00", o)
        if o < 0 or o + 20 > len(blob):
            return found
        if o % 4 == 0:
            try:
                t = Tim.parse(blob, o)
                found.append((o, t))
                o = t.end
                continue
            except (ValueError, KeyError):
                pass
        o += 4

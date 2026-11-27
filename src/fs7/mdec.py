"""PlayStation MDEC video frames: the STR v1/v2 bitstream FF7's movies use.

A frame is an 8-byte header followed by a bitstream::

    u16  MDEC codes / 2, rounded up to a multiple of 32 (the game sizes the
         MDEC buffer from it)
    u16  0x3800
    u16  quantisation scale (1..63, higher = coarser)
    u16  version (FF7 writes 1; v1 and v2 are the same format)

The bitstream is read as little-endian 16-bit words, most significant bit
first. The picture is cut into 16×16 macroblocks stored column by column
(top to bottom, then left to right); each macroblock is six 8×8 blocks in the
order Cr, Cb, Y top-left, Y top-right, Y bottom-left, Y bottom-right (4:2:0).
A block is a 10-bit signed DC value, then AC coefficients in zigzag order as
MPEG-1 run/level codes (table B.14, with a sign bit), an escape of `000001`
+ 6-bit run + 10-bit signed level, and `10` for end of block. After the last
block comes `0111111111` (end of frame), then zero padding to a 32-bit word.

Dequantisation follows the MDEC: DC × 2, AC × matrix × scale / 8, then a
JPEG-style 8×8 IDCT; Y gets +128 and colour is converted with the MDEC's
YCbCr coefficients. The encoder is the exact inverse, and `encode_to_fit`
picks the finest scale whose output fits a byte budget (FF7 gives each
frame a fixed number of sectors).
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC = 0x3800
HEADER = 8

# zigzag position -> natural (row-major) index
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
])

# The PlayStation's default intra matrix (MPEG-1's, with 2 for DC), row-major.
QUANT = np.array([
    2, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
], dtype=np.float64)
QUANT_ZZ = QUANT[ZIGZAG]

# MPEG-1 table B.14 without the sign bit: (code, run, level).
VLC = [
    ("11", 0, 1), ("011", 1, 1), ("0100", 0, 2), ("0101", 2, 1),
    ("00101", 0, 3), ("00111", 3, 1), ("00110", 4, 1),
    ("000110", 1, 2), ("000111", 5, 1), ("000101", 6, 1), ("000100", 7, 1),
    ("0000110", 0, 4), ("0000100", 2, 2), ("0000111", 8, 1), ("0000101", 9, 1),
    ("00100110", 0, 5), ("00100001", 0, 6), ("00100101", 1, 3), ("00100100", 3, 2),
    ("00100111", 10, 1), ("00100011", 11, 1), ("00100010", 12, 1), ("00100000", 13, 1),
    ("0000001010", 0, 7), ("0000001100", 1, 4), ("0000001011", 2, 3), ("0000001111", 4, 2),
    ("0000001001", 5, 2), ("0000001110", 14, 1), ("0000001101", 15, 1), ("0000001000", 16, 1),
    ("000000011101", 0, 8), ("000000011000", 0, 9), ("000000010011", 0, 10), ("000000010000", 0, 11),
    ("000000011011", 1, 5), ("000000010100", 2, 4), ("000000011100", 3, 3), ("000000010010", 4, 3),
    ("000000011110", 6, 2), ("000000010101", 7, 2), ("000000010001", 8, 2), ("000000011111", 17, 1),
    ("000000011010", 18, 1), ("000000011001", 19, 1), ("000000010111", 20, 1), ("000000010110", 21, 1),
    ("0000000011010", 0, 12), ("0000000011001", 0, 13), ("0000000011000", 0, 14), ("0000000010111", 0, 15),
    ("0000000010110", 1, 6), ("0000000010101", 1, 7), ("0000000010100", 2, 5), ("0000000010011", 3, 4),
    ("0000000010010", 5, 3), ("0000000010001", 9, 2), ("0000000010000", 10, 2), ("0000000011111", 22, 1),
    ("0000000011110", 23, 1), ("0000000011101", 24, 1), ("0000000011100", 25, 1), ("0000000011011", 26, 1),
    ("00000000011111", 0, 16), ("00000000011110", 0, 17), ("00000000011101", 0, 18), ("00000000011100", 0, 19),
    ("00000000011011", 0, 20), ("00000000011010", 0, 21), ("00000000011001", 0, 22), ("00000000011000", 0, 23),
    ("00000000010111", 0, 24), ("00000000010110", 0, 25), ("00000000010101", 0, 26), ("00000000010100", 0, 27),
    ("00000000010011", 0, 28), ("00000000010010", 0, 29), ("00000000010001", 0, 30), ("00000000010000", 0, 31),
    ("000000000011000", 0, 32), ("000000000010111", 0, 33), ("000000000010110", 0, 34), ("000000000010101", 0, 35),
    ("000000000010100", 0, 36), ("000000000010011", 0, 37), ("000000000010010", 0, 38), ("000000000010001", 0, 39),
    ("000000000010000", 0, 40), ("000000000011111", 1, 8), ("000000000011110", 1, 9), ("000000000011101", 1, 10),
    ("000000000011100", 1, 11), ("000000000011011", 1, 12), ("000000000011010", 1, 13), ("000000000011001", 1, 14),
    ("0000000000010011", 1, 15), ("0000000000010010", 1, 16), ("0000000000010001", 1, 17), ("0000000000010000", 1, 18),
    ("0000000000010100", 6, 3), ("0000000000011010", 11, 2), ("0000000000011001", 12, 2), ("0000000000011000", 13, 2),
    ("0000000000010111", 14, 2), ("0000000000010110", 15, 2), ("0000000000010101", 16, 2), ("0000000000011111", 27, 1),
    ("0000000000011110", 28, 1), ("0000000000011101", 29, 1), ("0000000000011100", 30, 1), ("0000000000011011", 31, 1),
]
EOB = "10"
ESCAPE = "000001"
END_OF_FRAME = "0111111111"     # after the last block, where a DC would go
PEEK = 16

# Decoder lookup: the next 16 bits -> (length without sign, run, level);
# length -1 = escape, -2 = end of block, 0 = invalid.
_LOOKUP: list[tuple[int, int, int]] = [(0, 0, 0)] * (1 << PEEK)


def _fill(code: str, entry: tuple[int, int, int]) -> None:
    base = int(code, 2) << (PEEK - len(code))
    for i in range(1 << (PEEK - len(code))):
        _LOOKUP[base + i] = entry


for _code, _run, _level in VLC:
    _fill(_code, (len(_code), _run, _level))
_fill(EOB, (-2, 0, 0))
_fill(ESCAPE, (-1, 0, 0))

# Encoder lookup: (run, |level|) -> code string without the sign bit.
_CODES = {(run, level): code for code, run, level in VLC}

# Orthonormal DCT-II matrix: X = C @ x @ C.T, x = C.T @ X @ C.
_C = np.array([[np.sqrt((1 if k == 0 else 2) / 8) * np.cos((2 * n + 1) * k * np.pi / 16)
                for n in range(8)] for k in range(8)])


class BadFrame(ValueError):
    pass


def header(data: bytes) -> tuple[int, int, int, int]:
    """(codes field, magic, qscale, version)."""
    return struct.unpack_from("<HHHH", data, 0)


def _bits(data: bytes) -> str:
    words = np.frombuffer(data[:len(data) & ~1], dtype="<u2")
    return "".join(f"{w:016b}" for w in words.tolist()) + "0" * 32


def _signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def decode_levels(data: bytes, width: int, height: int):
    """Parse a frame into quantised levels.

    Returns (qscale, version, levels, bits_used, codes): `levels` is an int
    array (blocks, 64) in zigzag order, blocks in stream order; `codes` is the
    number of MDEC codes (DC + AC + end of block per block).
    """
    codes_field, magic, qscale, version = header(data)
    if magic != MAGIC:
        raise BadFrame(f"no 0x3800 marker (got {magic:#06x})")
    if version not in (1, 2):
        raise BadFrame(f"bitstream version {version} not supported")
    mbs = ((width + 15) // 16) * ((height + 15) // 16)
    nblocks = mbs * 6
    bits = _bits(data[HEADER:])
    end = len(bits) - 32
    levels = np.zeros((nblocks, 64), dtype=np.int32)
    lookup = _LOOKUP
    pos = 0
    codes = 0
    for b in range(nblocks):
        if pos + 10 > end:
            raise BadFrame(f"bitstream ends in block {b} of {nblocks}")
        row = levels[b]
        row[0] = _signed(int(bits[pos:pos + 10], 2), 10)
        pos += 10
        k = 0
        codes += 2
        while True:
            length, run, level = lookup[int(bits[pos:pos + PEEK], 2)]
            if length > 0:
                pos += length
                if bits[pos] == "1":
                    level = -level
                pos += 1
            elif length == -2:
                pos += 2
                break
            elif length == -1:
                run = int(bits[pos + 6:pos + 12], 2)
                level = _signed(int(bits[pos + 12:pos + 22], 2), 10)
                pos += 22
            else:
                raise BadFrame(f"bad code in block {b} at bit {pos}")
            k += run + 1
            if k > 63:
                raise BadFrame(f"block {b} runs past 64 coefficients")
            row[k] = level
            codes += 1
        if pos > end:
            raise BadFrame("bitstream overrun")
    return qscale, version, levels, pos, codes


def codes_field(codes: int) -> int:
    """The header's first word for a frame with `codes` MDEC codes."""
    return (codes + 63) // 64 * 32


# ---- pixels <-> levels ------------------------------------------------------

def _dequant(levels: np.ndarray, qscale: int) -> np.ndarray:
    coef = np.zeros(levels.shape, dtype=np.float64)
    coef[:, 0] = levels[:, 0] * 2.0
    coef[:, 1:] = levels[:, 1:] * QUANT_ZZ[1:] * qscale / 8.0
    natural = np.zeros_like(coef)
    natural[:, ZIGZAG] = coef
    return natural.reshape(-1, 8, 8)


def _blocks_to_planes(blocks: np.ndarray, width: int, height: int):
    mw, mh = (width + 15) // 16, (height + 15) // 16
    b = blocks.reshape(mw, mh, 6, 8, 8)            # column-major macroblocks
    cr = b[:, :, 0].transpose(1, 2, 0, 3).reshape(mh * 8, mw * 8)
    cb = b[:, :, 1].transpose(1, 2, 0, 3).reshape(mh * 8, mw * 8)
    y = np.empty((mh * 16, mw * 16))
    yb = b[:, :, 2:6].reshape(mw, mh, 2, 2, 8, 8)  # [row half][col half]
    y[:] = yb.transpose(1, 2, 4, 0, 3, 5).reshape(mh * 16, mw * 16)
    return y[:height, :width], cb, cr


def _planes_to_blocks(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    mh, mw = y.shape[0] // 16, y.shape[1] // 16
    out = np.empty((mw, mh, 6, 8, 8))
    out[:, :, 0] = cr.reshape(mh, 8, mw, 8).transpose(2, 0, 1, 3)
    out[:, :, 1] = cb.reshape(mh, 8, mw, 8).transpose(2, 0, 1, 3)
    yb = y.reshape(mh, 2, 8, mw, 2, 8).transpose(3, 0, 1, 4, 2, 5)
    out[:, :, 2:6] = yb.reshape(mw, mh, 4, 8, 8)
    return out.reshape(-1, 8, 8)


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    cb = cb.repeat(2, 0).repeat(2, 1)[:y.shape[0], :y.shape[1]]
    cr = cr.repeat(2, 0).repeat(2, 1)[:y.shape[0], :y.shape[1]]
    y = y + 128.0
    rgb = np.stack([y + 1.402 * cr, y - 0.3437 * cb - 0.7143 * cr, y + 1.772 * cb], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def rgb_to_ycbcr(rgb: np.ndarray):
    """Padded to whole macroblocks by repeating the edge pixels."""
    h, w = rgb.shape[:2]
    ph, pw = -h % 16, -w % 16
    if ph or pw:
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    f = rgb.astype(np.float64)
    y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    cb = (f[..., 2] - y) / 1.772
    cr = (f[..., 0] - y) / 1.402
    sub = lambda c: c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean(axis=(1, 3))
    return y - 128.0, sub(cb), sub(cr)


def levels_to_rgb(levels: np.ndarray, qscale: int, width: int, height: int) -> np.ndarray:
    pixels = _C.T @ _dequant(levels, qscale) @ _C
    y, cb, cr = _blocks_to_planes(pixels, width, height)
    return ycbcr_to_rgb(y, cb, cr)


def decode(data: bytes, width: int, height: int) -> np.ndarray:
    """Frame bytes (header + bitstream) -> (height, width, 3) uint8 RGB."""
    qscale, _version, levels, _bits_used, _codes = decode_levels(data, width, height)
    return levels_to_rgb(levels, qscale, width, height)


def rgb_to_coefficients(rgb: np.ndarray) -> np.ndarray:
    """(blocks, 64) DCT coefficients in zigzag order, stream block order."""
    y, cb, cr = rgb_to_ycbcr(rgb)
    coef = _C @ _planes_to_blocks(y, cb, cr) @ _C.T
    return coef.reshape(-1, 64)[:, ZIGZAG]


def quantise(coef: np.ndarray, qscale: int) -> np.ndarray:
    levels = np.empty(coef.shape, dtype=np.int32)
    levels[:, 0] = np.clip(np.rint(coef[:, 0] / 2.0), -512, 511)
    levels[:, 1:] = np.clip(np.rint(coef[:, 1:] * 8.0 / (QUANT_ZZ[1:] * qscale)), -512, 511)
    return levels


# ---- bitstream writer -------------------------------------------------------

def pack_levels(levels: np.ndarray, qscale: int, version: int = 1) -> bytes:
    """Levels (blocks, 64, zigzag) -> frame bytes (header + bitstream)."""
    parts: list[str] = []
    codes = 0
    codes_table = _CODES
    nz_blocks, nz_pos = np.nonzero(levels[:, 1:])
    nz_vals = levels[:, 1:][nz_blocks, nz_pos].tolist()
    nz_blocks = nz_blocks.tolist()
    nz_pos = nz_pos.tolist()
    dcs = levels[:, 0].tolist()
    j = 0
    total = len(nz_blocks)
    for b, dc in enumerate(dcs):
        parts.append(f"{dc & 0x3FF:010b}")
        codes += 2
        last = -1
        while j < total and nz_blocks[j] == b:
            k = nz_pos[j]
            level = nz_vals[j]
            run = k - last - 1
            last = k
            code = codes_table.get((run, abs(level)))
            if code is not None:
                parts.append(code + ("1" if level < 0 else "0"))
            else:
                parts.append(f"{ESCAPE}{run:06b}{level & 0x3FF:010b}")
            codes += 1
            j += 1
        parts.append(EOB)
    parts.append(END_OF_FRAME)
    bits = "".join(parts)
    bits += "0" * (-len(bits) % 32)                    # whole 32-bit words
    words = [int(bits[i:i + 16], 2) for i in range(0, len(bits), 16)]
    body = np.array(words, dtype="<u2").tobytes()
    return struct.pack("<HHHH", codes_field(codes), MAGIC, qscale, version) + body


def encode(rgb: np.ndarray, qscale: int, version: int = 1) -> bytes:
    return pack_levels(quantise(rgb_to_coefficients(rgb), qscale), qscale, version)


def encode_to_fit(rgb: np.ndarray, budget: int, version: int = 1,
                  qmin: int = 1, qmax: int = 63) -> tuple[bytes, int]:
    """The finest quantisation scale whose frame fits in `budget` bytes."""
    coef = rgb_to_coefficients(rgb)
    best: tuple[bytes, int] | None = None
    lo, hi = qmin, qmax
    while lo <= hi:                                   # size falls as scale rises
        q = (lo + hi) // 2
        data = pack_levels(quantise(coef, q), q, version)
        if len(data) <= budget:
            best = (data, q)
            hi = q - 1
        else:
            lo = q + 1
    if best is None:
        raise BadFrame(f"frame does not fit {budget} bytes even at scale {qmax}")
    return best


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)

"""PlayStation SPU sound: PS-ADPCM samples and FF7's instrument bank.

PS-ADPCM: 16-byte blocks of 28 samples. Byte 0 = filter << 4 | shift, byte 1 =
flags, then 14 bytes of 4-bit residuals, low nibble first. Each sample is
``(nibble << 12 >> shift) + (s1 * F0 + s2 * F1 + 32) >> 6`` with the filter's
coefficients. FF7's flags: one-shot samples use 0 on every block and 1 (end)
on the last; looping ones 0 then 2, and 3 on the last block, with the loop
address held in INSTR.DAT rather than a loop-start flag.

FF7's bank (docs/FORMATS.md "Instrument bank"): SOUND/INSTR.ALL = u32 SPU
address (0x1010), u32 size, 8 zero bytes, then the samples, uploaded once at
boot. SOUND/INSTR.DAT = 128 entries of 64 bytes: u32 sample address, u32 loop
address, 8 envelope bytes (attack rate, decay rate, sustain level, sustain
rate, release rate, attack mode, sustain mode, release mode), then 12 u32
SPU pitch values for C..B (0x1000 = the sample's own rate, 44.1 kHz).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

FILTERS = ((0, 0), (60, 0), (115, -52), (98, -55), (122, -60))
BLOCK = 16
PER_BLOCK = 28
SPU_RATE = 44100
ONE_SHOT_END, LOOP_BODY, LOOP_END = 0x01, 0x02, 0x03


def decode(data: bytes) -> np.ndarray:
    out = np.zeros(len(data) // BLOCK * PER_BLOCK, dtype=np.int32)
    s1 = s2 = 0
    k = 0
    for b in range(0, len(data) - BLOCK + 1, BLOCK):
        shift, filt = data[b] & 15, min(data[b] >> 4, 4)
        f0, f1 = FILTERS[filt]
        for i in range(PER_BLOCK):
            nib = (data[b + 2 + i // 2] >> (4 * (i & 1))) & 15
            nib = nib - 16 if nib >= 8 else nib
            s = ((nib << 12) >> shift) + ((s1 * f0 + s2 * f1 + 32) >> 6)
            s = max(-32768, min(32767, s))
            out[k] = s
            k += 1
            s2, s1 = s1, s
    return out.astype(np.int16)


def _block(x: np.ndarray, s1: int, s2: int) -> tuple[bytes, int, int, float]:
    """Best (filter, shift) for 28 samples given the decoder history."""
    best = None
    for filt, (f0, f1) in enumerate(FILTERS):
        # residual size if the prediction ran on the source itself (to pick a shift)
        h1, h2, peak = s1, s2, 0
        for v in x:
            p = (h1 * f0 + h2 * f1 + 32) >> 6
            peak = max(peak, abs(int(v) - p))
            h2, h1 = h1, int(v)
        shift0 = 12
        while shift0 > 0 and (peak >> (12 - shift0)) > 7:
            shift0 -= 1
        for shift in {shift0, max(0, shift0 - 1)}:
            h1, h2, err = s1, s2, 0.0
            nibs = []
            for v in x:
                p = (h1 * f0 + h2 * f1 + 32) >> 6
                r = int(v) - p
                q = max(-8, min(7, round(r * (1 << shift) / 4096)))
                s = max(-32768, min(32767, ((q << 12) >> shift) + p))
                err += (s - int(v)) ** 2
                nibs.append(q & 15)
                h2, h1 = h1, s
            if best is None or err < best[3]:
                body = bytes(nibs[i] | (nibs[i + 1] << 4) for i in range(0, PER_BLOCK, 2))
                best = (bytes([filt << 4 | shift]) + body, h1, h2, err)
    return best


def encode(samples: np.ndarray, loop: int | None = None) -> bytes:
    """PS-ADPCM for int16 samples. `loop` = index of the block the sample loops
    back to (FF7 style flags), None for a one-shot. Pads with silence to a
    whole block; a leading silent block is the caller's business."""
    x = np.asarray(samples, dtype=np.int32)
    x = np.concatenate([x, np.zeros(-len(x) % PER_BLOCK, dtype=np.int32)])
    n = len(x) // PER_BLOCK
    out = bytearray()
    s1 = s2 = 0
    for b in range(n):
        head_body, s1, s2, _ = _block(x[b * PER_BLOCK:(b + 1) * PER_BLOCK], s1, s2)
        if loop is None:
            flags = ONE_SHOT_END if b == n - 1 else 0
        else:
            flags = LOOP_END if b == n - 1 else (LOOP_BODY if b > 0 else 0)
        out += head_body[:1] + bytes([flags]) + head_body[1:]
    return bytes(out)


# -- the instrument bank --------------------------------------------------------
@dataclass
class Instrument:
    addr: int                   # SPU address of the first block
    loop: int                   # SPU address the voice loops back to
    adsr: bytes                 # 8 envelope bytes, FF7's order
    pitch: list[int]            # 12 SPU pitch values, C..B

    def pack(self) -> bytes:
        return struct.pack("<II", self.addr, self.loop) + self.adsr + struct.pack("<12I", *self.pitch)

    @classmethod
    def unpack(cls, b: bytes) -> Instrument:
        addr, loop = struct.unpack_from("<II", b)
        return cls(addr, loop, bytes(b[8:16]), list(struct.unpack_from("<12I", b, 16)))


def bank(all_file: bytes) -> tuple[int, bytes]:
    """(SPU address, sample bytes) of an INSTR*.ALL file."""
    addr, size = struct.unpack_from("<II", all_file)
    return addr, all_file[16:16 + size]


def pack_bank(addr: int, samples: bytes) -> bytes:
    return struct.pack("<II", addr, len(samples)) + bytes(8) + samples


def instruments(dat: bytes) -> list[Instrument | None]:
    out = []
    for i in range(len(dat) // 64):
        e = dat[64 * i:64 * i + 64]
        out.append(None if e[:8] == bytes(8) else Instrument.unpack(e))
    return out

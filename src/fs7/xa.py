"""CD-XA ADPCM audio: the 4-bit sound in FF7's movie sectors.

An audio sector is Form 2 with the audio submode bit; its coding byte gives
stereo (bit 0), 18.9 kHz instead of 37.8 kHz (bit 2) and 8-bit samples (bit
4, unused by FF7). Its 2324 data bytes are 18 sound groups of 128 bytes plus
20 bytes of padding. A 4-bit group holds 8 sound units of 28 samples: unit
`i`'s parameter byte is header byte 4 + i (shift in the low nibble, filter in
bits 4-5) and its sample `j` is nibble `i & 1` of byte 16 + 4j + i // 2.
Stereo units alternate left/right. So a stereo sector carries 2016 samples
per channel, a mono one 4032.

Decoding: sample = (nibble << 12 >> shift) + (K0·s[-1] + K1·s[-2] + 32) >> 6,
clamped to 16 bits, with the two previous samples carried per channel across
units and sectors.
"""

from __future__ import annotations

import numpy as np

GROUPS = 18
GROUP_BYTES = 128
UNITS = 8
UNIT_SAMPLES = 28
K0 = (0, 60, 115, 98)
K1 = (0, 0, -52, -55)


def channels(coding: int) -> int:
    return 2 if coding & 1 else 1


def rate(coding: int) -> int:
    return 18900 if coding & 4 else 37800


def samples_per_sector(coding: int) -> int:
    """Samples per channel."""
    return GROUPS * UNITS * UNIT_SAMPLES // channels(coding)


class Decoder:
    def __init__(self, coding: int):
        if coding & 0x10:
            raise ValueError("8-bit XA audio is not supported")
        self.coding = coding
        self.nch = channels(coding)
        self.state = [[0, 0] for _ in range(self.nch)]

    def sector(self, data: bytes) -> np.ndarray:
        """2304+ bytes of sound groups -> int16 array (samples, channels)."""
        nch = self.nch
        out = np.zeros((GROUPS * UNITS // nch, UNIT_SAMPLES, nch), dtype=np.int16)
        for g in range(GROUPS):
            grp = data[g * GROUP_BYTES:(g + 1) * GROUP_BYTES]
            for u in range(UNITS):
                param = grp[4 + u]
                shift, f = param & 0x0F, (param >> 4) & 3
                k0, k1 = K0[f], K1[f]
                ch = u % nch
                st = self.state[ch]
                s1, s2 = st
                dest = out[(g * UNITS + u) // nch, :, ch]
                sh = 4 * (u & 1)
                base = 16 + (u >> 1)
                for j in range(UNIT_SAMPLES):
                    t = (grp[base + 4 * j] >> sh) & 0x0F
                    if t & 8:
                        t -= 16
                    s = ((t << 12) >> shift) + ((k0 * s1 + k1 * s2 + 32) >> 6)
                    s = -32768 if s < -32768 else 32767 if s > 32767 else s
                    dest[j] = s
                    s2, s1 = s1, s
                st[0], st[1] = s1, s2
        return out.reshape(-1, nch)


class Encoder:
    """Picks, per sound unit, the filter and shift with the least error
    (closed loop, so the decoder's rounding is accounted for)."""

    def __init__(self, coding: int):
        if coding & 0x10:
            raise ValueError("8-bit XA audio is not supported")
        self.coding = coding
        self.nch = channels(coding)
        self.state = [[0, 0] for _ in range(self.nch)]

    @staticmethod
    def _unit(x: list[int], s1: int, s2: int, f: int, shift: int):
        k0, k1 = K0[f], K1[f]
        step = 1 << 12 >> shift if shift <= 12 else 0
        err = 0
        nibbles = []
        for v in x:
            pred = (k0 * s1 + k1 * s2 + 32) >> 6
            r = v - pred
            t = int(round(r / step)) if step else 0
            t = -8 if t < -8 else 7 if t > 7 else t
            s = ((t << 12) >> shift) + pred
            s = -32768 if s < -32768 else 32767 if s > 32767 else s
            err += (v - s) * (v - s)
            nibbles.append(t & 0x0F)
            s2, s1 = s1, s
        return err, nibbles, s1, s2

    def _best(self, x: list[int], s1: int, s2: int):
        best = None
        for f in range(4):
            # open-loop estimate of the residual range, then try nearby shifts
            k0, k1 = K0[f], K1[f]
            p1, p2, peak = s1, s2, 0
            for v in x:
                r = v - ((k0 * p1 + k1 * p2 + 32) >> 6)
                peak = max(peak, abs(r))
                p2, p1 = p1, v
            e = 0
            while e < 12 and 7 << e < peak:
                e += 1
            for shift in {max(0, 12 - e - 1), 12 - e, min(12, 12 - e + 1)}:
                cand = self._unit(x, s1, s2, f, shift)
                if best is None or cand[0] < best[0][0]:
                    best = (cand, f, shift)
        (err, nibbles, n1, n2), f, shift = best
        return nibbles, (f << 4) | shift, n1, n2

    def sector(self, pcm: np.ndarray) -> bytes:
        """int16 (samples_per_sector, channels) -> 2304 bytes of sound groups."""
        nch = self.nch
        units = pcm.reshape(GROUPS * UNITS // nch, UNIT_SAMPLES, nch)
        out = bytearray(GROUPS * GROUP_BYTES)
        for g in range(GROUPS):
            grp = memoryview(out)[g * GROUP_BYTES:(g + 1) * GROUP_BYTES]
            for u in range(UNITS):
                ch = u % nch
                st = self.state[ch]
                x = units[(g * UNITS + u) // nch, :, ch].tolist()
                nibbles, param, s1, s2 = self._best(x, st[0], st[1])
                st[0], st[1] = s1, s2
                grp[4 + u] = param
                sh = 4 * (u & 1)
                base = 16 + (u >> 1)
                for j, t in enumerate(nibbles):
                    grp[base + 4 * j] |= t << sh
            grp[0:4] = grp[4:8]
            grp[12:16] = grp[8:12]
        return bytes(out)

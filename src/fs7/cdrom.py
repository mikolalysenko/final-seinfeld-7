"""Raw CD-ROM sector access for PlayStation (Mode 2 / CD-XA) disc images.

A raw sector is 2352 bytes::

    0    sync (00 FF*10 00)
    12   header: minute, second, frame (BCD), mode
    16   subheader (file, channel, submode, coding) twice
    24   user data: 2048 bytes (Form 1) or 2324 bytes (Form 2)
    2072 EDC (Form 1) then 276 bytes of Reed-Solomon P/Q parity
    2348 EDC (Form 2, may be zero)

Only the sectors we rewrite need fresh EDC/ECC; everything else is copied
byte-for-byte from the original image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

RAW_SECTOR = 2352
FORM1_DATA = 2048
FORM2_DATA = 2324
SYNC = b"\x00" + b"\xff" * 10 + b"\x00"
SUBMODE_FORM2 = 0x20
SUBMODE_EOR = 0x01
SUBMODE_EOF = 0x80
SUBMODE_DATA = 0x08
PREGAP = 150  # 2 seconds of lead-in before LBA 0


def _edc_table() -> list[int]:
    table = []
    for i in range(256):
        edc = i
        for _ in range(8):
            edc = (edc >> 1) ^ (0xD8018001 if edc & 1 else 0)
        table.append(edc)
    return table


_EDC = _edc_table()


def edc(data: bytes | bytearray | memoryview) -> int:
    value = 0
    table = _EDC
    for b in data:
        value = (value >> 8) ^ table[(value ^ b) & 0xFF]
    return value


def _ecc_tables() -> tuple[list[int], list[int]]:
    f_lut = [0] * 256
    b_lut = [0] * 256
    for i in range(256):
        j = (i << 1) ^ (0x11D if i & 0x80 else 0)
        f_lut[i] = j & 0xFF
        b_lut[i ^ (j & 0xFF)] = i
    return f_lut, b_lut


_ECC_F, _ECC_B = _ecc_tables()


def _ecc_block(sector: bytearray, major_count: int, minor_count: int,
               major_mult: int, minor_inc: int, dest: int) -> None:
    f_lut, b_lut = _ECC_F, _ECC_B
    size = major_count * minor_count
    src = 12
    for major in range(major_count):
        index = (major >> 1) * major_mult + (major & 1)
        a = 0
        b = 0
        for _ in range(minor_count):
            t = sector[src + index]
            index += minor_inc
            if index >= size:
                index -= size
            a ^= t
            b ^= t
            a = f_lut[a]
        a = b_lut[f_lut[a] ^ b]
        sector[dest + major] = a
        sector[dest + major + major_count] = a ^ b


def bcd(n: int) -> int:
    return ((n // 10) << 4) | (n % 10)


def msf(lba: int) -> bytes:
    lba += PREGAP
    return bytes((bcd(lba // 4500), bcd((lba // 75) % 60), bcd(lba % 75)))


def finish_sector(sector: bytearray) -> None:
    """Recompute EDC (and ECC for Form 1) of a Mode 2 raw sector in place."""
    submode = sector[18]
    if submode & SUBMODE_FORM2:
        if int.from_bytes(sector[2348:2352], "little"):
            sector[2348:2352] = edc(memoryview(sector)[16:2348]).to_bytes(4, "little")
        return
    sector[2072:2076] = edc(memoryview(sector)[16:2072]).to_bytes(4, "little")
    header = bytes(sector[12:16])
    sector[12:16] = b"\x00\x00\x00\x00"  # Mode 2 ECC excludes the address
    _ecc_block(sector, 86, 24, 2, 86, 0x81C)   # P parity
    _ecc_block(sector, 52, 43, 86, 88, 0x8C8)  # Q parity
    sector[12:16] = header


def make_form1(lba: int, data: bytes, submode: int = SUBMODE_DATA) -> bytes:
    """A fresh Mode 2 Form 1 sector (MSF header, subheader, EDC/ECC)."""
    if len(data) > FORM1_DATA:
        raise ValueError("Form 1 sectors hold 2048 bytes")
    sector = bytearray(RAW_SECTOR)
    sector[0:12] = SYNC
    sector[12:15] = msf(lba)
    sector[15] = 2
    sector[16:24] = bytes((0, 0, submode, 0)) * 2
    sector[24:24 + len(data)] = data
    finish_sector(sector)
    return bytes(sector)


def make_empty(lba: int) -> bytes:
    """A zero-filled sector like the discs' postgap (zero subheader, EDC/ECC)."""
    sector = bytearray(RAW_SECTOR)
    sector[0:12] = SYNC
    sector[12:15] = msf(lba)
    sector[15] = 2
    return bytes(sector)


@dataclass
class Sector:
    lba: int
    raw: bytes

    @property
    def submode(self) -> int:
        return self.raw[18]

    @property
    def form2(self) -> bool:
        return bool(self.submode & SUBMODE_FORM2)

    @property
    def data(self) -> bytes:
        if self.form2:
            return self.raw[24:24 + FORM2_DATA]
        return self.raw[24:24 + FORM1_DATA]


class RawImage:
    """A single-track Mode 2 raw (.bin) image, opened read-only or read-write."""

    def __init__(self, path: str | os.PathLike, writable: bool = False):
        self.path = Path(path)
        self._f = open(self.path, "r+b" if writable else "rb")
        try:
            size = self.path.stat().st_size
            if size % RAW_SECTOR:
                raise ValueError(f"{self.path}: size {size} is not a multiple of {RAW_SECTOR}")
        except BaseException:
            self._f.close()
            raise
        self.sector_count = size // RAW_SECTOR

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "RawImage":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def raw(self, lba: int, count: int = 1) -> bytes:
        if lba < 0 or lba + count > self.sector_count:
            raise IndexError(f"sectors {lba}..{lba + count} outside image of {self.sector_count}")
        self._f.seek(lba * RAW_SECTOR)
        return self._f.read(count * RAW_SECTOR)

    def sector(self, lba: int) -> Sector:
        return Sector(lba, self.raw(lba))

    def read_form1(self, lba: int, size: int) -> bytes:
        """Read `size` bytes of Form 1 user data starting at `lba`."""
        count = (size + FORM1_DATA - 1) // FORM1_DATA
        blob = self.raw(lba, count)
        out = bytearray()
        for i in range(count):
            out += blob[i * RAW_SECTOR + 24:i * RAW_SECTOR + 24 + FORM1_DATA]
        return bytes(out[:size])

    def write_form1(self, lba: int, data: bytes, sectors: int) -> None:
        """Overwrite `sectors` Form 1 sectors from `lba` with `data` (zero padded).

        Keeps each sector's original header and subheader (so the file's
        EOF/EOR flags stay where they were) and regenerates EDC/ECC.
        """
        if len(data) > sectors * FORM1_DATA:
            raise ValueError(f"{len(data)} bytes do not fit in {sectors} sectors")
        original = self.raw(lba, sectors)
        out = bytearray(original)
        for i in range(sectors):
            base = i * RAW_SECTOR
            if out[base:base + 12] != SYNC:
                raise ValueError(f"LBA {lba + i}: missing sync, not a data sector")
            if out[base + 18] & SUBMODE_FORM2:
                raise ValueError(f"LBA {lba + i}: is a Form 2 sector")
            chunk = data[i * FORM1_DATA:(i + 1) * FORM1_DATA]
            sector = bytearray(out[base:base + RAW_SECTOR])
            sector[24:24 + FORM1_DATA] = chunk.ljust(FORM1_DATA, b"\x00")
            finish_sector(sector)
            out[base:base + RAW_SECTOR] = sector
        self._f.seek(lba * RAW_SECTOR)
        self._f.write(out)

    def write_sectors(self, lba: int, raw: bytes) -> None:
        """Write whole raw sectors, extending the image if needed."""
        if len(raw) % RAW_SECTOR:
            raise ValueError("raw sector data must be a multiple of 2352 bytes")
        if lba > self.sector_count:
            raise IndexError("would leave a hole in the image")
        self._f.seek(lba * RAW_SECTOR)
        self._f.write(raw)
        self.sector_count = max(self.sector_count, lba + len(raw) // RAW_SECTOR)

    def verify_sector(self, lba: int) -> bool:
        """True if the stored EDC/ECC of the sector match a fresh computation."""
        original = self.raw(lba)
        sector = bytearray(original)
        finish_sector(sector)
        return bytes(sector) == original

"""Minimal ISO 9660 + CD-XA directory reader over a raw Mode 2 image."""

from __future__ import annotations

from dataclasses import dataclass, field

from .cdrom import FORM1_DATA, RawImage

XA_FORM1 = 0x0800
XA_FORM2 = 0x1000
XA_INTERLEAVED = 0x2000
XA_CDDA = 0x4000
XA_DIRECTORY = 0x8000


@dataclass
class Entry:
    path: str           # e.g. "FIELD/MD1STIN.DAT"
    lba: int
    size: int
    is_dir: bool
    xa_attr: int = 0
    record_lba: int = 0     # sector holding this entry's directory record
    record_offset: int = 0  # byte offset of the record within that sector's user data
    children: list["Entry"] = field(default_factory=list)

    @property
    def sectors(self) -> int:
        return (self.size + FORM1_DATA - 1) // FORM1_DATA

    @property
    def is_form2(self) -> bool:
        return bool(self.xa_attr & (XA_FORM2 | XA_INTERLEAVED))


def _parse_record(buf: bytes, off: int) -> tuple[int, int, int, bool, str, int]:
    length = buf[off]
    lba = int.from_bytes(buf[off + 2:off + 6], "little")
    size = int.from_bytes(buf[off + 10:off + 14], "little")
    flags = buf[off + 25]
    name_len = buf[off + 32]
    name = buf[off + 33:off + 33 + name_len]
    su = off + 33 + name_len + (0 if name_len % 2 else 1)
    xa_attr = 0
    if su + 14 <= off + length and buf[su + 6:su + 8] == b"XA":
        xa_attr = int.from_bytes(buf[su + 4:su + 6], "big")
    if name == b"\x00":
        text = "."
    elif name == b"\x01":
        text = ".."
    else:
        text = name.decode("ascii", "replace").split(";")[0]
    return length, lba, size, bool(flags & 2), text, xa_attr


class Iso:
    def __init__(self, image: RawImage):
        self.image = image
        pvd = image.read_form1(16, FORM1_DATA)
        if pvd[1:6] != b"CD001":
            raise ValueError("no ISO 9660 primary volume descriptor at LBA 16")
        self.volume_id = pvd[40:72].decode("ascii").strip()
        self.volume_sectors = int.from_bytes(pvd[80:84], "little")
        _, lba, size, _, _, _ = _parse_record(pvd, 156)
        self.root = Entry("", lba, size, True)
        self._walk(self.root)

    def _walk(self, d: Entry) -> None:
        for s in range(d.sectors):
            buf = self.image.read_form1(d.lba + s, FORM1_DATA)
            off = 0
            while off < FORM1_DATA and buf[off]:
                length, lba, size, is_dir, name, xa = _parse_record(buf, off)
                if name not in (".", ".."):
                    path = f"{d.path}/{name}" if d.path else name
                    e = Entry(path, lba, size, is_dir, xa, d.lba + s, off)
                    d.children.append(e)
                    if is_dir:
                        self._walk(e)
                off += length

    def entries(self, include_dirs: bool = False):
        stack = [self.root]
        while stack:
            d = stack.pop()
            for e in sorted(d.children, key=lambda x: x.path, reverse=True):
                if e.is_dir:
                    stack.append(e)
                    if include_dirs:
                        yield e
                else:
                    yield e

    def find(self, path: str) -> Entry:
        want = path.strip("/").upper()
        for e in self.entries(include_dirs=True):
            if e.path.upper() == want:
                return e
        raise KeyError(path)

    def read(self, entry: Entry) -> bytes:
        if entry.is_form2:
            raise ValueError(f"{entry.path} is a Form 2/XA stream; use read_raw")
        return self.image.read_form1(entry.lba, entry.size)

    def read_raw(self, entry: Entry) -> bytes:
        return self.image.raw(entry.lba, max(1, entry.sectors))

    def set_extent(self, entry: Entry, lba: int, size: int) -> None:
        """Point `entry`'s directory record at a new LBA and size."""
        sector = bytearray(self.image.read_form1(entry.record_lba, FORM1_DATA))
        o = entry.record_offset
        sector[o + 2:o + 6] = lba.to_bytes(4, "little")
        sector[o + 6:o + 10] = lba.to_bytes(4, "big")
        sector[o + 10:o + 14] = size.to_bytes(4, "little")
        sector[o + 14:o + 18] = size.to_bytes(4, "big")
        self.image.write_form1(entry.record_lba, bytes(sector), 1)
        entry.lba, entry.size = lba, size

    def set_volume_size(self, sectors: int) -> None:
        pvd = bytearray(self.image.read_form1(16, FORM1_DATA))
        pvd[80:84] = sectors.to_bytes(4, "little")
        pvd[84:88] = sectors.to_bytes(4, "big")
        self.image.write_form1(16, bytes(pvd), 1)
        self.volume_sectors = sectors

    def set_size(self, entry: Entry, size: int) -> None:
        """Rewrite the size field of `entry`'s directory record (both byte orders)."""
        sector = bytearray(self.image.read_form1(entry.record_lba, FORM1_DATA))
        o = entry.record_offset
        sector[o + 10:o + 14] = size.to_bytes(4, "little")
        sector[o + 14:o + 18] = size.to_bytes(4, "big")
        self.image.write_form1(entry.record_lba, bytes(sector), 1)
        entry.size = size

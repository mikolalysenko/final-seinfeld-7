"""PS1 field map script/dialog files (FIELD/*.DAT, LZSS-compressed).

Decompressed layout (verified on disc 1)::

    0x00  7 x u32 section pointers, as PS1 RAM addresses
          (header address = pointer[0] - 0x1C)
    1  script + dialog     2  walkmesh   3  tile map   4  camera
    5  triggers            6  encounters 7  model placement

Section 1::

    0x00 u16 0x0502   0x02 u8 entities   0x03 u8 models
    0x04 u16 string table offset         0x06 u16 akao block count
    0x08 u16 scale    0x10 creator[8]    0x18 map name[8]
    0x20 entity names[entities][8]
    ...  u32 akao offsets[count] (relative to section 1)
    ...  u16 script entry points[entities][32], script bytecode
    str: u16 count, u16 offsets[count] (relative to str), 0xFF-terminated text
         (a full table of 256 strings stores its count as 0: `string_count`)
    ...  akao/tutorial blocks

Scripts refer to dialog by index, so strings can change length freely. When
the new table fits the old string area it is padded in place; otherwise the
akao blocks and later sections are shifted and their pointers updated.

The game never reads the count (FIELD.BIN, T151): every reader (window text
at 0x800D579C, 0x800D7A58, 0x800D7C98) takes the table address the map loader
keeps at 0x8007E7A8 and reads the u16 offset at table + 2 + 2 * id. The id is
one byte in MESSAGE, ASK and MPNAM, so a map can show at most 256 strings
(`MAX_STRINGS`); 17 maps on every disc have exactly 256 and store the count
as 0 (00 00, first offset 0x202); the rebuild writes the count the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import lzss

HEADER = 0x1C
MAX_STRINGS = 256   # dialog ids are one byte in MESSAGE/ASK/MPNAM


def u16(b: bytes, o: int) -> int:
    return int.from_bytes(b[o:o + 2], "little")


def u32(b: bytes, o: int) -> int:
    return int.from_bytes(b[o:o + 4], "little")


@dataclass
class FieldDat:
    raw: bytes
    pointers: list[int]
    sections: list[bytes]

    @classmethod
    def parse(cls, raw: bytes) -> "FieldDat":
        if len(raw) < HEADER:
            raise ValueError("not a PS1 field DAT (too short)")
        pointers = [u32(raw, 4 * i) for i in range(7)]
        if not 0x80010000 <= pointers[0] < 0x80200000:
            raise ValueError("not a PS1 field DAT (pointers are not RAM addresses)")
        base = pointers[0] - HEADER
        offs = [p - base for p in pointers] + [len(raw)]
        if offs[0] != HEADER or any(b < a for a, b in zip(offs, offs[1:])):
            raise ValueError("not a PS1 field DAT (bad section pointers)")
        sections = [raw[offs[i]:offs[i + 1]] for i in range(7)]
        return cls(raw, pointers, sections)

    @classmethod
    def from_file(cls, blob: bytes) -> "FieldDat":
        return cls.parse(lzss.decompress(blob))

    # -- section 1 --------------------------------------------------------
    @property
    def script(self) -> bytes:
        return self.sections[0]

    @property
    def map_name(self) -> str:
        return self.script[24:32].split(b"\0")[0].decode("ascii", "replace")

    @property
    def entity_names(self) -> list[str]:
        s = self.script
        return [s[32 + 8 * i:40 + 8 * i].split(b"\0")[0].decode("ascii", "replace")
                for i in range(s[2])]

    def _akao(self) -> tuple[int, list[int]]:
        s = self.script
        table = 32 + 8 * s[2]
        return table, [u32(s, table + 4 * i) for i in range(u16(s, 6))]

    def _string_area(self) -> tuple[int, int]:
        s = self.script
        start = u16(s, 4)
        _, akao = self._akao()
        end = min([a for a in akao if a >= start], default=len(s))
        return start, end

    def string_count(self) -> int:
        """Strings in the table. A full table (256 strings, ids 0-255) stores
        0, the u16 count truncated to a byte: its first offset (0x202, just past
        256 offsets) gives it away. No map stores any other count wrongly. An
        area too small for a count has no strings (LAS4_42's string table offset
        is its AKAO block's, whose "AK" read as 19,265 strings)."""
        s = self.script
        start, end = self._string_area()
        if end - start < 2:
            return 0
        count = u16(s, start)
        if count == 0 and end - start >= 4 and u16(s, start + 2) == 2 + 2 * MAX_STRINGS:
            return MAX_STRINGS
        return count

    def _raw_strings(self) -> list[tuple[bytes, bool]]:
        """(text, terminated) pairs. A few maps (e.g. LIFE2) have a slot that
        points at the end of the area with no 0xFF; it is kept unterminated."""
        s = self.script
        start, end = self._string_area()
        count = self.string_count()
        out = []
        for i in range(count):
            o = start + u16(s, start + 2 + 2 * i)
            stop = s.find(b"\xff", o, end)
            out.append((s[o:stop], True) if stop >= 0 else (s[o:end], False))
        return out

    def strings(self) -> list[bytes]:
        """Raw strings without their 0xFF terminators."""
        return [t for t, _ in self._raw_strings()]

    def with_strings(self, strings: list[bytes], *, force: bool = False, append: bool = False) -> "FieldDat":
        """The map with its string table replaced, string for string. `append`
        also allows new strings after the map's own (for code that adds a
        MESSAGE of its own, e.g. the demo disc's text boxes, fs7.demo)."""
        old_raw = self._raw_strings()
        old = [t for t, _ in old_raw]
        if len(strings) > MAX_STRINGS:
            raise ValueError(f"{self.map_name}: {len(strings)} strings; a map holds at most {MAX_STRINGS} "
                             "(MESSAGE/ASK take a one-byte dialog id)")
        if len(strings) != len(old) and not (append and len(strings) > len(old)):
            raise ValueError(f"{self.map_name}: expected {len(old)} strings, got {len(strings)} "
                             "(scripts refer to lines by index: rewrite lines, don't add or remove them)")
        if strings == old and not force:
            return self
        old_raw = old_raw + [(b"", True)] * (len(strings) - len(old_raw))
        s = self.script
        start, end = self._string_area()
        block = bytearray()
        table_size = 2 + 2 * len(strings)
        offsets = []
        data = bytearray()
        placed: dict[bytes, int] = {}  # identical strings share one copy, as in the originals
        for st, (orig, terminated) in zip(strings, old_raw):
            piece = st if (st == orig and not terminated) else st + b"\xff"
            if piece in placed:
                offsets.append(placed[piece])
                continue
            offsets.append(table_size + len(data))
            placed[piece] = offsets[-1]
            data += piece
        # the count as Square stored it, modulo 256 (0 for a full table; the game never reads it)
        block += (len(strings) % MAX_STRINGS).to_bytes(2, "little")
        for o in offsets:
            if o > 0xFFFF:
                raise ValueError(f"{self.map_name}: string table exceeds 64 KiB")
            block += o.to_bytes(2, "little")
        block += data
        room = end - start
        if len(block) <= room:
            new_s1 = s[:start] + bytes(block).ljust(room, b"\x00") + s[end:]
            delta = 0
        else:
            grow = len(block) - room
            delta = (grow + 3) & ~3  # keep later sections word aligned
            new_s1 = bytearray(s[:start] + bytes(block).ljust(room + delta, b"\x00") + s[end:])
            table, akao = self._akao()
            for i, a in enumerate(akao):
                if a >= end:
                    new_s1[table + 4 * i:table + 4 * i + 4] = (a + delta).to_bytes(4, "little")
            new_s1 = bytes(new_s1)
        sections = [new_s1] + self.sections[1:]
        pointers = [self.pointers[0]] + [p + delta for p in self.pointers[1:]]
        raw = b"".join(p.to_bytes(4, "little") for p in pointers) + b"".join(sections)
        return FieldDat(raw, pointers, sections)

    # -- AKAO / tutorial blocks (end of section 1) --------------------------
    def akao_blocks(self) -> list[bytes]:
        """The blocks the AKAO table points to, in table order: music sequences
        ("AKAO") and tutorial scripts. They are packed end to end, in table
        order, from the first offset to the end of section 1 (true of every map)."""
        _, offs = self._akao()
        s = self.script
        return [s[a:b] for a, b in zip(offs, offs[1:] + [len(s)])]

    def _rebuild(self, s1: bytes) -> "FieldDat":
        delta = len(s1) - len(self.script)
        if delta % 4:
            raise ValueError(f"{self.map_name}: section 1 must stay word aligned")
        sections = [s1] + self.sections[1:]
        pointers = [self.pointers[0]] + [p + delta for p in self.pointers[1:]]
        raw = b"".join(p.to_bytes(4, "little") for p in pointers) + b"".join(sections)
        return FieldDat(raw, pointers, sections)

    def with_akao(self, blocks: list[bytes]) -> "FieldDat":
        """Replace the AKAO table's blocks (same count, any sizes; keep new
        blocks a multiple of 4 bytes so the ones after stay aligned). Later
        sections move with the end of section 1."""
        table, offs = self._akao()
        if len(blocks) != len(offs):
            raise ValueError(f"{self.map_name}: expected {len(offs)} AKAO blocks, got {len(blocks)}")
        if not offs:
            return self
        s = bytearray(self.script[:offs[0]])
        for i, blk in enumerate(blocks):
            s[table + 4 * i:table + 4 * i + 4] = len(s).to_bytes(4, "little")
            s += blk
        s += bytes(-(len(s) - len(self.script)) % 4)
        return self._rebuild(bytes(s))

    def add_akao(self, block: bytes) -> tuple["FieldDat", int]:
        """Append a block to the AKAO table; returns (new map, its index).
        The table grows by 4 bytes, so everything after it in section 1 (script
        entry points, scripts, strings, blocks) moves down 4 bytes and every
        absolute offset to it is updated. Script bytecode is position independent."""
        s = self.script
        if u16(s, 4) >= len(s):
            raise ValueError(f"{self.map_name}: no string table to put a block after")
        table, offs = self._akao()
        at = table + 4 * len(offs)
        entities = s[2]
        entry = bytearray(s[at:at + 64 * entities])          # u16 script offsets [entities][32]
        for k in range(0, len(entry), 2):
            entry[k:k + 2] = (u16(entry, k) + 4).to_bytes(2, "little")
        head = bytearray(s[:at])
        head[4:6] = (u16(s, 4) + 4).to_bytes(2, "little")    # string table
        head[6:8] = (len(offs) + 1).to_bytes(2, "little")
        for i, a in enumerate(offs):
            head[table + 4 * i:table + 4 * i + 4] = (a + 4).to_bytes(4, "little")
        rest = s[at + 64 * entities:]
        if not offs and len(s) - u16(s, 4) < 2:
            rest += bytes(4)            # a 1-byte string area (no strings): keep its count reading 0
        end = at + 4 + len(entry) + len(rest)
        head += end.to_bytes(4, "little")
        s1 = bytes(head) + bytes(entry) + rest + block + bytes(-len(block) % 4)
        return self._rebuild(s1), len(offs)

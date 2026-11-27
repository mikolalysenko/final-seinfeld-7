"""INIT/KERNEL.BIN: a list of gzip sections, each with a 6-byte header
(u16 compressed size, u16 raw size, u16 type), ended by a zero size.

Section 3 is the new-game save map (character records with names), sections
9-26 are menu/item/battle text tables. Only sections that change are
recompressed; the rest keep Square's original bytes.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass
class Section:
    kind: int
    gz: bytes        # original gzip bytes
    raw: bytes       # decompressed contents
    changed: bool = False


def _gunzip(gz: bytes) -> bytes:
    return zlib.decompressobj(31).decompress(gz)


def gzip_like(raw: bytes, original: bytes) -> bytes:
    """gzip `raw` reusing the original member's 10-byte header (no name field)."""
    if original[3] != 0:
        raise ValueError("kernel gzip member has optional header fields")
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    body = c.compress(raw) + c.flush()
    return (original[:10] + body + zlib.crc32(raw).to_bytes(4, "little")
            + len(raw).to_bytes(4, "little"))


class Kernel:
    def __init__(self, blob: bytes):
        self.original = blob
        self.sections: list[Section] = []
        o = 0
        while o + 6 <= len(blob):
            csize = int.from_bytes(blob[o:o + 2], "little")
            if csize == 0:
                break
            rsize = int.from_bytes(blob[o + 2:o + 4], "little")
            kind = int.from_bytes(blob[o + 4:o + 6], "little")
            gz = blob[o + 6:o + 6 + csize]
            raw = _gunzip(gz)
            if len(raw) != rsize:
                raise ValueError(f"kernel section {len(self.sections)}: size mismatch")
            self.sections.append(Section(kind, gz, raw))
            o += 6 + csize

    def replace(self, index: int, raw: bytes) -> None:
        sec = self.sections[index]
        if len(raw) > 0xFFFF:
            raise ValueError("kernel section too large")
        if raw != sec.raw:
            sec.raw = raw
            sec.changed = True

    def build(self) -> bytes:
        out = bytearray()
        for sec in self.sections:
            gz = gzip_like(sec.raw, sec.gz) if sec.changed else sec.gz
            out += len(gz).to_bytes(2, "little") + len(sec.raw).to_bytes(2, "little")
            out += sec.kind.to_bytes(2, "little") + gz
        out += b"\x00\x00"
        return bytes(out)


# In RAM, sections 9-26 sit back to back from 0x80063690 in a 0x5E00-byte
# buffer, followed by their u16 offset table (T064, docs/FORMATS.md).
TEXT_BUFFER = 0x5E00

SECTION_NAMES = {
    9: "command-help", 10: "magic-help", 11: "item-help", 12: "weapon-help", 13: "armor-help",
    14: "accessory-help", 15: "materia-help", 16: "key-item-help", 17: "command-names",
    18: "magic-names", 19: "item-names", 20: "weapon-names", 21: "armor-names",
    22: "accessory-names", 23: "materia-names", 24: "key-item-names", 25: "battle-text",
    26: "summon-attack-names",
}


def text_table(raw: bytes) -> list[bytes]:
    """Kernel text sections: u16 offsets (count = first offset / 2), 0xFF-terminated.
    Returns the stored bytes, which may contain 0xF9 back-references."""
    if len(raw) < 2:
        return []
    first = int.from_bytes(raw[:2], "little")
    count = first // 2
    out = []
    for i in range(count):
        o = int.from_bytes(raw[2 * i:2 * i + 2], "little")
        end = raw.find(b"\xff", o)
        out.append(raw[o:end if end >= 0 else len(raw)])
    return out


def _expand(raw: bytes, start: int, end: int | None, depth: int = 0) -> bytes:
    """Expand 0xF9 xx references: copy ((xx >> 6) * 2 + 4) stored bytes from
    (xx & 0x3F) + 1 bytes before the F9 itself. Verified on item help text:
    "Restores HP by 100" then F9 D2 F9 0A " 500" = "Restores HP by 500"."""
    out = bytearray()
    i = start
    while i < len(raw) and (end is None or i < end):
        b = raw[i]
        if b == 0xFF and end is None:
            break
        if b in VARIABLES and raw[i + 1:i + 3] == b"\xff\xff":
            out += raw[i:i + 3]          # battle text's {CLOUD}..{CID} variables carry 2 operand bytes (FF FF)
            i += 3
            continue
        if b == 0xF9 and i + 1 < len(raw) and depth < 8:
            x = raw[i + 1]
            length = ((x >> 6) & 3) * 2 + 4
            src = i - ((x & 0x3F) + 1)
            out += _expand(raw, src, src + length, depth + 1) if src >= 0 else b""
            i += 2
            continue
        out.append(b)
        i += 1
    return bytes(out)


def decoded_texts(raw: bytes) -> list[bytes]:
    """Kernel text section as plain FF7 text (references expanded, no 0xFF)."""
    if len(raw) < 2:
        return []
    count = int.from_bytes(raw[:2], "little") // 2
    out = []
    for i in range(count):
        # a reference may copy the previous string's 0xFF, which ends this one
        text = _expand(raw, int.from_bytes(raw[2 * i:2 * i + 2], "little"), None)
        out.append(_until_end(text))
    return out


# KERNEL section 25 (battle text) stores its variables 0xEA-0xF0 as the code and two operand bytes, FF FF in
# Square's table ("Stole " EB FF FF, entry 38: F8 02 EA FF FF " LIMIT BREAK"). Splitting a string at the first
# 0xFF cut those off, and the game then read the terminator and the next string's first letter as the operand:
# Fury Brand's banner showed "rea:" (the tail of entry 39 "Area:"; T372).
VARIABLES = range(0xEA, 0xF1)


def _until_end(text: bytes) -> bytes:
    """`text` up to its terminating 0xFF, stepping over a variable's FF FF operand."""
    i = 0
    while i < len(text):
        if text[i] in VARIABLES and text[i + 1:i + 3] == b"\xff\xff":
            i += 3
        elif text[i] == 0xFF:
            return text[:i]
        else:
            i += 1
    return text


def with_operands(strings: list[bytes]) -> list[bytes]:
    """Give every variable its FF FF operand, in a table whose strings already use them (battle text): a string
    written in mod/text ("Pawned it for {BARRET}") encodes the code alone."""
    if not any(_has_operand(s) for s in strings):
        return strings
    out = []
    for s in strings:
        b, i = bytearray(), 0
        while i < len(s):
            b.append(s[i])
            if s[i] in VARIABLES:
                if s[i + 1:i + 3] == b"\xff\xff":
                    b += s[i + 1:i + 3]
                    i += 2
                else:
                    b += b"\xff\xff"
            i += 1
        out.append(bytes(b))
    return out


def _has_operand(s: bytes) -> bool:
    return any(s[i] in VARIABLES and s[i + 1:i + 3] == b"\xff\xff" for i in range(len(s)))


def uses_references(raw: bytes) -> bool:
    """Whether a KERNEL text section stores 0xF9 back-references. Square's do
    only in the help tables (9-16) and battle text (25); the name tables
    (17-24, 26) are plain, and the game prints an F9 there as is (a Snap!
    named "Opening Bit" showed as "OpenDBit" in the battle menu)."""
    return any(0xF9 in s for s in text_table(raw))


def encode_text_table(strings: list[bytes], references: bool = True) -> bytes:
    """Build a KERNEL text section from plain FF7 strings (no 0xFF), using
    0xF9 back-references the way Square's tables do: a reference copies
    4/6/8/10 stored bytes from 1-64 bytes back. Only spans of plain literal
    bytes are referenced (never an F9 pair or the offset table), and a copied
    0xFF may only end a string. Identical strings share one copy. With
    `references=False` (the name tables, see uses_references) every string is
    stored literally. For help text, also try putting strings with shared
    phrases together within reach of the 64-byte reference window.

    The result is padded to an even length with 0xFF: the game loads the text
    sections back to back (RAM 0x80063690 on), so an odd size puts every later
    section at an odd address, where its u16 offsets read wrong. Square's are
    all even; an odd magic-name table garbled every Snap! name in battle."""
    strings = with_operands(strings)
    ordered = _pack_text_table(strings, range(len(strings)), references)
    if not references or len(strings) < 2:
        return ordered
    grouped = _pack_text_table(strings, _phrase_order(strings), references)
    return min((ordered, grouped), key=len)


def _phrase_order(strings: list[bytes]) -> list[int]:
    """Store similar help strings nearby. Offsets keep the original menu IDs."""
    def phrases(s: bytes) -> set[bytes]:
        return {s[i:i + 4] for i in range(len(s) - 3)}

    # The first offset gives the game's entry count and must point just past
    # the offset table. Duplicate strings can point back to their first copy.
    first = {}
    for i, s in enumerate(strings):
        first.setdefault(s, i)
    rest = {i: phrases(s + b"\xff") for s, i in first.items() if i}
    order = [0]
    recent = strings[0] + b"\xff"
    while rest:
        window = phrases(recent[-64:])
        i = max(rest, key=lambda k: len(window & rest[k]))
        del rest[i]
        order.append(i)
        recent = recent[-64:] + strings[i] + b"\xff"
    order.extend(i for i, s in enumerate(strings) if first[s] != i)
    return order


def _pack_text_table(strings: list[bytes], order: Iterable[int], references: bool) -> bytes:
    operands = any(_has_operand(s) for s in strings)      # never reference a variable apart from its operand
    count = len(strings)
    out = bytearray(2 * count)
    plain = bytearray(2 * count)          # 1 where out[i] is a literal text byte
    placed: dict[bytes, int] = {}
    for i in order:
        s = strings[i]
        if s in placed:
            out[2 * i:2 * i + 2] = placed[s].to_bytes(2, "little")
            continue
        start = len(out)
        if start > 0xFFFF:
            raise ValueError("kernel text section exceeds 64 KiB")
        out[2 * i:2 * i + 2] = start.to_bytes(2, "little")
        placed[s] = start
        target = s + b"\xff"
        j = 0
        while j < len(target):
            best = best_src = 0
            for length in (10, 8, 6, 4) if references else ():
                if j + length > len(target):
                    continue
                want = target[j:j + length]
                if 0xFF in want[:-1] or (want[-1] == 0xFF and j + length != len(target)):
                    continue
                if operands and any(b in VARIABLES for b in want):
                    continue
                for src in range(len(out) - length, max(0, len(out) - 64) - 1, -1):
                    if out[src:src + length] == want and all(plain[src:src + length]):
                        best, best_src = length, src
                        break
                if best:
                    break
            if best:
                out += bytes((0xF9, ((best - 4) // 2) << 6 | (len(out) - best_src - 1)))
                plain += b"\x00\x00"
                j += best
            else:
                out.append(target[j])
                plain.append(1)
                j += 1
    if len(out) % 2:
        out.append(0xFF)
    return bytes(out)

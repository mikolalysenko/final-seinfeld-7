"""World map text: the 62 messages in WORLD/WORLD.BIN (T012; docs/FORMATS.md "World map text").

The world map program (WORLD.BIN, an 8-byte header and one gzip member) keeps
its messages in a fixed 4 KiB slot of the decoded data at 0x1E5F0 (RAM
0x800BE5F0): a field-style string table, u16 count (62), u16 offsets from the
table start, then 0xFF-terminated strings, zero padded to the slot's end.
0-19 are the area names, 20-61 the dialog; EV scripts (opcode 0x325) pick a
message by its index, so the count and order stay fixed.

Party names appear only as {CLOUD}/{TIFA}/{CID} tokens, which print the save's
names and so already follow mod/cast.toml [party]. The import applies
mod/text/world/messages.txt overrides and the [dialog.replace] swaps, as the
field and KERNEL text do.

Window sizes live in the EV scripts inside the LZSS-packed `WORLD/WM*.TXZ`
(not `WORLD/WM0.EV`, which the game never loads; T469). Text wraps like the
field's: a line wider than the window's w - 11 breaks mid-word.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

from . import font, lzss, text, textfile

PATH = "WORLD/WORLD.BIN"
HEADER = 8                 # u32 decoded size, u32 (kept verbatim)
TABLE = 0x1E5F0            # decoded offset of the string table (RAM 0x800BE5F0)
SLOT = 0x1000              # the table's fixed slot: code and data follow at 0x1F5F0
COUNT = 62
AREAS = 20                 # 0-19 are area names
OVERRIDE = Path("text") / "world" / "messages.txt"   # under mod/
# Every world state's script (WM0-WMA, with and without S) opens the same windows
# as WM0's; WMC holds the two snowfield ones (42, 52).
EV_FILES = ("WORLD/WM0.TXZ", "WORLD/WMC.TXZ")
MARGIN = 11                # a line wider than w - 11 wraps mid-word (field rule; T469 on screen)
PUSH, WINDOW, MESSAGE, ASK = 0x110, 0x324, 0x325, 0x326


def decode_module(raw: bytes) -> bytes:
    return zlib.decompressobj(31).decompress(raw[HEADER:])


def strings(decoded: bytes) -> list[bytes]:
    """The 62 messages, raw, without their 0xFF terminators."""
    slot = decoded[TABLE:TABLE + SLOT]
    if len(slot) < SLOT:
        raise ValueError(f"{PATH}: decoded data ends before the text slot")
    count = int.from_bytes(slot[:2], "little")
    first = int.from_bytes(slot[2:4], "little")
    if count != COUNT or first != 2 + 2 * COUNT:
        raise ValueError(f"{PATH}: no {COUNT}-string table at {TABLE:#x} (count {count}, first offset {first:#x})")
    out = []
    for i in range(count):
        o = int.from_bytes(slot[2 + 2 * i:4 + 2 * i], "little")
        end = slot.find(b"\xff", o)
        if end < 0:
            raise ValueError(f"{PATH}: message {i} runs past the text slot")
        out.append(slot[o:end])
    return out


def with_strings(decoded: bytes, new: list[bytes]) -> bytes:
    """`decoded` with the slot rebuilt from `new` (same count); the decoded size never changes."""
    if len(new) != COUNT:
        raise ValueError(f"{PATH}: expected {COUNT} messages, got {len(new)} (scripts pick them by index)")
    table = bytearray(COUNT.to_bytes(2, "little"))
    data = bytearray()
    for s in new:
        table += (2 + 2 * COUNT + len(data)).to_bytes(2, "little")
        data += s + b"\xff"
    block = bytes(table + data)
    if len(block) > SLOT:
        raise ValueError(f"world map text is {len(block)} bytes; its slot holds {SLOT} "
                         f"({len(block) - SLOT} over): shorten mod/text/world/messages.txt")
    return decoded[:TABLE] + block.ljust(SLOT, b"\x00") + decoded[TABLE + SLOT:]


def window_sites(script: bytes) -> dict[int, tuple[int, int, int, int]]:
    """{message: (x, y, w, h)} from EV code: `0110 x 0110 y 0110 w 0110 h 0324` then, within 14
    words, `0110 idx 0325` (a message) or `0110 idx 0110 first 0110 last 032D 0326` (a choice).
    A message opened at two sizes keeps the narrower."""
    words = struct.unpack(f"<{len(script) // 2}H", script[:len(script) // 2 * 2])
    out: dict[int, tuple[int, int, int, int]] = {}
    for i in range(8, len(words)):
        if words[i] != WINDOW or any(words[i - k] != PUSH for k in (2, 4, 6, 8)):
            continue
        for k in range(i + 1, min(len(words), i + 14)):
            if words[k] == MESSAGE and words[k - 2] == PUSH:
                idx = words[k - 1]
            elif words[k] == ASK and k >= 7 and words[k - 7] == PUSH:
                idx = words[k - 6]
            else:
                continue
            geo = (words[i - 7], words[i - 5], words[i - 3], words[i - 1])
            if idx < COUNT and (idx not in out or geo[2] < out[idx][2]):
                out[idx] = geo
            break
    return out


def windows(disc) -> dict[int, tuple[int, int, int, int]]:
    """The windows the world map opens for each message, read from the scripts it runs."""
    out: dict[int, tuple[int, int, int, int]] = {}
    for path in EV_FILES:
        for idx, geo in window_sites(lzss.decompress(disc.read(path))).items():
            if idx not in out or geo[2] < out[idx][2]:
                out[idx] = geo
    return out


def overflows(fnt: font.Font, raw: bytes, width: int, names: dict[str, str]) -> list[int]:
    """Pixel widths of the lines that wrap in a window `width` wide."""
    pages = font.measure(fnt, text.decode(raw, stop_at_end=False), names)
    return [w for page in pages for w in page if w > width - MARGIN]


def dump(decoded: bytes) -> str:
    msgs = {i: text.decode(s, stop_at_end=False) for i, s in enumerate(strings(decoded))}
    notes = {i: "area name" for i in range(AREAS)}
    return textfile.dumps(msgs, "World map messages (WORLD/WORLD.BIN at 0x1E5F0, 4 KiB in all).\n"
                          "Copy a block into mod/text/world/messages.txt to rewrite it; the cast sheet's\n"
                          "[dialog.replace] swaps apply as in field dialog. Windows have fixed sizes (EV scripts).",
                          notes)


def rewrite(decoded: bytes, overrides: dict[int, str], swaps: dict[str, str]) -> tuple[bytes, list[int]]:
    """Overrides then swaps; (new decoded data, indexes changed). Unchanged text gives `decoded` back."""
    from .build import replace_words
    old = strings(decoded)
    for i in overrides:
        if not 0 <= i < COUNT:
            raise ValueError(f"mod/{OVERRIDE}: no message {i} (the world map has {COUNT})")
    new, changed = list(old), []
    for i, raw in enumerate(old):
        before = text.decode(raw, stop_at_end=False)
        after = replace_words(overrides.get(i, before), swaps)
        if after != before:
            try:
                new[i] = text.encode(after, terminate=False)
            except text.EncodeError as e:
                raise ValueError(f"mod/{OVERRIDE} ## {i}: {e}") from None
            if new[i] != raw:
                changed.append(i)
    return (with_strings(decoded, new) if changed else decoded), changed


def apply(disc, mod: Path, swaps: dict[str, str], log=print) -> list[int]:
    """Write the rewritten WORLD.BIN to `disc`; no write when nothing changes."""
    path = mod / OVERRIDE
    overrides = textfile.load(path) if path.exists() else {}
    if not overrides and not swaps:
        return []
    raw = disc.read(PATH)
    decoded = decode_module(raw)
    new, changed = rewrite(decoded, overrides, swaps)
    if not changed:
        return []
    fnt = font.Font.from_disc(disc)
    names = font.party_names(mod)
    wins = windows(disc)
    # messages whose window the scan doesn't find: against the widest retail line
    widest = max(_width(fnt, s, font.ORIGINAL_NAMES) for s in strings(decoded))
    for i, s in enumerate(strings(new)):
        if i not in changed:
            continue
        if i in wins:
            w = wins[i][2]
            if over := overflows(fnt, s, w, names):
                log(f"warning: world map message {i}: a line is {max(over)} px, its {w}-wide window "
                    f"fits {w - MARGIN} (the rest wraps mid-word); shorten it in mod/{OVERRIDE}")
        elif _width(fnt, s, names) > widest:
            log(f"warning: world map message {i} has a line wider than any retail one ({widest} px); "
                "check its window in game")
    from .kernel import gzip_like
    disc.replace(PATH, raw[:HEADER] + gzip_like(new, raw[HEADER:]), f"world map text: {len(changed)} messages")
    return changed


def _width(fnt: font.Font, raw: bytes, names: dict[str, str]) -> int:
    return max(max(p) for p in font.measure(fnt, text.decode(raw, stop_at_end=False), names))

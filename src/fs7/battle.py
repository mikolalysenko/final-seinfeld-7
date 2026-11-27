"""BATTLE/SCENE.BIN: 256 battle scenes in 33 blocks of 0x2000 bytes.

Each block starts with 16 u32 offsets (in 4-byte units, 0xFFFFFFFF = none)
to gzip members. Each scene unpacks to 7808 bytes:

    0x0000  3 x u16 enemy model IDs (0xFFFF = none)
    0x0298  3 x 184-byte enemy records; the name is the first 32 bytes
    0x0840  32 x u16 attack IDs
    0x0880  32 x 32-byte attack names
    0x0C80  formation AI: 4 x u16 block offsets (from 0x0C80), blocks up to 0x0E80
    0x0E80  enemy AI: 3 x u16 block offsets (from 0x0E80), blocks up to 0x1E80

Scenes 0-2 are Japanese debug leftovers. The AI scripts hold the battle
dialogue: see "AI scripts" below and docs/FORMATS.md.
"""

from __future__ import annotations

import re
import tomllib
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

from . import text

BLOCK = 0x2000
SCENE_SIZE = 7808
ENEMY_NAMES = 0x298
ENEMY_RECORD = 184
ATTACK_IDS = 0x840
ATTACK_NAMES = 0x880
NAME = 32


@dataclass
class Scene:
    index: int
    block: int
    slot: int
    raw: bytes

    def enemy_ids(self) -> list[int]:
        return [int.from_bytes(self.raw[2 * i:2 * i + 2], "little") for i in range(3)]

    def enemy_names(self) -> list[bytes]:
        out = []
        for i, eid in enumerate(self.enemy_ids()):
            if eid == 0xFFFF:
                continue
            o = ENEMY_NAMES + ENEMY_RECORD * i
            out.append(self.raw[o:o + NAME].split(b"\xff", 1)[0])
        return out

    def attacks(self) -> list[tuple[int, bytes]]:
        out = []
        for i in range(32):
            aid = int.from_bytes(self.raw[ATTACK_IDS + 2 * i:ATTACK_IDS + 2 * i + 2], "little")
            if aid == 0xFFFF:
                continue
            o = ATTACK_NAMES + NAME * i
            out.append((aid, self.raw[o:o + NAME].split(b"\xff", 1)[0]))
        return out


def scenes(blob: bytes) -> list[Scene]:
    out = []
    for b in range(len(blob) // BLOCK):
        block = blob[b * BLOCK:(b + 1) * BLOCK]
        for slot in range(16):
            off = int.from_bytes(block[4 * slot:4 * slot + 4], "little")
            if off == 0xFFFFFFFF:
                continue
            raw = zlib.decompressobj(31).decompress(block[off * 4:])
            out.append(Scene(len(out), b, slot, raw))
    return out


# -- writing ---------------------------------------------------------------
# Block layout (verified by rebuilding all 33 blocks byte-for-byte): 16 u32
# offsets (4-byte units, 0xFFFFFFFF = empty), gzip members from byte 64, each
# padded to 4 bytes with 0xFF, block tail filled with 0xFF.

def split(blob: bytes) -> list[list[bytes | None]]:
    """SCENE.BIN -> per block, 16 gzip members (None for empty slots)."""
    blocks = []
    for b in range(len(blob) // BLOCK):
        block = blob[b * BLOCK:(b + 1) * BLOCK]
        members: list[bytes | None] = []
        for slot in range(16):
            off = int.from_bytes(block[4 * slot:4 * slot + 4], "little")
            if off == 0xFFFFFFFF:
                members.append(None)
                continue
            z = zlib.decompressobj(31)
            z.decompress(block[off * 4:])
            members.append(block[off * 4:BLOCK - len(z.unused_data)])
        blocks.append(members)
    return blocks


class BlockFull(ValueError):
    def __init__(self, message: str, block: int = -1):
        super().__init__(message)
        self.block = block


def compact_member(member: bytes) -> bytes:
    """Fit crowded scene blocks without moving a scene or changing its contents.

    Small LZ windows and the filtered strategy sometimes beat the default on
    these 7,808-byte records. Keep the retail gzip header, CRC and raw size.
    """
    raw = zlib.decompress(member, 31)
    shortest = member
    for level in (6, 8, 9):
        for window in (10, 11, 12, 15):
            for strategy in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_FILTERED):
                encoder = zlib.compressobj(level, zlib.DEFLATED, -window, 9, strategy)
                body = encoder.compress(raw) + encoder.flush()
                if len(body) + 18 < len(shortest):
                    shortest = member[:10] + body + member[-8:]
    return shortest


def pack(blocks: list[list[bytes | None]]) -> bytes:
    out = bytearray()
    for b, members in enumerate(blocks):
        block = bytearray(64)
        for slot, m in enumerate(members):
            if m is None:
                block[4 * slot:4 * slot + 4] = b"\xff" * 4
                continue
            block[4 * slot:4 * slot + 4] = (len(block) // 4).to_bytes(4, "little")
            block += m
            while len(block) % 4:
                block.append(0xFF)
        if len(block) > BLOCK:
            raise BlockFull(f"SCENE.BIN block {b} needs {len(block)} bytes compressed, has {BLOCK}", b)
        out += block + b"\xff" * (BLOCK - len(block))
    return bytes(out)


def regroup(blocks: list[list[bytes | None]]) -> list[list[bytes | None]]:
    """Fit the same gzip members in scene-ID order into 8 KiB disc reads."""
    groups = []
    members = []
    used = 64
    for block in blocks:
        for member in block:
            if member is None:
                continue
            size = (len(member) + 3) & ~3
            if size + 64 > BLOCK:
                raise BlockFull("one battle scene exceeds an entire disc block")
            if used + size > BLOCK or len(members) == 16:
                groups.append(members + [None] * (16 - len(members)))
                members, used = [], 64
            members.append(member)
            used += size
    if members:
        groups.append(members + [None] * (16 - len(members)))
    return groups


def block_starts(blocks: list[list[bytes | None]]) -> bytes:
    """KERNEL section 2 stores the first scene ID of each disc block, then FF."""
    starts = []
    index = 0
    for block in blocks:
        starts.append(index)
        index += sum(m is not None for m in block)
    if len(starts) > 64 or any(i >= 255 for i in starts):
        raise BlockFull("the battle scene index does not fit the KERNEL directory")
    return bytes(starts).ljust(64, b"\xff")


def set_name(raw: bytearray, offset: int, encoded: bytes) -> None:
    """Write an 0xFF-terminated name into a 32-byte slot (0xFF padded)."""
    if len(encoded) > NAME:
        raise ValueError(f"battle name too long ({len(encoded) - 1} > {NAME - 1} bytes)")
    raw[offset:offset + NAME] = encoded.ljust(NAME, b"\xff")


# -- AI scripts --------------------------------------------------------------
# Verified over all 256 scenes (tests/test_battle_text.py): every script
# disassembles to its end with OPERANDS, every jump lands on an instruction
# start, and rebuilding the two AI areas from the parsed scripts reproduces
# them byte-for-byte.
#
# An AI area starts with one u16 per owner (4 formations or 3 enemy slots;
# 0xFFFF = none), an offset from the area start. Each owner's block starts with
# 16 u16 script offsets (from the block start, 0xFFFF = none), then the scripts
# in table order. Blocks follow each other in slot order, each padded to an
# even length with 0xFF; the rest of the area is 0xFF. Jump operands are byte
# offsets from the start of their own script. 0x93 shows an FF7-encoded,
# 0xFF-terminated string inline in the battle message box.

FORMATION_AI = 0x0C80
ENEMY_AI = 0x0E80
AREAS = {"formation": (FORMATION_AI, 4, ENEMY_AI), "enemy": (ENEMY_AI, 3, SCENE_SIZE)}
SCRIPTS = 16
SCRIPT_NAMES = ["init", "main", "counter", "death", "physical counter", "magic counter", "battle end",
                "pre-action"] + [f"event {i}" for i in range(1, 9)]

JUMPS = (0x70, 0x71, 0x72)        # jump if false, jump if not equal, jump
END = 0x73
SAY = 0x93                        # display string: FF7 text inline, 0xFF-terminated
DEBUG = 0xA0                      # debug print: u8 argument count, NUL-terminated ASCII format
# Operand bytes of every other opcode found in the scenes.
OPERANDS = {**dict.fromkeys((0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13), 2),   # push value / address
            **dict.fromkeys((*range(0x30, 0x38), *range(0x40, 0x46), *range(0x50, 0x53)), 0),  # arithmetic, compare, logic
            0x60: 1, 0x61: 2, 0x62: 3,                                               # push constant
            **dict.fromkeys(JUMPS, 2), END: 0,
            **dict.fromkeys((*range(0x80, 0x88), 0x90, 0x91, 0x92, 0x94, 0x95), 0)}  # masks, store, command…


class AIFull(ValueError):
    pass


@dataclass(frozen=True)
class Op:
    pos: int        # offset from the start of the script
    code: int
    arg: bytes      # operand bytes; SAY: the string with its 0xFF


def _u16(b, o: int) -> int:
    return int.from_bytes(b[o:o + 2], "little")


def disassemble(data: bytes, start: int, end: int) -> list[Op]:
    """The script in data[start:end]. 0xFF bytes after an END are padding."""
    ops: list[Op] = []
    p = start
    while p < end:
        code = data[p]
        if code == SAY:
            q = data.find(b"\xff", p + 1, end)
            if q < 0:
                raise ValueError(f"unterminated string at {p:#x}")
            n = q - p
        elif code == DEBUG:
            q = data.find(b"\x00", p + 2, end)
            if q < 0:
                raise ValueError(f"unterminated debug message at {p:#x}")
            n = q - p
        elif code == 0xFF and ops and ops[-1].code == END and data[p:end] == b"\xff" * (end - p):
            break
        elif code in OPERANDS:
            n = OPERANDS[code]
        else:
            raise ValueError(f"unknown AI opcode {code:#04x} at {p:#x}")
        if p + 1 + n > end:
            raise ValueError(f"opcode {code:#04x} at {p:#x} runs past the script end")
        ops.append(Op(p - start, code, bytes(data[p + 1:p + 1 + n])))
        p += 1 + n
    starts = {op.pos for op in ops}
    for op in ops:
        if op.code in JUMPS and _u16(op.arg, 0) not in starts:
            raise ValueError(f"jump at {start + op.pos:#x} to {_u16(op.arg, 0):#x} is not an instruction")
    return ops


def assemble(ops: list[Op]) -> bytes:
    """Encode a script, moving each jump target with the instruction it points at."""
    moved, p = {}, 0
    for op in ops:
        moved[op.pos] = p
        p += 1 + len(op.arg)
    out = bytearray()
    for op in ops:
        arg = moved[_u16(op.arg, 0)].to_bytes(2, "little") if op.code in JUMPS else op.arg
        out.append(op.code)
        out += arg
    return bytes(out)


Block = list  # 16 entries: list[Op] or None


def ai_area(raw: bytes, area: str) -> list[Block | None]:
    """Parse one AI area of a scene: per owner slot, its 16 scripts (or None)."""
    base, owners, end = AREAS[area]
    offsets = [_u16(raw, base + 2 * i) for i in range(owners)]
    used = sorted({o for o in offsets if o != 0xFFFF})
    blocks: list[Block | None] = []
    for o in offsets:
        if o == 0xFFFF:
            blocks.append(None)
            continue
        b0 = base + o
        later = [x for x in used if x > o]
        b_end = base + later[0] if later else end
        table = [_u16(raw, b0 + 2 * i) for i in range(SCRIPTS)]
        starts = sorted({t for t in table if t != 0xFFFF})
        scripts: Block = []
        for t in table:
            if t == 0xFFFF:
                scripts.append(None)
                continue
            after = [x for x in starts if x > t]
            scripts.append(disassemble(raw, b0 + t, b0 + after[0] if after else b_end))
        blocks.append(scripts)
    return blocks


def build_ai_area(blocks: list[Block | None], area: str, *, share_identical: bool = False) -> bytes:
    """Lay an AI area out again (inverse of ai_area); AIFull if it outgrows its space."""
    base, owners, end = AREAS[area]
    head = bytearray(b"\xff" * (2 * owners))
    body = bytearray()
    locations: dict[bytes, int] = {}
    for slot, scripts in enumerate(blocks):
        if scripts is None:
            continue
        table = bytearray(b"\xff" * (2 * SCRIPTS))
        code = bytearray()
        for i, ops in enumerate(scripts):
            if ops is not None:
                table[2 * i:2 * i + 2] = (2 * SCRIPTS + len(code)).to_bytes(2, "little")
                code += assemble(ops)
        packet = bytes(table + code)
        offset = locations.get(packet) if share_identical else None
        if offset is None:
            offset = 2 * owners + len(body)
            if share_identical:
                locations[packet] = offset
            body += packet
            if len(body) % 2:
                body.append(0xFF)
        head[2 * slot:2 * slot + 2] = offset.to_bytes(2, "little")
    out = head + body
    if len(out) > end - base:
        raise AIFull(f"{area} AI needs {len(out)} bytes, has {end - base}")
    return bytes(out + b"\xff" * (end - base - len(out)))


# -- battle lines (SAY strings) ---------------------------------------------

@dataclass(frozen=True)
class Line:
    area: str        # "formation" or "enemy"
    owner: int       # formation 0-3 / enemy slot 0-2
    script: int      # 0-15 (SCRIPT_NAMES)
    pos: int         # offset of the 0x93 from the script start
    raw: bytes       # FF7 text without the 0xFF


def lines(raw: bytes) -> list[Line]:
    """Every string the scene's AI scripts display, in scene order."""
    out = []
    for area in AREAS:
        for owner, scripts in enumerate(ai_area(raw, area)):
            for i, ops in enumerate(scripts or []):
                out += [Line(area, owner, i, op.pos, op.arg[:-1]) for op in ops or [] if op.code == SAY]
    return out


def with_lines(raw: bytes, new: dict[int, bytes]) -> bytes:
    """Scene with lines (index into lines(raw) -> FF7 text, no 0xFF) replaced.
    Strings may change length: later code, jump targets and the script and
    block offset tables move with them (AIFull when an area runs out)."""
    if not new:
        return bytes(raw)
    out = bytearray(raw)
    index = 0
    for area, (base, _, end) in AREAS.items():
        blocks = ai_area(raw, area)
        changed = False
        for scripts in blocks:
            for i, ops in enumerate(scripts or []):
                for k, op in enumerate(ops or []):
                    if op.code != SAY:
                        continue
                    if index in new:
                        if 0xFF in new[index]:
                            raise ValueError(f"line {index}: contains the terminator 0xFF")
                        ops[k] = replace(op, arg=bytes(new[index]) + b"\xff")
                        changed = True
                    index += 1
        if changed:
            out[base:end] = build_ai_area(blocks, area)
    missing = sorted(set(new) - set(range(index)))
    if missing:
        raise ValueError(f"no line {missing[0]} (scene has {index})")
    return bytes(out)


# Battle text: as text.py, except that 0xEA (a character's name) carries a
# 2-byte argument inline, written {CHAR xxxx}.
CHAR = 0xEA
_CHAR_TOKEN = re.compile(r"\{CHAR ([0-9A-Fa-f]{4})\}")
_TOKEN = re.compile(r"\{\{|\}\}|\{[^{}]*\}")


def decode_line(raw: bytes) -> str:
    out, plain, i = [], bytearray(), 0
    while i < len(raw):
        b = raw[i]
        if b == CHAR and i + 2 < len(raw):
            out.append(text.decode(bytes(plain), stop_at_end=False))
            plain.clear()
            out.append(f"{{CHAR {raw[i + 1:i + 3].hex()}}}")
            i += 3
            continue
        if b == 0xFE and i + 1 < len(raw) and raw[i + 1] in text.FE_OPS:   # keep FE commands whole
            n = 2 + text.FE_OPS[raw[i + 1]][1]
            plain += raw[i:i + n]
            i += n
            continue
        plain.append(b)
        i += 1
    out.append(text.decode(bytes(plain), stop_at_end=False))
    return "".join(out)


def encode_line(s: str) -> bytes:
    """Battle text -> FF7 bytes without the 0xFF."""
    out, pos = bytearray(), 0
    for m in _TOKEN.finditer(s):
        c = _CHAR_TOKEN.fullmatch(m.group(0))
        if c:
            out += text.encode(s[pos:m.start()], terminate=False)
            out.append(CHAR)
            out += bytes.fromhex(c.group(1))
            pos = m.end()
    out += text.encode(s[pos:], terminate=False)
    if 0xFF in out:
        raise text.EncodeError("battle lines can't contain {xFF} (the terminator)")
    return bytes(out)


# The battle message box is 286 px wide at x 17-302 and centres the line: a
# 284 px line fills it edge to edge, a 307 px one spills over both borders
# (seen in the emulator, scene 210; widths with the pen step, padding + width,
# T150: these two lines measured 278 and 302 when padding was left out).
MESSAGE_WIDTH = 284


def line_width(font, s: str, names: dict[str, str] | None = None) -> int:
    """Pixel width of a battle line. {CHAR 000n} is measured as party member n
    (0 = Cloud, 1 = Barret; unverified beyond those two) named as in `names`."""
    from . import font as fontlib
    tokens = list(fontlib.ORIGINAL_NAMES)
    s = _CHAR_TOKEN.sub(lambda m: tokens[int(m.group(1), 16)] if int(m.group(1), 16) < len(tokens) else "W" * 9, s)
    return max((fontlib.line_width(font, line) for page in fontlib.expand(s, names) for line in page), default=0)


def too_wide(said: dict[int, dict[int, bytes]], font, names: dict[str, str] | None = None) -> list[str]:
    """Warnings for rewritten lines ({scene: {line: bytes}}) wider than the message box."""
    out = []
    for scene, lines in sorted(said.items()):
        for i, raw in sorted(lines.items()):
            w = line_width(font, decode_line(raw), names)
            if w > MESSAGE_WIDTH:
                out.append(f"battle/scene{scene:03d}.txt ## {i}: {w}px > {MESSAGE_WIDTH}px "
                           "(battle message box); shorten it")
    return out


def load_entrances(mod: Path) -> dict[int, str]:
    """Caption by absolute formation ID. Unlisted formations use their original intro."""
    path = mod / "text/battle/entrances.toml"
    if not path.is_file():
        return {}
    result = {}
    for entry in tomllib.loads(path.read_text())["entrance"]:
        line = entry["line"]
        if not isinstance(line, str) or not line.strip():
            raise ValueError(f"{path.name}: empty entrance caption")
        for fid in entry["formations"]:
            if type(fid) is not int or not 0 <= fid < 1024 or fid in result:
                raise ValueError(f"{path.name}: invalid or repeated formation {fid}")
            result[fid] = line
    return result


def with_entrances(raw: bytes, captions: dict[int, bytes]) -> bytes:
    """Queue one native message on entry. Existing scripts retain their jump targets."""
    if not captions:
        return raw
    blocks = ai_area(raw, "formation")
    for slot, line in captions.items():
        if all(_u16(raw, 0x118 + slot * 96 + actor * 16) == 0xffff for actor in range(6)):
            raise ValueError(f"caption on empty formation slot {slot}")
        scripts = blocks[slot] or [None] * SCRIPTS
        original = scripts[0] or [Op(0, END, b"")]
        # SAY followed by command 0x24 queues one message, as in the retail
        # Guard Scorpion script. It needs no dummy actor, variable or turn.
        scripts[0] = [Op(-4, SAY, line + b"\xff"), Op(-3, 0x60, b"\x24"),
                      Op(-2, 0x60, b"\0"), Op(-1, 0x92, b"")] + original
        blocks[slot] = scripts
    return raw[:FORMATION_AI] + build_ai_area(blocks, "formation", share_identical=True) + raw[ENEMY_AI:]


def load_line_overrides(mod: Path) -> dict[int, dict[int, str]]:
    """mod/text/battle/sceneNNN.txt -> {scene: {line index: text}} (same format
    as the dump in work/assets/common/text/battle/)."""
    from . import textfile
    out = {}
    for path in sorted((mod / "text" / "battle").glob("[!.]*.txt")):
        m = re.fullmatch(r"scene(\d{3})\.txt", path.name)
        if not m:
            raise ValueError(f"mod/text/battle/{path.name}: name it sceneNNN.txt (the scene number)")
        out[int(m.group(1))] = textfile.load(path)
    return out

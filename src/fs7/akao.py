"""FF7 (PS1) AKAO music sequences: find them on the disc, decode, write back.

Layout (verified on all three discs, every song round-trips byte for byte)::

    0x00 "AKAO"   0x04 u16 song id   0x06 u16 length (bytes after 0x10)
    0x08 u16 reverb type (1, 3 or 4)  0x0A 6 BCD bytes: YY MM DD HH MM SS
    0x10 u32 channel mask (one bit per SPU voice; channel count = popcount)
    0x14 u16 channel offsets[count], each relative to the byte after itself
    ...  channel bytecode, then drum-kit tables, then zero padding to 4 bytes

Bytecode: 0x00-0x99 are notes (op // 11: 0-11 = C..B in the current octave,
12 = tie, 13 = rest; op % 11 picks a length from DURATIONS, 48 ticks per
quarter note). 0xA0-0xFF are commands with fixed argument lengths (OPS).
Jumps (0xEE, 0xEF, 0xF0, 0xF1) and the drum-kit pointer (0xEC) hold an s16
relative to the end of their instruction. A drum kit is 12 five-byte entries
(instrument, key, u16 volume, pan), one per note of the octave. Opcode names
and the tempo formula follow vgmtrans (AkaoSeq.cpp, zlib licence).

Decoding turns every jump target and drum kit into a label, so blocks can be
edited (instructions inserted or removed) and `Song.encode` recomputes the
offsets. An unchanged song encodes to exactly the bytes it was read from.
"""

from __future__ import annotations

import re
import struct
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field

from . import lzss

MAGIC = b"AKAO"
HEADER = 0x14
PPQN = 48
DURATIONS = (192, 96, 48, 24, 12, 6, 3, 32, 16, 8, 4)
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TIE, REST = 12, 13
DRUM_KIT = 60                   # 12 keys x 5 bytes

# opcode -> (name, argument bytes)
OPS: dict[int, tuple[str, int]] = {
    0xA0: ("end", 0), 0xA1: ("instrument", 1), 0xA2: ("next_length", 1), 0xA3: ("volume", 1),
    0xA4: ("pitch_slide", 2), 0xA5: ("octave", 1), 0xA6: ("octave_up", 0), 0xA7: ("octave_down", 0),
    0xA8: ("expression", 1), 0xA9: ("expression_fade", 2), 0xAA: ("pan", 1), 0xAB: ("pan_fade", 2),
    0xAC: ("noise_clock", 1), 0xAD: ("attack_rate", 1), 0xAE: ("decay_rate", 1), 0xAF: ("sustain_level", 1),
    0xB0: ("decay_sustain", 2), 0xB1: ("sustain_rate", 1), 0xB2: ("release_rate", 1), 0xB3: ("reset_adsr", 0),
    0xB4: ("vibrato", 3), 0xB5: ("vibrato_depth", 1), 0xB6: ("vibrato_off", 0), 0xB7: ("attack_mode", 1),
    0xB8: ("tremolo", 3), 0xB9: ("tremolo_depth", 1), 0xBA: ("tremolo_off", 0), 0xBB: ("sustain_mode", 1),
    0xBC: ("pan_lfo", 2), 0xBD: ("pan_lfo_depth", 1), 0xBE: ("pan_lfo_off", 0), 0xBF: ("release_mode", 1),
    0xC0: ("transpose", 1), 0xC1: ("transpose_rel", 1), 0xC2: ("reverb_on", 0), 0xC3: ("reverb_off", 0),
    0xC4: ("noise_on", 0), 0xC5: ("noise_off", 0), 0xC6: ("fm_on", 0), 0xC7: ("fm_off", 0),
    0xC8: ("loop_start", 0), 0xC9: ("loop_until", 1), 0xCA: ("loop_forever", 0), 0xCB: ("reset_effects", 0),
    0xCC: ("slur_on", 0), 0xCD: ("slur_off", 0), 0xCE: ("noise_on_delay", 1), 0xCF: ("noise_delay", 1),
    0xD0: ("legato_on", 0), 0xD1: ("legato_off", 0), 0xD2: ("fm_on_delay", 1), 0xD3: ("fm_delay", 1),
    0xD4: ("pitch_sidechain_on", 0), 0xD5: ("pitch_sidechain_off", 0),
    0xD6: ("volume_sidechain_on", 0), 0xD7: ("volume_sidechain_off", 0),
    0xD8: ("tuning", 1), 0xD9: ("tuning_rel", 1), 0xDA: ("portamento_on", 1), 0xDB: ("portamento_off", 0),
    0xDC: ("fixed_length", 1), 0xDD: ("vibrato_depth_fade", 2), 0xDE: ("tremolo_depth_fade", 2),
    0xDF: ("pan_lfo_depth_fade", 2),
    0xE8: ("tempo", 2), 0xE9: ("tempo_fade", 3), 0xEA: ("reverb_depth", 2), 0xEB: ("reverb_depth_fade", 3),
    0xEC: ("drums_on", 2), 0xED: ("drums_off", 0), 0xEE: ("jump", 2), 0xEF: ("jump_if", 3),
    0xF0: ("loop_branch", 3), 0xF1: ("loop_break", 3), 0xF2: ("instrument_no_attack", 1), 0xF3: ("f3", 0),
    0xF4: ("overlay_on", 2), 0xF5: ("overlay_off", 0), 0xF6: ("overlay_balance", 1),
    0xF7: ("overlay_balance_fade", 2), 0xF8: ("alternate_on", 1), 0xF9: ("alternate_off", 0),
    0xFD: ("time_signature", 2), 0xFE: ("measure", 2),
}
CODES = {name: code for code, (name, _) in OPS.items()}
TARGET = {0xEC: 0, 0xEE: 0, 0xEF: 1, 0xF0: 1, 0xF1: 1}   # opcode -> where its s16 sits in the args
STOPS = {0xA0, 0xEE, 0xCA}                                 # control never falls through these

# Songs identified so far (docs/MUSIC.md has the evidence).
KNOWN = {2: "Bombing Mission", 3: "Hurry!", 8: "Let the Battles Begin!", 47: "Fanfare",
         58: "Good Night, Until Tomorrow!", 59: "Continue", 71: "Hurry Faster!", 97: "Ending (ENDING2E's score)",
         99: "Staff Roll"}


class AkaoError(ValueError):
    pass


@dataclass
class Op:
    code: int                   # 0x00-0x99 note/tie/rest, else a command
    args: bytes = b""           # raw argument bytes (a target's s16 is rewritten on encode)
    target: str | None = None   # label a jump / drum kit pointer refers to
    label: str | None = None    # label of this instruction, if anything refers to it

    @property
    def size(self) -> int:
        return 1 + len(self.args)

    @property
    def name(self) -> str:
        if self.code < 0x9A:
            n = self.code // 11
            return "tie" if n == TIE else "rest" if n == REST else "note"
        return OPS[self.code][0]

    @property
    def length(self) -> int:
        """Default length in ticks of a note, tie or rest (A2/DC can override)."""
        return DURATIONS[self.code % 11] if self.code < 0x9A else 0

    def value(self, i: int = 0, signed: bool = False) -> int:
        return struct.unpack_from("<h" if signed else "<H", self.args, i)[0]


@dataclass
class Block:
    """A run of the sequence body: bytecode, a drum kit, or bytes we only keep."""
    kind: str                           # "code" | "drums" | "data"
    ops: list[Op] = field(default_factory=list)
    data: bytes = b""
    label: str | None = None            # drum kits and data blocks

    @property
    def size(self) -> int:
        return sum(o.size for o in self.ops) if self.kind == "code" else len(self.data)


@dataclass
class Song:
    id: int
    reverb: int
    stamp: bytes                # 6 BCD bytes
    mask: int
    channels: list[str]         # label each channel starts at
    blocks: list[Block]

    # -- reading ----------------------------------------------------------
    @classmethod
    def parse(cls, buf: bytes, offset: int = 0) -> Song:
        """Decode the sequence at `offset` (any bytes after it are ignored)."""
        b = bytes(buf[offset:offset + HEADER])
        if len(b) < HEADER or b[:4] != MAGIC:
            raise AkaoError("no AKAO header")
        sid, length, reverb = struct.unpack_from("<HHH", b, 4)
        mask = struct.unpack_from("<I", b, 0x10)[0]
        n = mask.bit_count()
        size = 0x10 + length
        if not 0 < n <= 32 or size < HEADER + 2 * n or offset + size > len(buf):
            raise AkaoError(f"song {sid}: bad length or channel mask")
        if not all((x >> 4) < 10 and (x & 15) < 10 for x in b[10:16]):
            raise AkaoError(f"song {sid}: timestamp is not BCD")
        s = bytes(buf[offset:offset + size])
        body = HEADER + 2 * n
        starts = [HEADER + 2 * i + 2 + struct.unpack_from("<H", s, HEADER + 2 * i)[0] for i in range(n)]
        if any(not body <= a < size for a in starts):
            raise AkaoError(f"song {sid}: channel offset outside the song")

        drums: set[int] = set()
        for _ in range(8):      # drum kits split the regions they sit in; repeat until stable
            regions = _regions(s, body, starts, drums)
            found = {t for r in regions if r[1] == "code" for o, _, t in r[3] if o == 0xEC}
            if found == drums:
                break
            if any(not body <= t < size for t in found):
                raise AkaoError(f"song {sid}: drum kit outside the song")
            drums = found
        else:
            raise AkaoError(f"song {sid}: drum kits do not settle")
        targets = {t for r in regions if r[1] == "code" for _, _, t in r[3]}
        labels = {a: _label(a, a in drums) for a in targets | set(starts)}
        blocks = []
        for start, kind, end, _ in regions:
            if kind == "code":
                ops = _decode(s, start, end, labels)
                blocks.append(Block("code", ops))
            else:
                blocks.append(Block(kind, data=s[start:end], label=labels.get(start)))
        missing = targets - _addresses(blocks, body)
        if missing:
            raise AkaoError(f"song {sid}: jump into the middle of an instruction at {min(missing):#x}")
        return cls(sid, reverb, b[10:16], mask, [labels[a] for a in starts], blocks)

    # -- writing ----------------------------------------------------------
    def encode(self) -> bytes:
        n = len(self.channels)
        if self.mask.bit_count() != n:
            raise AkaoError(f"song {self.id}: {n} channels but mask {self.mask:#x}")
        where: dict[str, int] = {}
        pos = HEADER + 2 * n
        for blk in self.blocks:
            if blk.label:
                where[blk.label] = pos
            for o in blk.ops:
                if o.label:
                    where[o.label] = pos
                pos += o.size
            if blk.kind != "code":
                pos += len(blk.data)
        size = pos
        if size - 0x10 > 0xFFFF:
            raise AkaoError(f"song {self.id}: {size} bytes is too long")
        out = bytearray(MAGIC + struct.pack("<HHH", self.id, size - 0x10, self.reverb) + self.stamp
                        + struct.pack("<I", self.mask))
        for i, lab in enumerate(self.channels):
            out += struct.pack("<H", where[lab] - (HEADER + 2 * i + 2))
        for blk in self.blocks:
            if blk.kind != "code":
                out += blk.data
                continue
            for o in blk.ops:
                args = bytearray(o.args)
                if o.target is not None:
                    if o.target not in where:
                        raise AkaoError(f"song {self.id}: no label {o.target}")
                    rel = where[o.target] - (len(out) + o.size)
                    struct.pack_into("<h", args, TARGET[o.code], rel)
                out.append(o.code)
                out += args
        return bytes(out)

    # -- reading the music --------------------------------------------------
    def code(self) -> list[Op]:
        return [o for blk in self.blocks if blk.kind == "code" for o in blk.ops]

    def tempo(self) -> int | None:
        return next((o.value() for o in self.code() if o.code == 0xE8), None)

    def timeline(self, channel: int, limit: int = 20000) -> Timeline:
        return Timeline.walk(self, channel, limit)

    def seconds(self) -> float:
        """Approximate length: to the end (or loop point) of the longest channel,
        following tempo changes from every channel (tempo fades are ignored)."""
        lines = [self.timeline(i) for i in range(len(self.channels))]
        end = max(t.ticks for t in lines)
        changes = sorted({c for t in lines for c in t.tempo})
        if not changes:
            return 0.0
        total, tick, value = 0.0, 0, changes[0][1]
        for at, v in changes + [(end, 0)]:
            at = min(at, end)
            if at > tick and value:
                total += (at - tick) / PPQN * 60 / bpm(value)
                tick = at
            value = v or value
        return total


def bpm(tempo: int) -> float:
    """vgmtrans' FF7 tempo formula (timer 0x43D1 at 33.8688 MHz / 8, 48 ticks per quarter)."""
    if not tempo:
        return 0.0
    return 60.0 / (PPQN * (65536.0 / tempo) * (0x43D1 / (33868800.0 / 8)))


def _label(addr: int, drum: bool) -> str:
    return f"{'kit' if drum else 'L'}{addr:04x}"


def _addresses(blocks: list[Block], pos: int) -> set[int]:
    seen = set()
    for blk in blocks:
        if blk.kind != "code":
            seen.add(pos)
            pos += len(blk.data)
            continue
        for o in blk.ops:
            seen.add(pos)
            pos += o.size
    return seen


def _scan(s: bytes, start: int, end: int) -> tuple[int, list[tuple[int, int, int]], int | None]:
    """Walk instructions from start to end: (where they stop, [(opcode, addr, target)], where
    the last stop instruction ends). Stops early on an unknown opcode."""
    p, jumps, last_stop = start, [], None
    while p < end:
        op = s[p]
        if op < 0x9A:
            p += 1
            continue
        if op not in OPS:
            break
        n = OPS[op][1]
        if p + 1 + n > end:
            break
        if op in TARGET:
            rel = struct.unpack_from("<h", s, p + 1 + TARGET[op])[0]
            jumps.append((op, p, p + 1 + n + rel))
        p += 1 + n
        if op in STOPS:
            last_stop = p
    return p, jumps, last_stop


def _regions(s: bytes, body: int, starts: list[int], drums: set[int]):
    """Split the body at channel starts and drum kits: [(start, kind, end, jumps)]."""
    marks = sorted(set(starts) | drums)
    regions = []
    if marks[0] > body:
        regions.append((body, "data", marks[0], []))
    for i, a in enumerate(marks):
        end = marks[i + 1] if i + 1 < len(marks) else len(s)
        if a in drums and a not in starts:
            kit = min(end, a + DRUM_KIT)
            regions.append((a, "drums", kit, []))
            if kit < end:
                regions.append((kit, "data", end, []))
            continue
        stop, jumps, last_stop = _scan(s, a, end)
        # bytes after the channel's last stop instruction that nothing jumps to
        # (padding, or a drum kit we have not met yet) are not code
        if last_stop and last_stop < stop and not [t for _, _, t in jumps if t >= last_stop]:
            stop = last_stop
        elif stop < end and stop == a:
            raise AkaoError(f"unknown opcode {s[stop]:#x} at {stop:#x}")
        if stop < end:
            stop, jumps, _ = _scan(s, a, stop)
        regions.append((a, "code", stop, jumps))
        if stop < end:
            regions.append((stop, "data", end, []))
    return regions


def _decode(s: bytes, start: int, end: int, labels: dict[int, str]) -> list[Op]:
    ops, p = [], start
    while p < end:
        op = s[p]
        n = OPS[op][1] if op >= 0x9A else 0
        o = Op(op, s[p + 1:p + 1 + n], label=labels.get(p))
        if op in TARGET:
            rel = struct.unpack_from("<h", s, p + 1 + TARGET[op])[0]
            o.target = labels[p + 1 + n + rel]
        ops.append(o)
        p += 1 + n
    return ops


# -- timing ------------------------------------------------------------------
@dataclass
class Event:
    tick: int
    length: int
    kind: str                   # "note" | "tie" | "rest"
    key: int | None             # MIDI-style key (octave * 12 + note), notes only
    op: Op
    instrument: int | None = None   # A1/F2 instrument, or None in drum mode
    drum: bool = False              # played through the drum kit (EC): key % 12 picks the entry


@dataclass
class Timeline:
    events: list[Event]
    ticks: int                  # where the channel ends (or loops)
    loop: int | None            # tick the channel loops back to, if it loops
    tempo: list[tuple[int, int]]

    @classmethod
    def walk(cls, song: Song, channel: int, limit: int = 20000) -> Timeline:
        """Follow one channel's control flow: loops (C8/C9/F0/F1), jumps and length overrides."""
        flat = song.code()
        index = {o.label: i for i, o in enumerate(flat) if o.label}
        i = index[song.channels[channel]]
        tick, octave, fixed, once = 0, 4, 0, 0
        instrument, drum = None, False
        stack: list[list[int]] = []         # [return index, count]
        events, tempo, seen = [], [], {}
        steps = 0
        while i < len(flat) and steps < limit:
            steps += 1
            seen.setdefault(i, tick)
            o = flat[i]
            c = o.code
            if c < 0x9A:
                length = once or fixed or o.length
                once = 0
                kind = "note" if c // 11 < TIE else ("tie" if c // 11 == TIE else "rest")
                events.append(Event(tick, length, kind, octave * 12 + c // 11 if kind == "note" else None, o,
                                    instrument, drum))
                tick += length
            elif c == 0xA0:
                return cls(events, tick, None, tempo)
            elif c in (0xA1, 0xF2):
                instrument = o.args[0]
            elif c == 0xEC:
                drum = True
            elif c == 0xED:
                drum = False
            elif c == 0xA5:
                octave = o.args[0]
            elif c == 0xA6:
                octave += 1
            elif c == 0xA7:
                octave -= 1
            elif c == 0xA2:
                once = o.args[0]
            elif c == 0xDC:
                fixed = o.args[0]
            elif c == 0xE8:
                tempo.append((tick, o.value()))
            elif c == 0xC8:
                stack.append([i + 1, 0])
            elif c == 0xC9 and stack:
                stack[-1][1] += 1
                if stack[-1][1] < (o.args[0] or 256):
                    i = stack[-1][0]
                    continue
                stack.pop()
            elif c == 0xCA and stack:
                return cls(events, tick, seen.get(stack[-1][0], tick), tempo)
            elif c in (0xF0, 0xF1) and stack:
                if stack[-1][1] + 1 == o.args[0]:
                    if c == 0xF1:
                        stack.pop()
                    i = index[o.target]
                    continue
            elif c == 0xEE:
                j = index[o.target]
                if j <= i and j in seen:
                    return cls(events, tick, seen[j], tempo)
                i = j
                continue
            i += 1
        return cls(events, tick, None, tempo)


# -- finding songs on a disc ----------------------------------------------------
FOLDERS = ("FIELD/", "WORLD/", "ENEMY6/", "MOVIE/", "MINI/", "BATTLE/", "SOUND/")


@dataclass
class Place:
    path: str                   # disc file
    packing: str                # "" raw bytes, "lzss"/"gzip" the whole file, "lzss@0x..." an LZSS chunk in it
    offset: int                 # where the sequence starts in the (unpacked) buffer
    size: int


def containers(data: bytes) -> Iterator[tuple[str, bytes]]:
    """The buffers of a disc file that can hold sequences: the whole file decompressed
    if it is compressed, else the raw bytes plus any LZSS chunks that start with a sequence
    (MINI/CHOCOBO.DAT, XBIN2.BIN, ...: u32 size, flag byte, then "AKAO" as literals)."""
    for off in (0, 8):
        if data[off:off + 2] == b"\x1f\x8b":
            try:
                yield "gzip", zlib.decompressobj(31).decompress(data[off:])
                return
            except zlib.error:
                pass
    size = int.from_bytes(data[:4], "little") if len(data) >= 8 else 0
    rebuilt = 0 < size <= len(data) - 4 and not any(data[4 + size:])   # recompressed, file kept its old size
    if lzss.looks_compressed(data) or rebuilt:
        try:
            raw = lzss.decompress(data)
        except ValueError:
            raw = b""
        if raw:
            yield "lzss", raw
            return
    yield "", data
    for m in re.finditer(re.escape(MAGIC), data):
        h = m.start()
        if h < 5 or not data[h - 1] & 1:
            continue
        size = int.from_bytes(data[h - 5:h - 1], "little")
        if not 0 < size <= len(data) - (h - 1):
            continue
        try:
            raw = lzss.decompress(data[h - 5:])
        except ValueError:
            continue
        if raw[:4] == MAGIC:
            yield f"lzss@{h - 5:#x}", raw


def songs_in(buf: bytes) -> Iterator[tuple[int, Song]]:
    for m in re.finditer(re.escape(MAGIC), buf):
        try:
            yield m.start(), Song.parse(buf, m.start())
        except AkaoError:
            continue


def find(disc) -> Iterator[tuple[Place, Song]]:
    """Every AKAO sequence on a disc (fs7.disc.Disc), with where it is stored."""
    for e in sorted(disc.iso.entries(), key=lambda e: e.path):
        if not e.path.startswith(FOLDERS) or e.path.endswith((".MOV", ".STR")) or e.is_form2:
            continue
        data = disc.read(e.path)          # what the build wrote so far, a move still to place included (T492)
        for packing, buf in containers(data):
            for off, song in songs_in(buf):
                yield Place(e.path, packing, off, 0x10 + struct.unpack_from("<H", buf, off + 6)[0]), song


# -- text dump -------------------------------------------------------------------
def describe(o: Op, octave: int | None = None) -> str:
    c = o.code
    if c < 0x9A:
        n = c // 11
        what = "tie" if n == TIE else "rest" if n == REST else (
            f"{NOTES[n]}{octave}" if octave is not None else NOTES[n])
        return f"{what:5} {o.length}"
    name = OPS[c][0]
    if o.target is not None:
        extra = f" x{o.args[0]}" if TARGET[c] else ""
        return f"{name}{extra} -> {o.target}"
    if c == 0xE8:
        return f"tempo {o.value()} (~{bpm(o.value()):.0f} bpm)"
    if c == 0xFD:
        return f"time_signature {o.args[0]} ticks/beat, {o.args[1]} beats/bar"
    if c == 0xFE:
        return f"measure {o.value()}"
    if not o.args:
        return name
    return f"{name} {' '.join(str(a) for a in o.args)}"


def dump(song: Song) -> str:
    """Readable listing: header, then every block with addresses and labels."""
    t0 = [song.timeline(i) for i in range(len(song.channels))]
    lines = [f"song {song.id}  {KNOWN.get(song.id, '')}".rstrip(),
             (f"  reverb type {song.reverb}, stamp {song.stamp.hex()}, mask {song.mask:#010x}, "
              f"{len(song.channels)} channels, {len(song.encode())} bytes")]
    if song.tempo():
        lines.append(f"  tempo {song.tempo()} (~{bpm(song.tempo()):.0f} bpm)")
    for i, (lab, t) in enumerate(zip(song.channels, t0)):
        loop = f", loops to {t.loop}" if t.loop is not None else ""
        lines.append(f"  channel {i:2} at {lab}: {t.ticks} ticks ({t.ticks / PPQN:.0f} beats){loop}")
    starts = {lab: i for i, lab in enumerate(song.channels)}
    pos = HEADER + 2 * len(song.channels)
    octave = None
    for blk in song.blocks:
        if blk.kind != "code":
            lines.append("")
            lines.append(f"{pos:04x} {blk.kind} {blk.label or ''}: {blk.data.hex(' ')}")
            pos += len(blk.data)
            continue
        for o in blk.ops:
            if o.label in starts:
                lines.append("")
                lines.append(f"; channel {starts[o.label]}")
                octave = None
            if o.code == 0xA5:
                octave = o.args[0]
            elif o.code in (0xA6, 0xA7) and octave is not None:
                octave += 1 if o.code == 0xA6 else -1
            label = f"{o.label}:" if o.label else ""
            lines.append(f"{pos:04x} {label:9} {describe(o, octave)}")
            pos += o.size
    return "\n".join(lines) + "\n"

"""Field-script hooks that play a music sting, then put the map's music back.

`mod/music/hooks.toml` lists the hooks (docs/MUSIC.md, "Where the riffs
go"); the build applies them to the maps after the dialog edits.

How FF7 does it (docs/FORMATS.md, "Field music"): MUSIC (0xF0 i) plays entry
i of the map's AKAO table and keeps playing it across maps until another
MUSIC asks for a different song. The inns play song 58 with MUSIC, WAIT for
it to end, then issue the map's own MUSIC again, copying the map's entry
logic (e.g. JUNINN: `IFSW moment >= 1008 { MUSIC 0 } else { MUSIC 1 }`).

A hook does the same without stopping the scene it sits in:

* the cue's AKAO sequence is appended to the map's AKAO table once
  (`FieldDat.add_akao`);
* the map gets one extra, model-less entity (`HELPER`, appended after the
  others so no entity index moves) whose script 0 is `RET RET` and whose
  script k is `AKAO music volume 127; MUSIC cue; WAIT length; <resume>; RET`;
* at the anchor, `REQ helper, k` (3 bytes) is inserted: an asynchronous
  request, so the anchored script carries on while the sting plays. A
  request made while the helper is still busy is dropped (a sting never
  restarts itself).

<resume> is the code that picks the music again: the last MUSIC before the
anchor in the same script, else a copy of the map's entry music block
(script 0's MUSIC instructions with the IF/JMPF that choose between them),
else what the hook says (`resume = <song id>` or "none").

Inserting code moves everything after it, so every jump that crosses the
insertion (dialog.jump_target), every script entry point, the string table
offset and the AKAO offsets are rewritten; the code area is padded with RETs
so section 1 stays word aligned. Maps without hooks are not touched.

Anchors (`at`), robust to dialog rewrites because dialog ids and opcodes
don't change when text does:

    "start"                       the script's first instruction
    "before|after OP [ARG] [#N]"  the instruction OP (mnemonic or 0xNN) in that
                                  script; ARG matches MESSAGE/ASK's dialog id or
                                  any other op's first argument byte; #N picks
                                  the Nth match (1-based) when there are several

e.g. "after message 13" = right after the player closes dialog line 13,
"before mapjump" = just before the map changes ("before message N" goes in
front of the WINDOW that opens line N). An anchor that matches no
instruction, or several without #N, is an error. `[save_points]` hooks script 5
of each listed map's save point LINE entity (found by its chime, `save_point`).

    uv run python -m fs7.fieldmusic show CHRIN_1B [ENTITY[.SCRIPT]]   # disassembly
    uv run python -m fs7.fieldmusic plan                              # resolve every hook
"""

from __future__ import annotations

import math
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import dialog
from .akao import Song
from .field import FieldDat, u16

HELPER = "fs7mus"        # the helper entity's name
SAVE_POINT = "save point"  # Hook.entity for "the map's save point LINE entity" (see save_point)
PRIORITY = 6             # REQ priority (the commonest in Square's scripts; script 0's main loop runs below it)
FPS = 30                 # field script frames per second (WAIT counts these)
TAIL = 10                # frames of WAIT after the cue's last note, for the release
MAX_ENTITIES = 48        # the most entities any original map has (BLIN63_1)
MAX_DAT = 77776          # the largest original field DAT (FRCYO); every map loads at 0x80114FE4

RET, REQ, JMPF, JMPFL, MUSIC, AKAO, WAIT = 0x00, 0x01, 0x10, 0x11, 0xF0, 0xF2, 0x24
IFS = range(0x14, 0x1A)  # IFUB IFUBL IFSW IFSWL IFUW IFUWL
SAFE = {MUSIC, JMPF, JMPFL, 0x5F, 0xF6, 0xFC}   # may sit in a copied entry block: + NOP, BMUSC, FMUSC (settings)

OPNAMES = """
RET REQ REQSW REQEW PREQ PRQSW PRQEW RETTO JOIN SPLIT SPTYE GTPYE - - DSKCG SPECIAL
JMPF JMPFL JMPB JMPBL IFUB IFUBL IFSW IFSWL IFUW IFUWL - - - - - -
MINIGAME TUTOR BTMD2 BTRLD WAIT NFADE BLINK BGMOVIE KAWAI KAWIW PMOVA SLIP BGPDH BGSCR WCLS WSIZW
IFKEY IFKEYON IFKEYOFF UC PDIRA PTURA WSPCL WNUMB STTIM GOLDU GOLDD CHGLD HMPMAX1 HMPMAX2 MHMMX HMPMAX3
MESSAGE MPARA MPRA2 MPNAM - MPU - MPD ASK MENU MENU2 BTLTB - HPU - HPD
WINDOW WMOVE WMODE WREST WCLSE WROW GWCOL SWCOL STITM DLITM CKITM SMTRA DMTRA CMTRA SHAKE NOP
MAPJUMP SCRLO SCRLC SCRLA SCR2D SCRCC SCR2DC SCRLW SCR2DL MPDSP VWOFT FADE FADEW IDLCK LSTMP SCRLP
BATTLE BTLON BTLMD PGTDR GETPC PXYZI PLUS! PLUS2! MINUS! MINUS2! INC! INC2! DEC! DEC2! TLKON RDMSD
SETBYTE SETWORD BITON BITOFF BITXOR PLUS PLUS2 MINUS MINUS2 MUL MUL2 DIV DIV2 MOD MOD2 AND
AND2 OR OR2 XOR XOR2 INC INC2 DEC DEC2 RANDOM LBYTE HBYTE 2BYTE SETX GETX SEARCHX
PC CHAR DFANM ANIME1 VISI XYZI XYI XYZ MOVE CMOVE MOVA TURA ANIMW FMOVE ANIME2 ANIM!1
CANIM1 CANM!1 MSPED DIR TURNGEN TURN DIRA GETDIR GETAXY GETAI ANIM!2 CANIM2 CANM!2 ASPED - CC
JUMP AXYZI LADER OFST OFSTW TALKR SLIDR SOLID PRTYP PRTYM PRTYE IFPRTYQ IFMEMBQ MMBUD MMBLK MMBUK
LINE LINON MPJPO SLINE SIN COS TLKR2 SLDR2 PMJMP PMJMP2 AKAO2 FCFIX CCANM ANIMB TURNW MPPAL
BGON BGOFF BGROL BGROL2 BGCLR STPAL LDPAL CPPAL RTPAL ADPAL MPPAL2 STPLS LDPLS CPPAL2 RTPAL2 ADPAL2
MUSIC SOUND AKAO MUSVT MUSVM MULCK BMUSC CHMPH PMVIE MOVIE MVIEF MVCAM FMUSC CMUSC CHMST GAMEOVER
""".split()   # field opcode mnemonics (Q-Gears / ffrtt wiki names)
OPCODES = {n: i for i, n in enumerate(OPNAMES) if n != "-"}
assert len(OPNAMES) == 256


class HookError(ValueError):
    pass


@dataclass(frozen=True)
class Hook:
    map: str
    entity: str | int
    script: int
    cue: str
    at: str = "start"
    resume: str | int = "auto"     # "auto" | "none" | a song id in the map's AKAO table
    moment: str = ""               # the FF7 moment, for listings
    volume: int | str = 127        # music volume set before the cue (0-127), or "keep"

    def where(self) -> str:
        return f"{self.map} {self.entity}.{self.script} {self.at}"


KEYS = {"map", "entity", "script", "cue", "at", "resume", "moment", "volume"}


def _check_options(where: str, resume, volume) -> None:
    if not (resume in ("auto", "none") or isinstance(resume, int)):
        raise HookError(f"{where}: resume must be 'auto', 'none' or a song id")
    if not (volume == "keep" or isinstance(volume, int) and 0 <= volume <= 127):
        raise HookError(f"{where}: volume must be 0-127 or 'keep'")


def load(path: Path) -> list[Hook]:
    """mod/music/hooks.toml -> hooks (checked for shape, not against a disc).
    `[save_points]` (cue, maps) expands to one hook per map, on its save
    point's LINE entity script 5 (`save_point`)."""
    data = tomllib.loads(path.read_text())
    out = []
    for i, h in enumerate(data.get("hook", [])):
        where = f"{path.name} hook {i + 1}"
        unknown = set(h) - KEYS
        missing = {"map", "entity", "script", "cue"} - set(h)
        if unknown or missing:
            raise HookError(f"{where}: " + "; ".join(
                ([f"unknown keys {sorted(unknown)}"] if unknown else [])
                + ([f"missing {sorted(missing)}"] if missing else [])))
        _check_options(where, h.get("resume", "auto"), h.get("volume", 127))
        out.append(Hook(h["map"].upper(), h["entity"], int(h["script"]), h["cue"], h.get("at", "start"),
                        h.get("resume", "auto"), h.get("moment", ""), h.get("volume", 127)))
    sp = data.get("save_points")
    if sp:
        unknown = set(sp) - {"cue", "maps", "at", "volume", "moment"}
        if unknown or "cue" not in sp or "maps" not in sp:
            raise HookError(f"{path.name} [save_points]: needs cue and maps (unknown keys {sorted(unknown)})")
        _check_options(f"{path.name} [save_points]", "auto", sp.get("volume", 127))
        for name in sp["maps"]:
            out.append(Hook(name.upper(), SAVE_POINT, 5, sp["cue"], sp.get("at", "start"), "auto",
                            sp.get("moment", "touching the save point"), sp.get("volume", 127)))
    seen = set()
    for h in out:
        key = (h.map, h.entity, h.script, h.at)
        if key in seen:
            raise HookError(f"{path.name}: two hooks at {h.where()}")
        seen.add(key)
    return out


# -- reading a map's scripts ----------------------------------------------------
def _entry_table(s: bytes) -> int:
    return 32 + 8 * s[2] + 4 * u16(s, 6)


def entry_points(s: bytes) -> list[list[int]]:
    t = _entry_table(s)
    return [[u16(s, t + 64 * e + 2 * k) for k in range(32)] for e in range(s[2])]


def decoded(s: bytes) -> list[tuple[int, int, list[int]]]:
    """(start, end, instruction offsets) of every script; raises if one doesn't decode."""
    out = []
    for a, b in dialog.script_ranges(s):
        ins = dialog.disassemble(s, a, b)
        if ins is None:
            raise HookError(f"script at {a:#x} does not decode; can't move code around it")
        out.append((a, b, ins))
    return out


def script_span(f: FieldDat, entity: int, slot: int) -> tuple[int, int, list[int]]:
    """(start, end, instructions) of one entity script."""
    s = f.script
    ptrs = entry_points(s)[entity]
    if slot and ptrs[slot] == ptrs[slot - 1]:
        raise HookError(f"{f.entity_names[entity]} has no script {slot} (unused slot)")
    for a, b, ins in decoded(s):
        if a == ptrs[slot]:
            return a, b, ins
    raise HookError(f"{f.entity_names[entity]} script {slot} not found")


def save_point(f: FieldDat) -> int:
    """The save point's LINE entity: script 0 starts with LINE, script 5 ("go
    once": the player steps into the line) plays the save chime, sound 0x167
    (SOUND 00 67 01 or AKAO 0x28-0x2B with 0x167), and enables [SAVE] in the
    menu. 45 maps on disc 1 have one; the final dungeon's (LAS*) differ."""
    s = f.script
    ranges = {a: ins for a, _, ins in decoded(s)}
    hits = []
    for e, ptrs in enumerate(entry_points(s)):
        if s[ptrs[0]] != 0xD0 or ptrs[5] == ptrs[4] or ptrs[5] not in ranges:
            continue
        for o in ranges[ptrs[5]]:
            if (s[o] == 0xF1 and s[o + 2:o + 4] == b"\x67\x01"
                    or s[o] in (AKAO, 0xDA) and 0x28 <= s[o + 4] <= 0x2B and s[o + 6:o + 8] == b"\x67\x01"):
                hits.append(e)
                break
    if len(hits) != 1:
        raise HookError(f"{len(hits)} save point LINE entities (script 5 playing sound 0x167)")
    return hits[0]


def entity_index(f: FieldDat, entity: str | int) -> int:
    names = f.entity_names
    if entity == SAVE_POINT:
        return save_point(f)
    if isinstance(entity, int):
        if not 0 <= entity < len(names):
            raise HookError(f"no entity {entity} (has {len(names)})")
        return entity
    hits = [i for i, n in enumerate(names) if n == entity]
    if len(hits) != 1:
        raise HookError(f"entity {entity!r} matches {len(hits)} entities"
                        + ("; give its index" if hits else f" (entities: {names})"))
    return hits[0]


def songs(f: FieldDat) -> list[int | None]:
    """Song id of each AKAO table entry (None for tutorial blocks)."""
    return [u16(b, 4) if b[:4] == b"AKAO" else None for b in f.akao_blocks()]


def _arg(s: bytes, o: int) -> int | None:
    op = s[o]
    if op == dialog.MESSAGE:
        return s[o + 2]
    if op == dialog.ASK:
        return s[o + 3]
    return s[o + 1] if dialog.instruction_length(s, o) > 1 else None


# -- anchors -------------------------------------------------------------------
def resolve(f: FieldDat, hook: Hook) -> tuple[int, bool, int, int]:
    """(offset to insert at, pre, entity, script start). `pre`: jumps and entry
    points aimed at that offset run the inserted code ("start"/"before");
    otherwise they skip it ("after": only the anchor's own path runs it)."""
    try:
        e = entity_index(f, hook.entity)
        a, b, ins = script_span(f, e, hook.script)
    except HookError as err:
        raise HookError(f"{hook.where()}: {err}") from None
    s = f.script
    words = hook.at.split()
    if words == ["start"]:
        return a, True, e, a
    if len(words) < 2 or words[0] not in ("before", "after"):
        raise HookError(f"{hook.where()}: anchor must be 'start' or 'before|after OP [ARG] [#N]'")
    mode, opname, rest = words[0], words[1], words[2:]
    nth = None
    if rest and rest[-1].startswith("#"):
        nth = int(rest.pop()[1:])
    arg = int(rest[0], 0) if rest else None
    if len(rest) > 1:
        raise HookError(f"{hook.where()}: too many words in the anchor")
    try:
        op = int(opname, 16) if opname.lower().startswith("0x") else OPCODES[opname.upper()]
    except KeyError:
        raise HookError(f"{hook.where()}: unknown opcode {opname!r}") from None
    hits = [o for o in ins if s[o] == op and (arg is None or _arg(s, o) == arg)]
    if nth is not None:
        if not 1 <= nth <= len(hits):
            raise HookError(f"{hook.where()}: only {len(hits)} matches, no #{nth}")
        hits = [hits[nth - 1]]
    if len(hits) != 1:
        found = ", ".join(f"{o:#x}" for o in hits) or "none"
        raise HookError(f"{hook.where()}: anchor matches {len(hits)} instructions ({found}); "
                        "make it unique (an argument or #N)")
    o = hits[0]
    if op == 0xFD or (o - 6 in ins and s[o - 6] == 0xFD):
        raise HookError(f"{hook.where()}: CMUSC's length is uncertain (dialog.py reads 6 bytes, the "
                        "wiki 8; every one is followed by 00 00); anchor elsewhere")
    if mode == "before":
        i = ins.index(o)
        if op in (dialog.MESSAGE, dialog.ASK) and i and s[ins[i - 1]] in (dialog.WINDOW, dialog.WSIZW):
            win = s[o + 1] if op == dialog.MESSAGE else s[o + 2]
            jumped = any(dialog.jump_target(s, j) == o for j in ins)
            if s[ins[i - 1] + 1] == win and not jumped:
                o = ins[i - 1]        # keep the WINDOW and its MESSAGE together (dialog.py resizes pairs)
        return o, True, e, a
    end = o + dialog.instruction_length(s, o)
    if op in (RET, 0x12, 0x13, JMPF, JMPFL, 0x07) or end >= b:
        raise HookError(f"{hook.where()}: nothing runs after that instruction")
    return end, False, e, a


# -- what puts the music back ---------------------------------------------------
def entry_music(f: FieldDat) -> bytes:
    """The map's own music choice as a copyable block: the MUSIC instructions
    of script 0 (init and main) plus the IF/JMPF around them, closed under
    jumps. Raises when script 0 has none, or mixes them with other code."""
    s = f.script
    ranges = {a: (b, ins) for a, b, ins in decoded(s)}
    found = []
    for e, ptrs in enumerate(entry_points(s)):
        b, ins = ranges.get(ptrs[0], (0, []))
        if any(s[o] == MUSIC for o in ins):
            found.append((e, ins, b))
    if not found:
        raise HookError("script 0 plays no music (the map keeps the previous "
                        "map's); give the hook resume = <song id> or 'none'")
    if len(found) > 1:
        raise HookError("music chosen in several entities "
                        f"({[f.entity_names[e] for e, _, _ in found]}); give resume = <song id>")
    e, ins, end = found[0]
    at = {o: i for i, o in enumerate(ins)}
    music = [i for i, o in enumerate(ins) if s[o] == MUSIC]
    lo, hi = music[0], music[-1] + 1               # instruction index range [lo, hi)
    changed = True
    while changed:
        changed = False
        start, stop = ins[lo], (ins[hi] if hi < len(ins) else end)
        for i, o in enumerate(ins):
            t = dialog.jump_target(s, o)
            if t is None:
                continue
            if lo <= i < hi and not start <= t <= stop:        # jumps out of the block: take more
                lo, hi = min(lo, at.get(t, lo)), max(hi, at.get(t, len(ins)))
            elif i < lo and start < t <= stop:                  # an IF before it that lands inside
                lo = i
            elif i >= hi and start <= t < stop:                 # a loop back into it
                hi = i + 1
            else:
                continue
            changed = True
            break
    stop = ins[hi] if hi < len(ins) else end
    bad = [o for o in ins[lo:hi] if s[o] not in SAFE and s[o] not in IFS]
    if bad:
        raise HookError("entry music is mixed with other code "
                        f"({', '.join(sorted({OPNAMES[s[o]] for o in bad}))}); give resume = <song id>")
    return bytes(s[ins[lo]:stop])


def resume_code(f: FieldDat, hook: Hook, at: int, script_start: int) -> bytes:
    if hook.resume == "none":
        return b""
    if isinstance(hook.resume, int):
        ids = songs(f)
        if ids.count(hook.resume) != 1:
            raise HookError(f"{hook.where()}: resume song {hook.resume} is not (once) in the map's "
                            f"AKAO table {ids}")
        return bytes([MUSIC, ids.index(hook.resume)])
    s = f.script
    for a, b, ins in decoded(s):
        if a == script_start:
            before = [o for o in ins if o < at and s[o] == MUSIC]
            if before:
                return bytes(s[before[-1]:before[-1] + 2])
    try:
        return entry_music(f)
    except HookError as err:
        raise HookError(f"{hook.where()}: {err}") from None


def wait_frames(cue: bytes) -> int:
    return math.ceil(Song.parse(cue).seconds() * FPS) + TAIL


def helper_script(cue_index: int, frames: int, resume: bytes, volume: int | str = 127) -> bytes:
    """AKAO music volume (0xC0, at once); MUSIC cue; WAIT frames; resume; RET."""
    head = b"" if volume == "keep" else bytes([AKAO, 0, 0, 0, 0xC0, volume]) + bytes(8)
    return (head + bytes([MUSIC, cue_index, WAIT]) + min(frames, 0xFFFF).to_bytes(2, "little")
            + resume + bytes([RET]))


# -- moving code ---------------------------------------------------------------
def insert(f: FieldDat, inserts: list[tuple[int, bytes, bool]]) -> tuple[FieldDat, list[int]]:
    """Insert code at section 1 offsets inside the script area: (offset, code,
    pre). Fixes every jump crossing an insertion, the script entry points, the
    string table and AKAO offsets, and pads the code area with RETs so section 1
    stays word aligned. `pre` = jumps/entry points aimed at the offset run the
    new code (else they go past it). Returns (new map, where each insertion's
    code now starts, in the order given)."""
    s = f.script
    if not inserts:
        return f, []
    code_end = u16(s, 4)
    table = _entry_table(s)
    if any(not table + 64 * s[2] <= p <= code_end for p, _, _ in inserts):
        raise HookError("insertion outside the script area")
    # at one offset the "after" code goes first: the instruction before falls through
    # both, and jumps/entry points aimed there land on the "pre" code that follows
    order = sorted(range(len(inserts)), key=lambda i: (inserts[i][0], inserts[i][2]))
    inserts = [inserts[i] for i in order]
    total = sum(len(c) for _, c, _ in inserts)
    pad = -total % 4

    def moved(x: int, target: bool) -> int:
        """New offset of x: an instruction at x always moves past code inserted
        at x; a target/entry at x moves past it unless that insertion is `pre`."""
        d = 0
        for p, c, pre in inserts:
            if p < x or (p == x and not (target and pre)):
                d += len(c)
        return x + d

    out = bytearray(s)
    # rewrite jumps in place first (values only, same sizes), then splice
    for a, b, ins in decoded(s):
        for o in ins:
            t = dialog.jump_target(s, o)
            if t is None:
                continue
            no, nt = moved(o, False), moved(t, True)
            if s[o] in dialog._BACKWARD:
                size = dialog._BACKWARD[s[o]]
                value, at = no - nt, 1
            else:
                at, size = dialog._FORWARD[s[o]]
                value = nt - (no + at)
            if not 0 <= value < (1 << (8 * size)):
                raise HookError(f"the jump at {o:#x} would need {value} "
                                f"(doesn't fit {size} byte); pick another anchor")
            out[o + at:o + at + size] = value.to_bytes(size, "little")
    grow = total + pad
    for e in range(s[2]):
        for k in range(32):
            q = table + 64 * e + 2 * k
            v = u16(s, q)     # a few slots (SNW_W) point at the code's end: keep them there
            out[q:q + 2] = (v + grow if v >= code_end else moved(v, True)).to_bytes(2, "little")
    out[4:6] = (code_end + grow).to_bytes(2, "little")
    akao_table = 32 + 8 * s[2]
    for i in range(u16(s, 6)):
        q = akao_table + 4 * i
        out[q:q + 4] = (int.from_bytes(s[q:q + 4], "little") + grow).to_bytes(4, "little")
    spliced = bytearray()
    pos = 0
    placed = [0] * len(inserts)
    for i, (p, c, _) in zip(order, inserts):
        spliced += out[pos:p]
        placed[i] = len(spliced)
        spliced += c
        pos = p
    spliced += out[pos:code_end] + bytes(pad) + out[code_end:]
    return f._rebuild(bytes(spliced)), placed


def add_entity(f: FieldDat, name: str, scripts: list[bytes]) -> tuple[FieldDat, int]:
    """Append a model-less entity with `scripts` (script 0 first; the rest of its
    32 slots repeat the last one, as Square's unused slots do). Its code goes at
    the end of the script area. Returns (new map, entity index)."""
    s = f.script
    n = s[2]
    if n + 1 > MAX_ENTITIES:
        raise HookError(f"already {n} entities; no room for the music helper")
    if not 1 <= len(scripts) <= 32:
        raise HookError(f"{len(scripts)} helper scripts (1-32)")
    akao_n = u16(s, 6)
    names_end = 32 + 8 * n
    table = names_end + 4 * akao_n
    entries_end = table + 64 * n
    code_end = u16(s, 4)
    shift = 8 + 64
    body = b"".join(scripts)
    pad = -(shift + len(body)) % 4
    grow = shift + len(body) + pad
    new_code = code_end + shift
    starts, pos = [], new_code
    for c in scripts:
        starts.append(pos)
        pos += len(c)
    slots = starts + [starts[-1]] * (32 - len(starts))
    head = bytearray(s[:names_end])
    head[2] = n + 1
    head[4:6] = (code_end + grow).to_bytes(2, "little")
    akao = bytearray(s[names_end:table])
    for i in range(akao_n):
        akao[4 * i:4 * i + 4] = (int.from_bytes(akao[4 * i:4 * i + 4], "little") + grow).to_bytes(4, "little")
    entries = bytearray(s[table:entries_end])
    for k in range(0, len(entries), 2):
        v = u16(entries, k)
        entries[k:k + 2] = (v + (grow if v >= code_end else shift)).to_bytes(2, "little")
    entries += b"".join(v.to_bytes(2, "little") for v in slots)
    s1 = (bytes(head) + name.encode("ascii")[:8].ljust(8, b"\0") + bytes(akao) + bytes(entries)
          + s[entries_end:code_end] + body + bytes(pad) + s[code_end:])
    return f._rebuild(s1), n


# -- applying hooks --------------------------------------------------------------
@dataclass
class Applied:
    """What `apply` did to one map (for the build log and the tests)."""
    map: str
    cues: dict[str, int] = field(default_factory=dict)          # cue -> AKAO table index
    helper: int = -1                                             # helper entity index
    sites: list[tuple[Hook, int, int]] = field(default_factory=list)   # hook, offset (final), helper script


def apply(f: FieldDat, hooks: list[Hook], cues: dict[str, bytes]) -> tuple[FieldDat, Applied]:
    """Apply every hook of one map (all with the same `map`). `cues`: cue name ->
    AKAO sequence bytes. Raises HookError, naming the map, when anything is off."""
    if not hooks:
        return f, Applied(f.map_name)
    name = hooks[0].map
    try:
        return _apply(f, hooks, cues, Applied(name))
    except HookError as err:
        raise HookError(str(err) if str(err).startswith(name) else f"{name}: {err}") from None


def _apply(f: FieldDat, hooks: list[Hook], cues: dict[str, bytes], info: Applied) -> tuple[FieldDat, Applied]:
    if any(h.map != info.map for h in hooks):
        raise HookError("hooks for several maps")
    if HELPER in f.entity_names:
        raise HookError("hooks already applied")
    for h in hooks:
        if h.cue not in cues:
            raise HookError(f"{h.where()}: no compiled cue {h.cue!r} (have {sorted(cues)})")
    # resolve everything on the map as it is, before anything moves
    resumes = []
    for h in hooks:
        at, _, _, start = resolve(f, h)
        resumes.append(resume_code(f, h, at, start))
    original_ids = songs(f)
    for name in dict.fromkeys(h.cue for h in hooks):
        blob = cues[name]
        if blob[:4] != b"AKAO" or len(blob) % 4:
            raise HookError(f"cue {name}: not an AKAO sequence padded to 4 bytes")
        if u16(blob, 4) in original_ids:
            raise HookError(f"cue {name}'s song id {u16(blob, 4)} is already in the map's table")
        f, info.cues[name] = f.add_akao(blob)
    scripts = [bytes([RET, RET])]
    which: dict[tuple, int] = {}
    slots = []
    for h, resume in zip(hooks, resumes):
        key = (h.cue, resume, h.volume)
        if key not in which:
            which[key] = len(scripts)
            scripts.append(helper_script(info.cues[h.cue], wait_frames(cues[h.cue]), resume, h.volume))
        slots.append(which[key])
    f, info.helper = add_entity(f, HELPER, scripts)
    inserts = []
    for h, k in zip(hooks, slots):
        at, pre, _, _ = resolve(f, h)      # same entity and script, at its moved offset
        inserts.append((at, bytes([REQ, info.helper, (PRIORITY << 5) | k]), pre))
    f, placed = insert(f, inserts)
    info.sites = list(zip(hooks, placed, slots))
    if len(f.raw) > MAX_DAT:
        raise HookError(f"{len(f.raw)} bytes with its cues, more than the largest "
                        f"original map ({MAX_DAT}); use a shorter cue")
    return f, info


def by_map(hooks: list[Hook]) -> dict[str, list[Hook]]:
    out: dict[str, list[Hook]] = {}
    for h in hooks:
        out.setdefault(h.map, []).append(h)
    return out


# -- checks and listings ---------------------------------------------------------
def check(f: FieldDat) -> list[str]:
    """Problems with a map's scripts: a script that doesn't decode to its end,
    or a jump that misses every instruction of its script."""
    s = f.script
    out = []
    for a, b, ins in ((a, b, dialog.disassemble(s, a, b)) for a, b in dialog.script_ranges(s)):
        if ins is None:
            out.append(f"script {a:#x}-{b:#x} does not decode")
            continue
        land = set(ins) | {b}
        for o in ins:
            t = dialog.jump_target(s, o)
            if t is not None and t not in land:
                out.append(f"jump at {o:#x} lands at {t:#x}, not on an instruction")
    return out


def listing(f: FieldDat, only: str | None = None, name: str = "") -> str:
    """Readable disassembly (entity, script slot, offsets, mnemonics, dialog text)."""
    from . import text
    s = f.script
    strings = f.strings()
    ids = songs(f)
    ranges = {a: (b, ins) for a, b, ins in decoded(s)}
    lines = [f"{name or f.map_name}: {len(f.entity_names)} entities, AKAO table {ids}, {len(f.raw)} bytes"]
    for e, ptrs in enumerate(entry_points(s)):
        name = f.entity_names[e]
        for k, p in enumerate(ptrs):
            if k and p == ptrs[k - 1]:
                continue
            if only and only not in (name, str(e), f"{name}.{k}", f"{e}.{k}"):
                continue
            if p not in ranges:
                lines.append(f"-- {e} {name} script {k} @ {p:#x}: empty (points at the string table)")
                continue
            b, ins = ranges[p]
            lines.append(f"-- {e} {name} script {k} @ {p:#x}")
            for o in ins:
                n = dialog.instruction_length(s, o)
                op = s[o]
                note = ""
                if op in (dialog.MESSAGE, dialog.ASK) and _arg(s, o) < len(strings):
                    line = text.decode(strings[_arg(s, o)], stop_at_end=False)
                    note = f"  ## {_arg(s, o)}: " + line.replace("\n", " / ")[:72]
                t = dialog.jump_target(s, o)
                if t is not None:
                    note += f"  -> {t:#x}"
                if op == MUSIC and s[o + 1] < len(ids):
                    note += f"  (song {ids[s[o + 1]]})"
                lines.append(f"  {o:#06x} {OPNAMES[op]:8} {s[o + 1:o + n].hex(' ')}{note}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse
    from . import config
    from .disc import Disc
    p = argparse.ArgumentParser(prog="python -m fs7.fieldmusic", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sh = sub.add_parser("show", help="disassemble a map's scripts")
    sh.add_argument("map")
    sh.add_argument("only", nargs="?", help="ENTITY or ENTITY.SCRIPT (name or index)")
    sub.add_parser("plan", help="resolve every hook in mod/music/hooks.toml against base disc 1")
    p.add_argument("--disc", type=int, default=1)
    a = p.parse_args(argv)
    disc = Disc.open(config.base_bin(a.disc))
    try:
        if a.cmd == "show":
            print(listing(FieldDat.from_file(disc.read(f"FIELD/{a.map.upper()}.DAT")), a.only, a.map.upper()), end="")
            return 0
        hooks = load(config.MOD / "music" / "hooks.toml")
        bad = 0
        for name, hs in sorted(by_map(hooks).items()):
            f = FieldDat.from_file(disc.read(f"FIELD/{name}.DAT"))
            for h in hs:
                try:
                    at, pre, e, start = resolve(f, h)
                    resume = resume_code(f, h, at, start)
                    what = "nothing" if not resume else resume.hex(" ")
                    print(f"{h.where():44} {h.cue:18} at {at:#06x}{'' if pre else ' (after)'}, resume: {what}")
                except HookError as err:
                    bad += 1
                    print(f"{h.where():44} {h.cue:18} ERROR {err}")
        return 1 if bad else 0
    finally:
        disc.close()


if __name__ == "__main__":
    sys.exit(main())

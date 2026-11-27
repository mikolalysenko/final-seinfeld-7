"""Story flags: the field variables scripts test, in the savemap and the
field's own temporary bank (T105).

    from fs7.emu import flags
    flags.set(m, {"moment": 669, "B3[0x83] bit 0": 1, "B1[0x50]": 3})
    flags.satisfy(m, ["moment == 669", "B3[0x83] bit on 2"])    # fs7.fieldmovie guard strings
    flags.get(m, "B6[0x0b]")

Field scripts name a variable by bank and offset (the operand's nibble and
byte: `IFSW 20 00 00 …` tests bank 2 offset 0x00, the game moment). Banks
pair up as byte/word views of the same 256 bytes; the offset is a byte offset
in both (word variables sit at any offset):

| Banks | Where | Saved |
| --- | --- | --- |
| 1 / 2 | savemap +0x0BA4 (B2[0x00] = the game moment) | yes |
| 3 / 4 | savemap +0x0CA4 | yes |
| 11 / 12 | savemap +0x0DA4 | yes |
| 13 / 14 | savemap +0x0EA4 | yes |
| 7 / 15 | savemap +0x0FA4 | yes |
| 5 / 6 | 0x80075E24, the field's temporary bank | no: scripts set them up as a map starts |

The savemap banks follow the community layout (`fs7.moviescene` reached
T050's movies with them); the temporary bank was found from ANCNT2's MVIEF
(T050) and checked on MD1_1, whose director keeps the leader's walkmesh
triangle in B6[0x00] and the triangle that starts its scene in B6[0x06]
(docs/FORMATS.md "RAM map"). Set temporary variables after the map has
loaded (its init scripts overwrite them).

`music_lock` is MULCK's flag (RAM 0x800716D4): the opening locks the music
as Bombing Mission starts and the reactor unlocks it, so from the `opening`
start every map's MUSIC (and every sting's) does nothing until it is cleared.
"""

from __future__ import annotations

import re

from . import ram as R

TEMP = 0x80075E24
BANKS = {1: (R.SAVEMAP + 0x0BA4, 1), 2: (R.SAVEMAP + 0x0BA4, 2), 3: (R.SAVEMAP + 0x0CA4, 1),
         4: (R.SAVEMAP + 0x0CA4, 2), 11: (R.SAVEMAP + 0x0DA4, 1), 12: (R.SAVEMAP + 0x0DA4, 2),
         13: (R.SAVEMAP + 0x0EA4, 1), 14: (R.SAVEMAP + 0x0EA4, 2), 7: (R.SAVEMAP + 0x0FA4, 1),
         15: (R.SAVEMAP + 0x0FA4, 2), 5: (TEMP, 1), 6: (TEMP, 2)}
ALIASES = {"moment": "B2[0x00]"}
MUSIC_LOCK = 0x800716D4          # u8: MULCK's flag. 1 = MUSIC does nothing (the opening sets it in
                                 # MD1STIN as Bombing Mission starts; NMKIN_1 clears it): found by bisecting RAM
RAW = {"music_lock": (MUSIC_LOCK, 1)}
_VAR = re.compile(r"B(\d+)\[(0x[0-9a-fA-F]+|\d+)\](?:\s+bit\s+(\d))?$")
_GUARD = re.compile(r"(\S+)\s+(==|!=|>=|<=|>|<|bit on|bit off|&)\s+(-?\d+|0x[0-9a-fA-F]+)$")


class FlagError(ValueError):
    pass


def parse(name: str) -> tuple[int, int, int, int | None]:
    """"B3[0x83]", "B3[0x83] bit 2", "moment" or "music_lock" -> (address, size, bank, bit)."""
    if name.strip().lower() in RAW:
        addr, size = RAW[name.strip().lower()]
        return addr, size, 0, None
    s = ALIASES.get(name.strip().lower(), name.strip())
    mm = _VAR.fullmatch(s)
    if not mm:
        raise FlagError(f"variable {name!r}: write B<bank>[<offset>] (e.g. B3[0x83]), "
                        "B<bank>[<offset>] bit <n>, moment or music_lock")
    bank, off = int(mm.group(1)), int(mm.group(2), 0)
    if bank not in BANKS:
        raise FlagError(f"variable {name!r}: no bank {bank} (banks {sorted(BANKS)})")
    if not 0 <= off < 256:
        raise FlagError(f"variable {name!r}: offset {off:#x} is past the bank's 256 bytes")
    base, size = BANKS[bank]
    return base + off, size, bank, int(mm.group(3)) if mm.group(3) is not None else None


def get(m, name: str) -> int:
    addr, size, _, bit = parse(name)
    v = int.from_bytes(m.read(addr, size), "little")
    return (v >> bit) & 1 if bit is not None else v


def put(m, name: str, value: int | bool) -> int:
    """Write one variable (or one bit of it). Returns the value now there."""
    addr, size, _, bit = parse(name)
    if bit is not None:
        old = m.u8(addr + bit // 8)
        b = bit % 8
        m.poke(addr + bit // 8, bytes([old | (1 << b) if value else old & ~(1 << b) & 0xFF]))
    else:
        value = int(value)
        if not -(1 << (8 * size - 1)) <= value < (1 << (8 * size)):
            raise FlagError(f"{name} = {value}: doesn't fit {size} byte(s)")
        m.poke(addr, (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
    return get(m, name)


def set(m, values: dict) -> dict:   # noqa: A001 (the verb is the API)
    """Write several: {"moment": 669, "B3[0x83] bit 0": 1}. Returns what reads back."""
    return {k: put(m, k, v) for k, v in values.items()}


def satisfy(m, guards: list[str]) -> dict:
    """Make fs7.fieldmovie guard strings hold ("moment == 669", "B1[0x50] >= 3",
    "B3[0x83] bit on 2", "B5[0x0b] & 4"). Returns {variable: value set}."""
    out = {}
    for g in guards:
        mm = _GUARD.fullmatch(g.strip())
        if not mm:
            raise FlagError(f"guard {g!r}: write VAR OP VALUE (OP one of == != > < >= <= & 'bit on' 'bit off')")
        var, op, v = mm.group(1), mm.group(2), int(mm.group(3), 0)
        if op in ("bit on", "bit off"):
            out[f"{var} bit {v}"] = put(m, f"{var} bit {v}", op == "bit on")
            continue
        cur = get(m, var)
        want = {"==": v, ">=": max(cur, v), ">": max(cur, v + 1), "<=": min(cur, v), "<": min(cur, v - 1),
                "!=": cur if cur != v else v + 1, "&": cur | v}[op]
        out[var] = put(m, var, want)
    return out


def holds(m, guard: str) -> bool:
    """Whether one guard string holds now."""
    mm = _GUARD.fullmatch(guard.strip())
    if not mm:
        raise FlagError(f"guard {guard!r}: write VAR OP VALUE")
    var, op, v = mm.group(1), mm.group(2), int(mm.group(3), 0)
    if op in ("bit on", "bit off"):
        return bool(get(m, f"{var} bit {v}")) == (op == "bit on")
    cur = get(m, var)
    return {"==": cur == v, "!=": cur != v, ">": cur > v, "<": cur < v, ">=": cur >= v, "<=": cur <= v,
            "&": bool(cur & v)}[op]

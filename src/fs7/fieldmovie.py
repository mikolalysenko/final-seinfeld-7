"""Field movie hooks: which maps play which movie, the movie frames their
scripts wait on, and the movie camera (docs/FMV.md "Where each movie plays",
docs/FORMATS.md "Field movies").

The field module plays every FMV. Five opcodes drive it (names after the
Q-Gears / ffrtt wiki; lengths in `dialog._LENGTHS`):

    F8 PMVIE m      choose movie m: an index into the disc's MINT/MOVIE_ID.BIN
    F9 MOVIE        play it; the calling script waits until it ends, the other
                    entities' scripts keep running (that is how waits work)
    FA MVIEF b, a   store the movie frame counter in bank b (low nibble), var a: the
                    frame being decoded, 2-3 ahead of the picture; counter / 15 =
                    seconds of the movie's sound (measured on EARITHDD)
    FB MVCAM s      0 = don't draw the field's models with the movie's camera (default on)
    27 BGMOVIE s    1 = the next movie plays behind the field

A "wait" is an MVIEF followed by an IF on the same variable against a
constant (`MVIEF 6,0B; IFSW B6[0B] > 350`), in a loop that jumps back until
the frame is reached, then runs a sound, an animation, a fade...

`MINT/MOVIE_ID.BIN` is the movie id table, one 20-byte record per id (see
`MovieId`). The three discs number their movies differently (disc 1: 54 ids,
disc 2: 61, disc 3: 30) while the field scripts are the same on all three, so
a PMVIE's movie depends on the disc in the drive: `resolve` works out which.

    uv run python -m fs7.fieldmovie scan        # every disc present -> data/movie_hooks.json
    uv run python -m fs7.fieldmovie show EARITHDD
"""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import dialog
from .field import FieldDat, u16

PMVIE, MOVIE, MVIEF, MVCAM, BGMOVIE, MAPJUMP = 0xF8, 0xF9, 0xFA, 0xFB, 0x27, 0x60
REQS = {0x01: "REQ", 0x02: "REQSW", 0x03: "REQEW"}           # entity, priority << 5 | script
IFS = {0x14: 1, 0x15: 1, 0x16: 2, 0x17: 2, 0x18: 2, 0x19: 2}  # IFUB..IFUWL: operand size
COMPARE = ["==", "!=", ">", "<", ">=", "<=", "&", "^", "|", "bit on", "bit off"]
TABLE = "MINT/MOVIE_ID.BIN"
RECORD = 20
FPS = 15                 # movie frames per second
DEBUG_MAPS = "BLACKBG"   # FF7's black-background rooms (field ids 93-112): the ones no story map
                         # jumps into are debug menus that play every movie (BLACKBG3/4/6/7, E)
# The game moment (bank 2 var 0) splits the story between the discs. Anchors:
# Aerith's funeral (BLUE_2 plays FUNERAL, disc 1 only) is moment 673; the
# crater scenes (TRNAD_5x, 790-999) play disc 2's C_SCENE*; the parachute drop
# into Midgar (MD8_5, PARASHOT) is 1599 on disc 2; FSHIP_2 plays disc 2's
# HWINDJET (the Highwind's dive to the crater) at 1614 (T143); WHITE2 picks
# disc 3's id 28 (WHITE2.BIN) from 1620. The exact boundaries (700, 1620) are
# in the gaps: no script tests a moment in 1615-1619.
DISC_MOMENTS = {1: (0, 699), 2: (700, 1619), 3: (1620, 0xFFFF)}
DATA = Path(__file__).with_name("data") / "movie_hooks.json"

# PMVIEs whose disc the rules in `resolve` can't settle (or settle wrongly),
# decided by reading the scene: (map, entity, script, movie id) -> (disc, why).
# Disc 0 = never plays.
DISC_NOTES: dict[tuple[str, str, int, int], tuple[int, str]] = {
    ("MD_E1", "AD2", 3, 46): (2, "plays before the jump to COSMO2 after the rocket; disc 1's id 46 is "
                                 "JAIROFLY, which Rocket Town (RCKT32) plays"),
    ("MTCRL_4", "direct", 1, 39): (1, "by content: MTCRL.STR is Mt. Corel's own loop; disc 2's id 39 is "
                                      "ZMIND31 (Cloud's mind, ZMIND3); the map's only moment test, >= 1008, "
                                      "is elsewhere"),
    ("BLIN2_I", "AD", 3, 52): (1, "run by the elevator's TV line (TV.4), which is off when moment > 1008"),
    ("BLIN2_I", "AD", 4, 27): (0, "no script requests AD.4; on disc 3 id 27 is FCAR, CAR_1209's twin"),
    ("BLIN60_2", "AD", 0, 29): (1, "by content: Shinra HQ's monitor loop; disc 2's id 29 is WEAPON3 (Junon, "
                                   "JUNBIN5), disc 3's ENDING2E"),
    ("GAIA_32", "ad", 3, 20): (2, "Gaea's Cliff, jumps to the crater (CRATER_1); disc 1's id 20 is MKUP "
                                  "(Midgar), disc 3's LAST4_2 (LAS4_2)"),
    ("JUNON", "produce", 0, 37): (1, "by content: the map only plays JUNON.STR and jumps on; disc 2's id 37 "
                                     "is ZMIND11 (ZMIND1)"),
    ("LOSLAKE1", "cl", 9, 47): (2, "right after Cait Sith says the Junon Cannon was moved; the map's other "
                                   "moments are 1391-1400 (and 664, Aerith's death)"),
    ("MD8_52", "dir3", 0, 52): (2, "jumps to the Highwind (FSHIP_25), which exists from disc 2 on"),
    ("BLACKBGB", "init", 0, 45): (2, "the rocket (RCKTIN5, disc 2) sets B3[0x83] bit 2 and jumps here"),
}


# -- the movie id table ------------------------------------------------------------
@dataclass
class MovieId:
    """A MINT/MOVIE_ID.BIN record (20 bytes, little endian)."""
    id: int
    lba: int             # u32 +0: first sector
    size: int            # u32 +4: bytes the game streams: sectors x 2336 (.MOV with sound,
                         #   raw XA reads), x 2048 (.STR); the file size for a .BIN
    extra: int           # u32 +8: 0, except 0x80000 (OPENMV.BIN) and 0x280000 (ENDING2E/3E)
    a: int               # u16 +12, u16 +14: the movie sound's left and right volume (0-255,
    b: int               #   linear; checked in game, T078); 0 on .STR; 320 and 224/128 on .BIN and MONITOR
    frames: int          # u32 +16: frames to play: 0-5 below the file's frame count (BOOGSTAR
                         #   83, ENDING2E 85 below; PARASHOT 11 above); .BIN: the low 16 bits
                         #   are the frame count, the high ones 2 or 3
    file: str | None     # MOVIE/<name> at that LBA

    @property
    def name(self) -> str | None:
        return self.file.rsplit("/", 1)[-1].rsplit(".", 1)[0] if self.file else None

    @property
    def is_movie(self) -> bool:
        return bool(self.file) and self.file.endswith((".MOV", ".STR", ".BIN"))


def movie_table(disc) -> list[MovieId]:
    raw = disc.read(TABLE)
    by_lba = {e.lba: e.path for e in disc.iso.entries()}
    out = []
    for i in range(len(raw) // RECORD):
        lba, size, extra, a, b, frames = struct.unpack_from("<IIIHHI", raw, i * RECORD)
        path = by_lba.get(lba)
        if path and path.endswith(".BIN"):
            frames &= 0xFFFF          # in-memory sequences: 0x2001D = 29 frames (+ an unknown 2/3)
        out.append(MovieId(i, lba, size, extra, a, b, frames, path))
    return out


# -- reading scripts -----------------------------------------------------------------
def script_slots(s: bytes) -> dict[int, list[tuple[int, int]]]:
    """script start -> [(entity, slot), ...] (several when slots share code)."""
    t = 32 + 8 * s[2] + 4 * u16(s, 6)
    out: dict[int, list[tuple[int, int]]] = {}
    for e in range(s[2]):
        prev = None
        for k in range(32):
            p = u16(s, t + 64 * e + 2 * k)
            if k and p == prev:
                continue
            out.setdefault(p, []).append((e, k))
            prev = p
    return out


def operands(s: bytes, o: int) -> tuple[int, int, int, int, int]:
    """(left bank, left var, right bank, right, comparator) of an IFUB…IFUWL."""
    banks = s[o + 1]
    if IFS[s[o]] == 1:
        left, right, comp = s[o + 2], s[o + 3], s[o + 4]
    else:
        left = u16(s, o + 2)
        right = struct.unpack_from("<h" if s[o] in (0x16, 0x17) else "<H", s, o + 4)[0]
        comp = s[o + 6]
    return banks >> 4, left & 0xFF, banks & 0x0F, right, comp


def condition(s: bytes, o: int) -> str:
    lb, left, rb, right, comp = operands(s, o)
    lhs = "moment" if lb == 2 and left == 0 else f"B{lb}[{left:#04x}]"
    rhs = str(right) if rb == 0 else f"B{rb}[{right & 0xFF:#04x}]"
    return f"{lhs} {COMPARE[comp] if comp < len(COMPARE) else comp} {rhs}"


def describe(s: bytes, o: int, fields: dict[int, str] | None = None) -> str:
    """One instruction as `MNEMONIC args`, with sound, music and map ids spelled out."""
    from .fieldmusic import OPNAMES
    n = dialog.instruction_length(s, o)
    op = s[o]
    name = OPNAMES[op]
    if op == 0xF1:                      # SOUND bank, u16 id, direction
        return f"SOUND {u16(s, o + 2):#x}"
    if op in (0xF2, 0xDA):              # AKAO / AKAO2: sub-op, u8 param, u16 params
        k = 4 if op == 0xF2 else 5
        sub, args = s[o + k], s[o + k + 1:o + n]
        if 0x20 <= sub <= 0x2B:
            return f"{name} {sub:#04x} sound {u16(args, 1):#x}"
        return f"{name} {sub:#04x} {args[:3].hex(' ')}"
    if op in IFS:
        return f"{name} {condition(s, o)}"
    if op in REQS:
        return f"{name} entity {s[o + 1]} script {s[o + 2] & 0x1F}"
    if op == MAPJUMP:
        fid = u16(s, o + 1)
        return f"MAPJUMP {(fields or {}).get(fid, fid)}"
    if op == PMVIE:
        return f"PMVIE {s[o + 1]}"
    return f"{name} {s[o + 1:o + n].hex(' ')}".rstrip()


@dataclass
class Wait:
    """An MVIEF + IF pair: the script acts once the movie reaches `frame`."""
    entity: int
    entity_name: str
    script: int
    offset: int              # the MVIEF
    var: str                 # where MVIEF stores the frame, e.g. "B6[0x0b]"
    test: str                # the IF, e.g. "> 350"
    frame: int               # first frame number (MVIEF value) that passes the test
    then: list[str]          # what the script does then
    test_at: int = 0         # the IF's offset; its constant is frame - delta
    delta: int = 0


@dataclass
class Play:
    """One PMVIE in a field script, the MOVIE that plays it, and what runs around it."""
    map: str
    field_id: int | None
    entity: int
    entity_name: str
    script: int
    pmvie: int               # offset of PMVIE in section 1
    movie_op: str | None     # where the MOVIE is: "@0x39d" (same script), "ENTITY.N" or None
    movie_id: int
    candidates: dict[int, str | None]   # disc -> movie file stem for this id
    discs: list[int] = field(default_factory=list)     # discs it plays on (resolved)
    movie: str | None = None # resolved movie (None: ambiguous or debug)
    how: str = ""            # how the disc was decided
    camera: str = "default"  # last MVCAM before the MOVIE in that script: "on", "off" or "default"
    background: bool = False # BGMOVIE 1 before the MOVIE in that script
    guards: list[str] = field(default_factory=list)       # IFs the MOVIE sits inside
    called_from: list[str] = field(default_factory=list)  # REQs that run this script
    after: list[str] = field(default_factory=list)        # what the script does once the movie ends
    waits: list[Wait] = field(default_factory=list)
    shares_waits: bool = False   # the map plays several movies and the waits aren't tied to this one
    debug: bool = False
    map_moments: list[int] = field(default_factory=list)  # game moments the map tests or sets
    loops: bool = False      # a backward jump after the MOVIE plays it again

    @property
    def where(self) -> str:
        return f"{self.map} {self.entity_name}.{self.script}"


def _upto(s: bytes, start: int, end: int | None, ins: list[int], stop: set[int], limit: int = 8,
          fields: dict[int, str] | None = None) -> list[str]:
    out = []
    for o in ins:
        if o < start:
            continue
        if (end is not None and o >= end) or s[o] in stop or len(out) >= limit:
            break
        out.append(describe(s, o, fields))
        if s[o] in (0x00, MAPJUMP):     # RET / map change end the story
            break
    return out


def _waits(s: bytes, ins: list[int], entity: int, name: str, slot: int) -> list[Wait]:
    """MVIEF b,a then an IF on B[b][a] against a constant, in one of three shapes:
    `IF f > v: action (else loop back)`, `IF f >= v: JMPF action (else loop back)`
    and `IF f < v: MVIEF, loop back` with the action where the IF jumps."""
    out = []
    stop = {MVIEF, 0x10, 0x11, 0x12, 0x13}
    for i, o in enumerate(ins):
        if s[o] != MVIEF:
            continue
        bank, var = s[o + 1] & 0x0F, s[o + 2]
        for j in range(i + 1, min(i + 6, len(ins))):
            p = ins[j]
            if s[p] == MVIEF:
                break
            if s[p] not in IFS:
                continue
            lb, left, rb, right, comp = operands(s, p)
            if (lb, left) != (bank, var) or rb != 0:
                continue
            target = dialog.jump_target(s, p)
            body = [q for q in ins[j + 1:] if q < target]
            loops = any(s[q] in (0x12, 0x13) and dialog.jump_target(s, q) <= p for q in body)
            back = s[target] in (0x12, 0x13) and dialog.jump_target(s, target) <= p
            skip = bool(body) and s[body[0]] in (0x10, 0x11) and back
            if skip:                                               # true: jump over the loop
                frame = {0: right, 2: right + 1, 4: right}.get(comp)
                then = _upto(s, dialog.jump_target(s, body[0]), None, ins, stop)
            elif loops:                                            # true: keep waiting
                frame = {3: right, 5: right + 1, 1: right, 0: right + 1}.get(comp)
                then = _upto(s, target, None, ins, stop)
            else:
                frame = {0: right, 2: right + 1, 4: right}.get(comp)
                then = _upto(s, ins[j + 1], target, ins, stop)
            if frame is not None:
                shown = {3: 4, 5: 2, 1: 0, 0: 1}[comp] if loops and not skip else comp   # the test that ends the wait
                out.append(Wait(entity, name, slot, o, f"B{bank}[{var:#04x}]", f"{COMPARE[shown]} {right}",
                                frame, then, p, frame - right))
            break
    return out


def map_facts(f: FieldDat) -> tuple[set[int], set[int]]:
    """(game moments the map compares with or sets, field ids it MAPJUMPs to)."""
    s = f.script
    moments, jumps = set(), set()
    for a, b in dialog.script_ranges(s):
        for o in dialog.disassemble(s, a, b) or ():
            if s[o] in IFS and s[o] != 0x14:
                lb, left, rb, right, _ = operands(s, o)
                if lb == 2 and left == 0 and rb == 0:
                    moments.add(right)
            elif s[o] == 0x81 and s[o + 1] >> 4 == 2 and s[o + 2] == 0:     # SETWORD moment, v
                moments.add(u16(s, o + 3))
            elif s[o] == MAPJUMP:
                jumps.add(u16(s, o + 1))
    return moments, jumps


def scan_map(f: FieldDat, name: str, field_id: int | None, tables: dict[int, list[MovieId]],
             fields: dict[int, str] | None = None) -> list[Play]:
    s = f.script
    names = f.entity_names
    slots = script_slots(s)
    ranges = [(a, b, dialog.disassemble(s, a, b)) for a, b in dialog.script_ranges(s)]

    def who(a):
        e, k = slots.get(a, [(-1, -1)])[0]
        return e, (names[e] if 0 <= e < len(names) else str(e)), k

    calls: dict[tuple[int, int], list[str]] = {}
    callers: dict[tuple[int, int], set[tuple[int, int]]] = {}
    movies: list[tuple[int, str]] = []        # MOVIE offset, "ENTITY.N"
    looping: set[int] = set()                 # MOVIEs a later backward jump in their script returns to
    moments, _ = map_facts(f)
    waits: dict[tuple[int, int], list[Wait]] = {}
    plays: list[Play] = []
    for a, b, ins in ranges:
        if ins is None:
            continue
        e, en, k = who(a)
        for o in ins:
            if s[o] in REQS:
                calls.setdefault((s[o + 1], s[o + 2] & 0x1F), []).append(f"{en}.{k} {REQS[s[o]]}")
                callers.setdefault((s[o + 1], s[o + 2] & 0x1F), set()).add((e, k))
            if s[o] == MOVIE:
                movies.append((o, f"{en}.{k}"))
                pm = max([q for q in ins if q < o and s[q] == PMVIE], default=a)
                for q in (q for q in ins if q > o):
                    if s[q] in (0x00, MAPJUMP):
                        break
                    if s[q] in (0x12, 0x13) and pm <= dialog.jump_target(s, q) <= o:
                        looping.add(o)
                        break
        if any(s[o] == MVIEF for o in ins):
            waits[(e, k)] = _waits(s, ins, e, en, k)
        for i, o in enumerate(ins):
            if s[o] != PMVIE:
                continue
            mid = s[o + 1]
            nxt = next((p for p in ins[i + 1:] if s[p] in (PMVIE, MOVIE)), None)
            mo = nxt if nxt is not None and s[nxt] == MOVIE else None
            here = mo if mo is not None else o
            cam, bg = "default", False
            for p in ins:
                if p >= here:
                    break
                if s[p] == MVCAM:
                    cam = "on" if s[p + 1] else "off"
                if s[p] == BGMOVIE:
                    bg = bool(s[p + 1])
            guards = [condition(s, p) for p in ins
                      if p < here and s[p] in IFS and (dialog.jump_target(s, p) or 0) > here]
            cands = {n: (t[mid].name if mid < len(t) and t[mid].is_movie else None) for n, t in tables.items()}
            after = _upto(s, mo + 1, b, ins, {PMVIE, MOVIE}, 6, fields) if mo is not None else []
            plays.append(Play(name, field_id, e, en, k, o, f"@{mo:#x}" if mo is not None else None, mid, cands,
                              camera=cam, background=bg, guards=guards, after=after,
                              debug=name.startswith(DEBUG_MAPS)))
    for p in plays:
        own = int(p.movie_op[1:], 16) if p.movie_op else None
        p.loops = own in looping if own is not None else any(
            o in looping for o, w in movies if w != f"{p.entity_name}.{p.script}")
        p.called_from = sorted(set(calls.get((p.entity, p.script), [])))
        p.map_moments = sorted(moments)
        if p.movie_op is None:
            others = [w for _, w in movies if w != f"{p.entity_name}.{p.script}"]
            p.movie_op = ", ".join(sorted(set(others))) or None
    # waits: those in scripts REQ'd between this PMVIE and its MOVIE, in its own
    # script or in the scripts that run it; else every wait of the map. Flagged
    # as shared when they may belong to another movie (the map plays several,
    # or a caller runs more than one movie script).
    movie_scripts = {(q.entity, q.script) for q in plays}
    requests: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for target, cs in callers.items():
        for c in cs:
            requests.setdefault(c, set()).add(target)
    for p in plays:
        a, b, ins = next(r for r in ranges if r[0] <= p.pmvie < r[1])
        hi = int(p.movie_op[1:], 16) if p.movie_op and p.movie_op.startswith("@") else b
        reqd = {(s[o + 1], s[o + 2] & 0x1F) for o in ins if p.pmvie <= o < hi and s[o] in REQS}
        mine = [w for key, ws in sorted(waits.items()) if key in reqd | {(p.entity, p.script)} for w in ws]
        up = callers.get((p.entity, p.script), set())
        theirs = [w for key, ws in sorted(waits.items()) if key in up for w in ws]
        if mine or theirs:
            p.waits = mine + theirs
            p.shares_waits = any(len(requests.get(c, set()) & movie_scripts) > 1 for c in up) and bool(theirs)
        elif waits:
            p.waits = [w for _, ws in sorted(waits.items()) for w in ws]
            p.shares_waits = len({q.movie_id for q in plays}) > 1
    return plays


# -- which disc ----------------------------------------------------------------------
def _moment_discs(guards: list[str]) -> set[int] | None:
    """Discs whose moment range satisfies every moment guard (None: no guard)."""
    ops = {"==": lambda m, v: m == v, "<": lambda m, v: m < v, "<=": lambda m, v: m <= v,
           ">": lambda m, v: m > v, ">=": lambda m, v: m >= v}
    tests = []
    for g in guards:
        parts = g.split()
        if parts[0] == "moment" and parts[1] in ops and parts[2].lstrip("-").isdigit():
            tests.append((ops[parts[1]], int(parts[2])))
    if not tests:
        return None
    out = set()
    for disc, (lo, hi) in DISC_MOMENTS.items():
        # some moment in the disc's range passes every test (the tests are monotone or ==)
        probe = {lo, hi} | {v + d for _, v in tests for d in (-1, 0, 1) if lo <= v + d <= hi}
        if any(all(t(m, v) for t, v in tests) for m in probe):
            out.add(disc)
    return out


def disc_of_moment(m: int) -> int:
    return next(d for d, (lo, hi) in DISC_MOMENTS.items() if lo <= m <= hi)


def _span(values: list[int]) -> str:
    return str(values[0]) if len(values) == 1 else f"{values[0]}-{values[-1]}"


def resolve(plays: list[Play], tables: dict[int, list[MovieId]], info: dict[str, dict] | None = None,
            neighbours: dict[str, dict[str, set[int]]] | None = None) -> None:
    """Fill each play's `discs`, `movie` and `how`, from (in order) DISC_NOTES,
    the frames its waits reach, its moment guard, the moments its map tests or
    sets, MVCAM 1 (needs camera data), the map's other movies, and the
    moments of the maps it jumps to or from (`neighbours`: map -> {neighbour:
    moments}). `info` (stem -> {"frames", "camera"}: work/movies/index.json)."""
    info = info or {}
    for p in plays:
        valid = {n: m for n, m in p.candidates.items() if m}
        if p.debug:
            p.discs, p.how = sorted(valid), "debug movie room: every disc"
            if len(set(valid.values())) == 1:
                p.movie = next(iter(valid.values()))
            continue
        if not valid:
            p.how = "no disc has this id"
            continue
        keep, why = dict(valid), []
        if len(set(valid.values())) == 1:
            p.discs, p.movie = sorted(valid), next(iter(valid.values()))
            p.how = ("same movie on every disc" if len(valid) > 1
                     else f"only disc {p.discs[0]} has id {p.movie_id}")
            continue
        note = DISC_NOTES.get((p.map, p.entity_name, p.script, p.movie_id))
        if note and note[0] == 0:
            p.how = f"never plays: {note[1]}"
            continue
        if note:
            p.discs, p.movie, p.how = [note[0]], valid[note[0]], note[1]
            continue
        if len(keep) > 1 and p.waits and not p.shares_waits:
            last = max(w.frame for w in p.waits)
            fit = {n: m for n, m in keep.items() if tables[n][p.movie_id].frames > last}
            if fit and len(fit) < len(keep):
                keep, why = fit, why + [f"waits reach frame {last}"]
        if len(keep) > 1:
            by_moment = _moment_discs(p.guards)
            if by_moment:
                fit = {n: m for n, m in keep.items() if n in by_moment}
                if fit and len(fit) < len(keep):
                    keep, why = fit, why + [f"moment guard ({'; '.join(g for g in p.guards if 'moment' in g)})"]
        if len(keep) > 1 and p.map_moments:
            seen = {disc_of_moment(m) for m in p.map_moments}
            fit = {n: m for n, m in keep.items() if n in seen}
            if len(seen) == 1 and fit and len(fit) < len(keep):
                keep, why = fit, why + [f"the map's moments ({_span(p.map_moments)}) are all disc {next(iter(seen))}"]
        if len(keep) > 1 and p.camera == "on" and info:
            fit = {n: m for n, m in keep.items() if info.get(m, {}).get("camera", True)}
            if fit and len(fit) < len(keep):
                keep, why = fit, why + ["MVCAM 1 needs a movie with camera data"]
        if len(keep) == 1:
            (n, m), = keep.items()
            p.discs, p.movie, p.how = [n], m, "; ".join(why)
    # the same map on the same disc: settle the rest from their neighbours
    settled: dict[str, set[int]] = {}
    for p in plays:
        if p.movie and not p.debug and len(p.discs) == 1 and "every disc" not in p.how:
            settled.setdefault(p.map, set()).update(p.discs)
    for p in plays:
        if p.movie or p.debug or p.how.startswith("never") or p.map not in settled:
            continue
        fit = {n: m for n, m in p.candidates.items() if m and n in settled[p.map]}
        if len(fit) == 1:
            (n, m), = fit.items()
            p.discs, p.movie, p.how = [n], m, f"{p.map}'s other movies play on disc {n}"
    for p in plays:
        if p.movie or p.debug or p.how.startswith("never") or not neighbours or p.map not in neighbours \
                or p.map_moments:
            continue
        near = {m: v for m, v in neighbours[p.map].items() if v}
        seen = {disc_of_moment(v) for vs in near.values() for v in vs}
        fit = {n: m for n, m in p.candidates.items() if m and n in seen}
        if len(seen) == 1 and len(fit) == 1:
            (n, m), = fit.items()
            p.discs, p.movie = [n], m
            p.how = f"its neighbours ({', '.join(sorted(near))}) test or set only disc-{n} moments"
    for p in plays:
        if not p.movie and (not p.how or p.how.startswith("ambiguous")):
            p.how = "ambiguous: " + ", ".join(f"disc {n} {m}" for n, m in sorted(p.candidates.items()) if m)


# -- moving and adding waits (mod/movies/<NAME>.toml [[wait]]) -----------------------
WAIT_KEYS = {"map", "frame", "to", "sound", "music", "entity"}


@dataclass(frozen=True)
class WaitEdit:
    """A `[[wait]]` in a movie spec. `frame` is the MVIEF value the wait passes
    at (as `fs7 movie hooks` lists it: frame / 15 = seconds of the movie's
    sound). With `to`, that wait (and what it does) moves to frame `to`; with
    `sound`, a new wait plays field sound `sound` (0 stops the field sound
    effect) at `frame`, in the script that holds the map's waits. With `music`,
    a new wait sets the field music's volume at `frame`: a level 0-127 at once
    (AKAO C0), or (frames, level) to fade there (AKAO C1); it goes after the last
    wait when no later one follows (T305: the song a map starts under a movie,
    held silent for part of it)."""
    map: str
    frame: int
    to: int | None = None
    sound: int | None = None
    entity: str | None = None
    music: int | tuple[int, int] | None = None

    def describe(self) -> str:
        if self.music is not None:
            what = (f"music volume {self.music}" if isinstance(self.music, int)
                    else f"music fade to {self.music[1]} over {self.music[0]} frames")
        else:
            what = f"-> {self.to}" if self.to is not None else f"SOUND {self.sound:#x}"
        return f"{self.map} frame {self.frame} {what}"

    def action(self) -> bytes:
        """What the new wait runs: SOUND, or AKAO C0 / C1 on the music volume."""
        if self.sound is not None:
            return bytes([0xF1, 0]) + self.sound.to_bytes(2, "little") + b"\x40"
        if isinstance(self.music, int):
            return bytes([0xF2, 0, 0, 0, 0xC0, self.music]) + bytes(8)
        frames, level = self.music
        return bytes([0xF2, 0, 0, 0, 0xC1, frames]) + level.to_bytes(2, "little") + bytes(6)


def load_wait_edits(raw, where: str) -> tuple[list[WaitEdit], list[str]]:
    if not isinstance(raw, list):
        return [], [f"{where}: wait must be a list of tables ([[wait]])"]
    edits, problems = [], []
    for i, w in enumerate(raw, 1):
        at = f"{where} wait {i}"
        if not isinstance(w, dict):
            problems.append(f"{at}: not a table")
            continue
        unknown = set(w) - WAIT_KEYS
        if unknown:
            problems.append(f"{at}: unknown keys {', '.join(sorted(unknown))}")
        if "map" not in w or "frame" not in w or sum(k in w for k in ("to", "sound", "music")) != 1:
            problems.append(f"{at}: needs map, frame and exactly one of to, sound or music")
            continue
        ints = [w["frame"]] + [w[k] for k in ("to", "sound") if k in w]
        if not all(isinstance(v, int) and 0 <= v < 0x8000 for v in ints):
            problems.append(f"{at}: frame, to and sound must be whole numbers 0-32767")
            continue
        music = w.get("music")
        if music is not None:
            ok = (isinstance(music, int) and 0 <= music <= 127) or (
                isinstance(music, list) and len(music) == 2 and all(isinstance(v, int) for v in music)
                and 1 <= music[0] <= 255 and 0 <= music[1] <= 127)
            if not ok:
                problems.append(f"{at}: music is a volume 0-127, or [frames 1-255, volume 0-127]")
                continue
            music = music if isinstance(music, int) else (music[0], music[1])
        edits.append(WaitEdit(str(w["map"]).upper(), w["frame"], w.get("to"), w.get("sound"),
                              str(w["entity"]) if "entity" in w else None, music))
    return edits, problems


def map_waits(f: FieldDat) -> list[Wait]:
    """Every MVIEF wait in a map's scripts."""
    s = f.script
    slots = script_slots(s)
    names = f.entity_names
    out = []
    for a, b in dialog.script_ranges(s):
        ins = dialog.disassemble(s, a, b)
        if ins and any(s[o] == MVIEF for o in ins):
            e, k = slots.get(a, [(-1, -1)])[0]
            out += _waits(s, ins, e, names[e] if 0 <= e < len(names) else str(e), k)
    return out


def apply_waits(f: FieldDat, edits: list[WaitEdit]) -> FieldDat:
    """Move waits (same-size patch of the IF's constant) and add new ones
    (code inserted before the wait that follows in the same script; jumps
    from earlier code that land there run it, the following wait's own loop
    doesn't). Waits in one script must stay in frame order."""
    from .fieldmusic import HookError, insert
    waits = map_waits(f)

    def pick(e: WaitEdit, frame: int) -> list[Wait]:
        return [w for w in waits if w.frame == frame and (e.entity is None or w.entity_name == e.entity)]

    s = bytearray(f.script)
    frames = {id(w): w.frame for w in waits}
    for e in (e for e in edits if e.to is not None):
        hits = pick(e, e.frame)
        if len(hits) != 1:
            raise HookError(f"{e.describe()}: {len(hits)} waits pass at frame {e.frame} "
                            f"(waits: {sorted({w.frame for w in waits})}; give entity if several)")
        w = hits[0]
        value = e.to - w.delta
        if not -0x8000 <= value < 0x8000 or s[w.test_at] not in (0x16, 0x17, 0x18, 0x19):
            raise HookError(f"{e.describe()}: can't set the test at {w.test_at:#x} to {value}")
        s[w.test_at + 4:w.test_at + 6] = value.to_bytes(2, "little", signed=True)
        frames[id(w)] = e.to
    adds, new = [], []
    for e in sorted((e for e in edits if e.sound is not None or e.music is not None), key=lambda e: e.frame):
        pool = [w for w in waits if e.entity is None or w.entity_name == e.entity]
        scripts = {(w.entity, w.script) for w in pool}
        if len(scripts) != 1:
            raise HookError(f"{e.describe()}: the map's waits are in {len(scripts)} scripts; give entity")
        later = [w for w in pool if frames[id(w)] > e.frame]
        if later:                                   # before the next wait in that script
            nxt = min(later, key=lambda w: w.offset)
            at, order = nxt.offset, nxt.offset - 0.5
        elif e.music is not None:                   # or where the last wait's loop lets go
            nxt = max(pool, key=lambda w: w.offset)
            at = _wait_exit(bytes(s), nxt)
            order = at + e.frame / 1e6
        else:
            raise HookError(f"{e.describe()}: no later wait in that script to put it before")
        bank, var = s[nxt.offset + 1] & 0x0F, s[nxt.offset + 2]
        act = e.action()
        code = (bytes([MVIEF, bank, var, 0x16, bank << 4, var, 0]) + (e.frame - 1).to_bytes(2, "little", signed=True)
                + bytes([2, 3 + len(act)]) + act + bytes([0x10, 3, 0x12, 13 + len(act)]))
        adds.append((at, code, True))
        new.append((nxt.entity, nxt.script, order, e.frame))
    for key in {(w.entity, w.script) for w in waits}:
        seq = sorted([(w.offset, frames[id(w)]) for w in waits if (w.entity, w.script) == key]
                     + [(o, fr) for en, sc, o, fr in new if (en, sc) == key])
        order = [fr for _, fr in seq]
        if order != sorted(order):
            raise HookError(f"{f.map_name}: waits in entity {key[0]} script {key[1]} would run out of frame "
                            f"order {order}: a wait blocks the ones after it")
    out = f._rebuild(bytes(s)) if bytes(s) != f.script else f
    if not adds:
        return out
    out, placed = insert(out, adds)
    # loops that jumped back to the following wait's MVIEF now land on the new
    # code: send them past it again
    t = bytearray(out.script)
    starts = {p: len(c) for p, (_, c, _) in zip(placed, adds)}
    for a, b in dialog.script_ranges(bytes(t)):
        for o in dialog.disassemble(bytes(t), a, b) or ():
            if t[o] in (0x12, 0x13):
                tgt = dialog.jump_target(bytes(t), o)
                if tgt in starts and o >= tgt + starts[tgt]:
                    size = 1 if t[o] == 0x12 else 2
                    t[o + 1:o + 1 + size] = (o - tgt - starts[tgt]).to_bytes(size, "little")
    return out._rebuild(bytes(t))


def _wait_exit(s: bytes, w: Wait) -> int:
    """Where a wait's loop lets go: just past the backward jump that brings it back to its
    MVIEF (the action has run, the script goes on from here)."""
    a, b = next((a, b) for a, b in dialog.script_ranges(s) if a <= w.offset < b)
    ins = dialog.disassemble(s, a, b) or []
    backs = [o for o in ins if o > w.test_at and s[o] in dialog._BACKWARD and dialog.jump_target(s, o) == w.offset]
    if not backs:
        from .fieldmusic import HookError
        raise HookError(f"{w.entity_name}.{w.script} wait at {w.frame}: no loop back to its MVIEF")
    o = backs[0]
    return o + 1 + dialog._BACKWARD[s[o]]


def spec_waits(toml: Path) -> tuple[list[WaitEdit], list[str]]:
    import tomllib
    data = tomllib.loads(toml.read_text())
    return load_wait_edits(data.get("wait", []), f"mod/movies/{toml.name}")


# -- the catalogue -------------------------------------------------------------------
def scan(discs: list[int] | None = None, log=print) -> dict:
    """Scan every field script (identical on all discs) against each disc's movie
    table: {"tables": {disc: [MovieId]}, "plays": [Play], "movies": {stem: summary}}."""
    from . import config
    from .disc import Disc
    from .scenes import field_table
    discs = discs or [n for n in (1, 2, 3) if config.base_bin(n).exists()]
    tables: dict[int, list[MovieId]] = {}
    for n in discs:
        d = Disc.open(config.base_bin(n))
        try:
            tables[n] = movie_table(d)
        finally:
            d.close()
    d = Disc.open(config.base_bin(discs[0]))
    try:
        fids = {info["name"]: fid for fid, info in field_table(d.iso).items()}
        names = {v: k for k, v in fids.items()}
        plays: list[Play] = []
        facts: dict[str, tuple[set[int], set[int]]] = {}
        for e in d.iso.entries():
            if not (e.path.startswith("FIELD/") and e.path.endswith(".DAT")):
                continue
            try:
                f = FieldDat.from_file(d.iso.read(e))
            except ValueError:
                continue              # dead stubs (WM*.DAT, XMVTES.DAT)
            facts[e.path[6:-4]] = map_facts(f)
            plays += scan_map(f, e.path[6:-4], fids.get(e.path[6:-4]), tables, names)
    finally:
        d.close()
    plays.sort(key=lambda p: (p.map, p.pmvie))
    index = config.WORK / "movies" / "index.json"
    info = {}
    if config.readable(index):
        info = {k: {"frames": v["frames"], "camera": v["camera"], "camera_ranges": v.get("camera_ranges", [])}
                for k, v in json.loads(index.read_text()).items()}
    story = {names.get(j) for m, (_, jumps) in facts.items() if not m.startswith(DEBUG_MAPS) for j in jumps}
    debug = {m for m in facts if m.startswith(DEBUG_MAPS) and m not in story}
    for p in plays:
        p.debug = p.map in debug
        if p.debug:
            p.waits, p.after = [], []     # the debug menu's own; kept out of the catalogue
    neighbours: dict[str, dict[str, set[int]]] = {}
    for m, (_, jumps) in facts.items():
        for t in (names.get(j) for j in jumps):
            if t in facts and t != m and t not in debug and m not in debug:
                neighbours.setdefault(m, {})[t] = facts[t][0]
                neighbours.setdefault(t, {})[m] = facts[m][0]
    resolve(plays, tables, info, neighbours)
    movies: dict[str, dict] = {}
    for n, t in tables.items():
        for r in t:
            if r.is_movie:
                m = movies.setdefault(r.name, {"file": r.file, "ids": {}, "plays": [], "debug_only": True})
                m["ids"][n] = r.id
                m["frames_to_play"] = r.frames
                if r.name in info:
                    m["frames"], m["camera"] = info[r.name]["frames"], info[r.name]["camera"]
    for i, p in enumerate(plays):
        if p.movie and not p.debug:
            movies[p.movie]["plays"].append(i)
            movies[p.movie]["debug_only"] = False
    if log:
        unresolved = [p for p in plays if not p.movie and not p.debug]
        log(f"{len(plays)} PMVIEs in {len({p.map for p in plays})} maps; {len(unresolved)} not tied to a disc; "
            f"movies no story map plays: {sorted(k for k, v in movies.items() if v['debug_only'])}")
    return {"discs": discs, "tables": {n: [asdict(r) | {"name": r.name} for r in t] for n, t in tables.items()},
            "plays": [asdict(p) for p in plays], "movies": movies}


def load(path: Path = DATA) -> dict:
    return json.loads(path.read_text())


def plays_of(data: dict, name: str) -> list[dict]:
    return [p for p in data["plays"] if p["movie"] == name and not p["debug"]]


def summary(data: dict, name: str) -> str:
    m = data["movies"].get(name)
    if m is None:
        return f"{name}: not in any disc's movie table"
    ids = ", ".join(f"disc {n} id {i}" for n, i in sorted(m["ids"].items()))
    lines = [f"{name} ({m['file']}; {ids})"]
    plays = plays_of(data, name)
    if not plays:
        lines.append("  no story map plays it (only the debug movie rooms)")
    for p in plays:
        flags = [f"camera {p['camera']}"] if p["camera"] != "default" else []
        flags += ["background"] if p["background"] else []
        lines.append(f"  disc {','.join(map(str, p['discs']))} {p['map']} (field {p['field_id']}) "
                     f"{p['entity_name']}.{p['script']}: PMVIE {p['movie_id']} @ {p['pmvie']:#x}, "
                     f"MOVIE {p['movie_op'] or '?'}" + (f" [{', '.join(flags)}]" if flags else ""))
        if p["how"]:
            lines.append(f"    disc: {p['how']}")
        if p["guards"]:
            lines.append(f"    if {' and '.join(p['guards'])}")
        if p["called_from"]:
            lines.append(f"    run by {', '.join(p['called_from'])}")
        for w in p["waits"]:
            lines.append(f"    frame {w['frame']:4} ({w['frame'] / FPS:5.1f} s) {w['entity_name'] or w['entity']}.{w['script']} "
                         f"{w['var']} {w['test']}: " + "; ".join(w["then"])
                         + ("  (map plays several movies)" if p["shares_waits"] else ""))
        if p["after"]:
            lines.append(f"    then: {'; '.join(p['after'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="python -m fs7.fieldmovie", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scan", help="scan every field script against the base discs' movie tables")
    sc.add_argument("--json", help=f"write the catalogue here (default {DATA})")
    sh = sub.add_parser("show", help="where a movie plays and what waits on it (from the catalogue)")
    sh.add_argument("names", nargs="*")
    a = p.parse_args(argv)
    if a.cmd == "scan":
        data = scan()
        path = Path(a.json) if a.json else DATA
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1) + "\n")
        print(f"-> {path}")
        return 0
    data = load()
    for name in [n.upper() for n in a.names] or sorted(data["movies"]):
        print(summary(data, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())

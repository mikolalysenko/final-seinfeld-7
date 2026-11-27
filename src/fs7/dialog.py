"""Where dialog is shown, which maps share text, how much fits, and which
windows the build may enlarge.

* Neighbouring maps often carry byte-identical copies of one string table
  (443 distinct tables across 682 maps with text) but each map displays only
  a few of its strings. An override for one map is propagated by the build to
  every map with the same original table, so a line is rewritten once.
* `scan_sites` disassembles each map's scripts (`disassemble`, field VM
  instruction lengths below) and finds every MESSAGE (0x40 win, id) and ASK
  (0x48 bank, win, id, first, last, var), with the width of the window set
  for that window id just before (WINDOW 0x50 / WSIZW 0x2F win, x, y, w, h).
* The game wraps a row (character by character, no word wrap) when its
  width passes the window width minus `WRAP` (11 px; widths as `font`
  measures them, padding included: T150, in the emulator). A window holds a
  line when widest <= w - WRAP.
* Window widths are trusted only when the original text fits them; otherwise
  the original line itself is the limit (Square sized windows to their text:
  most lines sit 20-21 px inside their window).
* A site is *resizable* when the build can enlarge its window with certainty
  (`Site.window`): the instruction right before the MESSAGE/ASK, in the same
  script, is a WINDOW or WSIZW for the same window id (the two set the next
  window alike: same geometry and wrap in the emulator, T150), nothing jumps to the
  MESSAGE/ASK (so it is never reached without that WINDOW), no WMOVE/WSPCL in
  the map touches that window id, and the window's corner is on screen.
  `resize` then gives a rewritten line that passes the wrap limit the room
  it needs: w = widest + 16 (5 px clear of the wrap; widest + 11 when that
  is too wide for the screen),
  h = 16 * lines + 9, and a dimension that grows is shifted left/up so the
  window ends 8 px inside the 320x224 screen; a dimension that doesn't grow
  keeps Square's position (1,632 of Square's windows already run past the
  right edge, e.g. MD1_1 ## 32 at x 155 w 233).
  The WINDOW/WSIZW's bytes are patched in place (same length), so nothing moves.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .field import FieldDat, u16

MESSAGE, ASK, WINDOW, WSIZW = 0x40, 0x48, 0x50, 0x2F
WMOVE, WSPCL = 0x51, 0x36       # move a window / give it a clock or counter
WRAP = 11             # the game wraps a row wider than the window width minus this (T150)
MARGIN = 16           # a window the build enlarges is the widest line + this
LINE, PAD = 16, 9     # window height = 16 * lines + 9 (Square's windows: 25, 41, 57, 73…)
SCREEN_W, SCREEN_H = 320, 224
EDGE = 8              # an enlarged window keeps this far from the screen edge
MAX_W = SCREEN_W - 2 * EDGE - WRAP            # widest line a resized window can hold (293 px)
MAX_LINES = (SCREEN_H - 2 * EDGE - PAD) // LINE   # lines per page it can hold (12)

# Length in bytes (opcode included) of every field script instruction; 0 =
# unused opcode. 0x0F SPECIAL takes its length from the sub-opcode (_SPECIAL),
# 0x28 KAWAI from its second byte. Checked on all three discs: each of the
# 48,059 scripts (703 maps) decodes to exactly the start of the next one, and
# every jump lands on an instruction (tests/test_dialog_windows.py).
_LENGTHS = bytes.fromhex(
    "01 03 03 03 03 03 03 02 02 0f 06 06 00 00 02 00"  # 0x00
    "02 03 02 03 06 07 08 09 08 09 00 00 00 00 00 00"  # 0x10
    "0b 02 05 03 03 09 02 02 00 01 02 02 05 07 02 0a"  # 0x20
    "04 04 04 02 02 04 05 08 06 06 06 04 01 01 01 01"  # 0x30
    "03 05 06 02 00 05 00 05 07 04 02 02 00 05 00 05"  # 0x40
    "0a 06 04 02 02 03 07 07 05 05 05 07 08 0a 08 01"  # 0x50
    "0a 02 05 06 06 01 09 01 09 02 07 09 01 04 03 06"  # 0x60
    "04 02 03 04 04 08 04 05 04 05 03 03 03 03 02 03"  # 0x70
    "04 05 04 04 04 04 05 04 05 04 05 04 05 04 05 04"  # 0x80
    "05 04 05 04 05 03 03 03 03 03 04 05 06 07 07 0b"  # 0x90
    "02 02 03 03 02 0b 09 09 06 06 02 04 01 06 03 03"  # 0xA0
    "05 05 04 03 06 06 02 04 05 04 03 05 05 04 00 02"  # 0xB0
    "0b 08 0f 0c 01 03 03 02 02 02 04 03 03 03 02 02"  # 0xC0
    "0d 02 02 10 0a 0a 04 04 03 01 0f 02 04 01 01 0b"  # 0xD0
    "04 04 03 03 03 05 05 05 07 0a 0a 05 05 08 08 0b"  # 0xE0
    "02 05 0e 02 02 02 02 04 02 01 03 02 02 06 03 01")  # 0xF0
_SPECIAL = {0xF5: 3, 0xF6: 6, 0xF7: 3, 0xF8: 4, 0xF9: 2, 0xFA: 2, 0xFB: 3, 0xFC: 3, 0xFD: 4, 0xFE: 2, 0xFF: 2}
# jumps: forward = target is the offset of the jump argument plus its value;
# (argument position, argument size) for JMPF/JMPFL, IFUB…IFUWL, IFKEY*, IFPRTYQ, IFMEMBQ
_FORWARD = {0x10: (1, 1), 0x11: (1, 2), 0x14: (5, 1), 0x15: (5, 2), 0x16: (7, 1), 0x17: (7, 2),
            0x18: (7, 1), 0x19: (7, 2), 0x30: (3, 1), 0x31: (3, 1), 0x32: (3, 1), 0xCB: (2, 1), 0xCC: (2, 1)}
_BACKWARD = {0x12: 1, 0x13: 2}   # JMPB/JMPBL: target = the jump's own offset minus the value


def instruction_length(s: bytes, o: int) -> int:
    op = s[o]
    if op == 0x0F:
        return _SPECIAL.get(s[o + 1], 0) if o + 1 < len(s) else 0
    if op == 0x28:
        return s[o + 1] if o + 1 < len(s) else 0
    return _LENGTHS[op]


def jump_target(s: bytes, o: int) -> int | None:
    op = s[o]
    if op in _FORWARD:
        at, size = _FORWARD[op]
        return o + at + (s[o + at] if size == 1 else u16(s, o + at))
    if op in _BACKWARD:
        return o - (s[o + 1] if _BACKWARD[op] == 1 else u16(s, o + 1))
    return None


def script_ranges(s: bytes) -> list[tuple[int, int]]:
    """(start, end) of every distinct script in section 1, in offset order:
    the code runs from the first entity script to the string table."""
    end = u16(s, 4)
    table = 32 + 8 * s[2] + 4 * u16(s, 6)
    starts = sorted({u16(s, table + 2 * k) for k in range(32 * s[2]) if table + 2 * k + 2 <= len(s)})
    bounds = [b for b in starts if b < end] + [end]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if a < b]


def disassemble(s: bytes, start: int, end: int) -> list[int] | None:
    """Offsets of the instructions from `start` to `end`, or None when they
    don't decode to exactly `end` (then nothing in that script is certain)."""
    out = []
    o = start
    while o < end:
        n = instruction_length(s, o)
        if n == 0:
            return None
        out.append(o)
        o += n
    return out if o == end else None


@dataclass(frozen=True)
class Window:
    """A WINDOW (or WSIZW) instruction's geometry; `offset` = its opcode in section 1."""
    offset: int
    x: int
    y: int
    w: int
    h: int

    def pack(self) -> bytes:
        """The 8 argument bytes after the opcode and window id."""
        return b"".join(v.to_bytes(2, "little") for v in (self.x, self.y, self.w, self.h))


@dataclass(frozen=True)
class Site:
    """One MESSAGE or ASK in a map's scripts."""
    offset: int
    dialog: int
    window_id: int
    width: int | None         # width last set for window_id before it (None = unknown)
    window: Window | None     # the WINDOW the build may resize (see the module docstring)


@dataclass
class MapText:
    name: str
    strings: list[bytes]
    shown: dict[int, int | None] = field(default_factory=dict)   # dialog id -> window width (if known)
    sites: dict[int, list[Site]] = field(default_factory=dict)  # dialog id -> every MESSAGE/ASK showing it

    @property
    def key(self) -> str:
        return hashlib.sha1(b"\0".join(self.strings)).hexdigest()


def _geometry(s: bytes, o: int) -> tuple[int, int, int, int]:
    return u16(s, o + 2), u16(s, o + 4), u16(s, o + 6), u16(s, o + 8)


def scan_sites(f: FieldDat) -> list[Site]:
    s = f.script
    n = len(f.strings())
    decoded = [(a, b, disassemble(s, a, b)) for a, b in script_ranges(s)]
    targets: set[int] = set()
    moved: set[int] = set()
    for a, b, ins in decoded:
        for o in ins or ():
            t = jump_target(s, o)
            if t is not None:
                targets.add(t)
            if s[o] in (WMOVE, WSPCL):
                moved.add(s[o + 1])
    sites: list[Site] = []
    widths: dict[int, int] = {}
    for a, b, ins in decoded:
        exact = ins is not None
        prev = None
        # a script that doesn't decode is scanned byte by byte, and never trusted
        for o in ins if exact else range(a, b):
            op = s[o]
            site = None
            if op in (WINDOW, WSIZW) and o + 10 <= b and s[o + 1] < 4:
                w, h = u16(s, o + 6), u16(s, o + 8)
                if 16 <= w <= 320 and 16 <= h <= 240:
                    widths[s[o + 1]] = w
            elif op == MESSAGE and o + 3 <= b and s[o + 1] < 4 and s[o + 2] < n:
                site = (s[o + 1], s[o + 2])
            elif (op == ASK and o + 7 <= b and s[o + 2] < 4 and s[o + 3] < n
                  and (exact or s[o + 4] <= s[o + 5] < 16)):
                site = (s[o + 2], s[o + 3])
            if site is not None:
                win_id, dialog_id = site
                window = None
                if exact and prev is not None and s[prev] in (WINDOW, WSIZW) and s[prev + 1] == win_id \
                        and o not in targets and win_id not in moved:
                    x, y, w, h = _geometry(s, prev)
                    if 16 <= w <= SCREEN_W and 16 <= h <= 240 and x < SCREEN_W and y < SCREEN_H:
                        window = Window(prev, x, y, w, h)
                sites.append(Site(o, dialog_id, win_id, widths.get(win_id), window))
            prev = o
    return sites


def scan_usage(f: FieldDat) -> dict[int, int | None]:
    """dialog id -> the width of the window that first shows it (None = unknown)."""
    shown: dict[int, int | None] = {}
    for site in scan_sites(f):
        shown.setdefault(site.dialog, site.width)
    return shown


def load_maps(disc) -> dict[str, MapText]:
    maps = {}
    for e in disc.iso.entries():
        if not (e.path.startswith("FIELD/") and e.path.endswith(".DAT")):
            continue
        try:
            f = FieldDat.from_file(disc.iso.read(e))
        except ValueError:
            continue
        strings = f.strings()
        if strings:
            name = e.path[6:-4]
            m = MapText(name, strings)
            for site in scan_sites(f):
                m.shown.setdefault(site.dialog, site.width)
                m.sites.setdefault(site.dialog, []).append(site)
            maps[name] = m
    return maps


def groups(maps: dict[str, MapText]) -> dict[str, list[str]]:
    """map name -> every map (itself included) with an identical string table."""
    by_key: dict[str, list[str]] = {}
    for m in maps.values():
        by_key.setdefault(m.key, []).append(m.name)
    return {name: sorted(by_key[m.key]) for name, m in maps.items()}


def propagate(overrides: dict[str, dict[int, str]],
              group_of: dict[str, list[str]]) -> tuple[dict[str, dict[int, str]], int]:
    """Copy each override to every map sharing its string table (`groups`); a map's own
    override wins for that map. Returns (overrides per map, how many lines were copied).
    Two maps of a group setting one string differently is a ValueError. The build
    (Builder._propagate) and `fs7 dialog preview` both read the mod's lines through this."""
    effective = {m: dict(o) for m, o in overrides.items()}
    copied = 0
    for name in sorted(overrides):
        for other in group_of.get(name, [name]):
            if other == name:
                continue
            target = effective.setdefault(other, {})
            for i, line in overrides[name].items():
                if i in overrides.get(other, {}):
                    continue   # the other map has its own version
                if i in target and target[i] != line:
                    raise ValueError(f"{name} and another map in its table group set string {i} "
                                     f"differently; give {other} its own override")
                if i not in target:
                    target[i] = line
                    copied += 1
    return effective, copied


def mod_overrides(folder) -> dict[str, dict[int, str]]:
    """mod/text/field/*.txt: map name -> {string index: line}, as the build reads them."""
    from pathlib import Path
    from . import textfile
    return {p.stem.upper(): textfile.load(p) for p in sorted(Path(folder).glob("[!.]*.txt"))}


def mod_line(folder, group_of: dict[str, list[str]], name: str, index: int) -> str | None:
    """The mod's line for `name` ## `index`, looked up through its table group the way the
    build copies it (a PILLAR_3 line can live in PILLAR_1.txt); None: FF7's line stays."""
    effective, _ = propagate(mod_overrides(folder), group_of)
    return effective.get(name, {}).get(index)


def shown_in(maps: dict[str, MapText], group: list[str], index: int) -> list[str]:
    return [g for g in group if index in maps[g].shown]


def _widest(pages: list[list[int]]) -> int:
    return max([w for p in pages for w in p] + [0])


def _lines(pages: list[list[int]]) -> int:
    return max([len(p) for p in pages] + [0])


def resize(win: Window, original: list[list[int]], new: list[list[int]]) -> Window | None:
    """The window a rewritten line gets at a resizable site: `win` itself when
    the line already fits (the rule `limits` applies), else enlarged to fit
    and shifted left/up to stay on screen; None when even that won't fit."""
    orig_w = _widest(original)
    limit = win.w - WRAP if win.w - WRAP >= orig_w else orig_w
    w, h = win.w, win.h
    if _widest(new) > limit:
        w = max(w, _widest(new) + MARGIN)
        if w > SCREEN_W - 2 * EDGE:
            w = max(win.w, _widest(new) + WRAP)       # exactly the room it needs
    if _lines(new) > max(_lines(original), 1):
        h = max(h, LINE * _lines(new) + PAD)
    if (w, h) == (win.w, win.h):
        return win
    if w > SCREEN_W - 2 * EDGE or h > SCREEN_H - 2 * EDGE:
        return None
    x = win.x if w == win.w or win.x + w <= SCREEN_W - EDGE else SCREEN_W - EDGE - w
    y = win.y if h == win.h or win.y + h <= SCREEN_H - EDGE else SCREEN_H - EDGE - h
    return Window(win.offset, x, y, w, h)


def resized_windows(m: MapText, measured: dict[int, tuple[list[list[int]], list[list[int]]]]
                    ) -> list[tuple[Site, Window]]:
    """(site, enlarged window) for every resizable site in map `m` whose
    rewritten line needs more room. `measured`: dialog id -> (original line's
    widths, new line's widths), as `font.measure` gives them."""
    out = []
    for i, (original, new) in sorted(measured.items()):
        for site in m.sites.get(i, ()):
            if site.window is not None:
                bigger = resize(site.window, original, new)
                if bigger is not None and bigger != site.window:
                    out.append((site, bigger))
    return out


def limits(maps: dict[str, MapText], group: list[str], index: int,
           original_widths: list[list[int]], new_widths: list[list[int]] | None = None,
           ) -> tuple[int | None, int | None, str]:
    """(max line width px, max lines per page, why) for string `index` of a table
    group, or (None, None, why) when no dialog window shows it (map names,
    menu text, unused lines): those have other limits, so nothing is checked.

    With `new_widths` (the rewritten line), sites whose window the build
    enlarges to fit are left out: only the windows that won't grow limit it."""
    orig_w = _widest(original_widths)
    orig_lines = max(_lines(original_widths), 1)
    sites = [s for g in group for s in maps[g].sites.get(index, ())]
    if not sites:
        return None, None, "not shown in a dialog window"
    note = ""
    if new_widths is not None:
        stuck = [s for s in sites if s.window is None or resize(s.window, original_widths, new_widths) is None]
        if not stuck:
            return None, None, "the build enlarges every window that shows it"
        if all(s.window is not None for s in stuck):
            note = f"; a resized window holds at most {MAX_W} px x {MAX_LINES} lines"
        sites = stuck
    windows = [s.width for s in sites if s.width]
    fitting = [w for w in windows if w - WRAP >= orig_w]
    if fitting:
        return min(fitting) - WRAP, orig_lines, f"window {min(fitting)} px{note}"
    return orig_w, orig_lines, "original line" + note

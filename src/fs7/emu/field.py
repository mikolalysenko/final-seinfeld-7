"""Field helpers: dialog windows and the loaded map's strings.

    from fs7.emu import field
    w = field.wait_text(m, "C'mon newcomer", limit=3000)   # runs (pressing Circle on finished
    print(w.text, w.index)                                 # windows) until a window shows it
    field.windows(m)                                       # every open window
    field.strings(m)                                       # the loaded map's dialog, decoded

The field engine keeps its message windows at 0x80083274, 0x30 bytes each
(T081): +0x00 pointer to the window's text buffer, which holds the text
typed so far with names and {TAB}s already expanded (FF7 text, 0xFF end);
+0x04 x, y, width, height (s16); +0x0C the size while it opens; +0x16 u16
the row being typed (0 = first; it counts rows the game wrapped); +0x18 u16
rows scrolled away; +0x1A u8 1 once a choice's hand is placed; +0x26 u16 the
choice hand's y inside the window (6 + 16 per text line), which keeps the
window's previous choice until the hand is placed (T150: 2 frames after the
text on PILLAR_1, ~10 on MD8BRDG); +0x2C state: 0 closed, 1 opening, 2
typing, 4 waiting to scroll (the page has more rows than the window: Circle
scrolls one row and typing goes on; T150), 6 finished (waiting for Circle),
7 closing, 13 stopped at a {PAUSE} (Circle types on; Kalm's collector,
ELMIN4_2, T125), 14 waiting at a page break ({NEW}: Circle shows the next
page; T105, MD1_1). Checked on the debug room's menus (STARTMAP), which are
ASK windows, MD1_1's dialog and PILLAR_1's Biggs. The map's script section
(strings included) sits at 0x80115000.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

from .. import font, text
from ..field import MAX_STRINGS
from . import ram as R

WINDOWS = 0x80083274
WINDOW_SIZE = 0x30
WINDOW_COUNT = 4
W_TEXT, W_RECT, W_ROW, W_HAND, W_CURSOR, W_STATE = 0x00, 0x04, 0x16, 0x1A, 0x26, 0x2C
LINE = 16                         # pixels per window text line; the hand sits at 6 + 16 * line
STATES = {0: "closed", 1: "opening", 2: "typing", 4: "scroll", 6: "waiting", 7: "closing", 13: "pause", 14: "page"}
WAITING = (4, 6, 13, 14)          # Circle scrolls a row, closes the window, types on past a {PAUSE}, or shows the next page
FINISHED = (6, 14)                # a whole page typed (4 is part of one)
HAND_SETTLE = 16                  # frames a finished window may still place a choice's hand (MD8BRDG ~10)


@dataclass
class Window:
    id: int
    state: int
    x: int
    y: int
    w: int
    h: int
    text: str
    index: int | None = None      # dialog index in the map's string table, when the text matches one
    cursor: int | None = None     # text line the choice hand points at (None: no choice)

    @property
    def status(self) -> str:
        return STATES.get(self.state, str(self.state))

    @property
    def lines(self) -> list[str]:
        return self.text.split("\n")

    @property
    def choice(self) -> str | None:
        """The option under the hand, stripped."""
        if self.cursor is None or self.cursor >= len(self.lines):
            return None
        return self.lines[self.cursor].strip()

    def as_dict(self) -> dict:
        return {"id": self.id, "state": self.status, "rect": [self.x, self.y, self.w, self.h],
                "text": self.text, "index": self.index, "cursor": self.cursor, "choice": self.choice}


def flat(s: str) -> str:
    """Text without tokens, quotes' spacing or line breaks, for matching what
    a window shows against a line in a .txt file."""
    s = re.sub(r"\{[A-Z ,.…\"0-9]+\}", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strings(m) -> list[str]:
    """The loaded map's dialog strings (section 1 of its .DAT, in RAM)."""
    base = R.FIELD_SCRIPT
    head = m.read(base, 8)
    off = struct.unpack_from("<H", head, 4)[0]
    table = base + off
    count = m.u16(table)
    if count == 0 and m.u16(table + 2) == 2 + 2 * MAX_STRINGS:
        count = MAX_STRINGS               # a full table stores its count as 0 (fs7.field, T151)
    if not 0 < count <= MAX_STRINGS:
        return []
    offs = struct.unpack(f"<{count}H", m.read(table + 2, 2 * count))
    out = []
    for o in offs:
        out.append(text.decode(m.read(table + o, 1024), stop_at_end=True))
    return out


NAME_CHARS = 9                    # a window prints at most 9 letters of a name (FIELD.BIN 0x800D7BC4)


def party_names(m) -> dict[str, str]:
    """{CLOUD} etc. -> what windows print for them: the save's names, cut
    to 9 letters (the opening's "Ex-SOLDIER" shows as "Ex-SOLDIE")."""
    out = {}
    for c, tok in enumerate(font.ORIGINAL_NAMES):
        raw = m.read(R.SAVEMAP + 0x54 + 0x84 * c + 0x10, 12).split(b"\xff")[0][:NAME_CHARS]
        out[tok] = text.decode(raw, stop_at_end=True)
    return out


def shown_forms(s: str, names: dict[str, str]) -> list[str]:
    """`s` as windows show it, flattened (flat): the whole string and each
    {NEW} page, with party names, {TAB}, {, } and the like printed."""
    pages = ["\n".join(page) for page in font.expand(s, names)]
    return [flat(x) for x in ["\n".join(pages)] + (pages if len(pages) > 1 else [])]


def windows(m, all_: bool = False) -> list[Window]:
    """The open windows (`all_`: closed ones too). `index` matches the text
    against the loaded map's strings as the window prints them (party names
    from the save), while typing or scrolling by its start."""
    out = []
    forms = None
    for i in range(WINDOW_COUNT):
        b = m.read(WINDOWS + WINDOW_SIZE * i, WINDOW_SIZE)
        ptr = struct.unpack_from("<I", b, W_TEXT)[0]
        state = struct.unpack_from("<H", b, W_STATE)[0]
        if not state and not all_:
            continue
        x, y, w, h = struct.unpack_from("<4h", b, W_RECT)
        t = text.decode(m.read(ptr, 512), stop_at_end=True) if 0x80000000 <= ptr < 0x80200000 else ""
        if t and not t.strip() and not all_:
            continue        # a counter (WSPCL: the reactor's countdown, "{TAB}{TAB}"): no one answers it (T294)
        cy = struct.unpack_from("<H", b, W_CURSOR)[0]
        placed = b[W_HAND] != 0            # the hand's y is the old choice's until it is placed
        win = Window(i, state, x, y, w, h, t, cursor=(cy - 6) // LINE if cy and placed and state == 6 else None)
        if t:
            if forms is None:
                names = party_names(m)
                forms = [shown_forms(s, names) for s in strings(m)]
            ft = flat(t)
            partial = win.state not in FINISHED
            win.index = next((n for n, fs in enumerate(forms) if ft and any(
                f and (f == ft or partial and f.startswith(ft)) for f in fs)), None)
        out.append(win)
    return out


def shown(m) -> str:
    """Text of every open window, joined."""
    return "\n".join(w.text for w in windows(m))


def wait_text(m, needle: str, limit: int = 6000, advance: bool = True, done: bool = True) -> Window:
    """Run until a window shows `needle` (compared without line breaks and
    token spacing). With `advance`, Circle closes windows that are finished
    and show something else; with `done`, wait until the window has finished
    typing. Never answers a choice (see choose). Returns the window."""
    want = flat(needle)
    start = m.frames
    pressed = 0
    since: dict[tuple, int] = {}
    while True:
        ws = windows(m)
        for w in ws:
            if want in flat(w.text) and (not done or w.state in WAITING):
                if done:
                    m.run(HAND_SETTLE)            # a choice's hand is placed a few frames after the text
                    w = next((x for x in windows(m) if x.id == w.id), w)
                return w
        if m.frames - start > limit:
            raise AssertionError(f"no window showed {needle!r} in {limit} frames "
                                 f"(windows: {[w.as_dict() for w in ws]}, {R.snapshot(m)})")
        if advance and any(_settled(m, w, since) and w.cursor is None for w in ws) and m.frames - pressed > 20:
            m.run(4, "circle")
            pressed = m.frames
        m.run(2)


def _settled(m, w: Window, since: dict[tuple, int]) -> bool:
    """`w` waits for Circle and has had time to place a choice's hand (so a
    window without one asks nothing). A page waiting to scroll, or stopped at
    a {PAUSE}, never asks."""
    if w.state not in WAITING:
        return False
    first = since.setdefault((w.id, w.state, w.text), m.frames)
    return w.state in (4, 13) or w.cursor is not None or m.frames - first >= HAND_SETTLE


def choose(m, option: str, limit: int = 600) -> Window:
    """With a choice window up (finished typing, hand showing), move the hand
    to the line containing `option` and press Circle. Returns the window as
    it was when Circle went down."""
    want = flat(option)
    start = m.frames
    while True:
        w = next((w for w in windows(m) if w.cursor is not None), None)
        if w is not None:
            break
        if m.frames - start > limit:
            raise AssertionError(f"no choice window in {limit} frames ({[x.as_dict() for x in windows(m)]})")
        m.run(2)
    lines = [flat(line) for line in w.lines]
    targets = [n for n, line in enumerate(lines) if want and want in line]
    if not targets:
        raise AssertionError(f"no option {option!r} in {w.lines}")
    # ASK can put a question above the first selectable line. Prefer the
    # complete answer, then try substring matches the native hand can reach.
    targets.sort(key=lambda n: lines[n] != want)
    for target in targets:
        visited = set()
        while w.cursor not in visited and w.cursor is not None:
            if w.cursor == target:
                m.tap("circle", 4, 12)
                return w
            visited.add(w.cursor)
            m.tap("down" if w.cursor < target else "up", 4, 12)
            w = next(x for x in windows(m) if x.id == w.id)
    raise AssertionError(f"no selectable option {option!r} in {w.lines}")


def advance(m, limit: int = 3000) -> int:
    """Press Circle through every window until none is open."""
    start = m.frames
    while windows(m):
        if m.frames - start > limit:
            raise AssertionError(f"dialog still open after {limit} frames: {[w.as_dict() for w in windows(m)]}")
        if any(w.state in WAITING for w in windows(m)):
            m.tap("circle", 4, 10)
        else:
            m.run(2)
    return m.frames - start


def converse(m, choices: list[str] | None = None, limit: int = 6000, quiet: int = 45) -> dict:
    """Go through a whole conversation: Circle on every finished window and
    page, and at each choice pick the next of `choices` (by text, as
    choose). Ends when no window has been open for `quiet` frames (scripts
    pause between lines, so one closed window isn't the end) or a request
    (battle, map jump, movie) takes over. Returns {texts, chosen, frames};
    `texts` is every page as it finished, in order. Raises if a choice comes
    up with no option left to pick, or the talk runs past `limit` frames."""
    choices = list(choices or [])
    texts: list[str] = []
    chosen: list[str] = []
    start = m.frames
    idle = 0
    seen: dict[int, tuple] = {}
    since: dict[tuple, int] = {}
    while idle < quiet:
        if m.frames - start > limit:
            raise AssertionError(f"conversation still going after {limit} frames: {[w.as_dict() for w in windows(m)]}")
        if m.u8(R.REQUEST):
            break
        ws = windows(m)
        if not ws:
            idle += 1
            m.run(1)
            continue
        idle = 0
        fresh = False
        for w in ws:
            if w.state in FINISHED and seen.get(w.id) != (w.state, w.text):
                if not texts or texts[-1] != w.text:
                    texts.append(w.text)
                seen[w.id] = (w.state, w.text)
                fresh = True
        if fresh:
            m.run(10)                       # a choice's hand is placed a few frames after its text
            continue
        ask = next((w for w in ws if w.state == 6 and w.cursor is not None), None)
        if ask is not None:
            if not choices:
                raise AssertionError(f"a choice came up with no option left to pick: {ask.lines}")
            option = choices.pop(0)
            choose(m, option)
            chosen.append(option)
            continue
        if any(_settled(m, w, since) for w in ws):
            m.tap("circle", 4, 10)
        else:
            m.run(2)
    return {"texts": texts, "chosen": chosen, "frames": m.frames - start}


NAMING = 6                        # REQUEST byte while the naming screen is up


def accept_name(m, limit: int = 900) -> int:
    """On the naming screen (request 6): Start (the cursor goes to the
    confirm box) and Circle, keeping the offered name (MD1_1's "Name? For
    the lawyers.", T105). Returns the frames it took."""
    start = m.frames
    while m.u8(R.REQUEST) == NAMING:
        if m.frames - start > limit:
            raise AssertionError(f"the naming screen is still up after {limit} frames ({R.snapshot(m)})")
        m.tap("start", 6, 30)
        # NAMEMENU.MNU +0xe54/+0xe60: Start selects the command column and
        # its End row. A map can request naming well before the overlay takes
        # input. Circle while the cursor is still on the alphabet types "A".
        if m.u8(R.REQUEST) == NAMING and m.u32(0x801D9024) == 1 and m.u8(0x801D9761) == 2:
            m.tap("circle", 6, 30)
    return m.frames - start

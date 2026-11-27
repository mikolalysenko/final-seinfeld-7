"""Field menu helpers: open the menu, the Status screen of a party member and
what it draws, and using an item from the field Item menu.

    from fs7.emu import menu
    s = menu.status(m, 1)              # field menu -> Status -> party slot 1
    s["header"], s["dead"], s["near_death"]
    e = menu.status(m, 1, page=2)      # the Effect page: every condition's label
    e["labels"][11], e["defend"]       # "Potato"; the labels drawn as active (white)
    menu.close(m)
    menu.use_item(m, "Phoenix Down", 1, names)   # Item -> Junior Mint -> George

What the Status screen shows about conditions (T091, docs/FORMATS.md "Field
menu"): outside battle only Fury and Sadness persist (character record
+0x1F: 0x20 Fury, 0x10 Sadness), drawn in magenta beside LV with labels 21
and 22 of the executable's menu table (the `[main]` table of
mod/text/menus.toml); Death is HP 0 (name and HP drawn red) and Near-death
is HP under a quarter (HP drawn yellow), without a label. Every other
condition ends with the battle. The `[status]` table (MENU/STATMENU.MNU) is
only drawn on page 3, Effect: every label, in Attack and Defend lists, white
when the equipment inflicts / protects against it, grey otherwise.
"""

from __future__ import annotations

import struct

from . import ram as R
from . import savemap as SM

MAIN_CURSOR = 0x8009A0D3      # u8: field main menu row (0 Item ... 4 Status ... 9 Save; rows the story hides count)
PICK_CURSOR = 0x8009A0E5      # u8: party member under the hand when a main menu command picks one
OVERLAY = 0x801D0000          # the open menu screen's overlay (STATMENU, ITEMMENU, LIMTMENU, ...)
STATUS_PAGE = 0x801D1968      # u8 (STATMENU loaded): Status page, 0 stats, 1 elements, 2 Effect (○ cycles)
STATUS_LABELS = 0x801D19C8    # STATMENU's condition labels (27 x 20 bytes, status bit order): mod [status]
ITEM_TOP = 0x801D3DF0         # u16 (ITEMMENU loaded): inventory slot at the top of the list
ITEM_ROW = 0x801D3DF9         # u8: row under the hand, relative to ITEM_TOP
ITEM_TARGET = 0x801D3E0B      # u8 (ITEMMENU loaded): party member under the hand when an item picks one
MENU_LABELS = 0x80049248      # the executable's menu table (12-byte slots; mod/text/menus.toml [main])
HEADER_LABEL = {5: 21, 4: 22}  # status bit -> menu table slot drawn beside LV (Fury, Sadness)
FLAGS = 0x1F                  # character record: 0x20 Fury, 0x10 Sadness (persist after battle)
FLAG_BITS = {0x20: 5, 0x10: 4}
CACHE_DEFEND = 0x48           # party cache u32: conditions the equipment protects against (Effect: Defend)
ROWS = {"item": 0, "magic": 1, "materia": 2, "equip": 3, "status": 4, "order": 5, "limit": 6, "config": 7,
        "phs": 8, "save": 9}
VISIBLE_ITEMS = 10            # item list rows on screen

# screen areas in the menu's 364 x 240 frame (scaled to the frame the core gives)
HEADER_BOX = (96, 32, 184, 45)     # the condition label beside LV
NAME_BOX = (58, 18, 145, 62)       # name, LV, HP, MP (red when HP is 0)
HP_BOX = (88, 44, 142, 55)         # HP digits (yellow below a quarter)
DEFEND_BOX = (56, 158, 350, 240)   # Effect page: the Defend list
ATTACK_BOX = (56, 84, 350, 158)    # Effect page: the Attack list


class MenuError(AssertionError):
    pass


def _text(raw: bytes) -> str:
    from .. import text
    return text.decode(raw, stop_at_end=True)


def is_open(m) -> bool:
    return m.u8(R.MODULE) == 7 and m.u8(R.REQUEST) == 9


def request(m, wait: int = 120, limit: int = 900) -> str | None:
    """Press △ on an idle field until it asks for the main menu (REQUEST 9).
    Returns None when it did, else why not. One press, as a player makes it,
    when the field loop runs; while the map is still loading (the loop not
    running: the pad does nothing yet, T185) △ is pressed again until it
    runs, for at most `limit` frames. A press the running loop ignored means
    the map's script locks the menu."""
    start = m.frames
    while True:
        ticks = set()
        for _ in range(6):
            ticks.add(m.u8(R.FIELD_TICK))
            m.run(1, "triangle")
        ticks.add(m.u8(R.FIELD_TICK))
        try:
            m.run_until(lambda: m.u8(R.REQUEST) == 9, wait, what="field menu open")
            return None
        except AssertionError:
            pass
        if len(ticks) > 1:
            return "the script locks it"
        if m.frames - start >= limit:
            return f"the map was still loading after {m.frames - start} frames (its field loop never ran)"


def open(m, settle: int = 60) -> int:       # noqa: A001 (menu.open reads well)
    """Open the field menu from an idle field (the map's script must allow it)."""
    start = m.frames
    if is_open(m):
        if not m.u8(R.PARTY_CHANGED):
            return 0
    else:
        if m.u8(R.MODULE) != 7 or m.u8(R.REQUEST) != 0:
            raise MenuError(f"the field menu needs an idle field ({R.snapshot(m)})")
        why = request(m)
        if why:
            raise MenuError(f"the field menu did not open on field {m.field_id()} ({why})")
    # After PRTYE the game loads LIMTMENU to refresh the party before setting up the main menu.
    m.run_until(lambda: not m.u8(R.PARTY_CHANGED), 900, what="field menu party refresh")
    m.run(settle)
    return m.frames - start


def close(m, limit: int = 600) -> int:
    """Back out of every screen and close the menu (✕ until the field resumes)."""
    start = m.frames
    if is_open(m):
        m.run_until(lambda: m.u8(R.REQUEST) == 0, limit, buttons="cross", on=6, off=24, what="field menu closed")
        m.run(10)
    return m.frames - start


def _move(m, addr: int, want: int, what: str, tries: int = 12, *, top: int | None = None) -> None:
    for attempt in range(tries + 1):
        have = m.u8(addr) + (m.u16(top) if top is not None else 0)
        if have == want:
            return
        if attempt == tries:
            raise MenuError(f"{what}: the hand did not reach row {want} (on {have})")
        m.tap("down" if want > have else "up", 6, 24)


def choose(m, row: int | str) -> None:
    """In the main menu: move the hand to `row` (index or name) and press ○."""
    row = ROWS[row] if isinstance(row, str) else row
    _move(m, MAIN_CURSOR, row, "main menu")
    m.tap("circle", 6, 40)


def status(m, slot: int, page: int = 0) -> dict:
    """Open the Status screen of party slot `slot` (opening the menu if
    needed) on `page` (0 stats, 1 elements, 2 Effect) and read it."""
    open(m)
    choose(m, "status")
    _move(m, PICK_CURSOR, slot, "party pick")
    m.tap("circle", 6, 90)
    for _ in range(3):
        if m.u8(STATUS_PAGE) == page:
            break
        m.tap("circle", 6, 50)
    if m.u8(STATUS_PAGE) != page:
        raise MenuError(f"Status page {page} not reached (on {m.u8(STATUS_PAGE)})")
    m.run(20)
    return status_screen(m, slot)


def status_screen(m, slot: int) -> dict:
    """What the open Status screen shows for party slot `slot`: the header
    condition labels (from the record's flags and the menu table in RAM),
    dead / near-death (from HP) and the pixels that confirm them; on the
    Effect page also the 27 condition labels (STATMENU's table in RAM) and
    which are drawn as active in Defend (the party cache's protection mask)."""
    char = SM.party(m)[slot]
    rec = SM.read_char(m, char)
    hp, max_hp = rec["hp"], rec["max_hp"]
    flags = rec["flags"]
    bits = [FLAG_BITS[f] for f in sorted(FLAG_BITS, reverse=True) if flags & f]
    page = m.u8(STATUS_PAGE)
    out = {"slot": slot, "char": char, "page": page, "flags": flags, "hp": hp, "max_hp": max_hp,
           "header": [menu_label(m, HEADER_LABEL[b]) for b in bits], "header_bits": bits,
           "dead": hp == 0, "near_death": 0 < hp < max_hp / 4,
           "pixels": {"header_magenta": pixels(m, HEADER_BOX, "magenta"), "name_red": pixels(m, NAME_BOX, "red"),
                      "hp_yellow": pixels(m, HP_BOX, "yellow")}}
    if page == 2:
        labels = status_labels(m)
        defend = struct.unpack("<I", m.read(SM.CACHE + SM.CACHE_SIZE * slot + CACHE_DEFEND, 4))[0]
        out["labels"] = labels
        out["defend_bits"] = [b for b in range(27) if defend >> b & 1]
        out["defend"] = [labels[b] for b in out["defend_bits"] if labels[b]]
        out["pixels"].update(defend_white=pixels(m, DEFEND_BOX, "white"), attack_white=pixels(m, ATTACK_BOX, "white"),
                             defend_text=pixels(m, DEFEND_BOX, "text"))
    return out


def status_labels(m) -> list[str]:
    """The Status screen's 27 condition labels as loaded (STATMENU open)."""
    raw = m.read(STATUS_LABELS, 20 * 27)
    return [_text(raw[20 * i:20 * i + 20]) for i in range(27)]


HEADER_FF7 = {5: "Fury", 4: "Sadness"}


def header_name(bit: int) -> str:
    """The label the build should draw beside LV for status bit `bit` (Fury
    5, Sadness 4): mod/text/menus.toml [main]'s replacement, else FF7's."""
    from .. import config, menus
    tables = {t.name: t for t in menus.load(config.MOD / "text" / "menus.toml")}
    ff7 = HEADER_FF7[bit]
    main = tables.get("main")
    return main.replacements.get(ff7, ff7) if main and ff7 in main.labels else ff7


def menu_label(m, n: int) -> str:
    """Slot n of the executable's menu table (0 Item ... 21 Fury, 22 Sadness)."""
    return _text(m.read(MENU_LABELS + 12 * n, 12))


def pixels(m, box: tuple[int, int, int, int], colour: str) -> int:
    """Pixels of a colour in a screen area given in the menu's 364 x 240 frame."""
    import numpy as np
    f = m.frame
    if f is None:
        return 0
    sx, sy = f.shape[1] / 364, f.shape[0] / 240
    x0, y0, x1, y1 = box
    a = f[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx), :3].astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mask = {"magenta": (r > 150) & (b > 150) & (g < 100),
            "red": (r > 150) & (g < 80) & (b < 80),
            "yellow": (r > 150) & (g > 150) & (b < 90),
            "white": (r > 200) & (g > 200) & (b > 200),
            "text": (r > 90) & (g > 90) & (b > 90) & (abs(r - b) < 40)}[colour]
    return int(np.count_nonzero(mask))


def use_item(m, item: int, target: int, close_after: bool = True) -> dict:
    """Use inventory item `item` (id) on party slot `target` from the field
    Item menu (opening the menu if needed), then back out (and close the
    menu unless `close_after` is False). Returns the record's HP and flags
    before and after."""
    index = SM.item_slot(m, item)
    if index is None:
        raise MenuError(f"item {item} is not in the inventory")
    char = SM.party(m)[target]
    before = {k: SM.read_char(m, char)[k] for k in ("hp", "mp", "flags")}
    count = SM.items(m)[index][1]
    open(m)
    choose(m, "item")
    m.run(20)
    # ITEMMENU keeps the hand on its last visible row while the window scrolls.
    _move(m, ITEM_ROW, index, "item list", tries=SM.ITEM_SLOTS + 2, top=ITEM_TOP)
    m.tap("circle", 6, 40)
    _move(m, ITEM_TARGET, target, "item target")
    m.tap("circle", 6, 90)
    after = {k: SM.read_char(m, char)[k] for k in ("hp", "mp", "flags")}
    used = SM.items(m)[index][1] != count or SM.item_slot(m, item) != index
    m.tap("cross", 6, 30)
    if close_after:
        close(m)
    return {"item": item, "target": target, "char": char, "before": before, "after": after, "used": used}


def _materia_words(m, char: int) -> tuple[list[int], list[int]]:
    """(the character's weapon + armor materia, the materia bag), non-empty words."""
    rec = SM.record(char)
    worn = [w for w in struct.unpack("<16I", m.read(rec + SM.WEAPON_MATERIA, 64)) if w != SM.EMPTY_MATERIA]
    bag = [w for w in struct.unpack(f"<{SM.MATERIA_SLOTS}I", m.read(SM.MATERIA, 4 * SM.MATERIA_SLOTS))
           if w != SM.EMPTY_MATERIA]
    return worn, bag


def materia_move(m, slot: int, close_after: bool = True) -> dict:
    """The Materia screen (the mod's Material) of party slot `slot`: move the
    hand onto the armor's slots (↓ →), take that materia off (△) into the bag, then pick
    the empty slot (○) and put the first materia of the list back (○), as a
    player rearranging the kit would (T309). Raises MenuError if the row is
    hidden or locked, or a move didn't take. Returns {char, worn, bag} before,
    after taking off and after putting back (materia ids)."""
    open(m)
    char = SM.party(m)[slot]
    shown = m.u16(R.SAVEMAP + 0xBA4 + 0x1C)
    if not shown >> ROWS["materia"] & 1:
        raise MenuError(f"the field menu hides Materia (rows shown {shown:#06x})")
    choose(m, "materia")
    _move(m, PICK_CURSOR, slot, "materia: party member")
    m.tap("circle", 6, 60)
    ids = lambda ws: [w & 0xFF for w in ws]           # noqa: E731
    worn0, bag0 = _materia_words(m, char)
    m.tap("down", 6, 40)                  # Check -> Arrange: the armor's row (some weapons have one slot)
    m.tap("right", 6, 40)
    m.tap("triangle", 6, 60)
    worn1, bag1 = _materia_words(m, char)
    if len(worn1) != len(worn0) - 1 or len(bag1) != len(bag0) + 1:
        raise MenuError(f"△ on a slot took nothing off (worn {ids(worn0)} -> {ids(worn1)})")
    m.tap("circle", 6, 60)
    m.tap("circle", 6, 60)
    worn2, bag2 = _materia_words(m, char)
    if len(worn2) != len(worn0) or len(bag2) != len(bag0):
        raise MenuError(f"○ ○ on the empty slot put nothing back (worn {ids(worn1)} -> {ids(worn2)})")
    if close_after:
        close(m)
    return {"char": char, "before": {"worn": ids(worn0), "bag": ids(bag0)},
            "taken_off": {"worn": ids(worn1), "bag": ids(bag1)}, "after": {"worn": ids(worn2), "bag": ids(bag2)}}


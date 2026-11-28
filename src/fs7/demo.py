"""Demo: Reactor (T294, T310): the bombing mission as a quick start, like FF7's
promotional demo discs: its own disc 1 plus a memory-card save.

    make demo                 # disc 1, then the demo disc: out/demo/ (main) or out/<branch>/demo/
    make demo-save            # = uv run python -m fs7.demo save [DEMO CUE]

**The demo disc** (`fs7 build --demo`, fs7.build.build_demo) is a copy of the
regular disc 1 with this module's field edits on top. They exist only there:
the regular build never imports this module, so the game's own three discs
(out/main/, the release) carry none of them (Mikola: "make sure the regular
build doesn't have those hacks"; tests/test_demo.py). They act while the demo's
member (`gate`, Elaine) is in the party:

* NMKIN_1 (the reactor door): FF7's PRTYE (Jerry, George) keeps her, IFPRTYQ-gated.
* NMKIN_5 (the core): Barret's bomb scene opens with SPLIT and ends with JOIN,
  which wait until every party member's field model has walked. NMKIN_5 is the
  one map of the mission with a model for her slot (`ti`, PC 02: FF7's own 1997
  demo disc took Tifa into this reactor, its moment 111-127 branches), hidden and
  never placed, so with her in the party the scene hung before the Scorpion. With
  her in the party the party is `split_party` around each SPLIT/JOIN, then all
  three again (a field temporary byte remembers it), so she still fights.
* MD8_1 (Sector 8, after the escape, Barret's "split up"): the `[[box]]` end card,
  "Thanks for playing", then GAMEOVER, which goes through the game-over screen
  back to the title, as the old demo discs did.

**The demo card** (`make demo-save`) plays the demo disc headless from New Game
to the reactor's front door (the real opening, the first fight, Biggs's and
Barret's naming screens, the gate; fs7.demoplay), puts the loadout of
mod/demo/demo.toml into the save (Jerry, George and Elaine, four polished Cameos,
stats, items, the Materia menu shown), saves it through the game's own Save
screen to FILE 01 of memory card 1, and checks it by booting again with the card
in and choosing Continue. Next to the demo disc it writes:

* `fs7-demo-reactor.mcd`  the 128 KiB memory card (raw .mcd/.mcr) with the one save;
* `demo-reactor.state`    PCSX ReARMed state just after Continue (same core only);
* `demo-reactor.png`      the menu after Continue: the party of three;
* `demo-reactor.json`     what is in it: build, commit, map, moment, party, kit.

Play the card on the demo disc: on the regular discs NMKIN_5's bomb scene hangs
with Elaine along, and Sector 8 has no end card.
"""

from __future__ import annotations

import hashlib
import json
import struct
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import config, dialog, text
from .emu import ram as R
from .field import FieldDat

DEMO_TOML = Path("demo") / "demo.toml"         # under mod/
KEYS = {"party", "gate", "party_maps", "split_party", "split_maps", "setup", "items", "box", "save", "menu"}
BOX_KEYS = {"name", "map", "entity", "script", "at", "y", "text", "then", "window"}
SETUP_UNSUPPORTED = {"party", "items", "leader", "refresh"}   # party/items have their own keys
PRTYE, IFPRTYQ, JMPF, IFUB, SETBYTE, GAMEOVER, JOIN, SPLIT = 0xCA, 0xCB, 0x10, 0x14, 0x80, 0xFF, 0x08, 0x09
TEMP_FLAG = 0xF0           # B5[0xF0]: "the demo party was split" (NMKIN_5 uses B5 0x00-0x0E)
CARD = "fs7-demo-reactor.mcd"
STATE = "demo-reactor.state"
CARD_SIZE = 128 * 1024
SAVE_FILE = 0x2000         # FILE 01 = block 1 of the card


class DemoError(ValueError):
    pass


@dataclass
class Box:
    name: str
    map: str
    entity: str | int
    script: int
    at: str
    text: str
    y: int = 60
    then: str = ""
    window: int = 3


@dataclass
class Demo:
    party: list[str]
    gate: str
    party_maps: list[str]
    split_party: list[str]
    split_maps: list[str]
    setup: dict
    items: dict[str, int]
    boxes: list[Box] = field(default_factory=list)
    save: dict = field(default_factory=dict)
    source: Path | None = None
    menu: list[str] = field(default_factory=list)     # field menu rows the save shows (fs7.emu.menu.ROWS)


def path(mod: Path | None = None) -> Path:
    return (mod or config.MOD) / DEMO_TOML


def load(p: Path | None = None) -> Demo:
    """mod/demo/demo.toml, checked for shape (names are resolved against a disc)."""
    p = p or path()
    data = tomllib.loads(p.read_text())
    unknown = set(data) - KEYS
    if unknown:
        raise DemoError(f"{p.name}: unknown keys {sorted(unknown)} (known: {', '.join(sorted(KEYS))})")
    party = [str(x) for x in data.get("party", [])]
    if not 1 <= len(party) <= 3:
        raise DemoError(f"{p.name}: party needs 1 to 3 members")
    gate = str(data.get("gate", ""))
    if gate not in party:
        raise DemoError(f"{p.name}: gate must be a member of the party (the one the normal game hasn't yet)")
    split_party = [str(x) for x in data.get("split_party", [])]
    if gate in split_party or not 1 <= len(split_party) <= 3:
        raise DemoError(f"{p.name}: split_party is 1-3 members without the gate")
    setup = dict(data.get("setup", {}))
    bad = SETUP_UNSUPPORTED & set(setup)
    if bad:
        raise DemoError(f"{p.name}: [setup] can't set {sorted(bad)} (party and [items] are their own keys)")
    items = {str(k): int(v) for k, v in data.get("items", {}).items()}
    from .emu.menu import ROWS
    menu = [str(r).lower() for r in data.get("menu", [])]
    if set(menu) - set(ROWS):
        raise DemoError(f"{p.name}: menu rows are {', '.join(ROWS)}, not {sorted(set(menu) - set(ROWS))}")
    if any(not 1 <= q <= 99 for q in items.values()):
        raise DemoError(f"{p.name}: [items] quantities are 1-99")
    boxes = []
    for i, b in enumerate(data.get("box", [])):
        where = f"{p.name} box {i + 1}"
        unknown = set(b) - BOX_KEYS
        missing = {"map", "entity", "script", "at", "text"} - set(b)
        if unknown or missing:
            raise DemoError(f"{where}: " + "; ".join(([f"unknown keys {sorted(unknown)}"] if unknown else [])
                                                      + ([f"missing {sorted(missing)}"] if missing else [])))
        if b.get("then", "") not in ("", "gameover"):
            raise DemoError(f"{where}: then must be \"gameover\" or absent")
        boxes.append(Box(name=str(b.get("name", i + 1)), map=str(b["map"]).upper(), entity=b["entity"],
                         script=int(b["script"]), at=str(b["at"]), text=str(b["text"]), y=int(b.get("y", 60)),
                         then=str(b.get("then", "")), window=int(b.get("window", 3))))
    return Demo(party, gate, [str(m).upper() for m in data.get("party_maps", [])], split_party,
                [str(m).upper() for m in data.get("split_maps", [])], setup, items, boxes,
                dict(data.get("save", {})), p, menu)


def char_ids(names: list[str]) -> list[int]:
    from .emu.names import CHARACTERS
    from .limits import character_files
    cast = config.cast()
    by = {stem: CHARACTERS.index(key) for stem, key in character_files(cast).items()}
    by.update({str(v).lower(): CHARACTERS.index(k) for k, v in cast.get("party", {}).items() if k in CHARACTERS})
    by.update({k: i for i, k in enumerate(CHARACTERS)})
    try:
        return [by[n.lower()] for n in names]
    except KeyError as e:
        raise DemoError(f"no party member {e.args[0]!r}") from None


# -- the disc side: field scripts, gated on the demo member being in the party ------------------

def _prtye(ids: list[int]) -> bytes:
    return bytes([PRTYE] + ids + [0xFE] * (3 - len(ids)))


def gated(who: int, code: bytes) -> bytes:
    """`code` run only while character `who` is in the party: IFPRTYQ who, skip."""
    return bytes([IFPRTYQ, who, len(code) + 1]) + code


def gate_party(f: FieldDat, who: int, ids: list[int]) -> tuple[FieldDat, int]:
    """Before every PRTYE of the map: if `who` is in the party, PRTYE `ids`
    and skip the map's own (the normal game runs FF7's as it was)."""
    from .fieldmusic import decoded, insert
    s = f.script
    inserts = [(o, gated(who, _prtye(ids) + bytes([JMPF, 1 + 4])), True)
               for _, _, ins in decoded(s) for o in ins if s[o] == PRTYE]
    if not inserts:
        return f, 0
    f, _ = insert(f, inserts)
    return f, len(inserts)


def wrap_splits(f: FieldDat, who: int, during: list[int], after: list[int]) -> tuple[FieldDat, int]:
    """Around every SPLIT and JOIN: if `who` is in the party, set it to
    `during` (and B5[TEMP_FLAG] = 1) before, and back to `after` after."""
    from .fieldmusic import decoded, insert
    s = f.script
    before = gated(who, bytes([SETBYTE, 0x50, TEMP_FLAG, 1]) + _prtye(during))
    back = _prtye(after) + bytes([SETBYTE, 0x50, TEMP_FLAG, 0])
    restore = bytes([IFUB, 0x50, TEMP_FLAG, 1, 0, len(back) + 1]) + back    # IFUB B5[flag] == 1
    inserts = []
    for _, _, ins in decoded(s):
        for o in ins:
            if s[o] in (SPLIT, JOIN):
                inserts += [(o, before, True), (o + dialog.instruction_length(s, o), restore, True)]
    if not inserts:
        return f, 0
    f, _ = insert(f, inserts)
    return f, len(inserts) // 2


def window_for(font, s: str, names: dict[str, str], y: int) -> dialog.Window:
    """A window that fits `s` (every page), centred across the screen."""
    from . import font as F
    pages = F.measure(font, s, names)
    w = min(max(w for p in pages for w in p) + dialog.MARGIN, dialog.SCREEN_W - 2 * dialog.EDGE)
    h = dialog.LINE * max(len(p) for p in pages) + dialog.PAD
    if y + h > dialog.SCREEN_H - dialog.EDGE:
        raise DemoError(f"a box {h} px tall at y {y} runs off the screen")
    return dialog.Window(0, (dialog.SCREEN_W - w) // 2, y, w, h)


def add_box(f: FieldDat, box: Box, font, names: dict[str, str], who: int) -> tuple[FieldDat, int]:
    """The map with `box` at its anchor, only while `who` is in the party:
    WINDOW, MESSAGE of a new string (appended to the table), GAMEOVER when
    `then` says so. Returns (map, the string's index)."""
    from .fieldmusic import Hook, HookError, insert, resolve
    strings = f.strings()
    idx = len(strings)
    if idx >= 256:
        raise DemoError(f"{box.map}: the string table is full")
    f = f.with_strings(strings + [text.encode(box.text, terminate=False)], append=True)
    try:
        at, pre, _, _ = resolve(f, Hook(box.map, box.entity, box.script, "demo", at=box.at))
    except HookError as e:
        raise DemoError(f"demo box {box.name}: {e}") from None
    win = window_for(font, box.text, names, box.y)
    code = bytes([dialog.WINDOW, box.window]) + win.pack() + bytes([dialog.MESSAGE, box.window, idx])
    if box.then == "gameover":
        code += bytes([GAMEOVER])
    f, _ = insert(f, [(at, gated(who, code), pre)])
    return f, idx


def apply(builder, demo: Demo) -> list[str]:
    """The gated field edits on a Builder (every disc: field maps are the same
    on each). Returns what it did, for the build log."""
    from . import font as F
    notes = []
    who = char_ids([demo.gate])[0]
    ids = char_ids(demo.party)
    for name in demo.party_maps:
        f, n = gate_party(builder._field(name), who, ids)
        if not n:
            raise DemoError(f"demo party_maps: {name} has no PRTYE")
        builder.pending_fields[name] = f
        notes.append(f"{name}: {n} PRTYE keep {demo.gate}")
    during = char_ids(demo.split_party)
    for name in demo.split_maps:
        f, n = wrap_splits(builder._field(name), who, during, ids)
        if not n:
            raise DemoError(f"demo split_maps: {name} has no SPLIT or JOIN")
        builder.pending_fields[name] = f
        notes.append(f"{name}: {n} SPLIT/JOIN without {demo.gate}")
    if demo.boxes:
        font = F.Font.from_disc(builder.disc)
        party_names = F.party_names(builder.mod)
        for box in demo.boxes:
            f, idx = add_box(builder._field(box.map), box, font, party_names, who)
            builder.pending_fields[box.map] = f
            notes.append(f"{box.map}: box {box.name!r} (string {idx})" + (", then GAMEOVER" if box.then else ""))
    builder.log("demo (gated on " + demo.gate + " in the party): " + "; ".join(notes))
    return notes


# -- the save ------------------------------------------------------------------------------------

DEMO_IMAGE = "final-seinfeld-7-demo-disc1.bin"     # "disc1" in the name: the play page's picker lists it


def is_demo_image(image: Path) -> bool:
    return Path(image).name.startswith("final-seinfeld-7-demo-disc")


def disc_dir(channel: str | None = None) -> Path:
    """Where `fs7 build --demo` puts the demo disc: out/demo/ for main (the play
    page's "Demo disc"), out/<branch>/demo/ for a branch."""
    from .tasks import channel as current
    ch = channel or current()
    return config.OUT / "demo" if ch == "main" else config.OUT / ch / "demo"


def demo_image(regular: Path) -> Path:
    """The demo disc made from regular disc 1 `regular` (out/<channel>/...disc1.bin)."""
    regular = Path(regular)
    directory = regular.parent.parent if regular.parent.name == "main" else regular.parent
    return directory / "demo" / DEMO_IMAGE


def demo_dir(image: Path) -> Path:
    """The folder of a demo disc's card: beside the demo disc."""
    image = Path(image)
    return image.parent if is_demo_image(image) else image.parent / "demo"


def card_for(image: Path) -> Path:
    return demo_dir(image) / CARD


def card_key(card: Path) -> str:
    return hashlib.sha1(Path(card).read_bytes()).hexdigest()[:10]


MENU_SHOWN = R.SAVEMAP + 0xBA4 + 0x1C      # B2[0x1C]: field menu rows shown, bit n = row n (fs7.emu.menu.ROWS)


def put_kit(m, demo: Demo, names) -> dict:
    """The loadout into the running game's savemap: party (both copies: the
    field's at +0xCAD is what IFPRTYQ reads), [setup], [items] stacks set,
    the `menu` rows shown; then the menu's party refresh. Returns what the
    refresh reports.

    FF7 hides Materia until the Sector 7 pub (MD1STIN sets B2[0x1C] to 0x02FB
    after the intro; MDS7PB_1 to 0xFEFF): with the save's loadout the player
    could not open it (T309), so the demo shows it."""
    from .emu import savemap
    from .emu.menu import ROWS
    shown = m.u16(MENU_SHOWN)
    for row in demo.menu:
        shown |= 1 << ROWS[row]
    m.poke(MENU_SHOWN, shown.to_bytes(2, "little"))
    s = savemap.Setup.parse({**demo.setup, "party": demo.party}, names)
    held = [(i, q) for i, q in savemap.items(m) if i is not None]
    want = {savemap.inventory_id(names, n): q for n, q in demo.items.items()}
    s.items = [(i, want.pop(i, q)) for i, q in held] + list(want.items())
    report = savemap.apply(m, s)
    m.poke(R.SAVEMAP + 0xCAD, bytes(s.party + [0xFF] * (3 - len(s.party))))
    return report


MENU_LOCKS = R.SAVEMAP + 0xBA4 + 0x1E      # B2[0x1E]: bits 8-9 lock Save (save points clear them)
TITLE_HAND = 0x80077F6E                    # u8: the title menu hand's y (111: Continue)


def at_title(m) -> bool:
    """The title menu is up (NEW SHOW / Continue?): its hand stands on one of
    the two rows and the savemap is New Game's again (moment 0). The module
    byte still reads 7 after a game over, so it can't tell."""
    return m.u8(TITLE_HAND) in (99, 111) and m.u16(R.GAME_MOMENT) == 0


def save_to_card(m, limit: int = 3000) -> bytes:
    """Save through the game's Save screen to SLOT 1, FILE 01, as at a save
    point (its lock bits cleared for the moment), and return the card."""
    from .emu import menu
    m.poke(MENU_LOCKS, (m.u16(MENU_LOCKS) & 0xFCFF).to_bytes(2, "little"))
    card = m.core.save_ram()
    if len(card) != CARD_SIZE:
        raise DemoError("the core has no memory card 1")
    before = bytes(card[SAVE_FILE:SAVE_FILE + 0x200])
    menu.open(m)
    menu.choose(m, "save")
    m.run(60)
    start = m.frames
    while card[0x80] != 0x51 or bytes(card[SAVE_FILE:SAVE_FILE + 0x200]) == before:
        if m.frames - start > limit:
            raise DemoError(f"the save never reached the card ({R.snapshot(m)})")
        m.tap("circle", 8, 112)        # SLOT 1; FILE 01; "Are you sure you want to save?" Yes
    m.run(400)                         # "Saving. Do not remove Memory card." until the file shows
    data = bytes(card)
    menu.close(m)
    return data


def continue_from_card(m, card: bytes, limit: int = 3000) -> int:
    """Boot this Machine's image with `card` as memory card 1, Continue, load
    FILE 01 of SLOT 1. Returns the frame the field came up."""
    from .emu.boot import TITLE_FRAMES
    m.load(m.image)
    ram = m.core.save_ram()
    if len(ram) != len(card):
        raise DemoError(f"memory card 1 is {len(ram)} bytes, the demo card {len(card)}")
    ram[:] = bytearray(card)
    m.run(TITLE_FRAMES)
    for _ in range(4):                 # past the logos and the intro
        m.tap("circle")
        m.run(60)
    m.run(600)
    for _ in range(4):                 # with a save on the card the hand starts on Continue
        if m.u8(TITLE_HAND) == 111:
            break
        m.run(20, "down")
        m.run(60)
    start = m.frames
    while not m.field_id():
        if m.frames - start > limit:
            raise DemoError(f"Continue did not load the save ({R.snapshot(m)})")
        m.tap("circle", 8, 150)        # Continue?; SLOT 1; FILE 01
    m.wait_field()
    return m.frames


def make_save(image: Path, out: Path | None = None, log=print) -> Path:
    """Play to the reactor's door, put the kit in, save to the card, check it
    with Continue; write the card, a state, a picture and a JSON next to it."""
    from .demoplay import Run
    from .emu import names as N
    from .emu import savemap, walk
    from .emu.boot import Machine
    image = Path(image)
    demo = load()
    out = out or demo_dir(image)
    out.mkdir(parents=True, exist_ok=True)
    shots = out / "shots"
    shots.mkdir(exist_ok=True)
    names = N.load(str(image))
    with Machine(image) as m:
        run = Run(m, shots, on_battle=lambda b: b.kill())
        for stage in ("boot", "station", "first-fight", "to-reactor"):
            run.stage(stage)
            log(f"demo save: {stage} done ({run.info()})")
        report = put_kit(m, demo, names)
        walk.until_free(m)
        log(f"demo save: kit in: party {savemap.party(m)}")
        card = save_to_card(m)
        (out / CARD).write_bytes(card)
        continue_from_card(m, card)
        walk.until_free(m)
        got = {"field": m.field_id(), "moment": m.u16(R.GAME_MOMENT), "party": savemap.party(m),
               "field_party": list(m.read(R.SAVEMAP + 0xCAD, 3)),
               "cache": {slot: savemap.read_cache(m, slot) for slot in range(3)}}
        if got["party"] != char_ids(demo.party):
            raise DemoError(f"the card loads with the party {got['party']}")
        m.run(30)
        (out / STATE).write_bytes(m.save_state())
        menu_png = out / "demo-reactor.png"
        from .emu import menu
        menu.open(m)
        m.run(30)
        m.shot(menu_png)
        menu.close(m)
    import subprocess
    commit = subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    from .scenario import image_key
    meta = {"card": CARD, "file": "SLOT 1, FILE 01", "state": STATE, "image": str(image),
            "build_key": image_key(image), "commit": commit, "made": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
            "map": "NRTHMK", **{k: v for k, v in got.items() if k != "cache"},
            "cameos": {slot: c["summons"] for slot, c in got["cache"].items()},
            "max_hp_mp": {slot: [c["max_hp"], c["max_mp"]] for slot, c in got["cache"].items()},
            "kit": str(demo.source.relative_to(config.ROOT)) if demo.source else None,
            "refresh": {k: v for k, v in (report or {}).items() if k in ("took",)}}
    (out / "demo-reactor.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"demo save: {out / CARD} (FILE 01), {out / STATE}")
    return out / CARD


def main(argv: list[str] | None = None) -> int:
    """python -m fs7.demo save [CUE] | play [CUE] ..."""
    import argparse
    import sys
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "play":
        from . import demoplay
        return demoplay.main(args[1:])
    p = argparse.ArgumentParser(prog="python -m fs7.demo", description=__doc__.split("\n\n")[0])
    p.add_argument("action", choices=["save", "play"])
    p.add_argument("image", nargs="?", help="the demo disc's .cue (default: out/demo/ on main, out/<branch>/demo/)")
    p.add_argument("--out", help="default: beside the demo disc")
    a = p.parse_args(args)
    from .tasks import channel
    image = Path(a.image) if a.image else (disc_dir(channel()) / DEMO_IMAGE).with_suffix(".cue")
    if not image.with_suffix(".bin").exists():
        raise SystemExit(f"no demo disc at {image}: make demo first")
    make_save(image, Path(a.out) if a.out else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

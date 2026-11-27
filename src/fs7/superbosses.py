"""Mulligan and Final Notice: the optional Weapons' item reactions and lines (T125).

docs/SUPERBOSSES.md has the design. The build patches FF7's own AI scripts
for Emerald Weapon (scene 246, enemy slot 0) and Ruby Weapon (scene 245,
enemy slot 1) by inserting short snippets; every original instruction stays,
in order, so stats, attacks, the eyes, the tentacles and the timer behave as
FF7 shipped them:

* **Mulligan** (Emerald): an opener; Kramer's Titleist (item 104, the old
  Guide Book) thrown at it gets a line and sets a flag; the next
  time its main script would fire Aire Tam Storm (Mulligan Storm) while the
  eyes are open, it "takes a mulligan" instead: one Storm delayed a turn,
  never an automatic win. George and Jerry's golf-ball payoff on its death.
* **Final Notice** (Ruby): Bookman's opener, one line for a crowd (Card
  Revoked follows, as in FF7) and one for the classic single borrower;
  returning Tropic of Cancer (item 105) gets Bookman's line and waives the
  next Late Fee (Ruby Ray): that turn is only the line. The account-closed
  line on its death.

Jerry has had Tropic of Cancer since 1971: `new_game = 1` on its [item.105]
in mod/battle/superbosses.toml puts it in the new-game inventory. The lines
live in mod/text/battle/superbosses.toml (FF7 battle text, one message box
each); without that file the build leaves both scenes alone.

How the items are noticed (found in the emulator, T125): the counter script
(slot 2) does not run for every hit (Emerald skipped it for one item and
ran it for another with an identical record), so it can't carry the
reaction alone. Instead each item inflicts a condition the boss is open to:
the Titleist Darkness, the book Fury (DeathForce and Resist, which would do
nothing at all, don't take from an item). The boss's counter, when it runs,
and its main script, at the start of every turn, look for their own
carrier, clear it, set FLAG and show the line, so the condition is gone
before the boss acts and never changes an attack. When the counter does
run, 0x2000 holds the command (4 = Item) and 0x2150 the item id.

A line shows the FF7 way: SAY, then PERFORM command 0x24 (attack 0), which
queues the message and holds the battle while it is up (Guard Scorpion's
chatter, scene 81). A bare SAY waits for the owner's next action.
Addresses below 0x400 are the owner's own variables; FLAG is a byte
neither boss's scripts use.
"""

from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

from . import battle

TITLEIST = 104            # KERNEL item: Guide Book in FF7
BOOK = 105                # KERNEL item: unused in FF7

RUBY_SCENE, RUBY_SLOT = 245, 1
EMERALD_SCENE, EMERALD_SLOT = 246, 0
LATE_FEE = 0x03CB         # Ruby Ray
STORM = 0x03E1            # Aire Tam Storm
STORM_DONE = 0x040A       # Emerald main: the POP/END every state branch ends on
COUNTER_START = {RUBY_SCENE: 0x0025, EMERALD_SCENE: 0x0000}   # after Ruby's HP bookkeeping

SELF, ENEMIES = 0x2060, 0x20A0
STATUS = 0x4000           # + bit: the actor's conditions
CARRIER = {TITLEIST: 26, BOOK: 5}    # Darkness, Fury: what each item inflicts (mod/battle/superbosses.toml)
FLAG = 0x0380             # 1 = an item reaction is pending (Ruby: waive a Late Fee; Emerald: skip a Storm)
SHOW = 0x24               # PERFORM command: show the SAY line, battle held

INIT, MAIN, COUNTER, DEATH = 0, 1, 2, 3
LINES_FILE = ("text", "battle", "superbosses.toml")
LINES = {
    "final_notice": ("crowd", "alone", "book", "waived", "closed"),
    "mulligan": ("opener", "titleist", "mulligan", "closed"),
}


class Snippet:
    """AI ops in order, with labels. Synthetic positions (from `start`, above
    any real script offset) keep them apart from the script's own ops, which
    battle.assemble needs to move jump targets."""

    def __init__(self, start: int):
        self.ops: list[battle.Op] = []
        self.pos = start
        self.labels: dict[str, int] = {}
        self._fix: list[tuple[int, str]] = []

    def _add(self, code: int, arg: bytes = b"") -> Snippet:
        self.ops.append(battle.Op(self.pos, code, arg))
        self.pos += 1
        return self

    def value(self, address: int, size: int = 1) -> Snippet:      # 0x01 byte, 0x02 word
        return self._add(size, address.to_bytes(2, "little"))

    def address(self, address: int, size: int = 1) -> Snippet:
        return self._add(0x10 | size, address.to_bytes(2, "little"))

    def const(self, value: int) -> Snippet:
        size = 1 if value < 0x100 else 2 if value < 0x10000 else 3
        return self._add(0x5F + size, value.to_bytes(size, "little"))

    def op(self, code: int) -> Snippet:
        return self._add(code)

    def say(self, line: bytes) -> Snippet:
        return self._add(battle.SAY, line + b"\xff")

    def jump(self, code: int, target: int | str) -> Snippet:
        """0x70 if false / 0x72 always, to an original op's position or a label."""
        if isinstance(target, str):
            self._fix.append((len(self.ops), target))
            target = 0
        return self._add(code, target.to_bytes(2, "little"))

    def label(self, name: str) -> Snippet:
        self.labels[name] = self.pos
        return self

    def set_flag(self, value: int) -> Snippet:
        return self.address(FLAG).const(value).op(0x90)

    def done(self) -> list[battle.Op]:
        for i, name in self._fix:
            self.ops[i] = replace(self.ops[i], arg=self.labels[name].to_bytes(2, "little"))
        return self.ops


def _index(ops: list[battle.Op], pos: int) -> int:
    for i, op in enumerate(ops):
        if op.pos == pos:
            return i
    raise ValueError(f"no instruction at {pos:#06x}")


def insert(ops: list[battle.Op], before: int, snippet: list[battle.Op], take_jumps: bool = True) -> list[battle.Op]:
    """`snippet` spliced in before the op at `before`. With take_jumps, the
    script's own jumps to that op land on the snippet instead."""
    i = _index(ops, before)
    if take_jumps:
        first = snippet[0].pos.to_bytes(2, "little")
        ops = [replace(op, arg=first) if op.code in battle.JUMPS and battle._u16(op.arg, 0) == before else op
               for op in ops]
    return ops[:i] + snippet + ops[i:]


def _says(s: Snippet, lines: list[bytes]) -> Snippet:
    for line in lines:
        s.say(line).const(SHOW).const(0).op(0x92)
    return s


def _carrier(s: Snippet, item: int, otherwise: int | str) -> Snippet:
    """Continue if the owner carries `item`'s status; clear it."""
    bit = STATUS + CARRIER[item]
    s.value(SELF, 2).value(bit, 0).op(0x80).const(1).op(0x40).jump(0x70, otherwise)
    return s.address(SELF, 2).address(bit, 0).op(0x80).const(0).op(0x90)


def _attack_sites(ops: list[battle.Op], attack: int) -> list[tuple[int, int]]:
    """(position of `push 0x20`, position after PERFORM) of each enemy attack `attack`."""
    out = []
    for k in range(len(ops) - 3):
        a, b, c = ops[k:k + 3]
        if (a.code, a.arg, b.code, c.code) == (0x60, b"\x20", 0x61, 0x92) and battle._u16(b.arg, 0) == attack:
            out.append((a.pos, ops[k + 3].pos))
    return out


def _before_end(ops: list[battle.Op]) -> int:
    if not ops or ops[-1].code != battle.END:
        raise ValueError("script does not end with END")
    return ops[-1].pos


def _guard(ops: list[battle.Op], attack: int, line: list[bytes], skip_to: int | None, start: int) -> list[battle.Op]:
    """Before each `attack` the script performs: if FLAG is set, clear it,
    show `line` and jump to `skip_to` (default: past that PERFORM)."""
    sites = _attack_sites(ops, attack)
    if not sites:
        raise ValueError(f"attack {attack:#06x} not performed by this script")
    for n, (at, after) in enumerate(sites):
        s = Snippet(start + 0x40 * n)
        s.value(FLAG).jump(0x70, at).set_flag(0)
        _says(s, line).jump(0x72, after if skip_to is None else skip_to)
        guard = s.done()
        first = guard[0].pos.to_bytes(2, "little")
        ops = [replace(op, arg=first) if op.code in battle.JUMPS and battle._u16(op.arg, 0) == at else op
               for op in ops]
        ops = insert(ops, at, guard, take_jumps=False)
    return ops


def _reaction(ops: list[battle.Op], at: int, item: int, line: list[bytes], start: int,
              end: bool) -> list[battle.Op]:
    """Before `at`: if the owner carries `item`'s status, clear it, set FLAG
    and show `line`; then END (the counter: no counterattack this time) or
    carry on (main: the turn goes ahead)."""
    s = Snippet(start)
    _carrier(s, item, at).set_flag(1)
    _says(s, line)
    if end:
        s.op(battle.END)
    return insert(ops, at, s.done(), take_jumps=False)


def patch_ruby(scripts: list, lines: dict[str, list[bytes]]) -> list:
    scripts = list(scripts)
    init = scripts[INIT]
    s = Snippet(0xF000)
    (s.value(ENEMIES, 2).op(0x83).const(1).op(0x44).jump(0x70, "alone"))
    _says(s, lines["crowd"]).jump(0x72, _before_end(init)).label("alone")
    _says(s, lines["alone"])
    scripts[INIT] = insert(init, _before_end(init), s.done())
    scripts[COUNTER] = _reaction(scripts[COUNTER], COUNTER_START[RUBY_SCENE], BOOK, lines["book"], 0xF100, True)
    scripts[MAIN] = _reaction(scripts[MAIN], scripts[MAIN][0].pos, BOOK, lines["book"], 0xF180, False)
    scripts[MAIN] = _guard(scripts[MAIN], LATE_FEE, lines["waived"], None, 0xF200)
    scripts[DEATH] = insert(scripts[DEATH], scripts[DEATH][0].pos, _says(Snippet(0xF400), lines["closed"]).done())
    return scripts


def patch_emerald(scripts: list, lines: dict[str, list[bytes]]) -> list:
    scripts = list(scripts)
    init = scripts[INIT]
    scripts[INIT] = insert(init, _before_end(init), _says(Snippet(0xF000), lines["opener"]).done())
    scripts[COUNTER] = _reaction(scripts[COUNTER], COUNTER_START[EMERALD_SCENE], TITLEIST, lines["titleist"],
                                 0xF100, True)
    scripts[MAIN] = _reaction(scripts[MAIN], scripts[MAIN][0].pos, TITLEIST, lines["titleist"], 0xF180, False)
    scripts[MAIN] = _guard(scripts[MAIN], STORM, lines["mulligan"], STORM_DONE, 0xF200)
    scripts[DEATH] = insert(scripts[DEATH], scripts[DEATH][0].pos, _says(Snippet(0xF400), lines["closed"]).done())
    return scripts


PATCHES = {RUBY_SCENE: (RUBY_SLOT, "final_notice", patch_ruby),
           EMERALD_SCENE: (EMERALD_SLOT, "mulligan", patch_emerald)}


# -- lines ---------------------------------------------------------------------

def load_lines(mod: Path) -> dict[str, dict[str, list[str]]]:
    """mod/text/battle/superbosses.toml -> {boss: {key: [line, ...]}} ({} if absent)."""
    path = mod.joinpath(*LINES_FILE)
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text())
    out: dict[str, dict[str, list[str]]] = {}
    for boss, keys in LINES.items():
        table = data.get(boss, {})
        out[boss] = {k: [table[k]] if isinstance(table.get(k), str) else list(table.get(k, [])) for k in keys}
    return out


def problems(mod: Path, font=None, names: dict[str, str] | None = None) -> list[str]:
    """What's wrong with the lines file: unknown tables/keys, missing lines,
    text that won't encode, lines wider than the battle message box."""
    path = mod.joinpath(*LINES_FILE)
    if not path.exists():
        return []
    where = "mod/" + "/".join(LINES_FILE)
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        return [f"{where}: {e}"]
    out = [f"{where}: unknown table [{t}] (known: {', '.join(LINES)})" for t in data if t not in LINES]
    for boss, keys in LINES.items():
        table = data.get(boss, {})
        out += [f"{where} [{boss}]: unknown line {k!r} (known: {', '.join(keys)})" for k in table if k not in keys]
        for k in keys:
            v = table.get(k)
            texts = [v] if isinstance(v, str) else v
            if not texts or not isinstance(texts, list) or not all(isinstance(t, str) and t for t in texts):
                out.append(f"{where} [{boss}] {k}: needs a line (a string, or a list of them)")
                continue
            for t in texts:
                try:
                    battle.encode_line(t)
                except Exception as e:     # text.EncodeError
                    out.append(f"{where} [{boss}] {k}: {e}")
                    continue
                if font is not None:
                    w = battle.line_width(font, t, names)
                    if w > battle.MESSAGE_WIDTH:
                        out.append(f"{where} [{boss}] {k}: {w}px > {battle.MESSAGE_WIDTH}px "
                                   "(battle message box); shorten it")
    return out


# -- build ---------------------------------------------------------------------

def patch_scene(raw: bytes, scene: int, lines: dict[str, dict[str, list[str]]]) -> bytes:
    """Scene `scene` with its boss's AI patched (unchanged if it has none)."""
    if scene not in PATCHES or not lines:
        return bytes(raw)
    slot, boss, patch = PATCHES[scene]
    encoded = {k: [battle.encode_line(t) for t in v] for k, v in lines[boss].items()}
    blocks = battle.ai_area(raw, "enemy")
    blocks[slot] = patch(blocks[slot], encoded)
    base, _, end = battle.AREAS["enemy"]
    out = bytearray(raw)
    out[base:end] = battle.build_ai_area(blocks, "enemy")
    return bytes(out)


def patch_scenes(raws: dict[int, bytearray], mod: Path) -> list[str]:
    """Build step: patch both bosses' scenes in place; returns notes."""
    lines = load_lines(mod)
    if not lines:
        return []
    notes = []
    for scene in PATCHES:
        if scene in raws:
            raws[scene][:] = patch_scene(bytes(raws[scene]), scene, lines)
            notes.append(f"scene {scene:03d}: {PATCHES[scene][1]} AI")
    return notes

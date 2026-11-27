"""Battle animation roles (T100): which body slot of a battle model plays
what (idle, hurt, Attack, Magic, victory, limit, ...), found by watching the
battle engine in the headless emulator (docs/FORMATS.md "Battle animation
roles").

How the game picks an animation: section 1 of a battle model file holds a
table of animation scripts (u32 offsets from +0x68: 74 in the party files,
32 in the enemies') and the scripts themselves, a byte code in which a byte
below 0x8E plays that body slot (`00 FE C0` = loop slot 0, the idle). For
the party the battle runs the same script index for the same action in
every file (`SCRIPTS`: 20 = Attack in all of them, but slot 26 in CLOUD);
an enemy's attack i runs script `anim[i]` of its SCENE.BIN record (+0x38,
16 bytes, beside the 16 attack ids at +0x48). RAM: `fs7.emu.ram.ANIM_SCRIPT`
and `ANIM_SLOT` (+ 0xB9C per battle actor) hold the running script and the
playing slot.

    from fs7 import battleanims
    battleanims.role("CLOUD", 28)       # "Attack 4/5"
    battleanims.role("CLOUD", 15)       # "hurt"
    battleanims.roles("ENEMY022")       # {slot: role} for every slot seen playing
    battleanims.TABLE["CLOUD"][20]      # ("Attack", (26, 27, 30, 28, 29))

    python -m fs7.battleanims observe CLOUD ENEMY022    # rerun in the emulator (base disc 1)
    python -m fs7.battleanims build                     # out/task-T100/*/events.json -> battleanims_data.py
    python -m fs7.battleanims table [--markdown]        # slot -> role per model (the FORMATS.md tables)

`observe` writes out/task-T100/<MODEL>/: events.json, a screenshot per new
script and slot, sheet.png.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

# -- the table (from `observe`; docs/FORMATS.md) -----------------------------------------

# Party script index -> role, the same in every party file: each was seen running
# for the action named, on every party file (base disc 1, battle 300; T100).
SCRIPTS: dict[int, str] = {
    0: "idle",
    1: "kneel (low HP, Sleep, Paralysis)",
    2: "dying (stays down)",
    3: "Change (to the front row)",
    4: "Change (to the back row)",
    5: "hurt",
    6: "hurt, type 1",
    7: "hurt, type 2",
    8: "dodge (a miss)",
    12: "victory",
    13: "run away",
    18: "hurt, type 3",
    20: "Attack",
    21: "Slash-All",
    22: "2x-Cut, 1st hit",
    23: "2x-Cut, 2nd hit",
    24: "4x-Cut, 1st hit",
    25: "4x-Cut, 2nd hit",
    26: "4x-Cut, 3rd hit",
    27: "4x-Cut, 4th hit",
    28: "Flash",
    29: "Magic",
    31: "Summon",
    32: "Item",
    33: "Throw",
    34: "Steal",
    36: "Mug",
    38: "Sense",
    40: "Morph",
    42: "D.blow",
    44: "Manipulate",
    60: "limit 1-1",
    71: "after a limit (Tifa: back to her place)",
}
# observe_party phase -> the scripts it must run (hurt-N: the attack's target-hurt action
# index, record +0x02, poked to N; type 4 runs script 15, which plays no slot of its own)
PHASES: dict[str, tuple[int, ...]] = {
    "idle": (0,), "weak": (1,), "sleep": (1,), "paralysis": (1,), "death": (2,), "change": (), "hurt": (5,),
    "miss": (8,),
    "hurt-1": (6,), "hurt-2": (7,), "hurt-3": (18,), "victory": (12,), "run": (13,), "attack": (20,),
    "slash-all": (21,), "2x-cut": (22, 23), "magic": (29,), "summon": (31,), "item": (32,), "steal": (34,),
    "sense": (38,), "morph": (40,), "deathblow": (42,), "limit": (60,), "mug": (36,), "4x-cut": (24, 25, 26, 27),
    "flash": (28,), "throw": (33,), "manipulate": (44,),
}
OPTIONAL: dict[str, tuple[int, ...]] = {"limit": (71,)}    # scripts a phase may also run (Tifa's limit)
ONE_OF: dict[str, tuple[int, ...]] = {"change": (3, 4)}     # Aeris and Cait Sith start in the back row
# enemy scripts named from the screenshots (out/task-T100/<MODEL>/): stances the AI switches
# with an unnamed attack, and the idle/hurt that go with them
ENEMY_NAMES: dict[str, dict[int, str]] = {
    "ENEMY022": {6: "raise tail (attack 0x11F)", 7: "idle, tail up", 8: "hurt, tail up",
                 11: "lower tail (attack 0x120)"},
}

# model -> {script: (role, slots played in order)}: what the emulator showed (battleanims_data.py,
# written by `python -m fs7.battleanims build` from out/task-T100/*/events.json)
try:
    from .battleanims_data import NAMES as ENEMY_TITLES
    from .battleanims_data import TABLE, UNSEEN
except ImportError:          # not built yet
    TABLE: dict[str, dict[int, tuple[str, tuple[int, ...]]]] = {}
    ENEMY_TITLES: dict[str, str] = {}
    UNSEEN: dict[str, dict[int, str]] = {}

# party files the battle loads: model -> (savemap character, weapon index); the
# weapon picks Barret's and Vincent's variant (T100: every weapon tried)
PARTY_SETUP: dict[str, tuple[int, int]] = {
    "CLOUD": (0, 0), "BARRETT": (1, 34), "BARRETT2": (1, 32), "BARRETT3": (1, 39), "BARRETT4": (1, 38),
    "TIFA": (2, 16), "EARITH": (3, 62), "RED13": (4, 48), "YUFI": (5, 87), "KETCY": (6, 101),
    "VINSENT": (7, 114), "VINSENT2": (7, 115), "VINSENT3": (7, 116), "CID": (8, 73),
}
# not observed: SEFIROS (savemap record 7 as New Game leaves it, character 10, alone never brings
# battle 300 on screen; behind Cloud the battle does not load SEFIROS.LZS's scripts)
# Barret's weapons (index = item id - 128) -> the file the battle loads (Vincent: 114-126)
WEAPON_MODEL = {
    **{w: "BARRETT" for w in (34, 35, 37, 41, 43, 45)},     # Cannon Ball, Atomic Scissors, Chainsaw, ...
    **{w: "BARRETT2" for w in (32, 33, 36, 40, 46)},        # Gatling Gun, Assault Gun, Heavy Vulcan, ...
    **{w: "BARRETT3" for w in (39, 42, 44, 47)},            # A-M Cannon, Solid Bazooka, Enemy Launcher, ...
    38: "BARRETT4",                                          # Microlaser
    **{w: "VINSENT" for w in (114, 119, 120, 122, 125)},    # Quicksilver, Peacemaker, Buntline, ...
    **{w: "VINSENT2" for w in (115, 117, 124)},             # Shotgun, Lariat, Supershot ST
    **{w: "VINSENT3" for w in (116, 118, 121, 123, 126)},   # Shortbarrel, Winchester, Long Barrel R, ...
}
# files whose scripts and animations (all but the named slots) equal another's: same roles
SAME_AS: dict[str, str] = {"HICLOUD": "CLOUD"}


def table(model: str) -> dict[int, tuple[str, tuple[int, ...]]]:
    model = model.upper()
    return TABLE.get(model) or TABLE.get(SAME_AS.get(model, ""), {})


# which script names a shared slot first (most useful to an artist first)
RANK = (0, 1, 5, 20, 29, 32, 31, 12, 2, 13, 60, 71, 6, 7, 18, 8, 3, 4, 33, 21, 28, 22, 23, 24, 25, 26, 27, 34, 36, 38,
        40, 42, 44)
SHARED = 3        # a slot that opens (closes) this many multi-slot scripts is their approach (return)


def _short(name: str) -> str:
    return name.split(",")[0] if name.startswith(("2x-Cut", "4x-Cut")) else name


def roles(model: str) -> dict[int, str]:
    """slot -> role for every slot seen playing. "Attack 2/5" is the second
    of the five slots the Attack script plays; a slot that opens (closes) at
    least SHARED multi-slot scripts is "approach (...)" ("return (...)");
    otherwise the most telling script names it ("Magic 2/5; also Summon").
    Slot 0 is only the idle (some limits hold it first)."""
    t = table(model)
    uses: dict[int, list[tuple[int, int, int]]] = {}      # slot -> (script, position, length)
    for script, (_, slots) in t.items():
        if script != 0:
            slots = tuple(a for a in slots if a != 0)
        for i, a in enumerate(slots):
            uses.setdefault(a, []).append((script, i, len(slots)))
    rank = {s: i for i, s in enumerate(RANK)}
    out = {}
    for a, u in sorted(uses.items()):
        u.sort(key=lambda x: (rank.get(x[0], len(rank) + x[0]), x[0]))
        names = list(dict.fromkeys(_short(t[s][0]) for s, _, _ in u))
        first = [s for s, i, n in u if n > 1 and i == 0]
        last = [s for s, i, n in u if n > 1 and i == n - 1]
        if len(first) >= SHARED or len(last) >= SHARED:
            out[a] = f"{'approach' if len(first) >= len(last) else 'return'} ({', '.join(names)})"
            continue
        s, i, n = u[0]
        label = f"{t[s][0]} {i + 1}/{n}" if n > 1 else t[s][0]
        rest = [x for x in names if x != _short(t[s][0])]
        out[a] = label + (f"; also {', '.join(rest)}" if rest else "")
    return out


def role(model: str, slot: int) -> str:
    """The role of body slot `slot` of battle model `model` ('' if unknown)."""
    return roles(model).get(slot, "")


# -- section 1 ------------------------------------------------------------------------------

TABLE_AT = 0x68
PARTY_SCRIPTS = 74       # scripts in a party file's table (enemies: 32); a larger value in RAM is junk


def script_table(section1: bytes) -> list[int]:
    """Offsets (into section 1) of the animation scripts: u32s from +0x68 up
    to the first script."""
    offs: list[int] = []
    o = TABLE_AT
    while o + 4 <= len(section1) and (not offs or o < min(offs)):
        offs.append(struct.unpack_from("<I", section1, o)[0])
        o += 4
    return offs


def scripts(section1: bytes) -> list[bytes]:
    """Each script's raw byte code (not decoded) up to the next end byte
    (0xEE). A script that loops (FE C0) or holds (F1 00) stops there in game,
    so its bytes here may run on into the next script's."""
    out = []
    for o in script_table(section1):
        e = o
        while e < len(section1) and section1[e] != 0xEE:
            e += 1
        out.append(section1[o:e + 1])
    return out


# -- watching the emulator ------------------------------------------------------------------

def ram_addr(k: int) -> tuple[int, int]:
    """(script, slot) byte addresses of battle actor k."""
    from .emu import ram as R
    return R.ANIM_SCRIPT + R.BATTLE_MODEL_STRIDE * k, R.ANIM_SLOT + R.BATTLE_MODEL_STRIDE * k


class Watch:
    """Machine hook: logs every change of the watched actors' (script, slot)
    under the current `phase`, and screenshots each new one of `shoot`."""

    def __init__(self, out: Path | None, actors=(0, 4, 5, 6), shoot=(0,), delay: int = 10, extra=None):
        self.out = out
        self.extra = extra           # m -> dict merged into each event (e.g. the attack executing)
        self.actors = tuple(actors)
        self.shoot = set(shoot)
        self.delay = delay
        self.phase = "start"
        self.events: list[dict] = []
        self.last: dict[int, tuple[int, int]] = {}
        self.pending: list[tuple[int, str]] = []
        self.shots: list[tuple[str, str]] = []
        self._seen: set = set()

    def mark(self, m, phase: str) -> None:
        """Start a phase: the actors' current (script, slot) is logged under it."""
        self.phase = phase
        self.last = {}
        self(m)

    def __call__(self, m) -> None:
        for k in self.actors:
            sa, aa = ram_addr(k)
            v = (m.u8(sa), m.u8(aa))
            if self.last.get(k) == v:
                continue
            self.last[k] = v
            ev = {"frame": m.frames, "phase": self.phase, "actor": k, "script": v[0], "slot": v[1]}
            if self.extra is not None:
                ev.update(self.extra(m))
            self.events.append(ev)
            key = (self.phase, k, v)
            if self.out is not None and k in self.shoot and key not in self._seen:
                self._seen.add(key)
                self.pending.append((m.frames + self.delay, f"{self.phase}-k{k}-s{v[0]:02d}-a{v[1]:02d}"))
        for t, name in list(self.pending):
            if m.frames >= t:
                self.pending.remove((t, name))
                if m.frame is not None:
                    from PIL import Image
                    Image.fromarray(m.frame).save(self.out / f"{name}.png")
                    self.shots.append((name, f"{name}.png"))


def runs(events: list[dict], actor: int, phase: str | None = None) -> list[tuple[int, int, int, int]]:
    """(script, slot, first frame, frames) runs of one actor, in order."""
    ev = [e for e in events if e["actor"] == actor]
    out = []
    for i, e in enumerate(ev):
        end = ev[i + 1]["frame"] if i + 1 < len(ev) else None
        if phase is None or e["phase"] == phase:
            out.append((e["script"], e["slot"], e["frame"], (end - e["frame"]) if end is not None else -1))
    return out


LAG = 4      # frames: the script byte changes 3 frames before the slot does (seen on every change)


def sequences(rs: list[tuple[int, int, int, int]]) -> dict[int, list[tuple[int, ...]]]:
    """script -> the slot sequences it played (each distinct one once). The
    first run of a new script is dropped when it lasts <= LAG frames: that is
    the previous script's slot, still showing (real slots last >= 12)."""
    out: dict[int, list[tuple[int, ...]]] = {}
    cur: list[int] = []
    script = None
    for s, a, _, n in rs + [(None, None, 0, 0)]:
        if s != script:
            if script is not None and cur and tuple(cur) not in out.setdefault(script, []):
                out[script].append(tuple(cur))
            script, cur = s, []
            if 0 <= n <= LAG:
                continue
        if a is not None and (not cur or cur[-1] != a):
            cur.append(a)
    return out


# -- party runs -------------------------------------------------------------------------------

FIRE, SHIVA, POTION, PHOENIX = 49, 75, 0, 7
COMMAND_MATERIA = {      # phase -> (materia word, command id it adds, needs a target)
    "steal": (36, 5, True), "sense": (37, 6, True), "morph": (40, 9, True), "deathblow": (41, 10, True),
    "mime": (43, 12, False), "2x-cut": (15, 25, True), "slash-all": (14, 24, False),
    # mastered (AP 0xFFFFFF in the word's top 24 bits): Steal -> Mug, Double Cut -> 4x-Cut, Slash-All -> Flash
    "mug": (36 | 0xFFFFFF << 8, 17, True), "4x-cut": (15 | 0xFFFFFF << 8, 27, True),
    "flash": (14 | 0xFFFFFF << 8, 26, False), "manipulate": (42, 11, True),
    "throw": (39, 8, True),     # opens the Throw list (a shuriken is first in the inventory)
}
SHURIKEN = 215                 # 4-point Shuriken (inventory id = 128 + weapon index 87): throwable
HURT_TYPES = (1, 2, 3, 4)   # target-hurt action index (attack record +0x02) tried besides 0
CONDITIONS = ("sleep", "paralysis", "stop", "confusion", "berserk")
TOUGH = 30000            # enemies' HP, so nothing dies before the victory phase


class Session:
    """One Machine on the base disc, a saved field state on MD1_1 (the menu
    works there, so the party refresh can run), and battles from it."""

    def __init__(self, machine=None, log=print, local: bool = True):
        from . import config
        from .emu import ram as R
        from .emu.boot import Machine
        from .preview.ingame import entry_point, local_copy
        self.log = log
        image = config.base_bin(1)
        if local:                    # an APFS copy on the local disk: the emulator reads the NAS slowly
            image = local_copy(image)
        self.m = machine or Machine(image.with_suffix(".cue"))
        self.own = machine is None
        m = self.m
        if machine is not None:
            m.load(image.with_suffix(".cue"))
        m.new_game()
        m.wait_field(116, 3000)
        # let the opening movie play: from the state before it, a party member's action other
        # than Cloud's ends in "Push L1+R1+Select for Reset" (docs/FORMATS.md, T081)
        m.run_until(lambda: m.u8(R.REQUEST) == 3, 3000, what="the opening movie")
        m.wait_field(116, 20000)
        fid, (x, y, tri, d) = entry_point("MD1_1")
        m.warp(fid, x, y, tri, d)
        self.field = m.save_state()
        self._sigs = None

    def close(self) -> None:
        if self.own:
            self.m.close()

    # which party file the battle loaded: its section 1 scripts are copied whole into the battle heap
    def signatures(self) -> dict[str, list[bytes]]:
        if self._sigs is None:
            from . import battlemodel as bm
            from . import config
            from .disc import Disc
            d = Disc.open(config.base_bin(1))
            try:
                tails = {n: bm.load(d, n).sections[1][0x190:] for n in PARTY_SETUP}
            finally:
                d.close()
            self._sigs = {n: [t[o:o + 32] for o in range(0, len(t) - 32, 32)] for n, t in tails.items()}
        return self._sigs

    def loaded(self) -> list[str]:
        """The party files whose scripts are in RAM (the best match)."""
        ram = self.m.ram().tobytes()
        hits = {n: sum(c in ram for c in cs) / len(cs) for n, cs in self.signatures().items() if cs}
        best = max(hits.values())
        return sorted(n for n, h in hits.items() if h == best and h > 0.9)

    def start(self, watch: Watch, char: int, values: dict, materia=(), battle_id: int = 300,
              items=((POTION, 10), (PHOENIX, 5))):
        """Load the field state, set up the party (character `char` alone,
        record `values`, weapon `materia`, the inventory `items`), let the
        game refresh the party cache, start the battle."""
        from .emu import savemap as SM
        from .emu.battle import Battle
        m = self.m
        m.hooks.clear()
        m.load_state(self.field)
        SM.apply(m, SM.Setup(party=[char], items=list(items),
                             chars={char: SM.CharSetup(char, values, list(materia) or None)}))
        watch.phase = "intro"
        m.hooks.append(watch)
        return Battle(m).start(battle_id)

    def battle(self, watch: Watch, model: str, materia=(), gauge: int = 0, battle_id: int = 300,
               items=((POTION, 10), (PHOENIX, 5))):
        """A battle for party file `model`: its character alone with the
        weapon that loads that file, `materia`, limit 1-1 learned and the
        gauge; enemies frozen and tough. Checks the file the battle loaded."""
        from .emu import savemap as SM
        from .emu.battle import A_HP, actor_addr
        m = self.m
        char, weapon = PARTY_SETUP[model]
        vals = {"limit_level": 1, "limit_gauge": gauge, "learned": 1, "weapon": weapon,
                "mp": 999, "base_mp": 999, "max_mp": 999}            # Shiva costs 32
        if char in (6, 7):
            vals["id"] = char        # New Game keeps Young Cloud (9) and Sephiroth (10) in these records
        b = self.start(watch, char, vals, materia, battle_id, items=items)
        b.freeze_enemies()
        for k in b.enemies():
            m.poke(actor_addr(k) + A_HP, struct.pack("<II", TOUGH, TOUGH))
        m.run(150)                   # the party model is set up after the battle shows
        loaded = self.loaded()
        if model not in loaded:
            raise RuntimeError(f"{model}: the battle loaded {loaded or 'no party file'}")
        return b, SM.read_cache(m, 0)


def _wait_hit(b, k: int = 0, limit: int = 2400) -> bool:
    """Let the enemies act until party slot k loses HP, then freeze them again."""
    from .emu.battle import A_HP, actor_addr
    m = b.m
    hp0 = m.u32(actor_addr(k) + A_HP)
    b.release()
    t = m.frames
    while m.u32(actor_addr(k) + A_HP) >= hp0 and m.frames - t < limit:
        m.run(2)
    hit = m.u32(actor_addr(k) + A_HP) < hp0
    m.run(90)
    b.freeze_enemies()
    m.run(60)
    return hit


def _command(b, command_id: int, target: int | None, pick: bool = False, who: int = 0) -> None:
    """Use a command menu row by command id (Steal, Sense, 2x-Cut ...);
    `pick`: the command opens a list (Throw): take its first row."""
    from .emu import savemap as SM
    from .emu.battle import MENU, MENU_IDS, ActionError
    m = b.m
    slot = b.wait_turn(who)
    raw = m.read(SM.CACHE + SM.CACHE_SIZE * slot + SM.CACHE_COMMANDS, 96)
    ids = [raw[6 * i] for i in range(16)]
    if command_id not in ids:
        raise ActionError(f"command {command_id} not in the menu ({[i for i in ids if i != 0xFF]})")
    col, row = divmod(ids.index(command_id), 4)
    b._goto("command", row * max(b._cursor("command")[3], 1) + col)
    m.run(4)
    m.tap("circle", 4, 2)
    m.run(12)
    if pick:
        m.run(18)
        m.tap("circle", 4, 2)
        m.run(12)
    if target is not None or m.u16(MENU) == MENU_IDS["target"]:
        b._target(target)
    b.wait_action(slot)


def _hurt_records(m, scene: int = 75) -> list[int]:
    """RAM addresses of the battle's copies of scene `scene`'s attack records
    (scene 75 = battle 300, the MPs; 28 bytes, +0x02 = the target's hurt
    action index)."""
    from . import battle, config
    from .disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        sc = battle.scenes(d.read("BATTLE/SCENE.BIN"))[scene]
    finally:
        d.close()
    out = []
    for i in range(32):
        if struct.unpack_from("<H", sc.raw, 0x840 + 2 * i)[0] == 0xFFFF:
            continue
        out += m.find(sc.raw[0x4C0 + 28 * i:0x4C0 + 28 * i + 28])
    return out


def observe_party(model: str, out: Path | None, session: Session, phases=None, log=print) -> dict:
    """Run every phase for party file `model`; returns the events and what
    each phase's scripts played."""
    from .emu.battle import A_HP, A_MAX_HP, A_STATUS, U_HP, actor_addr, keep_alive, ui_addr
    from .emu.boot import Timeout
    m = session.m
    model = model.upper()
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    k = 0                          # the party slot (= battle actor) the file is in
    w = Watch(out, actors=(k, 4, 5, 6), shoot=(k,))
    notes: list[str] = []
    want = set(phases) if phases else None

    def note(s: str) -> None:
        notes.append(s)
        log(f"  {model}: {s}")

    def phase(name: str, fn, group: str = "") -> None:
        if want is not None and name not in want and group not in want:
            return
        w.mark(m, name)
        try:
            fn()
        except (Timeout, AssertionError, RuntimeError, KeyError, ValueError) as e:
            note(f"{name}: {type(e).__name__}: {e}")

    def needs(*names) -> bool:
        return want is None or bool(want & set(names))

    t0 = time.time()
    try:
        if needs("idle", "hurt", "attack", "magic", "item", "weak", "victory"):
            b, cache = session.battle(w, model, [FIRE])
            note(f"commands {[c for c in cache['commands'] if c]}, magic {sorted(cache['magic'])}")
            phase("idle", lambda: m.run(150))
            phase("hurt", lambda: _wait_hit(b, k) or note("hurt: no hit"))
            phase("attack", lambda: (b.attack(target=4, who=k), m.run(30)))
            phase("magic", lambda: (b.magic(27, target=4, who=k), m.run(30)))
            phase("item", lambda: (b.item(POTION, target=k, who=k), m.run(30)))

            def weak():
                mx = m.u32(actor_addr(k) + A_MAX_HP)
                m.poke(actor_addr(k) + A_HP, struct.pack("<I", max(1, mx // 10)))
                m.poke(ui_addr(k) + U_HP, struct.pack("<H", max(1, mx // 10)))
                m.run(200)
                m.poke(actor_addr(k) + A_HP, struct.pack("<I", mx))
                m.run(60)
            phase("weak", weak)

            def victory():
                for k in b.enemies():
                    a = actor_addr(k)
                    m.poke(a + A_HP, b"\0\0\0\0")
                    m.poke(a + A_STATUS, struct.pack("<I", m.u32(a + A_STATUS) | 1))
                m.run(600)
            phase("victory", victory)

        if needs("limit", "summon"):
            b, cache = session.battle(w, model, [SHIVA], gauge=255)
            note(f"limits {cache['limit_ids']}, summons {cache['summons']}")
            def limit():                 # row 0, the game's target (Healing Wind, Galian Beast: not an enemy)
                b.limit(0, who=k)
                m.run(60)
            phase("limit", limit)
            phase("summon", lambda: (b.summon(cache["summons"][0], target=None, who=k), m.run(60)))

        if needs("run", "defend", "change"):
            b, _ = session.battle(w, model)

            def side(direction: str) -> None:     # Right = Defend, Left = Change (row) in the command menu
                b.wait_turn(k)
                m.tap(direction, 4, 20)
                m.tap("circle", 4, 20)
                t = m.frames
                while b.actor(k).atb == 0xFFFF and m.frames - t < 600:
                    m.run(1)
                m.run(120)
            phase("defend", lambda: side("right"))
            phase("change", lambda: side("left"))

            def run_away():
                b.wait_turn(k)
                m.tap("cross", 4, 4)
                m.run(240, "l1+r1")
                m.run(60)
            phase("run", run_away)

        if needs("miss"):
            b, _ = session.battle(w, model)

            def miss():                  # the MPs' attack records' accuracy (+0x00) poked to 0
                for a in _hurt_records(m):
                    m.poke(a, b"\0")
                b.release()
                t = m.frames
                while m.frames - t < 2500 and not any(e["script"] == 8 for e in w.events
                                                      if e["actor"] == k and e["phase"] == "miss"):
                    m.run(2)
                m.run(90)
                b.freeze_enemies()
            phase("miss", miss)

        if needs("hurt-types"):
            b, _ = session.battle(w, model)
            recs = _hurt_records(m)
            m.hooks.append(lambda mm: keep_alive(mm))
            for h in HURT_TYPES:
                def hurt_type(h=h):
                    for a in recs:
                        m.poke(a + 2, bytes([h]))
                    if not _wait_hit(b, k):
                        note(f"hurt-{h}: no hit")
                phase(f"hurt-{h}", hurt_type, "hurt-types")

        if needs("conditions"):
            b, _ = session.battle(w, model)
            for c in CONDITIONS:
                def cond(c=c):
                    b.inflict(k, c)
                    held = lambda mm: mm.poke(actor_addr(k) + A_STATUS,     # noqa: E731
                                              struct.pack("<I", mm.u32(actor_addr(k) + A_STATUS) | 1 << _bit(c)))
                    m.hooks.append(held)
                    m.run(240)
                    m.hooks.remove(held)
                    b.clear(k, c)
                    m.run(120)
                phase(c, cond, "conditions")

        for name, (materia, command_id, targeted) in COMMAND_MATERIA.items():
            if not needs(name):
                continue
            b, _ = session.battle(w, model, [materia], items=((SHURIKEN, 3), (POTION, 10), (PHOENIX, 5)))

            def use(command_id=command_id, targeted=targeted, name=name):
                if name == "mime":
                    w.mark(m, "mime (Attack first)")
                    b.attack(target=4, who=k)
                    w.mark(m, name)
                _command(b, command_id, 4 if targeted else None, pick=name == "throw", who=k)
                m.run(60)
            phase(name, use)

        if needs("defend-hit"):
            b, _ = session.battle(w, model)

            def defend_hit():
                b.wait_turn(k)
                m.tap("right", 4, 20)
                m.tap("circle", 4, 20)
                m.run(60)
                _wait_hit(b, k) or note("defend-hit: no hit")
            phase("defend-hit", defend_hit)

        if needs("death"):
            b, _ = session.battle(w, model)

            def death():
                m.poke(actor_addr(k) + A_HP, struct.pack("<I", 1))
                m.poke(ui_addr(k) + U_HP, struct.pack("<H", 1))
                b.release()
                t = m.frames
                while m.u32(actor_addr(k) + A_HP) > 0 and m.frames - t < 3000:
                    m.run(2)
                if m.u32(actor_addr(k) + A_HP):
                    note("death: never hit")
                m.run(400)
            phase("death", death)
    finally:
        m.hooks.clear()
    result = {"model": model, "seconds": round(time.time() - t0, 1), "notes": notes,
              "phases": {}, "events": w.events, "shots": w.shots}
    for ph in dict.fromkeys(e["phase"] for e in w.events):
        seq = {s: v for s, v in sequences(runs(w.events, k, ph)).items() if s < PARTY_SCRIPTS}
        result["phases"][ph] = {str(s): [list(x) for x in v] for s, v in seq.items()}
    if out is not None:
        (out / "events.json").write_text(json.dumps(result, indent=1))
        contact(out, w.shots, f"{model}: party slot {k}'s animation script (s) and slot (a) by phase")
    return result


def _bit(name: str) -> int:
    from .attack import STATUSES
    return STATUSES.index(name)


def contact(out: Path, shots: list[tuple[str, str]], title: str, per_row: int = 6) -> None:
    from PIL import Image

    from .preview import sheets
    if not shots:
        return
    ims = [sheets.label(Image.open(out / f).convert("RGB"), n, 10) for n, f in shots]
    sheets.stack(sheets.label(Image.new("RGB", (ims[0].width * min(per_row, len(ims)), 2), "white"), title, 13),
                 sheets.grid(ims, per_row)).save(out / "sheet.png")


# -- enemies ------------------------------------------------------------------------------------

ANIMS_AT, ATTACKS_AT, HP_AT = 0x38, 0x48, 0xA4      # SCENE.BIN enemy record: 16 x u8, 16 x u16, u32


def attack_names(raw: bytes) -> dict[int, str]:
    """attack id -> FF7 name for a scene's 32 attacks."""
    from . import battle, text
    out = {}
    for j in range(32):
        aid = struct.unpack_from("<H", raw, battle.ATTACK_IDS + 2 * j)[0]
        if aid != 0xFFFF:
            out.setdefault(aid, text.decode(raw[battle.ATTACK_NAMES + 32 * j:battle.ATTACK_NAMES + 32 * j + 32],
                                            stop_at_end=True).strip() or f"attack {aid:#x}")
    return out


def scene_enemy(raw: bytes, model_id: int) -> dict:
    """An enemy's scene record: name, HP and its attacks as (attack id, FF7
    name, animation script)."""
    from . import battle, text
    ids = [struct.unpack_from("<H", raw, 2 * i)[0] for i in range(3)]
    i = ids.index(model_id)
    r = raw[battle.ENEMY_NAMES + battle.ENEMY_RECORD * i:battle.ENEMY_NAMES + battle.ENEMY_RECORD * (i + 1)]
    names = attack_names(raw)
    attacks = [(aid, names.get(aid, f"attack {aid:#x}"), script)
               for aid, script in zip(struct.unpack_from("<16H", r, ATTACKS_AT), r[ANIMS_AT:ANIMS_AT + 16])
               if aid != 0xFFFF]
    return {"name": text.decode(r[:32], stop_at_end=True).strip(), "hp": struct.unpack_from("<I", r, HP_AT)[0],
            "attacks": attacks}


def enemy_battle(disc, model: str) -> tuple[int, dict[int, int], bytes]:
    """(battle id, {actor: model id}, scene) of the first formation with ENEMYnnn."""
    from . import battle
    from .preview.ingame import formation_for
    bid = formation_for(disc, model)
    sc = battle.scenes(disc.read("BATTLE/SCENE.BIN"))[bid // 4]
    ents = [struct.unpack_from("<H", sc.raw, 0x118 + 96 * (bid % 4) + 16 * k)[0] for k in range(6)]
    return bid, {4 + i: e for i, e in enumerate(e for e in ents if e != 0xFFFF)}, sc.raw


def observe_enemy(model: str, out: Path | None, session: Session, frames: int = 6000, log=print) -> dict:
    """Start the first formation with `model`, let its AI act for `frames`
    while Cloud (9,999 HP, kept alive) attacks it on every turn and its HP
    is topped up below 40%, then kill it. Logs every enemy actor's script and
    slot with the attack id executing (0x800F83CE)."""
    from . import battlemodel as bm
    from . import config
    from .disc import Disc
    from .emu.battle import A_HP, A_MAX_HP, A_STATUS, ACTING, ActionError, actor_addr, keep_alive
    from .emu.boot import Timeout
    m = session.m
    model = model.upper()
    d = Disc.open(config.base_bin(1))
    try:
        bid, actors, raw = enemy_battle(d, model)
        limits = {}              # model id -> (scripts in its table, body slots)
        for eid in set(actors.values()):
            bm_ = bm.load(d, f"ENEMY{eid:03d}")
            body, _, _ = bm_.animations()
            limits[eid] = (len(script_table(bm_.sections[1])), max(body) + 1 if body else 1)
    finally:
        d.close()
    info = {k: scene_enemy(raw, eid) for k, eid in actors.items()}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    w = Watch(out, actors=(0, *actors), shoot=tuple(actors), extra=lambda mm: {"acting": mm.u16(ACTING)})
    target = next((k for k, eid in actors.items() if eid == int(model[5:])), None)
    notes: list[str] = []
    t0 = time.time()
    try:
        b = session.start(w, 0, {"hp": 9999, "base_hp": 9999, "max_hp": 9999}, battle_id=bid)
        m.hooks.append(lambda mm: keep_alive(mm))

        def top_up(mm):
            for k in actors:
                hp, mx = struct.unpack("<II", mm.read(actor_addr(k) + A_HP, 8))
                if 0 < hp and hp * 10 < mx * 4:
                    mm.poke(actor_addr(k) + A_HP, struct.pack("<I", mx))
        m.hooks.append(top_up)
        for k in actors:
            mx = m.u32(actor_addr(k) + A_MAX_HP)
            if mx != info[k]["hp"]:
                notes.append(f"actor {k}: max HP {mx}, scene record {info[k]['hp']} (actor order?)")
        w.phase = "battle"
        start = m.frames
        while m.frames - start < frames and b.in_battle():
            try:
                b.attack(target=target)
            except (Timeout, ActionError) as e:
                notes.append(f"attack: {type(e).__name__}: {e}")
                m.run(300)
        w.phase = "killed"
        if b.in_battle():
            for k in actors:
                a = actor_addr(k)
                m.poke(a + A_HP, b"\0\0\0\0")
                m.poke(a + A_STATUS, struct.pack("<I", m.u32(a + A_STATUS) | 1))
            m.run(600)
    except (Timeout, AssertionError, RuntimeError) as e:
        notes.append(f"{type(e).__name__}: {e}")
    finally:
        m.hooks.clear()
    result = {"model": model, "battle": bid, "seconds": round(time.time() - t0, 1), "notes": notes,
              "actors": {str(k): {"model": f"ENEMY{eid:03d}", **info[k]} for k, eid in actors.items()},
              "models": {}, "events": w.events, "shots": w.shots}
    for k, eid in actors.items():
        name = f"ENEMY{eid:03d}"
        n_scripts, n_slots = limits.get(eid, (32, 64))
        ev = [e for e in w.events if e["actor"] == k and e["phase"] == "battle"]
        acting: dict[int, set] = {}
        for i, e in enumerate(ev):
            if i == 0 or ev[i - 1]["script"] != e["script"]:
                acting.setdefault(e["script"], set()).add(e["acting"])
        mo = result["models"].setdefault(name, {"name": info[k]["name"], "actors": [], "scripts": {}})
        mo["actors"].append(k)
        for s_, seqs in sequences(runs(ev, k)).items():
            seqs = [x for x in seqs if all(a < n_slots for a in x)]
            if s_ >= n_scripts or not seqs:
                continue
            row = mo["scripts"].setdefault(str(s_), {"slots": [], "acting": []})
            row["slots"] += [list(x) for x in seqs if list(x) not in row["slots"]]
            row["acting"] = sorted(set(row["acting"]) | acting.get(s_, set()))
    for n in notes:
        log(f"  {model}: {n}")
    if out is not None:
        (out / "events.json").write_text(json.dumps(result, indent=1))
        contact(out, w.shots, f"battle {bid}: " + ", ".join(f"actor {k} {info[k]['name']} (ENEMY{e:03d})"
                                                          for k, e in actors.items()) + ": script (s), slot (a)")
    return result


# -- the table from the evidence -----------------------------------------------------------------

def _longest(seqs: list[list[int]]) -> tuple[int, ...]:
    """The fullest run of a script (a run is cut short when a phase or the
    battle ends inside it), the most frequent of those."""
    return tuple(max(seqs, key=lambda x: (len(x), seqs.count(x))))


def build(root: Path) -> tuple[dict, list[str], dict]:
    """TABLE from out/task-T100/*/events.json, and what disagreed: a party
    phase that ran another script than PHASES says, or an enemy script run
    for an attack the scene does not give that script."""
    from . import battle as battle_mod
    from . import battlemodel as bm
    from . import config
    from .disc import Disc
    out: dict[str, dict[int, tuple[str, tuple[int, ...]]]] = {}
    names: dict[str, str] = {}
    unseen: dict[str, dict[int, str]] = {}
    problems: list[str] = []
    d = Disc.open(config.base_bin(1))
    try:
        scenes_blob = d.read("BATTLE/SCENE.BIN")
        party: dict[str, dict] = {}
        for f in sorted(root.glob("*/events.json")):
            r = json.loads(f.read_text())
            if "phases" in r:            # a party file's runs (several folders: <MODEL>, <MODEL>-commands)
                p = party.setdefault(r["model"], {"phases": {}, "notes": [], "carried": {}})
                first: dict[str, int] = {}     # the script still running when each phase starts
                for e in r["events"]:
                    if e["actor"] == 0:
                        first.setdefault(e["phase"], e["script"])
                for ph, sc in first.items():
                    p["carried"].setdefault(ph, set()).add(sc)
                for ph, seen in r["phases"].items():          # union of what every run of a phase saw
                    have = p["phases"].setdefault(ph, {})
                    for k, seqs in seen.items():
                        have.setdefault(k, []).extend(x for x in seqs if x not in have[k])
                p["notes"] += r["notes"]
                continue
            if r.get("models"):
                scene_names = attack_names(battle_mod.scenes(scenes_blob)[r["battle"] // 4].raw)
            for name, mo in r.get("models", {}).items():
                if not mo["scripts"]:
                    continue
                attacks: dict[int, list] = {}
                for k, a in r["actors"].items():
                    if a["model"] == name:
                        for aid, aname, s in a["attacks"]:
                            attacks.setdefault(s, []).append((aid, aname))
                        break
                rows = out.setdefault(name, {})
                names[name] = mo["name"]
                own = {aid for v in attacks.values() for aid, _ in v}      # the attack id is battle-wide
                for s_, row in mo["scripts"].items():
                    s = int(s_)
                    if s in ENEMY_NAMES.get(name, {}):
                        role = ENEMY_NAMES[name][s]
                    elif s == 0:
                        role = "idle"
                    elif s == 1 and s not in attacks:
                        role = "hurt"
                    elif s in attacks:
                        role = " / ".join(dict.fromkeys(n for _, n in attacks[s]))
                        bad = [a for a in row["acting"]                              # only this enemy's own count
                               if a in own and a not in {aid for aid, _ in attacks[s]}]
                        if bad:
                            problems.append(f"{name}: script {s} ran for attacks {[hex(a) for a in bad]}, "
                                            f"the scene gives it {[hex(a) for a, _ in attacks[s]]}")
                    elif 1 <= len(foreign := [a for a in row["acting"] if a and a not in own]) <= 2:
                        # moved by another actor's attack (the attack word can be stale: more = unsure)
                        role = "during " + " / ".join(dict.fromkeys(scene_names.get(a, f"{a:#x}") for a in foreign))
                    else:
                        role = f"script {s} (no attack of its own)"
                    if s not in rows:
                        rows[s] = (role, _longest(row["slots"]))
                missed = sorted(set(attacks) - {int(k) for k in mo["scripts"]})
                if missed:
                    unseen[name] = {s: " / ".join(dict.fromkeys(n for _, n in attacks[s])) for s in missed}
                    problems.append(f"{name} ({mo['name']}): attacks not seen in {r['battle']}: " + ", ".join(
                        f"script {s} {v}" for s, v in unseen[name].items()))
                model = bm.load(d, name)
                body, _, _ = model.animations()
                for s, (role, slots) in rows.items():
                    missing = [a for a in slots if a not in body]
                    if missing:
                        problems.append(f"{name}: script {s} plays slots {missing} that hold no animation")
        for model, p in sorted(party.items()):
            rows: dict[int, list[list[int]]] = {}
            for ph, want in PHASES.items():
                seen = p["phases"].get(ph)
                if seen is None and ph == "idle":        # nothing changed while idling: the intro shows it
                    seen = {k: v for k, v in p["phases"].get("intro", {}).items() if k == "0"}
                if seen is None:
                    problems.append(f"{model}: phase {ph} not run")
                    continue
                for s in want:
                    if str(s) not in seen:
                        problems.append(f"{model}: {ph} ran {sorted(int(k) for k in seen)}, not script {s}")
                        continue
                    rows.setdefault(s, []).extend(seen[str(s)])
                for s in OPTIONAL.get(ph, ()) + ONE_OF.get(ph, ()):
                    if str(s) in seen:
                        rows.setdefault(s, []).extend(seen[str(s)])
                if ph in ONE_OF and not any(str(s) in seen for s in ONE_OF[ph]):
                    problems.append(f"{model}: {ph} ran {sorted(int(k) for k in seen)}, none of {ONE_OF[ph]}")
                extra = {int(k) for k in seen if int(k) < PARTY_SCRIPTS} - set(want) - set(OPTIONAL.get(ph, ())) \
                    - set(ONE_OF.get(ph, ())) - {0, 1, 5, 8, 12} - p["carried"].get(ph, set())
                if extra:
                    problems.append(f"{model}: {ph} also ran scripts {sorted(extra)}")
            out[model] = {s: (SCRIPTS[s], _longest(v)) for s, v in sorted(rows.items())}
    finally:
        d.close()
    return out, problems, {"names": names, "unseen": unseen}


def write_table(table: dict, extra: dict, path: Path) -> None:
    lines = ['"""Battle animation roles seen in the emulator (T100): model -> {script: (role,',
             'slots it played in order)}. Written by `python -m fs7.battleanims build` from',
             'out/task-T100/*/events.json; do not edit by hand (fs7/battleanims.py)."""', "",
             "TABLE: dict[str, dict[int, tuple[str, tuple[int, ...]]]] = {"]
    for model in sorted(table):
        lines.append(f"    {model!r}: {{")
        for s, (role, slots) in sorted(table[model].items()):
            lines.append(f"        {s}: ({role!r}, {tuple(slots)!r}),")
        lines.append("    },")
    lines.append("}")
    lines += ["", "# enemy model -> its name in the scene the evidence comes from (FF7's)",
              "NAMES: dict[str, str] = {"] + [f"    {k!r}: {v!r}," for k, v in sorted(extra["names"].items())] + ["}"]
    lines += ["", "# enemy model -> {script: attacks} the scene gives it that the AI did not use in the run",
              "UNSEEN: dict[str, dict[int, str]] = {"] + [f"    {k!r}: {v!r}," for k, v in sorted(extra["unseen"].items())] + ["}"]
    path.write_text("\n".join(lines) + "\n")


# -- CLI ----------------------------------------------------------------------------------------

CORE = ((0, "idle"), (1, "kneel"), (5, "hurt"), (6, "hurt 1"), (7, "hurt 2"), (18, "hurt 3"), (8, "dodge"),
        (20, "Attack"), (29, "Magic"), (31, "Summon"), (32, "Item"), (33, "Throw"), (12, "victory"), (2, "dying"),
        (13, "run"), ((4, 3), "Change"), (60, "limit 1-1"), (71, "after limit"))
COMMANDS = ((34, "Steal"), (36, "Mug"), (38, "Sense"), (40, "Morph"), (42, "D.blow"), (44, "Manip."),
            (22, "2x-Cut"), (23, None), (24, "4x-Cut"), (25, None), (26, None), (27, None), (21, "Slash-All"),
            (28, "Flash"))


TRIGGERS = {   # script -> what made it run (observe_party's phases)
    0: "standing", 1: "HP poked to 1/10 (near death); also Sleep, Paralysis", 2: "an MP's hit at 1 HP",
    3: "Change (◀ in the command menu) from the back row", 4: "Change from the front row",
    5: "an MP's Machine Gun (hurt index 0)", 8: "an MP's attack that missed (accuracy, +0x00, poked to 0)", 6: "hurt index 1 (poked)",
    7: "hurt index 2 (poked)", 18: "hurt index 3 (poked)", 12: "the last enemy killed", 13: "L1+R1",
    20: "Attack; also Mime after Attack, Confusion, Berserk", 21: "Slash-All", 22: "Double Cut (2x-Cut)",
    23: "Double Cut (2x-Cut)", 24: "Double Cut mastered (4x-Cut)", 25: "4x-Cut", 26: "4x-Cut", 27: "4x-Cut",
    28: "Slash-All mastered (Flash)", 29: "Magic: Fire", 31: "Summon: Shiva", 32: "Item: Potion",
    33: "Throw: 4-point Shuriken", 34: "Steal", 36: "Steal mastered (Mug)", 38: "Sense", 40: "Morph",
    42: "Deathblow", 44: "Manipulate", 60: "the first limit, gauge 255", 71: "TIFA's Beat Rush, after it",
}


def _slots(slots) -> str:
    return " ".join(str(a) for a in slots) or "-"


def markdown() -> str:
    """The FORMATS.md tables: party files (core roles, then command scripts) and enemies."""
    party = [m for m in PARTY_SETUP if m in TABLE]
    out = ["| script | role | trigger |", "| --- | --- | --- |"]
    out += [f"| {s} | {r} | {TRIGGERS.get(s, '')} |" for s, r in sorted(SCRIPTS.items())]
    out += ["", "| file | " + " | ".join(n for _, n in CORE) + " |", "|" + " --- |" * (len(CORE) + 1)]
    for m in party:
        t = TABLE[m]
        cells = []
        for s, _ in CORE:
            s = next((x for x in (s if isinstance(s, tuple) else (s,)) if x in t), None)
            cells.append(_slots(t[s][1]) if s is not None else "?")
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    out += ["", "| file | " + " | ".join(n for _, n in COMMANDS if n) + " |",
            "|" + " --- |" * (len([n for _, n in COMMANDS if n]) + 1)]
    for m in party:
        t = TABLE[m]
        cells, cur = [], None
        for s, n in COMMANDS:
            v = _slots(t[s][1]) if s in t else "?"
            if n is None:
                cells[-1] += f" / {v}"
            else:
                cells.append(v)
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    out += ["", "| file | enemy | script: slots (role) | not seen |", "| --- | --- | --- | --- |"]
    for m in sorted(k for k in TABLE if k.startswith("ENEMY")):
        t = TABLE[m]
        cells = [f"{s}: {_slots(sl)} ({r})" for s, (r, sl) in sorted(t.items())]
        miss = "; ".join(f"{s}: {n}" for s, n in sorted(UNSEEN.get(m, {}).items())) or "-"
        out.append(f"| {m} | {ENEMY_TITLES.get(m, '')} | " + "; ".join(cells) + f" | {miss} |")
    return "\n".join(out)


def _print_table() -> None:
    for model in sorted(TABLE):
        print(model)
        for slot, r in roles(model).items():
            print(f"  {slot:3d}  {r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.battleanims", description=(__doc__ or "").split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    tp = sub.add_parser("table", help="print slot -> role per model")
    tp.add_argument("--markdown", action="store_true", help="the docs/FORMATS.md tables instead")
    bp = sub.add_parser("build", help="write battleanims_data.py from the evidence (out/task-T100)")
    bp.add_argument("--evidence", help="folder of <MODEL>/events.json (default out/task-T100)")
    o = sub.add_parser("observe", help="watch battle models in the emulator (base disc 1)")
    o.add_argument("models", nargs="+", help="party files (CLOUD, BARRETT2, ...) or enemies (ENEMY022, ...)")
    o.add_argument("--frames", type=int, default=6000, help="enemies: frames to let the AI act (default 6000)")
    o.add_argument("--phases", help="comma-separated subset (idle,hurt,attack,magic,item,weak,victory,limit,summon,"
                                    "run,hurt-types,conditions,steal,sense,morph,deathblow,mime,2x-cut,slash-all,death)")
    o.add_argument("--out", help="evidence folder (default out/task-T100)")
    a = p.parse_args(argv)
    if a.cmd == "table":
        print(markdown()) if a.markdown else _print_table()
        return 0
    from . import config
    if a.cmd == "build":
        table, problems, extra = build(Path(a.evidence) if a.evidence else config.OUT / "task-T100")
        write_table(table, extra, Path(__file__).with_name("battleanims_data.py"))
        print(f"{len(table)} models -> {Path(__file__).with_name('battleanims_data.py')}")
        for p_ in problems:
            print(f"  {p_}")
        return 0
    root = Path(a.out) if a.out else config.OUT / "task-T100"
    s = Session()
    try:
        for model in a.models:
            if model.upper().startswith("ENEMY"):
                r = observe_enemy(model, root / model.upper(), s, a.frames)
                print(f"{r['model']} battle {r['battle']} ({r['seconds']} s)")
                for name, mo in r["models"].items():
                    print(f"  {name} {mo['name']} (actors {mo['actors']})")
                    for sc, row in sorted(mo["scripts"].items(), key=lambda kv: int(kv[0])):
                        print(f"    s{sc}: {row['slots']} acting {[hex(x) for x in row['acting']]}")
                continue
            r = observe_party(model, root / model.upper(), s, a.phases.split(",") if a.phases else None)
            print(f"{r['model']} ({r['seconds']} s)")
            for ph, seq in r["phases"].items():
                print(f"  {ph:12s} " + "  ".join(f"s{k}: {v}" for k, v in seq.items()))
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

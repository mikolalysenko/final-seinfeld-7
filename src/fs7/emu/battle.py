"""Battle helpers: start a battle, read the actors, drive the command menus,
wait for actions, and tell when and how a battle ended.

    from fs7.emu.battle import Battle
    b = Battle(m).start(300)               # from an idle field, any battle id
    b.freeze_enemies()                     # optional: Stop on every enemy
    b.summon("Shiva")                      # wait for a turn, Cameo -> row, all enemies
    b.item("Remedy", target=1)             # Item -> slot, target party slot 1
    b.attack(target=4)                     # actor 4 = first enemy
    b.limit("1-3")                         # Snap! row of the current level
    print(b.actors()[4].hp, b.conditions(1))
    b.finish()                             # kill the enemies, through the spoils, back on the field
    b.spoils()                             # or: win and stop on the gil spoils screen (finish() goes on)

Everything here was found with the headless driver (task T081) and is
listed in docs/FORMATS.md "RAM map" (battle). Actor numbers follow the
battle: 0-2 party slots, 4-9 enemies (3 is unused).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from .. import attack as _attack
from ..soundtrack import REPLACES
from . import ram as R
from . import savemap as SM
from .boot import Timeout
from .battle_packets import PacketUsage

# -- RAM ------------------------------------------------------------------------
ACTORS = 0x800F83E0               # 10 x 0x68: the battle's actor records
ACTOR_SIZE = 0x68
A_STATUS, A_LEVEL, A_MP, A_MAX_MP, A_HP, A_MAX_HP = 0x00, 0x09, 0x28, 0x2A, 0x2C, 0x30
UI = 0x800F5BB8                   # 10 x 0x44: per-actor timers and the HP/MP the windows show
UI_SIZE = 0x44
U_ATB, U_HP, U_MP = 0x04, 0x3C, 0x3E   # u16 each; ATB 0xFFFF = turn ready; HP/MP update when an action lands
PARTY_SLOTS = (0, 1, 2)
ENEMY_SLOTS = (4, 5, 6, 7, 8, 9)

MENU = 0x800F3896                 # u16: the open battle menu (MENUS); 0xFFFF none
MENU_PREV = 0x800F3894            # u16: the menu below it
MENU_COMMAND = 0x800F389C         # u8: command id being chosen (1 attack, 2 magic, 3 summon, 4 item, 20 limit)
MENU_ACTION = 0x800F389E          # u16: item / spell / summon id being chosen (limit: id - 0x80)
MENU_ACTOR = 0x800F38A0           # u8: party slot whose menu is open
MENU_TARGET = 0x800F38A7          # u8: actor under the target cursor
TARGET_MASK = 0x801516F8          # u16 while a target is picked: bit k = actor k can be picked
TARGET_POINTS = 0x801516FC        # 10 x 8 bytes: s16 x, y where the cursor points at actor k on screen (then
                                  # a second x, y); ◀▶▲▼ move to the next actor that way from these (T185)
TIFA_REELS = 0x1B
REEL_START, REEL_EVERY = 46, 36  # frames from opening to the first stop, then between stops
MENUS = {TIFA_REELS: "reels", 1: "command", 5: "item", 6: "magic", 7: "summon", 0x18: "limit", 0: "target"}
MENU_IDS = {v: k for k, v in MENUS.items()}

# cursor records, 0x12 bytes: +0 u16 top row (scroll), +2 u16 columns, +4 u16 rows,
# +8 u8 column, +9 u8 row on screen, +0xA visible columns, +0xB visible rows
CURSORS = {"command": 0x800F90B6, "item": 0x800F90C8, "magic": 0x800F90DA, "summon": 0x800F90EC,
           "limit": 0x800F9110}       # party slot 0's; each slot has its own set, CURSOR_STRIDE apart
MAX_HP = 1_000_000                # the largest max HP in FF7 (Emerald Weapon): bigger means no actor there
CURSOR_STRIDE = 0x240             # slot 1's command cursor row is at 0x800F92FF, slot 2's at 0x800F953F (T098)

LABELS = 0x800F3184               # 32 x 10 bytes: battle condition labels (BATTLE.X data)
MESSAGE = 0x800F3A80              # the battle's pool of AI lines (SCENE.BIN text, FF7 text, 0xFF after each):
MESSAGE_POOL = 0x200              # each line shown is appended (the first, e.g. an opener, stays; T125). The engine
                                  # puts its own strings there too when an item is used: one starting with 0xF8 and
ENGINE_LINES = (b"\x21\x52\x45\x41\x1a",)  # KERNEL battle text 39 "Area:"; `messages` leaves both out
COLUMN_MODE = 0x8016208C          # s16 while a target is picked: 0 HP, 1 MP, 2 STATUS
COLUMN_CONDITIONS = 0x800F9F28    # u32 per party row: the conditions the STATUS column cycles through
LIVE_CONDITIONS = 0x801636C0      # u32 per party row (16-byte stride): copied to COLUMN_CONDITIONS now and then
LABEL_MASK = 0xFF9CC7FC           # bits the column skips (docs/FORMATS.md); only bits 0-26 cycle
FIELD_SIG = 96                    # bytes of the field script compared to tell the field is back
BATTLE_RESULT = 0x800707BE        # u16 returned by the field BTRLD opcode after a battle
BATTLE_ID = 0x800F83CC            # u16: the battle being fought (scene * 4 + formation; 300, 324 seen; T098)
ACTING = 0x800F83CE               # u16: the enemy attack id executing now, 0 between enemy actions and for
                                  # party actions (Guard Scorpion 0x11A-0x120, the MPs 0x110/0x111; T098)
SONG = R.SONG                     # u16: the song id playing (8 = the battle theme, 47 = Fanfare)
CURRENT = 0x800F692C              # 8 bytes: the action executing (kept after it ends until the next starts; T109)
QUEUE = 0x800F6934                # 8-byte entries, waiting turns and actions; +0 0xFF = free slot (T109)
QUEUE_SLOTS = 16
# an action (CURRENT or a QUEUE entry): +0 u8 priority (6 waiting / party command, 2 enemy AI action),
# +1 u8 serial (one per queued turn), +2 u8 actor, +3 u8 command (1 Attack, 2 Magic, 3 Summon, 4 Item,
# 20 Limit, 0x20 enemy attack; 0xFF = an enemy turn whose AI has not run yet), +4 u16 attack (enemy: index
# into SCENE_ATTACKS; party: the item / spell id the menu picked, 0 for Attack), +6 u16 targets (bit k = actor k)
SCENE_ATTACKS = 0x800F64EC        # 32 x u16: the scene's attack ids (SCENE.BIN), as enemy actions index them
ENEMY_ATTACK = 0x20               # command id of an enemy AI action

COMMANDS = {"attack": 1, "magic": 2, "summon": 3, "item": 4, "limit": 20}
STATUSES = _attack.STATUSES       # bit n -> FF7 name


def actor_addr(k: int) -> int:
    return ACTORS + ACTOR_SIZE * k


def ui_addr(k: int) -> int:
    return UI + UI_SIZE * k


# -- condition names -------------------------------------------------------------
_COND = None


def condition_table() -> list[dict]:
    """Per status bit: FF7 name, the mod's status-screen name and battle label
    (mod/text/menus.toml), so scenarios can say "darkness" or "Drunk",
    "paralyzed" or "Ah-Choo"."""
    global _COND
    if _COND is None:
        from .. import config, menus
        tables = {t.name: t for t in menus.load(config.MOD / "text" / "menus.toml")}
        status, label = tables.get("status"), tables.get("battle_status")
        out = []
        for bit, ff7 in enumerate(STATUSES):
            row = {"bit": bit, "ff7": ff7, "name": None, "label": None}
            if status and bit < len(status.labels) and status.labels[bit]:
                row["name"] = status.replacements.get(status.labels[bit], status.labels[bit])
            if label and bit < len(label.labels) and label.labels[bit]:
                row["label"] = label.replacements.get(label.labels[bit], label.labels[bit])
            out.append(row)
        _COND = out
    return _COND


def condition_bit(name: str | int) -> int:
    if isinstance(name, int):
        return name
    key = SM_norm(name)
    for row in condition_table():
        if key in {SM_norm(x) for x in (row["ff7"], row["name"], row["label"]) if x}:
            return row["bit"]
    raise KeyError(f"unknown condition {name!r}")


def SM_norm(s: str) -> str:   # noqa: N802 (shared normaliser)
    from .names import norm
    return norm(s)


def condition_names(mask: int) -> list[str]:
    return [STATUSES[i] for i in range(32) if mask >> i & 1]


@dataclass
class Actor:
    k: int
    hp: int
    max_hp: int
    mp: int
    max_mp: int
    level: int
    status: int
    atb: int
    shown_hp: int
    shown_mp: int

    @property
    def side(self) -> str:
        return "party" if self.k < 4 else "enemy"

    @property
    def conditions(self) -> list[str]:
        return condition_names(self.status)

    @property
    def dead(self) -> bool:
        return self.hp == 0 or bool(self.status & 1)

    def has(self, name: str | int) -> bool:
        return bool(self.status >> condition_bit(name) & 1)

    def as_dict(self) -> dict:
        return {"hp": self.hp, "max_hp": self.max_hp, "mp": self.mp, "max_mp": self.max_mp,
                "level": self.level, "conditions": self.conditions, "atb": self.atb}


class ActionError(AssertionError):
    pass


@dataclass
class Battle:
    m: object
    battle_id: int | None = None
    log: list[dict] = field(default_factory=list)
    signature: bytes = b""
    packets: PacketUsage = field(default_factory=PacketUsage, init=False)
    field_id: int = 0
    last: dict[int, Actor] = field(default_factory=dict)   # actors when last seen in battle
    result: str | None = None
    _pending: dict | None = None
    _frozen: list = field(default_factory=list)
    _kept: list = field(default_factory=list)
    _toggles: list = field(default_factory=list)
    messages: list = field(default_factory=list)   # battle messages seen: (frame, text)
    _last_message: bytes = b""

    # -- start / end -------------------------------------------------------------
    def start(self, battle_id: int, limit: int = 1500) -> "Battle":
        """From an idle field: request the battle, wait until it is on screen,
        then clear the field's request (left set, the field restarts the
        battle when it resumes)."""
        m = self.m
        if m.u8(R.MODULE) != 7 or m.u8(R.REQUEST) != 0:
            raise RuntimeError(f"battle needs an idle field ({R.snapshot(m)})")
        self.battle_id, self.field_id = battle_id, m.field_id()
        self.signature = m.read(R.FIELD_SCRIPT, FIELD_SIG)
        t0 = m.frames
        for addr, data in R.battle_request(battle_id):
            m.poke(addr, data)
        m.run(60)
        m.run_until(lambda: m.read(R.FIELD_SCRIPT, FIELD_SIG) != self.signature, limit, what="battle loading")
        m.run_until(lambda: m.u16(MENU) == 0xFFFF and m.brightness() > 10 and self._actors_valid(),
                    limit, what=f"battle {battle_id} on screen")
        m.poke(R.REQUEST, b"\x00")
        self.last = self.actors()
        self.packets = PacketUsage()
        self._last_message = b""          # the pool holds only this battle's lines by now (an opener included)
        m.hooks.append(self._watch)
        self._note("start", battle=battle_id, frames=m.frames - t0)
        return self

    def _watch(self, m) -> None:
        """Hook: record each new battle message (enemy AI lines): every
        string of the pool that appears or changes, in pool order."""
        if not self.in_battle():
            if self._watch in m.hooks:
                m.hooks.remove(self._watch)
            return
        self.packets.observe(m)
        raw = m.read(MESSAGE, MESSAGE_POOL)
        if raw == self._last_message:
            return
        before = self._last_message.split(b"\xff")[:-1]
        self._last_message = raw
        from .. import text
        for i, entry in enumerate(raw.split(b"\xff")[:-1]):
            if not entry or not entry[0] or entry[0] >= 0xE0 and entry[0] != 0xEA or entry in ENGINE_LINES:
                continue                  # empty, an engine template (0xEA is a party name, a line may start with it)
            if i >= len(before) or before[i] != entry:
                t = text.decode(entry + b"\xff", stop_at_end=True).strip()
                if t:
                    self.messages.append((m.frames, t))

    def message(self) -> str:
        """The first line of the battle's message pool (the first an enemy showed)."""
        from .. import text
        return text.decode(self.m.read(MESSAGE, 64), stop_at_end=True).strip()

    def _note(self, event: str, **kw) -> dict:
        entry = {"event": event, "frame": self.m.frames, **kw}
        self.log.append(entry)
        return entry

    def _actors_valid(self) -> bool:
        a = self.m.read(ACTORS, ACTOR_SIZE)
        hp, max_hp = struct.unpack_from("<II", a, A_HP)
        return 0 < max_hp <= MAX_HP and hp <= max_hp

    def in_battle(self) -> bool:
        return self.m.read(R.FIELD_SCRIPT, FIELD_SIG) != self.signature

    # -- reading ---------------------------------------------------------------
    def actor(self, k: int) -> Actor:
        m = self.m
        a = m.read(actor_addr(k), ACTOR_SIZE)
        u = m.read(ui_addr(k), UI_SIZE)
        return Actor(k, *struct.unpack_from("<II", a, A_HP), *struct.unpack_from("<HH", a, A_MP), a[A_LEVEL],
                     struct.unpack_from("<I", a, A_STATUS)[0], struct.unpack_from("<H", u, U_ATB)[0],
                     *struct.unpack_from("<HH", u, U_HP))

    def actors(self) -> dict[int, Actor]:
        """Actors present (max HP set): party 0-2, enemies 4-9."""
        out = {}
        for k in PARTY_SLOTS + ENEMY_SLOTS:
            a = self.actor(k)
            if 0 < a.max_hp <= MAX_HP:
                out[k] = a
        if self.in_battle() and out:
            self.last = out
        return out

    def party(self) -> dict[int, Actor]:
        return {k: a for k, a in self.actors().items() if k < 4}

    def enemies(self) -> dict[int, Actor]:
        return {k: a for k, a in self.actors().items() if k >= 4}

    def menu(self) -> str | None:
        v = self.m.u16(MENU)
        return None if v == 0xFFFF else MENUS.get(v, v)

    def snapshot(self) -> dict:
        return {k: a.as_dict() for k, a in self.actors().items()}

    # -- conditions --------------------------------------------------------------
    def inflict(self, k: int, *names, until_shown: bool = False, via: tuple[int, int] | None = None,
                limit: int = 900, keep: bool = False) -> dict:
        """Set conditions on actor k directly (a poke, not an attack).

        The party window's STATUS column (the battle condition labels) does
        not read the actor's conditions live: the battle copies a member's
        conditions into its list (COLUMN_CONDITIONS) when an action lands on
        that member (seen: an enemy's hit, a Potion; T081). With
        `until_shown`, the conditions are re-applied every frame (an enemy's
        hit wakes a sleeper) until that list has them: `via` = (party slot,
        item id) uses that item on k to trigger it (a Potion: harmless),
        else it waits for an enemy to act. If the list still lacks them after
        `limit` frames it is written directly and the result says "forced".
        With `keep`, the conditions stay held until the next action is
        confirmed (a poked condition with a timer, like Paralyze, otherwise
        wears off at once)."""
        a = actor_addr(k)
        mask = sum(1 << condition_bit(n) for n in names)

        def put(m):
            m.poke(a + A_STATUS, struct.pack("<I", m.u32(a + A_STATUS) | mask))
        put(self.m)
        out = {"actor": k, "conditions": condition_names(mask), "list": None, "waited": 0}
        want = mask & LABEL_MASK & 0x7FFFFFF
        if until_shown and k <= 2 and want:
            m = self.m
            start = m.frames
            m.hooks.append(put)
            try:
                if via is not None:
                    self.act("item", via[1], k, via[0])
                while m.u32(COLUMN_CONDITIONS + 4 * k) & want != want and m.frames - start < limit:
                    m.run(2)
            finally:
                m.hooks.remove(put)
            out["waited"] = m.frames - start
            if m.u32(COLUMN_CONDITIONS + 4 * k) & want == want:
                out["list"] = "game"
            else:
                m.poke(COLUMN_CONDITIONS + 4 * k, struct.pack("<I", m.u32(COLUMN_CONDITIONS + 4 * k) | want))
                out["list"] = "forced"
            put(m)
        if keep:
            self.m.hooks.append(put)
            self._kept.append(put)
        self._note("inflict", **out)
        return out

    def unkeep(self) -> None:
        for h in self._kept:
            if h in self.m.hooks:
                self.m.hooks.remove(h)
        self._kept = []

    def clear(self, k: int, *names) -> None:
        a = actor_addr(k)
        mask = sum(1 << condition_bit(n) for n in names)
        self.m.poke(a + A_STATUS, struct.pack("<I", self.m.u32(a + A_STATUS) & ~mask & 0xFFFFFFFF))

    def freeze_enemies(self, how: str = "atb") -> None:
        """Keep the enemies from acting, so only the party does. "atb" (the
        default) holds their ATB at 0 every frame through a Machine hook
        until the battle ends; "stop" gives them the Stop condition, which
        wears off and also halts the STATUS column's label cycle (T081)."""
        if how == "stop":
            for k in self.enemies():
                self.inflict(k, "stop")
            return
        self.freeze(*self.enemies())

    def freeze(self, *actors: int) -> None:
        """Hold these actors' ATB at 0 every frame until the battle ends, so
        they never get a turn (added to any already held). Party slots too:
        a confused or berserk member acts on their own, and a confused one
        hitting itself cures the confusion and refreshes its STATUS list
        (T108)."""
        self._frozen = sorted(set(self._frozen) | set(actors))
        if self._hold not in self.m.hooks:
            self.m.hooks.append(self._hold)
        self._note("freeze", actors=list(actors))

    def _hold(self, m) -> None:
        if not self._frozen:
            if self._hold in m.hooks:
                m.hooks.remove(self._hold)
            return
        for k in self._frozen:
            m.poke(ui_addr(k) + U_ATB, b"\0\0")

    def release(self) -> None:
        """Undo freeze_enemies (the ATB hold) and the other toggles."""
        self._frozen = []
        if self._hold in self.m.hooks:
            self.m.hooks.remove(self._hold)
        for h in self._toggles:
            if h in self.m.hooks:
                self.m.hooks.remove(h)
        self._toggles = []

    def toggle(self, name: str) -> None:
        """A per-frame debug toggle until the battle ends: "immortal" (the
        party can't die: `keep_alive`, each refill noted in the log as
        "revive") or "full_atb" (the party's ATB refills at once: `fill_atb`).
        "freeze" is freeze_enemies."""
        if name == "freeze":
            return self.freeze_enemies()
        fn = TOGGLES[name]

        def hook(m):
            if not self.in_battle():
                if hook in m.hooks:
                    m.hooks.remove(hook)
                return
            revived = fn(m)
            if revived:
                self._note("revive", actors=revived)
        self.m.hooks.append(hook)
        self._toggles.append(hook)
        self._note("toggle", name=name)

    def labels(self) -> list[str]:
        """The 32 battle condition labels as loaded in RAM (BATTLE.X)."""
        from .. import text
        raw = self.m.read(LABELS, 320)
        return [text.decode(raw[10 * i:10 * i + 10], stop_at_end=True) for i in range(32)]

    def status_column(self) -> dict[int, list[str]] | None:
        """While a target is picked for a condition-curing action: per party
        row, the labels the STATUS column cycles through (from the game's own
        list and label table). None when the column shows HP/MP/BARRIER."""
        if self.m.s16(COLUMN_MODE) != 2:
            return None
        labels = self.labels()
        out = {}
        for row in self.party():
            conds = self.m.u32(COLUMN_CONDITIONS + 4 * row) & LABEL_MASK & 0x7FFFFFF
            out[row] = [labels[b] for b in range(27) if conds >> b & 1 and labels[b]]
        return out

    # -- turns and menus ---------------------------------------------------------
    def wait_turn(self, who: int | None = None, limit: int = 6000) -> int:
        """Run until a party member's command menu is open (party slot `who`,
        or anyone). Passes the menu on with Triangle while someone else's is
        open and `who` is ready. Returns the slot."""
        m = self.m
        start = m.frames
        while True:
            if m.frames - start > limit:
                raise Timeout(f"no turn for {'anyone' if who is None else f'party slot {who}'} in {limit} frames "
                              f"(menu {self.menu()}, {self.snapshot()})")
            if not self.in_battle():
                raise ActionError("the battle ended while waiting for a turn")
            if m.u16(MENU) == 1:
                active = m.u8(MENU_ACTOR)
                if who is None or active == who:
                    m.run(8)
                    if m.u16(MENU) == 1 and m.u8(MENU_ACTOR) == active:
                        return active
                    continue
                if self.actor(who).atb == 0xFFFF:
                    m.tap("triangle", 4, 16)
                    continue
            m.run(2)

    def item_slot(self, item: int) -> int | None:
        """Row containing a usable quantity in the current battle's item list."""
        from ..snaprec import BATTLE_ITEMS
        records = self.m.read(BATTLE_ITEMS, 6 * SM.ITEM_SLOTS)
        for row, (ident, quantity) in enumerate(struct.iter_unpack("<HB3x", records)):
            if ident == item and quantity:
                return row
        return None

    def _cursor(self, menu: str) -> tuple[int, int, int, int]:
        """(top row, column, row on screen, columns) of a menu's cursor, for
        the party member whose menu is open (each has its own cursors)."""
        r = self.m.read(CURSORS[menu] + CURSOR_STRIDE * min(self.m.u8(MENU_ACTOR), 2), 0x12)
        return struct.unpack_from("<H", r, 0)[0], r[8], r[9], struct.unpack_from("<H", r, 2)[0]

    def _goto(self, menu: str, index: int, tries: int = 64) -> None:
        """Move `menu`'s cursor to grid position `index` (row-major)."""
        m = self.m
        for _ in range(tries):
            top, col, row, cols = self._cursor(menu)
            cols = max(cols, 1)
            want_row, want_col = divmod(index, cols)
            have_row = top + row
            if (have_row, col) == (want_row, want_col):
                return
            if have_row != want_row:
                m.tap("down" if want_row > have_row else "up", 4, 12)
            else:
                m.tap("right" if want_col > col else "left", 4, 12)
        raise ActionError(f"{menu} cursor did not reach {index} ({self._cursor(menu)})")

    def _open(self, menu: str, limit: int = 120) -> None:
        m = self.m
        m.tap("circle", 4, 2)
        m.run_until(lambda: m.u16(MENU) == MENU_IDS[menu], limit, what=f"{menu} menu")
        m.run(12)

    def _command(self, slot: int, command: str) -> None:
        cmds = SM.read_cache(self.m, slot)["commands"]
        name = command
        if command == "limit" and "limit" not in cmds:
            name = "attack"            # the battle swaps Attack for Snap! when the gauge fills
        if command == "attack" and "attack" not in cmds and "limit" in cmds:
            raise ActionError("the Snap! gauge is full: the Attack row is Snap! (use limit)")
        if name not in cmds:
            raise ActionError(f"party slot {slot} has no {command} command ({[c for c in cmds if c]})")
        col, row = divmod(cmds.index(name), 4)       # the cache lists them column by column
        cols = max(self._cursor("command")[3], 1)
        self._goto("command", row * cols + col)
        self.m.run(4)

    def _target(self, target: int | None, limit: int = 240) -> int:
        """In the target menu: move the cursor to actor `target` (None = keep
        the default), confirm, and wait for the menus to close. Left/Right
        walk every target in screen order, across both sides."""
        m = self.m
        m.run_until(lambda: m.u16(MENU) == 0, limit, what="target menu")
        m.run(12)
        if target is not None:
            for direction in ("right", "left", "up", "down"):
                for _ in range(10):
                    if m.u8(MENU_TARGET) == target:
                        break
                    m.tap(direction, 4, 12)
                if m.u8(MENU_TARGET) == target:
                    break
            if m.u8(MENU_TARGET) != target:
                self._steer(target)
            if m.u8(MENU_TARGET) != target:
                raise ActionError(f"target cursor never reached actor {target} (on {m.u8(MENU_TARGET)}; "
                                  f"pickable {self.m.u16(TARGET_MASK):#06x})")
        chosen = m.u8(MENU_TARGET)

        def selection():
            return m.u8(MENU_ACTOR), m.u8(MENU_COMMAND), m.u16(MENU_ACTION), m.u8(MENU_TARGET)

        pending = selection()

        def confirmed():
            if m.u16(MENU) != 0:
                return True
            if selection() != pending:
                raise ActionError("battle selection changed before target confirmation")
            return False

        self.unkeep()
        # Cameo playback can keep the target cursor open while it ignores Circle.
        m.run_until(confirmed, 6000, buttons="circle", on=4, off=12, what="target confirmed")
        m.run(2)
        return chosen

    def target_point(self, k: int) -> tuple[int, int]:
        """Where the target cursor points at actor `k` on screen (x, y), while a target is picked."""
        return self.m.s16(TARGET_POINTS + 8 * k), self.m.s16(TARGET_POINTS + 8 * k + 2)

    def _steer(self, target: int, tries: int = 12) -> None:
        """Move the target cursor towards actor `target` by its point on screen: the game moves it to the
        next actor in the direction pressed, so the side where the target lies most is tried first. The
        sweep in _target misses an actor reachable only by an Up/Down after a Left/Right (T185: George's
        new model put his point 6 px lower, below Jerry instead of to his left)."""
        m = self.m
        for _ in range(tries):
            cur = m.u8(MENU_TARGET)
            if cur == target:
                return
            (xc, yc), (xt, yt) = self.target_point(cur), self.target_point(target)
            h, v = ("right" if xt > xc else "left"), ("down" if yt > yc else "up")
            for d in ((h, v) if abs(xt - xc) >= abs(yt - yc) else (v, h)):
                m.tap(d, 4, 12)
                if m.u8(MENU_TARGET) != cur:
                    break
            else:
                return                    # stuck: neither way moves it

    def stop_reels(self, start: int = REEL_START, shots=None) -> int:
        """Stop each of Tifa's spinning reels with Circle. The game picks the target."""
        m = self.m
        if m.u16(MENU) != TIFA_REELS:
            raise ActionError("Elaine's reels are not open")
        t = m.frames
        for i in range(9):
            press = start + REEL_EVERY * i
            while m.frames - t < press + REEL_EVERY and m.u16(MENU) == TIFA_REELS:
                m.run(1, "circle" if press <= m.frames - t < press + 4 else None)
                if shots:
                    shots(m)
            if m.u16(MENU) != TIFA_REELS:
                return i + 1
        raise Timeout("Elaine's reels are still spinning after nine stops")

    def act(self, command: str, what: int | None = None, target: int | None = None, who: int | None = None,
            wait: bool = True, shots=None, hold: bool = False) -> dict:
        """Choose `command` for party slot `who` (default: whoever's turn it
        is) with `what` (item id, spell id, summon index, limit row) on
        `target` (actor; None = the game's default). Waits for the action to
        land unless `wait` is False. With `hold`, leave the target menu or
        Elaine's reels open for `confirm()`. Returns before/after actor
        snapshots."""
        m = self.m
        slot = self.wait_turn(who)
        reels = command == "limit" and m.u8(SM.PARTY + slot) == SM.CHARACTERS.index("tifa")
        if reels and (what not in (None, 0) or target is not None):
            raise ActionError("Elaine plays her learned Snap! chain on the game's target; use row 0 and target=None")
        before = self.snapshot()
        entry = self._note(command, who=slot, what=what, target=target)
        self._command(slot, command)
        if command == "attack":
            m.tap("circle", 4, 2)
            m.run(12)
            if m.u16(MENU) == MENU_IDS["limit"]:
                m.tap("cross", 4, 20)
                raise ActionError("the Snap! gauge is full: the Attack row is Snap! (use limit)")
        elif command == "item":
            index = self.item_slot(what)
            if index is None:
                raise ActionError(f"item {what} is out of stock in this battle")
            self._open("item")
            self._goto("item", index, tries=SM.ITEM_SLOTS + 1)
        elif command == "magic":
            grid = SM.read_cache(m, slot)["magic"]
            if what not in grid:
                raise ActionError(f"spell {what} not in party slot {slot}'s magic menu ({sorted(grid)})")
            self._open("magic")
            self._goto("magic", grid[what])
        elif command == "summon":
            if what not in SM.read_cache(m, slot)["summons"]:
                raise ActionError(f"summon {what} not in party slot {slot}'s Cameo menu")
            self._open("summon")
            self._goto("summon", what)
        elif reels:
            m.tap("circle", 4, 2)
            m.run_until(lambda: m.u16(MENU) == TIFA_REELS, 120, what="Elaine's slot reels")
            entry["reels"] = True
        elif command == "limit":
            self._open("limit")
            self._goto("limit", what)
        else:
            raise ValueError(f"unknown command {command}")
        if command != "attack" and not reels:
            m.run(6)
            m.tap("circle", 4, 2)
        entry["command_id"] = m.u8(MENU_COMMAND)
        entry["action"] = m.u16(MENU_ACTION) + (0x80 if entry["command_id"] == COMMANDS["limit"] else 0)
        entry["before"] = before
        if hold:
            if not reels:
                m.run_until(lambda: m.u16(MENU) == 0, 240, what="target menu")
                m.run(30)
            self._pending = entry
            return entry
        return self._finish_command(entry, target, wait, shots)

    def confirm(self, target: int | None = None, wait: bool = True, shots=None) -> dict:
        """Finish an action held at its target menu or at Elaine's spinning reels."""
        return self._finish_command(self._pending, target, wait, shots)

    def _finish_command(self, entry: dict, target: int | None, wait: bool, shots) -> dict:
        if entry.get("reels"):
            if target is not None:
                raise ActionError("Elaine's reels use the game's target")
            entry["presses"] = self.stop_reels(shots=shots)
            entry["action"] = self.m.u16(MENU_ACTION) + 0x80
        else:
            entry["target"] = self._target(target)
        if wait:
            self.wait_action(entry["who"], shots=shots)
            entry["after"] = self.snapshot()
        return entry

    def wait_action(self, slot: int, limit: int = 6000, settle: int = 30, shots=None) -> int:
        """Run until party slot `slot`'s action has landed: its ATB resets
        when the action ends (HP/MP shown update at the same time). `shots`
        is called every frame with the machine (for contact sheets)."""
        m = self.m
        start = m.frames
        while self.actor(slot).atb == 0xFFFF:
            if m.frames - start > limit:
                raise Timeout(f"party slot {slot}'s action did not finish in {limit} frames")
            if not self.in_battle():
                break
            m.run(1)
            if shots:
                shots(m)
        m.run(settle)
        self.actors()
        return m.frames - start

    # -- the commands ------------------------------------------------------------
    def attack(self, target: int | None = None, who: int | None = None, **kw) -> dict:
        return self.act("attack", None, target, who, **kw)

    def item(self, item: int, target: int | None = None, who: int | None = None, **kw) -> dict:
        return self.act("item", item, target, who, **kw)

    def magic(self, spell: int, target: int | None = None, who: int | None = None, **kw) -> dict:
        return self.act("magic", spell, target, who, **kw)

    def summon(self, index: int, target: int | None = None, who: int | None = None, **kw) -> dict:
        return self.act("summon", index, target, who, **kw)

    def limit(self, row: int, target: int | None = None, who: int | None = None, **kw) -> dict:
        """Snap! in `row` (0-2) of the limit menu (the current level's
        learned Snap!s, in slot order). For Elaine, row 0 plays her learned
        chain on the game's target. The gauge must be full."""
        return self.act("limit", row, target, who, **kw)

    # -- ending ------------------------------------------------------------------
    def finish(self, kill: bool = True, limit: int = 12000) -> str:
        """End the battle and return to the field: with `kill`, set every
        enemy's HP to 0 with the death condition first. Presses Circle
        through the victory and spoils screens. Returns the result:
        "win", "lose" (game over) or "escape"."""
        if kill:
            self.kill()
        return self.wait_end(limit)

    def kill(self) -> None:
        """Every enemy's HP to 0, with the death condition."""
        m = self.m
        if self.in_battle():
            for k in self.enemies():
                a = actor_addr(k)
                m.poke(a + A_HP, b"\0\0\0\0")
                m.poke(a + A_STATUS, struct.pack("<I", m.u32(a + A_STATUS) | 1))
            self.actors()       # keep the final HP and status for callers inspecting the fight

    def spoils(self, kill: bool = True, limit: int = 6000, settle: int = 30) -> dict:
        """Win (with `kill`) and stop on the spoils screen that counts the gil: tap Circle
        through the victory and the Exposure/Stamps screen until the savemap's gil starts to
        grow (the gil screen counts it into the total live, ~40 frames), then wait until it
        holds still for `settle` frames. The screen stays up ("Gained ... / total"); `finish()`
        goes on to the field. The battle must give gil (battle 300: 20). T198."""
        m = self.m
        if kill:
            self.kill()
        start, gil = m.frames, m.u32(R.GIL)
        i = 0
        while m.u32(R.GIL) == gil:
            if m.frames - start > limit:
                raise Timeout(f"no gil counted in {limit} frames: no spoils screen, or a battle without gil "
                              f"({R.snapshot(m)})")
            m.run(4, "circle" if i % 8 == 7 else None)     # a short tap every 32 frames
            i += 1
        last, still = m.u32(R.GIL), 0
        while still < settle and m.frames - start <= limit:
            m.run(1)
            now = m.u32(R.GIL)
            still = still + 1 if now == last else 0
            last = now
        out = {"gil": [gil, last], "frames": m.frames - start}
        self._note("spoils", **out)
        return out

    def wait_end(self, limit: int = 12000) -> str:
        m = self.m
        start = m.frames
        i = 0
        ran = False      # the field's loop made a pass during the last run (FIELD_TICK moved)
        # T490: with fast loading FF7 has the next map in RAM while its spoils screen still waits
        # for a press (module, request and the map's data already read as the field's), so the
        # battle is over only once the field's loop runs. Gaea's Cliff resumes in module 6.
        while (self.in_battle() or m.u8(R.MODULE) not in (6, 7) or m.u8(R.REQUEST) != 0 or m.brightness() < 10
               or not ran):
            if m.frames - start > limit:
                raise Timeout(f"battle did not end in {limit} frames ({R.snapshot(m)})")
            if self.in_battle():
                if self._actors_valid():
                    self.actors()
                    party = [a for a in self.last.values() if a.k < 4]
                    defeated = party and all(a.dead or a.status >> 14 & 1 for a in party)
                else:
                    # On the game-over screen the actor table is gone and
                    # BTRLD has already reset. Circle here opens the title menu.
                    defeated = (m.u8(R.REQUEST) == 0 and m.u16(SONG) == REPLACES["game-over"]
                                and not R.field_loaded(m))
                if defeated:
                    self.release()
                    self.result = "lose"
                    self._note("end", result="lose")
                    return "lose"
            tick = m.u8(R.FIELD_TICK)
            m.run(10, "circle" if i % 3 == 0 else None)
            ran = m.u8(R.FIELD_TICK) != tick
            i += 1
        # BTRLD is valid when the field resumes. An enemy that left the fight
        # can still have HP in the last actor sample even after a victory.
        outcome = m.u16(BATTLE_RESULT)
        self.release()
        self.unkeep()
        m.run(30)
        if outcome == 0:
            self.result = "win"
        elif outcome & 1:
            self.result = "lose"
        elif outcome & 8:
            self.result = "escape"
        else:
            # Special scripted endings without a known result flag.
            enemies = [a for a in self.last.values() if a.k >= 4]
            self.result = "win" if enemies and all(a.dead or a.status >> 14 & 1 for a in enemies) else "escape"
        self._note("end", result=self.result, native_result=outcome, frames=m.frames - start)
        return self.result


# -- battle state and debug toggles without a Battle (the play server, the combat tester) ---------

def loaded(m) -> bool:
    """A battle is loaded: the field script area is overwritten (module 7 for an
    on-demand battle) and the first party actor looks valid."""
    if m.u8(R.MODULE) != 7 or m.u16(R.FIELD_ID) == 0 or R.field_loaded(m):
        return False
    hp, max_hp = struct.unpack("<II", m.read(actor_addr(0) + A_HP, 8))
    return 0 < max_hp <= MAX_HP and hp <= max_hp


def present(m) -> list[int]:
    """Actor numbers with a plausible max HP (party 0-2, enemies 4-9)."""
    out = []
    for k in PARTY_SLOTS + ENEMY_SLOTS:
        hp, max_hp = struct.unpack("<II", m.read(actor_addr(k) + A_HP, 8))
        if 0 < max_hp <= MAX_HP and hp <= max_hp:
            out.append(k)
    return out


def _action(m, raw: bytes) -> dict | None:
    prio, serial, actor, command = raw[0], raw[1], raw[2], raw[3]
    if prio == 0xFF or (command == 0 and actor == 0 and prio == 0):
        return None
    arg, targets = struct.unpack_from("<HH", raw, 4)
    out = {"actor": actor, "serial": serial, "priority": prio, "command": None if command == 0xFF else command,
           "targets": [k for k in range(10) if targets >> k & 1], "attack": None, "action": None}
    if command == ENEMY_ATTACK:
        out["index"] = arg
        out["attack"] = m.u16(SCENE_ATTACKS + 2 * arg) if arg < 32 else None
    elif command != 0xFF:
        out["action"] = arg
    return out


def current_action(m) -> dict | None:
    """The action executing, or the last one that started (CURRENT keeps it
    until the next starts): actor, command, attack (an enemy's scene attack
    id), action (a party command's item / spell id), targets, serial. A new
    serial or actor is a new action even when the attack repeats (ACTING
    does not change then)."""
    return _action(m, m.read(CURRENT, 8))


def action_queue(m) -> list[dict]:
    """Turns and actions waiting behind the one executing, in the order they
    will run. A party member's entry (added when the command is confirmed)
    holds the command, item/spell and targets; an enemy's (added when its
    ATB fills) holds only its turn (command None): its AI script runs when
    the turn reaches the front, so what it will do is not in RAM before it
    starts (T109)."""
    raw = m.read(QUEUE, 8 * QUEUE_SLOTS)
    out = [a for a in (_action(m, raw[8 * i:8 * i + 8]) for i in range(QUEUE_SLOTS)) if a is not None]
    return sorted(out, key=lambda a: (a["priority"], a["serial"]))


def state(m) -> dict | None:
    """What the combat tester's battle panel shows, read from RAM: every
    actor (HP, MP, conditions, ATB, level), the enemy attack executing now
    (ACTING), the action executing (`current`: actor, command, attack,
    targets) and the queue behind it (`queue`, `next`), the open menu, the
    last enemy line, the playing song and the battle id. None when no
    battle is loaded."""
    if not loaded(m):
        return None
    from .. import text
    actors = {}
    for k in present(m):
        a = m.read(actor_addr(k), ACTOR_SIZE)
        u = m.read(ui_addr(k), UI_SIZE)
        hp, max_hp = struct.unpack_from("<II", a, A_HP)
        mp, max_mp = struct.unpack_from("<HH", a, A_MP)
        status = struct.unpack_from("<I", a, A_STATUS)[0]
        actors[k] = {"hp": hp, "max_hp": max_hp, "mp": mp, "max_mp": max_mp, "level": a[A_LEVEL],
                     "status": status, "conditions": condition_names(status),
                     "atb": struct.unpack_from("<H", u, U_ATB)[0]}
    menu = m.u16(MENU)
    queue = action_queue(m)
    return {"battle": m.u16(BATTLE_ID), "acting": m.u16(ACTING) or None,
            "current": current_action(m), "queue": queue, "next": queue[0] if queue else None,
            "menu": None if menu == 0xFFFF else MENUS.get(menu, menu),
            "menu_actor": m.u8(MENU_ACTOR) if menu != 0xFFFF else None,
            "message": text.decode(m.read(MESSAGE, 64), stop_at_end=True).strip(),
            "song": m.u16(SONG), "actors": actors}


def hold_enemies(m) -> None:
    """Per-frame toggle: the enemies' ATB stays at 0, so they never act."""
    for k in ENEMY_SLOTS:
        if 0 < m.u32(actor_addr(k) + A_MAX_HP) <= MAX_HP:
            m.poke(ui_addr(k) + U_ATB, b"\0\0")


KEEP_ALIVE = 8        # keep_alive refills a party member below 1/8 of max HP


def keep_alive(m) -> list[int]:
    """Per-frame toggle ("party can't die"): a party member below 1/8 of max
    HP, or with the death condition, is refilled to max HP and the death bit
    cleared. Damage still shows (HP drops until the floor), so the combat log
    keeps its numbers; each refill is returned (actor numbers) for the log.
    A single hit larger than the whole HP bar can still land a death the
    game has already started; give the party high HP too."""
    out = []
    for k in PARTY_SLOTS:
        a = actor_addr(k)
        hp, max_hp = struct.unpack("<II", m.read(a + A_HP, 8))
        if not 0 < max_hp <= MAX_HP:
            continue
        status = m.u32(a + A_STATUS)
        if hp * KEEP_ALIVE < max_hp or status & 1:
            m.poke(a + A_HP, struct.pack("<I", max_hp))
            m.poke(a + A_STATUS, struct.pack("<I", status & ~1 & 0xFFFFFFFF))
            m.poke(ui_addr(k) + U_HP, struct.pack("<H", min(max_hp, 0xFFFF)))
            out.append(k)
    return out


FULL_ATB = 0xF000     # fill_atb sets an empty party ATB bar to this; the game tops it up to "ready"


def fill_atb(m) -> None:
    """Per-frame toggle ("full ATB"): living party members' ATB is raised to
    nearly full, so their turn comes at once after every action. Never
    touches a ready bar (0xFFFF), so wait_action still sees the reset."""
    for k in PARTY_SLOTS:
        a = actor_addr(k)
        if not 0 < m.u32(a + A_MAX_HP) <= MAX_HP or m.u32(a + A_STATUS) & 1:
            continue
        if m.u16(ui_addr(k) + U_ATB) < FULL_ATB:
            m.poke(ui_addr(k) + U_ATB, struct.pack("<H", FULL_ATB))


TOGGLES = {"freeze": hold_enemies, "immortal": keep_alive, "full_atb": fill_atb}

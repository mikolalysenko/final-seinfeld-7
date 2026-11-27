"""Set up the party through the savemap, so a test starts from a known state.

    from fs7.emu import savemap
    setup = savemap.Setup.parse({"party": ["jerry", "george"], "gil": 5000,
                                 "items": {"Remedy": 5},
                                 "jerry": {"level": 30, "materia": ["Shiva", "Fire"],
                                           "limit_level": 1, "limit_gauge": 255}}, names)
    report = savemap.apply(m, setup)   # pokes the savemap, then lets the game refresh

The game keeps a party cache (RAM 0x8009D84C + 0x440 per party slot: HP,
MP, stats with materia bonuses, the battle command list, the current Snap!
records) that the battle reads. It is rebuilt by the party refresh that
runs when the field menu opens, so `apply` pokes the savemap, opens the
field menu and closes it again, then reads the cache back and reports
what took effect (max HP after materia, the command list, Snap! ids). The
Snap! records are only re-copied when the party-changed flag is set
(ram.PARTY_CHANGED, what the field's party opcodes set), so `poke` sets it
too (T092). The
menu must be enabled on the current map (it is not during the opening in
MD1STIN; warp to MD1_1 first). docs/TESTING.md has the details.

Savemap layout (the PC save slot's; offsets checked in game where marked):
+0x54 nine 0x84-byte character records, +0x4F8 party (3 bytes, 0xFF empty,
checked), +0x4FC 320 inventory u16 (id | qty << 9, checked), +0x77C 200
materia u32 (id | AP << 8, 0xFFFFFFFF empty), +0xB7C gil (checked), +0xBA4
game moment (checked).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from . import ram as R
from .names import CHARACTERS, Names, inventory_id

PARTY = R.SAVEMAP + 0x4F8          # 3 x u8 character ids, 0xFF = empty slot
PHS = R.SAVEMAP + 0x10A6           # u16: bit n = character n is in the PHS (MMBUD sets it; T342/T347)
ITEMS = R.SAVEMAP + 0x4FC          # 320 x u16: id (9 bits) | quantity << 9; 0xFFFF empty
ITEM_SLOTS = 320
MATERIA = R.SAVEMAP + 0x77C        # 200 x u32: id | AP << 8; 0xFFFFFFFF empty
MATERIA_SLOTS = 200
EMPTY_ITEM = 0xFFFF
EMPTY_MATERIA = 0xFFFFFFFF

# character record (0x84 bytes, savemap +0x54 + 0x84 * id)
REC = {
    "id": (0x00, 1), "level": (0x01, 1), "str": (0x02, 1), "vit": (0x03, 1), "mag": (0x04, 1),
    "spr": (0x05, 1), "dex": (0x06, 1), "lck": (0x07, 1),
    "limit_level": (0x0E, 1), "limit_gauge": (0x0F, 1),
    "weapon": (0x1C, 1), "armor": (0x1D, 1), "accessory": (0x1E, 1), "flags": (0x1F, 1), "row": (0x20, 1),
    "learned": (0x22, 2), "kills": (0x24, 2),
    "hp": (0x2C, 2), "base_hp": (0x2E, 2), "mp": (0x30, 2), "base_mp": (0x32, 2),
    "max_hp": (0x38, 2), "max_mp": (0x3A, 2), "exp": (0x3C, 4),
}
NAME_AT = 0x10
WEAPON_MATERIA, ARMOR_MATERIA = 0x40, 0x60      # 8 x u32 each

# party cache (rebuilt by the field menu's party refresh; the battle reads it)
CACHE = 0x8009D84C
CACHE_SIZE = 0x440
CACHE_FIELDS = {"str": (0x02, 1), "vit": (0x03, 1), "mag": (0x04, 1), "spr": (0x05, 1), "dex": (0x06, 1),
                "lck": (0x07, 1), "atk": (0x08, 2), "hp": (0x10, 2), "max_hp": (0x12, 2), "mp": (0x14, 2), "max_mp": (0x16, 2),
                "limit_gauge": (0x1B, 1)}
CACHE_COMMANDS = 0x4C               # 16 x 6 bytes: command id (0xFF none), ...; column-major, 4 rows
CACHE_LIMITS = 0xAC                 # 3 x u8: limit id - 0x80 of the current level (0x7F none)
CACHE_MAGIC = 0x108                 # battle magic grid, 8 bytes per slot: attack id (0xFF none), MP, ...
CACHE_SUMMONS = 0x2C8               # 16 x 8 bytes, row n = summon n
MAGIC_SLOTS = 56
GROWTH = 0x80082268                 # KERNEL section 2, resident: 9 x 0x38 bytes, limit slot ids (12 x u8) at +0x0C
GROWTH_SIZE, GROWTH_SLOTS = 0x38, 0x0C
COMMAND_NAMES = {1: "attack", 2: "magic", 3: "summon", 4: "item", 5: "steal", 6: "sense", 7: "coin",
                 8: "throw", 9: "morph", 10: "deathblow", 11: "manipulate", 12: "mime", 13: "enemy-skill",
                 20: "limit"}

LIMIT_SLOTS = ["1-1", "1-2", "1-3", "2-1", "2-2", "2-3", "3-1", "3-2", "3-3", "4-1", "4-2", "4-3"]

# id: the record's character id byte, which picks the fighter (battle model, Snap! slots; T328)
CHAR_KEYS = set(REC) - {"flags"} | {"materia", "weapon_materia", "armor_materia", "learned", "name"}


def record(char: int) -> int:
    return R.CHAR_RECORDS + R.CHAR_SIZE * char


def _get(m, addr: int, size: int) -> int:
    return int.from_bytes(m.read(addr, size), "little")


def _put(m, addr: int, size: int, value: int) -> None:
    m.poke(addr, int(value).to_bytes(size, "little"))


@dataclass
class CharSetup:
    char: int
    values: dict[str, int] = field(default_factory=dict)     # REC field -> value
    weapon_materia: list[int] | None = None
    armor_materia: list[int] | None = None


@dataclass
class Setup:
    party: list[int] | None = None
    leader: int | None = None        # field leader from the next map load (fs7.emu.leader)
    gil: int | None = None
    moment: int | None = None
    phs: list[int] | None = None                        # who the PHS offers (the MMBUD mask), replaced
    items: list[tuple[int, int]] | None = None          # replaces the whole inventory, in this order
    materia_bag: list[int] | None = None                # replaces the materia inventory
    chars: dict[int, CharSetup] = field(default_factory=dict)
    refresh: bool = True
    source: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, data: dict, names: Names) -> "Setup":
        """From a scenario's [setup] table (see docs/TESTING.md)."""
        s = cls(source=dict(data))
        for k, v in data.items():
            if k == "party":
                s.party = [names.id("character", p) for p in v]
                if not 1 <= len(s.party) <= 3:
                    raise ValueError("setup.party: 1 to 3 members")
            elif k == "leader":
                s.leader = names.id("character", v)
            elif k == "gil":
                s.gil = int(v)
            elif k == "moment":
                s.moment = int(v)
            elif k == "phs":
                s.phs = [names.id("character", p) for p in v]
            elif k == "refresh":
                s.refresh = bool(v)
            elif k == "items":
                pairs = v.items() if isinstance(v, dict) else [(x, 1) if not isinstance(x, list) else x for x in v]
                s.items = [(inventory_id(names, n), int(q)) for n, q in pairs]
                if any(not 1 <= q <= 99 for _, q in s.items):
                    raise ValueError("setup.items: quantities 1-99")
            elif k == "materia_bag":
                s.materia_bag = [materia_word(names, n) for n in v]
            elif isinstance(v, dict):
                char = names.id("character", k)
                s.chars[char] = _char_setup(char, v, names)
            else:
                raise ValueError(f"setup: unknown key {k!r}")
        return s


def _char_setup(char: int, data: dict, names: Names) -> CharSetup:
    c = CharSetup(char)
    for k, v in data.items():
        if k not in CHAR_KEYS:
            raise ValueError(f"setup.{CHARACTERS[char]}: unknown key {k!r} (known: {', '.join(sorted(CHAR_KEYS))})")
        if k in ("materia", "weapon_materia", "armor_materia"):
            ids = [materia_word(names, n) for n in v]
            if len(ids) > 8:
                raise ValueError(f"setup.{CHARACTERS[char]}.{k}: at most 8 materia")
            if k == "armor_materia":
                c.armor_materia = ids
            else:
                c.weapon_materia = ids
        elif k == "weapon":
            c.values["weapon"] = names.id("weapon", v) - 128 if not isinstance(v, int) else v
        elif k == "armor":
            c.values["armor"] = names.id("armor", v) - 256 if not isinstance(v, int) else v
        elif k == "accessory":
            c.values["accessory"] = 0xFF if v in ("none", None) else (
                names.id("accessory", v) - 288 if not isinstance(v, int) else v)
        elif k == "learned":
            c.values["learned"] = sum(1 << LIMIT_SLOTS.index(x) for x in v)
        elif k == "limit_gauge":
            c.values[k] = 255 if v == "full" else int(v)
        elif k == "row":
            c.values[k] = {"front": 0xFF, "back": 0xFE}.get(v, v) if isinstance(v, str) else int(v)
        elif k == "hp":
            c.values.update(hp=int(v), base_hp=int(v), max_hp=int(v))
        elif k == "mp":
            c.values.update(mp=int(v), base_mp=int(v), max_mp=int(v))
        elif k == "name":
            raise ValueError("setup: renaming is not supported (the cast names come from the build)")
        else:
            c.values[k] = int(v)
    return c


MASTER_AP = 0xFFFFFF


def materia_word(names: Names, spec) -> int:
    """'Fire', 'Fire:master' or 'Fire:12000' (AP) -> the savemap u32."""
    if isinstance(spec, int):
        return spec
    name, _, ap = str(spec).partition(":")
    ap_value = MASTER_AP if ap.strip().lower() == "master" else int(ap or 0)
    return names.id("materia", name) | min(ap_value, MASTER_AP) << 8


def poke(m, s: Setup) -> None:
    """Write the setup into the savemap (no refresh)."""
    if s.party is not None:
        m.poke(PARTY, bytes(s.party + [0xFF] * (3 - len(s.party))))
        # New Game's records 6 and 7 hold Young Cloud (id 9) and Sephiroth (id 10) until the story
        # recruits Cait Sith and Vincent; a battle with either named in the party then never starts (T184)
        for c in s.party:
            if c in (6, 7) and _get(m, record(c), 1) != c:
                _put(m, record(c), 1, c)
    if s.leader is not None:
        from .leader import set_leader
        set_leader(m, s.leader, battle=s.party is None)
    if s.gil is not None:
        _put(m, R.GIL, 4, s.gil)
    if s.moment is not None:
        _put(m, R.GAME_MOMENT, 2, s.moment)
    if s.phs is not None:
        _put(m, PHS, 2, sum(1 << c for c in set(s.phs)))
    if s.items is not None:
        words = [i | q << 9 for i, q in s.items] + [EMPTY_ITEM] * (ITEM_SLOTS - len(s.items))
        m.poke(ITEMS, struct.pack(f"<{ITEM_SLOTS}H", *words))
    if s.materia_bag is not None:
        words = list(s.materia_bag) + [EMPTY_MATERIA] * (MATERIA_SLOTS - len(s.materia_bag))
        m.poke(MATERIA, struct.pack(f"<{MATERIA_SLOTS}I", *words))
    for char, c in s.chars.items():
        base = record(char)
        for k, v in c.values.items():
            off, size = REC[k]
            _put(m, base + off, size, v)
        for off, ids in ((WEAPON_MATERIA, c.weapon_materia), (ARMOR_MATERIA, c.armor_materia)):
            if ids is not None:
                words = list(ids) + [EMPTY_MATERIA] * (8 - len(ids))
                m.poke(base + off, struct.pack("<8I", *words))
    # what the field's party opcodes do after writing the party: without it the refresh keeps each slot's
    # old limit records, and a member holding another character's limit ids ends battle in "Data Error" (T092)
    m.poke(R.PARTY_CHANGED, b"\x01")


class RefreshError(RuntimeError):
    pass


def refresh(m, limit: int = 600) -> int:
    """Open the field menu and close it again: the game's party refresh
    rebuilds the cache from the savemap. Needs an idle field whose script
    allows the menu. Returns the frames it took (~120)."""
    from .menu import request
    if m.u8(R.MODULE) != 7 or m.u8(R.REQUEST) != 0:
        raise RefreshError(f"party refresh needs an idle field ({R.snapshot(m)})")
    start = m.frames
    why = request(m)
    if why:
        raise RefreshError(f"the field menu did not open on field {m.field_id()} ({why}; "
                           "warp to a map such as MD1_1 first)")
    m.run(20)
    m.run_until(lambda: m.u8(R.REQUEST) == 0, limit, buttons="cross", on=6, off=20, what="field menu closed")
    m.run(10)
    return m.frames - start


def read_char(m, char: int) -> dict:
    base = record(char)
    out = {k: _get(m, base + off, size) for k, (off, size) in REC.items() if k not in ("id",)}
    out["weapon_materia"] = [x for x in struct.unpack("<8I", m.read(base + WEAPON_MATERIA, 32))]
    out["armor_materia"] = [x for x in struct.unpack("<8I", m.read(base + ARMOR_MATERIA, 32))]
    out["learned"] = [s for i, s in enumerate(LIMIT_SLOTS) if out["learned"] >> i & 1]
    return out


def read_cache(m, slot: int) -> dict:
    base = CACHE + CACHE_SIZE * slot
    out = {k: _get(m, base + off, size) for k, (off, size) in CACHE_FIELDS.items()}
    cmds = m.read(base + CACHE_COMMANDS, 16 * 6)
    out["commands"] = [COMMAND_NAMES.get(cmds[6 * i], cmds[6 * i]) if cmds[6 * i] != 0xFF else None
                       for i in range(16)]
    out["limit_ids"] = [0x80 + b for b in m.read(base + CACHE_LIMITS, 3) if b != 0x7F]
    magic = m.read(base + CACHE_MAGIC, 8 * MAGIC_SLOTS)
    out["magic"] = {magic[8 * i]: i for i in range(MAGIC_SLOTS) if magic[8 * i] != 0xFF}
    summons = m.read(base + CACHE_SUMMONS, 8 * 16)
    out["summons"] = [i for i in range(16) if summons[8 * i] != 0xFF]
    return out


def party(m) -> list[int]:
    return [b for b in m.read(PARTY, 3) if b != 0xFF]


def items(m) -> list[tuple[int, int]]:
    """(item id, quantity) per inventory slot, in order; (None, 0) for empties."""
    words = struct.unpack(f"<{ITEM_SLOTS}H", m.read(ITEMS, 2 * ITEM_SLOTS))
    return [(None, 0) if w == EMPTY_ITEM else (w & 0x1FF, w >> 9) for w in words]


def item_slot(m, item: int) -> int | None:
    for i, (ident, q) in enumerate(items(m)):
        if ident == item and q:
            return i
    return None


def read(m) -> dict:
    """The savemap and party cache, for reports and assertions."""
    p = party(m)
    return {"party": p, "gil": m.u32(R.GIL), "moment": m.u16(R.GAME_MOMENT),
            "items": [(i, q) for i, q in items(m) if i is not None],
            "chars": {c: read_char(m, c) for c in p},
            "cache": {slot: read_cache(m, slot) for slot in range(len(p))}}


def apply(m, s: Setup) -> dict:
    """Poke the setup, let the game refresh the party, and report what took
    effect. Raises if something didn't (a party member or command missing)."""
    poke(m, s)
    frames = refresh(m) if s.refresh else 0
    state = read(m)
    problems = []
    if s.party is not None and state["party"] != s.party:
        problems.append(f"party {state['party']} != {s.party}")
    for slot, char in enumerate(state["party"]):
        cache = state["cache"].get(slot, {})
        c = s.chars.get(char)
        if s.refresh and cache.get("max_hp") != state["chars"][char]["max_hp"]:
            problems.append(f"party cache slot {slot}: max HP {cache.get('max_hp')} is not "
                            f"{CHARACTERS[char]}'s {state['chars'][char]['max_hp']} (refresh did not run?)")
        if s.refresh and char < 9:     # a limit id outside the member's slots is "Data Error" in battle (T092)
            own = set(m.read(GROWTH + GROWTH_SIZE * char + GROWTH_SLOTS, 12))
            foreign = [hex(i) for i in cache.get("limit_ids", []) if i not in own]
            if foreign:
                problems.append(f"party cache slot {slot}: Snap! ids {foreign} are not {CHARACTERS[char]}'s "
                                f"(limit records not re-copied?)")
        if c is None or not s.refresh:
            continue
        if c.weapon_materia or c.armor_materia:
            from ..summons import MATERIA_BASE
            if any(MATERIA_BASE <= x & 0xFF < MATERIA_BASE + 16 for x in (c.weapon_materia or []) + (c.armor_materia or [])) \
                    and "summon" not in cache["commands"]:
                problems.append(f"{CHARACTERS[char]}: summon materia set but no Cameo command after the refresh")
    state["refresh_frames"] = frames
    if problems:
        raise RefreshError("setup did not take effect: " + "; ".join(problems))
    return state

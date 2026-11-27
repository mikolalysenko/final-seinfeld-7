"""Limit breaks (Snap!s): where FF7 keeps them, and mod/limits/<who>.toml.

docs/LIMITS.md is the full map with how each piece was verified. In short:

* attack records for ids 0x80-0xFF: MENU/LIMTMENU.MNU at 0x1324, 28 bytes
  each (attack.py). 0x80-0xC8 are used; 0xC9-0xFE are all 0xFF, free for
  new Snap!s. The game copies a party member's records for the current
  limit level from here into the battle cache (RAM 0x8009D84C + 0x440 * slot,
  +0xB4) whenever it refreshes the party; the battle uses only that copy.
* names and help: KERNEL text sections 18 and 10, index = attack id.
* which Snap! sits in which slot, kills/uses to learn, gauge divisors:
  KERNEL section 2 (battle and growth data), 0x38 bytes per character.
  The battle refuses ("Data Error") a limit id that isn't in the
  character's 12 slots there.
* new-game limit level, gauge and learned slots: KERNEL section 3.
* effect id (record +0x0D) -> effect program: BATTLE.X's limit table
  (`effect_files`), MAGIC/*.BIN.

A patch file per character, named for the FF7 party key or the cast name
(cloud.toml or jerry.toml):

    [slots]                    # slot "level-n" -> limit id, FF7 name or "none"
    "1-3" = 0xC9

    [growth]
    uses_for_1_3 = 12          # level-1 Snap!s used before 1-3 is learned
    gauge_divisors = [140, 324, 435, 506]

    [start]                    # new-game state
    learned = ["1-1"]

    [limit.0xC9]               # a record: an existing id or a free one
    name = "What's the Deal?"  # battle name ({SQUARE}" prefix added)
    help = "Asks one opponent what the deal is"
    like = "Braver"            # start from this record (new ids need it)
    effect_of = "Big Shot"     # remix: that limit's effect and cameras
    power = 16
    status = ["confusion"]
    status_chance = 63
"""

from __future__ import annotations

import re
import struct
import tomllib
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from . import attack, text, textfile

LIMIT_FILE = "MENU/LIMTMENU.MNU"
TABLE = 0x1324                  # 128 records, attack ids 0x80-0xFF
FIRST = 0x80
COUNT = 128
LAST_USED = 0xC8                # 0xC9-0xFE are all 0xFF in the original table
NONE = 0xFF                     # an empty slot in the growth data (index 0x7F)

GROWTH = 2                      # KERNEL section: battle and growth data
GROWTH_RECORD = 0x38
SLOTS_AT = 0x0C                 # 12 x u8 limit ids
KILLS_AT = 0x18                 # 2 x u16: kills for limit level 2, 3
USES_AT = 0x1C                  # 6 x u16: uses for 1-2, 1-3, 2-2, 2-3, 3-2, 3-3
DIVISORS_AT = 0x28              # 4 x u32: gauge divisor per limit level
INIT = 3                        # KERNEL section: new-game save data
INIT_RECORD = 0x84
LEVEL_AT, GAUGE_AT, LEARNED_AT = 0x0E, 0x0F, 0x22
NAMES_SECTION, HELP_SECTION = 18, 10
PREFIX = '{SQUARE}"'            # F8 02: every limit name/help starts with it
NAME_MAX, HELP_MAX = 20, 60     # characters after the prefix (originals: 19, 57)

# RAM (NTSC-U), docs/LIMITS.md
RAM_LIMIT_OVERLAY = 0x801D0000  # LIMTMENU.MNU while the party refresh runs
RAM_GROWTH = 0x80082268         # KERNEL section 2, resident
RAM_PARTY = 0x8009D84C          # battle cache, 3 x 0x440 bytes
RAM_PARTY_SIZE = 0x440
RAM_LIMIT_IDS = 0xAC            # 3 x u8: limit id - 0x80 of the current level (0x7F = none)
RAM_LIMIT_RECORDS = 0xB4        # 3 x 28-byte records

# BATTLE/BATTLE.X (gzip after an 8-byte header, loaded at 0x800A0000)
BATTLE_EFFECT_FILES = 0x4EBB8   # (u32 LBA, u32 allocated size) per MAGIC/ effect file
BATTLE_LIMIT_EFFECTS = 0x4F838  # 0x50 x s16: limit effect id -> index into that table
LIMIT_EFFECTS = 0x50

SLOTS = ["1-1", "1-2", "1-3", "2-1", "2-2", "2-3", "3-1", "3-2", "3-3", "4-1", "4-2", "4-3"]
USE_SLOTS = ["1-2", "1-3", "2-2", "2-3", "3-2", "3-3"]
CHARACTERS = ["cloud", "barret", "tifa", "aeris", "red_xiii", "yuffie", "cait_sith", "vincent", "cid"]
NO_START = {"cait_sith": "Young Cloud", "vincent": "Sephiroth"}   # new-game record holds someone else

# FF7's names for the limits a character can learn (0x80-0xB7); the records
# after them (0xB8-0xC8) are Slots outcomes and Vincent's beast attacks.
FF7_NAMES = [
    "Braver", "Cross-slash", "Blade Beam", "Climhazzard", "Meteorain", "Finishing Touch", "Omnislash",
    "Big Shot", "Grenade Bomb", "Mindblow", "Hammerblow", "Satellite Beam", "Ungarmax", "Catastrophe",
    "Healing Wind", "Seal Evil", "Breath of the Earth", "Fury Brand", "Planet Protector", "Pulse of Life",
    "Great Gospel", "Beat Rush", "Somersault", "Waterkick", "Meteodrive", "Dolphin Blow", "Meteor Strike",
    "Final Heaven", "Boost Jump", "Dragon", "Hyper Jump", "Dynamite", "Dragon Dive", "Big Brawl", "Highwind",
    "Sled Fang", "Howling Moon", "Blood Fang", "Stardust Ray", "Lunatic High", "Earth Rave", "Cosmo Memory",
    "Dice", "Toy Box", "Slots", "Galian Beast", "Death Gigas", "Hellmasker", "Chaos", "Greased Lightning",
    "Clear Tranquil", "Landscaper", "Bloodfest", "Gauntlet", "Doom of the Living", "All Creation",
]
BY_NAME = {n.lower(): FIRST + i for i, n in enumerate(FF7_NAMES)}
OWNER = {}                      # original limit id -> FF7 party key
for _key, _ids in (("cloud", range(0x80, 0x87)), ("barret", range(0x87, 0x8E)), ("aeris", range(0x8E, 0x95)),
                   ("tifa", range(0x95, 0x9C)), ("cid", range(0x9C, 0xA3)), ("red_xiii", range(0xA3, 0xAA)),
                   ("cait_sith", range(0xAA, 0xAD)), ("vincent", range(0xAD, 0xB1)), ("yuffie", range(0xB1, 0xB8))):
    OWNER.update({i: _key for i in _ids})

# Remixes seen to break in the emulator when another character uses them
# (docs/LIMITS.md "Remix results"). Keyed by the source limit id.
BROKEN_REMIX = {i: "Elaine's slot-reel limits freeze the battle on anyone else" for i in range(0x95, 0x9C)}
BROKEN_REMIX.update({i: "Lil Jerry's Sled Fang/Blood Fang effect hangs on another model (black screen)"
                     for i in (0xA3, 0xA5)})
BROKEN_REMIX.update({i: "Peterman's Dice/Slots and Uncle Leo's transformations are special-cased in the "
                        "battle code, not effect programs" for i in range(0xAA, 0xB1)})

PRESENTATION = ["impact_effect", "hurt_action", "impact_sound", "camera_single", "camera_multi", "effect"]
EXTRA_KEYS = {"name", "help", "like", "effect_of", "hits"}
GROWTH_KEYS = {"kills_for_level_2": (KILLS_AT, 2), "kills_for_level_3": (KILLS_AT + 2, 2),
               **{f"uses_for_{s.replace('-', '_')}": (USES_AT + 2 * i, 2) for i, s in enumerate(USE_SLOTS)}}
START_KEYS = {"level", "gauge", "learned"}


# -- reading the disc ---------------------------------------------------------

def records(blob: bytes) -> dict[int, bytes]:
    """Limit table of LIMTMENU.MNU: {attack id: 28-byte record}."""
    return {FIRST + i: bytes(blob[TABLE + attack.RECORD * i:TABLE + attack.RECORD * (i + 1)])
            for i in range(COUNT)}


def empty(record: bytes) -> bool:
    return record == b"\xff" * attack.RECORD


def slots_of(growth: bytes, who: int) -> list[int]:
    o = GROWTH_RECORD * who + SLOTS_AT
    return list(growth[o:o + len(SLOTS)])


def growth_of(growth: bytes, who: int) -> dict:
    o = GROWTH_RECORD * who
    out = {k: int.from_bytes(growth[o + off:o + off + n], "little") for k, (off, n) in GROWTH_KEYS.items()}
    out["gauge_divisors"] = list(struct.unpack_from("<4I", growth, o + DIVISORS_AT))
    return out


def start_of(init: bytes, who: int) -> dict:
    o = INIT_RECORD * who
    mask = int.from_bytes(init[o + LEARNED_AT:o + LEARNED_AT + 2], "little")
    return {"level": init[o + LEVEL_AT], "gauge": init[o + GAUGE_AT],
            "learned": [s for i, s in enumerate(SLOTS) if mask >> i & 1]}


def effect_files(battle_x: bytes, disc) -> list[str]:
    """Limit effect id -> the MAGIC/ file its effect program loads from, read
    from BATTLE.X (raw from the disc: 8-byte header, then gzip)."""
    raw = zlib.decompressobj(31).decompress(battle_x[8:]) if battle_x[8:10] == b"\x1f\x8b" else battle_x
    by_lba = {e.lba: e.path for e in disc.iso.entries()}
    out = []
    for i in range(LIMIT_EFFECTS):
        idx = struct.unpack_from("<h", raw, BATTLE_LIMIT_EFFECTS + 2 * i)[0]
        lba = struct.unpack_from("<I", raw, BATTLE_EFFECT_FILES + 8 * idx)[0]
        out.append(by_lba.get(lba, f"? (LBA {lba})"))
    return out


@dataclass
class Base:
    """The tables a patch applies to (from the base disc, or a build in progress)."""
    table: dict[int, bytes]
    growth: bytes
    init: bytes

    @classmethod
    def from_disc(cls, disc, kernel=None) -> Base:
        from .kernel import Kernel
        k = kernel or Kernel(disc.read("INIT/KERNEL.BIN"))
        return cls(records(disc.read(LIMIT_FILE)), k.sections[GROWTH].raw, k.sections[INIT].raw)


# -- patches ------------------------------------------------------------------

@dataclass
class CharacterPatch:
    key: str                    # FF7 party key
    who: int                    # index in KERNEL sections 2 and 3
    source: str                 # file name, for messages
    slots: dict[int, int] = field(default_factory=dict)        # slot index -> limit id (NONE = empty)
    growth: dict[str, object] = field(default_factory=dict)
    start: dict[str, object] = field(default_factory=dict)


@dataclass
class Patch:
    characters: dict[str, CharacterPatch] = field(default_factory=dict)
    limits: dict[int, dict] = field(default_factory=dict)      # attack id -> fields as written
    sources: dict[int, str] = field(default_factory=dict)      # attack id -> file name
    problems: list[str] = field(default_factory=list)          # found while reading

    def __bool__(self) -> bool:
        return bool(self.characters or self.limits)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def character_files(cast: dict | None) -> dict[str, str]:
    """File stem -> FF7 party key: `cloud` and the cast name (`jerry`)."""
    out = {k: k for k in CHARACTERS}
    for key, name in ((cast or {}).get("party") or {}).items():
        if key in CHARACTERS and isinstance(name, str):
            out.setdefault(_slug(name), key)
    return out


def ref(value, what: str) -> int:
    """A limit reference: an id (int or "0x…" string), an FF7 limit name, or "none"."""
    if isinstance(value, bool):
        raise ValueError(f"{what}: {value!r} is not a limit")
    if isinstance(value, int):
        n = value
    elif isinstance(value, str) and value.lower() == "none":
        return NONE
    elif isinstance(value, str) and value.lower() in BY_NAME:
        return BY_NAME[value.lower()]
    elif isinstance(value, str) and re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", value):
        n = int(value, 0)
    else:
        raise ValueError(f"{what}: {value!r} is not a limit id (0x80-0xFE) or FF7 limit name")
    if not FIRST <= n < NONE:
        raise ValueError(f"{what}: {n:#x} is outside the limit ids 0x80-0xFE")
    return n


def load(mod: Path, cast: dict | None = None) -> Patch:
    """Read mod/limits/*.toml. Problems that need no disc are collected in
    `patch.problems`; `validate` adds the rest."""
    patch = Patch()
    folder = mod / "limits"
    stems = character_files(cast)
    for path in sorted(folder.glob("*.toml")) if folder.exists() else []:
        if path.name.startswith("."):          # macOS's ._ companions on a network share are not ours
            continue
        where = f"mod/limits/{path.name}"
        key = stems.get(path.stem.lower())
        if key is None:
            patch.problems.append(f"{where}: no party member called {path.stem!r} "
                                  f"(use {', '.join(sorted(stems))})")
            continue
        if key in patch.characters:
            patch.problems.append(f"{where}: {key} already has {patch.characters[key].source}")
            continue
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            patch.problems.append(f"{where}: {e}")
            continue
        cp = CharacterPatch(key, CHARACTERS.index(key), path.name)
        patch.characters[key] = cp
        for table in set(data) - {"slots", "growth", "start", "limit", "snap"}:     # [snap]: snaps.py
            patch.problems.append(f"{where}: unknown table [{table}] (use slots, growth, start, limit, snap)")
        for name, value in (data.get("slots") or {}).items():
            if name not in SLOTS:
                patch.problems.append(f"{where} [slots]: unknown slot {name!r} (use {', '.join(SLOTS)})")
                continue
            try:
                cp.slots[SLOTS.index(name)] = ref(value, f"{where} [slots] {name}")
            except ValueError as e:
                patch.problems.append(str(e))
        cp.growth = dict(data.get("growth") or {})
        cp.start = dict(data.get("start") or {})
        for key_, fields in (data.get("limit") or {}).items():
            try:
                lid = ref(key_ if not key_.isdigit() else int(key_), f"{where} [limit.{key_}]")
            except ValueError as e:
                patch.problems.append(str(e))
                continue
            if lid in patch.limits:
                patch.problems.append(f"{where}: limit {lid:#04x} is also defined in {patch.sources[lid]}")
                continue
            if not isinstance(fields, dict):
                patch.problems.append(f"{where}: limit.{key_} must be a table")
                continue
            patch.limits[lid] = dict(fields)
            patch.sources[lid] = path.name
    return patch


def _text_problems(where: str, s, limit: int) -> list[str]:
    if not isinstance(s, str):
        return [f"{where}: must be a string"]
    body = s.removeprefix(PREFIX)
    try:
        raw = text.encode(body, terminate=False)
    except text.EncodeError as e:
        return [f"{where}: {e}"]
    return [f"{where}: {body!r} is {len(raw)} characters, at most {limit}"] if len(raw) > limit else []


def _record_problems(where: str, fields: dict, base: Base | None) -> list[str]:
    out = attack.problems(where, {k: v for k, v in fields.items() if k not in EXTRA_KEYS})
    for k in ("like", "effect_of"):
        if k in fields:
            try:
                src = ref(fields[k], f"{where} {k}")
            except ValueError as e:
                out.append(str(e))
                continue
            if base is not None and empty(base.table[src]):
                out.append(f"{where} {k}: {src:#04x} is an empty record")
    if "hits" in fields:
        h = fields["hits"]
        if isinstance(h, bool) or not isinstance(h, int) or not 1 <= h <= 255:
            out.append(f"{where}: hits = {h!r} must be 1-255")
        if "additional_effect" in fields or "additional_modifier" in fields:
            out.append(f"{where}: hits sets additional_effect/additional_modifier; give one or the other")
    if "name" in fields:
        out += _text_problems(f"{where} name", fields["name"], NAME_MAX)
    if "help" in fields:
        out += _text_problems(f"{where} help", fields["help"], HELP_MAX)
    if "status" in fields and "status_chance" not in fields and fields["status"] not in ([], 0xFFFFFFFF):
        out.append(f"{where}: status needs status_chance (63 = always, 0x40 + n cures, 0xFF = no change)")
    return out


def _uses_order(where: str, growth: dict) -> list[str]:
    out = []
    for lv in "123":
        two, three = growth.get(f"uses_for_{lv}_2"), growth.get(f"uses_for_{lv}_3")
        if isinstance(two, int) and isinstance(three, int) and three < two:
            out.append(f"{where} [growth]: uses_for_{lv}_3 = {three} < uses_for_{lv}_2 = {two}: {lv}-3 would be "
                       f"learned first and the battle menu would show {lv}-2 in its place")
    return out


def final_slots(patch: Patch, base: Base) -> dict[str, list[int]]:
    out = {}
    for who, key in enumerate(CHARACTERS):
        slots = slots_of(base.growth, who)
        cp = patch.characters.get(key)
        for i, lid in (cp.slots.items() if cp else ()):
            slots[i] = lid
        out[key] = slots
    return out


def validate(patch: Patch, base: Base | None = None, mod: Path | None = None) -> tuple[list[str], list[str]]:
    """(problems, warnings). Without `base` (no disc) only what the files
    themselves say is checked."""
    problems = list(patch.problems)
    warnings: list[str] = []
    for lid, fields in sorted(patch.limits.items()):
        where = f"mod/limits/{patch.sources[lid]} [limit.{lid:#04x}]"
        problems += _record_problems(where, fields, base)
        unused = lid > LAST_USED if base is None else empty(base.table[lid])
        if unused and "like" not in fields:
            problems.append(f"{where}: {lid:#04x} is a free record; set like = <limit> to start from one")
        if unused and "name" not in fields:
            problems.append(f"{where}: a new Snap! needs a name")
        if "effect_of" in fields:
            try:
                src = ref(fields["effect_of"], where)
            except ValueError:
                src = None
            users = {k for k, cp in patch.characters.items() if lid in cp.slots.values()}
            if base is not None:
                users |= {k for k, s in final_slots(patch, base).items() if lid in s}
            if src in BROKEN_REMIX and any(OWNER.get(src) != k for k in users):
                problems.append(f"{where}: effect_of {src:#04x}: {BROKEN_REMIX[src]}")
    for key, cp in patch.characters.items():
        where = f"mod/limits/{cp.source}"
        for k, v in cp.growth.items():
            if k == "gauge_divisors":
                if (not isinstance(v, list) or len(v) != 4
                        or not all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x < 1 << 32 for x in v)):
                    problems.append(f"{where} [growth]: gauge_divisors must be 4 numbers 1-4294967295 "
                                    f"(limit levels 1-4; bigger fills slower)")
            elif k not in GROWTH_KEYS:
                problems.append(f"{where} [growth]: unknown key {k!r} "
                                f"(known: {', '.join(GROWTH_KEYS)}, gauge_divisors)")
            elif isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 0xFFFF:
                problems.append(f"{where} [growth]: {k} = {v!r} must be 0-65535 (65535 = never)")
        if cp.start and key in NO_START:
            problems.append(f"{where} [start]: {key}'s new-game record is {NO_START[key]}'s; "
                            "it is set up when they join, so there is nothing to patch")
        for k, v in cp.start.items():
            if k not in START_KEYS:
                problems.append(f"{where} [start]: unknown key {k!r} (known: {', '.join(sorted(START_KEYS))})")
            elif k == "level" and (isinstance(v, bool) or v not in (1, 2, 3, 4)):
                problems.append(f"{where} [start]: level = {v!r} must be 1-4")
            elif k == "gauge" and (isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 255):
                problems.append(f"{where} [start]: gauge = {v!r} must be 0-255 (255 = full)")
            elif k == "learned" and (not isinstance(v, list) or not all(s in SLOTS for s in v)):
                problems.append(f"{where} [start]: learned must list slots ({', '.join(SLOTS)})")
        learned = cp.start.get("learned")
        if isinstance(learned, list) and all(s in SLOTS for s in learned):
            for lv in "1234":
                have = [s[2] for s in SLOTS if s[0] == lv and s in learned]
                if have != ["1", "2", "3"][:len(have)]:
                    problems.append(f"{where} [start]: learned {', '.join(lv + '-' + n for n in have)}: the battle "
                                    f"menu lists a level's learned Snap!s from its first slot, so learn "
                                    f"{lv}-1, {lv}-2, {lv}-3 in that order")
        if base is None:
            problems += _uses_order(where, cp.growth)
    if base is not None:
        slots = final_slots(patch, base)
        placed = {lid for s in slots.values() for lid in s}
        for key, cp in patch.characters.items():
            where = f"mod/limits/{cp.source}"
            g = {**growth_of(base.growth, cp.who), **cp.growth}
            problems += _uses_order(where, g)
            for i, lid in cp.slots.items():
                if lid != NONE and lid not in patch.limits and empty(base.table[lid]):
                    problems.append(f"{where} [slots] {SLOTS[i]}: {lid:#04x} has no record; "
                                    f"define [limit.{lid:#04x}]")
            for lv in range(4):
                row = slots[key][3 * lv:3 * lv + 3]
                if any(lid != NONE for lid in row[row.index(NONE):]) if NONE in row else False:
                    problems.append(f"{where} [slots]: level {lv + 1} has a gap; fill {lv + 1}-1, {lv + 1}-2, "
                                    f"{lv + 1}-3 in order (the battle menu lists them from the first)")
            for lv, n in ((1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3)):
                lid = slots[key][3 * (lv - 1) + n - 1]
                if (lid != NONE and g.get(f"uses_for_{lv}_{n}") == 0xFFFF
                        and f"{lv}-{n}" not in start_of(base.init, cp.who)["learned"]
                        and f"{lv}-{n}" not in (cp.start.get("learned") or [])):
                    warnings.append(f"{where}: {lv}-{n} ({lid:#04x}) is never learned: set "
                                    f"[growth] uses_for_{lv}_{n} or [start] learned")
            learned = cp.start.get("learned")
            if isinstance(learned, list):
                for s in learned:
                    if s in SLOTS and slots[key][SLOTS.index(s)] == NONE:
                        problems.append(f"{where} [start]: learned slot {s} is empty")
        for lid in sorted(set(patch.limits) - placed):
            warnings.append(f"mod/limits/{patch.sources[lid]} [limit.{lid:#04x}]: no character has it "
                            "in [slots], so nobody can use it")
    if mod is not None:
        problems += text_conflicts(patch, mod)
    return problems, warnings


# -- applying -----------------------------------------------------------------

def build_record(lid: int, fields: dict, table: dict[int, bytes]) -> bytes:
    """The 28 bytes for limit `lid`: its own record (or `like`'s), then
    `effect_of`'s presentation fields, then `hits`, then explicit fields."""
    src = ref(fields["like"], "like") if "like" in fields else lid
    rec = bytearray(table[src])
    if "effect_of" in fields:
        show = table[ref(fields["effect_of"], "effect_of")]
        for k in PRESENTATION:
            attack.put(rec, k, attack.get(show, k))
    if "hits" in fields:
        attack.put(rec, "additional_effect", 0)
        attack.put(rec, "additional_modifier", fields["hits"])
    for k, v in fields.items():
        if k not in EXTRA_KEYS:
            attack.put(rec, k, attack.value_of(k, v))
    return bytes(rec)


def apply_table(blob: bytes, patch: Patch) -> bytes:
    """LIMTMENU.MNU with the patch's records written into its limit table."""
    table = records(blob)
    out = bytearray(blob)
    for lid, fields in patch.limits.items():
        o = TABLE + attack.RECORD * (lid - FIRST)
        out[o:o + attack.RECORD] = build_record(lid, fields, table)
    return bytes(out)


def apply_growth(raw: bytes, patch: Patch) -> bytes:
    out = bytearray(raw)
    for cp in patch.characters.values():
        o = GROWTH_RECORD * cp.who
        for i, lid in cp.slots.items():
            out[o + SLOTS_AT + i] = lid
        for k, v in cp.growth.items():
            if k == "gauge_divisors":
                struct.pack_into("<4I", out, o + DIVISORS_AT, *v)
            else:
                off, n = GROWTH_KEYS[k]
                out[o + off:o + off + n] = v.to_bytes(n, "little")
    return bytes(out)


def apply_init(raw: bytes, patch: Patch) -> bytes:
    out = bytearray(raw)
    for cp in patch.characters.values():
        o = INIT_RECORD * cp.who
        if "level" in cp.start:
            out[o + LEVEL_AT] = cp.start["level"]
        if "gauge" in cp.start:
            out[o + GAUGE_AT] = cp.start["gauge"]
        if "learned" in cp.start:
            mask = sum(1 << SLOTS.index(s) for s in cp.start["learned"])
            out[o + LEARNED_AT:o + LEARNED_AT + 2] = mask.to_bytes(2, "little")
    return bytes(out)


def text_overrides(patch: Patch) -> dict[int, dict[int, str]]:
    """{KERNEL section: {attack id: text}} for the names and help in the patch."""
    out: dict[int, dict[int, str]] = {NAMES_SECTION: {}, HELP_SECTION: {}}
    for lid, fields in patch.limits.items():
        for key, sec in (("name", NAMES_SECTION), ("help", HELP_SECTION)):
            if isinstance(fields.get(key), str):
                s = fields[key]
                out[sec][lid] = s if s.startswith(PREFIX) else PREFIX + s
    return {sec: items for sec, items in out.items() if items}


def text_conflicts(patch: Patch, mod: Path) -> list[str]:
    """A name or help set both here and in mod/text/kernel/NN-*.txt."""
    out = []
    for sec, items in text_overrides(patch).items():
        for path in sorted((mod / "text" / "kernel").glob(f"{sec:02d}-*.txt")):
            try:
                blocks = textfile.load(path)
            except ValueError:
                continue
            for lid in sorted(set(items) & set(blocks)):
                what = "name" if sec == NAMES_SECTION else "help"
                out.append(f"mod/limits/{patch.sources[lid]} [limit.{lid:#04x}] {what}: also set by "
                           f"mod/text/kernel/{path.name} ## {lid}; keep one")
    return out


# -- listing --------------------------------------------------------------------

def dump(base: Base, names: list[str], helps: list[str], effects: list[str] | None = None,
         mod_names: list[str] | None = None) -> str:
    """Reference TOML of every character's slots and every used record."""
    def nm(lid):
        return (mod_names or names)[lid].replace(PREFIX, "") if lid != NONE else "-"
    out = ["# Limit breaks (Snap!s), generated by `fs7 limits`; reference only.",
           "# Copy what you change into mod/limits/<character>.toml (docs/LIMITS.md).", ""]
    for who, key in enumerate(CHARACTERS):
        slots = slots_of(base.growth, who)
        g = growth_of(base.growth, who)
        out.append(f"# --- {key} ---")
        out.append("[slots]  # " + ", ".join(f"{s} {nm(lid)}" for s, lid in zip(SLOTS, slots) if lid != NONE))
        out += [f'"{s}" = {lid:#04x}' for s, lid in zip(SLOTS, slots) if lid != NONE]
        out.append("[growth]")
        out += [f"{k} = {v}" for k, v in g.items()]
        if key not in NO_START:
            st = start_of(base.init, who)
            out.append("[start]")
            out += [f"level = {st['level']}", f"gauge = {st['gauge']}",
                    "learned = [" + ", ".join(f'"{s}"' for s in st["learned"]) + "]"]
        out.append("")
    for lid, rec in sorted(base.table.items()):
        if empty(rec):
            continue
        f = attack.decode(rec)
        eff = f" -> {effects[f['effect']]}" if effects and f["effect"] < len(effects) else ""
        out.append(f"[limit.{lid:#04x}]  # {names[lid].replace(PREFIX, '')}{eff}"
                   + (f"  (mod: {nm(lid)})" if mod_names and nm(lid) != names[lid].replace(PREFIX, '') else ""))
        if helps[lid]:
            out.append(f"# {helps[lid].replace(PREFIX, '')}")
        for k, v in f.items():
            names_ = attack.mask_names(k, v) if k in attack.MASKS else None
            out.append(f"{k} = {v:#x}" + (f"  # {', '.join(names_)}" if names_ else ""))
        out.append("")
    return "\n".join(out)


# -- trying a Snap! in the emulator --------------------------------------------

RAM_LIMIT_CURSOR = 0x800F9119   # u8: row of the battle limit menu (BATTLE.X data)
RAM_ACTORS = 0x800F83E0         # battle actors, 0x68 bytes: 0-2 party, 4-9 enemies
ACTOR_SIZE = 0x68
ACTOR_STATUS, ACTOR_HP, ACTOR_MAX_HP = 0x00, 0x2C, 0x30   # u32 each
FIRST_BATTLE = 300              # battle id (scene 75 x 4 + 0): two MPs, 30 HP each
LIMIT_WINDOW = (150, 186)       # a pixel inside the battle limit window (magenta when open)


def _magenta(m) -> bool:
    """The battle limit window (magenta) is up: most of a grid over its first
    row is magenta (names are drawn over it, so no single pixel will do)."""
    f = m.frame
    if f is None:
        return False
    x0, y0 = LIMIT_WINDOW
    patch = f[y0 - 4:y0 + 8:3, x0 - 60:x0 + 60:6, :3].astype(int)
    magenta = (patch[..., 0] > 90) & (patch[..., 2] > 60) & (patch[..., 1] < 60)
    return magenta.mean() > 0.5


def actors(m) -> dict[int, dict]:
    """HP and conditions (FF7 status names) of every battle actor present."""
    out = {}
    for k in (0, 1, 2, 4, 5, 6, 7, 8, 9):
        a = RAM_ACTORS + ACTOR_SIZE * k
        if m.u32(a + ACTOR_MAX_HP):
            status = m.u32(a + ACTOR_STATUS)
            out[k] = {"hp": m.u32(a + ACTOR_HP), "status": [n for i, n in enumerate(attack.STATUSES)
                                                             if status >> i & 1]}
    return out


def try_snap(image: Path, slot: str, out: Path, battle: int = FIRST_BATTLE, frames: int = 900,
             log=print, machine=None) -> dict:
    """Headless: New Game on `image`, give Jerry (the only party member in the
    opening) a full gauge and every Snap! of `slot`'s level up to it, start
    `battle`, use the Snap! in `slot` on the first target, and save shots to
    `out` (menu.png, target.png, NNN.png every 30 frames, sheet.png,
    result.json). Pass `machine` to reuse a Machine (one core per process).

    Level 1 uses the game's own party refresh (it runs at New Game); for
    another level the cache is filled from the image's tables the way the
    refresh routine does, since there is no refresh between New Game and the
    battle. Returns the cache contents and the actors before and after."""
    import json

    from PIL import Image

    from .disc import Disc
    from .emu import ram as R
    from .emu.boot import Machine, Timeout
    level, n = (int(x) for x in slot.split("-"))
    image = Path(image)
    out.mkdir(parents=True, exist_ok=True)
    d = Disc.open(image.with_suffix(".bin"))
    try:
        base = Base.from_disc(d)
    finally:
        d.close()
    m = machine or Machine(image.with_suffix(".cue"))
    try:
        if machine is not None:
            m.load(image.with_suffix(".cue"))
        m.new_game()
        m.wait_field(116)
        rec = R.CHAR_RECORDS          # Jerry's savemap record
        cache = RAM_PARTY
        if m.u8(rec + LEVEL_AT) != level:
            ids = slots_of(base.growth, 0)[3 * (level - 1):3 * level]
            m.poke(rec + LEVEL_AT, bytes([level]))
            m.poke(cache + RAM_LIMIT_IDS, bytes((i - FIRST) & 0x7F for i in ids))
            for i, lid in enumerate(ids):
                m.poke(cache + RAM_LIMIT_RECORDS + attack.RECORD * i, base.table[lid])
        learned = int.from_bytes(m.read(rec + LEARNED_AT, 2), "little")
        learned |= sum(1 << (3 * (level - 1) + i) for i in range(n))    # the menu lists them in order
        m.poke(rec + LEARNED_AT, learned.to_bytes(2, "little"))
        m.poke(rec + GAUGE_AT, b"\xff")
        result = {"slot": slot, "ids": [x + FIRST for x in m.read(cache + RAM_LIMIT_IDS, 3)],
                  "record": m.read(cache + RAM_LIMIT_RECORDS + attack.RECORD * (n - 1), attack.RECORD).hex(" ")}
        for addr, data in ((R.REQUEST_ARG, battle.to_bytes(2, "little")), (R.REQUEST, b"\x02")):
            m.poke(addr, data)
        m.run(400)
        start = m.frames
        while True:                            # Circle on "Snap!" until the limit window shows
            if m.frames - start > 3000:
                raise Timeout("the limit menu never opened")
            m.tap("circle", on=4, off=2)
            for _ in range(60):
                m.run(1)
                if _magenta(m):
                    break
            else:
                continue
            break
        m.run(20)
        for _ in range(4):
            if m.u8(RAM_LIMIT_CURSOR) == n - 1:
                break
            m.tap("down", on=4, off=16)
        if m.u8(RAM_LIMIT_CURSOR) != n - 1:
            raise Timeout(f"cursor stuck on row {m.u8(RAM_LIMIT_CURSOR)}; is {slot} learned?")
        m.tap("select", on=4, off=30)          # battle help window: shows the Snap!'s help
        shots = [m.shot(out / "menu.png")]
        m.tap("circle", on=4, off=30)
        shots.append(m.shot(out / "target.png"))
        result["before"] = actors(m)
        m.tap("circle", on=4, off=2)
        for i in range(frames // 30):
            m.run(30)
            shots.append(m.shot(out / f"{i:03d}.png"))
            if i == 11:                        # ~360 frames: the Snap! has landed, enemies mostly not
                result["after"] = actors(m)
        pick = shots[::max(1, len(shots) // 16)][:16]
        sheet = Image.new("RGB", (320 * 4, 240 * ((len(pick) + 3) // 4)))
        for i, p in enumerate(pick):
            sheet.paste(Image.open(p).convert("RGB").resize((320, 240)), (320 * (i % 4), 240 * (i // 4)))
        sheet.save(out / "sheet.png")
    finally:
        if machine is None:
            m.close()
    (out / "result.json").write_text(json.dumps(result, indent=2))
    log(f"{slot}: ids {' '.join(f'{x:#04x}' for x in result['ids'])}; "
        + "; ".join(f"actor {k}: HP {result['before'][k]['hp']} -> {v['hp']}, {', '.join(v['status']) or 'no status'}"
                    for k, v in result.get("after", {}).items() if k in result["before"])
        + f"; shots in {out}")
    return result

"""Battle stats: enemy records, enemy attacks (BATTLE/SCENE.BIN) and the
player attack table (KERNEL section 1: spells, summons, enemy skills).

Layouts verified against known values (docs/COMBAT.md): Guard Scorpion HP 800 /
EXP 100 / AP 10 / gil 100 / drops item 0xA1 (Assault Gun); Jenova·BIRTH HP
4000; Shiva costs 32 MP (ice), Knights of Round 250 MP.

Overrides live in mod/battle/*.toml:

    [enemy.0x0016]          # Guard Scorpion (enemy id = model id in the scene)
    hp = 1200
    name = "Mr. Pitt's Scorpion"

    [attack.0x011e]         # Tail Laser (enemy attack id)
    power = 60

    [spell.57]              # Shiva (index into KERNEL's attack table = magic-name index)
    mp = 40

An enemy or attack id can appear in many scenes; an override applies to all
of them. Names set here win over the cast-sheet swaps. An attack shared by
several enemies can differ per enemy: `with.<enemy id>` applies only in the
scenes that enemy is in (an attack record and its name belong to the scene):

    [attack.0x011a.with.0x0016]    # Rifle, in the Muffin Stumper's battles only
    name = "Stump Shot"            # (the Cromwells' Rifle on Disc 3 stays Rifle)
"""

from __future__ import annotations

import struct
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import battle, text

ENEMY_RECORD = 184
ENEMY_BASE = 0x298
ATTACK_RECORD = 28
ATTACK_BASE = 0x4C0
KERNEL_ATTACKS = 1          # KERNEL section index of the player attack table
KERNEL_ITEMS = 4            # KERNEL section index of the item table (28-byte records)
ITEM_COUNT = 128

# name: (offset, size). All unsigned little-endian.
ENEMY_FIELDS = {
    "level": (0x20, 1), "speed": (0x21, 1), "luck": (0x22, 1), "evade": (0x23, 1),
    "strength": (0x24, 1), "defense": (0x25, 1), "magic": (0x26, 1), "magic_defense": (0x27, 1),
    "mp": (0x9C, 2), "ap": (0x9E, 2), "morph_item": (0xA0, 2), "back_damage": (0xA2, 1),
    "hp": (0xA4, 4), "exp": (0xA8, 4), "gil": (0xAC, 4), "status_immunities": (0xB0, 4),
}
ATTACK_FIELDS = {
    "hit": (0x00, 1), "impact_effect": (0x01, 1), "hurt_action": (0x02, 1), "mp": (0x04, 2),
    "impact_sound": (0x06, 2), "target": (0x0C, 1), "effect": (0x0D, 1), "damage_calc": (0x0E, 1),
    "power": (0x0F, 1), "status_chance": (0x11, 1), "status": (0x14, 4), "elements": (0x18, 2), "special": (0x1A, 2),
}
# Item records share the attack record's tail from 0x0C; 0x00-0x07 are 0xFF.
# `restrict` is the use mask, a set bit forbids: 1 selling, 2 battle, 4 menu
# (Potion 0xFFF8, Grenade 0xFFFC, Tent 0xFFFA, the trade items 0xFFFF).
ITEM_FIELDS = {
    "camera": (0x08, 2), "restrict": (0x0A, 2), "target": (0x0C, 1), "effect": (0x0D, 1),
    "damage_calc": (0x0E, 1), "power": (0x0F, 1), "status_chance": (0x11, 1),
    "status": (0x14, 4), "elements": (0x18, 2), "special": (0x1A, 2),
}
NEW_GAME = "new_game"       # [item.N] new_game = Q: Q of it in the new-game inventory (KERNEL section 3)
KERNEL_INIT = 3             # the new-game savemap from savemap offset 0x54 (fs7.limits)
INVENTORY = 0x4FC - 0x54    # 320 x u16: item id | quantity << 9, 0xFFFF free (fs7.emu.savemap)
INVENTORY_SLOTS = 320
DROP_RATES = 0x88    # 4 x u8: bit 7 = steal, low 6 bits = chance / 64
DROP_ITEMS = 0x8C    # 4 x u16 item ids (0xFFFF = none)
ELEMENT_TYPES = 0x28
ELEMENT_RATES = 0x30
ATTACK_LIST = 0x48   # 16 x u16 attack ids the enemy can use


def _get(raw: bytes | bytearray, off: int, size: int) -> int:
    return int.from_bytes(raw[off:off + size], "little")


def _set(raw: bytearray, off: int, size: int, value: int, what: str) -> None:
    if not 0 <= value < (1 << (8 * size)):
        raise ValueError(f"{what}: {value} does not fit in {8 * size} bits")
    raw[off:off + size] = value.to_bytes(size, "little")


@dataclass
class EnemyRef:
    scene: int
    slot: int

    @property
    def offset(self) -> int:
        return ENEMY_BASE + ENEMY_RECORD * self.slot


@dataclass
class AttackRef:
    scene: int
    slot: int

    @property
    def offset(self) -> int:
        return ATTACK_BASE + ATTACK_RECORD * self.slot

    @property
    def name_offset(self) -> int:
        return battle.ATTACK_NAMES + battle.NAME * self.slot


def enemy_stats(record: bytes) -> dict:
    out = {"name": text.decode(record[:32].split(b"\xff", 1)[0], stop_at_end=False)}
    out.update({k: _get(record, o, n) for k, (o, n) in ENEMY_FIELDS.items()})
    out["drops"] = [{"item": _get(record, DROP_ITEMS + 2 * i, 2), "chance": record[DROP_RATES + i] & 0x3F,
                     "steal": bool(record[DROP_RATES + i] & 0x80)}
                    for i in range(4) if _get(record, DROP_ITEMS + 2 * i, 2) != 0xFFFF]
    out["elements"] = [{"element": record[ELEMENT_TYPES + i], "rate": record[ELEMENT_RATES + i]}
                       for i in range(8) if record[ELEMENT_TYPES + i] != 0xFF]
    out["attacks"] = [a for a in (_get(record, ATTACK_LIST + 2 * i, 2) for i in range(16)) if a != 0xFFFF]
    return out


def attack_stats(record: bytes) -> dict:
    return {k: _get(record, o, n) for k, (o, n) in ATTACK_FIELDS.items()}


class Battles:
    """Index of every enemy and attack across the 256 scenes."""

    def __init__(self, blob: bytes):
        self.scenes = battle.scenes(blob)
        self.enemies: dict[int, list[EnemyRef]] = {}
        self.attacks: dict[int, list[AttackRef]] = {}
        for s in self.scenes:
            for slot, eid in enumerate(s.enemy_ids()):
                if eid != 0xFFFF:
                    self.enemies.setdefault(eid, []).append(EnemyRef(s.index, slot))
            for slot in range(32):
                aid = _get(s.raw, battle.ATTACK_IDS + 2 * slot, 2)
                if aid != 0xFFFF:
                    self.attacks.setdefault(aid, []).append(AttackRef(s.index, slot))

    def enemy(self, eid: int) -> dict:
        ref = self.enemies[eid][0]
        raw = self.scenes[ref.scene].raw
        out = enemy_stats(raw[ref.offset:ref.offset + ENEMY_RECORD])
        out["scenes"] = sorted({r.scene for r in self.enemies[eid]})
        variants = {raw_rec for raw_rec in (self.scenes[r.scene].raw[r.offset:r.offset + ENEMY_RECORD]
                                            for r in self.enemies[eid])}
        out["variants"] = len(variants)   # >1: the same enemy has different stats in some scenes
        return out

    def attack(self, aid: int) -> dict:
        ref = self.attacks[aid][0]
        raw = self.scenes[ref.scene].raw
        out = {"name": text.decode(raw[ref.name_offset:ref.name_offset + battle.NAME].split(b"\xff", 1)[0],
                                   stop_at_end=False)}
        out.update(attack_stats(raw[ref.offset:ref.offset + ATTACK_RECORD]))
        out["scenes"] = sorted({r.scene for r in self.attacks[aid]})
        return out


def kernel_spells(attack_table: bytes, names: list[str]) -> list[dict]:
    out = []
    for i in range(len(attack_table) // ATTACK_RECORD):
        rec = attack_stats(attack_table[ATTACK_RECORD * i:ATTACK_RECORD * (i + 1)])
        rec["name"] = names[i] if i < len(names) else ""
        out.append(rec)
    return out


# -- overrides ---------------------------------------------------------------

def load_overrides(mod: Path) -> dict:
    """Merge mod/battle/*.toml into enemy / attack / spell / item override tables."""
    merged: dict = {"enemy": {}, "attack": {}, "spell": {}, "item": {}}
    folder = mod / "battle"
    for path in sorted(folder.glob("*.toml")) if folder.exists() else []:
        if path.name.startswith("._"):  # AppleDouble files can appear while Studio saves to the NAS.
            continue
        data = tomllib.loads(path.read_text())
        for kind in merged:
            for key, fields in data.get(kind, {}).items():
                ident = int(str(key), 0)
                if ident in merged[kind]:
                    raise ValueError(f"{path.name}: {kind} {key} is also set in another file")
                merged[kind][ident] = dict(fields)
        unknown = set(data) - set(merged)
        if unknown:
            raise ValueError(f"{path.name}: unknown tables {sorted(unknown)} (use enemy / attack / spell / item)")
    return merged


WITH = "with"              # [attack.N.with.<enemy id>]: fields for the scenes that enemy is in


def per_enemy(fields: dict) -> dict[int, dict]:
    """An attack override's `with` table: enemy id -> its fields."""
    return {int(str(k), 0): dict(v) for k, v in (fields.get(WITH) or {}).items()}


def attack_fields_for(fields: dict, scene_enemies) -> dict:
    """The fields an attack override sets in one scene: its own, then the `with`
    entries of the enemies that scene holds."""
    out = {k: v for k, v in fields.items() if k != WITH}
    for eid, extra in per_enemy(fields).items():
        if eid in scene_enemies:
            out.update(extra)
    return out


def _attack_field_problems(where: str, fields: dict) -> list[str]:
    problems = []
    for k, v in fields.items():
        if k == "name":
            problems += _name_problem(where, v)
        elif k not in ATTACK_FIELDS:
            problems.append(f"{where}: unknown field {k!r} (known: {', '.join(ATTACK_FIELDS)}, name, {WITH})")
        elif not isinstance(v, int) or not 0 <= v < (1 << (8 * ATTACK_FIELDS[k][1])):
            problems.append(f"{where}: {k} = {v!r} out of range")
    return problems


def validate(overrides: dict, battles: Battles | None = None, spell_count: int = 128) -> list[str]:
    problems = []
    for eid, fields in overrides["enemy"].items():
        if battles is not None and eid not in battles.enemies:
            problems.append(f"enemy {eid:#06x}: not in any battle scene")
        for k, v in fields.items():
            if k == "name":
                problems += _name_problem(f"enemy {eid:#06x}", v)
            elif k not in ENEMY_FIELDS:
                problems.append(f"enemy {eid:#06x}: unknown field {k!r} (known: {', '.join(ENEMY_FIELDS)}, name)")
            elif not isinstance(v, int) or not 0 <= v < (1 << (8 * ENEMY_FIELDS[k][1])):
                problems.append(f"enemy {eid:#06x}: {k} = {v!r} out of range")
    for aid, fields in overrides["attack"].items():
        if battles is not None and aid not in battles.attacks:
            problems.append(f"attack {aid:#06x}: not in any battle scene")
        problems += _attack_field_problems(f"attack {aid:#06x}", {k: v for k, v in fields.items() if k != WITH})
        if WITH not in fields:
            continue
        if not isinstance(fields[WITH], dict) or not all(isinstance(v, dict) for v in fields[WITH].values()):
            problems.append(f"attack {aid:#06x}: {WITH} is a table of enemy ids ([attack.{aid:#06x}.{WITH}.0x0016])")
            continue
        try:
            entries = per_enemy(fields)
        except ValueError:
            problems.append(f"attack {aid:#06x}: {WITH} keys are enemy ids (0x0016)")
            continue
        for eid, extra in entries.items():
            where = f"attack {aid:#06x} {WITH} enemy {eid:#06x}"
            problems += _attack_field_problems(where, extra)
            if battles is None:
                continue
            scenes = {r.scene for r in battles.attacks.get(aid, [])}
            mine = scenes & {r.scene for r in battles.enemies.get(eid, [])}
            if not mine:
                problems.append(f"{where}: that enemy is in no scene with the attack")
            for other in entries:
                both = mine & {r.scene for r in battles.enemies.get(other, [])}
                if other > eid and both and set(extra) & set(entries[other]):
                    problems.append(f"{where}: shares scenes {sorted(both)} with enemy {other:#06x}, which sets "
                                    f"the same fields there")
    for kind, fields_known, count, names in (("spell", ATTACK_FIELDS, spell_count, "18-magic-names.txt"),
                                             ("item", ITEM_FIELDS, ITEM_COUNT, "19-item-names.txt")):
        for idx, fields in overrides.get(kind, {}).items():
            if not 0 <= idx < count:
                problems.append(f"{kind} {idx}: index out of range 0-{count - 1}")
            for k, v in fields.items():
                if kind == "item" and k == NEW_GAME:
                    if not isinstance(v, int) or not 1 <= v <= 99:
                        problems.append(f"item {idx}: {NEW_GAME} = {v!r} (a quantity, 1-99)")
                elif k not in fields_known:
                    known = ", ".join([*fields_known, *([NEW_GAME] if kind == "item" else [])])
                    problems.append(f"{kind} {idx}: unknown field {k!r} (known: {known}; "
                                    f"names live in mod/text/kernel/{names})")
                elif not isinstance(v, int) or not 0 <= v < (1 << (8 * fields_known[k][1])):
                    problems.append(f"{kind} {idx}: {k} = {v!r} out of range")
    return problems


def _name_problem(where: str, name) -> list[str]:
    if not isinstance(name, str):
        return [f"{where}: name must be a string"]
    try:
        raw = text.encode(name)
    except text.EncodeError as e:
        return [f"{where}: {e}"]
    return [] if len(raw) <= battle.NAME else [f"{where}: name {name!r} longer than {battle.NAME - 1} bytes"]


def apply_enemy(raw: bytearray, ref: EnemyRef, fields: dict) -> None:
    for k, v in fields.items():
        if k == "name":
            battle.set_name(raw, ref.offset, text.encode(v))
        else:
            off, size = ENEMY_FIELDS[k]
            _set(raw, ref.offset + off, size, v, f"enemy {k}")


def apply_attack(raw: bytearray, ref: AttackRef, fields: dict) -> None:
    for k, v in fields.items():
        if k == "name":
            battle.set_name(raw, ref.name_offset, text.encode(v))
        else:
            off, size = ATTACK_FIELDS[k]
            _set(raw, ref.offset + off, size, v, f"attack {k}")


def apply_spells(table: bytes, spells: dict[int, dict]) -> bytes:
    out = bytearray(table)
    for idx, fields in spells.items():
        for k, v in fields.items():
            off, size = ATTACK_FIELDS[k]
            _set(out, ATTACK_RECORD * idx + off, size, v, f"spell {idx} {k}")
    return bytes(out)


def apply_items(table: bytes, items: dict[int, dict]) -> bytes:
    """KERNEL section 4 with [item.N] fields set (ITEM_FIELDS offsets)."""
    out = bytearray(table)
    for idx, fields in items.items():
        for k, v in fields.items():
            if k == NEW_GAME:
                continue
            off, size = ITEM_FIELDS[k]
            _set(out, idx * ATTACK_RECORD + off, size, v, f"item {k}")
    return bytes(out)


def apply_new_game(section: bytes, items: dict[int, dict]) -> bytes:
    """KERNEL section 3 with each [item.N] that has new_game = Q in the
    new-game inventory: its stack set to Q, or Q of it in the first free slot."""
    out = bytearray(section)
    words = list(struct.unpack_from(f"<{INVENTORY_SLOTS}H", out, INVENTORY))
    for idx, fields in sorted(items.items()):
        if NEW_GAME not in fields:
            continue
        word = idx | fields[NEW_GAME] << 9
        held = [i for i, w in enumerate(words) if w != 0xFFFF and w & 0x1FF == idx]
        words[held[0] if held else words.index(0xFFFF)] = word
    struct.pack_into(f"<{INVENTORY_SLOTS}H", out, INVENTORY, *words)
    return bytes(out)

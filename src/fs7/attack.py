"""FF7's 28-byte attack record, shared by every table that holds one.

The same layout is used by KERNEL section 1 (magic, summons, enemy skills:
attacks 0x00-0x7F), the limit table in MENU/LIMTMENU.MNU (attacks 0x80-0xFF,
see limits.py), enemy attacks in BATTLE/SCENE.BIN (combat.py) and the
party battle cache the game builds in RAM. Offsets verified by the values in
docs/COMBAT.md and docs/LIMITS.md (Cure 5 MP, Shiva ice; Braver power 0x30,
Cross-slash paralysis, Seal Evil Stop + Silence).

`FIELDS` names every byte but 0x03 (always 0xFF). `combat.ATTACK_FIELDS` is
the subset the enemy/spell overrides expose, with the same names. Masks
(`elements`, `status`, `target`) also accept lists of the names below, so a
patch can say `status = ["silence", "stop"]`.
"""

from __future__ import annotations

RECORD = 28

# name: (offset, size), unsigned little-endian. Community names (Qhimm wiki
# "Attack data"); the ones marked "verified" were checked in the emulator.
FIELDS: dict[str, tuple[int, int]] = {
    "hit": (0x00, 1),                  # accuracy %; 0xFF = always hits
    "impact_effect": (0x01, 1),        # hit spark on the target; 0xFF = none
    "hurt_action": (0x02, 1),          # target's flinch animation
    "mp": (0x04, 2),                   # MP cost (0 for limits)
    "impact_sound": (0x06, 2),         # 0xFFFF = none
    "camera_single": (0x08, 2),        # camera script, single target (verified: moves with the effect)
    "camera_multi": (0x0A, 2),         # camera script, several targets
    "target": (0x0C, 1),               # TARGET_FLAGS
    "effect": (0x0D, 1),               # effect id: which effect program plays (verified for limits)
    "damage_calc": (0x0E, 1),          # formula: high nibble type, low nibble formula
    "power": (0x0F, 1),                # base power (verified)
    "restore_type": (0x10, 1),         # condition sub-menu; 0xFF = none
    "status_chance": (0x11, 1),        # bits 0-5 chance in 63, 0x40 cure, 0x80 toggle; 0xFF = no status change
    "additional_effect": (0x12, 1),    # 0x00 = repeat on random targets `additional_modifier` times; 0xFF = none
    "additional_modifier": (0x13, 1),
    "status": (0x14, 4),               # STATUSES mask (verified: paralysis, silence + stop)
    "elements": (0x18, 2),             # ELEMENTS mask
    "special": (0x1A, 2),              # flags, active low; 0xFFFF = none
}

ELEMENTS = ["fire", "ice", "bolt", "earth", "poison", "gravity", "water", "wind",
            "holy", "restorative", "cut", "hit", "punch", "shoot", "shout", "hidden"]

STATUSES = ["death", "near_death", "sleep", "poison", "sadness", "fury", "confusion", "silence",
            "haste", "slow", "stop", "frog", "small", "slow_numb", "petrify", "regen",
            "barrier", "mbarrier", "reflect", "dual", "shield", "death_sentence", "manipulate", "berserk",
            "peerless", "paralysis", "darkness", "dual_drain", "death_force", "resist", "lucky_girl",
            "imprisoned"]

# Community names; "enemies"/"all"/"random" match every limit record's use.
TARGET_FLAGS = ["select", "enemies", "all", "toggle", "one_row", "short_range", "all_rows", "random"]

MASKS = {"elements": ELEMENTS, "status": STATUSES, "target": TARGET_FLAGS}


def get(record: bytes | bytearray, name: str) -> int:
    off, size = FIELDS[name]
    return int.from_bytes(record[off:off + size], "little")


def put(record: bytearray, name: str, value: int) -> None:
    off, size = FIELDS[name]
    if not 0 <= value < (1 << (8 * size)):
        raise ValueError(f"{name}: {value} does not fit in {8 * size} bits")
    record[off:off + size] = value.to_bytes(size, "little")


def decode(record: bytes) -> dict[str, int]:
    return {name: get(record, name) for name in FIELDS}


def mask_names(name: str, value: int) -> list[str]:
    """The flag names set in a mask value (empty for the "none" pattern 0xFF…)."""
    names = MASKS[name]
    if value == (1 << (8 * FIELDS[name][1])) - 1 and name != "target":
        return []
    return [n for i, n in enumerate(names) if value >> i & 1]


def value_of(name: str, value) -> int:
    """A field value from a patch: an int, or for masks a list of flag names.
    An empty status list means "no status" (0xFFFFFFFF, as FF7 stores it)."""
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected a number, not {value!r}")
    if isinstance(value, int):
        return value
    if name in MASKS and isinstance(value, list):
        names = MASKS[name]
        if name == "status" and not value:
            return 0xFFFFFFFF
        out = 0
        for flag in value:
            if flag not in names:
                raise ValueError(f"{name}: unknown flag {flag!r} (known: {', '.join(names)})")
            out |= 1 << names.index(flag)
        return out
    raise ValueError(f"{name}: expected a number" + (" or a list of names" if name in MASKS else "")
                     + f", not {value!r}")


def problems(where: str, fields: dict, allowed: dict[str, tuple[int, int]] = FIELDS) -> list[str]:
    """Unknown fields and out-of-range values among `fields` (record fields only)."""
    out = []
    for k, v in fields.items():
        if k not in allowed:
            out.append(f"{where}: unknown field {k!r}")
            continue
        try:
            n = value_of(k, v)
        except ValueError as e:
            out.append(f"{where}: {e}")
            continue
        if not 0 <= n < (1 << (8 * allowed[k][1])):
            out.append(f"{where}: {k} = {v!r} out of range 0-{(1 << (8 * allowed[k][1])) - 1}")
    return out

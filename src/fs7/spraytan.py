"""Spray Tan: FF7's Petrify drawn orange in battle instead of grey (T286).

Mikola, 2026-11-13: Petrify is *Spray Tan*: the fighter stands still to dry and turns orange.

FF7 does not repaint a petrified fighter. It tints the whole model through the GTE's far colour
(docs/FORMATS.md "Petrify's colour"): when a fighter's conditions change, BATTLE.X picks one entry
of a small colour table by the conditions it has (0x800C169C) and copies it into the fighter's draw
record (0x800C17A0); each frame the model is lit with that colour as the far colour (SetFarColor,
0x8003B69C) and blended toward it by the entry's mode (1: 0x800 = half way, 2: 0xC00).

The table, BATTLE.X decoded 0x4A19C (RAM 0x800EA19C), 11 x (mode, R, G, B):

    0  none                                  6  Peerless     yellow
    1  Poison      green                     7  Manipulate   cyan
    2  (unused)    pink                      8  Darkness     black
    3  Berserk     red                       9  Regen        orange
    4  (unused)    brown                    10  Slow-numb    grey  (8F 8F 8F)
    5  Petrify     grey (8F 8F 8F)

Petrify alone picks entry 5, and only that routine reads the table, so changing entry 5 changes
the colour of a petrified fighter and nothing else. Slow-numb (entry 10) keeps FF7's grey.
"""

from __future__ import annotations

MODULE = "BATTLE/BATTLE.X"
TABLE = 0x4A19C                     # decoded offset; RAM 0x800EA19C
ADDRESS = 0x800A0000 + TABLE
ENTRY = 4                           # bytes: mode, R, G, B
FF7 = bytes.fromhex("00000000" "0100ff00" "01ff70ad" "01ff0000" "015e3510" "018f8f8f"
                    "01ffff00" "0100ffff" "01000000" "01f06014" "018f8f8f")
# which condition picks which entry (0x800C169C tests them in this order; the first one set wins)
ENTRIES = {"slow_numb": 10, "petrify": 5, "poison": 1, "berserk": 3, "peerless": 6, "darkness": 8,
           "regen": 9, "manipulate": 7}
# the mod's colours: (mode, R, G, B). Spray Tan: an orange laid half over the model, as FF7 lays its
# grey (mode 2 makes the fighter a flat orange; seen in the emulator, out/task-T286/spraytan/).
TINTS = {"petrify": (1, 0xF0, 0x80, 0x20)}


class TintError(ValueError):
    pass


def table(tints: dict[str, tuple[int, int, int, int]] = TINTS) -> bytes:
    """FF7's table with the mod's entries put in."""
    out = bytearray(FF7)
    for cond, (mode, r, g, b) in tints.items():
        if cond not in ENTRIES:
            raise TintError(f"no tint entry for {cond!r} (has {', '.join(ENTRIES)})")
        if mode not in (0, 1, 2) or not all(0 <= c <= 255 for c in (r, g, b)):
            raise TintError(f"{cond}: mode must be 0-2 and colours 0-255, got {(mode, r, g, b)}")
        at = ENTRIES[cond] * ENTRY
        out[at:at + ENTRY] = bytes((mode, r, g, b))
    return bytes(out)


def read(module: bytes) -> bytes:
    return bytes(module[TABLE:TABLE + len(FF7)])


def apply_mod(disc, log=print, dry_run: bool = False) -> list[str]:
    """The build step: the mod's condition tints into BATTLE.X. Returns problems (FF7's table not where
    it should be: another change moved or rewrote it)."""
    now = read(disc.module(MODULE))
    new = table()
    if now not in (FF7, new):
        return [f"{MODULE}: the condition tint table at {TABLE:#x} is not FF7's ({now.hex()}): not patched"]
    if not dry_run:
        disc.patch_module(MODULE, TABLE, new, "condition tints (Spray Tan: Petrify orange)")
    return []

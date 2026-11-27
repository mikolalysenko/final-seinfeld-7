"""The lab specimen is Kramer (Yuffie's party slot) until the party leaves Midgar."""

from __future__ import annotations

import tomllib
from pathlib import Path

from . import fieldmusic
from .field import FieldDat


def specimen_fields(mod: Path) -> list[str]:
    path = mod / "story/lab.toml"
    return tomllib.loads(path.read_text())["specimen_fields"] if path.is_file() else []


def specimen_scripts(f: FieldDat) -> FieldDat:
    """Retarget the field actor, party commands, equipment menus and party choices.

    Entity numbers, CHAR model indexes, request targets and animation slots stay
    local to their maps. Only the operands that refer to a *character record* move.
    """
    script = bytearray(f.script)
    bindings = 0
    for _, _, offsets in fieldmusic.decoded(f.script):
        for offset in offsets:
            opcode = script[offset]
            operands = ()
            if opcode in (0xA0, 0xC8, 0xC9, 0xCB, 0xCC, 0xCE, 0xCF):
                operands = (1,)
            elif opcode == 0xCA:
                operands = (1, 2, 3)
            elif opcode == 0xCD:
                operands = (2,)
            elif opcode == 0x49 and script[offset + 1] == 0 and script[offset + 2] in (6, 17):
                operands = (3,)
            for index in operands:
                if script[offset + index] == 4:
                    script[offset + index] = 5
                    bindings += opcode == 0xA0
    if bindings != 1:
        raise ValueError(f"{f.map_name}: expected one PC 4 specimen binding, found {bindings}")
    return f._rebuild(bytes(script))

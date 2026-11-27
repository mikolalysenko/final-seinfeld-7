"""Field leader switch (T087): any party member walks any map that has a
player entity for them, with the map's own model and animations.

    from fs7.emu import leader
    leader.set_leader(m, "tifa")          # takes effect on the next map load
    m.warp(154, 224, 12, 42)              # Tifa walks the Sector 7 bar
    leader.switch(m, "barret")            # on an idle field: re-enter here as Barret

How (docs/FORMATS.md "Field leader"): every map has, for each character
who can be there, an entity whose script 0 runs `PC <character>`. The PC
handler compares that character with the field party (RAM 0x8009D391, 3
bytes; not the savemap party the battle reads) and makes the entity in slot
0 the player. So the leader is slot 0 of the field party when the map loads.
`fs7 scenes` lists each map's PC characters ("leaders" in
work/scenes-discN.json); on a map without the character the previous
player model keeps walking (usually Cloud's).
"""

from __future__ import annotations

import json

from .. import config
from . import ram as R
from .names import CHARACTERS

EMPTY = 0xFF
ALIASES = {"aerith": 3, "red": 4, "redxiii": 4, "red13": 4, "nanaki": 4, "cait": 6, "caitsith": 6, "ketcy": 6,
           "yufi": 5, "ballet": 1, "barrett": 1, "earith": 3, "vinsent": 7}


class LeaderError(RuntimeError):
    pass


def char_id(who, image=None) -> int:
    """A character id from 0-8, an FF7 name (tifa, red_xiii, ...), a field
    model file name (BALLET, EARITH, ...) or a mod name (jerry, elaine, ...;
    needs `image`, or reads the base disc)."""
    if isinstance(who, int):
        return who
    s = str(who).strip().lower().replace("-", "_")
    if s.isdigit():
        return int(s)
    if s in CHARACTERS:
        return CHARACTERS.index(s)
    flat = s.replace("_", "").replace(" ", "")
    if flat in ALIASES:
        return ALIASES[flat]
    from . import names as N
    try:
        return N.load(str(image) if image else None).id("character", who)
    except (KeyError, TypeError) as e:
        raise LeaderError(f"no character {who!r}") from e


def field_party(m) -> list[int]:
    return [c for c in m.read(R.FIELD_PARTY, 3) if c != EMPTY]


def set_leader(m, who, battle: bool = True, image=None) -> list[int]:
    """Put `who` first in the field party (and, with `battle`, in the
    savemap party too, so a battle shows the same leader), keeping the other
    members. Takes effect when the next map loads. Returns the new party."""
    from .savemap import PARTY
    c = char_id(who, image)
    if not 0 <= c < 12:
        raise LeaderError(f"character id {c} out of range")
    rest = [x for x in field_party(m) if x != c][:2]
    party = [c] + rest
    m.poke(R.FIELD_PARTY, bytes(party + [EMPTY] * (3 - len(party))))
    if battle and c < 9:
        old = [x for x in m.read(PARTY, 3) if x != EMPTY and x != c][:2]
        m.poke(PARTY, bytes([c] + old + [EMPTY] * (2 - len(old))))
        m.poke(R.PARTY_CHANGED, b"\x01")      # as the party opcodes do: the next menu/battle re-copies Snap! records (T092)
    return party


def player(m) -> dict | None:
    """The player's model on the current map: index, character, x, y, z,
    walkmesh triangle, direction. None when no map is loaded."""
    if not R.field_loaded(m):
        return None
    info, models = m.u32(R.PLAYER_INFO), m.u32(R.MODELS)
    if not (0x80000000 <= info < 0x80200000 and 0x80000000 <= models < 0x80200000):
        return None
    model = m.u16(info + 0x2A)
    if model > 32:
        return None
    base = models + R.MODEL_SIZE * model
    chars = m.read(R.CHAR_ENTITY, 12)
    ent_model = m.read(R.ENTITY_MODEL, 64)
    char = next((c for c, e in enumerate(chars) if e != EMPTY and e < len(ent_model) and ent_model[e] == model), None)
    s32 = lambda o: int.from_bytes(m.read(base + o, 4), "little", signed=True) >> 12   # noqa: E731
    return {"model": model, "char": char, "x": s32(0x0C), "y": s32(0x10), "z": s32(0x14),
            "triangle": m.u16(base + 0x72), "direction": m.u8(base + 0x38)}


def entity_of(m, who) -> int | None:
    """The entity that is `who`'s player entity on the loaded map (None: the map has none)."""
    e = m.u8(R.CHAR_ENTITY + char_id(who))
    return None if e == EMPTY else e


_fields: dict[int, tuple[float, list[dict]]] = {}


def _scene_fields(disc: int) -> list[dict]:
    """work/scenes-discN.json's fields (made by fs7 scenes if missing or
    older than the leaders list), cached per file mtime."""
    path = config.WORK / f"scenes-disc{disc}.json"
    if not path.exists():
        from ..cli import main as cli
        cli(["scenes", "--disc", str(disc)])
    mtime = path.stat().st_mtime
    if disc not in _fields or _fields[disc][0] != mtime:
        fields = json.loads(path.read_text())["fields"]
        if fields and "leaders" not in fields[0]:
            from ..cli import main as cli
            cli(["scenes", "--disc", str(disc)])
            return _scene_fields(disc)
        _fields[disc] = (mtime, fields)
    return _fields[disc][1]


def map_leaders(field: int | str, disc: int = 1) -> list[int]:
    """Characters with a player entity on `field` (id or name), from fs7 scenes."""
    for f in _scene_fields(disc):
        if f["id"] == field or str(f["name"]).upper() == str(field).upper():
            return list(f["leaders"])
    raise LeaderError(f"no map {field!r} on disc {disc}")


def maps_for(who, disc: int = 1) -> list[tuple[int, str]]:
    """(field id, name) of every map with a player entity for `who`."""
    c = char_id(who)
    return [(f["id"], f["name"]) for f in _scene_fields(disc) if c in f.get("leaders", [])]


def rejoin(m) -> list[tuple[int, bytes]]:
    """Pokes that re-enter the current map where the player stands (a map
    jump to itself), so a new leader takes over in place."""
    p = player(m)
    if p is None or m.u8(R.MODULE) != 7 or m.u8(R.REQUEST) != 0:
        raise LeaderError(f"switching the leader needs an idle field ({R.snapshot(m)})")
    return R.jump_request(m.field_id(), p["x"], p["y"], p["triangle"], p["direction"])


def switch(m, who, battle: bool = True, settle: int = 30, image=None, limit: int = 600) -> dict:
    """Headless: make `who` the leader here and now (re-enter this map at the
    player's spot, ~250 frames with the fades). Returns the new player();
    raises LeaderError when this map has no player entity for `who`."""
    c = char_id(who, image)
    name = CHARACTERS[c] if c < 9 else str(c)
    fid = m.field_id()
    if c not in map_leaders(fid):
        raise LeaderError(f"field {fid} has no player entity for {name} (fs7 scenes: leaders)")
    pokes = rejoin(m)
    target = player(m)
    set_leader(m, c, battle)
    m.poke(R.CHAR_ENTITY + c, bytes([EMPTY]))     # set again by the new map's PC opcode
    for addr, data in pokes:
        m.poke(addr, data)

    def arrived():
        p = player(m)
        return (m.u8(R.REQUEST) == 0 and m.u8(R.CHAR_ENTITY + c) != EMPTY and p is not None and p["char"] == c
                and abs(p["x"] - target["x"]) < 64 and abs(p["y"] - target["y"]) < 64)
    m.run_until(arrived, limit, what=f"{name} takes over on field {fid}")
    m.run(settle)
    return player(m)

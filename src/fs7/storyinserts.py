"""Story script inserts: FF7 field code added at a point of a map's script (T328).

`mod/story/inserts.toml` lists them. Each `[[insert]]` names a map, an anchor (the
bytes of one instruction that occurs exactly once in the map's scripts, e.g.
"49 00 07 00" for MENU 0,7,0: the PHS) and the code to run just before it. The code
is FF7's own instructions, copied from the scene that does the same thing in FF7
(Kramer's join copies Yuffie's forest recruitment, YOUGAN2), so the engine does
what it already knows how to do. Jumps, entry points, the string table and AKAO
offsets are moved by `fieldmusic.insert`; jumps aimed at the anchor run the new
code first.

    [[insert]]
    map = "MDS5_5"
    before = "49 00 07 00"
    code = "49 00 06 05  cd 01 05  82 30 cf 00  83 30 85 00"
    what = "Kramer joins at the end of Midgar"

The first use: Kramer (Yuffie's slot) joins at the end of Midgar instead of in the
forest (docs/KRAMER_SWAP.md).

`replace = true` swaps the anchor instruction itself for `code` of the same length
(nothing moves), e.g. a BITON that becomes a BITOFF (T342: the Mythril Mine no longer
turns the forest's Mystery Ninja back on once Kramer has joined):

    [[insert]]
    map = "PSDUN_1"
    before = "82 30 85 00"
    code = "83 30 85 00"
    replace = true

Inserted code may hold forward jumps that land on one of its own instructions or just past its
end (the anchor): they are relative, so they move with it (YOUGAN2's forest scene, T347, branches
on IFPRTYQ). A replace may hold forward jumps when each lands on an instruction of the original script
(SHPIN_2's IFUB on Yuffie's recruited bit becomes NOPs and an IFMEMBQ 4 aimed at the same
BITON). `after = true` puts the code after the anchor instruction instead of before it: the
anchor falls through into it, and jumps aimed at the next instruction go past it. `entity`
(a name) looks for the anchor in that entity's scripts only (YOUGAN2's party members share code).
`load_model = "BALLET"` also loads that entity's party model on this map when it is benched.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import dialog
from .field import FieldDat

FILE = Path("story") / "inserts.toml"


@dataclass
class Insert:
    map: str
    before: bytes
    code: bytes
    what: str = ""
    replace: bool = False
    after: bool = False
    entity: str | None = None
    load_model: str | None = None


def _hex(s: str, where: str) -> bytes:
    try:
        return bytes.fromhex(str(s).replace(" ", ""))
    except ValueError:
        raise ValueError(f"{where}: not hex: {s!r}") from None


def load(mod: Path) -> list[Insert]:
    path = mod / FILE
    if not path.exists():
        return []
    data = tomllib.loads(path.read_text())
    out = []
    for i, d in enumerate(data.get("insert", [])):
        where = f"{FILE} [[insert]] {i + 1}"
        extra = set(d) - {"map", "before", "code", "what", "replace", "after", "entity", "load_model"}
        if extra:
            raise ValueError(f"{where}: unknown keys {sorted(extra)}")
        if not d.get("map") or not d.get("before") or not d.get("code"):
            raise ValueError(f"{where}: map, before and code are required")
        ins = Insert(str(d["map"]).upper(), _hex(d["before"], where), _hex(d["code"], where),
                     str(d.get("what", "")), bool(d.get("replace", False)), bool(d.get("after", False)),
                     str(d["entity"]) if d.get("entity") is not None else None,
                     d.get("load_model"))
        if ins.load_model is not None and not ins.entity:
            raise ValueError(f"{where}: load_model needs an entity")
        if ins.replace and ins.after:
            raise ValueError(f"{where}: replace and after don't go together")
        if ins.replace and len(ins.code) != len(ins.before):
            raise ValueError(f"{where}: a replace keeps the length ({len(ins.before)} bytes), "
                             f"code has {len(ins.code)}")
        out.append(ins)
    return out


def instructions(code: bytes, jumps: bool = False) -> list[bytes]:
    """Split code into whole instructions; refuses code that does not decode (and jumps,
    unless `jumps`)."""
    out, o = [], 0
    while o < len(code):
        n = dialog.instruction_length(code, o)
        if n <= 0 or o + n > len(code):
            raise ValueError(f"code {code.hex(' ')}: no whole instruction at byte {o}")
        if not jumps and dialog.jump_target(code, o) is not None:
            raise ValueError(f"code {code.hex(' ')}: jumps are not supported in an insert")
        out.append(code[o:o + n])
        o += n
    return out


def own_jumps(code: bytes) -> None:
    """Refuse a jump in inserted code that leaves it: each must land on one of its instructions
    after the jump, or just past its end."""
    starts, k = [], 0
    while k < len(code):
        starts.append(k)
        k += dialog.instruction_length(code, k)
    for k in starts:
        t = dialog.jump_target(code, k)
        if t is not None and not (k < t <= len(code) and (t in starts or t == len(code))):
            raise ValueError(f"code {code.hex(' ')}: the jump at byte {k} lands at {t}, outside the inserted code")


def anchor(f: FieldDat, before: bytes, entity: str | None = None) -> int:
    """Section 1 offset of the one instruction in the map's scripts (or in `entity`'s, by name)
    that is `before`."""
    from .fieldmusic import entity_index, entry_points
    s = f.script
    hits = []
    ranges = dialog.script_ranges(s)
    if entity is not None:
        own = set(entry_points(s)[entity_index(f, entity)])
        ranges = [(a, b) for a, b in ranges if a in own]
    for a, b in ranges:
        ins = dialog.disassemble(s, a, b) or []
        hits += [o for o in ins if s[o:o + len(before)] == before
                 and dialog.instruction_length(s, o) == len(before)]
    if len(hits) != 1:
        where = f" in {entity}'s scripts" if entity is not None else ""
        raise ValueError(f"{f.map_name}: anchor {before.hex(' ')} found {len(hits)} times{where} (want exactly 1)")
    return hits[0]


def load_party_model(f: FieldDat, entity: str, model: str) -> FieldDat:
    """Enable an existing actor's BCX on this map independently of the active party."""
    from .fieldmodel.psx import PARTY_FILES
    from .fieldmusic import OPCODES, entity_index, entry_points
    start = entry_points(f.script)[entity_index(f, entity)][0]
    section = f.sections[6]
    index = f.script[start + 1]
    record = 4 + 8 * index
    if (f.script[start] != OPCODES["CHAR"] or record + 8 > len(section)
            or PARTY_FILES.get(section[record + 7]) != model):
        raise ValueError(f"{f.map_name}: expected {model}.BCX on actor {entity}")
    raw = bytearray(f.raw)
    raw[len(raw) - len(section) + record + 5] = 1
    return FieldDat.parse(bytes(raw))


def apply(f: FieldDat, inserts: list[Insert]) -> FieldDat:
    """The map with its inserts (all anchors are found in the original map first)."""
    from .fieldmusic import insert
    for i in inserts:
        if i.load_model is not None:
            f = load_party_model(f, i.entity, i.load_model)
        instructions(i.code, jumps=True)
        instructions(i.before, jumps=True)
        if not i.replace:
            own_jumps(i.code)
    at = [anchor(f, i.before, i.entity) for i in inserts]
    swaps = [(o, i) for o, i in zip(at, inserts) if i.replace]
    if swaps:
        starts = set()
        for a, b in dialog.script_ranges(f.script):
            starts |= set(dialog.disassemble(f.script, a, b) or [])
        s = bytearray(f.script)
        for o, i in swaps:
            k = 0
            while k < len(i.code):
                t = dialog.jump_target(i.code, k)
                if t is not None and (t <= k or o + t not in starts):
                    raise ValueError(f"{f.map_name}: replace {i.code.hex(' ')}: the jump at byte {k} lands "
                                     f"at {o + t:#x}, not on an instruction after it")
                k += dialog.instruction_length(i.code, k)
            s[o:o + len(i.code)] = i.code
        f = f._rebuild(bytes(s))
    spots = [(o + (len(i.before) if i.after else 0), i.code, not i.after)
             for o, i in zip(at, inserts) if not i.replace]
    if not spots:
        return f
    new, _ = insert(f, spots)
    return new


def by_map(inserts: list[Insert]) -> dict[str, list[Insert]]:
    out: dict[str, list[Insert]] = {}
    for i in inserts:
        out.setdefault(i.map, []).append(i)
    return out

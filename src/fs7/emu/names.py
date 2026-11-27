"""Game names -> ids, for scenario files and the emu helpers.

A scenario says `items = {"Remedy" = 5}` or `materia = ["Shiva"]`; this
resolves those against the KERNEL text of the base disc (FF7's names) and of
the image under test (the mod's names, e.g. "B&W Cookie" for Remedy), so
either spelling works. Matching ignores case, spaces and punctuation.

Ids follow the savemap: inventory item ids are 9 bits (0-127 items, 128-255
weapons, 256-287 armor, 288-319 accessories); materia ids are KERNEL
section 23 indexes; spells are attack ids 0-53 (section 18).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .. import config, text

ITEM, WEAPON, ARMOR, ACCESSORY = 0, 128, 256, 288
SECTIONS = {"item": (19, ITEM), "weapon": (20, WEAPON), "armor": (21, ARMOR), "accessory": (22, ACCESSORY),
            "materia": (23, 0), "magic": (18, 0), "command": (17, 0)}
CHARACTERS = ["cloud", "barret", "tifa", "aeris", "red_xiii", "yuffie", "cait_sith", "vincent", "cid"]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


@dataclass
class Names:
    """name -> id per kind ("item", "weapon", ..., "character"), plus id ->
    display names (mod name first) for reports."""
    ids: dict[str, dict[str, int]] = field(default_factory=dict)
    shown: dict[str, dict[int, list[str]]] = field(default_factory=dict)

    def add(self, kind: str, name: str, ident: int) -> None:
        if not name or not name.strip():
            return
        self.ids.setdefault(kind, {}).setdefault(norm(name), ident)
        names = self.shown.setdefault(kind, {}).setdefault(ident, [])
        if name not in names:
            names.append(name)

    def id(self, kind: str, name: str | int) -> int:
        """`name` may be an FF7 or mod name, or a number (taken as the id)."""
        if isinstance(name, int):
            return name
        s = str(name).strip()
        if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", s):
            return int(s, 0)
        try:
            return self.ids[kind][norm(s)]
        except KeyError:
            close = [n for k, n in ((k, v[0]) for k, v in self.shown.get(kind, {}).items())
                     if norm(s)[:3] and norm(s)[:3] in norm(n)][:6]
            raise KeyError(f"unknown {kind} {name!r}" + (f" (close: {', '.join(close)})" if close else "")) from None

    def name(self, kind: str, ident: int) -> str:
        """Display name: 'Mod name (FF7 name)' when they differ."""
        names = self.shown.get(kind, {}).get(ident)
        if not names:
            return f"{kind} {ident}"
        return names[0] if len(names) == 1 else f"{names[0]} ({names[1]})"


def _kernel_names(path: Path) -> dict[int, list[str]]:
    from ..disc import Disc
    from ..kernel import Kernel, decoded_texts
    d = Disc.open(path)
    try:
        k = Kernel(d.read("INIT/KERNEL.BIN"))
    finally:
        d.close()
    return {sec: [text.decode(s, stop_at_end=False) for s in decoded_texts(k.sections[sec].raw)]
            for sec, _ in SECTIONS.values()}


@lru_cache(maxsize=4)
def load(image: str | None = None) -> Names:
    """Names from the base disc 1 and, if given, the image under test (its
    names win for display). Party members by FF7 key and cast name."""
    from ..limits import character_files
    from ..summons import SUMMONS
    out = Names()
    sources = []
    if image:
        p = Path(image).with_suffix(".bin")
        if p.exists():
            sources.append(p)
    base = config.base_bin(1)
    if config.readable(base):
        sources.append(base)
    for src in sources:                     # mod names first, then FF7's
        tables = _kernel_names(src)
        for kind, (sec, offset) in SECTIONS.items():
            for i, n in enumerate(tables.get(sec, [])):
                out.add(kind, n, offset + i)
    for s in SUMMONS:
        for n in (s.cameo, s.ff7, s.key):
            out.add("summon", n, s.index)
            out.add("materia", n, s.materia)
    try:
        cast = config.cast()
    except OSError:
        cast = {}
    for stem, key in character_files(cast).items():
        out.add("character", stem, CHARACTERS.index(key))
    for key, name in (cast.get("party") or {}).items():
        if key in CHARACTERS:
            out.add("character", name, CHARACTERS.index(key))
    return out


def inventory_id(names: Names, name: str | int) -> int:
    """An inventory id (item, weapon, armor or accessory) by name."""
    if isinstance(name, int) or re.fullmatch(r"0x[0-9a-fA-F]+|\d+", str(name).strip()):
        return names.id("item", name)
    for kind in ("item", "weapon", "armor", "accessory"):
        try:
            return names.id(kind, name)
        except KeyError:
            continue
    return names.id("item", name)   # raises with suggestions

"""Pet Peeves, Bits and the commands they give, from one table (T298): mod/text/peeves.toml -> everything that shows them.

    uv run python tools/peeves.py           # rewrite the text from mod/text/peeves.toml
    uv run python tools/peeves.py --check   # only say what is out of step (exit 1 if anything is)

Swapping a name is one line: change its `name` in mod/text/peeves.toml, run this, commit. It writes:

* mod/text/kernel: 23 / 15 (Pet Peeve names and help), 18 / 10 (Bits 0-97: magic, Cameo spells, Insults), 17 / 09
  (commands), 26 (Cameo banners) and 25 (the battle messages that name a command), for the ids in the table;
  every other block (the Snaps, items...) is left alone.
* mod/battle/peeves.toml: the enemy attacks that are a Bit (attack id = Bit id: an enemy casting Fire shows the Bit's
  name), except ids another mod/battle file names already (they must agree).
* mod/cast.toml: a block of [dialog.replace] swaps between two marker lines, so field and battle text that spells
  out a Pet Peeve's FF7 name ("Received "Fire" Materia!", the arena's prize list) shows the table's: quoted forms
  that occur in the text, plus each entry's `swap` words (whole-word, everywhere).
* mod/text/menus.toml: the materia term ([term], T311) in the field menu, the Material screens' heading and the
  shop tab; the cast sheet block prints it for FF7's Materia (and the mod's Materias) everywhere else.
* mod/text/field: a quoted old name of a materia ("Old" Materia, [Old] Materias, Got "Old"!) in an override, when its name
  changes. The names it renames from are the ones it last wrote ([applied] at the end of the table).
* docs/PEEVES.md: the review sheet (every name, its help, the alternatives).

Widths are measured in FF7's font (base disc 1) against the menus' limits below.
"""
from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TEXT = ROOT / "mod" / "text"
TABLE = TEXT / "peeves.toml"
KERNEL = TEXT / "kernel"
FIELD = TEXT / "field"
CAST = ROOT / "mod" / "cast.toml"
BATTLE = ROOT / "mod" / "battle" / "peeves.toml"
SHEET = ROOT / "docs" / "PEEVES.md"
DUMPS = ROOT / "work" / "assets" / "common"

SECTIONS = ("peeve", "bit", "command", "item", "cameo", "battle_text")
FILES = {  # section: (names file, help file)
    "peeve": ("23-materia-names.txt", "15-materia-help.txt"),
    "bit": ("18-magic-names.txt", "10-magic-help.txt"),
    "command": ("17-command-names.txt", "09-command-help.txt"),
    "item": ("19-item-names.txt", "11-item-help.txt"),
    "cameo": ("26-summon-attack-names.txt", None),
    "battle_text": ("25-battle-text.txt", None),
}
# Widest a name may be (px, FF7's font), from the menus that show it (seen in the emulator, T298; docs/PEEVES.md):
# commands 50 (the battle command window's columns are 52 px apart, and a one-column window ends there; FF7's widest
# is 50), Pet Peeves FF7's widest (Master Command), Cameo spells and Insults FF7's widest there (Knights of Round).
NAME_PX = {"peeve": 103, "bit": 97, "command": 50, "item": 97, "cameo": 111, "battle_text": 284}
# The battle Bit list (and the field Bit menu) is a fixed grid of three columns 78 px apart: FF7's order, row by row.
# The third column ends at the scroll bar (62 px of text); the first two may take 75 px before touching the next.
BIT_GRID = [0, 1, 2, 4, 5, 6, 7, 8, 3, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
            11, 12, 13, 9, 10, 14, 19, 20, 21, 15, 16, 17, 22, 23, 24, 25, 26, 18, 45, 46, 47, 48, 49, 50, 51, 53, 52]
BIT_COLUMN_PX = (75, 75, 62)
MAGIC_MENU_PX = max(BIT_COLUMN_PX)
HELP_PX = {"peeve": 322, "bit": 310, "command": 306, "item": 300}     # FF7's widest help line in each list
MIN_ALT, MAX_ALT = 4, 6

APPLIED = "\n# Written by tools/peeves.py: the Pet Peeve names the text carries now (what the next run renames from in\n# field overrides). Not for editing.\n[applied]\n"
BEGIN = "# -- Pet Peeves: written by tools/peeves.py from mod/text/peeves.toml (T298); swap names there, not here --\n"
END = "# -- end of the Pet Peeve swaps --\n"
REF = re.compile(r"\{(name|peeve|bit|command|item|cameo)(?:\.(\d+))?(\|lower)?\}")


# -- the table -------------------------------------------------------------------------------------

def table(text: str | None = None) -> dict[tuple[str, int], dict]:
    raw = tomllib.loads(text if text is not None else TABLE.read_text())
    out = {}
    for sec in SECTIONS:
        for k, v in raw.get(sec, {}).items():
            out[(sec, int(k))] = v
    return out


def applied(text: str | None = None) -> dict[int, str]:
    raw = tomllib.loads(text if text is not None else TABLE.read_text())
    return {int(k): v for k, v in raw.get("applied", {}).items()}


def term(text: str | None = None) -> dict[str, str]:
    """The materia term ([term] in the table): `one` ("Received "Mooch" Material!") and `many`."""
    raw = tomllib.loads(text if text is not None else TABLE.read_text())["term"]
    return {"one": raw["one"], "many": raw.get("many", raw["one"]),
            "menu": raw.get("menu", raw["one"])}


def categories() -> dict:
    """Player-facing color categories, shared by prose and the review sheet."""
    return tomllib.loads(TABLE.read_text()).get("category", {})


def with_term(s: str, tm: dict[str, str]) -> str:
    """The mod's text writes the term as FF7 does, Materia (and Materias where it means several): the player's."""
    s = re.sub(r"\bMaterias\b", tm["many"], s)
    return re.sub(r"\bMateria\b", tm["one"], s)


def resolve(t: dict) -> dict[tuple[str, int], dict]:
    """{key: {"name": ..., "help": ...}} with the {name} / {peeve.N} references filled in."""
    names: dict[tuple[str, int], str] = {}

    def name_of(key, seen=()):
        if key in names:
            return names[key]
        if key in seen:
            raise SystemExit(f"mod/text/peeves.toml: {key[0]}.{key[1]}: names refer to each other in a loop")
        names[key] = fill(t[key]["name"], key, lambda k: name_of(k, seen + (key,)))
        return names[key]

    def fill(s: str, key, get) -> str:
        def sub(m):
            ref = key if m.group(1) == "name" else (m.group(1), int(m.group(2)))
            if ref not in t:
                raise SystemExit(f"mod/text/peeves.toml: {key[0]}.{key[1]}: {m.group(0)} is not in the table")
            v = get(ref)
            return v.lower() if m.group(3) else v
        return REF.sub(sub, s)

    tm = term()
    out = {}
    for key, v in t.items():
        n = name_of(key)
        out[key] = {"name": n, "help": with_term(fill(v.get("help", ""), key, name_of), tm)}
    return out


def conditions() -> dict[str, str]:
    raw = tomllib.loads((TEXT / "conditions.toml").read_text())["condition"]
    return {k: v["name"] for k, v in raw.items()}


def bracketed(help_: str) -> set[str]:
    return {tok for m in re.finditer(r"\[([^\[\]\n]+)\]", help_) for tok in m.group(1).split("/")}


def problems(t: dict, r: dict, width=None) -> list[str]:
    out = []
    cond = conditions()
    for sec in SECTIONS:
        seen: dict[str, int] = {}
        for (s, i), v in t.items():
            if s != sec:
                continue
            where = f"{sec}.{i}"
            name = r[(s, i)]["name"]
            for f in ("ff7", "name"):
                if f not in v:
                    out.append(f"{where}: no {f}")
            if sec != "battle_text" and name in seen and sec != "command":
                out.append(f"{where}: {name!r} is also {sec}.{seen[name]}")
            seen.setdefault(name, i)
            if "keep" not in v and name == v.get("ff7") and sec != "battle_text":
                out.append(f"{where}: still FF7's {name!r}: rename it, or say why in keep = \"...\"")
            alts = v.get("alt", [])
            follows = REF.fullmatch(v.get("name", "")) is not None     # named after another entry: its alternatives
            if "keep" not in v and not follows and sec in ("peeve", "bit", "command", "item") \
                    and not MIN_ALT <= len(alts) <= MAX_ALT:
                out.append(f"{where}: {len(alts)} alternatives (the sheet wants {MIN_ALT}-{MAX_ALT})")
            for c in v.get("cond", []):
                if c not in cond:
                    out.append(f"{where}: cond {c!r} is not a mod/text/conditions.toml key")
                elif cond[c] not in bracketed(r[(s, i)]["help"]):
                    out.append(f"{where}: its help doesn't name [{cond[c]}] ({c})")
            if width is not None:
                out += _fit(sec, i, name, r[(s, i)]["help"], width)
    return out


TERM_PX = 64        # x294..357 inside the menu/heading box ending at x362 (T361 in-engine review)


def term_problems(tm: dict[str, str], width) -> list[str]:
    out = []
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", tm[key]) for key in ("one", "many", "menu")):
        out.append(f"[term]: {tm} must be plain words")
    if width(tm["menu"]) > TERM_PX:
        out.append(f"[term]: {tm['menu']!r} is {width(tm['menu'])} px; the field menu and the heading hold {TERM_PX}")
    if len("Stuff   " + tm["menu"]) > 19:
        out.append(f"[term]: the shop tab \"Stuff   {tm['menu']}\" is over the 19 characters its slot holds")
    return out


def _fit(sec, i, name, help_, width) -> list[str]:
    from fs7 import text
    out = []
    for what, s in (("name", name), ("help", help_)):
        try:
            text.encode(s)
        except Exception as e:  # noqa: BLE001
            out.append(f"{sec}.{i}: {what} {s!r} doesn't encode ({e})")
            return out
    limit = BIT_COLUMN_PX[BIT_GRID.index(i) % 3] if sec == "bit" and i in BIT_GRID else NAME_PX[sec]
    if width(name) > limit:
        out.append(f"{sec}.{i}: {name!r} is {width(name)} px, over the {limit} px its menu holds")
    if help_ and sec in HELP_PX and width(help_) > HELP_PX[sec]:
        out.append(f"{sec}.{i}: help {help_!r} is {width(help_)} px, over {HELP_PX[sec]} px")
    return out


def font_width():
    from fs7 import config, font
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        f = font.Font.from_disc(d)
    finally:
        d.close()
    return lambda s: max([w for page in font.measure(f, s) for w in page] + [0])


# -- kernel text -----------------------------------------------------------------------------------

def kernel(r: dict) -> dict[Path, str]:
    from fs7 import textfile
    out = {}
    for sec, (names_file, help_file) in FILES.items():
        for fname, field in ((names_file, "name"), (help_file, "help")):
            if fname is None:
                continue
            path = KERNEL / fname
            blocks = textfile.load(path) if path.exists() else {}
            for (s, i), v in r.items():
                if s != sec:
                    continue
                if v[field]:
                    blocks[i] = v[field]
                else:
                    blocks.pop(i, None)
            out[path] = _saved(path, blocks)
    return out


def _saved(path: Path, blocks: dict[int, str]) -> str:
    from fs7 import textfile
    header = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if textfile.HEADER.match(line):
                break
            header.append(line)
    while header and not header[-1].strip():
        header.pop()
    body = textfile.dumps(dict(sorted(blocks.items())))
    return ("\n".join(header) + "\n\n" if header else "") + body


# -- enemy casts -----------------------------------------------------------------------------------

def enemy_attacks() -> dict[int, str]:
    path = DUMPS / "battle" / "attacks.toml"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} is missing: run `make unpack` first")
    return {int(k, 16): v.get("name", "") for k, v in tomllib.loads(path.read_text())["attack"].items()}


def other_battle_names() -> dict[int, tuple[str, str]]:
    out = {}
    for p in sorted(BATTLE.parent.glob("*.toml")):
        if p == BATTLE or p.name.startswith("._"):
            continue
        for k, v in tomllib.loads(p.read_text()).get("attack", {}).items():
            if "name" in v:
                out[int(k, 16)] = (p.name, v["name"])
    return out


def battle(t: dict, r: dict) -> tuple[str, list[str]]:
    attacks, others = enemy_attacks(), other_battle_names()
    lines = ["# Enemy attacks that are a Bit (the attack id is the Bit's KERNEL id), named as the Bit: written by",
             "# tools/peeves.py from mod/text/peeves.toml (T298). Edit names in that table and battle artwork in mod/graphics/bits/.", ""]
    bad = []
    for (s, i), v in sorted(r.items()):
        if s != "bit" or i not in attacks or v["name"] == attacks[i] or "enemy" in t[(s, i)]:
            continue                        # `enemy = "why"`: enemies keep FF7's name for it (a full SCENE.BIN block)
        if i in others:
            if others[i][1] != v["name"]:
                bad.append(f"mod/battle/{others[i][0]} names attack {i:#06x} {others[i][1]!r}, the table {v['name']!r}")
            continue
        lines += [f"[attack.{i:#06x}]                  # {attacks[i]}", f"name = {_q(v['name'])}", ""]
    return "\n".join(lines).rstrip("\n") + "\n", bad


def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# -- cast swaps ------------------------------------------------------------------------------------

def corpus() -> str:
    parts = []
    for d in (DUMPS / "text" / "field", DUMPS / "text" / "battle", FIELD, TEXT / "battle"):
        if d.exists():
            parts += ["\n".join(ln for ln in p.read_text(errors="replace").splitlines() if not ln.startswith("# "))
                      for p in sorted(d.glob("*.txt")) if not p.name.startswith("._")]      # not the writers' notes
    if not parts or not (DUMPS / "text" / "field").exists():
        raise SystemExit("work/assets/common/text is missing: run `make unpack` first")
    return "\n".join(parts)


def swaps(t: dict, r: dict, text: str) -> dict[str, str]:
    tm = term()
    out: dict[str, str] = {"Materias": tm["many"], "Materia": tm["many"], "materia": tm["many"], "materias": tm["many"], "MATERIA": tm["menu"]}
    for article in ("a", "A", "one", "One", "each", "Each"):
        out[f"{article} Materia"] = f"{article} {tm['one']}"
    # FF7 treats materia as a mass noun; the replacement can be countable.
    # Match complete common phrases so pickups keep singular Coupon while
    # inventory warnings and stolen collections say Coupons. Longer names and
    # protected plot phrases still win in build.replace_words.
    phrases = {
        "any more": "any more", "anymore": "any more", "more": "more",
        "some": "some", "some new": "some new", "lots of": "lots of",
        "a lot of": "a lot of", "too much": "too many", "all the": "all the",
        "all of our": "all of our", "our": "our", "your": "your", "my": "my",
        "selling": "selling", "sellin'": "sellin'", "normal": "normal",
    }
    for before, after in phrases.items():
        for word in ("Materia", "materia"):
            for prefix in (before, before[0].upper() + before[1:]):
                target = after if prefix == before else after[0].upper() + after[1:]
                out[f"{prefix} {word}"] = f"{target} {tm['many']}"
    for owner in ("my", "My", "our", "Our", "your", "Your"):
        for word in ("Materia", "materia"):
            out[f"{owner} {word}'s been"] = f"{owner} {tm['many']} have been"
            out[f"{owner} {word}'s"] = f"{owner} {tm['many']} are"
            out[f"{owner} {word} is"] = f"{owner} {tm['many']} are"
    for c in categories().values():
        for prefix in c["ff7"]:
            for noun in ("Materia", "materia", "Materias", "materias"):
                out[f"{prefix} {noun}"] = c["name"]
    for (s, i), v in sorted(t.items()):
        if s != "peeve":
            continue
        name = r[(s, i)]["name"]
        spellings = list(dict.fromkeys([v["ff7"], name, *v.get("swap", [])]))
        for sp in spellings:
            forms = [f'{sp}" Materia', f'{sp}" materia']
            if v.get("unquoted"):
                forms += [f"{sp} Materia", f"{sp} materia"]
            for key in forms:
                if re.search(r"\b" + re.escape(key) + r"\b", text):
                    out[key] = key.replace(sp, name, 1).rsplit(" ", 1)[0] + " " + tm["one"]
        for sp in v.get("swap", []):
            if sp != name:
                out[sp] = name
    return out


def cast(sw: dict[str, str], items: dict[str, str] | None = None) -> str:
    text = CAST.read_text()
    for ff7, name in (items or {}).items():          # the hand-written item swaps ("Fire Fang" = "...") follow the table
        text = re.sub(rf'^({re.escape(_key(ff7))}\s*= )"[^"\n]*"', lambda m: m.group(1) + _q(name), text, count=1,
                      flags=re.M)
    block = BEGIN + "".join(f"{_key(k)} = {_key(v, bare=False)}\n" for k, v in sw.items()) + END
    if BEGIN in text:
        i, j = text.index(BEGIN), text.index(END) + len(END)
        return text[:i] + block + text[j:]
    anchor = "\n# Kept on purpose for now"
    i = text.index(anchor)
    return text[:i] + "\n" + block + text[i:]


def _key(k: str, bare: bool = True) -> str:
    if bare and re.fullmatch(r"[A-Za-z0-9_-]+", k):
        return k
    return f"'{k}'" if '"' in k and "'" not in k else _q(k)


# -- field overrides -------------------------------------------------------------------------------

def field(old: dict[int, str], r: dict) -> dict[Path, str]:
    names = {old[i]: r[("peeve", i)]["name"] for i in old if ("peeve", i) in r and old[i] != r[("peeve", i)]["name"]}
    out = {}
    if not names:
        return out
    # A bare "Junior Mint"! is usually a Phoenix Down. Explicit Coupon
    # pickups are unambiguous even when a summon and a consumable share a name.
    from fs7 import textfile
    items = set(textfile.load(KERNEL / "19-item-names.txt").values())
    items.update(textfile.load(DUMPS / "text/kernel/19-item-names.txt").values())
    pat = re.compile(r"""(["'\[])(""" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                     + r""")(["'\]])( ?(?:Materias?|Coupons?)|!)""")

    def renamed(match):
        opening, old_name, closing, ending = match.groups()
        if ending == "!" and old_name in items:
            return match.group()
        return opening + names[old_name] + closing + ending

    for p in sorted(FIELD.glob("*.txt")):
        if p.name.startswith("._"):
            continue
        s = p.read_text()
        new = pat.sub(renamed, s)
        if new != s:
            out[p] = new
    return out


MENU_KEYS = {"main": ("Materia", "{menu}"), "shop": ('"Item    Materia"', "Stuff   {menu}")}


def menus(tm: dict[str, str]) -> str:
    """mod/text/menus.toml with the term in the field menu (and the Pet Peeve screens' heading, which is the same
    label) and the shop's Stuff / term tab."""
    text = (TEXT / "menus.toml").read_text()
    for section, (key, value) in MENU_KEYS.items():
        head = f"[{section}.replace]\n"
        i = text.index(head)
        j = text.find("\n[", i + len(head))
        j = len(text) if j < 0 else j
        body = re.sub(rf'^{re.escape(key)} = ".*"$', f'{key} = {_q(value.format(**tm))}', text[i:j], count=1, flags=re.M)
        text = text[:i] + body + text[j:]
    return text


def with_applied(text: str, names: dict[int, str]) -> str:
    i = text.find(APPLIED)
    head = text if i < 0 else text[:i]
    return head.rstrip("\n") + "\n" + APPLIED + "".join(f"{k} = {_q(v)}\n" for k, v in sorted(names.items()))


# -- the review sheet ------------------------------------------------------------------------------

GROUPS = [
    ("green", lambda s, i: s == "peeve" and 49 <= i <= 73),
    ("Insults (Enemy Skills)", lambda s, i: s == "bit" and 72 <= i <= 95),
    ("red", lambda s, i: s == "peeve" and 74 <= i <= 90),
    ("yellow", lambda s, i: s == "peeve" and 36 <= i <= 48),
    ("purple", lambda s, i: s == "peeve" and i <= 21),
    ("blue", lambda s, i: s == "peeve" and 23 <= i <= 35),
    ("Battle and condition Stuff (items 8-61)", lambda s, i: s == "item"),
]


def sheet(t: dict, r: dict) -> str:
    def row(key, indent="", effects=False):
        v, rv = t[key], r[key]
        new = rv["name"] != v["ff7"] and "keep" not in v
        pick = f"**{rv['name']}**" if new else rv["name"]
        status = "new" if new else ("kept: " + v["keep"] if "keep" in v else "")
        alts = ", ".join(v.get("alt", [])) or "—"
        help_ = rv["help"].replace("|", "/") or "—"
        visual = (v.get("visual", "—") + " | ") if effects else ""
        return f"| {indent}{key[0]} {key[1]} | {v['ff7']} | {pick} | {help_} | {visual}{alts} | {status} |"

    head = ["| id | FF7 | applied | help line | alternatives | |", "| --- | --- | --- | --- | --- | --- |"]
    tm = term()
    alts = tomllib.loads(TABLE.read_text())["term"].get("alt", [])
    out = [f"# {tm['menu']} and Bits: the review sheet",
           "",
           "Generated from `mod/text/peeves.toml` by `tools/peeves.py`.",
           "The Coupon name and help line are what the player reads when equipping it.",
           "",
           "**To swap a name:** in `mod/text/peeves.toml`, change the entry's `name` (to an alternative below, or",
           "anything), run `uv run python tools/peeves.py`, commit. That rewrites the menus, help, enemy casts, field",
           "pickups and this sheet. Commands named after their materia follow it (Borrow is the Steal materia and",
           "the command). A Bit that causes a condition carries the condition's name in its help (`[Desk Nap]`); the",
           "condition names themselves are `mod/text/conditions.toml`'s.",
           "",
           f"**The term** (what the player calls materia; *Pet Peeve* until T311): **{tm['one']}**"
           + (f" (several: {tm['many']})" if tm["many"] != tm["one"] else "")
           + (f". Alternatives: {', '.join(alts)}" if alts else ". Selected by Mikola, 2026-11-15")
           + f". Swap: `[term]` `one` / `many` in the table, then the tool.",
           "",
           "Colors: " + "; ".join(f"{color}: **{c['name']}**" for color, c in categories().items()) + ".",
           "",
           "**Bold** = renamed. *kept* = an earlier name judged good, a system term, or settled elsewhere.",
           f"Fit (FF7's font, seen in the emulator): materia names at most {NAME_PX['peeve']} px; Bits "
           f"{BIT_COLUMN_PX[0]} px in the Bit list's first two columns and {BIT_COLUMN_PX[2]} px in the third "
           f"(Cure3, Resist, Regen, the tier-3 Bits, Silence, Berserk, Stop, Reflect, Death, Wall, Freeze, Flare, "
           f"Ultima); Cameo spells and Insults {NAME_PX['bit']} px; commands {NAME_PX['command']} px.",
           ""]
    done = set()
    colors = categories()
    for title, pick in GROUPS:
        effects = title in ("green", "red", "Insults (Enemy Skills)")
        group_head = head
        if effects:
            group_head = [head[0].replace("| alternatives", "| battle effect | alternatives"), head[1] + " --- |"]
        if title in colors:
            title = f"{title.capitalize()}: {colors[title]['name']}"
        out += [f"## {title}", ""] + group_head
        for key in sorted(k for k in t if pick(*k)):
            out.append(row(key, effects=effects))
            done.add(key)
            for b in t[key].get("bits", []):
                if ("bit", b) in t and ("bit", b) not in done:
                    out.append(row(("bit", b), "↳ ", effects=effects))
                    done.add(("bit", b))
            for c in t[key].get("commands", []):
                if ("command", c) in t and ("command", c) not in done:
                    out.append(row(("command", c), "↳ "))
                    done.add(("command", c))
        out.append("")
    rest = [k for k in sorted(t) if k not in done and k[0] in ("bit", "command")]
    if rest:
        out += ["## Other Bits and commands", ""] + head + [row(k) for k in rest] + [""]
    out += ["## Battle messages", "", "| id | FF7 | now |", "| --- | --- | --- |"]
    out += [f"| 25.{i} | {t[('battle_text', i)]['ff7']} | {r[('battle_text', i)]['name']} |"
            for (s, i) in sorted(t) if s == "battle_text"]
    out += ["", "## Left as they are", "",
            "* The Snaps (KERNEL 18 128-190) and the limit moves in 96-127 (Elaine's, Peterman's slots, Uncle Leo's",
            "  forms): the Snap rework, a separate decision.",
            "* The condition names (T287) and the Cameo guest stars and banners (§7.1): settled.",
            "* Coupon tutorials (JUNPB_2, MDS7_W2): hand-written offer stacking, Stamps and BOGO explanations.",
            "  Their spell names follow this table; their instructional prose lives in the field overrides.",
            "* The Bit menu's Added-Ability labels (All, 4x-B, Absorb MP, Steal as well...): mechanics labels.",
            ""]
    return "\n".join(out)


# -- run -------------------------------------------------------------------------------------------

def run(check: bool = False, log=print) -> list[str]:
    source = TABLE.read_text()
    t = table(source)
    r = resolve(t)
    width = font_width()
    bad = problems(t, r, width) + term_problems(term(source), width)
    battle_text, battle_bad = battle(t, r)
    bad += battle_bad
    if bad:
        raise SystemExit("mod/text/peeves.toml:\n  " + "\n  ".join(bad))
    old = applied(source) or _current_peeve_names()
    writes = dict(kernel(r))
    writes[BATTLE] = battle_text
    writes[CAST] = cast(swaps(t, r, corpus()), {t[k]["ff7"]: v["name"] for k, v in r.items() if k[0] == "item"})
    writes.update(field(old, r))
    writes[SHEET] = sheet(t, r)
    writes[TEXT / "menus.toml"] = menus(term(source))
    writes[TABLE] = with_applied(source, {i: v["name"] for (s, i), v in r.items() if s == "peeve"})
    changed = [p for p, s in writes.items() if not p.exists() or p.read_text() != s]
    if not check:
        for p in changed:
            p.write_text(writes[p])
    names = [str(p.relative_to(ROOT)) for p in changed]
    for n in names:
        log(("out of step: " if check else "rewrote ") + n)
    return names


def _current_peeve_names() -> dict[int, str]:
    from fs7 import textfile
    return textfile.load(KERNEL / FILES["peeve"][0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 if the text is out of step")
    a = ap.parse_args()
    changed = run(a.check)
    if a.check and changed:
        sys.exit(1)
    if not changed:
        print("in step with mod/text/peeves.toml")


if __name__ == "__main__":
    main()

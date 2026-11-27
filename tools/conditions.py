"""The status conditions' names in one place (T287): mod/text/conditions.toml -> the text that shows them.

    uv run python tools/conditions.py           # rewrite the text from mod/text/conditions.toml
    uv run python tools/conditions.py --check   # only say what is out of step (exit 1 if anything is)

Renaming a condition is one line: change its `name` (or `short`) in mod/text/conditions.toml, run this, commit.
It rewrites:

* mod/text/menus.toml: the Status screen's Effect page labels ([status]), the battle STATUS column ([battle_status],
  9 characters at most: `short` when the name is longer) and the magenta Fury / Sadness label beside LV ([main]).
  The Effect page holds 5 lines of labels (wrapped at 293 px, 6 px apart; measured in T193): the full names are
  used, and where they need more lines the longest names give way to their short forms until they fit (FF7's
  font, from base disc 1).
* every [Name] in square brackets in mod/text/kernel/*.txt and mod/text/field/*.txt (the help lines: "Cure [Drunk]",
  "[Desk Nap/Potato] on all foes"), in the help lines of mod/text/peeves.toml (T298: the Bits' table, which
  tools/peeves.py writes into the kernel text), and the headings of the Sector 7 tutorial's list of conditions
  (MDS7_W2 ## 40).

The names it replaces are the ones it last wrote, which it keeps at the end of conditions.toml ([applied]; not for
editing): running it twice changes nothing the second time, and two conditions may swap names in one run. Linked names (the item that cures a condition, the Bit that causes it) are ordinary
text: rename them by hand (docs/GAME_DESIGN.md §5 lists them).
"""
from __future__ import annotations

import argparse
import itertools
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "mod" / "text"
TABLE = TEXT / "conditions.toml"
MENUS = TEXT / "menus.toml"
TUTORIAL = TEXT / "field" / "MDS7_W2.txt"
TUTORIAL_BLOCK = 40
PEEVES = TEXT / "peeves.toml"                    # the Bits' table (T298): only its help = "..." lines carry [Names]
LINES, WRAP, GAP = 5, 293, 6                    # the Effect page: lines per list, wrap width (px), gap between labels
BATTLE_MAX = 9
BATTLE_KEY = {"Paralyzed": "Paralyze"}          # [battle_status] spells one FF7 label differently


def table(text: str | None = None) -> dict[str, dict]:
    """{FF7 label: {"name": ..., "short": ...}} in the Status screen's order."""
    raw = tomllib.loads(text if text is not None else TABLE.read_text())["condition"]
    return {k: {"name": v["name"], "short": v.get("short", v["name"])} for k, v in raw.items()}


APPLIED = "\n# Written by tools/conditions.py: the names the text carries now (what the next run renames from). Not for\n# editing.\n[applied]\n"


def applied(text: str | None = None) -> dict[str, str]:
    """{FF7 label: the full name the text has now}; the table's own names when it has no [applied] yet."""
    raw = tomllib.loads(text if text is not None else TABLE.read_text())
    return raw.get("applied") or {k: v["name"] for k, v in table(text).items()}


def with_applied(text: str, names: dict[str, str]) -> str:
    """conditions.toml's text with [applied] set to `names` (replacing what was there)."""
    i = text.find(APPLIED)
    head = text if i < 0 else text[:i]
    return head.rstrip("\n") + "\n" + APPLIED + "".join(f'{k} = "{v}"\n' for k, v in names.items())


def problems(t: dict[str, dict]) -> list[str]:
    out = []
    names = [v["name"] for v in t.values()]
    for n in sorted({n for n in names if names.count(n) > 1}):
        out.append(f"two conditions are called {n!r}")
    for k, v in t.items():
        for f in ("name", "short"):
            if not v[f] or "[" in v[f] or "]" in v[f] or "/" in v[f]:
                out.append(f"{k}: {f} {v[f]!r} (empty, or has [ ] /)")
        if k in battled() and len(battle_label(v)) > BATTLE_MAX:
            out.append(f"{k}: {v['name']!r} is over {BATTLE_MAX} characters: give it a short = \"...\" for the battle column")
    return out


def battled() -> set[str]:
    """The conditions with a label in the battle STATUS column (and Fury, Sadness: the label beside LV)."""
    labels = tomllib.loads(MENUS.read_text())["battle_status"]["labels"]
    back = {v: k for k, v in BATTLE_KEY.items()}
    return {back.get(x, x) for x in labels if x} | {"Fury", "Sadness"}


def battle_label(v: dict) -> str:
    return v["name"] if len(v["name"]) <= BATTLE_MAX else v["short"]


def page_lines(labels: list[str], width) -> list[list[str]]:
    lines, x = [], None
    for label in labels:
        w = width(label)
        if x is None or x + GAP + w > WRAP:
            lines.append([])
            x = w
        else:
            x += GAP + w
        lines[-1].append(label)
    return lines


def font_width():
    sys.path.insert(0, str(ROOT / "src"))
    from fs7 import config, font
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        f = font.Font.from_disc(d)
    finally:
        d.close()
    return lambda s: font.line_width(f, s)


def page_labels(t: dict[str, dict], width) -> dict[str, str]:
    """The Effect page's label for each condition: the full names, with as few short forms as make the list fit
    LINES lines (of those, the set that keeps the most text; then the first in the table's order)."""
    full = {k: v["name"] for k, v in t.items()}
    can = [k for k, v in t.items() if v["short"] != v["name"]]
    for n in range(len(can) + 1):
        best = None
        for few in itertools.combinations(can, n):
            out = dict(full, **{k: t[k]["short"] for k in few})
            labels = [out[k] for k in ordered(out)]
            if len(page_lines(labels, width)) <= LINES:
                kept = sum(width(x) for x in labels)
                if best is None or kept > best[0]:
                    best = (kept, out)
        if best:
            return best[1]
    raise SystemExit(f"the Effect page needs more than {LINES} lines even with every short form: shorten a name")


def ordered(labels: dict[str, str]) -> list[str]:
    menu = tomllib.loads(MENUS.read_text())["status"]["labels"]
    return [k for k in menu if k in labels]


# -- menus.toml -----------------------------------------------------------------------------------

def _set(text: str, section: str, key: str, value: str) -> str:
    """`key = "value"` in [section.replace] (the key added at the end of the section if missing)."""
    head = f"[{section}.replace]\n"
    i = text.index(head) + len(head)
    j = text.find("\n[", i)
    j = len(text) if j < 0 else j + 1
    body = text[i:j]
    q = f'"{key}"' if re.search(r"[^A-Za-z0-9_-]", key) else key
    line = f'{q} = "{value}"'
    pat = re.compile(rf'^{re.escape(q)} = ".*"$', re.M)
    body = pat.sub(line, body, count=1) if pat.search(body) else body.rstrip("\n") + "\n" + line + "\n" + ("\n" if j < len(text) else "")
    return text[:i] + body + text[j:]


def menus(t: dict[str, dict], width) -> str:
    text = MENUS.read_text()
    page = page_labels(t, width)
    for k in ordered(page):
        text = _set(text, "status", k, page[k])
    battle = tomllib.loads(text)["battle_status"]["labels"]
    for k, v in t.items():
        if BATTLE_KEY.get(k, k) in battle:
            text = _set(text, "battle_status", BATTLE_KEY.get(k, k), battle_label(v))
    for k in ("Fury", "Sadness"):
        text = _set(text, "main", k, battle_label(t[k]))
    return text


# -- the help lines and the tutorial ---------------------------------------------------------------

def renamed(old: dict[str, str], new: dict[str, dict]) -> dict[str, str]:
    return {old[k]: new[k]["name"] for k in new if k in old and old[k] != new[k]["name"]}


def rename_text(text: str, names: dict[str, str], tutorial: bool = False) -> str:
    """[A/B] tokens renamed (all at once: names may swap); the tutorial's list headings too."""
    def bracket(m):
        return "[" + "/".join(names.get(tok, tok) for tok in m.group(1).split("/")) + "]"
    text = re.sub(r"\[([^\[\]\n]+)\]", bracket, text)
    if tutorial:
        head = f"## {TUTORIAL_BLOCK}\n"
        i = text.index(head) + len(head)
        j = text.find("\n## ", i)
        j = len(text) if j < 0 else j
        block = text[i:j]
        block = re.sub(r"(^|\{NEW\})([^{}\n]+)$", lambda m: m.group(1) + names.get(m.group(2), m.group(2)), block, flags=re.M)
        text = text[:i] + block + text[j:]
    return text


def files() -> list[Path]:
    paths = sorted((TEXT / "kernel").glob("*.txt")) + sorted((TEXT / "field").glob("*.txt"))
    paths = [p for p in paths if not p.name.startswith("._")]        # AppleDouble files the NAS leaves
    return paths + ([PEEVES] if PEEVES.exists() else [])


def rename_peeves(text: str, names: dict[str, str]) -> str:
    """[Name] tokens renamed in the help lines of the Bits' table (not its section headers or lists)."""
    return re.sub(r"^help = .*$", lambda m: rename_text(m.group(0), names), text, flags=re.M)


def run(check: bool = False, log=print) -> list[str]:
    """Bring the text in step with conditions.toml; returns what was (or, with check, would be) changed."""
    source = TABLE.read_text()
    new = table(source)
    bad = problems(new)
    if bad:
        raise SystemExit("mod/text/conditions.toml: " + "; ".join(bad))
    names = renamed(applied(source), new)
    writes = []
    want = menus(new, font_width())
    if want != MENUS.read_text():
        writes.append((MENUS, want))
    for path in files():
        text = path.read_text()
        out = rename_peeves(text, names) if path == PEEVES else rename_text(text, names, tutorial=path == TUTORIAL)
        if out != text:
            writes.append((path, out))
    table_out = with_applied(source, {k: v["name"] for k, v in new.items()})
    if table_out != source:
        writes.append((TABLE, table_out))
    if not check:                           # everything computed first: a run that fails part way changes nothing
        for path, out in writes:
            path.write_text(out)
    changed = [str(p.relative_to(ROOT)) for p, _ in writes]
    for c in changed:
        log(("out of step: " if check else "rewrote ") + c)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 if the text is out of step")
    a = ap.parse_args()
    changed = run(a.check)
    if a.check and changed:
        sys.exit(1)
    if not changed:
        print("in step with mod/text/conditions.toml")


if __name__ == "__main__":
    main()

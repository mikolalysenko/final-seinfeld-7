"""Plain-text dialog files used by writers.

    # MD1STIN — comments before the first block are ignored
    ## 30
    “C'mon newcomer.
    {TAB}Follow me.”

    ## 31
    ...

Each block is `## <index>` followed by the string. Trailing blank lines are
dropped, so a string that really ends in a newline writes it as {NL}.
"""

from __future__ import annotations

import re
from pathlib import Path

HEADER = re.compile(r"^## (\d+)(?:\s.*)?$")


def dumps(strings: dict[int, str], title: str = "", notes: dict[int, str] | None = None) -> str:
    """`notes` go after the index on the header line (`## 31  shown in MD1_1`);
    the parser ignores them."""
    out = []
    if title:
        out.append("\n".join(f"# {line}" for line in title.splitlines()) + "\n")
    for idx, s in strings.items():
        body = s
        tail = len(body) - len(body.rstrip("\n"))
        body = body.rstrip("\n") + "{NL}" * tail
        note = f"  {notes[idx]}" if notes and notes.get(idx) else ""
        out.append(f"## {idx}{note}\n{body}\n")
    return "\n".join(out)


def loads(text: str) -> dict[int, str]:
    blocks: dict[int, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        m = HEADER.match(line)
        if m:
            idx = int(m.group(1))
            if idx in blocks:
                raise ValueError(f"string {idx} appears twice")
            current = blocks[idx] = []
        elif current is not None:
            current.append(line)
    return {i: "\n".join(lines).rstrip("\n") for i, lines in blocks.items()}


def load(path: Path) -> dict[int, str]:
    return loads(path.read_text(encoding="utf-8"))


def save(path: Path, strings: dict[int, str]) -> None:
    """Write overrides (sorted by index), keeping the file's leading comment
    lines (the writer's notes above the first block)."""
    header = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if HEADER.match(line):
                break
            header.append(line)
    while header and not header[-1].strip():
        header.pop()
    body = dumps(dict(sorted(strings.items())))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not strings and not header:
        path.unlink(missing_ok=True)
        return
    path.write_text(("\n".join(header) + "\n\n" if header else "") + body, encoding="utf-8")

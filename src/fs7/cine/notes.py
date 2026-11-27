"""Rework notes on cuts (docs/FMV.md "Consistency and rework"): "Jerry's knee bends backwards
f230-260", "redo plate". Small text, one file per movie:

    mod/movies/cine/<NAME>/notes.toml           in the repo: what agents and Mikola file through git
    $FS7_WORK/movies/<NAME>/cine/notes.toml     the inbox: what the studio (read-only checkout) adds

    [[note]]
    id = 3
    cut = "s01_hold"
    frames = [230, 260]          # optional
    text = "Jerry's knee bends backwards"
    who = "mikola"
    date = "2026-11-13 18:20:00"

A note is *open* until its cut is re-rendered after the note's date, then *to review*; marking the
cut reviewed (`fs7 cine reviewed NAME CUT`) removes its notes that are to review. `fs7 cine status`
and the studio show them beside the cut.
"""
from __future__ import annotations

import json
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .. import config
from .cuts import Cut, root

HEADER = ('# Rework notes on this movie\'s cuts (fs7 cine note / fs7 cine reviewed; docs/FMV.md "Consistency\n'
          '# and rework"). A note is open until its cut is re-rendered, then to review until marked reviewed.\n')


@dataclass
class Note:
    movie: str
    id: int
    cut: str
    text: str
    who: str = ""
    date: str = ""
    frames: list[int] | None = None
    inbox: bool = False

    def where(self) -> str:
        return f" f{self.frames[0]}-{self.frames[1]}" if self.frames else ""


def repo_file(movie: str, mod: Path | None = None) -> Path:
    return root(mod) / movie / "notes.toml"


def inbox_file(movie: str) -> Path:
    return config.WORK / "movies" / movie / "cine" / "notes.toml"


def _read(path: Path, movie: str, inbox: bool) -> list[Note]:
    if not path.exists():
        return []
    rows = tomllib.loads(path.read_text()).get("note", [])
    out = []
    for r in rows:
        fr = r.get("frames")
        out.append(Note(movie, int(r["id"]), str(r["cut"]), str(r["text"]), str(r.get("who", "")), str(r.get("date", "")),
                        [int(fr[0]), int(fr[-1])] if fr else None, inbox))
    return out


def read(movie: str, mod: Path | None = None) -> list[Note]:
    return _read(repo_file(movie, mod), movie, False) + _read(inbox_file(movie), movie, True)


def _write(path: Path, notes: list[Note]) -> None:
    if not notes:
        if path.exists():
            path.unlink()
        return
    q = lambda s: json.dumps(s, ensure_ascii=False)
    parts = [HEADER]
    for n in sorted(notes, key=lambda n: n.id):
        parts.append(f"\n[[note]]\nid = {n.id}\ncut = {q(n.cut)}\n" + (f"frames = [{n.frames[0]}, {n.frames[1]}]\n" if n.frames else "")
                     + f"text = {q(n.text)}\nwho = {q(n.who)}\ndate = {q(n.date)}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts))


def add(cut: Cut, text: str, who: str = "", frames: list[int] | None = None, inbox: bool = False,
        mod: Path | None = None) -> Note:
    have = read(cut.movie, mod)
    n = Note(cut.movie, max([x.id for x in have], default=0) + 1, cut.name, text.strip(), who,
             time.strftime("%Y-%m-%d %H:%M:%S"), frames, inbox)
    path = inbox_file(cut.movie) if inbox else repo_file(cut.movie, mod)
    _write(path, _read(path, cut.movie, inbox) + [n])
    return n


def state(n: Note, rendered: str | None) -> str:
    """open | to review (its cut was re-rendered after the note)."""
    return "to review" if rendered and rendered > n.date else "open"


def remove(movie: str, ids: set[int], mod: Path | None = None) -> list[Note]:
    gone = []
    for path, inbox in ((repo_file(movie, mod), False), (inbox_file(movie), True)):
        rows = _read(path, movie, inbox)
        keep = [n for n in rows if n.id not in ids]
        gone += [n for n in rows if n.id in ids]
        if len(keep) != len(rows):
            _write(path, keep)
    return gone

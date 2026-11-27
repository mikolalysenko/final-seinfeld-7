"""Cut files: `mod/movies/cine/<MOVIE>/<cut>.py`, read without running them.

Each has a literal `CUT = {...}` at the top level:

    CUT = {
        "shot": 3,                  # the movie's shot (the extraction's numbering)
        "frames": [155, 230],       # first and last movie frame, inclusive
        "note": "push in on Susan",
        "plate": {...},             # what is behind the cast (fs7.cine.plates)
        "fade_in": 0, "fade_out": 0,   # frames dissolved from / into what is under the cut
        "engine": "eevee", "samples": 32, "bloom": 0.0,
    }

and a `build(c)` that stages it (tools/cine/stage.py). Files whose name starts with `_` or
that have no CUT (poses.py, shared helpers) are not cuts. A module directly in
`mod/movies/cine/` is shared by several movies (the Final Package, `final_package.py`): cuts
import it by name, and a cut's digest follows the ones its folder imports.
"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import config


class CineError(RuntimeError):
    pass


@dataclass
class Cut:
    movie: str
    name: str
    path: Path
    shot: int
    first: int
    last: int
    note: str = ""
    plate: dict = field(default_factory=dict)
    fade_in: int = 0
    fade_out: int = 0
    engine: str = "eevee"
    samples: int = 32
    bloom: float = 0.0

    @property
    def frames(self) -> int:
        return self.last - self.first + 1

    def digest(self) -> str:
        """Changes when the cut or anything it shares with the movie's other cuts does."""
        h = hashlib.sha256(self.path.read_bytes())
        mine = [self.path]
        for p in sorted(self.path.parent.glob("*.py")):
            if p.name.startswith("."):          # macOS AppleDouble files the NAS leaves (._name.py)
                continue
            if p != self.path and read_cut_dict(p) is None:
                h.update(p.read_bytes())
                mine.append(p)
        side = self.path.with_suffix(".clean.json")         # a clean plate's spec beside the cut (fs7.cine.clean)
        if self.plate.get("clean") is True and side.exists():
            h.update(side.read_bytes())
        # modules shared by several movies (mod/movies/cine/<module>.py) that this one imports
        shared = self.path.parent.parent
        names = {m for p in mine for m in re.findall(r"^\s*(?:from|import)\s+(\w+)", p.read_text(), re.M)}
        for p in sorted(shared.glob("*.py")):
            if p.stem in names and not p.name.startswith("."):
                h.update(p.read_bytes())
        return h.hexdigest()[:16]


def root(mod: Path | None = None) -> Path:
    return (mod or config.MOD) / "movies" / "cine"


def read_cut_dict(path: Path) -> dict | None:
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as e:
        raise CineError(f"{path}: {e}") from None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CUT" for t in node.targets):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                raise CineError(f"{path}: CUT must be a literal dict (no names or calls)") from None
    return None


def load(path: Path, movie: str | None = None) -> Cut | None:
    d = read_cut_dict(path)
    if d is None:
        return None
    where = str(path)
    fr = d.get("frames")
    if not (isinstance(fr, (list, tuple)) and len(fr) == 2 and all(isinstance(x, int) for x in fr) and fr[0] <= fr[1]):
        raise CineError(f"{where}: CUT['frames'] must be [first, last] movie frames")
    if not isinstance(d.get("shot"), int):
        raise CineError(f"{where}: CUT['shot'] must be the movie's shot number")
    known = {"shot", "frames", "note", "plate", "fade_in", "fade_out", "engine", "samples", "bloom"}
    extra = set(d) - known
    if extra:
        raise CineError(f"{where}: unknown CUT keys {', '.join(sorted(extra))}")
    if d.get("engine", "eevee") not in ("eevee", "cycles"):
        raise CineError(f"{where}: engine must be eevee or cycles")
    return Cut((movie or path.parent.name).upper(), path.stem, path, d["shot"], fr[0], fr[1], str(d.get("note", "")),
               dict(d.get("plate") or {"ff7": True}), int(d.get("fade_in", 0)), int(d.get("fade_out", 0)),
               d.get("engine", "eevee"), int(d.get("samples", 32)), float(d.get("bloom", 0.0)))


def find(movie: str | None = None, mod: Path | None = None) -> list[Cut]:
    """Every cut (of one movie), in frame order."""
    out = []
    r = root(mod)
    for d in sorted(r.iterdir()) if r.exists() else []:
        if not d.is_dir() or (movie and d.name.upper() != movie.upper()):
            continue
        for p in sorted(d.glob("*.py")):
            if p.name.startswith(("_", ".")):     # helpers, and the NAS's ._name.py AppleDouble files
                continue
            c = load(p, d.name)
            if c:
                out.append(c)
    return sorted(out, key=lambda c: (c.movie, c.first, c.name))


def movies(mod: Path | None = None) -> list[str]:
    return sorted({c.movie for c in find(None, mod)})


def check(cut_list: list[Cut], shots: list[dict]) -> list[str]:
    """Cuts against the extraction's shot list: inside their shot, not overlapping each other
    beyond their dissolves."""
    problems = []
    by_shot = {s["shot"]: s for s in shots}
    for c in cut_list:
        s = by_shot.get(c.shot)
        if s is None:
            problems.append(f"{c.path}: {c.movie} has no shot {c.shot}")
        elif not (s["first"] <= c.first and c.last <= s["last"]):
            problems.append(f"{c.path}: f{c.first}-{c.last} is outside shot {c.shot} (f{s['first']}-{s['last']})")
    for a, b in zip(cut_list, cut_list[1:]):
        if a.movie == b.movie and b.first <= a.last - max(a.fade_out, b.fade_in):
            problems.append(f"{b.path}: starts at f{b.first}, inside {a.name} (to f{a.last}) by more than a dissolve")
    return problems


def resolve(value: str, base: Path) -> Path:
    """`work:rel` -> under $FS7_WORK; else relative to the cut's folder or the repo."""
    if value.startswith("work:"):
        return config.WORK / value[5:]
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    return (base / p) if (base / p).exists() else config.ROOT / p

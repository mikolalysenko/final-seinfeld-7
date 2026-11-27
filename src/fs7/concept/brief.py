"""Concept briefs as the runner reads them.

The briefs are T114's: one TOML per sheet in mod/concept/briefs/<id>.toml
(keyframes in mod/concept/briefs/keyframes/), schema in docs/ART.md. This
reader takes the fields the prompt needs and is lenient about the rest, so a
draft brief from a scratch folder (`--briefs DIR`) works the same way.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .. import config

KINDS = ("style", "character", "costume", "npc", "boss", "summon", "portrait", "prop", "logo", "keyframe")
CA_RE = re.compile(r"^(CA-\d\d)[A-Z]?(?:-|$)")


@dataclass
class Brief:
    id: str
    kind: str
    title: str = ""
    subject: str = ""
    priority: str = ""
    chapter: int | None = None
    assets: list[str] = field(default_factory=list)
    who: str = ""                     # people: which character of the show (named prompts, T117)
    description: str = ""
    costume: str = ""
    props: str = ""
    palette: str = ""
    templates: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    output: dict = field(default_factory=dict)
    acceptance: str = ""
    depends: list[str] = field(default_factory=list)
    hold: str = ""
    keep_ff7: bool = False
    movie: str = ""
    shot: int | None = None
    # keyframes/style frames: the FF7 frame key.png restyles when the shot's first frame is black or a star field,
    # as seconds into the movie (46.2) or a movie frame number ("f693"); frame_last the same for key_last.png
    frame: float | str | None = None
    frame_last: float | str | None = None
    # style line-ups: the brief ids shown side by side. Keyframes: who and what FF7's frame shows (people, bosses,
    # story objects), [] for nobody; None when the brief doesn't say (the runner falls back to its depends).
    # cast_last: the same for the frame key_last.png restyles (T142)
    cast: list[str] | None = None
    cast_last: list[str] | None = None
    text: list[str] = field(default_factory=list)   # logos: lettering to render verbatim
    path: Path | None = None

    @property
    def ca(self) -> str | None:
        """The docs/ART_PLAN.md concept id (CA-10-jerry -> CA-10)."""
        m = CA_RE.match(self.id)
        if m:
            return m.group(1)
        out = self.output.get("file") or self.output.get("sheet") or ""
        m = CA_RE.match(Path(str(out)).name)
        return m.group(1) if m else None


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (list, tuple)):
        return "; ".join(_text(x) for x in v if _text(x))
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_text(x)}" for k, x in v.items() if _text(x))
    return str(v)


def _list(v) -> list[str]:
    if v is None or v == "":
        return []
    if isinstance(v, str):
        return v.split()                 # space-separated, like a task's depends:
    return [str(x) for x in v]


FRAME_RE = re.compile(r"^f(\d+)$")


def frame_spec(v) -> float | str | None:
    """A brief's frame = value: seconds into the movie (a number) or a frame number ("f693"); else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and FRAME_RE.match(v.strip()):
        return v.strip()
    return None


def _cast(doc: dict, key: str) -> list[str] | None:
    return _list(doc[key]) if key in doc and doc[key] is not None else None


def parse(doc: dict, path: Path | None = None) -> Brief:
    bid = str(doc.get("id") or (path.stem if path else "")).strip()
    if not bid:
        raise ValueError(f"{path}: a brief needs an id")
    kind = str(doc.get("kind", "")).strip().lower()
    if kind not in KINDS:
        raise ValueError(f"{path or bid}: kind {kind!r} is not one of {', '.join(KINDS)}")
    out = doc.get("output") or {}
    if isinstance(out, str):
        out = {"spec": out}
    hold = doc.get("hold") or ""
    shot = doc.get("shot")
    return Brief(
        id=bid, kind=kind, title=_text(doc.get("title")), subject=_text(doc.get("subject")),
        priority=_text(doc.get("priority")), chapter=doc.get("chapter") if isinstance(doc.get("chapter"), int) else None,
        assets=_list(doc.get("assets")), who=_text(doc.get("who")), description=_text(doc.get("description")),
        costume=_text(doc.get("costume")),
        props=_text(doc.get("props")), palette=_text(doc.get("palette")), templates=_list(doc.get("templates")),
        references=_list(doc.get("references")), output=dict(out), acceptance=_text(doc.get("acceptance")),
        depends=_list(doc.get("depends")), hold=hold if isinstance(hold, str) else ("held" if hold else ""),
        keep_ff7=bool(doc.get("keep_ff7")), movie=_text(doc.get("movie")),
        shot=int(shot) if isinstance(shot, (int, str)) and str(shot).isdigit() else None,
        frame=frame_spec(doc.get("frame")), frame_last=frame_spec(doc.get("frame_last")),
        cast=_cast(doc, "cast"), cast_last=_cast(doc, "cast_last"),
        text=[str(t) for t in (doc.get("text") or [])] if not isinstance(doc.get("text"), str) else [doc["text"]],
        path=path)


def load_file(path: Path) -> Brief:
    with open(path, "rb") as f:
        return parse(tomllib.load(f), path)


def brief_dirs(extra: list[Path] | None = None, mod: Path | None = None) -> list[Path]:
    mod = mod or config.MOD
    return [*(extra or []), mod / "concept" / "briefs"]


def load_all(extra: list[Path] | None = None, mod: Path | None = None) -> dict[str, Brief]:
    """Every brief, by id. Folders given with --briefs come first and win on a
    clash (a scratch draft can stand in for a brief not landed yet)."""
    out: dict[str, Brief] = {}
    for d in brief_dirs(extra, mod):
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.toml")):
            b = load_file(p)
            out.setdefault(b.id, b)
    return out


def resolve(specs: list[str], extra: list[Path] | None = None, mod: Path | None = None) -> list[Brief]:
    """Brief ids, globs (CA-6*), or TOML paths -> briefs, in the order given."""
    import fnmatch
    every = None
    out: list[Brief] = []
    for s in specs:
        p = Path(s)
        if s.endswith(".toml") and p.exists():
            out.append(load_file(p))
            continue
        every = every if every is not None else load_all(extra, mod)
        hits = [b for k, b in every.items() if k == s] or [b for k, b in every.items() if fnmatch.fnmatch(k, s)]
        if not hits:
            raise KeyError(f"no brief {s!r} (looked in {', '.join(str(d) for d in brief_dirs(extra, mod))})")
        out += [b for b in hits if b not in out]
    return out

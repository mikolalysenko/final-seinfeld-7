"""Concept briefs (T114): what to draw or generate, one TOML file per item.

`mod/concept/briefs/<id>.toml` holds one concept sheet's brief (style bible,
a character, a costume, a boss, a summon, a prop, a logo);
`mod/concept/briefs/keyframes/KF-<MOVIE>-<NN>.toml` one movie shot's
keyframe. The schema, with the rules each field follows, is
`docs/ART.md` "Concept briefs"; the image runner (T115) builds its prompts
from these files, and the review board shows each brief on the concept (or
keyframe) stage of the assets it lists.

`fs7 check` runs `validate`: the schema, unique ids (= file stems), the
review-board asset ids, the T094 template keys, the reference files, the
dependencies, coverage (every model, summon, portrait and UI asset on the
board, and every movie whose storyboard changes its picture, has a brief or
a keep-FF7 note) and `lint_text` on every text field.

`lint_text` is the likeness and branding guard, shared with the runner's
prompt builder. Since 2026-11-07 (GAME_DESIGN §9.14-9.16) briefs and prompts
may name the show (Seinfeld) and its characters (Kramer, George Costanza,
Newman, Jackie Chiles; `who` says which character a brief draws), so the cast
read as recognisable caricatures of the show's characters. Still refused: the
performers' names (and a character's full name where it is also the
performer's: "Jerry Seinfeld"; write "Jerry"), real public figures who are not
characters in this mod (Steinbrenner is never shown), "looks like" /
"in the style of <person>" phrasing, "photo of" and "photorealistic". The
names live here, in code, so the briefs themselves never contain them. The
game's own title (FINAL SEINFELD VII) is always allowed.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import config

BRIEFS_DIR = "concept/briefs"       # under mod/
KINDS = ("style", "character", "costume", "npc", "boss", "summon", "portrait", "prop", "logo", "keyframe")
PRIORITIES = ("P1", "P2", "P3")
ID = re.compile(r"^(CA-\d\d[A-Z]?-[a-z0-9][a-z0-9-]*|KF-[A-Z0-9_]+-\d\d)$")

# field -> (type, required for a brief that is generated). keep_ff7 / hold briefs need only the
# identity fields, a title and their reason.
FIELDS: dict[str, tuple[type | tuple, bool]] = {
    "id": (str, True),
    "subject": (str, True),         # board subject (jerry, summon/shiva, muffin-stumper) or an object key (final-package)
    "kind": (str, True),            # KINDS
    "priority": (str, True),        # P1 | P2 | P3 (docs/ART_PLAN.md)
    "chapter": (int, False),        # first appearance (docs/STORY.md); none = optional or everywhere
    "assets": (list, True),         # review-board asset ids this brief serves ([] for style, props, NPCs off the board)
    "title": (str, True),
    "description": (str, True),     # traits only: build, hair, clothes, posture, props, attitude; never a real name
    "costume": (str, False),
    "props": (list, False),
    "palette": (str, False),
    "templates": (list, False),     # T094 keys: field-CLOUD, battle-ENEMY022, summon-shiva, shot-EARITHDD-05
    "who": (str, False),            # people: which character of the show this is, by character name (never the
                                    # performer), e.g. "Kramer, Jerry's tall wild-haired neighbour in the 1990s sitcom Seinfeld"
    "references": (list, False),    # files under references/ (T060), freely licensed, credited in NOTICE.md
    "look_for": (list, False),      # references still wanted (T060 collects them, then they move to references)
    "output": (str, True),          # what the sheet holds: views, sizes, where it goes
    "acceptance": (list, True),     # what a reviewer checks before approving
    "depends": (list, False),       # brief ids that must be approved first
    "notes": (str, False),
    "keep_ff7": (bool, False),      # true: FF7's art stays, nothing to generate (reason says why)
    "hold": (str, False),           # in scope but not generated yet: why (a decision, existing art)
    "reason": (str, False),         # why keep_ff7
    "movie": (str, False),          # keyframes: the movie (mod/movies/storyboard/<movie>.md)
    "shot": (int, False),           # keyframes: the shot number (## shot N)
    # keyframes (T142): who and what FF7's frame shows, as brief ids ([] = nobody); the runner restyles exactly
    # these. cast_last: the same for the shot's last frame (key_last.png, long and loop shots)
    "cast": (list, False),
    "cast_last": (list, False),
    # keyframes: the FF7 frame to restyle when the shot's first (last) frame is black or a star field: seconds
    # into the movie (46.2) or a frame number ("f693")
    "frame": ((int, float, str), False),
    "frame_last": ((int, float, str), False),
}
TEXT_FIELDS = ("title", "who", "description", "costume", "props", "palette", "output", "acceptance", "notes", "hold",
               "reason", "look_for")
# board asset kinds a brief (or a keep-FF7 note) must cover; shots are covered per movie
COVERED_KINDS = ("field-model", "battle-model", "summon", "portrait", "image")

# -- the likeness and branding guard ------------------------------------------------------
# The show's performers (main, recurring and the guest roles the mod re-casts), the real people the
# show mentions or shows who are not characters in this mod, and artists whose style a prompt might
# borrow. Full names match case-insensitively anywhere; BARE names match as whole words. The show's
# characters are not here: briefs and prompts may name them (GAME_DESIGN §9.15). "Jerry Seinfeld" is a
# character's full name too, but it is also the performer's: write "Jerry" (and the show, Seinfeld).
REAL_NAMES = (
    # the show's cast
    "Jerry Seinfeld", "Jason Alexander", "Julia Louis-Dreyfus", "Michael Richards", "Wayne Knight",
    "Jerry Stiller", "Estelle Harris", "Barney Martin", "Phil Bruns", "Liz Sheridan", "Len Lesser",
    "John O'Hurley", "Heidi Swedberg", "Patrick Warburton", "Richard Herd", "Ian Abercrombie", "Larry Thomas",
    "Phil Morris", "Philip Baker Hall", "Danny Woodburn", "Brian George", "Steve Hytner", "Bryan Cranston",
    "Peter Crombie", "Warren Frost", "Grace Zabriskie", "Richard Fancy", "Daniel von Bargen", "Sandy Baron",
    "Lawrence Tierney", "Sheree North", "Reni Santoni", "Mark Metcalf", "Bob Balaban", "Peter Keleghan",
    "Matt McCoy", "Brenda Strong", "Teri Hatcher", "Anthony Starke", "Ping Wu", "Bill Erwin", "Wendel Meldrum",
    "Judge Reinhold", "Jon Hayman", "Jennifer Coolidge", "Lee Bear", "Larry David", "Larry Hankin",
    "Kenny Kramer", "Jon Favreau", "Debra Messing", "Sarah Silverman", "Bob Odenkirk",
    # real people the show names or shows
    "George Steinbrenner", "Merv Griffin", "Keith Hernandez", "Jon Voight", "Marisa Tomei", "Bette Midler",
    "Johnnie Cochran", "Raquel Welch", "Geraldo Rivera", "Regis Philbin", "Kathie Lee Gifford", "Corbin Bernsen",
    "Danny Tartabull", "Derek Jeter", "Bernie Williams", "Paul O'Neill", "Buck Showalter", "Joe DiMaggio",
    "Mickey Mantle", "John Peterman",           # the catalogue's real founder; the character J. Peterman is fine
    # artists whose style a prompt must not borrow
    "Tetsuya Nomura", "Yoshitaka Amano", "Akira Toriyama", "Al Hirschfeld", "Hirschfeld",
)
BARE_NAMES = ("Steinbrenner", "Merv", "Louis-Dreyfus", "Swedberg", "O'Hurley", "Zabriskie", "Nomura", "Amano",
              "Stiller", "Warburton", "Hytner", "Woodburn", "Cranston", "Odenkirk", "Abercrombie")
# The game's own title: its lettering contains the show's name and is always allowed (T117).
TITLE = re.compile(r"\bFINAL\s+SEINFELD\s+VII\b", re.I)
NEVER = (  # no real postal agency appears (docs/GAME_DESIGN.md §3)
    "United States Postal Service", "U.S. Postal Service", "US Postal Service", "USPS",
)
LIKENESS = (
    (re.compile(r"\blooks?\s+(?:just\s+|exactly\s+|a\s+lot\s+|a\s+bit\s+)?like\b", re.I), "'looks like'"),
    (re.compile(r"\blook-?alikes?\b", re.I), "'lookalike'"),
    (re.compile(r"\bresembl(?:e|es|ed|ing|ance)\b", re.I), "'resembles'"),
    (re.compile(r"\blikeness\s+(?:of|to)\b", re.I), "'likeness of'"),
    (re.compile(r"\b(?:played|portrayed)\s+by\b", re.I), "'played by'"),
    (re.compile(r"\bphoto(?:graph)?s?\s+of\b", re.I), "'photo of'"),
    (re.compile(r"\bphoto[- ]?real(?:istic|ism)?\b|\bhyper-?real(?:istic|ism)?\b", re.I), "'photorealistic'"),
    (re.compile(r"\b(?:head\s?shots?|publicity\s+(?:photo|still|shot)s?|(?:actor|cast)\s+photos?)\b", re.I),
     "an actor photo"),
    (re.compile(r"\bin\s+the\s+style\s+of\s+(?!FF7|Final Fantasy|the PS1|PS1|PlayStation|the 1990s|1990s|"
                r"CA-\d|the style bible|our|this mod|the mod)", re.I), "'in the style of' (only FF7/PS1/the "
                                                                          "style bible)"),
)
# real products and makers: a brief may name one (the show's in-jokes are text), but then it must say
# the art is generic/unbranded (no logos, packaging or trade dress, docs/GAME_DESIGN.md §9.3)
BRANDS = re.compile(r"\b(Junior Mints?|Jujyfruits?|Pez|Snapple|Bosco|Ovaltine|Drake's|Kenny Rogers|Yoo-hoo|Twix|"
                    r"Snickers|Chunky|Saab|Mercedes|Cadillac|Yankees|Mets|Pepsi|Coca-Cola|Coke|Gore-Tex|Kit Kat|"
                    r"Oh Henry|Clark Bar|FedEx|UPS|Tupperware|Rolex|Nike|Converse|Jordache|Häagen-Dazs)\b")
UNBRANDED = re.compile(r"\b(unbranded|generic|no logos?|no lettering|no packaging)\b", re.I)


class BriefError(ValueError):
    pass


@dataclass
class Brief:
    id: str
    subject: str
    kind: str
    priority: str
    title: str
    path: str                                         # mod-relative
    assets: list[str] = field(default_factory=list)
    chapter: int | None = None
    who: str = ""
    description: str = ""
    costume: str = ""
    props: list[str] = field(default_factory=list)
    palette: str = ""
    templates: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    look_for: list[str] = field(default_factory=list)
    output: str = ""
    acceptance: list[str] = field(default_factory=list)
    depends: list[str] = field(default_factory=list)
    notes: str = ""
    keep_ff7: bool = False
    hold: str = ""
    reason: str = ""
    movie: str = ""
    shot: int | None = None
    cast: list[str] | None = None
    cast_last: list[str] | None = None
    frame: float | str | None = None
    frame_last: float | str | None = None

    @property
    def ca(self) -> str | None:
        """The docs/ART_PLAN.md concept id (CA-10, CA-48E -> CA-48), None for keyframes."""
        m = re.match(r"^(CA-\d\d)[A-Z]?-", self.id)
        return m.group(1) if m else None

    @property
    def generate(self) -> bool:
        """Something to draw now (not keep-FF7, not on hold)."""
        return not self.keep_ff7 and not self.hold

    def summary(self) -> dict:
        """What the board shows (the concept and keyframe stages' info["briefs"] in the detail view)."""
        return {"id": self.id, "subject": self.subject, "kind": self.kind, "priority": self.priority,
                "chapter": self.chapter, "title": self.title, "file": self.path, "who": self.who,
                "description": self.description,
                "costume": self.costume, "props": self.props, "palette": self.palette, "templates": self.templates,
                "references": self.references, "look_for": self.look_for, "output": self.output,
                "acceptance": self.acceptance, "depends": self.depends, "notes": self.notes,
                "keep_ff7": self.keep_ff7, "hold": self.hold, "reason": self.reason, "movie": self.movie,
                "shot": self.shot, "cast": self.cast, "cast_last": self.cast_last, "frame": self.frame,
                "frame_last": self.frame_last}

    def text(self) -> str:
        """Every text field, for the lint (and the runner's prompt)."""
        parts = []
        for f in TEXT_FIELDS:
            v = getattr(self, f)
            parts += v if isinstance(v, list) else [v]
        return "\n".join(str(p) for p in parts if p)


def root(mod: Path | None = None) -> Path:
    return (mod or config.MOD) / BRIEFS_DIR


def files(mod: Path | None = None) -> list[Path]:
    r = root(mod)
    return sorted(r.rglob("*.toml")) if r.is_dir() else []


def parse(path: Path, mod: Path | None = None) -> tuple[Brief | None, list[str]]:
    """One brief file -> (Brief or None, schema problems)."""
    mod = mod or config.MOD
    rel = path.relative_to(mod).as_posix() if path.is_relative_to(mod) else str(path)
    try:
        doc = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return None, [f"{rel}: {e}"]
    problems = []
    for k in doc:
        if k not in FIELDS:
            problems.append(f"{rel}: unknown field {k!r} (fields: docs/ART.md 'Concept briefs')")
    off = bool(doc.get("keep_ff7")) or bool(doc.get("hold"))
    for k, (typ, required) in FIELDS.items():
        if k not in doc:
            if required and (not off or k in ("id", "subject", "kind", "priority", "title", "assets")):
                problems.append(f"{rel}: missing {k!r}")
            continue
        v = doc[k]
        if (typ is int or isinstance(typ, tuple)) and isinstance(v, bool) or not isinstance(v, typ):
            name = typ.__name__ if isinstance(typ, type) else " or ".join(t.__name__ for t in typ)
            problems.append(f"{rel}: {k} must be {name}, not {type(v).__name__}")
        elif typ is list and not all(isinstance(x, str) for x in v):
            problems.append(f"{rel}: {k} must be a list of strings")
    if problems:
        return None, problems
    b = Brief(path=rel, **{k: v for k, v in doc.items()})
    if b.id != path.stem:
        problems.append(f"{rel}: id {b.id!r} must equal the file name ({path.stem})")
    if not ID.match(b.id):
        problems.append(f"{rel}: id {b.id!r} must be CA-NN-<slug> (CA-48E-<slug>) or KF-<MOVIE>-<NN>")
    if b.kind not in KINDS:
        problems.append(f"{rel}: kind {b.kind!r} is not one of {', '.join(KINDS)}")
    if b.priority not in PRIORITIES:
        problems.append(f"{rel}: priority {b.priority!r} is not one of {', '.join(PRIORITIES)}")
    if b.keep_ff7 and not b.reason:
        problems.append(f"{rel}: keep_ff7 needs a reason")
    if b.kind == "keyframe":
        if not b.movie or b.shot is None:
            problems.append(f"{rel}: a keyframe brief needs movie and shot")
        elif b.id != f"KF-{b.movie}-{b.shot:02d}":
            problems.append(f"{rel}: a keyframe's id is KF-{b.movie}-{b.shot:02d}")
    elif b.id.startswith("KF-"):
        problems.append(f"{rel}: KF- ids are for keyframes")
    for k in ("frame", "frame_last"):
        v = getattr(b, k)
        if isinstance(v, str) and not re.fullmatch(r"f\d+", v.strip()):
            problems.append(f"{rel}: {k} = {v!r}: seconds into the movie (46.2) or a frame number (\"f693\")")
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
            problems.append(f"{rel}: {k} must not be negative")
    for k in ("cast", "cast_last", "frame", "frame_last"):
        if getattr(b, k) is not None and b.kind not in ("keyframe", "style"):
            problems.append(f"{rel}: {k} is for keyframe briefs")
    if b.description and len(b.description) > 2500:
        problems.append(f"{rel}: description is {len(b.description)} characters; keep it under 2500 (it is a "
                        "prompt, not a script)")
    return b, problems


def load(mod: Path | None = None, strict: bool = False) -> list[Brief]:
    """Every brief that parses (strict: raise on the first schema problem)."""
    out = []
    for p in files(mod):
        b, problems = parse(p, mod)
        if problems and strict:
            raise BriefError("; ".join(problems))
        if b is not None:
            out.append(b)
    return out


def lint_text(text: str) -> list[str]:
    """Likeness and branding problems in a piece of text (a brief field or a prompt)."""
    hits = []
    text = TITLE.sub("the game's title", text)
    low = text.lower()
    for name in REAL_NAMES + NEVER:
        if re.search(r"(?<![\w'-])" + re.escape(name.lower()) + r"(?![\w'-])", low):
            hits.append(f"names a real person or agency ({name}): describe traits instead")
    for name in BARE_NAMES:
        if re.search(r"(?<![\w'-])" + re.escape(name) + r"(?![\w'-])", text):
            hits.append(f"names a real person ({name}): describe traits instead")
    for rx, what in LIKENESS:
        m = rx.search(text)
        if m:
            hits.append(f"likeness phrasing {what}: {text[max(0, m.start() - 30):m.end() + 30]!r}")
    brands = sorted({m.group(1) for m in BRANDS.finditer(text)})
    if brands and not UNBRANDED.search(text):
        hits.append(f"names a real product ({', '.join(brands)}) without saying the art is generic/unbranded")
    return hits


def by_asset(briefs: list[Brief]) -> dict[str, list[Brief]]:
    out: dict[str, list[Brief]] = {}
    for b in briefs:
        for a in b.assets:
            out.setdefault(a, []).append(b)
    return out


def picture_changes(mod: Path, movie: str) -> bool | None:
    """Does the storyboard's Picture: line change anything? (None: no Picture line.)"""
    p = mod / "movies" / "storyboard" / f"{movie}.md"
    try:
        m = re.search(r"^Picture:\s*(\S+)", p.read_text(), re.M)
    except OSError:
        return None
    return None if m is None else not m.group(1).lower().startswith("keep")


def validate(mod: Path | None = None, root_dir: Path | None = None, assets=None) -> tuple[list[str], list[str]]:
    """(problems, warnings) for every brief: schema, ids, board assets, template keys, references,
    dependencies, the lint, and coverage of the board."""
    mod = mod or config.MOD
    root_dir = root_dir or config.ROOT
    problems: list[str] = []
    warnings: list[str] = []
    briefs = []
    for p in files(mod):
        b, ps = parse(p, mod)
        problems += ps
        if b is not None:
            briefs.append(b)
    if not briefs:
        return problems, warnings
    from . import review, templates
    inv = {a.id: a for a in (assets if assets is not None else review.inventory(mod))}
    keys = set()
    for a in inv.values():
        keys.update(k.lower() for k in templates.keys_for(a))
    shots = {(a.view["shot"]["movie"], a.view["shot"]["shot"]) for a in inv.values() if a.kind == "shot"}
    ids: dict[str, str] = {}
    for b in briefs:
        if b.id in ids:
            problems.append(f"{b.path}: duplicate id {b.id} (also {ids[b.id]})")
        ids[b.id] = b.path
    for b in briefs:
        where = b.path
        for aid in b.assets:
            if aid not in inv:
                problems.append(f"{where}: no review-board asset {aid!r} (fs7 review list --all --shots)")
        for k in b.templates:
            m = templates.SHOT.fullmatch(k)
            if m:
                ok = (m.group(1).upper(), int(m.group(2))) in shots
            else:
                try:
                    ok = templates.canonical(k).lower() in keys
                except KeyError:
                    ok = False
            if not ok:
                problems.append(f"{where}: template key {k!r} is not a T094 key of a board asset "
                                "(field-/battle-/summon-/portrait-/naming-/movie-<NAME>, shot-<MOVIE>-NN)")
        for r in b.references:
            if not r.startswith("references/") or not (root_dir / r).is_file():
                problems.append(f"{where}: reference {r!r} is not a file under references/ (T060; wishes go in "
                                "look_for)")
        for d in b.depends:
            if d not in ids:
                problems.append(f"{where}: depends on unknown brief {d!r}")
            elif d == b.id:
                problems.append(f"{where}: depends on itself")
        for k in ("cast", "cast_last"):
            for d in getattr(b, k) or []:
                if d not in ids:
                    problems.append(f"{where}: {k} names unknown brief {d!r}")
        if b.kind == "keyframe" and b.movie:
            if (b.movie, b.shot) not in shots:
                problems.append(f"{where}: {b.movie} has no shot {b.shot} on the board")
            elif f"movie/{b.movie}/shot{b.shot:02d}" not in b.assets:
                problems.append(f"{where}: a keyframe lists its shot asset movie/{b.movie}/shot{b.shot:02d}")
        for hit in lint_text(b.text() + "\n" + b.id + "\n" + b.subject):
            problems.append(f"{where}: {hit}")
    problems += _cycles(briefs)
    warnings += coverage(briefs, inv, mod)
    if plan_in_sync(briefs, root_dir / "docs" / "ART_PLAN.md") is False:
        warnings.append("briefs: docs/ART_PLAN.md §3 is out of date with the briefs: "
                        "uv run python -m fs7.briefs --write-plan")
    return problems, warnings


def coverage(briefs: list[Brief], inv: dict, mod: Path) -> list[str]:
    """Board assets no brief covers: every model, summon, portrait and UI asset, and every movie whose
    storyboard changes the picture (warnings: a new asset or storyboard shouldn't block other streams)."""
    out = []
    covered = by_asset(briefs)
    # the named cast's map models (T089, fieldmodel/cast.py) are drawn from their character's sheet: a brief
    # with that subject covers them unless one lists them itself
    subjects = {b.subject for b in briefs if b.kind != "keyframe"}
    for a in inv.values():
        if a.kind == "field-model" and a.view.get("model", {}).get("instances") and a.subject in subjects:
            continue
        if a.kind in COVERED_KINDS and a.id not in covered:
            out.append(f"briefs: no brief or keep-FF7 note covers {a.id} ({a.title}); add it to a brief's assets")
    movies = {b.movie for b in briefs if b.kind == "keyframe"} | {a.split("/")[1] for b in briefs
                                                                    for a in b.assets if a.startswith("movie/")}
    for a in inv.values():
        if a.kind == "movie" and picture_changes(mod, a.view["movie"]["name"]) and \
                a.view["movie"]["name"] not in movies:
            out.append(f"briefs: {a.id}'s storyboard changes the picture, but no keyframe brief "
                       f"(KF-{a.view['movie']['name']}-NN) or keep-FF7 note covers it")
    return out


def _cycles(briefs: list[Brief]) -> list[str]:
    deps = {b.id: [d for d in b.depends] for b in briefs}
    state: dict[str, int] = {}
    out: list[str] = []

    def visit(n: str, path: list[str]) -> None:
        if state.get(n) == 2 or n not in deps:
            return
        if state.get(n) == 1:
            out.append(f"briefs depend on each other in a cycle: {' -> '.join(path[path.index(n):] + [n])}")
            return
        state[n] = 1
        for d in deps[n]:
            visit(d, path + [n])
        state[n] = 2

    for n in deps:
        visit(n, [])
    return out


def order(briefs: list[Brief]) -> list[Brief]:
    """Generation order: priority, then dependencies first, then id."""
    by = {b.id: b for b in briefs}
    done: set[str] = set()
    out: list[Brief] = []

    def add(b: Brief, seen: frozenset = frozenset()) -> None:
        if b.id in done or b.id in seen:
            return
        for d in b.depends:
            if d in by:
                add(by[d], seen | {b.id})
        done.add(b.id)
        out.append(b)

    for b in sorted(briefs, key=lambda b: (b.priority, b.kind == "keyframe", b.id)):
        add(b)
    return out


# -- docs/ART_PLAN.md §3, generated from the briefs ------------------------------------------
PLAN_BEGIN = "<!-- briefs:begin (generated: uv run python -m fs7.briefs --write-plan) -->"
PLAN_END = "<!-- briefs:end -->"
SECTIONS = (  # (title, first CA number, last CA number, intro)
    ("A. Foundation: style bible, line-up, palette, logo and sign kit, FMV style frames", 1, 9,
     "First; everything else follows the style bible (CA-01)."),
    ("B. Party", 10, 19, "Each sheet: field and battle turnarounds over FF7's templates, a face sheet at "
                         "texture scale, colour blocks; weapon families (one base design, four tier "
                         "recolours) and costume variants as their own briefs."),
    ("C. Named cast and critical NPCs", 20, 29, "Field proportions (battle too where they fight). NPCs whose "
                                                "FF7 field model is not on the board yet still get a sheet."),
    ("D. Crowds and uniforms", 30, 39, "Crowds, troops and townsfolk stay FF7's (GAME_DESIGN §9.9); the STAND-UP "
                                       "uniform is for the named characters who wear it."),
    ("E. Story bosses", 40, 59, "Battle proportions over the FF7 model's turnaround, an attack pose; a boss "
                                "keeps its FF7 scale and silhouette class. Random encounters stay FF7's."),
    ("F. Summons (Cameos)", 60, 69, "The guest star over the creature's template, the entrance and attack "
                                    "poses, the attack's colour script (the effects stay FF7's)."),
    ("G. Places", 70, 89, "Parked: the sets stay FF7's (§9.9, §9.12)."),
    ("H. Props, key items and story objects", 90, 94, "Held props, movie objects, items seen in the world."),
    ("I. Interface", 95, 99, "Portraits and UI."),
)


def _status(b: Brief) -> str:
    def short(s: str) -> str:
        s = " ".join(s.split())
        first = re.split(r"(?<=[.])\s", s, maxsplit=1)[0].rstrip(".")
        return first if len(first) <= 110 else first[:107].rsplit(" ", 1)[0] + "…"
    if b.keep_ff7:
        return "keep FF7: " + short(b.reason)
    if b.hold:
        return "on hold: " + short(b.hold)
    return "brief"


def plan_markdown(briefs: list[Brief]) -> str:
    """docs/ART_PLAN.md §3's tables (between PLAN_BEGIN and PLAN_END)."""
    from collections import Counter
    kinds = Counter(b.kind for b in briefs)
    prios = Counter(b.priority for b in briefs if b.generate)
    keep = sum(b.keep_ff7 for b in briefs)
    hold = sum(bool(b.hold) for b in briefs)
    out = [PLAN_BEGIN, "",
           f"**{len(briefs)} briefs** in `mod/concept/briefs/` ({', '.join(f'{n} {k}' for k, n in kinds.most_common())}); "
           f"to generate: {', '.join(f'{prios[p]} {p}' for p in PRIORITIES)}; {hold} on hold, {keep} keep-FF7 notes. "
           "Each row is one brief, one image to generate and review; the file has the traits, templates, "
           "references, output and acceptance (schema: `docs/ART.md` §8).", ""]
    num = lambda b: int(b.id[3:5]) if b.ca else None  # noqa: E731
    for title, lo, hi, intro in SECTIONS:
        rows = sorted((b for b in briefs if b.ca and lo <= num(b) <= hi), key=lambda b: b.id)
        if not rows:
            continue
        out += [f"### {title}", "", intro, "", "| ID | Sheet | Kind | P | Ch. | Board assets | Status |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for b in rows:
            out.append(f"| {b.id} | {b.title} | {b.kind} | {b.priority} | {b.chapter or ''} | "
                       f"{len(b.assets) or ''} | {_status(b)} |")
        out.append("")
    kfs = [b for b in briefs if b.kind == "keyframe"]
    if kfs:
        movies: dict[str, list[Brief]] = {}
        for b in kfs:
            movies.setdefault(b.movie, []).append(b)
        out += ["### J. Movie keyframes", "",
                f"{len(kfs)} keyframe briefs in {len(movies)} movies, one per shot whose storyboard `Picture:` line "
                "restyles or adds something (`mod/concept/briefs/keyframes/KF-<MOVIE>-<NN>.toml`); the other "
                "movies keep FF7's picture. A keyframe comes after the sheets it depends on.", "",
                "| Movie | Ch. | Shots | P | Depends on |", "| --- | --- | --- | --- | --- |"]
        for movie, bs in sorted(movies.items(), key=lambda kv: (kv[1][0].chapter or 99, kv[0])):
            deps = sorted({d for b in bs for d in b.depends})
            prio = "/".join(sorted({b.priority for b in bs}))
            shots = ", ".join(str(b.shot) for b in sorted(bs, key=lambda b: b.shot))
            out.append(f"| {movie} | {bs[0].chapter or ''} | {shots} | {prio} | {', '.join(deps)} |")
        out.append("")
    out.append(PLAN_END)
    return "\n".join(out)


def plan_in_sync(briefs: list[Brief], art_plan: Path) -> bool | None:
    try:
        text = art_plan.read_text()
    except OSError:
        return None
    if PLAN_BEGIN not in text or PLAN_END not in text:
        return None
    current = text[text.index(PLAN_BEGIN):text.index(PLAN_END) + len(PLAN_END)]
    return current == plan_markdown(briefs)


def write_plan(mod: Path | None = None, art_plan: Path | None = None) -> Path:
    art_plan = art_plan or config.ROOT / "docs" / "ART_PLAN.md"
    text = art_plan.read_text()
    if PLAN_BEGIN not in text or PLAN_END not in text:
        raise BriefError(f"{art_plan}: no {PLAN_BEGIN} ... {PLAN_END} markers")
    a, b = text.index(PLAN_BEGIN), text.index(PLAN_END) + len(PLAN_END)
    art_plan.write_text(text[:a] + plan_markdown(load(mod, strict=True)) + text[b:])
    return art_plan


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m fs7.briefs", description="concept briefs (T114)")
    ap.add_argument("--write-plan", action="store_true", help="regenerate docs/ART_PLAN.md §3 from the briefs")
    ap.add_argument("--plan", action="store_true", help="print docs/ART_PLAN.md §3")
    args = ap.parse_args()
    if args.write_plan:
        print(write_plan())
    elif args.plan:
        print(plan_markdown(load(strict=True)))
    else:
        problems, warnings = validate()
        for w in warnings:
            print("warning:", w)
        for p in problems:
            print(p)
        print(f"{len(load())} briefs: {len(problems)} problems, {len(warnings)} warnings")

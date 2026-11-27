"""Prompts: the sheet layout for the brief's kind, the brief's traits, the
reference images and what to take from each, the style direction and the
house rules, in that order.

A prompt is built only from a brief's trait fields (who, description,
costume, props, palette, lettering), never from its title, subject or notes.

Two modes (GAME_DESIGN §9.15, T117):

* **named** (the default): the prompt says which character of the show this is
  (the brief's `who`: "Kramer, Jerry's tall wild-haired neighbour in the 1990s
  sitcom Seinfeld") and keeps the cast's names in the traits, so the sheet
  comes out as a recognisable caricature of the show's character. FF7's names
  still become roles ("on Cloud's rig" -> "on the template figure's rig").
* **trait-only** (`names=False`): the fallback when the API refuses a named
  prompt. No `who`, and `neutral()` turns our cast's names into roles too
  ("Jerry's box" -> "the character's box").

The whole prompt then goes through the guard (guard.lint_prompt, in the same
mode): anything it still finds refuses the brief.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ROOT
from .brief import Brief
from .refs import (Ref, RefError, character_layout, creature_layout, empty_frame, frame_number, lineup_layout,
                   movie_frame, save, shot_info, template_facts)

# The three style directions offered for the style bible (CA-01..05). Mikola picks one;
# DEFAULT is what the P1 sheets use until then (docs/ART.md "Generating concept art").
DIRECTIONS = {
    "a": ("late-90s CG render",
          "late-1990s pre-rendered 3D computer graphics, like the character renders and cutscenes of a 1997 "
          "console role-playing game: simple low-to-mid polygon caricature models, smooth Gouraud shading, "
          "slightly plastic materials, clothes as a few flat colour blocks, small painted face texture, big hands "
          "and feet, soft three-point studio lighting"),
    "b": ("90s production model sheet",
          "a 1990s Japanese role-playing-game production model sheet drawn by hand: confident pencil and ink line "
          "art with flat watercolour and marker washes on warm off-white paper, light hatching for shadow, "
          "game-model proportions with big hands and feet; hand-drawn, not 3D"),
    "c": ("in-game low-poly",
          "a real-time 3D game model from a 32-bit console around 1997, shown as it would look in the game: "
          "visibly low-polygon faceted body parts (each limb a few simple blocks), flat and Gouraud-shaded colour "
          "blocks, no texture except a tiny pixelated face (eyes and mouth a few pixels each), slightly jagged "
          "edges, 15-bit colour, enlarged with hard pixel edges"),
}
DEFAULT_DIRECTION = "a"
LOGO_STYLE = ("flat graphic design on a plain light background: crisp vector-like shapes, two to four solid colours, "
              "no 3D rendering, no lighting, glow, texture or vignette, nothing else on the sheet")

HOUSE_RULES = ("An original, invented, stylised design for a parody video game: not a photograph and not any "
               "real person; faces are simplified cartoon faces with invented features, not portraits of anyone. "
               "No text, captions, labels, numbers, signatures or logos unless lettering is asked for above; no "
               "brand names, product packaging or trademarks; no watermark.")
# named prompts: the show's characters as caricatures (never the performers, never a photograph)
HOUSE_RULES_NAMED = ("A stylised caricature of the sitcom's character for a parody video game, built as a late-1990s "
                     "CG game model: the character's signature hair, face shape, build, clothes, posture and "
                     "expression exaggerated so they are recognisable at a glance (glasses only if the description "
                     "gives them), with simplified cartoon features, "
                     "plastic-like CG skin and chunky game-model forms; not a photograph, not realistic skin, pores or "
                     "hair strands, and not the original game's character designs. No text, captions, labels, "
                     "numbers, signatures or logos unless lettering is asked for above; no brand names, product "
                     "packaging or trademarks; no watermark.")
# keyframes: the same, but pose and expression come from FF7's frame and the storyboard's mood, not the sheet (T142)
HOUSE_RULES_KEYFRAME = HOUSE_RULES_NAMED.replace(
    "signature hair, face shape, build, clothes, posture and expression exaggerated so they are recognisable at a "
    "glance", "signature hair, face shape, build and clothes exaggerated so they are recognisable at a glance (pose "
    "and expression come from the original frame and the mood above)")
assert HOUSE_RULES_KEYFRAME != HOUSE_RULES_NAMED
NAMED_KINDS = ("character", "costume", "npc", "summon", "boss", "portrait")

# The approved look (Mikola, 2026-11-07: "late 90s cgi is the style we want"): direction a, with this
# style-bible candidate as the rendering reference. The crop keeps its three neutral proportion figures and
# drops its New York street panels (sets are FF7's, GAME_DESIGN §9.9). The style bible picked on the board
# (CA-01, docs/STYLE_BIBLE.md) is the reviewers' gate, not an input image (T128, see style_ref).
STYLE_BIBLE = "CA-01-style-bible"
STYLE_REF = ("CA-01-style-bible-r05-01", (0, 0, 1010, 680))
STYLE_ROLE = ("style reference, the approved look: match only its rendering (late-1990s pre-rendered CG, soft "
              "Gouraud shading, slightly plastic materials, soft studio light, chunky simplified forms, level of "
              "detail and colour treatment); do not copy its demonstration figure, his face, hair or clothes, or its "
              "layout")

SIZES = {                      # exploration sizes (multiples of 16, 655,360 px minimum for the 2.x models)
    "character": "1536x1024", "costume": "1536x1024", "npc": "1536x1024", "style": "1536x1024",
    "boss": "1536x1024", "summon": "1536x1024", "portrait": "1024x1024", "prop": "1536x1024",
    "logo": "1536x1024", "keyframe": "1536x1072",
}

# -- names -> roles ---------------------------------------------------------------------------------

# Our cast: a role that carries no name. The brief's own subject becomes "the character".
ROLES = {
    "Lil Jerry": "the fighting rooster", "Jerry": "the comedian hero", "George": "the short balding friend",
    "Elaine": "the curly-haired heroine", "Kramer": "the lanky neighbour", "Susan": "the fiancée",
    "Newman": "the smug mailman", "Frank": "the hot-tempered father", "Estelle": "the shrill mother",
    "Uncle Leo": "the overfriendly uncle", "Leo": "the overfriendly uncle", "Peterman": "the catalogue explorer",
    "Babs": "the neighbour's mother", "Mr. Pitt": "the stiff tycoon", "Pitt": "the stiff tycoon",
    "Whatley": "the smarmy dentist", "Bookman": "the library detective", "Sue Ellen": "the candy heiress",
    "Kruger": "the lazy boss", "Lippman": "the publisher", "Puddy": "the deadpan mechanic",
    "Bob": "the first thug", "Cedric": "the second thug", "Mulva": "the rookie agent", "Bania": "the hack comic",
    "Mickey": "the scrappy little guy", "Babu": "the restaurateur", "Sidra": "the confident woman",
    "Poppie": "the elderly restaurateur", "Morty": "the hero's father", "Helen": "the hero's mother",
    "Maestro": "the pompous conductor", "Mr. Stein": "the never-seen boss", "Steinbrenner": "the never-seen boss",
    "Lloyd Braun": "the rival", "Lloyd": "the rival", "Mrs. Ross": "the fiancée's mother",
    "Davola": "the intense martial-arts master", "Farfel": "the yappy dog", "Rusty": "the carriage horse",
    "Alton Benes": "the stern father", "Alton": "the stern father", "Soup Nazi": "the soup chef",
    "Jackie C.": "the flamboyant lawyer", "Jackie Chiles": "the flamboyant lawyer",
    "Sacamano": "the never-seen friend", "Gwen": "the girlfriend", "Jack Klompus": "the condo rival",
    "Klompus": "the condo rival", "Art Vandelay": "the invented importer-exporter",
    "Slippery Pete": "the sewer crook", "Mr. Wilhelm": "the forgetful executive", "Sid Fields": "the old man",
    "Marlene": "the little girl", "Bizarro": "mirror-world", "Costanza": "", "Benes": "", "Cosmo": "",
    # full names the T117 briefs use (trait-only prompts drop them too)
    "Little Jerry": "the fighting rooster", "J. Peterman": "the catalogue explorer", "Susan Ross": "the fiancée",
    "Ross": "", "David Puddy": "the deadpan mechanic", "Babu Bhatt": "the restaurateur",
    "Mickey Abbott": "the scrappy little guy", "Lt. Bookman": "the library detective", "the Soup Nazi": "the soup chef",
}
# FF7's originals, as the templates the briefs draw over.
SHOW_LOOKS = {   # named prompts keep the show's in-jokes, except where a name draws the wrong thing
    "Festivus Poles": "plain, unadorned aluminium poles", "Festivus Pole": "plain, unadorned aluminium pole",
    "Festivus pole": "plain, unadorned aluminium pole", "Merv Griffin": "the old talk-show"}
FF7 = {
    "FF7's": "the original game's", "FF7": "the original game", "FFVII": "the original game",
    "PS1": "32-bit console", "PlayStation": "console", "Buster Sword": "giant broadsword", "SOLDIER": "elite soldier",
    "Shinra": "the corporation", "Midgar": "the city", "Nibelheim": "the mountain village", "Junon": "the harbour town",
    "Kalm": "the town", "Highwind": "airship", "Gold Saucer": "the amusement park", "Wutai": "the island town",
}
FF7_PEOPLE = ("Cloud", "Barret", "Tifa", "Aeris", "Aerith", "Red XIII", "Yuffie", "Cait Sith", "Vincent", "Cid",
              "Sephiroth", "Zack", "Jenova", "Rufus", "Hojo", "Heidegger", "Scarlet", "Palmer", "Reeve", "Tseng",
              "Reno", "Rude", "Elena", "Biggs", "Wedge", "Jessie", "Elmyra", "Shera", "Bugenhagen", "Dio", "Dyne",
              "Corneo", "Godo", "Zangan", "Shiva", "Ifrit", "Ramuh", "Titan", "Odin", "Leviathan", "Bahamut",
              "Kujata", "Alexander", "Phoenix", "Hades", "Typhon", "Moogle", "Chocobo", "Guard Scorpion",
              "Air Buster")
# The show's running jokes as names: fine as a logo's lettering, but in any other prompt they
# only tell the model which show this is (and so whose faces to draw).
SHOW = {"the Human Fund": "a made-up charity", "Human Fund": "made-up charity", "Vandelay Industries": "the corporation",
        "Vandelay": "the corporation", "Festivus Poles": "plain, unadorned aluminium poles",
        "Festivus Pole": "plain, unadorned aluminium pole", "Festivus pole": "plain, unadorned aluminium pole",
        "Festivus": "the made-up holiday", "Kramerica": "the start-up",
        "Monk's": "the diner", "Del Boca Vista": "the retirement community", "Merv Griffin": "the old talk-show",
        # the show itself (trait-only prompts never name it)
        "the 1990s sitcom Seinfeld's": "a 1990s sitcom's", "the 1990s sitcom Seinfeld": "a 1990s sitcom",
        "Seinfeld's": "the sitcom's", "Seinfeld": "the sitcom"}
BRIEF_REF = re.compile(r"\s*\((?:see\s+)?(?:CA|KF)-[A-Za-z0-9_-]+\)|[;,]?\s*(?:\bsee\s+)?\b(?:CA|KF)-\d\d[A-Z]?"
                       r"(?:-[a-z0-9-]+)?\b")


def _sub_words(text: str, mapping: dict[str, str]) -> str:
    for name in sorted(mapping, key=len, reverse=True):
        role = mapping[name]
        pat = re.compile(r"(?<![\w-])" + re.escape(name) + r"(?P<s>'s)?(?![\w-])")
        text = pat.sub(lambda m: (role + ("'s" if m.group("s") else "")) if role else "", text)
    return text


def _movie_ids() -> set[str]:
    """FF7's movie file names (EARITHDD, JENOVA_E): ids for people, noise for a model."""
    global _MOVIES
    if _MOVIES is None:
        d = ROOT / "mod" / "movies" / "storyboard"
        _MOVIES = {p.stem for p in d.glob("*.md")} if d.is_dir() else set()
    return _MOVIES


_MOVIES: set[str] | None = None


def neutral(text: str, own: tuple[str, ...] = (), show: bool = True, names: bool = False) -> str:
    """Names -> roles: FF7's people -> "the template figure", FF7's places and
    things -> plain words, brief ids dropped. Trait-only (`names` False, the
    default): also the subject's own names -> "the character", other cast ->
    their role, the show's in-jokes -> plain words (unless `show` is False:
    logos keep their lettering). Named: the cast keep their names."""
    text = BRIEF_REF.sub("", text)
    movies = _movie_ids()
    text = re.sub(r"\b(?:movie\s+)?([A-Z][A-Z0-9_]{3,})(?:\s+shot\s+\d+)?\b",
                  lambda m: "the movie" if m.group(1) in movies else m.group(0), text)
    if names:
        text = _sub_words(text, SHOW_LOOKS)
    else:
        if show:
            text = _sub_words(text, SHOW)
        text = _sub_words(text, {n: "the character" for n in own})
        text = _sub_words(text, ROLES)
    text = _sub_words(text, {n: "the template figure" for name in FF7_PEOPLE for n in (name, name.upper())})
    text = _sub_words(text, FF7)
    text = re.sub(r"\s*\n\s*\n\s*", " ", text)          # paragraphs -> one line
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"(?<=[.!?]\s)(the|a)\b", lambda m: m.group(1).capitalize(), text)
    text = re.sub(r"^(the|a)\b", lambda m: m.group(1).capitalize(), text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def own_names(b: Brief) -> tuple[str, ...]:
    """The names the brief's own subject goes by (from the board: Jerry, George…)."""
    try:
        from ..review import concept_subjects
    except ImportError:
        return ()
    for s in concept_subjects():
        if s.key == b.subject or (b.id.startswith("CA-") and b.subject and s.key == b.subject.split("/")[-1]):
            return tuple(n for n in (s.title.split(" (")[0],) if n)
    return ()


@dataclass
class Prompt:
    text: str
    refs: list[Ref] = field(default_factory=list)
    size: str = "1536x1024"
    direction: str = DEFAULT_DIRECTION
    names: bool = True                                   # named (show + character) or trait-only
    heads: dict = field(default_factory=dict)            # {"battle": 3.7, "field": 2.6}: the measured targets
    stills: int = 0                                      # show stills among the refs (art-ref, GAME_DESIGN §9.22)
    last: bool = False                                   # keyframes: restyles the shot's last frame (key_last.png)
    source_frame: int | None = None                      # keyframes: the movie frame number FF7's image came from


# -- show stills (Mikola, 2026-11-07: real stills from the show may be references; T126 collects them) ------
# $FS7_WORK/art-ref/<key>/index.toml: [[still]] file, source, url, shows, use (default true), best. Never in git.
ART_REF = "art-ref"
MAX_STILLS = 3              # stills sent when none is marked best
MAX_BEST = 5                # stills marked best = true (T126) sent, at most
STILL_ROLE = ("a reference still of this character from the show: take the hair, face shape, glasses or none, "
              "moustache or none, build and clothes from it; draw a late-1990s CG game-model caricature as described, "
              "never a photograph, never a realistic portrait, and never copy the still's background or framing")
# briefs whose person is not their board subject (cameos ride a summon's subject, Leo's forms are Leo)
ART_REF_KEYS = {"CA-60-jackie-c": "jackie-chiles", "CA-60-estelle": "estelle", "CA-61-neo-estelle": "estelle",
                "CA-61-estelle-zero": "estelle", "CA-61-bad-lighting": "gwen", "CA-29-estelle": "estelle"}


def art_ref_keys(b: Brief) -> list[str]:
    """Where a brief's show stills may live, best first: an explicit key, the board subject, the brief id's
    name part (CA-22-mrs-ross -> mrs-ross), a Reality Tour guest's name, and Leo's forms -> uncle-leo."""
    keys = []
    if b.id in ART_REF_KEYS:
        keys.append(ART_REF_KEYS[b.id])
    if b.subject and "/" not in b.subject:
        keys.append(b.subject)
    m = re.match(r"^CA-\d\d[A-Z]?-(.+)$", b.id)
    if m:
        name = m.group(1)
        keys.append(name)
        if name.startswith("reality-tour-"):
            keys.append(name[len("reality-tour-"):])
        if name.startswith("leo-"):
            keys.append("uncle-leo")
    return list(dict.fromkeys(k for k in keys if k))


def show_stills(b: Brief, limit: int = MAX_STILLS) -> list[Ref]:
    """The brief's person's stills from $FS7_WORK/art-ref/<key>/index.toml, in file order: the ones marked
    best = true (up to MAX_BEST), else the first MAX_STILLS; never one with use = false."""
    import tomllib
    from ..config import WORK
    for key in art_ref_keys(b):
        folder = WORK / ART_REF / key
        idx = folder / "index.toml"
        if not idx.is_file():
            continue
        try:
            data = tomllib.loads(idx.read_text())
        except (OSError, ValueError):
            return []
        out = []
        rows = [st for st in data.get("still") or [] if isinstance(st, dict)]
        if any(st.get("best") is True for st in rows):       # T126 marks the stills to send with best = true
            rows = [st for st in rows if st.get("best") is True]
            limit = max(limit, MAX_BEST)
        for st in rows:
            f = st.get("file")
            if not isinstance(f, str) or not f or st.get("use") is False or f.startswith("/") or ".." in f:
                continue
            path = folder / f
            if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                out.append(Ref(path, STILL_ROLE, (f"{ART_REF}/{key}/{f}",)))
            if len(out) >= limit:
                break
        return out
    return []


PEOPLE_KINDS = ("character", "costume", "npc")
FRAME_KINDS = PEOPLE_KINDS + ("boss", "summon")          # who a keyframe can show (and waits for)


def picked_sheet(brief_id: str, mod: Path | None = None) -> Path | None:
    """The picked (exported) sheet of a brief, mod/graphics/concept/<brief id>.png, if any."""
    p = (mod or ROOT / "mod") / "graphics" / "concept" / f"{brief_id}.png"
    return p if p.exists() else None


def rel_mod(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _wh(size: str) -> tuple[int, int]:
    w, h = size.lower().split("x")
    return int(w), int(h)


def head_count(key: str | None) -> float | None:
    h = template_facts(key).get("heads") if key else None
    return round(float(h), 2) if isinstance(h, (int, float)) and not isinstance(h, bool) else None


def _heads(key: str | None) -> str:
    h = head_count(key)
    return f"about {h:.1f} heads tall" if h else ""


def proportions(battle: float | None, field: float | None) -> str:
    """The measured head counts, spelled out so a model can't miss them (the first pass drew 5-7 heads
    where the templates measure 3.7-5.4, T117)."""
    parts = []
    for what, h in (("battle", battle), ("field", field)):
        if h:
            parts.append(f"{what} views exactly {h:.1f} heads tall (the head, crown to chin, is {100 / h:.0f}% of the "
                         "standing height)")
    if not parts:
        return ""
    return ("Proportions, measured on the game's own models; keep them: " + "; ".join(parts) + ". Big heads on "
            "compact game-model bodies, not realistic adult proportions; every view of a row at the same height.")


def style_ref(folder: Path, direction: str) -> Ref | None:
    """The approved look as an image (direction a only): the style-bible candidate Mikola named
    (STYLE_REF), cropped to its three neutral proportion figures. Not the picked style bible itself
    (CA-01-style-bible-r08-02, T128): its figure is Jerry, which pulls every guest toward his quiff, and
    the exported sheet is a 256-colour copy with do/don't and scene panels the model would copy."""
    if direction != "a":
        return None
    try:
        from PIL import Image
        from . import store
        cid, box = STYLE_REF
        src = store.image_path(store.find(cid))
        im = Image.open(src).convert("RGB").crop(box)
    except (KeyError, OSError):
        return None
    return Ref(save(im, folder, "style-a"), STYLE_ROLE, (f"art/{STYLE_BIBLE}/concept/{src.parent.name}/{src.name}",))


def _src(*keys: str | None) -> tuple[str, ...]:
    return tuple(f"templates/{k}/turnaround-model.png" for k in keys if k)


def _keys(b: Brief, kind: str) -> list[str]:
    return [k for k in b.templates if k.lower().startswith(kind + "-")]


def _shot(b: Brief) -> tuple[str, int | None] | None:
    """(movie, shot) from the brief's fields or its shot- template key (a
    keyframe may also name just the movie-<NAME> key: its first shot)."""
    if b.movie:
        return b.movie, b.shot
    for k in b.templates:
        m = re.fullmatch(r"shot-(.+)-(\d+)", k, re.I)
        if m:
            return m.group(1).upper(), int(m.group(2))
    if b.kind == "keyframe":
        for k in b.templates:
            m = re.fullmatch(r"movie-(.+)", k, re.I)
            if m:
                return m.group(1).upper(), None
    return None


def traits(b: Brief, own: tuple[str, ...] = (), names: bool = False) -> str:
    label = "Character" if b.kind in ("character", "costume", "npc", "portrait") else \
        "The shot, for context (the image is only the frame described above)" if b.kind == "keyframe" else "Subject"
    parts = [(label, b.description), ("Costume", b.costume), ("Props", b.props), ("Palette", b.palette)]
    if names and b.who and b.kind in NAMED_KINDS:
        parts.insert(0, ("Who", b.who))
    return "\n".join(f"{k}: {neutral(v, own, show=b.kind != 'logo', names=names)}" for k, v in parts if v)


def identity(b: Brief, names: bool) -> str:
    """Named prompts: the line that says this is the show's character, drawn to be recognised."""
    if not (names and b.who and b.kind in NAMED_KINDS):
        return ""
    return ("Draw this exact character from the show as an unmistakable caricature: anyone who knows the show must "
            "recognise them at once from the hair, face shape, build, clothes, posture and expression described "
            "below. Not a generic person, and not the original game's character design. Glasses only if the "
            "description says so.")       # T117: the model added the performers' glasses to Newman, Susan, Mickey...


# -- keyframes (T142, from T128's audit: docs/ART_AUDIT.md, docs/STYLE_BIBLE.md §8) -----------------------------

class FrameError(ValueError):
    """A keyframe that can't be made as briefed: FF7's frame is black or missing, or the brief puts someone in
    the frame whom neither the storyboard's shot nor the brief mentions."""


# The style bible's KF-1 line (docs/STYLE_BIBLE.md §8), now in every keyframe prompt; the last-frame and frame =
# versions say the same of their frame.
FIRST_FRAME = ("This is the first frame of the shot, nothing later: show only the people the original frame shows, "
               "in the same places, poses and sizes, and nobody it does not show yet. Faces fit the moment.")
LAST_FRAME = ("This is the last frame of the shot, nothing earlier: show only the people the original frame shows, "
              "in the same places, poses and sizes, and nobody it does not show. Faces fit the moment.")
AT_FRAME = ("This is the one moment of the shot that the original frame shows, nothing earlier or later: show only "
            "the people the original frame shows, in the same places, poses and sizes, and nobody it does not show. "
            "Faces fit the moment.")

# Story objects (STYLE_BIBLE §0, KF-3): a keyframe whose storyboard shot or brief mentions one gets its picked
# sheet, as it gets people's. brief id -> (what the prompt calls it, what in a storyboard or brief names it).
STORY_OBJECTS = {
    "CA-20-newman-letter-opener": ("Newman's giant letter opener, a long slim steel blade with a brass handle "
                                   "(never a sword or a katana)", r"letter[- ]opener"),
    "CA-91-postage-seal": ("the last postage-paid seal, a small glowing pale-green glass orb (never a stamp)",
                           r"postage[- ]paid seal|postage seal|\bseal\b|White Materia|\borb\b"),
    "CA-91-invitations": ("Susan's wedding invitations, cream envelopes", r"\binvitations?\b"),
    "CA-91-black-mail": ("the Black Mail, a black shipping label on a stiff card", r"Black Mail|Black Materia"),
    "CA-91-final-package": ("the Final Package, a planet-sized brown-paper parcel tied with twine, burning red at "
                            "its edges", r"Final Package"),
    "CA-91-resume": ("George's typed résumé pages", r"r[ée]sum[ée]"),
}

# A person's signature expression and pose are traits of their sheet, not of a movie frame: FF7's frame sets the
# pose and the storyboard the mood (FACE-4, KF-4). These words mark the clauses keyframes leave out.
EXPRESSION = re.compile(r"\b(?:grin\w*|smil\w*|smirk\w*|sneer\w*|frown\w*|scowl\w*|glare\w*|laugh\w*|cackl\w*|"
                        r"eye-rolls?|outrage|whine|rant|panic|astonishment|disbelief|expressions?|mouth[- ]open|"
                        r"open-mouthed|wide-eyed|narrow-eyed|menace|smug\w*|self-satisfaction|toothy)\b", re.I)
_SIGNATURE = re.compile(r"\bsignature (?:pose|poses|expression|expressions)\b|\bpanels?\b|\bsheet\b", re.I)
_CHUNK = re.compile(r",\s+(?=(?:a|an|the|his|her|its|their|one|two|no)\b|[A-Z])")


def drop_expressions(text: str) -> str:
    """A person's description for a keyframe: without their signature pose and expression (sentences that name
    them, and clauses with grins, smirks, frowns...), the sheet-layout sentences, or the mod's story notes
    ("In this mod..."). Hair, face shape, build, glasses and clothes stay."""
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", " ".join(text.split())):
        if re.match(r"\s*In this mod\b", sentence) or _SIGNATURE.search(sentence):
            continue
        end = sentence[-1] if sentence[-1:] in ".!?" else ""
        parts = []
        for part in re.split(r";\s*", sentence.rstrip(".!?")):
            chunks = _CHUNK.split(part)
            kept = []
            for c in chunks:
                m = EXPRESSION.search(c)
                if not m:
                    kept.append(c)
                    continue
                cut = [x.start() for x in re.finditer(r"\s+(?:and|with)\s+", c[:m.start()])]
                head = c[:cut[-1]] if cut else ""
                if head.strip() and not EXPRESSION.search(head):
                    kept.append(head)
                break                                   # the rest of the clause is the expression
            if kept:
                parts.append(", ".join(kept))
        if parts:
            out.append("; ".join(parts) + (end or "."))
    return " ".join(out)


def keyframe_traits(m: Brief, names: bool = True) -> str:
    """A person's look for a keyframe: description (without the signature expression and pose), costume,
    palette, and props only where FF7's figure holds something."""
    own = own_names(m)
    parts = [("Look", drop_expressions(m.description)), ("Costume", m.costume),
             ("Props, only where the original frame's figure holds or carries something", m.props),
             ("Palette", m.palette)]
    return " ".join(f"{k}: {neutral(v, own, names=names).rstrip('.')}." for k, v in parts if v)


GRAVE = re.compile(r"\b(?:grave|grief|griev\w*|mourn\w*|funeral|loss|dies|dying|death|killed|runs? (?:her|him) "
                   r"through|sinks?|sinking|lifeless|limp|weeps?|solemn)\b", re.I)
STRAIGHT = re.compile(r"\b(?:straight|deadpan|serious|no joke|quiet)\b", re.I)
MOODS = {
    "grave": "grave and quiet: nobody smiles or grins; faces still and serious, as in the original frame",
    "straight": "played straight: faces serious and focused, as in the original frame; nobody grins or smirks",
    "moment": "faces fit this moment as the original frame shows it, not the character sheets' signature "
              "expressions; nobody grins unless the storyboard says so",
}


def storyboard_text(movie: str, shot: int | None) -> tuple[str, str]:
    """(the movie's **Brief.** paragraph, the shot's section) from mod/movies/storyboard/<MOVIE>.md."""
    from ..config import MOD
    from ..movie import storyboard
    try:
        sb = storyboard(MOD, movie)
    except OSError:
        return "", ""
    intro = sb.get(0, "")
    i = intro.find("**Brief.**")
    brief = intro[i:].split("\n\n")[0] if i >= 0 else ""
    return brief, sb.get(shot or 1, "")


def mood(b: Brief) -> str:
    """The frame's mood from the storyboard (the movie's brief and the shot) and the keyframe brief: grave
    (a death, a loss, the funeral), played straight, or the moment's own."""
    brief, shot = storyboard_text(*(_shot(b) or ("", None)))
    text = " ".join((brief, shot, b.description))
    if GRAVE.search(text):
        return MOODS["grave"]
    if STRAIGHT.search(text):
        return MOODS["straight"]
    return MOODS["moment"]


def person_names(m: Brief) -> list[str]:
    """What a storyboard or brief may call a person: the board's name, the `who` line's name, the names in the
    brief's title ("Safer·Newman, the One-Winged Mailman (Safer Sephiroth)"), the brief id's."""
    names = list(own_names(m))
    if m.who:
        names.append(m.who.split(",")[0].strip())
    names += [re.sub(r"^the ", "", t.strip()) for t in m.title.split(" (")[0].split(",")[:2] if t.strip()]
    slug = re.sub(r"^CA-\d\d[A-Z]?-", "", m.id)
    names += [slug.replace("-", " "), slug.split("-")[-1]]
    return [n for n in dict.fromkeys(names) if len(n) > 2]


def mentions(text: str, m: Brief) -> bool:
    if m.id in STORY_OBJECTS:
        return bool(re.search(STORY_OBJECTS[m.id][1], text, re.I))
    return any(re.search(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", text, re.I) for n in person_names(m))


def story_objects(text: str) -> list[str]:
    """The story objects a storyboard shot or brief mentions (brief ids, STORY_OBJECTS order)."""
    return [k for k, (_, pat) in STORY_OBJECTS.items() if re.search(pat, text, re.I)]


def _layout_role() -> str:
    return ("layout and pose guide made from the original game's 3D models, shown as plain grey clay maquettes "
            "(heads are blank ovals on purpose). Copy from it only the layout, each figure's pose, body proportions "
            "and camera angle, and where held objects sit; invent hair, face, clothes, colours and the held object "
            "from the description, and do not copy the maquettes' own costume shapes")


def build(b: Brief, folder: Path, direction: str | None = None, size: str | None = None,
          extra: list[Ref] | None = None, cast: list[Brief] | None = None, add: str = "",
          names: bool = True, stills: bool = True, last: bool = False,
          objects: list[tuple[Brief, bool]] | None = None) -> Prompt:
    """The prompt and prepared references for one brief. `folder` is where
    prepared reference images are kept (the brief's candidate folder on the NAS).
    `names`: name the show and the character (the default); False is the
    trait-only fallback. Keyframes: `cast` is who FF7's frame shows (run.frame_cast), `objects` the story
    objects to send as [(brief, shown in the frame)], `last` restyles the shot's last frame (key_last.png)."""
    direction = (direction or DEFAULT_DIRECTION).lower()
    if direction not in DIRECTIONS:
        raise ValueError(f"direction {direction!r}: choose from {', '.join(DIRECTIONS)}")
    shot = _shot(b)
    kind = b.kind
    if kind == "style":                    # a style frame (has a movie), a line-up (has a cast), or the bible
        kind = "keyframe" if shot else ("lineup" if cast else "bible")
    size = size or (b.output.get("size") if isinstance(b.output.get("size"), str) else None) \
        or SIZES.get(kind, "1536x1024")
    W, H = _wh(size)
    own = own_names(b)
    refs: list[Ref] = []
    lines: list[str] = []
    heads: dict[str, float] = {}
    battle = (_keys(b, "battle") or [None])[0]
    fieldk = (_keys(b, "field") or [None])[0]
    summon = (_keys(b, "summon") or [None])[0]
    people = kind in ("character", "costume", "npc")
    animal = people and bool(re.search(r"\b(rooster|horse|dog|whale|tiger)\b", b.description, re.I)) and \
        not head_count(battle) and not head_count(fieldk)
    source_frame: int | None = None

    if people and (battle or not fieldk):
        hb, hf = head_count(battle), head_count(fieldk)
        heads = {k: v for k, v in (("battle", hb), ("field", hf)) if v}
        lines.append("Character model sheet for one video-game character on a plain light grey background. Top half: "
                     "four full-body views in a row (front, three-quarter, side, back) in battle proportions"
                     f"{' (' + _heads(battle) + ')' if hb else ''}, same pose and scale in every view. Bottom "
                     "left: the same four views in field proportions"
                     f"{' (' + _heads(fieldk) + ', chunkier and simpler)' if hf else '' if animal else ' (about 3 heads tall)'}. "
                     "Bottom right: six head close-ups in a grid of three by two: neutral, talking, angry, "
                     "shocked, blinking, and the character's signature expression.")
        if battle and (hb or not animal):
            # a non-humanoid rig (Red XIII's four legs under a rooster) doesn't dictate the creature's pose
            # until its rig is decided (T118): no maquette then, the sheet's text lays it out
            try:
                refs.append(Ref(save(character_layout(battle, fieldk, (W, H)), folder, f"layout-{battle}"),
                                _layout_role(), _src(battle, fieldk)))
            except RefError:
                pass
    elif people:                                              # field model only (an NPC who never fights)
        hf = head_count(fieldk)
        heads = {"field": hf} if hf else {}
        lines.append("Character model sheet for one video-game character on a plain light grey background. Top half: "
                     f"four full-body views in a row (front, three-quarter, side, back) in field proportions "
                     f"({_heads(fieldk)}, chunky and simple, big hands and feet), same pose and scale in every view. "
                     "Bottom right: six head close-ups in a grid of three by two: neutral, talking, angry, shocked, "
                     "blinking, and the character's signature expression. Bottom left: the character at full height "
                     "in a natural, everyday standing pose, larger and more detailed.")
        try:
            refs.append(Ref(save(character_layout(None, fieldk, (W, H)), folder, f"layout-{fieldk}"),
                            _layout_role(), _src(fieldk)))
        except RefError:
            pass
    elif kind in ("boss", "summon"):
        key = battle or summon
        what = "boss monster" if kind == "boss" else "summoned guest star"
        lines.append(f"Concept sheet for a {what} in a video game, on a plain light grey background. Top two "
                     "thirds: four full views in a row (front, three-quarter, side, back), same pose and scale. "
                     "Bottom third, three panels: "
                     + ("an attack pose; a close-up of its most important detail; a small silhouette check."
                        if kind == "boss" else
                        "its entrance; its attack in action; the attack's colour script as a strip of three "
                        "colour swatches of light and effect."))
        if key:
            try:
                refs.append(Ref(save(creature_layout(key, (W, H)), folder, f"layout-{key}"), _layout_role(),
                                _src(key)))
            except RefError:
                pass
    elif kind == "lineup":
        members = cast or []
        lines.append(f"Style-direction sheet: {len(members)} video-game characters standing side by side on a plain "
                     "light grey background, same scale, three-quarter view, in battle proportions across the top "
                     "two thirds; below them the same characters smaller in field proportions (about 3 heads tall, "
                     "chunkier and simpler), front view, in the same order. Left to right:")
        for i, m in enumerate(members, 1):
            lines.append(f"{i}. {traits(m, own_names(m), names).replace(chr(10), ' ')}")
        bk = [(_keys(m, "battle") or [None])[0] for m in members]
        fk = [(_keys(m, "field") or [None])[0] for m in members]
        if members and all(bk):
            try:
                refs.append(Ref(save(lineup_layout(bk, fk, (W, H)), folder, "lineup"), _layout_role(),
                                _src(*bk, *fk)))
            except RefError:
                pass
    elif kind == "bible":
        # No maquettes and no "neutral figure" left to chance: given nothing to draw, the model drew the
        # template rig's own famous lead (T115 first pass). The figure is spelled out instead, and the
        # scene panels are FF7's sets: left to itself the model put the cast in New York streets (T117).
        figure = ("the sitcom's lead, Jerry from the 1990s sitcom Seinfeld, as a recognisable caricature: neat "
                  "short dark hair with a little height at the front, a long face with a wry half-smile, a "
                  "tucked-in light-blue button-up shirt, belted high-waisted jeans and bright white sneakers"
                  if names else
                  "an ordinary man with short brown hair, a plain grey sweatshirt, blue jeans and white sneakers")
        lines.append("Style bible sheet for a parody video game's cast, on a plain light grey background, no "
                     f"words. Top left: one demonstration figure, {figure}, shown three times side by side in three "
                     "proportion sets: field model about 3 heads tall (chunky, blocky limbs, big hands and feet), "
                     "battle model about 4 heads tall, movie proportions about 6.5 heads tall. Top right: the same "
                     "face shown tiny at game-texture size and enlarged with visible pixels; a strip of three "
                     "shading samples on a sphere (flat polygons, smooth vertex shading, a 16-colour texture); "
                     "and a do/don't panel marked only with a green tick and a red cross (do: a clear silhouette "
                     "and three or four bold colour blocks; don't: photographic texture and fine gradients). "
                     "Bottom: two wide scene panels with the same figure in the game's own world, never a real "
                     "city: (1) a slum street of scrap-metal shacks and rusty pipes under a colossal steel plate "
                     "that blots out the sky, lit by sickly green reactor glow; (2) on the roof of a freight train "
                     "racing through a dark industrial tunnel lined with cables and caged lamps.")
    elif kind == "keyframe":
        lines.append("A single cinematic movie frame from a video game's pre-rendered cutscene, no subtitles, no "
                     "letterbox text.")
        shown = [m for m in cast or [] if m.kind in FRAME_KINDS]
        at = b.frame_last if last else b.frame
        if shot:
            movie, n = shot
            strict = b.kind == "keyframe"            # a keyframe without FF7's frame would invent the scene (KF-1)
            try:
                im = movie_frame(movie, at, n, last=last)
            except (RefError, OSError) as e:
                if strict:
                    raise FrameError(f"{b.id}: no FF7 frame to restyle ({e})") from e
                im = None
            if im is not None:
                which = f"frame {at!r}" if at is not None else "last frame" if last else "first frame"
                empty = empty_frame(im)
                if empty and strict:
                    raise FrameError(f"{b.id}: FF7's {which} of {movie} shot {n or 1} is {empty}, so there is nothing "
                                     f"to restyle; set frame{'_last' if last else ''} = <seconds into the movie> or "
                                     f"\"f<frame>\" in the brief to a frame that shows the scene (KF-1)")
                info = shot_info(movie, n)
                if info:
                    source_frame = frame_number(at, info["fps"]) if at is not None else \
                        info["last"] if last else info["first"]
                src = (f"movies/{movie}/{movie}.mp4@f{source_frame}" if source_frame is not None
                       else f"movies/{movie}/shots (shot {n or 1})")
                refs.append(Ref(save(im, folder, f"frame-{movie}"),
                                "frame from the original movie: keep its camera, composition, set, lighting and "
                                "mood; " + ("restyle only the people in it, in their places, as the characters "
                                            "described here, and re-render the whole frame in the style below"
                                            if shown else
                                            "change only what is described here, add no people or characters who "
                                            "are not in it, and re-render the frame in the style below"), (src,)))
            lines.append("Setting: the set of image 1, the original game's own industrial fantasy world (its "
                         "architecture, machinery, sky and light, exactly as they are), never a real-world city, "
                         "street or skyline.")
        lines.append(AT_FRAME if at is not None else LAST_FRAME if last else FIRST_FRAME)
        from .run import pick_image             # the exported pick, or a pick on the board (Mikola's or an agent's)
        if shown:
            lines.append(f"The original frame shows {len(shown)} {'person' if len(shown) == 1 else 'people'} "
                         "to restyle, and nobody else is added: everyone else in it (crowds, troopers) stays as the "
                         "original game has them.")
        else:
            lines.append("Nobody is visible in this frame: add no people or characters; whatever figures the original "
                         "frame has stay as they are, and nobody else appears.")
        for m in shown:                         # the people in it: their look (no signature expression), their sheet
            role = ROLES.get((own_names(m) or ("",))[0], "a character")
            label = m.who if names and m.who else role
            lines.append(f"In the frame, {label}: {keyframe_traits(m, names)}")
            sheet = pick_image(m)
            if sheet:
                refs.append(Ref(sheet, f"the approved character sheet of {label}: match this design exactly, in "
                                       "movie proportions; take only the design, not its poses or expressions",
                                (rel_mod(sheet),)))
        for o, shown in objects or []:          # story objects (KF-3) and logos: from their own picked sheets
            sheet = pick_image(o)
            if o.kind == "logo":
                if sheet:
                    refs.append(Ref(sheet, "the approved logo: " + (
                        "reproduce this exact mark and lettering where the original frame shows the original's, as "
                        "a small edit inside the frame" if shown else
                        "only if the original frame shows a company mark or title lettering, replace it with this "
                        "exact mark and lettering as a small edit; never add it where the frame shows none"),
                        (rel_mod(sheet),)))
                continue
            what = neutral(STORY_OBJECTS.get(o.id, (o.title,))[0], names=names)
            if shown:
                lines.append(f"Also in the frame: {what}.")
            if sheet:
                refs.append(Ref(sheet, f"the approved design of {what}: " + (
                    "the original frame shows it; draw it exactly like this, in its place and size" if shown else
                    "it appears in this shot; if the original frame shows it, draw it exactly like this, and never "
                    "add it otherwise"), (rel_mod(sheet),)))
        lines.append(f"Mood: {mood(b)}.")
        if objects is None and b.depends:        # style frames: the logos they show (the title, Vandelay's mark)
            from .brief import resolve
            for d in resolve([x for x in b.depends if x.startswith("CA-04-")]):
                sheet = picked_sheet(d.id)
                if sheet and d.kind == "logo":
                    refs.append(Ref(sheet, "the approved logo: reproduce this exact mark and lettering where the "
                                           "description puts it, as a small edit inside the frame", (rel_mod(sheet),)))
    elif kind == "portrait":
        lines.append("Head-and-shoulders character portrait on a plain white background, centred, clear silhouette, "
                     "readable when shrunk to 48 pixels.")
    elif kind == "prop":
        lines.append("Prop sheet for a video game on a plain light grey background: each object drawn once, large "
                     "and clear, three-quarter view, evenly spaced, with a small front view beside it where the "
                     "shape needs it.")
    elif kind == "logo":
        lines.append("Logo design sheet for a parody video game on a plain off-white background: the mark large "
                     "and centred, clean shapes that still read when shrunk to 32 pixels; below it, three small "
                     "versions side by side: full colour, one colour, and reversed out of a small dark square. "
                     "Render any wordmark the description spells out in capitals exactly, letter for letter, and "
                     "no other words. No people, vehicles or scenes.")
    if heads:
        lines.append(proportions(heads.get("battle"), heads.get("field")))
    if kind != "lineup":
        lines.append(identity(b, names))
        lines.append(traits(b, own, names))
    if add:                                      # a reviewer's correction for this run (linted like the rest)
        lines.append("Also: " + neutral(add, names=names))
    if b.text:
        lines.append("Lettering (render exactly, letter for letter): " + "; ".join(f'"{t}"' for t in b.text))
    if kind in ("character", "costume", "npc", "boss", "summon", "lineup", "bible"):
        sr = style_ref(folder, direction)
        if sr:
            refs.append(sr)
    for r in b.references:                       # T060: freely licensed real-world references
        p = Path(r) if Path(r).is_absolute() else ROOT / r
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and p.exists():
            refs.append(Ref(p, f"real-world reference ({p.stem.replace('-', ' ')}): take only material, cut, "
                               "construction and colour from it", (r,)))
    refs += extra or []
    n_stills = 0
    if stills and names and b.kind in NAMED_KINDS:     # the show's own look (named prompts only: a still names them)
        st = show_stills(b)
        refs += st
        n_stills = len(st)
    if refs:
        lines.append("Input images: " + "; ".join(f"image {i}: {r.role}" for i, r in enumerate(refs, 1)) + ".")
    name, style = DIRECTIONS[direction]
    if kind == "logo":           # a mark is flat graphics in every direction (3D lighting broke the first logos)
        style = LOGO_STYLE
    if kind == "keyframe":       # the shot's own light, not a studio's (LOOK-3)
        style = re.sub(r",?\s*soft three-point studio lighting", "", style) + \
            ", lit exactly as image 1 (its light direction, colour, haze and grading), not studio light"
    lines.append(f"Style: {style}.")
    named_rules = names and kind not in ("logo", "prop") and not (
        kind == "keyframe" and not any(m.kind in FRAME_KINDS for m in cast or []))
    rules = (HOUSE_RULES_KEYFRAME if kind == "keyframe" else HOUSE_RULES_NAMED) if named_rules else HOUSE_RULES
    lines.append(f"Rules: {rules}")
    return Prompt("\n".join(x for x in lines if x), refs, size, direction, names, heads, n_stills, last, source_frame)

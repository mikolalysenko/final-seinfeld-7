"""The prompt guard: what may never reach an image model, and what may never
reach a record.

Two checks:

* `lint_prompt(text, names=True)`: the likeness and branding lint for the text
  sent to an image model. The brief lint (the show's performers and real
  people who are not characters here, "looks like" / "in the style of
  <person>" / "photo of" / "photorealistic" phrasing, real postal agencies) is
  T114's `fs7.briefs.lint_text`, and a real brand is refused even next to
  "generic" (`briefs.BRANDS`). FF7's own names (its game, characters and
  places) are refused in every prompt: they pull a drawing towards FF7's
  designs. Since 2026-11-07 (GAME_DESIGN §9.15) a prompt may name the show
  and its characters, so the cast come out as recognisable caricatures of the
  show's characters (`names=True`, the default). `names=False` is the
  trait-only fallback the runner uses when the API refuses a named prompt:
  then the show and our cast by name are refused too. The game's own title,
  FINAL SEINFELD VII, is allowed in both (logo lettering).
* `assert_no_secrets(text)`: refuses to let an API key into a record, a ledger
  or anything else the runner writes (the OpenAI key is read from
  ~/.config/fs7/openai-api-key at call time and lives only in memory).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

KEY_FILE = Path(os.environ.get("FS7_OPENAI_KEY_FILE", "~/.config/fs7/openai-api-key")).expanduser()


class GuardError(ValueError):
    pass


# -- the brief lint (T114) --------------------------------------------------------------------------

def brief_lint(text: str) -> list[str]:
    """T114's likeness and branding guard (fs7.briefs.lint_text: real people, likeness phrasing, real
    postal agencies, brands without 'generic'); the names live there, once."""
    from ..briefs import lint_text
    return list(lint_text(text))


def _words(names) -> re.Pattern:
    alts = sorted({re.escape(n) for n in names}, key=len, reverse=True)
    return re.compile(r"(?<![\w-])(?:" + "|".join(alts) + r")(?![\w-])", re.I)


# -- prompt-only names: FF7 (always), the show and our cast (trait-only prompts) ----------------------

# Never in a model prompt, even though they are fine in a brief: the game this parodies, its
# characters and places (described, not named: a name pulls in FF7's designs) and the hardware brand.
WORKS = ("Final Fantasy", "FF7", "FFVII", "FF VII", "Squaresoft", "Square Enix", "Shinra", "Shin-Ra",
         "PlayStation", "Playstation", "PS1", "PSX", "Sony", "Buster Sword", "Sephiroth", "Cait Sith", "Red XIII",
         "Aerith", "Aeris", "Yuffie", "Barret", "Tifa", "Jenova", "Hojo", "Midgar")
SHOW = ("Seinfeld",)            # the show: named prompts only
# Our cast and cameos by name (mod/cast.toml, review.PEOPLE, summons): fine in a named prompt, refused
# in a trait-only one. Case-sensitive whole words, so "frank" or "a jerry can" pass.
CAST = (
    "Jerry", "George", "Elaine", "Susan", "Kramer", "Cosmo", "Lil Jerry", "Air Bud", "Peterman", "Uncle Leo", "Leo", "Frank",
    "Costanza", "Benes", "Newman", "Babs", "Pitt", "Mr. Pitt", "Whatley", "Bookman", "Sue Ellen", "Mischke",
    "Kruger", "Lippman", "Puddy", "Bob", "Cedric", "Mulva", "Bania", "Mickey", "Babu", "Sidra", "Estelle",
    "Poppie", "Morty", "Maestro", "Steinbrenner", "Mr. Stein", "Lloyd", "Braun", "Mrs. Ross", "Davola",
    "Farfel", "Rusty", "Alton", "Soup Nazi", "Jackie C.", "Jackie Chiles", "Chiles", "Sacamano", "Merv", "Gwen",
    "Helen", "Klompus", "Jack Klompus", "Slippery Pete", "Mr. Wilhelm", "Wilhelm", "Sid Fields", "Jimmy", "Ping",
    "Art Vandelay", "Marlene", "Seven", "Bizarro",
)
_WORKS_RE = _words(WORKS)
_SHOW_RE = _words(SHOW)
_CAST_RE = re.compile(r"(?<![\w-])(?:" + "|".join(sorted((re.escape(n) for n in CAST), key=len, reverse=True))
                      + r")(?![\w-])")
# "Seven" and "Bizarro" are names only when capitalised mid-sentence; at the start of a
# sentence they are words. The lint stays strict anyway: rephrase ("the seventh", ...).


def lint_prompt(text: str, names: bool = True) -> list[str]:
    """Everything wrong with `text` as an image-model prompt ([] = fine). Brands
    are refused outright here, even next to "generic": a model draws the name.
    `names=False`: a trait-only prompt (no show, no cast names)."""
    from ..briefs import BRANDS, TITLE
    text = TITLE.sub("the game's title", text)          # FINAL SEINFELD VII: the logo's lettering
    hits = brief_lint(text)
    hits += [f"brand: {m.group(0)!r}" for m in BRANDS.finditer(text)]
    hits += [f"names a work or brand of the original: {m.group(0)!r}" for m in _WORKS_RE.finditer(text)]
    if not names:
        hits += [f"names the show in a trait-only prompt: {m.group(0)!r}" for m in _SHOW_RE.finditer(text)]
        hits += [f"names a cast member in a trait-only prompt (describe traits instead): {m.group(0)!r}"
                 for m in _CAST_RE.finditer(text)]
    seen: list[str] = []
    for h in hits:
        if h not in seen:
            seen.append(h)
    return seen


def check_prompt(text: str, where: str = "prompt", names: bool = True) -> None:
    hits = lint_prompt(text, names)
    if hits:
        raise GuardError(f"{where}: refused by the likeness/branding lint: " + "; ".join(hits))


# -- inputs: never an actor photo ----------------------------------------------------------------------

# The menu portraits are show-era cast photos (a deliberate joke, docs/ART.md §1); they and their
# sources never go into image generation (GAME_DESIGN §9.4).
PHOTO_DIRS = ("mod/graphics/menu/", "mod/graphics/source/")


def check_refs(paths, where: str = "references") -> None:
    """Refuse reference images that are actor photos (the menu portraits and their sources)."""
    from ..config import ROOT
    for p in paths:
        try:
            rel = Path(p).resolve().relative_to(ROOT.resolve()).as_posix()
        except (ValueError, OSError):
            rel = str(p)
        if any(rel.startswith(d) or f"/{d}" in f"/{rel}" for d in PHOTO_DIRS):
            raise GuardError(f"{where}: {rel} is a cast photo (menu portraits); photos are never inputs to image "
                             "generation (GAME_DESIGN §9.4)")


# -- secrets -------------------------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")


def _key_material() -> list[str]:
    try:
        k = KEY_FILE.read_text().strip()
    except OSError:
        return []
    return [k] if len(k) >= 16 else []


def api_key() -> str:
    """The OpenAI key, read when a call is made; never stored, printed or written."""
    try:
        k = KEY_FILE.read_text().strip()
    except OSError as e:
        raise GuardError(f"no OpenAI key at {KEY_FILE} ({e.strerror})") from None
    if not k:
        raise GuardError(f"{KEY_FILE} is empty")
    return k


def assert_no_secrets(text: str, where: str = "record") -> None:
    """Refuse to write `text` if it holds the API key or anything shaped like one."""
    for k in _key_material():
        if k in text:
            raise GuardError(f"{where}: refusing to write the API key")
    if _TOKEN_RE.search(text):
        raise GuardError(f"{where}: refusing to write something that looks like an API key (sk-…)")

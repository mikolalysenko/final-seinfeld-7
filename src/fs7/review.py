"""Art review: the inventory of in-scope assets, their review state, coverage.

Scope (docs/GAME_DESIGN.md §9.9–9.11): Seinfeld are the party, the named
cast, the critical encounters (story bosses), the 16 summons and the movies;
FF7's are the sets (maps, arenas), crowds, random encounters and the
ordinary bestiary. `inventory()` lists exactly that, grouped for the board:

* characters: field model (BCX), battle models (party files, weapon-arm
  variants, Uncle Leo's forms, the bosses who are characters), concept sheets;
  the named cast's map models and the party's costume models in the maps' BSX
  (fieldmodel/cast.py, T089): one asset per character and costume, every BSX
  copy (MAP-NN) an instance in view.model.instances and a source
* bosses: the story bosses who are monsters or machines (§7.2), by cameo
  (Disc-1 story bosses P1, Disc 2 P2, optional bosses P3)
* summons: one asset per Cameo (creature model, textures, effect)
* movies: one asset per movie (spec: picture, sound cues, subtitles) and one
  per shot (generated video), from mod/movies/storyboard/
* portraits: the menu portraits and the naming-screen copies
* ui: title logo, window graphics, any other replaced TIM

* concept: one per subject (`concept/jerry`, `concept/summon/shiva`), the
  sheets in mod/graphics/concept/ that belong to it, plus `concept/CA-xx` for
  sheets no subject claims (style bible, line-up, sets)
* music: one asset per cue in mod/music/*.score (`music/<cue>`, T103): where it
  plays (hooks.toml, mapsongs.toml, the FF7 song it replaces), the FF7 song it
  replaces or blends, the show's clips it is transcribed from;
  and one per FF7 song re-voiced in place (`music/revoice/<key>`, mod/music/revoice.toml,
  T106): stages reference (FF7's song) -> render -> ingame, FF7's original next to the re-voiced take

Each asset is a **pipeline of stages**, each with its own status, notes and
submitted snapshots (`PIPES`): models (characters, bosses, summons) go
concept -> template -> wip -> final -> ingame; portraits and UI concept ->
template -> final -> ingame; a movie shot storyboard -> keyframe -> layout
-> encoded -> ingame; a whole movie storyboard -> final -> encoded -> ingame;
a music cue reference -> score -> render -> ingame.
Where each stage's content comes from (`stage_content`):

    concept     mod/graphics/concept/CA-xx-<name>.png (the subject's concept asset; masters on the NAS: $FS7_WORK/art/CA-xx/)
    template    $FS7_WORK/templates/<kind>-<NAME>/index.json (fs7 template, T094)
    wip         mod/graphics/wip/<asset id>/*.png (small exports in git; .blend/.kra/.psd sources: $FS7_WORK/art/<asset id>/)
    final       the files the build reads (`sources`; FF7's original when there are none)
    ingame      in-game shots: fs7 review shot, try sheets, scenario sheets (`ingame_shots`)
    storyboard  the shot's section of mod/movies/storyboard/<NAME>.md (the whole file for the movie)
    keyframe    $FS7_WORK/movies/<NAME>/gen/shotNN/key.png, key_last.png (over first.png/last.png)
    layout      $FS7_WORK/movies/<NAME>/gen/shotNN/out.mp4 (the generated shot)
    encoded     out/<branch>/movies/<NAME>.mp4 (fs7 movie encode / the build)
    reference   music: the clips the score names under $FS7_WORK/music-ref/, FF7's song for a blend
    score       music: mod/music/<cue>.score and its includes
    render      music: the score through fs7.sampler (main stage; hash adds voices.toml, samples.toml)
    ingame      music: takes recorded through the game's sound driver (store recordings/<cue>/,
                T101 scenario WAVs, make audio-check), matched to the version they recorded

A stage's **content hash** covers exactly its files, so a status (ready,
approved, changes requested) is tied to what was reviewed and goes stale
when the files change; "original" is the final stage of an asset with no
mod files. Events written before stages existed belong to the asset's main
stage (`MAIN`: final, or layout for a shot), whose hash is the asset's
`content_hash`.

Review state lives on the NAS, outside every checkout, so it survives
worktrees and both the studio (Mikola, often from the main checkout) and
agents (`fs7 review`, from task worktrees) write the same store:

    $FS7_WORK/review/             (FS7_REVIEW overrides)
      events/<asset id>/<time>-<who>-<rand>.json   one file per status/note/shot (with its stage), never edited
      snapshots/<hash>/<mod-relative path>         a stage's files as submitted (ready/approved)
      files/<event id>.png                         attached in-game shots
      thumbs/<key>.png                             thumbnails (server renders, browser fallbacks, movie stills)
      checks/<key>.json, .png                      animation template checks (T094) per content hash

One file per event means concurrent writers never clash (no locks over NFS).
`fs7 review export` snapshots every event into one JSONL file for git
(default mod/review.jsonl); `fs7 review import` restores it.

Concept candidates (T115 generates them from T114's briefs, T116 reviews
them): every generated image, with a JSON sidecar, under
$FS7_WORK/art/<brief id>/concept/r<NN>/ (`candidates`). A brief's
candidates belong to the concept stage of its subject's concept asset (a
KF- brief's to its shot's keyframe stage; `brief_owner`). The board records
pick / reject / reset and per-candidate notes as ordinary events of that
stage with `candidate` set; `concept_picks` is what the export reads.
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config

STATUSES = ("original", "wip", "ready", "approved", "changes")
LABELS = {"original": "original", "wip": "WIP", "ready": "ready for review", "approved": "approved",
          "changes": "changes requested", "none": "not started"}
ORIGINAL = "original"          # content hash of an asset that has no mod files
GROUPS = ("characters", "bosses", "summons", "movies", "portraits", "ui", "music")
SKIP = (".DS_Store",)

# -- pipeline stages ---------------------------------------------------------------------
PIPES = {
    "model": ("concept", "template", "wip", "final", "ingame"),
    "image": ("concept", "template", "final", "ingame"),
    "shot": ("storyboard", "keyframe", "layout", "encoded", "ingame"),
    "movie": ("storyboard", "final", "encoded", "ingame"),
    "concept": ("concept",),
    "music": ("reference", "score", "render", "ingame"),
    "revoice": ("reference", "render", "ingame"),
}
MUSIC_PIPES = ("music", "revoice")     # the Music group's pipes: cues (mod/music/*.score), re-voiced FF7 songs (T106)
# A new kind of asset (e.g. music: reference -> score -> render -> ingame, T103) is a GROUPS entry, a PIPES
# entry, its MAIN stage, a PIPE_OF kind, STAGES/STAGE_LABELS/STAGE_SHORT/STAGE_HELP entries for new stages, and
# a STAGE_HOOKS function per new stage: (asset, ctx, detail) -> StageContent; put
# info["previews"] = {"original": spec, "current": spec} (studio/thumbs.py specs) to give it pictures.
# A hook keyed "<pipe>:<stage>" takes that stage over for one pipe only (music's in-game stage, T103).
STAGE_HOOKS: dict = {}
MAIN = {"model": "final", "image": "final", "shot": "layout", "movie": "final", "concept": "concept",
        "music": "render", "revoice": "render"}
PIPE_OF = {"field-model": "model", "battle-model": "model", "summon": "model", "portrait": "image", "image": "image",
           "shot": "shot", "movie": "movie", "concept": "concept", "cue": "music",
           "revoice": "revoice"}
STAGES = ("concept", "reference", "storyboard", "score", "template", "keyframe", "wip", "layout", "final", "render",
          "encoded", "ingame")
STAGE_LABELS = {"concept": "concept", "template": "template", "wip": "WIP / blockout", "final": "final",
                "ingame": "in game", "storyboard": "storyboard", "keyframe": "keyframe",
                "layout": "layout / generated", "encoded": "encoded",
                "reference": "reference", "score": "score", "render": "render (sampler)"}
STAGE_SHORT = {"concept": "C", "template": "T", "wip": "W", "final": "F", "ingame": "G", "storyboard": "S",
               "keyframe": "K", "layout": "L", "encoded": "E", "reference": "R", "score": "S", "render": "P"}
STAGE_HELP = {        # where a stage's content goes ({id}, {ca}, {template}, {movie}, {shot} filled in per asset)
    "concept": "sheets: mod/graphics/concept/{ca}-<name>.png (at most 1600 px; layered masters: $FS7_WORK/art/{ca}/)",
    "template": "fs7 template (T094) -> $FS7_WORK/templates/{template}/index.json",
    "wip": "PNG exports (blockouts, paint-overs, renders): mod/graphics/wip/{id}/; .blend/.kra/.psd sources: "
           "$FS7_WORK/art/{id}/",
    "final": "the files the build reads (mod/models, mod/graphics, mod/summons, mod/movies)",
    "ingame": "fs7 model try / fs7 battlemodel try, fs7 scenario run, or fs7 review shot {id} PNG",
    "storyboard": "mod/movies/storyboard/{movie}.md, section '## shot {n}' (docs/FMV.md)",
    "keyframe": "fs7 movie prep {movie}, then restyle first.png as $FS7_WORK/movies/{movie}/gen/shot{shot}/key.png",
    "layout": "the generated shot: $FS7_WORK/movies/{movie}/gen/shot{shot}/out.mp4",
    "encoded": "fs7 movie encode {movie} (or a build) -> out/<branch>/movies/{movie}.mp4",
    "reference": "the show's clips in $FS7_WORK/music-ref/ (fs7 music fetch), named in the score's comments: "
                 "'# reference: <path>', '# reference: ff7:<song>', riff-NN",
    "score": "mod/music/{cue}.score: edit it in the Music tab (#music/{cue}); syntax in docs/MUSIC.md",
    "render": "the score played by fs7.sampler from the game's samples and FF7's voices (no reverb, envelopes "
              "approximate); cached in $FS7_WORK/review/thumbs/",
    "music:ingame": "recorded through the game's sound driver in the emulator (the studio records missing takes in "
                    "the background, ~7 s each, from out/<branch>/final-seinfeld-7-disc1.bin, else main's build); "
                    "also T101 scenario WAVs and make audio-check takes (out/<branch>/audio-check/)",
    "revoice:reference": "FF7's own song (from the player's disc, played by fs7.sampler): the re-voicing keeps its "
                         "melody and arrangement",
    "revoice:render": "mod/music/revoice.toml [{revoice}]: FF7's song with the swaps applied (soundtrack.revoice), "
                      "played by fs7.sampler (first 60 s; drum-mode kit swaps are not heard here); cached in "
                      "$FS7_WORK/review/thumbs/",
    "revoice:ingame": "the re-voiced song through the game's sound driver (the studio records it in the background "
                      "from out/<branch>/final-seinfeld-7-disc1.bin, else main's build; a song over the title slot's "
                      "5312 bytes can't be recorded this way); T101 scenario WAVs of the song in a build (live, "
                      "version unknown)",
}
WIP_DIR = "graphics/wip"       # mod/graphics/wip/<asset id>/*.png: small WIP exports, in git
ART_DIR = "art"                # $FS7_WORK/art/<asset id>/ and art/CA-xx/: big sources (.blend, .kra, .psd), NAS only
TEMPLATES_DIR = "templates"    # $FS7_WORK/templates/<kind>-<NAME>/index.json (fs7 template, T094): field-CLOUD,
                               # battle-BARRETT2, summon-SIVA (creature file), portrait-CLOUD, naming-NAMEMENU,
                               # movie-EARITHDD (a sheet per shot: "shot": n)
IMAGES = (".png", ".jpg", ".jpeg")


class ReviewError(ValueError):
    pass


def store_root() -> Path:
    env = os.environ.get("FS7_REVIEW")
    return Path(env).expanduser() if env else config.WORK / "review"


# -- the cast and what each one owns ---------------------------------------------------

@dataclass(frozen=True)
class Battle:
    model: str                       # ENEMY6/CLOUD.LZS -> "CLOUD"
    label: str
    copies: tuple[str, ...] = ()     # byte-identical files other fights load (replace them all)
    priority: str | None = None
    chapter: int | None = None
    note: str = ""
    pose: str | None = None          # thumbnail pose: this animation's middle frame (variants that share a mesh)


@dataclass(frozen=True)
class Who:
    key: str
    name: str
    ff7: str
    priority: str
    chapter: int | None              # first appearance (docs/STORY.md chapters); None = optional
    concept: str                     # docs/ART_PLAN.md concept sheet id
    field: tuple[str, ...] = ()
    battle: tuple[Battle, ...] = ()
    portraits: tuple[str, ...] = ()
    party: bool = False
    group: str = "characters"


P = Battle
PARTY = (
    Who("jerry", "Jerry", "Cloud", "P1", 1, "CA-10", ("CLOUD",),
        (P("CLOUD", "battle model"), P("HICLOUD", "battle model, high detail")), ("CLOUD", "PCLOUD"), True),
    Who("george", "George", "Barret", "P1", 1, "CA-11", ("BALLET",),
        tuple(P(n, f"battle model, arm {i + 1}", pose="anim30",
                note="" if not i else "same mesh as BARRETT; its gun-arm attack animations differ "
                                      "(the thumbnail shows one, mid-attack)")
              for i, n in enumerate(("BARRETT", "BARRETT2", "BARRETT3", "BARRETT4"))), ("BARRE",), True),
    Who("elaine", "Elaine", "Tifa", "P1", 2, "CA-12", ("TIFA",), (P("TIFA", "battle model"),), ("TIFA",), True),
    Who("susan", "Susan", "Aeris", "P1", 3, "CA-13", ("EARITH",), (P("EARITH", "battle model"),), ("EARITH",), True),
    Who("kramer", "Kramer", "Yuffie", "P2", None, "CA-14", ("YUFI",), (P("YUFI", "battle model"),), ("YUFI",), True),
    Who("air-bud", "Air Bud", "Red XIII", "P2", 5, "CA-15", ("RED",), (P("RED13", "battle model"),), ("RED",),
        True),
    Who("peterman", "Peterman", "Cait Sith", "P2", 7, "CA-16", ("KETCY",), (P("KETCY", "battle model"),),
        ("KETC",), True),
    Who("uncle-leo", "Uncle Leo", "Vincent", "P2", 8, "CA-17", ("VINCENT",),
        (P("VINSENT", "battle model, camera 1", pose="anim31"),
         P("VINSENT2", "battle model, camera 2", pose="anim31",
           note="same mesh as VINSENT; its gun attack animations differ (the thumbnail shows one)"),
         P("VINSENT3", "battle model, camera 3", pose="anim31",
           note="same mesh as VINSENT; its gun attack animations differ (the thumbnail shows one)"),
         P("GALL", "Leo, Ignored (Galian Beast)"),
         P("DEATHGIG", "Leo, Proud Father (Death Gigas)"), P("HELLMASK", "Leo, Carving (Hellmasker)"),
         P("CHAOS", "Leo, Unacknowledged (Chaos)")), ("BINS",), True),
    Who("frank", "Frank", "Cid", "P2", 9, "CA-18", ("CID",), (P("CID", "battle model"),), ("CIDO",), True),
)
CAST = (
    Who("newman", "Newman", "Sephiroth", "P1", 6, "CA-20", (),
        (P("SEFIROS", "battle model (Kalm flashback guest)"),
         P("ENEMY332", "Newman, final duel", priority="P3", chapter=17),
         P("ENEMY325", "Bizarro Newman, part 1", ("ENEMY328",), "P3", 17),
         P("ENEMY326", "Bizarro Newman, part 2", ("ENEMY329",), "P3", 17),
         P("ENEMY327", "Bizarro Newman, part 3", ("ENEMY330",), "P3", 17),
         P("ENEMY331", "Safer·Newman, the One-Winged Mailman", priority="P3", chapter=17)), ("PCEFI",)),
    Who("bob", "Bob", "Reno", "P1", 3, "CA-23", (),
        (P("ENEMY048", "boss", ("ENEMY127", "ENEMY274", "ENEMY297")),)),
    Who("cedric", "Cedric", "Rude", "P1", 3, "CA-23", (),
        (P("ENEMY128", "boss", ("ENEMY275", "ENEMY281", "ENEMY298")),)),
    Who("mulva", "Mulva", "Elena", "P1", 7, "CA-23", (), (P("ENEMY296", "boss"),)),
    Who("mr-pitt", "Mr. Pitt", "Rufus", "P2", 5, "CA-25", (), (P("ENEMY068", "boss"),)),
    Who("farfel", "Farfel", "Dark Nation", "P2", 5, "CA-25", (), (P("ENEMY069", "boss (Pitt's dog)"),)),
    Who("babs", "Babs", "Jenova", "P2", 7, "CA-45", (),
        (P("ENEMY095", "Babs·BIRTH"), P("ENEMY196", "Babs·LIFE", chapter=11),
         P("ENEMY234", "Babs·DEATH", chapter=12), P("ENEMY324", "Babs·SYNTHESIS", chapter=17))),
    Who("lloyd", "Lloyd Braun", "Dyne", "P2", 7, "CA-46", (), (P("ENEMY111", "boss"),)),
    Who("kruger", "Kruger", "Palmer", "P2", 9, "CA-46", (), (P("ENEMY164", "boss"),)),
    Who("whatley", "Whatley", "Hojo", "P3", 15, "CA-47", (),
        (P("ENEMY305", "Whatley"), P("ENEMY306", "Whatley DDS"), P("ENEMY307", "Whatley DDS, right arm"),
         P("ENEMY308", "Whatley DDS, left arm"), P("ENEMY309", "Re-Gifted Whatley"))),
    Who("jimmy", "Jimmy", "Gorky", "P3", None, "CA-46", (), (P("ENEMY178", "Wutai pagoda"),)),
    Who("ping", "Ping", "Shake", "P3", None, "CA-46", (), (P("ENEMY179", "Wutai pagoda"),)),
    Who("sid-fields", "Sid Fields", "Chekhov", "P3", None, "CA-46", (), (P("ENEMY180", "Wutai pagoda"),)),
    Who("mr-wilhelm", "Mr. Wilhelm", "Staniv", "P3", None, "CA-46", (), (P("ENEMY181", "Wutai pagoda"),)),
    Who("kramers-father", "Kramer's father", "Godo", "P3", None, "CA-29", (), (P("ENEMY182", "Wutai pagoda top"),)),
    # FF7's chocobos are giant chickens (docs/AIR_BUD.md "The chickens", T564); field copies in fieldmodel/cast.py
    Who("chicken", "Chicken", "Chocobo", "P2", 7, "CA-29", (),
        (P("ENEMY339", "the wild chicken (the tracks on the world map)",
           tuple(f"ENEMY{n}" for n in range(340, 353))),)),
)



def _boss(key, cameo, ff7, priority, chapter, concept, *battle):
    return Who(key, cameo, ff7, priority, chapter, concept, (), battle, (), False, "bosses")


# Story bosses who are monsters or machines (GAME_DESIGN §7.2, decision §9.9 refined 2026-11-07).
BOSSES = (
    _boss("muffin-stumper", "Vandelay Muffin Stumper", "Guard Scorpion", "P1", 1, "CA-40", P("ENEMY022", "boss")),
    _boss("close-talker-3000", "Close-Talker 3000", "Air Buster", "P1", 3, "CA-41", P("ENEMY033", "boss")),
    _boss("lopper", "The Lopper", "Aps", "P1", 4, "CA-42", P("ENEMY037", "boss")),
    _boss("pig-man", "The Pig Man", "Sample:H0512", "P1", 5, "CA-43", P("ENEMY064", "boss"),
          P("ENEMY065", "piglets (Sample:H0512-opt)")),
    _boss("lobby-photo-board", "The Lobby Photo Board", "Hundred Gunner", "P1", 5, "CA-43",
          P("ENEMY066", "phase 1 (Hundred Gunner)"), P("ENEMY067", "phase 2, flying (Heli Gunner)")),
    _boss("bottle-deposit-truck", "The Bottle-Deposit Truck", "Motor Ball", "P1", 5, "CA-44", P("ENEMY071", "boss")),
    _boss("oil-bladder", "The Kramerica Oil Bladder", "Bottomswell", "P1", 7, "CA-46", P("ENEMY091", "boss"),
          P("ENEMY092", "the bubble (Waterpolo)")),
    _boss("lesser-babka", "The Lesser Babka", "Gi Nattak", "P1", 8, "CA-46", P("ENEMY139", "boss"),
          P("ENEMY138", "crumbs (Soul Fire)")),
    _boss("jack-klompus", "Jack Klompus", "Materia Keeper", "P1", 8, "CA-46", P("ENEMY163", "boss")),
    _boss("restaurant-dragon", "The Restaurant Dragon", "Red Dragon", "P1", 10, "CA-46", P("ENEMY193", "boss")),
    _boss("pickup-window", "The Pickup Window", "Demons Gate", "P1", 10, "CA-46", P("ENEMY195", "boss")),
    _boss("low-high-talker", "The Low Talker & the High Talker", "Schizo", "P1", 12, "CA-46",
          P("ENEMY228", "right head"), P("ENEMY229", "left head")),
    # Keep the review IDs so earlier Carry Armor art and feedback remain accessible.
    Who("armoire", "Elmo", "Carry Armor", "P2", 14, "CA-47", ("DEL2-06",),
        (P("ENEMY258", "Elmo in the hug machine"), P("ENEMY259", "right hug mitt"),
         P("ENEMY260", "left hug mitt")), group="bosses"),
    _boss("bookmobile", "The Bookmobile", "Proud Clod", "P2", 15, "CA-47", P("ENEMY299", "boss"),
          P("ENEMY300", "core (Jamar Armor)")),
    _boss("express", "Express (Automated Mail Truck)", "Diamond Weapon", "P2", 15, "CA-48", P("ENEMY010", "boss")),
    _boss("priority", "Priority (Automated Mail Truck)", "Ultimate Weapon", "P3", 14, "CA-48",
          P("ENEMY333", "boss", note="variants ENEMY334-336 differ (animations): check each")),
    _boss("seven", "Seven", "Lost Number", "P3", None, "CA-46", P("ENEMY154", "form 1"), P("ENEMY155", "form 2"),
          P("ENEMY156", "form 3")),
    _boss("smog-strangler", "The Smog Strangler", "Rapps", "P3", None, "CA-46", P("ENEMY177", "boss")),
    _boss("emerald", "Emerald Weapon (superboss)", "Emerald Weapon", "P3", None, "CA-48", P("ENEMY013", "boss")),
    _boss("ruby", "Ruby Weapon (superboss)", "Ruby Weapon", "P3", None, "CA-48", P("ENEMY011", "boss"),
          P("ENEMY012", "tentacle")),
)
PEOPLE = PARTY + CAST + BOSSES
SUMMON_P1 = 8                    # CA-60: the first eight summons are P1, CA-61 the rest P2
# docs/ART_PLAN.md sheets that also cover a subject besides its own CA id
EXTRA_CONCEPT = {"newman": ("CA-49",), "whatley": ("CA-26",), "kruger": ("CA-27",), "lloyd": ("CA-29",)}
CONCEPT = re.compile(r"^(CA-\d\d[A-Z]?)(?:-([A-Za-z0-9_-]+))?\.png$")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower().replace("·", "-")).strip("-")


@dataclass
class Asset:
    id: str                          # stable, path-like: jerry/battle/CLOUD, summon/shiva, movie/EARITHDD/shot03
    group: str                       # characters | summons | movies | portraits | ui
    subject: str                     # board section: jerry, summon/shiva, movie/EARITHDD
    subject_title: str
    kind: str                        # field-model | battle-model | summon | movie | shot | portrait | image | concept
    title: str
    priority: str
    chapter: int | None
    sources: list[str] = field(default_factory=list)   # mod-relative files/folders ("x.toml#a,b" = those tables)
    work: list[str] = field(default_factory=list)      # $FS7_WORK-relative files (generated video)
    view: dict = field(default_factory=dict)           # how the studio shows it (models, images, shot frames)
    shot_keys: list[str] = field(default_factory=list) # in-game shot names: out/*/shots/**/<key>-sheet.png
    note: str = ""
    concept: str | None = None       # the concept asset whose sheets are this asset's concept stage
    template: str | None = None      # $FS7_WORK/templates/<template>/ (T094), e.g. battle-CLOUD

    @property
    def pipe(self) -> str:
        return PIPE_OF.get(self.kind, "image")

    @property
    def stages(self) -> tuple[str, ...]:
        return PIPES[self.pipe]

    @property
    def main(self) -> str:
        return MAIN[self.pipe]


def _chapter(text: str) -> int | None:
    m = re.search(r"\bCh\.\s*(\d+)", text)
    return int(m.group(1)) if m else None


def _title(name: str, ff7: str) -> str:
    return f"{name} ({ff7})" if ff7 else name


def _field_cast() -> list[Asset]:
    """The named cast's map models (T089, fieldmodel/cast.py): one asset per character and costume whose
    instances are every BSX copy (MAP-NN); replacing some but not all is partial (`row`, `coverage`)."""
    from .fieldmodel import cast
    people = {w.key: w for w in PEOPLE}
    npcs = {n.key: n for n in cast.NPCS}
    out = []
    for c in cast.COSTUMES:
        w = people.get(c.subject) or npcs[c.subject]
        n, maps = len(c.instances), len(c.maps)
        where = f"{maps} map{'s' if maps > 1 else ''}" if n == maps else f"{n} models on {maps} maps"
        note = (f"Every map's BSX has its own copy: replace all {n} (mod/models/field/<MAP>-<NN>.glb, the final "
                f"stage's files), or the others still show FF7's. {cast.face_note(c)}"
                + (f" {c.note[0].upper()}{c.note[1:]}." if c.note else ""))
        out.append(Asset(c.id, "characters", c.subject, _title(w.name, w.ff7), "field-model",
                         f"field model: {c.label} ({where})", c.priority or w.priority, c.chapter or w.chapter,
                         view={"model": {"kind": "field", "name": c.rep, "instances": list(c.instances)}},
                         shot_keys=[f"field-{i.lower()}" for i in c.instances] + [f"field-{c.key.lower()}"],
                         note=note, template=f"field-{c.rep}",
                         # an NPC off review.PEOPLE: its concept briefs are on the loose card of its CA id
                         concept=f"concept/{c.subject}" if c.subject in people else f"concept/{w.concept}"))
    return out


def instances_state(a: dict | Asset, mod: Path) -> dict | None:
    """A cast map model's instances (T089): {total, replaced, missing} from the glTFs mod/ has now."""
    view = a["view"] if isinstance(a, dict) else a.view
    names = (view.get("model") or {}).get("instances")
    if not names:
        return None
    folder = mod / "models" / "field"
    have = [i for i in names if any((folder / f"{i}{s}").exists() for s in (".glb", ".gltf"))]
    return {"total": len(names), "replaced": len(have), "missing": [i for i in names if i not in have]}


def inventory(mod: Path | None = None, work: Path | None = None) -> list[Asset]:
    """Every in-scope asset. Needs only mod/ and (for movie shots) the
    extraction's info.json; game files are not read."""
    mod = mod or config.MOD
    work = work or config.WORK
    out: list[Asset] = []
    for w in PEOPLE:
        subj = _title(w.name, w.ff7)
        cid = f"concept/{w.key}"
        for name in w.field:
            source = name if "-" in name else f"{name}.BCX"
            out.append(Asset(f"{w.key}/field/{name}", "characters", w.key, subj, "field-model",
                             f"field model ({source})", w.priority, w.chapter,
                             view={"model": {"kind": "field", "name": name}},
                             shot_keys=[f"field-{name.lower()}"], concept=cid, template=f"field-{name}"))
        for i, b in enumerate(w.battle):
            note = f"also loaded as {', '.join(b.copies)}: replace those too" if b.copies else b.note
            keys = [f"battle-{b.model.lower()}"] + ([_slug(w.ff7), _slug(w.name)] if i == 0 and not w.party else [])
            out.append(Asset(f"{w.key}/battle/{b.model}", w.group, w.key, subj, "battle-model",
                             f"{b.label} ({b.model})", b.priority or w.priority, b.chapter or w.chapter,
                             view={"model": {"kind": "battle", "name": b.model, "weapons": w.party and
                                             b.model not in ("GALL", "DEATHGIG", "HELLMASK", "CHAOS"),
                                             **({"pose": b.pose} if b.pose else {})}},
                             shot_keys=keys, note=note, concept=cid, template=f"battle-{b.model}"))
        for slot in w.portraits:
            out.append(Asset(f"portrait/{slot}", "portraits", "portraits", "Portraits", "portrait",
                             f"{w.name} menu portrait ({slot})", "P2", w.chapter,
                             view={"image": {"original": f"assets/common/images/MENU/{slot}.TIM",
                                             "current": f"graphics/menu/{slot}.png"},
                                   "sprite": {"how": "portrait", "file": f"MENU/{slot}.TIM",
                                              "png": f"graphics/menu/{slot}.png"}},
                             concept=cid, template=f"portrait-{slot}"))
    # what every party member becomes under FF7's Frog status (T248): one model inside BATTLE.X (partyfrog.py)
    # (T248's Shrinkage, a man in trunks; since T286 the Potato)
    out.append(Asset("potato/battle/FROG", "characters", "potato", "Potato (FF7's Frog status)", "battle-model",
                     "the figure a party member becomes (the frog model in BATTLE.X)", "P2", None,
                     sources=["models/frog"], view={"model": {"kind": "battle", "name": "FROG", "weapons": False}},
                     shot_keys=["potato"],
                     note="One model for all nine, as FF7's frog is; 17,724 bytes for the model and its twenty clips "
                          "(docs/FORMATS.md). Recipe: mod/graphics/source/models/potato.py; in game: fs7 frog record."))
    from .build import NAMING_SLOTS
    # the build copies each menu portrait into NAMEMENU.MNU's own copy (T051)
    named = [f"graphics/menu/{s}.png" for s in NAMING_SLOTS if (mod / "graphics" / "menu" / f"{s}.png").exists()]
    out.append(Asset("portrait/naming", "portraits", "portraits", "Portraits", "image",
                     "naming-screen portraits (NAMEMENU.MNU, T051)", "P1", 1, sources=named,
                     view={"image": {"original": "assets/common/images/MENU/NAMEMENU.MNU",
                                     "current": "graphics/menu"},
                           "sprite": {"how": "naming", "file": "MENU/NAMEMENU.MNU"}},
                     concept="concept/portraits", template="naming-NAMEMENU"))
    out += _field_cast()

    from .summons import MODEL_AT, SUMMONS
    for s in SUMMONS:
        models = [f for f in s.files if f in MODEL_AT]
        stem = models[0].split(".")[0] if models else None
        out.append(Asset(f"summon/{s.key}", "summons", f"summon/{s.key}", _title(s.cameo, s.ff7), "summon",
                         f"{s.cameo}: creature, textures, effect", "P1" if s.index < SUMMON_P1 else "P2", None,
                         view={"model": {"kind": "summon", "name": stem,
                                         "files": [f.split(".")[0] for f in models]}} if models else {},
                         shot_keys=[s.key], concept=f"concept/summon/{s.key}",
                         template=f"summon-{stem}" if stem else None))

    out += _movies(mod, work)
    out += _music(mod)
    out += _revoiced(mod)

    # small background edits (logos, signs, lettering; GAME_DESIGN 9.12, docs/ART.md 7): one card per map
    folder = mod / "backgrounds"
    for m in sorted(d.name for d in folder.iterdir() if d.is_dir()) if folder.is_dir() else []:
        out.append(Asset(f"ui/background/{m.upper()}", "ui", "ui", "Title and UI", "image",
                         f"{m.upper()} background: logos and signs", "P2", None, sources=[f"backgrounds/{m}"],
                         view={"image": {"original": f"extract/backgrounds/{m.upper()}/flat.png",
                                         "current": f"backgrounds/{m}"},
                               "sprite": {"how": "background", "file": f"FIELD/{m.upper()}.MIM", "map": m.upper()}},
                         shot_keys=[f"background-{m.lower()}"], concept="concept/CA-04"))
    out.append(Asset("ui/title", "ui", "ui", "Title and UI", "image", "title logo", "P3", 1,
                     view={"image": {"original": "assets/common/images/BATTLE/TITLE.BIN",
                                     "current": "graphics/title.png"},
                           "sprite": {"how": "title", "file": "BATTLE/TITLE.BIN", "png": "graphics/title.png"}},
                     concept="concept/ui", template="ui-TITLE"))
    out.append(Asset("ui/opening", "ui", "ui", "Title and UI", "image",
                     "FFVII-style opening, parody credits and microphone", "P1", 1,
                     sources=["graphics/opening", "graphics/tim/MENU/SAVEMENU.MNU"],
                     view={"image": {"original": "assets/common/images/MENU/SAVEMENU.MNU/004edc-150x150-8bpp.png",
                                     "current": "graphics/opening/title-card.png"},
                           "sprite": {"how": "opening", "file": "MOVIE/OPENING.BIN"}},
                     shot_keys=["opening-title", "opening-publisher", "opening-menu"]))
    # Demo: Reactor (T294, docs/DEMO.md): its loadout and gated field edits; in game,
    # `python -m fs7.demo play`'s sheet of the whole mission from the demo card
    out.append(Asset("ui/demo", "ui", "ui", "Title and UI", "image",
                     "Demo: Reactor, the bombing mission from a memory-card quick start (make demo-save)", "P2", 1,
                     sources=["demo"], shot_keys=["demo-run"],
                     view={"previews": {"original": {"text": "FF7 has no quick start (its 1997 demo disc was a disc of its own)"},
                                        "current": {"text": "mod/demo/demo.toml: the loadout and the gated field edits"}}}))
    out.append(Asset("ui/window", "ui", "ui", "Title and UI", "image", "window graphics, cursor (INIT/WINDOW.BIN)",
                     "P3", None, view={"image": {"original": "assets/common/images/INIT/WINDOW.BIN",
                                                 "current": "graphics/tim/INIT/WINDOW.BIN"},
                                       "sprite": {"how": "tims", "file": "INIT/WINDOW.BIN"}},
                     concept="concept/ui", template="ui-WINDOW"))
    out += _concepts(mod)
    _resolve_sources(out, mod)
    out += _other_tims(out, mod)
    return out


def _movies(mod: Path, work: Path) -> list[Asset]:
    out = []
    boards = sorted((mod / "movies" / "storyboard").glob("*.md"))
    for path in boards:
        name = path.stem
        text = path.read_text()
        first = text.splitlines()[0] if text else name
        title = first.lstrip("# ").split(":", 1)[-1].strip() or name
        chapter = _chapter("\n".join(text.splitlines()[:4]))
        subj = f"movie/{name}"
        out.append(Asset(subj, "movies", subj, f"{name}: {title}", "movie", "whole movie: picture, sound, subtitles",
                         "P1", chapter, view={"movie": {"name": name}}, shot_keys=[name.lower()],
                         template=f"movie-{name}"))
        shots = _shots(name, text, work)
        for s in shots:
            n = s["shot"]
            sid = f"{subj}/shot{n:02d}"
            desc = s.get("text", "")
            out.append(Asset(sid, "movies", subj, f"{name}: {title}", "shot", f"shot {n}" + (f": {desc}" if desc else ""),
                             "P1", chapter, work=[f"movies/{name}/gen/shot{n:02d}/out.mp4"],
                             view={"shot": {"movie": name, "shot": n, "first": s.get("first"), "last": s.get("last")}},
                             template=f"movie-{name}"))
    return out


def _shots(name: str, text: str, work: Path) -> list[dict]:
    """Shots from the extraction (frames) and the storyboard (what happens)."""
    sections = {}
    for m in re.finditer(r"^## shot (\d+)\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S):
        body = " ".join(m.group(2).split())
        body = re.sub(r"^[\d:.–-]+,\s*f\d+[–-]\d+\.\s*", "", body)
        sections[int(m.group(1))] = body[:140] + ("…" if len(body) > 140 else "")
    info = work / "movies" / name / "info.json"
    shots = []
    try:
        shots = json.loads(info.read_text()).get("shots", [])
    except (OSError, ValueError):
        pass
    if not shots:
        shots = [{"shot": n} for n in sorted(sections)]
    for s in shots:
        s["text"] = sections.get(s["shot"], "")
    return shots


@dataclass(frozen=True)
class Subject:
    """Who a concept sheet can belong to: a person, a summon, the portraits, the UI."""
    key: str                         # the board section: jerry, summon/shiva, portraits, ui
    group: str
    title: str
    priority: str
    chapter: int | None
    ca: tuple[str, ...]              # docs/ART_PLAN.md concept ids
    names: tuple[str, ...]           # slugs a sheet's name may start with: CA-23-bob.png -> bob


def concept_subjects() -> list[Subject]:
    from .summons import SUMMONS
    out = [Subject(w.key, w.group, _title(w.name, w.ff7), w.priority, w.chapter,
                   (w.concept,) + EXTRA_CONCEPT.get(w.key, ()), (w.key, _slug(w.name), _slug(w.ff7)))
           for w in PEOPLE]
    out += [Subject(f"summon/{s.key}", "summons", _title(s.cameo, s.ff7), "P1" if s.index < SUMMON_P1 else "P2",
                    None, ("CA-60" if s.index < SUMMON_P1 else "CA-61",), (s.key, _slug(s.cameo), _slug(s.ff7)))
            for s in SUMMONS]
    out += [Subject("portraits", "portraits", "Portraits", "P2", None, ("CA-95",), ()),
            Subject("ui", "ui", "Title and UI", "P3", None, ("CA-96", "CA-97"), ())]
    return out


def match_concept(name: str, subjects: list[Subject], owners: dict[str, str] | None = None
                  ) -> tuple[str, list[Subject]]:
    """(CA id, the subjects a sheet belongs to). CA-23-bob.png -> Bob only;
    CA-23-turks.png -> every subject with CA-23 (Bob, Cedric, Mulva); a CA id
    no subject has (CA-01 style bible) -> []. `owners` (brief id -> board subject,
    from the concept briefs): a sheet named after a brief, or a candidate of one
    (CA-60-alton.png, CA-60-alton-r01-02.png), belongs to that brief's subject
    only (T117: a CA-60 sheet showed on all eight CA-60 summons)."""
    stem = Path(name).stem
    if owners:
        for bid in sorted(owners, key=len, reverse=True):
            if stem == bid or stem.startswith(bid + "-r") or stem.startswith(bid + "_"):
                hit = [s for s in subjects if s.key == owners[bid]]
                if hit:
                    m = CONCEPT.match(name)
                    return (m.group(1)[:5] if m else bid[:5]), hit
    m = CONCEPT.match(name)
    ca, rest = (m.group(1), (m.group(2) or "").lower()) if m else (Path(name).stem, "")
    ca = ca[:5] if re.fullmatch(r"CA-\d\d[A-Z]", ca) else ca     # CA-48E: Emerald's sheet of CA-48
    have = [s for s in subjects if ca in s.ca]
    named = [s for s in have if any(n and (rest == n or rest.startswith(n + "-") or rest.startswith(n + "_"))
                                    for n in s.names)]
    return ca, named or have


def _brief_owners(mod: Path, keys: set[str]) -> dict[str, str]:
    """Brief id -> its board subject, for the briefs whose subject is on the board (match_concept)."""
    from . import briefs as _briefs
    try:
        return {b.id: b.subject for b in _briefs.load(mod) if b.subject in keys and b.kind != "keyframe"}
    except Exception:                      # noqa: BLE001 - a broken brief is fs7 check's to report
        return {}


def _loose_briefs(mod: Path, keys: set[str]) -> dict[str, list]:
    """CA id -> the concept briefs (fs7.briefs, T114) whose subject is not a board subject (style bible,
    props, NPCs off the board): they and their sheets go to concept/<CA id>."""
    from . import briefs as _briefs
    out: dict[str, list] = {}
    try:
        loaded = _briefs.load(mod)
    except Exception:                      # noqa: BLE001 - a broken brief is fs7 check's to report
        return out
    for b in loaded:
        if b.kind != "keyframe" and b.ca and b.subject not in keys:
            out.setdefault(b.ca, []).append(b)
    return out


def _names_loose(name: str, loose: dict[str, list]) -> bool:
    """A sheet named after a loose brief (CA-27-bookman.png, CA-29-estelle-..png)."""
    m = CONCEPT.match(name)
    if not m or not m.group(2):
        return False
    rest, ca = m.group(2).lower(), m.group(1)[:5]
    for b in loose.get(ca, []):
        for n in (b.subject, b.id.split("-", 2)[2]):
            if rest == n or rest.startswith(n + "-") or rest.startswith(n + "_"):
                return True
    return False


def _concepts(mod: Path) -> list[Asset]:
    """One concept asset per subject (its sheets; none yet is fine: the
    board then shows the CA id it is waiting for), plus one per CA id that
    no subject claims (style bible, line-up, props, NPCs off the board), for
    its sheets and for the concept briefs (T114) whose subject is not on the board."""
    folder = mod / "graphics" / "concept"
    subjects = concept_subjects()
    loose = _loose_briefs(mod, {s.key for s in subjects})
    owners = _brief_owners(mod, {s.key for s in subjects})
    sheets: dict[str, list[str]] = {s.key: [] for s in subjects}
    general: dict[str, list[str]] = {ca: [] for ca in loose}
    for png in sorted(folder.iterdir()) if folder.exists() else []:
        if png.suffix.lower() not in IMAGES or png.name.startswith("."):
            continue
        ca, who = match_concept(png.name, subjects, owners)
        if who and _names_loose(png.name, loose):
            who = []
        rel = f"graphics/concept/{png.name}"
        for s in who:
            sheets[s.key].append(rel)
        if not who:
            general.setdefault(ca, []).append(rel)
    out = []
    for s in subjects:
        out.append(Asset(f"concept/{s.key}", s.group, s.key, s.title, "concept",
                         f"concept sheets ({', '.join(s.ca)})", s.priority, s.chapter, sources=sheets[s.key],
                         view={"concept": {"ca": list(s.ca), "sheets": sheets[s.key]}}))
    for ca, files in sorted(general.items()):
        prio = min([b.priority for b in loose.get(ca, [])] or ["P1"])
        what = sorted({b.title.split(":")[0] for b in loose.get(ca, [])})
        out.append(Asset(f"concept/{ca}", "characters", "concept", "Concept sheets (style, line-up, props, NPCs)",
                         "concept", f"concept sheets {ca}" + (f": {', '.join(what)}" if what else ""), prio, None,
                         sources=files, view={"concept": {"ca": [ca], "sheets": files}}))
    return out


def _gltf_files(path: Path, _party: bool = True) -> list[Path]:
    """glTF payloads, plus adjacent party rigs used by map-only animation imports."""
    files = [path]
    doc = {}
    if path.suffix.lower() == ".gltf" and path.exists():
        try:
            doc = json.loads(path.read_text())
        except ValueError:
            return files
        for item in doc.get("buffers", []) + doc.get("images", []):
            uri = item.get("uri", "")
            if uri and not uri.startswith("data:") and "/" not in uri.replace("\\", "/").lstrip("./"):
                files.append(path.parent / uri)
    elif _party and path.suffix.lower() == '.glb' and path.exists():
        # Only the JSON chunk is needed; avoid reading large binary mesh buffers
        # again while resolving review-card dependencies.
        try:
            with path.open('rb') as f:
                header = f.read(20)
                if header[:4] == b'glTF' and header[16:20] == b'JSON':
                    doc = json.loads(f.read(int.from_bytes(header[12:16], 'little')))
        except (OSError, ValueError):
            pass
    spec = doc.get('extras', {}).get('fs7_animation_import', {})
    if _party and isinstance(spec, dict) and spec.get('map_only') is True:
        from .fieldmodel.psx import PARTY_FILES
        # Include all adjacent party candidates: Blender may drop descriptive
        # character metadata. The importer still resolves/validates the exact
        # BCX against the target disc; extra dependencies only invalidate caches.
        for p in sorted(path.parent.iterdir()):
            if p != path and p.stem.upper() in PARTY_FILES.values() and p.suffix.lower() in ('.glb', '.gltf'):
                files.extend(_gltf_files(p, _party=False))
    return files


def _rel(p: Path, mod: Path) -> str:
    return p.relative_to(mod).as_posix()


def _resolve_sources(assets: list[Asset], mod: Path) -> None:
    """Fill each asset's mod sources from what mod/ holds now (names follow the build's rules)."""
    summon_files = _summon_sources(mod)
    for a in assets:
        if a.sources:
            continue
        v = a.view
        if a.kind == "field-model":
            # a map model of the named cast is every BSX copy of it (T089): each instance's glTF, or where it goes
            for name in v["model"].get("instances") or [v["model"]["name"]]:
                found = []
                for suffix in (".glb", ".gltf"):
                    p = mod / "models" / "field" / f"{name}{suffix}"
                    found += [_rel(f, mod) for f in _gltf_files(p)] if p.exists() else []
                a.sources += found or [f"models/field/{name}.glb"]
        elif a.kind == "battle-model":
            name = v["model"]["name"]
            a.sources = [f"models/battle/{name}"]
            a.sources += sorted(_rel(p, mod) for p in (mod / "graphics" / "tim").glob(f"ENEMY*/{name}.LZS"))
        elif a.kind == "summon":
            a.sources = summon_files.get(a.id.split("/", 1)[1], [])
        elif a.kind == "portrait":
            a.sources = [v["image"]["current"]]
        elif a.kind == "image":
            a.sources = [v["image"]["current"]]
        elif a.kind == "movie":
            a.sources, a.work = _movie_sources(v["movie"]["name"], mod)


def _summon_sources(mod: Path) -> dict[str, list[str]]:
    """summon key -> the toml's art tables plus the files they name, and
    mod/graphics/tim folders of the summon's MAGIC/ files."""
    from .summons import SUMMONS, find
    out: dict[str, list[str]] = {s.key: [] for s in SUMMONS}
    folder = mod / "summons"
    for path in sorted(folder.glob("*.toml")) if folder.exists() else []:
        try:
            data = tomllib.loads(path.read_text())
            s = find(data.get("summon", path.stem))
        except (tomllib.TOMLDecodeError, KeyError, OSError):
            continue
        tables = [t for t in ("model", "textures", "effect") if t in data]
        if not tables:
            continue
        srcs = [f"summons/{path.name}#{','.join(tables)}"]
        gl = data.get("model", {}).get("gltf")
        for rel in ([gl] if isinstance(gl, str) else list((gl or {}).values())):
            srcs += [_rel(f, mod) for f in _gltf_files(folder / rel) if f.is_relative_to(mod)]
        for rel in dict(data.get("textures", {}).get("replace", {})).values():
            srcs.append(f"summons/{rel}")
        out[s.key] += srcs
    for s in SUMMONS:
        for f in s.files:
            p = mod / "graphics" / "tim" / "MAGIC" / f
            if p.exists():
                out[s.key].append(_rel(p, mod))
    return out


def _movie_sources(name: str, mod: Path) -> tuple[list[str], list[str]]:
    toml = mod / "movies" / f"{name}.toml"
    if not toml.exists():
        return [f"movies/{name}.toml"], []
    srcs, work = [f"movies/{name}.toml"], []
    try:
        from .movie import load_specs
        specs, _ = load_specs(mod)
    except Exception:          # noqa: BLE001 - a broken spec is make check's job
        specs = []
    for spec in specs:
        if spec.name != name:
            continue
        for p in (spec.video, spec.audio if isinstance(spec.audio, Path) else None,
                  *(getattr(c, "source", None) for c in spec.cues)):
            if p is None:
                continue
            p = Path(p)
            if p.is_relative_to(mod):
                srcs.append(_rel(p, mod))
            elif p.is_relative_to(config.WORK):
                work.append(p.relative_to(config.WORK).as_posix())
    return srcs, work


def _other_tims(assets: list[Asset], mod: Path) -> list[Asset]:
    """Replaced TIMs no asset claims (so nothing replaced escapes review)."""
    root = mod / "graphics" / "tim"
    if not root.exists():
        return []
    claimed = set()
    for a in assets:
        for s in a.sources:
            claimed.add(s.split("#", 1)[0])
    out, seen = [], set()
    for png in sorted(root.rglob("*.png")):
        folder = png.parent.relative_to(mod).as_posix()
        if any(folder == c or folder.startswith(c + "/") for c in claimed) or folder in seen:
            continue
        seen.add(folder)
        path = png.parent.relative_to(root).as_posix()
        sprite = {"how": "tims", "file": path}
        archive = "common"
        if path.startswith("SNOVA/"):
            sprite["disc"] = 3
            archive = "disc3"
        out.append(Asset(f"ui/tim/{path}", "ui", "ui", "Title and UI", "image", f"texture {path}", "P3", None,
                         sources=[folder], view={"image": {"original": f"assets/{archive}/images/{path}",
                                                           "current": folder},
                                                 "sprite": sprite},
                         concept="concept/ui"))
    return out


# -- music (T103) ----------------------------------------------------------------------------
# One asset per cue in mod/music/*.score: music/<cue>, stages reference -> score -> render -> ingame.
#
#   reference  the show's clips in $FS7_WORK/music-ref/ the score's comments name ("# reference: <path>",
#              riff-NN, "riffs 01 = 13") and FF7's song for a cue that blends one ("# reference: ff7:47")
#   score      mod/music/<cue>.score and the files it includes
#   render     the score through fs7.sampler: hash over the score, its includes, voices.toml and
#              samples.toml (what the build reads for this cue; the main stage)
#   ingame     takes recorded through the game's sound driver: the studio's own (review store
#              recordings/<cue>/), T101 scenario WAVs, make audio-check takes
MUSIC_REF = "music-ref"            # $FS7_WORK/music-ref/ (fs7 music fetch; the show's audio, never in git)
RECORDINGS = "recordings"          # in the review store: recordings/<cue>/<hash>-<time>.mp3 + .json; recordings/ff7/<id>
                                   # recordings/revoice/<key>/<hash>-<time> (T106)
MUSIC_SOUND = ("music/voices.toml", "music/samples.toml")     # what every cue's sound depends on besides its score
REF_LINE = re.compile(r"^\s*#\s*references?:\s*(.+?)\s*$", re.I | re.M)
REF_PATH = re.compile(r"music-ref/([\w./-]+\.(?:mp3|m4a|wav|mid))\b")
AUDIO_EXT = (".mp3", ".m4a", ".wav")
MIN_TAKE_SECONDS = 0.25             # a shorter in-game take holds none of its cue (an until_song lead-in, T131)


def score_files(mod: Path, cue: str) -> list[str]:
    """mod-relative: the cue's .score, then the files it includes (depth-first, each once)."""
    out: list[str] = []

    def walk(name: str) -> None:
        rel = f"music/{name}"
        if rel in out:
            return
        out.append(rel)
        try:
            text = (mod / rel).read_text(encoding="utf-8")
        except OSError:
            return
        for inc in re.findall(r"^include:\s*(\S+)", text, re.M):
            walk(inc)
    walk(f"{cue}.score")
    return out


def score_sha1(mod: Path, cue: str) -> str:
    """The version T101's scenario reports and make audio-check name a take by (fs7.soundtrack.score_sha1:
    sha1 over the .score bytes, then each include's bytes, depth-first, each once)."""
    from .soundtrack import score_sha1 as sha1
    return sha1(mod, cue)


def music_refs(text: str) -> list[str]:
    """Reference clips a score names ("# reference: <path under $FS7_WORK/music-ref/>", "# reference: ff7:<song>",
    riff-NN and "riffs 01 = 13" in comments, music-ref/<path>): paths (a folder ends in /) and "ff7:<song>"."""
    out: list[str] = []
    for m in REF_LINE.finditer(text):
        for item in re.split(r"[,;]\s*|\s+(?=ff7:)", m.group(1)):
            item = item.strip().removeprefix("work/").removeprefix(MUSIC_REF + "/")
            if re.fullmatch(r"ff7:\d+", item) or re.fullmatch(r"[\w./-]+", item) and ".." not in item:
                out.append(item)
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            out += [m.group(1) for m in REF_PATH.finditer(line)]
    try:
        from .studio.music import _refs_named        # riff-16, "riffs 01 = 13 = 45" (T097)
        out += [r for r in _refs_named(text) if isinstance(r, str)]
    except ImportError:
        pass
    return list(dict.fromkeys(out))


def _hook_chapters(path: Path) -> list[int | None]:
    """The "Ch. N" in the comment block above each [[hook]] of hooks.toml, in order."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for i, line in enumerate(lines):
        if line.strip() != "[[hook]]":
            continue
        j, ch = i - 1, None
        while j >= 0 and lines[j].lstrip().startswith("#"):
            ch = _chapter(lines[j]) or ch
            j -= 1
        out.append(ch)
    return out


def music_placements(mod: Path) -> dict[str, list[dict]]:
    """cue -> where the build plays it: hooks.toml [[hook]] and [save_points], mapsongs.toml swaps,
    the movie soundtrack placements, and the files and maps of the FF7 song it replaces."""
    from . import movie
    from . import soundtrack as st
    out: dict[str, list[dict]] = {}
    folder = mod / "music"
    try:
        hooks = tomllib.loads((folder / "hooks.toml").read_text()) if (folder / "hooks.toml").exists() else {}
    except tomllib.TOMLDecodeError:
        hooks = {}
    chapters = _hook_chapters(folder / "hooks.toml")
    for i, hk in enumerate(hooks.get("hook", [])):
        out.setdefault(hk.get("cue", "?"), []).append(
            {"kind": "hook", "map": hk.get("map"), "where": f"{hk.get('map')} {hk.get('entity')}.{hk.get('script')}, "
             f"{hk.get('at')}", "moment": hk.get("moment", ""), "resume": hk.get("resume", "auto"),
             "chapter": chapters[i] if i < len(chapters) else None})
    sp = hooks.get("save_points")
    if sp:
        maps = list(sp.get("maps", []))
        out.setdefault(sp.get("cue", "?"), []).append(
            {"kind": "save_points", "where": f"{len(maps)} save points (the save point's LINE entity, script 5)",
             "maps": maps, "moment": "stepping onto a save point"})
    try:
        swaps = st.load_mapsongs(mod)
    except (OSError, tomllib.TOMLDecodeError):
        swaps = []
    for w in swaps:
        out.setdefault(w.get("cue", "?"), []).append(
            {"kind": "swap", "song": w.get("song"), "where": ", ".join(w.get("maps", [])),
             "maps": list(w.get("maps", [])), "moment": w.get("moment", ""),
             "what": f"replaces song {w.get('song')} in these maps"})
    specs, _ = movie.load_specs(mod)
    for spec in specs:
        for cue in spec.cues:
            if cue.is_score:
                out.setdefault(cue.source.stem, []).append(
                    {"kind": "movie", "movie": spec.name, "at": cue.at,
                     "where": f"{spec.name} at {cue.at:.2f} s", "what": "in the movie soundtrack"})
    for cue, sid in st.REPLACES.items():
        for file, off in st.FILES.get(sid, []):
            out.setdefault(cue, []).append({"kind": "file", "song": sid, "where": file,
                                            "what": f"song {sid}" + (f" at {off:#x}" if off else " (the whole file)")})
        if sid in st.FIELD_SONGS:
            out.setdefault(cue, []).append({"kind": "field", "song": sid, "where": f"every field map that carries song {sid}"})
    return out


def _music(mod: Path) -> list[Asset]:
    """One asset per cue (mod/music/*.score): its placements, the FF7 song it replaces or blends, its references."""
    folder = mod / "music"
    if not folder.is_dir():
        return []
    from . import music
    from . import soundtrack as st
    places = music_placements(mod)
    out = []
    for path in music.score_paths(folder):
        cue = path.stem
        text = path.read_text(encoding="utf-8")
        info: dict = {"cue": cue}
        try:
            sc = music.parse(text, cue, folder)
            imports = sorted({tr.source[0] for tr in sc.tracks if tr.source})
            info.update(title=sc.title or cue, use=sc.use, seconds=round(sc.duration, 1), loop=sc.loop,
                        bpm=sc.bpm_at_bar(0))
        except music.ScoreError as e:
            imports = sorted({int(m) for m in re.findall(r"^\[[^]]+\]\s*import\s+(\d+):", text, re.M)})
            info.update(title=cue, use="", error=str(e))
        pl = places.get(cue, [])
        swap = next((p["song"] for p in pl if p["kind"] == "swap"), None)
        song = st.REPLACES.get(cue, swap)
        if song is not None and song in imports:
            relation = "blends"          # FF7's own melody (imported from the disc) with the show's rhythm section
        elif song is not None:
            relation = "replaces" if swap is None else "replaces in some maps"
        elif imports:
            song, relation = imports[0], "borrows from"
        else:
            relation = "new"
        refs = music_refs(text)
        if relation == "blends" and f"ff7:{song}" not in refs:
            refs.append(f"ff7:{song}")
        maps = next((len(p["maps"]) for p in pl if p["kind"] == "swap"), 0)
        what = ("a new cue" + (f" (song id {st.NEW_IDS[cue]})" if cue in st.NEW_IDS else "") if song is None else
                f"replaces FF7 song {song} in {maps} map{'s' if maps != 1 else ''}" if relation == "replaces in some maps"
                else f"{relation} FF7 song {song}")
        info.update(song=song, relation=relation, what=what, imports=imports, new_id=st.NEW_IDS.get(cue), refs=refs,
                    placements=pl)
        chapters = [p["chapter"] for p in pl if p.get("chapter")]
        replacing = song is not None
        sources = score_files(mod, cue) + [s for s in MUSIC_SOUND if (mod / s).is_file()]
        title = info["title"] + (f" — {what}" if replacing else "")
        out.append(Asset(f"music/{cue}", "music", "music/ff7" if replacing else "music/hooks",
                         "Cues that replace or blend FF7's songs" if replacing else
                         "Stings and jingles (field scripts, save points and movies)", "cue", title, "P1",
                         min(chapters) if chapters else None, sources=sources, view={"music": info},
                         note=info.get("error", "")))
    out.sort(key=lambda a: a.subject != "music/ff7")         # the songs FF7 players know first, then the stings
    return out


def revoice_plans(mod: Path) -> dict[str, dict]:
    """mod/music/revoice.toml: key -> plan, the entries the build applies (an AKAO id and swaps or kit entries)."""
    from . import soundtrack as st
    try:
        data = st.load_revoice(mod)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return {k: p for k, p in data.items()
            if isinstance(p, dict) and "akao" in p and ("swap" in p or "kit_entries" in p)}


def _revoiced(mod: Path) -> list[Asset]:
    """One asset per FF7 song re-voiced in place (mod/music/revoice.toml, T106): music/revoice/<key>,
    stages reference (FF7's song) -> render (the re-voiced song through the sampler) -> ingame."""
    out = []
    for key, plan in revoice_plans(mod).items():
        sid = int(plan["akao"])
        intro = list(dict.fromkeys(p.get("cue") for p in plan.get("intro", []) if p.get("cue")))
        sources = [f"music/revoice.toml#{key}", "music/samples.toml"]
        if intro:              # the one-shot intro parts are cues: their scores and FF7's voices
            sources += [f for c in intro for f in score_files(mod, c)] + ["music/voices.toml"]
        swaps = [{"channel": int(e[0]), "from": int(e[1]), "to": e[2], **({"semitones": int(e[3])} if len(e) > 3 else {})}
                 for e in plan.get("swap", [])]
        kit = [{"entry": int(e[0]), "to": e[1]} for e in plan.get("kit_entries", [])]
        track = plan.get("track", key)
        what = f"re-voices FF7 song {sid} in place"
        info = {"cue": None, "revoice": key, "song": sid, "relation": "re-voices", "what": what, "title": track,
                "use": plan.get("where", ""), "note": plan.get("note", ""), "swaps": swaps, "kit": kit,
                "intro": intro, "imports": [], "refs": [f"ff7:{sid}"],
                "placements": [{"kind": "revoice", "where": plan.get("where", "every copy of the song"),
                                "moment": "every copy of the song on the disc (field maps, world map, mini-games)"}]}
        out.append(Asset(f"music/revoice/{key}", "music", "music/revoice",
                         "FF7 songs re-voiced in place (revoice.toml)", "revoice", f"{track} — {what}", "P1", None,
                         sources=[s for s in dict.fromkeys(sources) if (mod / s.partition("#")[0]).is_file()],
                         view={"music": info}))
    return out


# -- content hashes ---------------------------------------------------------------------

_FILE_HASH: dict[tuple, str] = {}


def file_sha1(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _FILE_HASH:
        _FILE_HASH[key] = config.sha1(path)
    return _FILE_HASH[key]


def _toml_tables(path: Path, tables: list[str]) -> bytes:
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return path.read_bytes() if path.exists() else b""
    return json.dumps({t: data.get(t) for t in tables}, sort_keys=True).encode()


def expand(sources: list[str], root: Path) -> list[tuple[str, Path, list[str] | None]]:
    """(mod-relative name, file, tables or None) for every file the sources hold now."""
    out = []
    for s in sources:
        rel, _, tables = s.partition("#")
        p = root / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not f.name.startswith("._") and f.name not in SKIP:
                    out.append((f.relative_to(root).as_posix(), f, None))
        elif p.is_file():
            out.append((rel, p, tables.split(",") if tables else None))
    return out


def files_hash(sources: list[str], mod: Path, work_files: list[str] = (), work: Path | None = None) -> str | None:
    """sha1 over mod files (and $FS7_WORK files), 16 hex digits; None when there are none."""
    h = hashlib.sha1()
    n = 0
    for rel, p, tables in expand(sources, mod):
        digest = hashlib.sha1(_toml_tables(p, tables)).hexdigest() if tables else file_sha1(p)
        h.update(f"mod:{rel}:{digest}\n".encode())
        n += 1
    for rel in work_files:
        p = (work or config.WORK) / rel
        if p.is_file():
            h.update(f"work:{rel}:{file_sha1(p)}\n".encode())
            n += 1
    return h.hexdigest()[:16] if n else None


def content_hash(asset: Asset, mod: Path | None = None, work: Path | None = None) -> str:
    """The asset's main stage (final; a shot's layout): sha1 over its mod
    files and generated files (16 hex digits), or ORIGINAL when it has none."""
    return files_hash(asset.sources, mod or config.MOD, asset.work, work or config.WORK) or ORIGINAL


# -- stages: what each one holds ----------------------------------------------------------------

def storyboard(name: str, mod: Path | None = None) -> dict:
    """A movie's storyboard: {"file", "title", "brief" (before the first shot), "shots": {n: text}}."""
    path = (mod or config.MOD) / "movies" / "storyboard" / f"{name}.md"
    text = path.read_text() if path.exists() else ""
    shots = {int(m.group(1)): m.group(2).strip()
             for m in re.finditer(r"^## shot (\d+)\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)}
    first = re.search(r"^## ", text, re.M)
    head = (text[:first.start()] if first else text).strip()
    title = head.splitlines()[0].lstrip("# ").strip() if head else name
    brief = "\n".join(head.splitlines()[1:]).strip()
    return {"file": f"movies/storyboard/{name}.md", "title": title, "brief": brief, "shots": shots, "text": text}


def subtitles(name: str, mod: Path | None = None, first: int | None = None, last: int | None = None) -> list[dict]:
    """The mod's subtitle lines for a movie ([[subtitles.line]] in mod/movies/<NAME>.toml), those
    overlapping frames first..last when given: [{"frames": [a, b], "text"}]."""
    path = (mod or config.MOD) / "movies" / f"{name}.toml"
    try:
        lines = tomllib.loads(path.read_text()).get("subtitles", {}).get("line", [])
    except (OSError, tomllib.TOMLDecodeError):
        return []
    out = []
    for ln in lines:
        a, b = (list(ln.get("frames", [0, 0])) + [0, 0])[:2]
        if first is None or (b >= first and a <= (last if last is not None else first)):
            out.append({"frames": [a, b], "text": ln.get("text", "")})
    return out


@dataclass
class StageContent:
    hash: str | None                                    # None: nothing there yet; ORIGINAL: FF7's (main stage)
    files: list[str] = field(default_factory=list)      # mod-relative files, snapshotted on ready/approve
    info: dict = field(default_factory=dict)            # what the board shows (paths, texts, template index)


class Context:
    """What stage contents are read from besides mod/: the NAS folders,
    each listed once per board (NFS calls are the slow part)."""

    def __init__(self, mod: Path | None = None, work: Path | None = None, out: Path | None = None,
                 store: Store | None = None, assets: list[Asset] | None = None, here: str | None = None):
        self.mod = mod or config.MOD
        self.work = work or config.WORK
        self.out = out or config.OUT
        self.store = store
        self.here = here
        self.assets = {a.id: a for a in (assets if assets is not None else inventory(self.mod, self.work))}
        self._templates: dict[str, Path] | None = None
        self._gen: dict[str, dict[int, set[str]]] = {}
        self._encoded: set[str] | None = None
        self._shots: dict[str, list[Path]] | None = None
        self._channel: str | None = None
        self._takes: dict[str, list[dict]] | None = None
        self._refs_ok: bool | None = None
        self._briefs: list | None = None
        self._brief_owners: dict[tuple[str, str], list[dict]] | None = None
        self._brief_index: dict[str, dict] | None = None
        self._cands: dict[tuple[str, str], list[Candidate]] | None = None
        self._exports: dict[str, list[tuple[str, str]]] | None = None

    def briefs(self) -> list:
        """The concept briefs (fs7.briefs, T114), loaded once per board."""
        if self._briefs is None:
            from . import briefs as _briefs
            try:
                self._briefs = _briefs.load(self.mod)
            except Exception:                  # noqa: BLE001 - fs7 check reports broken briefs
                self._briefs = []
        return self._briefs

    def briefs_for(self, a: Asset, c: Asset | None = None) -> list[dict]:
        """The briefs an asset's concept (or keyframe) stage shows: those that list the asset, then
        those of its concept subject (concept/<subject>, or concept/<CA id> for loose briefs)."""
        mine = [b for b in self.briefs() if a.id in b.assets]
        theirs = []
        if c is not None:
            ca = c.id.removeprefix("concept/")
            for b in self.briefs():
                if b in mine or b.kind == "keyframe":
                    continue
                if b.subject == c.subject or (c.subject == "concept" and b.ca == ca and
                                              f"concept/{b.subject}" not in self.assets):
                    theirs.append(b)
        from .briefs import KINDS
        rank = lambda b: (KINDS.index(b.kind) if b.kind in KINDS else len(KINDS), b.id)  # noqa: E731
        return [b.summary() for b in sorted(mine, key=rank) + sorted(theirs, key=rank)]

    # -- concept candidates (T116) ---------------------------------------------------------------
    def brief_index(self) -> dict[str, dict]:
        """brief id -> Brief.summary() (every field, "file" = the mod-relative toml)."""
        if self._brief_index is None:
            self._brief_index = {b.id: b.summary() for b in self.briefs()}
        return self._brief_index

    def brief_owners(self) -> dict[tuple[str, str], list[dict]]:
        """(asset id, stage) -> the briefs whose candidates are reviewed there (`brief_owner`)."""
        if self._brief_owners is None:
            subjects = concept_subjects()
            self._brief_owners = {}
            for b in self.brief_index().values():
                self._brief_owners.setdefault(brief_owner(b["id"], b.get("subject"), subjects), []).append(b)
        return self._brief_owners

    def briefs_of(self, owner: str, stage: str) -> list[dict]:
        return self.brief_owners().get((owner, stage), [])

    def candidates(self) -> dict[tuple[str, str], list[Candidate]]:
        """(asset id, stage) -> its candidates (the brief file's subject decides; else the sidecar's)."""
        if self._cands is None:
            subjects = concept_subjects()
            briefs = self.brief_index()
            self._cands = {}
            for c in candidates(self.work):
                b = briefs.get(c.brief) or {}
                self._cands.setdefault(brief_owner(c.brief, b.get("subject") or c.subject, subjects), []).append(c)
        return self._cands

    def exported(self) -> dict[str, list[tuple[str, str]]]:
        """candidate id -> the concept sheets exported from it (mod/graphics/concept/, whatever subject they
        attach to), with the sha1 their chunk names."""
        if self._exports is None:
            folder = self.mod / "graphics" / "concept"
            files = [(f"graphics/concept/{p.name}", p) for p in sorted(folder.iterdir())
                     if p.suffix.lower() in IMAGES and not p.name.startswith(".")] if folder.is_dir() else []
            self._exports = _exports_in(files)
        return self._exports

    def templates(self) -> dict[str, Path]:
        if self._templates is None:
            self._templates = {}
            root = self.work / TEMPLATES_DIR
            if _exists(root) and _dir_ok(root):
                for d in sorted(root.iterdir()):
                    if d.is_dir() and (d / "index.json").is_file():
                        self._templates[d.name.lower()] = d
        return self._templates

    def template_dir(self, a: Asset) -> Path | None:
        if not a.template:
            return None
        t = self.templates()
        names = [a.template]
        if a.kind == "summon":
            names.append(f"summon-{a.id.split('/', 1)[1]}")
        return next((t[n.lower()] for n in names if n.lower() in t), None)

    def gen(self, movie: str) -> dict[int, set[str]]:
        """shot -> the files in $FS7_WORK/movies/<movie>/gen/shotNN/."""
        if movie not in self._gen:
            out: dict[int, set[str]] = {}
            root = self.work / "movies" / movie / "gen"
            if root.is_dir():
                for d in os.scandir(root):
                    m = re.fullmatch(r"shot(\d+)", d.name)
                    if m and d.is_dir():
                        out[int(m.group(1))] = {f.name for f in os.scandir(d.path)}
            self._gen[movie] = out
        return self._gen[movie]

    @property
    def channel(self) -> str:
        if self._channel is None:
            from .tasks import channel
            self._channel = channel()
        return self._channel

    def encoded_movie(self, movie: str) -> Path | None:
        folder = self.out / self.channel / "movies"
        if self._encoded is None:
            self._encoded = {p.stem for p in folder.glob("*.mp4")} if folder.is_dir() else set()
        return folder / f"{movie}.mp4" if movie in self._encoded else None

    def ingame(self, a: Asset) -> list[dict]:
        """In-game shots, newest first: attached with fs7 review shot, then found by name."""
        out = []
        if self.store is not None:
            for e in reversed(self.store.events().get(a.id, [])):
                if e.action == "shot" and e.file:
                    out.append({"file": e.file, "who": e.who, "time": e.time, "text": e.text})
        if self._shots is None:
            self._shots = ingame_shots(self.out)
        found = [p for k in a.shot_keys for p in self._shots.get(k.lower(), [])]
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in found[:3]:
            rel = p.relative_to(self.out).as_posix()
            out.append({"out": rel, "who": "", "time": "", "text": rel})
        return out

    def music_takes(self) -> dict[str, list[dict]]:
        """cue (or "ff7-<song>") -> in-game takes the studio recorded into the store, newest first."""
        if self._takes is None:
            self._takes = music_takes(self.store.root if self.store is not None else store_root())
        return self._takes

    @property
    def refs_ok(self) -> bool:
        """$FS7_WORK/music-ref answers (the NAS can hang)."""
        if self._refs_ok is None:
            root = self.work / MUSIC_REF
            self._refs_ok = _exists(root) and _dir_ok(root)
        return self._refs_ok


def stage_content(a: Asset, stage: str, ctx: Context, detail: bool = False) -> StageContent:
    """What the asset holds in one stage now, and its hash (module docstring has the places)."""
    mod, work = ctx.mod, ctx.work
    hook = STAGE_HOOKS.get(f"{a.pipe}:{stage}")
    if hook is not None:
        return hook(a, ctx, detail)
    if stage == "concept":
        c = a if a.kind == "concept" else ctx.assets.get(a.concept or "")
        if c is None:
            return StageContent(None)
        cas = c.view.get("concept", {}).get("ca", [])
        info = {"of": c.id, "ca": cas, "sheets": list(c.sources), "masters": [f"{ART_DIR}/{ca}/" for ca in cas]}
        briefs = ctx.briefs_for(a, c)               # T114: what to draw (fs7.briefs); full text in the detail
        info["brief_ids"] = [b["id"] for b in briefs]
        if detail:
            info["briefs"] = briefs
        if detail:
            info["sources"] = [x for ca in cas for x in _art_listing(work / ART_DIR / ca, work)]
        h, gal = _gallery(c.id, "concept", ctx, [(s, mod / s) for s in c.sources], detail)
        info.update(gal)
        return StageContent(h or files_hash(c.sources, mod), list(c.sources), info)
    if stage == "template":
        d = ctx.template_dir(a)
        if d is None:
            return StageContent(None, info={"name": a.template})
        raw = (d / "index.json").read_bytes()
        try:
            index = json.loads(raw)
        except ValueError:
            index = {"error": "index.json is not valid JSON"}
        return StageContent(hashlib.sha1(raw).hexdigest()[:16],
                            info={"name": d.name, "dir": d.relative_to(work).as_posix(), "index": index})
    if stage == "wip":
        folder = f"{WIP_DIR}/{a.id}"
        files = [rel for rel, p, _ in expand([folder], mod) if p.suffix.lower() in IMAGES]
        info = {"folder": f"mod/{folder}/", "art": f"{ART_DIR}/{a.id}/"}
        if detail:
            info["sources"] = _art_listing(work / ART_DIR / a.id, work)
        return StageContent(files_hash(files, mod), files, info)
    if stage == "final":
        info = {"previews": a.view["previews"]} if "previews" in a.view else {}   # pictures of its own (ui/demo)
        return StageContent(content_hash(a, mod, work), list(a.sources), info)
    if stage == "ingame":
        shots = ctx.ingame(a)
        return StageContent(content_hash(a, mod, work) if shots else None, info={"shots": shots})
    movie = a.view.get("shot", {}).get("movie") or a.view.get("movie", {}).get("name")
    shot = a.view.get("shot", {}).get("shot")
    if stage == "storyboard":
        sb = storyboard(movie, mod)
        text = sb["shots"].get(shot, "") if shot is not None else sb["text"]
        info = {"file": sb["file"]}
        if detail:
            info.update(title=sb["title"], brief=sb["brief"], text=text)
            s = a.view.get("shot", {})
            info["subtitles"] = subtitles(movie, mod, s.get("first"), s.get("last")) if shot else subtitles(movie, mod)
        return StageContent(hashlib.sha1(text.encode()).hexdigest()[:16] if text.strip() else None,
                            [sb["file"]] if text.strip() else [], info)
    if stage == "keyframe":
        have = ctx.gen(movie).get(shot, set())
        keys = [f"movies/{movie}/gen/shot{shot:02d}/{f}" for f in ("key.png", "key_last.png") if f in have]
        refs = [f"movies/{movie}/gen/shot{shot:02d}/{f}" for f in ("first.png", "last.png") if f in have]
        briefs = ctx.briefs_for(a)
        info = {"keys": keys, "refs": refs, "brief_ids": [b["id"] for b in briefs]}
        if detail:
            info["briefs"] = briefs
        d = ctx.template_dir(a)                 # T094's keyframe template for this shot (guides, subtitle band)
        if d is not None and detail:
            try:
                sheets = json.loads((d / "index.json").read_text()).get("sheets", [])
            except (OSError, ValueError):
                sheets = []
            info["template"] = [{"file": f"{d.relative_to(work).as_posix()}/{x['file']}", "title": x.get("title", "")}
                                for x in sheets if x.get("shot") == shot and x.get("file")]
        h, gal = _gallery(a.id, "keyframe", ctx, [(k, work / k) for k in keys], detail)    # KF- briefs (T116)
        info.update(gal)
        return StageContent(h or files_hash([], mod, keys, work), info=info)
    if stage == "layout":
        h = content_hash(a, mod, work)
        have = ctx.gen(movie).get(shot, set())
        return StageContent(h, info={"layout": f"movies/{movie}/gen/shot{shot:02d}/layout.mp4"
                                     if "layout.mp4" in have else None})
    if stage == "encoded":
        p = ctx.encoded_movie(movie)
        if p is None:
            return StageContent(None)
        return StageContent(file_sha1(p)[:16], info={"video": p.relative_to(ctx.out).as_posix()})
    if stage in STAGE_HOOKS:
        return STAGE_HOOKS[stage](a, ctx, detail)
    raise ReviewError(f"unknown stage {stage!r}")


def _art_listing(folder: Path, root: Path, limit: int = 40) -> list[dict]:
    """Big sources on the NAS (not hashed: too big to read on every board load)."""
    if not (_exists(folder) and folder.is_dir()):
        return []
    out = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.name.startswith(("._", ".")):
            st = p.stat()
            out.append({"path": p.relative_to(root).as_posix(), "bytes": st.st_size,
                        "time": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="minutes")})
            if len(out) >= limit:
                break
    return out


# -- music stages (T103) ------------------------------------------------------------------------

def _music_reference(a: Asset, ctx: Context, detail: bool) -> StageContent:
    """The show's clips (hashed: a re-fetched clip is a new reference) and FF7's song for a blend."""
    v = a.view["music"]
    clips, ff7, missing, folders = [], [], [], []
    for r in v["refs"]:
        if r.startswith("ff7:"):
            ff7.append(int(r[4:]))
        elif r.endswith("/"):
            folders.append(r)
        elif ctx.refs_ok and (ctx.work / MUSIC_REF / r).is_file():
            clips.append(r)
        else:
            missing.append(r)
    h = files_hash([], ctx.mod, [f"{MUSIC_REF}/{r}" for r in clips], ctx.work)
    parts = ([h] if h else []) + [f"ff7:{s}" for s in ff7]
    info = {"cue": v["cue"], "clips": clips, "ff7": ff7, "missing": missing, "folders": folders}
    if detail and folders and ctx.refs_ok:
        info["listed"] = [f"{f}{p.name}" for f in folders for p in sorted((ctx.work / MUSIC_REF / f).glob("*"))
                          if p.is_file() and not p.name.startswith(".")][:40]
    return StageContent(hashlib.sha1("\n".join(parts).encode()).hexdigest()[:16] if parts else None, info=info)


def _music_score(a: Asset, ctx: Context, detail: bool) -> StageContent:
    files = [s for s in a.sources if s not in MUSIC_SOUND]
    info = {"cue": a.view["music"]["cue"], "file": files[0] if files else None}
    if detail and files:
        try:
            info["text"] = (ctx.mod / files[0]).read_text(encoding="utf-8")
        except OSError:
            pass
    return StageContent(files_hash(files, ctx.mod), files, info)


def _music_render(a: Asset, ctx: Context, detail: bool) -> StageContent:
    return StageContent(files_hash(a.sources, ctx.mod), list(a.sources), {"cue": a.view["music"]["cue"]})


def _music_ingame(a: Asset, ctx: Context, detail: bool) -> StageContent:
    """Takes of this version (the render hash; for T101/audio-check WAVs the score's sha1) make the
    stage's content; older takes are listed, marked."""
    v = a.view["music"]
    cue, song = v["cue"], v.get("song")
    current = files_hash(a.sources, ctx.mod)
    sha = score_sha1(ctx.mod, cue)
    takes = [{**t, "current": t.get("hash") == current} for t in ctx.music_takes().get(cue, [])]
    found = [{**f, "current": f.get("score_sha1") == sha, "usable": take_usable(f)}
             for f in music_found(ctx.out).get(cue, [])]
    found.sort(key=lambda f: not f["usable"])             # stable: usable takes first, each newest first
    ff7 = []
    if song is not None:
        ff7 = ctx.music_takes().get(f"ff7-{song}", []) + [
            {**f, "usable": take_usable(f)} for f in music_found(ctx.out).get(f"ff7-{song}", [])]
    info = {"cue": cue, "takes": takes[:6], "found": found[:6], "ff7": ff7[:3], "song": song}
    has = any(t["current"] and t.get("usable", True) for t in takes + found)
    return StageContent(current if has else None, info=info)


def take_usable(t: dict) -> bool:
    """A found take holds its song: not a lead-in stub (under MIN_TAKE_SECONDS, e.g. a T101 until_song
    step that stopped on the frame the cue started) and, where the report lists the songs heard, its song
    among them (not the map's music of a case whose cue never came)."""
    if t.get("seconds") is not None and float(t["seconds"]) < MIN_TAKE_SECONDS:
        return False
    songs = t.get("songs")
    return not (isinstance(songs, list) and t.get("song") is not None and t["song"] not in songs)


def _revoice_reference(a: Asset, ctx: Context, detail: bool) -> StageContent:
    """FF7's own song is the reference of a re-voiced song."""
    v = a.view["music"]
    info = {"revoice": v["revoice"], "clips": [], "ff7": [v["song"]], "missing": [], "folders": []}
    return StageContent(hashlib.sha1(f"ff7:{v['song']}".encode()).hexdigest()[:16], info=info)


def _revoice_render(a: Asset, ctx: Context, detail: bool) -> StageContent:
    return StageContent(files_hash(a.sources, ctx.mod), list(a.sources), {"revoice": a.view["music"]["revoice"]})


def _revoice_ingame(a: Asset, ctx: Context, detail: bool) -> StageContent:
    """The studio's driver takes of this version of the plan (the render hash: store recordings/revoice/<key>/);
    FF7's original from the base disc (the studio's ff7 takes, make audio-check). A T101 scenario WAV of the song
    (keyed ff7-<song>, live in a build) is the re-voiced song, version unknown: listed on our side, never FF7's."""
    v = a.view["music"]
    key, song = v["revoice"], v["song"]
    current = files_hash(a.sources, ctx.mod)
    takes = [{**t, "current": t.get("hash") == current} for t in ctx.music_takes().get(f"revoice/{key}", [])]
    found_all = music_found(ctx.out).get(f"ff7-{song}", [])
    found = [{**f, "current": False, "unversioned": True, "usable": take_usable(f)} for f in found_all if f.get("live")]
    found.sort(key=lambda f: not f["usable"])
    ff7 = ctx.music_takes().get(f"ff7-{song}", []) + [{**f, "usable": take_usable(f)} for f in found_all
                                                      if not f.get("live")]
    info = {"revoice": key, "takes": takes[:6], "found": found[:6], "ff7": ff7[:3], "song": song}
    has = any(t["current"] and t.get("usable", True) for t in takes)
    return StageContent(current if has else None, info=info)


STAGE_HOOKS.update({"music:reference": _music_reference, "music:score": _music_score,
                    "music:render": _music_render, "music:ingame": _music_ingame,
                    "revoice:reference": _revoice_reference, "revoice:render": _revoice_render,
                    "revoice:ingame": _revoice_ingame})


def music_takes(root: Path) -> dict[str, list[dict]]:
    """The studio's in-game takes in the review store (recordings/<cue>/<hash>-<time>.json next to
    the .mp3; FF7's songs under recordings/ff7/, re-voiced ones under recordings/revoice/<key>/), keyed by
    cue, "revoice/<key>" or "ff7-<song>", newest first."""
    out: dict[str, list[dict]] = {}
    base = root / RECORDINGS
    if not base.is_dir():
        return out
    for dirpath, _, files in os.walk(base):
        for f in files:
            if not f.endswith(".json") or f.startswith("."):
                continue
            try:
                t = json.loads(Path(dirpath, f).read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(t, dict) or not t.get("file"):
                continue
            key = t.get("cue") or (f"revoice/{t['revoice']}" if t.get("revoice") else f"ff7-{t.get('song')}")
            out.setdefault(key, []).append(t)
    for v in out.values():
        v.sort(key=lambda t: t.get("time", ""), reverse=True)
    return out


_FOUND: dict[str, tuple[float, dict[str, list[dict]]]] = {}


def music_found(out: Path | None = None, ttl: float = 120.0) -> dict[str, list[dict]]:
    """In-game recordings other tools wrote under out/<branch>/, keyed by cue or "ff7-<song>", newest
    first: T101's scenario WAVs (the "audio" list of scenarios/<name>/report.json: cue, song, file,
    score_sha1, map, event, seconds; live, in the scene) and make audio-check's takes (audio-check/
    cue-<name>.wav, ff7-<song>.wav; report.json rows give the cue's score_sha1)."""
    out = out or config.OUT
    hit = _FOUND.get(str(out))
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    found: dict[str, list[dict]] = {}

    def add(key: str, wav: Path, source: str, live: bool, chan: str, extra: dict) -> None:
        try:
            st = wav.stat()
        except OSError:
            return
        found.setdefault(key, []).append({
            "out": wav.relative_to(out).as_posix(), "source": source, "live": live, "branch": chan,
            "mtime": st.st_mtime, "stamp": f"{st.st_size}-{st.st_mtime_ns}",
            "time": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            **{k: extra[k] for k in ("cue", "score_sha1", "song", "map", "event", "seconds", "case", "songs")
               if extra.get(k) is not None}})

    if _dir_ok(out):
        for chan in sorted(out.iterdir()) if out.exists() else []:
            scen = chan / "scenarios"
            for rep in sorted(scen.glob("*/report.json")) if scen.is_dir() else []:
                try:
                    audio = json.loads(rep.read_text()).get("audio") or []
                except (OSError, ValueError, AttributeError):
                    continue
                for e in audio if isinstance(audio, list) else []:
                    f = e.get("file") if isinstance(e, dict) else None
                    if not isinstance(f, str) or ".." in f.split("/") or f.startswith("/"):
                        continue
                    key = e.get("cue") or (f"ff7-{e['song']}" if e.get("song") is not None else None)
                    if key:
                        add(key, rep.parent / f, f"scenario {rep.parent.name}", True, chan.name, e)
            ac = chan / "audio-check"
            if ac.is_dir():
                rows: dict[str, dict] = {}
                try:
                    data = json.loads((ac / "report.json").read_text())
                    for r in data.get("rows", []) if isinstance(data, dict) else []:
                        if isinstance(r, dict) and r.get("file"):
                            rows[r["file"]] = r
                except (OSError, ValueError, AttributeError):
                    pass
                for wav in sorted(ac.glob("*.wav")):
                    m = re.fullmatch(r"cue-(.+)|ff7-(\d+)", wav.stem)
                    if m and not wav.name.startswith("."):
                        add(m.group(1) or f"ff7-{m.group(2)}", wav, "make audio-check", False, chan.name,
                            rows.get(wav.name, {"song": int(m.group(2))} if m.group(2) else {}))
    for v in found.values():
        v.sort(key=lambda f: f["mtime"], reverse=True)
    _FOUND[str(out)] = (time.monotonic(), found)
    return found


# -- concept candidates (T115 generates them, T116 reviews them) --------------------------------------------------
#
#   $FS7_WORK/art/<brief id>/concept/r<NN>/<candidate id>.png   every generated image (id: <brief id>-r<NN>-<k>)
#                                          <candidate id>.json  its sidecar, written after the PNG: id, brief, round,
#                                                               file, time, model, prompt, references, cost_usd, sha1,
#                                                               size; optional seconds, subject, parent, feedback, note,
#                                                               backend, quality, direction(_name), status ("discarded"
#                                                               + discard_reason: the runner set it aside itself)
#                                          round.json           optional: {round, time, model, feedback, cost_usd};
#                                                               "superseded": {by, time, who, reason} (T121; also
#                                                               copied into each sidecar; true / a reason / a round
#                                                               number work too): a newer round replaces it, T120
#
# A brief's candidates are reviewed on one stage (`brief_owner`): the concept stage of concept/<brief subject>, else
# of the one subject its id names (CA-23-bob -> concept/bob), else of concept/<CA id>; a KF-<MOVIE>-NN brief's on
# that shot's keyframe stage. Decisions are events of that stage with `candidate` set: pick (chosen, export
# requested), reject (text = the reason), reset (undecided again), and notes. The latest pick/reject/reset of a
# candidate decides; it carries the candidate's sha1, so a decision on pixels that changed since shows as stale.
# A pick is exported (T115: fs7 concept pick --from-board, `concept_picks`) as a sheet in mod/graphics/concept/ (a
# keyframe: gen/shotNN/key.png) carrying the PNG text chunk fs7:candidate = "<candidate id> <sha1>", or named
# <candidate id>.png. The stage's hash covers every candidate (id, sha1) and the stage's sheets, an export counting
# as the candidate it came from: a new round stales an approval, exporting the pick doesn't.
CANDIDATE_DIR = "concept"
CANDIDATE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
KF_ID = re.compile(r"^KF-([A-Z0-9_]+)-(\d+)$")
PROVENANCE = "fs7:candidate"
SPEND_LEDGER = "concept-spend.jsonl"  # $FS7_WORK/art/: the runner's ledger, one line per image API call (T115)
BRIEF_STATES = ("no candidates", "waiting for review", "agent pick", "picked", "all rejected", "changes requested",
                "approved", "keep FF7", "on hold")
# shown metadata never carries a credential: the runner writes none, and this is the second fence
SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{12,})|"
                    r"\b(?:api[_-]?key|access[_-]?token|token|secret|password|authorization)\b\s*[:=]\s*\S+", re.I)
SECRET_KEY = re.compile(r"key|token|secret|password|auth|env", re.I)


def _redact(v):
    if isinstance(v, str):
        return SECRET.sub("[redacted]", v)
    if isinstance(v, list):
        return [_redact(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _redact(x) for k, x in v.items() if not SECRET_KEY.search(str(k))}
    return v if v is None or isinstance(v, (int, float, bool)) else _redact(str(v))


@dataclass
class Candidate:
    id: str
    brief: str
    round: int
    path: str                                      # $FS7_WORK-relative PNG: art/<brief>/concept/r01/<id>.png
    sha1: str                                      # of the PNG: the sidecar's, else computed
    time: str = ""
    model: str = ""
    prompt: str = ""
    references: list[str] = field(default_factory=list)
    cost_usd: float | None = None
    size: list[int] = field(default_factory=list)
    seconds: float | None = None
    subject: str = ""
    parent: str = ""
    feedback: str = ""
    note: str = ""
    round_info: dict = field(default_factory=dict)
    backend: str = ""
    quality: str = ""
    direction: str = ""                            # the style direction it explores (a, b, c) and its name
    direction_name: str = ""
    discarded: str = ""                            # the runner set it aside (likeness, branding, broken): why
    alpha: bool = False                            # a transparent PNG: shown flattened on the sheet's light ground
    flags: list[str] = field(default_factory=list)  # the runner's checks that failed (proportions, T117)
    names: bool | None = None                      # named prompt (show + character) or trait-only (None: before T117)
    named_refused: str = ""                        # the API refused the named prompt; this one is the trait-only fallback
    superseded: str = ""                           # its round (or it) was replaced by a newer one: why (T120)

    @property
    def live(self) -> bool:
        return not self.discarded


_SIDECARS: dict[tuple, dict | None] = {}
_CANDS: dict[str, tuple[float, list[Candidate]]] = {}
_PROV: dict[tuple, tuple[str, str] | None] = {}


def _json_cached(p: Path) -> dict | None:
    """A small JSON file, parsed once per (size, mtime)."""
    try:
        st = p.stat()
    except OSError:
        return None
    k = (str(p), st.st_size, st.st_mtime_ns)
    if k not in _SIDECARS:
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            d = None
        _SIDECARS[k] = d if isinstance(d, dict) else None
    return _SIDECARS[k]


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


_ALPHA: dict[str, bool] = {}


def png_alpha(path: Path, sha: str = "") -> bool:
    """Does a PNG carry an alpha channel (IHDR colour type 4 or 6)? Cached per sha1."""
    if sha and sha in _ALPHA:
        return _ALPHA[sha]
    try:
        with open(path, "rb") as f:
            head = f.read(26)
        val = head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) == 26 and head[25] in (4, 6)
    except OSError:
        val = False
    if sha:
        _ALPHA[sha] = val
    return val


def superseded_of(d: dict) -> str:
    """Why a round (round.json) or one candidate's record is superseded, else "": "superseded" true, a reason
    or the round that replaces it; "superseded_by"; or status "superseded" (T121 marks old rounds; T120 hides them)."""
    v, by = d.get("superseded"), d.get("superseded_by")
    if not (v or by or d.get("status") == "superseded"):
        return ""
    if isinstance(v, dict):                      # T121: {"by": <round>, "time", "who", "reason"}
        by, v = v.get("by", by), str(v.get("reason") or "").strip()
        if v and by not in (None, "", False):
            return _redact(f"superseded by round {by}: {v}" if isinstance(by, int) else f"superseded by {by}: {v}")
    by = by if by not in (None, "", False) else v if isinstance(v, int) and not isinstance(v, bool) else None
    if isinstance(v, str) and v.strip():
        return _redact(v.strip())
    if by is not None:
        return f"superseded by round {by}" if isinstance(by, int) else _redact(f"superseded by {by}")
    return "superseded"


def read_candidate(meta: Path, work: Path, names: set[str] | None = None,
                   round_info: dict | None = None) -> Candidate | None:
    """One sidecar -> Candidate (None: not a candidate, or its PNG is missing)."""
    d = _json_cached(meta)
    if not d:
        return None
    cid, brief = str(d.get("id") or meta.stem), str(d.get("brief") or "")
    file = str(d.get("file") or f"{meta.stem}.png")
    if not (CANDIDATE_ID.match(cid) and CANDIDATE_ID.match(brief)) or "/" in file or "\\" in file or \
            file.startswith(".") or Path(file).suffix.lower() not in IMAGES:
        return None
    png = meta.parent / file
    if (file not in names) if names is not None else not png.is_file():
        return None
    sha = str(d.get("sha1") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{16,64}", sha):
        try:
            sha = file_sha1(png)
        except OSError:
            return None
    m = re.search(r"r(\d+)$", meta.parent.name)
    rnd = d.get("round")
    rnd = rnd if isinstance(rnd, int) and not isinstance(rnd, bool) else int(m.group(1)) if m else 1
    fb = d.get("feedback")
    fb = "\n".join(str(x) for x in fb) if isinstance(fb, list) else str(fb or "")
    refs = d.get("references")
    size = d.get("size")
    return Candidate(
        cid, brief, rnd, png.relative_to(work).as_posix(), sha, time=str(d.get("time") or ""),
        model=_redact(str(d.get("model") or "")), prompt=_redact(str(d.get("prompt") or "")),
        references=[_redact(str(x)) for x in refs] if isinstance(refs, list) else [],
        cost_usd=_num(d.get("cost_usd")),
        size=[int(x) for x in size[:2]] if isinstance(size, list) and len(size) >= 2 and
        all(isinstance(x, int) for x in size[:2]) else [],
        seconds=_num(d.get("seconds")), subject=str(d.get("subject") or ""), parent=str(d.get("parent") or ""),
        feedback=_redact(fb), note=_redact(str(d.get("note") or "")), round_info=_redact(round_info or {}),
        backend=str(d.get("backend") or ""), quality=str(d.get("quality") or ""),
        direction=str(d.get("direction") or ""), direction_name=_redact(str(d.get("direction_name") or "")),
        discarded=_redact(str(d.get("discard_reason") or "set aside by the runner"))
        if d.get("status") == "discarded" else "",
        alpha=png_alpha(png, sha),
        flags=[_redact(str(x)) for x in d.get("flags") or [] if isinstance(x, str)][:6],
        names=d.get("names") if isinstance(d.get("names"), bool) else None,
        named_refused=_redact(str(d.get("named_refused") or "")),
        superseded=superseded_of(round_info or {}) or superseded_of(d))


def candidates(work: Path | None = None, ttl: float = 15.0, fresh: bool = False) -> list[Candidate]:
    """Every concept candidate on the NAS ($FS7_WORK/art/*/concept/), per brief newest round first. One walk
    per `ttl` seconds; each sidecar is parsed once per change. An id seen twice keeps its first file."""
    work = work or config.WORK
    hit = _CANDS.get(str(work))
    if hit and not fresh and time.monotonic() - hit[0] < ttl:
        return hit[1]
    out: dict[str, Candidate] = {}
    root = work / ART_DIR
    if _exists(root) and _dir_ok(root):
        for d in sorted(os.scandir(root), key=lambda d: d.name):
            base = Path(d.path) / CANDIDATE_DIR
            if d.name.startswith((".", "_")) or not d.is_dir() or not base.is_dir():
                continue
            for dirpath, dirs, files in os.walk(base):
                dirs[:] = sorted(x for x in dirs if not x.startswith("."))
                names = set(files)
                rinfo = (_json_cached(Path(dirpath, "round.json")) or {}) if "round.json" in names else {}
                for f in sorted(files):
                    if f.endswith(".json") and not f.startswith(".") and f != "round.json":
                        c = read_candidate(Path(dirpath, f), work, names, rinfo)
                        if c is not None and c.id not in out:
                            out[c.id] = c
    res = sorted(out.values(), key=lambda c: (c.brief, -c.round, c.id))
    _CANDS[str(work)] = (time.monotonic(), res)
    return res


def provenance(path: Path) -> tuple[str, str] | None:
    """(candidate id, sha1) an exported sheet came from: its PNG text chunk fs7:candidate (read without
    decoding the picture; cached per size and mtime)."""
    try:
        st = path.stat()
    except OSError:
        return None
    k = (str(path), st.st_size, st.st_mtime_ns)
    if k not in _PROV:
        val = None
        try:
            from PIL import Image
            with Image.open(path) as im:
                val = im.info.get(PROVENANCE)
        except Exception:                        # noqa: BLE001 - not a PNG we can read: no provenance
            pass
        parts = str(val).split() if val else []
        _PROV[k] = (parts[0], parts[1].lower() if len(parts) > 1 else "") \
            if parts and CANDIDATE_ID.match(parts[0]) else None
    return _PROV[k]




def brief_owner(brief_id: str, subject: str | None, subjects: list[Subject]) -> tuple[str, str]:
    """(board asset id, stage) where a brief's candidates are reviewed: T114's mapping (Context.briefs_for)
    with one place per brief. A subject on the board -> concept/<subject>; a loose brief (its subject is
    not on the board: style, logos, props, NPCs) -> concept/<CA id>; KF-<MOVIE>-NN -> that shot's keyframe
    stage. Candidates whose brief file is gone: the one subject their id names, else concept/<CA id>."""
    m = KF_ID.match(brief_id)
    if m:
        return f"movie/{m.group(1)}/shot{int(m.group(2)):02d}", "keyframe"
    if subject and any(s.key == subject for s in subjects):
        return f"concept/{subject}", "concept"
    ca = re.match(r"^(CA-\d\d)[A-Z]?-", brief_id)
    if subject and ca:
        return f"concept/{ca.group(1)}", "concept"
    ca, who = match_concept(f"{brief_id}.png", subjects)
    if len(who) == 1:
        return f"concept/{who[0].key}", "concept"
    return f"concept/{ca}", "concept"


def candidate_states(events: list[Event], sha: dict[str, str], briefs: dict[str, str] | None = None) -> dict[str, dict]:
    """candidate id -> {state: picked | agent-picked | rejected | None, who, time, text (a reject's or an agent
    pick's reason), hash, stale (the PNG changed since that decision), notes: [...]}, from one stage's events
    (oldest first). With `briefs` (candidate id -> brief id), an agent pick in a brief that has a pick of
    Mikola's (any non-agent pick) is overridden: state None, "overridden" set."""
    out: dict[str, dict] = {}
    for e in events:
        if not e.candidate:
            continue
        d = out.setdefault(e.candidate, {"state": None, "who": None, "time": None, "text": "", "hash": None,
                                         "notes": []})
        if e.action in DECISIONS:
            d.update(state=DECIDED.get(e.action), who=e.who, time=e.time, text=e.text, hash=e.hash)
        elif e.action == "note":
            d["notes"].append({"id": e.id, "who": e.who, "time": e.time, "text": e.text, "reply_to": e.reply_to})
    if briefs:
        human = {briefs.get(cid) for cid, d in out.items() if d["state"] == "picked"}
        for cid, d in out.items():
            if d["state"] == "agent-picked" and briefs.get(cid) in human:
                d.update(state=None, overridden=True)
    for cid, d in out.items():
        d["stale"] = bool(d["state"] and d["hash"] and sha.get(cid) and d["hash"] != sha[cid])
    return out


def _gallery(owner: str, stage: str, ctx: "Context", sheets: list[tuple[str, Path]],
             detail: bool) -> tuple[str | None, dict]:
    """A concept (or keyframe) stage's briefs and candidates: (hash, or None when it has no candidates; info).
    info["cands"] is the summary the board and `todo` use, info["candidates"] one line per candidate (verify),
    info["cover"] the card's picture (the latest pick, else the newest candidate), info["gallery"] (detail)
    every brief with its rounds, newest first, and each candidate's metadata, decision and notes."""
    cands = ctx.candidates().get((owner, stage), [])
    briefs = ctx.briefs_of(owner, stage)
    if not cands and not briefs:
        return None, {}
    evs = [e for e in (ctx.store.events().get(owner, []) if ctx.store is not None else [])
           if e.candidate and e.stage == stage]
    dec = candidate_states(evs, {c.id: c.sha1 for c in cands}, {c.id: c.brief for c in cands})
    by_id = {c.id: c for c in cands}
    exports = ctx.exported() if stage == "concept" else _exports_in(sheets)

    def exported(c: Candidate) -> list[str]:
        return [rel for rel, sha in exports.get(c.id, []) if not sha or sha[:16] == c.sha1[:16]]

    def state(c: Candidate) -> str | None:
        return dec.get(c.id, {}).get("state")

    entries = {f"cand:{c.id}:{c.sha1}" for c in cands}
    for rel, p in sheets:
        pv = provenance(p) if p.suffix.lower() == ".png" else None
        cid = pv[0] if pv and pv[0] in by_id and (not pv[1] or pv[1][:16] == by_id[pv[0]].sha1[:16]) else \
            p.stem if p.stem in by_id else None
        entries.add(f"cand:{cid}:{by_id[cid].sha1}" if cid else
                    f"file:{rel}:{file_sha1(p) if p.is_file() else 'missing'}")
    digest = hashlib.sha1("\n".join(sorted(entries)).encode()).hexdigest()[:16] if cands else None

    order = [b["id"] for b in briefs] + sorted({c.brief for c in cands} - {b["id"] for b in briefs})
    per: dict[str, dict] = {}
    for bid in order:
        cs = [c for c in cands if c.brief == bid]
        costs = [c.cost_usd for c in cs if c.cost_usd is not None]
        # an agent pick (T120: review doesn't block) counts as a pick downstream until Mikola decides
        picked = sorted((c for c in cs if state(c) in PICKED), key=lambda c: dec[c.id]["time"] or "")
        newest = max(cs, key=lambda c: (c.live and not c.superseded, c.round, c.time, c.id)) if cs else None
        cover = picked[-1] if picked else newest
        live = [c for c in cs if c.live and not c.superseded or state(c)]
        per[bid] = {"n": len(cs), "rounds": max((c.round for c in cs), default=0),
                    "picked": [c.id for c in picked], "rejected": sum(state(c) == "rejected" for c in cs),
                    "agent_picked": [c.id for c in picked if state(c) == "agent-picked"],
                    "open": sum(state(c) is None and c.live and not c.superseded for c in cs),
                    "discarded": sum(not c.live for c in cs), "superseded": sum(bool(c.superseded) for c in cs),
                    "all_rejected": bool(cs) and not picked and all(state(c) == "rejected" for c in live),
                    "cost": round(sum(costs), 4) if costs else None,
                    "uncosted": len(cs) - len(costs), "unexported": [c.id for c in picked if not exported(c)],
                    "latest": max((c.time for c in cs), default=""),
                    "cover": {"id": cover.id, "path": cover.path, "sha1": cover.sha1} if cover else None}
    b_of = {b["id"]: b for b in briefs}
    off = {bid: "keep FF7" if b.get("keep_ff7") else "on hold" for bid, b in b_of.items()
           if b.get("keep_ff7") or b.get("hold")}
    costs = [c.cost_usd for c in cands if c.cost_usd is not None]
    picks = [c for c in cands if state(c) in PICKED]
    cover = max(picks, key=lambda c: dec[c.id]["time"] or "") if picks else \
        max(cands, key=lambda c: (c.live and not c.superseded, c.round, c.time, c.id)) if cands else None
    info = {
        "cands": {"n": len(cands), "rounds": max((c.round for c in cands), default=0), "briefs": order,
                  "picked": len(picks), "rejected": sum(state(c) == "rejected" for c in cands),
                  "agent_picked": sum(state(c) == "agent-picked" for c in cands),
                  "open": sum(state(c) is None and c.live and not c.superseded for c in cands),
                  "discarded": sum(not c.live for c in cands), "superseded": sum(bool(c.superseded) for c in cands),
                  "cost": round(sum(costs), 4) if costs else None, "uncosted": len(cands) - len(costs),
                  "unexported": [cid for b in per.values() for cid in b["unexported"]],
                  "all_rejected": [bid for bid, b in per.items() if b["all_rejected"]],
                  "stale_decisions": [cid for cid, d in dec.items() if d["stale"]],
                  "off": off, "per_brief": per},
        "candidates": [{"id": c.id, "brief": c.brief, "round": c.round, "path": c.path, "sha1": c.sha1,
                        "state": state(c), "discarded": bool(c.discarded), "superseded": bool(c.superseded)}
                       for c in cands],
        "cover": {"id": cover.id, "path": cover.path, "sha1": cover.sha1} if cover else None}
    if detail:
        gal = []
        for bid in order:
            rounds: dict[int, list[dict]] = {}
            rinfo: dict[int, dict] = {}
            for c in cands:
                if c.brief != bid:
                    continue
                d = dec.get(c.id, {})
                rounds.setdefault(c.round, []).append({
                    **asdict(c), "live": c.live, "state": d.get("state"), "decided_by": d.get("who"), "decided": d.get("time"),
                    "reason": d.get("text", "") if d.get("state") in ("rejected", "agent-picked") else "",
                    "overridden": bool(d.get("overridden")),
                    "stale": d.get("stale", False), "notes": d.get("notes", []), "exported": exported(c)})
                rinfo.setdefault(c.round, c.round_info)
            gal.append({"brief": bid, "info": b_of.get(bid), **per[bid], "n_rounds": per[bid]["rounds"],
                        "rounds": [{"round": n, "info": rinfo[n],
                                    "candidates": sorted(rounds[n], key=lambda x: x["id"]),
                                    # a round is superseded when all of it is (round.json, or each record)
                                    "superseded": rounds[n][0]["superseded"] if all(x["superseded"] for x in rounds[n])
                                    else ""}
                                   for n in sorted(rounds, reverse=True)]})
        info["gallery"] = gal
    return digest, info


def _exports_in(files: list[tuple[str, Path]]) -> dict[str, list[tuple[str, str]]]:
    """candidate id -> [(relative name, sha1 from the chunk or "")] for the files that carry its provenance
    chunk or are named <candidate id>.png."""
    out: dict[str, list[tuple[str, str]]] = {}
    for rel, p in files:
        pv = provenance(p) if p.suffix.lower() == ".png" else None
        for cid, sha in ([pv] if pv else []) + [(p.stem, "")]:
            out.setdefault(cid, []).append((rel, sha))
    return out


def brief_status(brief_id: str, info: dict, st: dict) -> str:
    """One brief's place in the concept pass (BRIEF_STATES), from its stage's info["cands"] and state."""
    c = info.get("cands") or {}
    if brief_id in c.get("off", {}):
        return c["off"][brief_id]
    b = c.get("per_brief", {}).get(brief_id) or {}
    if not b.get("n"):
        return "no candidates"
    if st.get("status") == "approved" and st.get("matches"):
        return "approved"
    if st.get("status") == "changes" and st.get("matches"):
        return "changes requested"
    if b.get("picked"):
        return "agent pick" if set(b["picked"]) <= set(b.get("agent_picked") or []) else "picked"
    if b.get("all_rejected"):
        return "all rejected"
    return "waiting for review"


def decide(store: Store, asset: Asset, candidate: str, action: str, who: str, text: str = "",
           ctx: "Context | None" = None, reply_to: str | None = None, here: str | None = None) -> Event:
    """Pick, agent-pick (an agent's provisional pick, text = why; T120), reject (text = the reason) or reset one
    candidate, or a note on it: an event of the stage that shows it (on the subject's concept asset, from any of
    the subject's assets), carrying its sha1."""
    if action not in DECISIONS + ("note",):
        raise ReviewError(f"action must be one of {', '.join(DECISIONS)} or note")
    ctx = ctx or Context(store=store)
    hit = next(((owner, stage, c) for (owner, stage), cs in ctx.candidates().items() for c in cs
                if c.id == candidate), None)
    if hit is None:
        raise ReviewError(f"no concept candidate {candidate!r} under $FS7_WORK/{ART_DIR}/*/{CANDIDATE_DIR}/")
    owner, stage, c = hit
    if owner not in (asset.id, asset.concept):
        raise ReviewError(f"{candidate} is reviewed on {owner} ({stage}), not on {asset.id}")
    return store.add(owner, who, action, hash=c.sha1, text=text, reply_to=reply_to,
                     branch_name=here or branch(), stage=stage, candidate=candidate)


def concept_picks(store: Store | None = None, mod: Path | None = None, work: Path | None = None,
                  ctx: "Context | None" = None) -> list[dict]:
    """The board's picks, for the export (T115: fs7 concept pick --from-board): one row per picked candidate,
    {candidate, brief, round, owner, stage, path ($FS7_WORK-relative PNG), file (absolute), sha1, who, time,
    text, stale (the PNG changed since the pick: look again before exporting), exported (the file that carries
    it in this checkout: mod-relative for a concept sheet, or None), agent (an agent's provisional pick, T120:
    exported like a pick; once Mikola picks in that brief it drops out and his pick replaces the export)}."""
    store = store or Store()
    ctx = ctx or Context(mod, work, store=store)
    evs = store.events(fresh=True)
    out = []
    for (owner, stage), cs in sorted(ctx.candidates().items()):
        dec = candidate_states([e for e in evs.get(owner, []) if e.candidate and e.stage == stage],
                               {c.id: c.sha1 for c in cs}, {c.id: c.brief for c in cs})
        a = ctx.assets.get(owner)
        sheets = []
        if stage == "keyframe" and a is not None:
            sheets = [(k, ctx.work / k) for k in stage_content(a, stage, ctx).info.get("keys", [])]
        exports = ctx.exported() if stage == "concept" else _exports_in(sheets)
        for c in cs:
            d = dec.get(c.id)
            if not d or d["state"] not in PICKED:
                continue
            ex = [rel for rel, sha in exports.get(c.id, []) if not sha or sha[:16] == c.sha1[:16]]
            final = f"graphics/concept/{c.brief}.png"
            if stage == "concept" and any(o.id != c.id and any(rel == final for rel, _ in exports.get(o.id, []))
                                          for o in cs):
                ex = []          # the brief's sheet carries another pick (an overridden agent pick): export again
            out.append({"candidate": c.id, "brief": c.brief, "round": c.round, "owner": owner, "stage": stage,
                        "path": c.path, "file": str(ctx.work / c.path), "sha1": c.sha1, "who": d["who"],
                        "time": d["time"], "text": d["text"], "stale": d["stale"], "exported": ex[0] if ex else None,
                        "agent": d["state"] == "agent-picked"})
    return out


def concept_spend(work: Path | None = None) -> dict:
    """The runner's spend ledger ($FS7_WORK/art/concept-spend.jsonl, T115): every image API call, the ones that
    made no candidate (failures, model tests) too. {"total" (None: no ledger), "calls", "by_brief"}."""
    path = (work or config.WORK) / ART_DIR / SPEND_LEDGER
    out: dict = {"total": None, "calls": 0, "by_brief": {}}
    if not _exists(path):
        return out
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return out
    total = 0.0
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        cost = _num(d.get("cost_usd")) if isinstance(d, dict) else None
        if cost is None:
            continue
        total += cost
        out["calls"] += 1
        b = str(d.get("brief") or "")
        if CANDIDATE_ID.match(b):
            out["by_brief"][b] = round(out["by_brief"].get(b, 0.0) + cost, 4)
    out["total"] = round(total, 4)
    return out


def concept_summary(store: Store | None = None, mod: Path | None = None, work: Path | None = None,
                    here: str | None = None, ctx: "Context | None" = None) -> dict:
    """The concept pass at a glance: every brief (and any brief id candidates name without a brief file), its
    status (BRIEF_STATES), candidates, rounds and spend (its candidates' cost; "spent": the runner's ledger,
    which also counts calls that made no candidate); totals."""
    store = store or Store()
    ctx = ctx or Context(mod, work, store=store, here=here)
    evs = store.events()
    here = here or ctx.here
    briefs = ctx.brief_index()
    owners = set(ctx.candidates()) | set(ctx.brief_owners())
    rows = []
    for owner, stage in sorted(owners):
        a = ctx.assets.get(owner)
        if a is not None and stage in a.stages:
            c = stage_content(a, stage, ctx)
            st = stage_state(stage_events(a, stage, evs)[1], c.hash, here, main=stage == a.main)
            info = c.info
        else:                                    # candidates of a brief whose file is gone: no card to put them on
            _, info = _gallery(owner, stage, ctx, [], False)
            st = {"status": "none", "matches": True, "label": LABELS["none"]}
            owner = None
        for bid in (info.get("cands") or {}).get("briefs", []):
            b = briefs.get(bid) or {}
            p = info["cands"]["per_brief"].get(bid, {})
            rows.append({"brief": bid, "title": b.get("title") or bid, "kind": b.get("kind", ""),
                         "priority": b.get("priority", ""), "subject": b.get("subject", ""),
                         "chapter": b.get("chapter"), "file": b.get("file"), "owner": owner, "stage": stage,
                         "status": brief_status(bid, info, st), "stage_status": st["status"],
                         "stage_label": st.get("label"), "stale": bool(st.get("stale")), **p})
    ledger = concept_spend(ctx.work)
    for r in rows:
        r["spent"] = ledger["by_brief"].get(r["brief"])
    rows.sort(key=lambda r: (r["priority"] or "P9", r["brief"]))
    costs = [r["cost"] for r in rows if r.get("cost") is not None]
    totals = {"briefs": len(rows), "candidates": sum(r.get("n", 0) for r in rows),
              "cost": round(sum(costs), 4) if costs else None, "uncosted": sum(r.get("uncosted", 0) for r in rows),
              "unexported": sum(len(r.get("unexported", [])) for r in rows),
              "spent": ledger["total"], "calls": ledger["calls"],
              "status": {s: sum(r["status"] == s for r in rows) for s in BRIEF_STATES}}
    return {"briefs": rows, "totals": totals, "states": list(BRIEF_STATES)}


# -- the event store ----------------------------------------------------------------------

@dataclass
class Event:
    id: str
    asset: str
    time: str
    who: str
    action: str                  # status | note | shot
    status: str | None = None
    hash: str | None = None
    branch: str | None = None
    text: str = ""
    reply_to: str | None = None
    file: str | None = None      # shot: files/<id>.png
    snapshot: bool = False
    stage: str | None = None     # pipeline stage (None: the asset's main stage, as before stages existed)
    candidate: str | None = None  # pick | reject | reset | note on one concept candidate (T116); hash = its sha1


ACTIONS = ("status", "note", "shot", "pick", "reject", "reset", "agent-pick")
# on one candidate; the latest of a candidate decides. agent-pick (T120): an agent's provisional pick (text = why),
# shown as "agent pick, not reviewed", exported like a pick, overridden by Mikola's pick in that brief
DECISIONS = ("pick", "reject", "reset", "agent-pick")
DECIDED = {"pick": "picked", "agent-pick": "agent-picked", "reject": "rejected"}
PICKED = ("picked", "agent-picked")


def _event_json(ev: Event) -> dict:
    """An event as stored. `candidate` is left out when unset, so checkouts from before T116 (whose Event
    has no such field) still read every other event."""
    d = asdict(ev)
    if d.get("candidate") is None:
        d.pop("candidate", None)
    return d


SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")


def _check_id(asset_id: str) -> None:
    if not SAFE_ID.match(asset_id) or ".." in asset_id.split("/"):
        raise ReviewError(f"bad asset id {asset_id!r}")


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="microseconds")


def _who(who: str) -> str:
    who = re.sub(r"[^A-Za-z0-9_.@-]+", "-", (who or "").strip()).strip("-")
    if not who:
        raise ReviewError("say who you are (--who NAME)")
    return who[:40]


def branch() -> str:
    r = subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "?"


LEGACY_ASSET_PREFIXES = (("lil-jerry/", "air-bud/"),)
LEGACY_ASSET_IDS = {"concept/lil-jerry": "concept/air-bud"}


def canonical_asset(asset_id: str) -> str:
    """Map retired board asset ids (T565) to their current ids so NAS review history stays attached."""
    if asset_id in LEGACY_ASSET_IDS:
        return LEGACY_ASSET_IDS[asset_id]
    for old, new in LEGACY_ASSET_PREFIXES:
        if asset_id.startswith(old):
            return new + asset_id.removeprefix(old)
    return asset_id


def _event_prefixes(prefix: str) -> list[str]:
    out = [prefix]
    for old, new in LEGACY_ASSET_PREFIXES:
        old_root, new_root = old.rstrip("/"), new.rstrip("/")
        if prefix == new_root:
            out.append(old_root)
        elif prefix.startswith(new):
            out.append(old + prefix.removeprefix(new))
    for old, new in LEGACY_ASSET_IDS.items():
        if prefix == new:
            out.append(old)
    return out


class Store:
    def __init__(self, root: Path | None = None):
        self.root = root or store_root()
        self._cache: tuple[float, dict[str, list[Event]]] | None = None

    @property
    def events_dir(self) -> Path:
        return self.root / "events"

    def available(self) -> bool:
        """The store (or the folder it will be made in) answers within 8 s (NFS can hang)."""
        return _dir_ok(self.root if _exists(self.root) else self.root.parent)

    def events(self, fresh: bool = False) -> dict[str, list[Event]]:
        """asset id -> events, oldest first."""
        if self._cache and not fresh and time.monotonic() - self._cache[0] < 2.0:
            return self._cache[1]
        out = self._read_events(self.events_dir)
        self._cache = (time.monotonic(), out)
        return out

    def events_under(self, prefix: str) -> dict[str, list[Event]]:
        """Read one asset namespace without traversing unrelated reviews on the NAS."""
        prefix = canonical_asset(prefix)
        _check_id(prefix)
        out: dict[str, list[Event]] = {}
        for p in _event_prefixes(prefix):
            for k, evs in self._read_events(self.events_dir / p).items():
                out.setdefault(k, []).extend(evs)
        for evs in out.values():
            evs.sort(key=lambda e: (e.time, e.id))
        return out

    @staticmethod
    def _read_events(root: Path) -> dict[str, list[Event]]:
        out: dict[str, list[Event]] = {}
        if root.exists():
            for dirpath, _, files in os.walk(root):
                for f in files:
                    if not f.endswith(".json") or f.startswith("._"):
                        continue
                    try:
                        e = Event(**json.loads(Path(dirpath, f).read_text()))
                    except (OSError, ValueError, TypeError):
                        continue
                    e.asset = canonical_asset(e.asset)
                    out.setdefault(e.asset, []).append(e)
        for evs in out.values():
            evs.sort(key=lambda e: (e.time, e.id))
        return out

    def add(self, asset_id: str, who: str, action: str, *, status: str | None = None, hash: str | None = None,
            text: str = "", reply_to: str | None = None, branch_name: str | None = None,
            file: Path | None = None, snapshot: bool = False, when: str | None = None,
            event_id: str | None = None, stage: str | None = None, candidate: str | None = None) -> Event:
        asset_id = canonical_asset(asset_id)
        _check_id(asset_id)
        if action not in ACTIONS:
            raise ReviewError(f"unknown action {action!r}")
        if stage is not None and stage not in STAGES:
            raise ReviewError(f"stage must be one of {', '.join(STAGES)}")
        if action == "status" and status not in STATUSES:
            raise ReviewError(f"status must be one of {', '.join(STATUSES)}")
        if action == "note" and not text.strip():
            raise ReviewError("a note needs text")
        if candidate is not None and (action not in DECISIONS + ("note",) or not CANDIDATE_ID.match(candidate)):
            raise ReviewError(f"bad candidate {candidate!r} for {action}")
        if action in DECISIONS and candidate is None:
            raise ReviewError(f"{action} needs a candidate")
        if action == "reject" and not text.strip():
            raise ReviewError("say why (a reject needs a reason)")
        if action == "agent-pick" and not text.strip():
            raise ReviewError("say why (an agent pick needs a reason)")
        who = _who(who)
        when = when or _now()
        eid = event_id or f"{re.sub(r'[^0-9T]', '', when[:26])}-{who}-{secrets.token_hex(3)}"
        if not re.match(r"^[A-Za-z0-9_.@-]+$", eid):
            raise ReviewError(f"bad event id {eid!r}")
        ev = Event(eid, asset_id, when, who, action, status if action == "status" else None, hash,
                   branch_name, text.strip(), reply_to, None, snapshot, stage, candidate)
        if file is not None:
            dest = self.root / "files" / f"{eid}{file.suffix.lower()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
            ev.file = f"files/{dest.name}"
        folder = self.events_dir / asset_id
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f".{eid}.tmp"
        tmp.write_text(json.dumps(_event_json(ev), indent=1))
        os.replace(tmp, folder / f"{eid}.json")
        self._cache = None
        return ev

    def snapshot(self, asset: Asset, digest: str, mod: Path) -> bool:
        return self.snapshot_files(asset.sources, digest, mod)

    def snapshot_files(self, sources: list[str], digest: str | None, mod: Path) -> bool:
        """Copy a stage's mod files to snapshots/<hash>/ (once). False when
        there is nothing to copy (an original, or only generated files)."""
        files = expand(sources, mod)
        if not files or digest in (None, ORIGINAL):
            return False
        dest = self.root / "snapshots" / digest
        if dest.exists():
            return True
        tmp = self.root / "snapshots" / f".{digest}.{secrets.token_hex(3)}"
        for rel, p, _ in files:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, tmp / rel)
        try:
            os.replace(tmp, dest)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)    # another writer won
        return True

    def snapshot_dir(self, digest: str) -> Path | None:
        d = self.root / "snapshots" / digest
        return d if re.fullmatch(r"[0-9a-f]{16}", digest) and d.is_dir() else None


def _probe(fn, timeout: float = 8.0) -> bool:
    """fn() succeeded within `timeout` (a daemon thread, so a hung NFS call can't block us)."""
    import threading
    ok = {"v": False}

    def run():
        try:
            fn()
            ok["v"] = True
        except OSError:
            pass
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return ok["v"]


def _dir_ok(path: Path) -> bool:
    return _probe(lambda: os.listdir(path))


def _exists(path: Path) -> bool:
    return _probe(lambda: os.stat(path), 4.0)


# -- state of one stage ---------------------------------------------------------------------

def stage_state(events: list[Event], current: str | None, here: str | None = None, main: bool = False) -> dict:
    """What the board shows for one stage: status, whether the reviewed
    content is what this checkout has (`matches`), the reviewed snapshot,
    and the notes. `current` None = the stage has nothing yet."""
    status_events = [e for e in events if e.action == "status"]
    last = status_events[-1] if status_events else None
    if last is not None:
        status = last.status
    elif current is None:
        status = "none"
    else:
        status = "original" if current == ORIGINAL and main else "wip"
    reviewed = last.hash if last else None
    matches = last is None or reviewed == current
    stale, elsewhere = "", None
    if not matches:
        if last.branch and here and last.branch != here:
            elsewhere = last.branch
            stale = (f"{LABELS[status]} on {last.branch}; the files here ({here}) differ: not landed yet, "
                     "or changed since")
        else:
            stale = f"files changed since {LABELS[status]}"
    approved = status == "approved" and matches
    notes = [e for e in events if e.action == "note"]
    since = [e for e in notes if not last or e.time > last.time]
    shots = [e for e in events if e.action == "shot"]
    label = LABELS[status]
    if last is None and status == "wip" and not main:
        label = "not reviewed"              # e.g. a generated template or a storyboard nobody has looked at
    return {"status": status, "label": label, "hash": current, "reviewed": reviewed,
            "matches": matches, "stale": stale, "elsewhere": elsewhere, "approved": approved,
            "by": last.who if last else None, "when": last.time if last else None,
            "branch": last.branch if last else None,
            "snapshot": next((e.hash for e in reversed(status_events) if e.snapshot and e.hash), None),
            "notes": len(notes), "open_notes": len(since),
            "last_note": ({"who": notes[-1].who, "text": notes[-1].text, "time": notes[-1].time} if notes else None),
            "shots": [{"file": e.file, "who": e.who, "time": e.time, "text": e.text} for e in shots if e.file]}


def state(asset: Asset, events: list[Event], current: str, here: str | None = None) -> dict:
    """The main stage's state (what T080's board showed for the whole asset)."""
    return stage_state([e for e in events if (e.stage or asset.main) == asset.main], current, here, True)


def stage_events(a: Asset, stage: str, evs: dict[str, list[Event]]) -> tuple[str, list[Event]]:
    """(the asset id the stage's events are kept under, its events). A
    model's concept stage is its subject's concept asset (one concept per
    person, shared by every model and portrait of theirs)."""
    owner = a.concept if stage == "concept" and a.kind != "concept" and a.concept else a.id
    main = "concept" if owner != a.id else a.main
    return owner, [e for e in evs.get(owner, []) if (e.stage or main) == stage]


def threads(events: list[Event]) -> list[dict]:
    """Notes and status changes as threads (replies nested under their parent)."""
    items = {e.id: {**asdict(e), "replies": []} for e in events}
    roots = []
    for e in events:
        if e.reply_to and e.reply_to in items:
            items[e.reply_to]["replies"].append(items[e.id])
        else:
            roots.append(items[e.id])
    return roots


# -- board, coverage --------------------------------------------------------------------------

def row(a: Asset, ctx: Context, evs: dict[str, list[Event]], here: str | None, detail: bool = False) -> dict:
    """One board row: the asset, its main stage's state at the top level
    (status, hash, stale…, as before stages), and `stages`, one entry per
    stage with its own state and content."""
    stages = []
    for s in a.stages:
        c = stage_content(a, s, ctx, detail)
        owner, se = stage_events(a, s, evs)
        st = stage_state(se, c.hash, here, main=(s == a.main))
        if c.info.get("cands"):                  # concept candidates (T116): each brief's place in the pass
            c.info["cands"]["status"] = {b: brief_status(b, c.info, st) for b in c.info["cands"]["briefs"]}
        has = c.hash is not None and not (c.hash == ORIGINAL and s in (a.main, "ingame"))
        stages.append({"stage": s, "name": STAGE_LABELS[s], "short": STAGE_SHORT[s], "main": s == a.main,
                       "owner": owner, "has": has, "events": bool(se), "files": c.files, "info": c.info, **st})
    main = next(x for x in stages if x["main"])
    # the card's headline: the furthest stage someone worked on (a generated template alone is not progress)
    active = next((x for x in reversed(stages) if x["events"] or (x["has"] and x["stage"] != "template")), main)
    out = {**asdict(a), **{k: v for k, v in main.items() if k not in ("stage", "name", "short", "main", "owner",
                                                                     "has", "events", "files", "info")}}
    out.update(pipe=a.pipe, pipe_stages=list(a.stages), stages=stages, active=active["stage"],
               # what the status filter matches: the main stage, and any stage someone set a status on
               statuses=sorted({x["status"] for x in stages if x["events"] or x["main"]}),
               notes=sum(x["notes"] for x in stages if x["owner"] == a.id),
               open_notes=sum(x["open_notes"] for x in stages if x["owner"] == a.id),
               empty=a.kind == "concept" and not a.sources and not evs.get(a.id) and
               not (stages[0]["info"].get("cands") or {}).get("n"))
    inst = instances_state(a, ctx.mod)          # T089: a cast map model replaced on some maps only is partial
    if inst is not None:
        out.update(instances=inst, partial=0 < inst["replaced"] < inst["total"])
    return out


def board(store: Store | None = None, mod: Path | None = None, here: str | None = None,
          fresh: bool = False, work: Path | None = None) -> list[dict]:
    store = store or Store()
    mod = mod or config.MOD
    here = here or branch()
    evs = store.events(fresh=fresh)
    assets = inventory(mod, work)
    ctx = Context(mod, work, store=store, assets=assets, here=here)
    return [row(a, ctx, evs, here) for a in assets]


def coverage(rows: list[dict]) -> dict:
    """Which in-scope assets still show FF7's original, by group and priority;
    and how far each stage has got (`stages`: assets with content / approved).
    A cast map model replaced in some of its BSX copies but not all (T089) counts
    as `partial`, neither original nor changed."""
    out = {"total": len(rows), "groups": {}, "stages": {}}
    for r in rows:
        for st in r.get("stages", []):
            if st["owner"] != r["id"]:
                continue                      # a concept stage borrowed from the subject's concept asset
            c = out["stages"].setdefault(st["stage"], {"total": 0, "has": 0, "approved": 0})
            c["total"] += 1
            c["has"] += st["has"]
            c["approved"] += st["approved"] and (st["has"] or st["main"])
        if r["kind"] == "concept":
            continue
        g = out["groups"].setdefault(r["group"], {"total": 0, "original": 0, "kept": 0, "changed": 0,
                                                  "approved": 0, "partial": 0, "by_priority": {},
                                                  "original_ids": [], "partial_ids": []})
        g["total"] += 1
        pr = g["by_priority"].setdefault(r["priority"], {"total": 0, "original": 0})
        pr["total"] += 1
        if r.get("partial"):
            # a cast map model replaced on some maps only (T089): FF7's still shows on the others, so not done
            g["partial"] += 1
            g["partial_ids"].append(r["id"])
            pr["partial"] = pr.get("partial", 0) + 1
        elif r["hash"] == ORIGINAL:
            if r["approved"]:
                g["kept"] += 1          # approved as FF7's (nothing to change)
            else:
                g["original"] += 1
                pr["original"] += 1
                g["original_ids"].append(r["id"])
        else:
            g["changed"] += 1
            if r["approved"]:
                g["approved"] += 1
    return out


def find(rows: list[dict], pattern: str) -> list[dict]:
    """Exact id, else glob (jerry/*), else substring of id or title."""
    pattern = canonical_asset(pattern)
    exact = [r for r in rows if r["id"] == pattern]
    if exact:
        return exact
    if any(c in pattern for c in "*?["):
        return [r for r in rows if fnmatch.fnmatch(r["id"], pattern)]
    p = pattern.lower()
    return [r for r in rows if p in r["id"].lower() or p in r["title"].lower() or p in r["subject_title"].lower()]


def one(rows: list[dict], pattern: str) -> dict:
    hits = find(rows, pattern)
    if len(hits) != 1:
        raise ReviewError(f"{pattern!r} matches {len(hits)} assets" +
                          (f": {', '.join(r['id'] for r in hits[:8])}{' …' if len(hits) > 8 else ''}" if hits else
                           " (fs7 review list)"))
    return hits[0]


def check_stage(asset: Asset, stage: str | None) -> str:
    stage = stage or asset.main
    if stage not in asset.stages:
        raise ReviewError(f"{asset.id} ({asset.kind}) has the stages {', '.join(asset.stages)}, not {stage!r}")
    return stage


def set_status(store: Store, asset: Asset, status: str, who: str, text: str = "", mod: Path | None = None,
               here: str | None = None, digest: str | None = None, stage: str | None = None,
               ctx: Context | None = None) -> Event:
    """Record a status for one stage's current content (default: the main
    stage); ready, approved and changes keep a snapshot of the stage's mod
    files so the studio can show them from any checkout. A model's concept
    stage is recorded on its subject's concept asset."""
    mod = mod or config.MOD
    stage = check_stage(asset, stage)
    ctx = ctx or Context(mod, store=store)
    c = stage_content(asset, stage, ctx)
    owner = asset.concept if stage == "concept" and asset.kind != "concept" and asset.concept else asset.id
    digest = digest or c.hash
    if status == "ready" and digest in (None, ORIGINAL):
        what = ", ".join(asset.sources) if stage == asset.main else STAGE_LABELS[stage]
        raise ReviewError(f"{asset.id} has nothing in its {stage} stage yet; nothing to review ({what})")
    snap = store.snapshot_files(c.files, digest, mod) if status in ("ready", "approved", "changes") else False
    return store.add(owner, who, "status", status=status, hash=digest, text=text, branch_name=here or branch(),
                     snapshot=snap, stage=stage)


def bulk_status(store: Store, ctx: Context, items: list[dict], who: str, text: str = "", status: str = "approved",
                here: str | None = None) -> tuple[list[Event], list[str]]:
    """Bulk approve (T120): items [{id, stage (default: the asset's main stage), hash (optional: the content the
    page showed; a snapshot submitted from another checkout is approved as that snapshot)}] -> one status event per
    asset and stage, recorded exactly as a single approve (set_status), so the stale rules still apply. Stages
    that share an owner (a subject's concept stage) are recorded once. Returns (events, skipped: why)."""
    if status != "approved":
        raise ReviewError("bulk sets approved only (changes need a note each)")
    _who(who)
    done: set[tuple[str, str]] = set()
    evs: list[Event] = []
    skipped: list[str] = []
    for it in items:
        a = ctx.assets.get(str(it.get("id") or ""))
        if a is None:
            skipped.append(f"{it.get('id')}: no such asset")
            continue
        try:
            stage = check_stage(a, it.get("stage"))
        except ReviewError as e:
            skipped.append(str(e))
            continue
        owner = a.concept if stage == "concept" and a.kind != "concept" and a.concept else a.id
        if (owner, stage) in done:
            continue
        done.add((owner, stage))
        current = stage_content(a, stage, ctx).hash
        shown = it.get("hash")
        if shown and shown != current:
            if store.snapshot_dir(shown) is None:
                skipped.append(f"{a.id} [{stage}]: no snapshot {shown}")
                continue
            evs.append(store.add(owner, who, "status", status=status, hash=shown, text=text,
                                 branch_name=here or branch(), snapshot=True, stage=stage))
        else:
            evs.append(set_status(store, a, status, who, text, ctx.mod, here=here, digest=current, stage=stage,
                                  ctx=ctx))
    return evs, skipped


def select(rows: list[dict], ids: list[str] = (), stage: str | None = None, status: str | None = None,
           group: str | None = None, priority: str | None = None) -> list[dict]:
    """The rows `fs7 review list` (and approve --bulk) shows for these filters."""
    sel = [r for p in ids for r in find(rows, p)] if ids else rows
    if stage:
        sel = [r for r in sel if stage in r["pipe_stages"]]
    if status:
        want = set(status.split(","))

        def has(r):
            sts = [x for x in r["stages"] if not stage or x["stage"] == stage]
            return any(x["status"] in want or ("stale" in want and x["stale"]) for x in sts)
        sel = [r for r in sel if has(r)]
    if group:
        sel = [r for r in sel if r["group"] == group]
    if priority:
        sel = [r for r in sel if r["priority"] == priority.upper()]
    return sel


def asset_by_id(asset_id: str, mod: Path | None = None) -> Asset:
    for a in inventory(mod):
        if a.id == asset_id:
            return a
    raise ReviewError(f"no asset {asset_id!r} (fs7 review list)")


# -- in-game shots by convention ----------------------------------------------------------------

_SHOTS: dict[str, tuple[float, dict[str, list[Path]]]] = {}


def ingame_shots(out: Path | None = None, ttl: float = 120.0) -> dict[str, list[Path]]:
    """key -> in-game contact sheets, newest first: `out/<branch>/shots/**/<key>-sheet.png`
    (what `fs7 summons cast` writes, key = summon key), `out/<branch>/try/<kind>-<NAME>/sheet.png`
    (`fs7 model try` / `fs7 battlemodel try`, key = battle-cloud, field-cloud) and the sheets of
    `fs7 scenario` cases, `out/<branch>/scenarios/<scenario>/report.json` (key = the case name:
    a summon key, a boss's FF7 or cameo name such as guard-scorpion)."""
    out = out or config.OUT
    hit = _SHOTS.get(str(out))
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    found: dict[str, list[Path]] = {}
    if _dir_ok(out):
        for chan in sorted(out.iterdir()) if out.exists() else []:
            tries = chan / "try"
            for d in sorted(tries.iterdir()) if tries.is_dir() else []:
                if (d / "sheet.png").is_file():
                    found.setdefault(d.name.lower(), []).append(d / "sheet.png")
            scen = chan / "scenarios"
            for rep in sorted(scen.glob("*/report.json")) if scen.is_dir() else []:
                for key, png in _scenario_sheets(rep):
                    found.setdefault(key, []).append(png)
            shots = chan / "shots"
            if not shots.is_dir():
                continue
            for dirpath, _, files in os.walk(shots):
                for f in files:
                    if f.endswith("-sheet.png") and not f.startswith("._"):
                        found.setdefault(f[:-len("-sheet.png")].lower(), []).append(Path(dirpath, f))
    for v in found.values():
        v.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    _SHOTS[str(out)] = (time.monotonic(), found)
    return found


def _scenario_sheets(report: Path) -> list[tuple[str, Path]]:
    """(case, its last step's sheet) for the passing cases of one scenario report (T081)."""
    try:
        data = json.loads(report.read_text())
    except (OSError, ValueError):
        return []
    out = []
    for case in data.get("cases", []) if isinstance(data, dict) else []:
        if not isinstance(case, dict) or not case.get("case") or case.get("ok") is False:
            continue
        pics = [st.get("sheet") or st.get("shot") for st in case.get("steps", []) if isinstance(st, dict)]
        pics = [p for p in pics if p]
        if pics and (report.parent / pics[-1]).is_file():
            out.append((str(case["case"]).lower(), report.parent / pics[-1]))
    return out


# -- export / import ----------------------------------------------------------------------------

def export(store: Store, path: Path) -> int:
    evs = [e for lst in store.events(fresh=True).values() for e in lst]
    evs.sort(key=lambda e: (e.time, e.id))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(_event_json(e), sort_keys=True, ensure_ascii=False) + "\n" for e in evs))
    return len(evs)


def import_(store: Store, path: Path) -> int:
    have = {e.id for lst in store.events(fresh=True).values() for e in lst}
    n = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] in have:
            continue
        ev = Event(**d)
        ev.asset = canonical_asset(ev.asset)
        _check_id(ev.asset)
        folder = store.events_dir / ev.asset
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{ev.id}.json").write_text(json.dumps(_event_json(ev), indent=1))
        n += 1
    store._cache = None
    return n


# -- command line (`fs7 review`) -------------------------------------------------------------------

MARK = {"none": ".", "original": "=", "wip": "w", "ready": "r", "approved": "A", "changes": "!"}


def pipeline(r: dict) -> str:
    """C. T. Ww F= G. : each stage's first letter and its status (. none, = FF7's,
    w WIP, r ready, A approved, ! changes requested; * = differs from what was reviewed)."""
    return " ".join(f"{st['short']}{MARK.get(st['status'], '?')}{'*' if st['stale'] else ''}" for st in r["stages"])


def _line(r: dict, stage: str | None = None) -> str:
    st = next((x for x in r["stages"] if x["stage"] == stage), None) if stage else None
    label = st["label"] if st else r["label"]
    flag = " !" if (st or r)["stale"] else ""
    notes = f" ({r['notes']} notes)" if r["notes"] else ""
    inst = r.get("instances")
    maps = f" [replaced in {inst['replaced']} of {inst['total']}]" if inst and inst["replaced"] else ""
    return f"{label + flag:22} {r['priority']} {pipeline(r):20} {r['id']:40} {r['title']}{maps}{notes}"


def _print_thread(items: list[dict], depth: int = 0) -> None:
    for it in items:
        pad = "  " * depth
        stage = f"{it['stage']}: " if it.get("stage") else ""
        if it["action"] == "status":
            what = (f"-> {stage}{LABELS.get(it['status'], it['status'])} [{it['hash']}"
                    f"{' on ' + it['branch'] if it['branch'] else ''}]")
        elif it["action"] == "shot":
            what = f"in-game shot {it['file']}"
        elif it["action"] in DECISIONS:
            what = f"{stage}{ {'pick': 'picked', 'reject': 'rejected', 'reset': 'undecided again',
                                'agent-pick': 'agent pick'}[it['action']]} " \
                   f"{it.get('candidate')}"
        else:
            what = f"{stage}note" + (f" on {it['candidate']}" if it.get("candidate") else "")
        print(f"{pad}- {it['time'][:16].replace('T', ' ')} {it['who']} {what}  (id {it['id']})")
        for ln in (it["text"] or "").splitlines():
            print(f"{pad}    {ln}")
        _print_thread(it["replies"], depth + 1)


def _owner(r: dict, stage: str) -> str:
    return next((st["owner"] for st in r["stages"] if st["stage"] == stage), r["id"])


def todo(rows: list[dict], stage: str | None = None) -> list[tuple[dict, dict, str]]:
    """(row, stage, why) to pick up: changes requested, approvals gone stale, open notes; on a concept (or
    keyframe) stage also candidates picked on the board and not exported yet, and briefs whose every
    candidate was rejected (they need a new round)."""
    out = []
    for r in rows:
        for st in r["stages"]:
            if st["owner"] != r["id"] or (stage and st["stage"] != stage):
                continue
            why = None
            if st["status"] == "changes":
                why = "changes requested"
            elif st["status"] == "approved" and st["stale"]:
                why = "approval stale: files changed"
            elif st["open_notes"] and st["status"] != "approved":
                why = "open notes"
            if why:
                out.append((r, st, why))
            c = st["info"].get("cands") or {}
            if c.get("unexported"):
                out.append((r, st, f"picked, not exported: {', '.join(c['unexported'])} "
                                   "(fs7 concept pick --from-board)"))
            if c.get("all_rejected") and not (st["status"] == "approved" and not st["stale"]):
                out.append((r, st, f"every candidate rejected or set aside: {', '.join(c['all_rejected'])} "
                                   "needs a new round"))
    return out


def cli(args) -> None:
    import sys
    store = Store()
    action = args.action
    stage = getattr(args, "stage", None)
    if stage and stage not in STAGES:
        sys.exit(f"fs7 review: --stage must be one of {', '.join(STAGES)}")
    if action in ("export", "import"):
        path = Path(args.file) if args.file else config.ROOT / "mod" / "review.jsonl"
        if action == "export":
            print(f"{export(store, path)} events -> {path}")
        else:
            print(f"{import_(store, path)} new events from {path}")
        return
    if not store.available():
        if action == "verify":           # part of make check: skip like the disc checks do
            print(f"fs7 review verify: skipped: the review store {store.root} is not reachable (NAS?)")
            return
        sys.exit(f"fs7 review: the review store {store.root} is not reachable (NAS?)")
    if action == "verify" and not config.readable(config.base_bin(1)):
        print(f"fs7 review verify: skipped: {config.base_bin(1)} is not readable (make discs, or the NAS)")
        return
    rows = board(store, fresh=True)
    try:
        if action == "list":
            sel = select(rows, args.ids, stage, args.status, args.group, args.priority)
            if not args.shots and not args.ids:
                sel = [r for r in sel if r["kind"] != "shot" or r["status"] != "original" or
                       any(x["has"] or x["events"] for x in r["stages"] if not x["main"] and x["stage"] != "storyboard")]
            if not args.all and not args.ids:
                sel = [r for r in sel if not r["empty"]]
            if args.json:
                print(json.dumps(sel, indent=1))
                return
            for r in sel:
                print(_line(r, stage))
            hidden = "" if args.shots else " (movie shots still original hidden; --shots)"
            hidden += "" if args.all else " (subjects without concept sheets hidden; --all)"
            print(f"{len(sel)} assets{hidden}")
            print("pipeline: " + pipeline.__doc__.split(":", 1)[1].strip())
        elif action == "show":
            for p in args.ids or [""]:
                r = one(rows, p)
                print(f"{r['id']}: {r['title']} ({r['subject_title']}, {r['priority']}"
                      f"{', ch. ' + str(r['chapter']) if r['chapter'] else ''})")
                print(f"  status: {r['label']}" + (f" by {r['by']} {r['when'][:16]}" if r['by'] else ""))
                if r["stale"]:
                    print(f"  ! {r['stale']}")
                print(f"  content: {r['hash']}" + (f"; reviewed {r['reviewed']}" if r['reviewed'] else ""))
                print(f"  sources: {', '.join(r['sources']) or '-'}" + (f"; generated: {', '.join(r['work'])}"
                                                                          if r['work'] else ""))
                if r["note"]:
                    print(f"  note: {r['note']}")
                print("  pipeline:")
                for st in r["stages"]:
                    where = _where(r, st)
                    print(f"    {st['name']:20} {st['label']:18}" + (f" [{st['hash']}]" if st["hash"] else "") +
                          (f" ! {st['stale']}" if st["stale"] else "") +
                          (f" by {st['by']} {st['when'][:16]}" if st["by"] else "") + (f"  {where}" if where else ""))
                if r["shots"]:
                    print("  in-game shots: " + ", ".join(str(store.root / s["file"]) for s in r["shots"]))
                evs = store.events().get(r["id"], [])
                cid = r.get("concept")
                if cid and cid != r["id"]:
                    evs = evs + [e for e in store.events().get(cid, []) if (e.stage or "concept") == "concept"]
                    evs.sort(key=lambda e: (e.time, e.id))
                _print_thread(threads(evs), 1)
        elif action == "todo":
            items = todo(rows, stage)
            if args.ids:
                keep = {r["id"] for p in args.ids for r in find(rows, p)}
                items = [x for x in items if x[0]["id"] in keep]
            if not items:
                print("nothing to pick up: no changes requested, no stale approvals, no open notes, "
                      "no picked concept candidates waiting for export")
            merged: dict[tuple[str, str], tuple[dict, dict, list[str]]] = {}
            for r, st, why in items:
                merged.setdefault((r["id"], st["stage"]), (r, st, []))[2].append(why)
            for r, st, whys in merged.values():
                print(f"== {r['id']} [{st['stage']}] ({'; '.join(whys)}): {r['title']}")
                evs = [e for e in store.events().get(r["id"], []) if (e.stage or r_main(r)) == st["stage"]]
                last = max((e.time for e in evs if e.action == "status"), default="")
                _print_thread(threads([e for e in evs if e.time >= last]), 1)
        elif action == "coverage":
            cov = coverage(rows)
            if args.json:
                print(json.dumps(cov, indent=1))
                return
            for g in GROUPS:
                c = cov["groups"].get(g)
                if not c:
                    continue
                prio = " ".join(f"{p}: {v['original']}/{v['total']}" for p, v in sorted(c["by_priority"].items()))
                part = f", {c['partial']} partly replaced (some maps)" if c.get("partial") else ""
                print(f"{g:11} {c['total']:4} assets: {c['original']:4} still FF7's original, {c['changed']:3} "
                      f"changed ({c['approved']} approved){part}, {c['kept']} kept as FF7's   "
                      f"[original by priority: {prio}]")
                if c.get("partial_ids"):
                    print("    partly replaced: " + "  ".join(c["partial_ids"]))
                if args.all or g != "movies":
                    ids = c["original_ids"]
                    for i in range(0, len(ids), 4):
                        print("    " + "  ".join(f"{x:30}" for x in ids[i:i + 4]).rstrip())
            print("stages: " + ", ".join(f"{STAGE_LABELS[k]} {v['has']}/{v['total']} ({v['approved']} approved)"
                                         for k, v in sorted(cov["stages"].items(), key=lambda kv: STAGES.index(kv[0]))))
            print("movie shots listed with --all" if not args.all else "")
        elif action == "approve" and getattr(args, "bulk", False):
            # T120: everything these filters list, each stage approved as a single approve would (the stage:
            # --stage, else the one each card shows); stages already approved and current are left alone
            if not (args.ids or stage or args.status or args.group or args.priority):
                sys.exit("fs7 review approve --bulk: give a filter (ids/globs, --stage, --status, --group, --priority)")
            items = []
            for r in select(rows, args.ids, stage, args.status, args.group, args.priority):
                st = next(x for x in r["stages"] if x["stage"] == (stage or r["active"]))
                if st["owner"] == r["id"] and not (st["status"] == "approved" and not st["stale"]) and not r["empty"]:
                    items.append({"id": r["id"], "stage": st["stage"]})
            for it in items:
                print(f"{it['id']} [{it['stage']}]")
            if getattr(args, "dry_run", False):
                print(f"{len(items)} stages would be approved (--dry-run)")
                return
            evs, skipped = bulk_status(store, Context(store=store), items, args.who, args.note or "")
            for why in skipped:
                print(f"skipped: {why}")
            print(f"{len(evs)} stages approved")
        elif action == "agent-pick":
            # T120: an agent's provisional pick (review doesn't block): exported like a pick by fs7 concept pick
            # --from-board, shown as "agent pick, not reviewed", replaced when Mikola picks in that brief
            if not args.note:
                sys.exit("fs7 review agent-pick CANDIDATE --who SESSION --note WHY")
            ctx = Context(store=store)
            for cid in args.ids:
                owner = next((o for (o, _st), cs in ctx.candidates().items() for c in cs if c.id == cid), None)
                if owner is None:
                    raise ReviewError(f"no concept candidate {cid!r}")
                ev = decide(store, ctx.assets[owner], cid, "agent-pick", args.who, args.note, ctx=ctx)
                print(f"{cid}: agent pick on {ev.asset} [{ev.stage}] (fs7 concept pick --from-board exports it)")
        elif action in ("ready", "wip", "approve", "changes"):
            status = {"approve": "approved"}.get(action, action)
            if action == "changes" and not args.note:
                sys.exit("fs7 review changes: say what to change (--note)")
            ctx = Context(store=store)
            for p in args.ids:
                r = one(rows, p)
                a = ctx.assets[r["id"]]
                ev = set_status(store, a, status, args.who, args.note or "", stage=stage, ctx=ctx)
                where = f" (on {ev.asset})" if ev.asset != r["id"] else ""
                print(f"{r['id']} [{ev.stage}]: {LABELS[status]} [{ev.hash}]{where}" +
                      (" (snapshot kept)" if ev.snapshot else ""))
        elif action == "note":
            if not args.note:
                sys.exit("fs7 review note: --note TEXT")
            r = one(rows, args.ids[0] if args.ids else "")
            st = stage or r["active"]
            if st not in r["pipe_stages"]:
                raise ReviewError(f"{r['id']} has the stages {', '.join(r['pipe_stages'])}, not {st!r}")
            owner = _owner(r, st)
            ev = store.add(owner, args.who, "note", text=args.note, reply_to=args.reply, branch_name=branch(),
                           stage=st)
            print(f"{r['id']} [{st}]: note {ev.id}" + (f" (on {owner})" if owner != r["id"] else ""))
        elif action == "shot":
            if len(args.ids) != 2:
                sys.exit("fs7 review shot ASSET PNG")
            r = one(rows, args.ids[0])
            png = Path(args.ids[1])
            if png.suffix.lower() not in (".png", ".jpg", ".jpeg") or not png.is_file():
                sys.exit(f"fs7 review shot: {png} is not a PNG/JPEG file")
            ev = store.add(r["id"], args.who, "shot", text=args.note or "", file=png, branch_name=branch(),
                           stage="ingame" if "ingame" in r["pipe_stages"] else None)
            print(f"{r['id']}: shot {ev.file}")
        elif action == "verify":
            _verify(args, rows, store)
        else:
            sys.exit(f"fs7 review: unknown action {action}")
    except ReviewError as e:
        sys.exit(f"fs7 review: {e}")


def r_main(r: dict) -> str:
    return MAIN[r["pipe"]]


def _where(r: dict, st: dict) -> str:
    """Where a stage's content is (or goes), for `show`."""
    info, s = st["info"], st["stage"]
    if r.get("pipe") in MUSIC_PIPES:
        if s == "reference":
            return ", ".join([f"$FS7_WORK/{MUSIC_REF}/{c}" for c in info.get("clips", [])] +
                             [f"FF7 song {x}" for x in info.get("ff7", [])] +
                             [f"missing: {m}" for m in info.get("missing", [])]) or "no reference named in the score"
        if s in ("score", "render"):
            return ", ".join(f"mod/{f}" for f in st["files"])
        if s == "ingame":
            takes = info.get("takes", []) + info.get("found", [])
            cur = [t for t in takes if t.get("current")]
            return (f"{len(cur)} take(s) of this version" if cur else "no take of this version") + \
                (f", {len(takes) - len(cur)} older" if len(takes) > len(cur) else "")
        return ""
    c = info.get("cands") or {}
    cands = (f"; {c['n']} candidates in {c['rounds']} round(s): {c['picked']} picked, {c['rejected']} rejected, "
             f"{c['open']} open" + (f", not exported: {', '.join(c['unexported'])}" if c.get("unexported") else "")
             if c.get("n") else "")
    if s == "concept":
        return (", ".join(info.get("sheets", [])) or f"no sheet yet: mod/graphics/concept/{'/'.join(info.get('ca', []))}"
                "-<name>.png") + cands + (f" (concept/{st['owner'].split('/', 1)[1]})" if st["owner"] != r["id"] else "")
    if s == "template":
        return f"$FS7_WORK/{info['dir']}/" if info.get("dir") else f"fs7 template ({info.get('name')}; T094)"
    if s == "wip":
        return ", ".join(st["files"]) or f"{info.get('folder')} (sources: $FS7_WORK/{info.get('art')})"
    if s == "storyboard":
        return f"mod/{info.get('file')}"
    if s == "keyframe":
        return (", ".join(info.get("keys", [])) or "gen/shotNN/key.png (fs7 movie prep, then restyle first.png)") + cands
    if s == "encoded":
        return f"out/{info['video']}" if info.get("video") else ""
    if s == "ingame":
        return f"{len(info.get('shots', []))} shot(s)" if info.get("shots") else ""
    return ""


def _verify(args, rows: list[dict], store: Store) -> None:
    import sys
    from .studio.thumbs import Thumbs, verify
    sel = [r for p in args.ids for r in find(rows, p)] if args.ids else rows
    if args.group:
        sel = [r for r in sel if r["group"] == args.group]
    thumbs = Thumbs(store.root / "thumbs", config.MOD, store)
    res = verify(sel, thumbs, fresh=args.fresh, jobs=args.jobs or 4, log=print)
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        for f in res["failures"]:
            print(f"FAIL {f['asset']} [{f['stage']}] {f['side']}: {f['error']}")
        for f in res.get("warnings", []):
            print(f"WARN {f['asset']} [{f['stage']}] {f['side']} (submitted snapshot, not this checkout): {f['error']}")
        print(f"fs7 review verify: {len(sel)} assets, {res['checked']} previews ({res['unique']} distinct, "
              f"{res['hidden']} hidden on purpose, {res['texts']} text-only), {len(res['failures'])} failures, "
              f"{res['seconds']} s; cache {thumbs.cache}")
    if res["failures"]:
        sys.exit(1)

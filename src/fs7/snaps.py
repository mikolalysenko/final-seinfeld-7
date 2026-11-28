"""What a Snap! looks like: the attacker's clips, the script that plays them and the effect file's sheets (T315).

`mod/limits/<who>.toml` (docs/LIMITS.md) gives a slot a look:

    [snap."1-1"]
    look = "jerry/mic-drop.json"           # written by the Snap!'s recipe (mod/graphics/source/models/snaps/)

    [[snap."1-1".textures.paste]]          # the effect file's TIMs, in mod/summons' [textures] format
    tim = "BLAVER.BIN/0015a8-512x208-4bpp-pal0.png"
    at = [0, 0]
    image = "jerry/brick.png"              # relative to mod/limits/

The look file (JSON; `snap_kit.write` makes it) holds:

* `clips`: {entry: {"body": clip, "weapon": clip}} for the effect file's animation container
  (`snapkit.Pack`: entry i plays as body slot 44 + i, its weapon clip moves the equipped weapon);
* `model`: {slot: {"body": clip, "weapon": clip}} clips put in the party model's own body slots (42 and 43
  are empty in every party file, and no script plays CLOUD's 37; the limit's container is not loaded yet when
  the close-up before a Snap! plays, so the close-up's gesture must be one of the model's own slots);
* `script`: the party model's animation script for the slot (60 + the slot's index: 1-1 = 60, 1-2 = 61, 1-3 = 62,
  2-1 = 63 ...), as hex; `intro`: just the body slot the close-up plays (FF7's script, its `FC 00 E0` with
  that slot for the 00);
* `meshes`: {"0x262c8": {"hex": ...}} the effect's own meshes replaced in place (`snapkit.meshes` lists them; a
  new mesh may not take more bytes than the old): new geometry in a Snap!, the way a Cameo's creature is new;
* `effect`: the effect file the clips are for (checked against the slot's limit record).
* `scratch`: [{"at": "0xf00", "hex": ...}] code/data in the rebuilt animation container's
  unused tail. Packing reserves this space first; overlap or an out-of-container patch is refused.

A clip is {"key": 0|2|4, "frames": [[x, y, z, then x, y, z per track], ...]} (the root position, then each
bone's rotation in 1/4096 turns; a weapon clip has one track).

The build (`Builder.snaps`, after the battle models) and `fs7 limits record` (`patch_image`) apply it the same way:
the effect file from FF7's bytes with the texture edits, then the container refilled (`snapkit.fit`); the party
model's section 1 from FF7's bytes with the script appended, and the model slots set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import battlemodel as bm, limits, snapcode, snapkit, summons

SCRIPT_BASE = 60                 # the party model's script for a Snap! is 60 + how many of the member's slots before it are
                                 # filled (Cloud: Braver 60 ... Omnislash 66; seen in the emulator, T315)
GENERIC = bytes.fromhex("e8fc00e0eaf419f3ec2ce5ee")   # FF7's simplest limit script (BARRETT's 60): the close-up,
                                 # the effect, container entry 0 (slot 44)
MODEL_SLOTS = (37, 42, 43)       # body slots free in every party file: 42-43 are empty, no script plays CLOUD's 37
PARTY_BODY_SLOTS = 52            # body slots 0-51, then the weapon clips of slots 0-41
# HICLOUD is Jerry in the final duel. Barret and Vincent change models with their weapons.
MODELS = {"cloud": ["CLOUD", "HICLOUD"], "barret": ["BARRETT", "BARRETT2", "BARRETT3", "BARRETT4"], "tifa": ["TIFA"],
          "aeris": ["EARITH"], "red_xiii": ["RED13"], "yuffie": ["YUFI"], "cait_sith": ["KETCY"],
          "vincent": ["VINSENT", "VINSENT2", "VINSENT3"], "cid": ["CID"]}
FORM_MODELS = {"1-1": "GALL", "2-1": "DEATHGIG", "3-1": "HELLMASK", "4-1": "CHAOS"}

# Peterman's Catalogue (Cait Sith's Slots, 2-1) plays its reel result from effect files no limit record names
# (docs/LIMITS.md "Peterman's Catalogue outcomes", T377). The Slots look dresses them: `outcomes` {file: {meshes,
# code}} in catalogue.json, and texture edits of those files in its [snap."2-1".textures].
OUTCOME_FILES = ("TOYBOX", "RAKUSEKI", "MDANCE", "GATTAI", "TSOL", "LGIRL", "LV5DETH", "DEATH")
# Uncle Leo's forms attack from files no transformation record names either (BEAST: Berserk Dance, Beast Flare,
# Gigadunk, Splattercombo and Chaos Saber; SPARK Livewire; NIGHT Nightmare, also a summon's; SATAN Satan Slam):
# a form's look may dress them the same way (T392).
SIDE_FILES = {("cait_sith", "2-1"): OUTCOME_FILES,
              **{("vincent", s): ("BEAST", "SPARK", "NIGHT", "SATAN") for s in FORM_MODELS}}

INTRO = bytes.fromhex("fc00e0")  # in FF7's limit scripts: the close-up before the Snap! plays body slot 0 (the idle)
EXTRA_SCRIPTS = (69, 73)          # party scripts no limit slot uses (FF7 leaves fillers there): a look's `scripts`


@dataclass
class Look:
    who: str                     # FF7 party key
    slot: str
    source: str                  # mod/limits/<file>.toml
    path: Path | None = None     # the look file
    data: dict = field(default_factory=dict)
    textures: summons.TextureEdits = field(default_factory=summons.TextureEdits)

    outcome: str | None = None   # a Catalogue outcome's effect file (OUTCOME_FILES) this look dresses instead of the
                                 # slot's own: one per file, made by `load` from the Slots look
    index: int | None = None     # the party model's script for this slot (`ordinal`), set by apply/validate
    from_script: int | None = None   # FF7's script the slot's limit had (`script_plan`; None: GENERIC)

    @property
    def script_index(self) -> int:
        return self.index if self.index is not None else SCRIPT_BASE + limits.SLOTS.index(self.slot)


def ordinal(slots: list[int], slot: str) -> int:
    """The party model's script for the Snap! in `slot` given the member's 12 slot ids: 60 + the filled slots
    before it. So a slot filled where FF7 has none (a 1-3) moves the script of every later Snap! by one."""
    i = limits.SLOTS.index(slot)
    return SCRIPT_BASE + sum(1 for lid in slots[:i] if lid != limits.NONE)


def script_plan(ff7: list[int], final: list[int], patch: limits.Patch | None = None) -> dict[int, int | None]:
    """{script index: FF7's script index to copy there (None: GENERIC)} for every filled slot of `final` whose
    script is not already where FF7 keeps it: a limit FF7 gave this member takes its own script, a new record
    the one of the limit whose effect it shows (`effect_of`, else `like`) when that is the member's, else GENERIC
    (another member's effect file holds their clips, not this member's: a script written for one of the member's
    own effects would ask it for clips it does not have)."""
    own = {lid: ordinal(ff7, s) for s, lid in zip(limits.SLOTS, ff7) if lid != limits.NONE}
    plan: dict[int, int | None] = {}
    for s, lid in zip(limits.SLOTS, final):
        if lid == limits.NONE:
            continue
        src = own.get(lid)
        if src is None and patch is not None and lid in patch.limits:
            fields = patch.limits[lid]
            k = "effect_of" if "effect_of" in fields else "like"     # the effect it plays decides the clips it has
            try:
                ref = limits.ref(fields[k], k) if k in fields else None
            except ValueError:
                ref = None
            src = own.get(ref)
        idx = ordinal(final, s)
        if src != idx:
            plan[idx] = src
    return plan


def clip(d: dict, tracks: int) -> bm.Animation:
    """A look file's clip as an Animation (checked: every frame has the root and `tracks` rotations)."""
    key = int(d.get("key", 0))
    frames = []
    for row in d["frames"]:
        if len(row) != 3 + 3 * tracks:
            raise ValueError(f"a frame has {len(row)} numbers; {3 + 3 * tracks} expected ({tracks} tracks)")
        frames.append((tuple(row[:3]), [tuple(row[3 + 3 * i:6 + 3 * i]) for i in range(tracks)]))
    if not frames:
        raise ValueError("a clip needs frames")
    return bm.Animation(key, frames, len(frames))


def mesh(d: dict) -> bm.Mesh:
    """A look file's mesh: {"hex": the encoded mesh (snap_kit.mesh_json writes it), ...notes}."""
    m, end = bm.Mesh.parse(bytes.fromhex(d["hex"]), 0)
    return m


def load(mod: Path, cast: dict | None = None) -> tuple[list[Look], list[str]]:
    """Every [snap."<slot>"] in mod/limits/*.toml, with its look file read."""
    import tomllib
    looks, problems = [], []
    folder = mod / "limits"
    stems = limits.character_files(cast)
    for path in sorted(folder.glob("*.toml")) if folder.exists() else []:
        if path.name.startswith("."):
            continue
        key = stems.get(path.stem.lower())
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            continue                       # limits.load reports it
        for slot, t in (data.get("snap") or {}).items():
            where = f"mod/limits/{path.name} [snap.{slot!r}]"
            if key is None:
                continue
            if slot not in limits.SLOTS:
                problems.append(f"{where}: unknown slot (use {', '.join(limits.SLOTS)})")
                continue
            if not isinstance(t, dict):
                problems.append(f"{where}: must be a table")
                continue
            for k in set(t) - {"look", "textures"}:
                problems.append(f"{where}: unknown key {k!r} (look, textures)")
            lk = Look(key, slot, path.name)
            if "look" in t:
                lk.path = folder / str(t["look"])
                try:
                    lk.data = json.loads(lk.path.read_text())
                except (OSError, ValueError) as e:
                    problems.append(f"{where}: look {t['look']!r}: {e}")
                    continue
            lk.textures = summons.texture_edits(t.get("textures") or {}, folder, where, problems)
            looks.append(lk)
            looks += outcome_looks(lk, where, problems)
    return looks, problems


def outcome_looks(lk: Look, where: str, problems: list[str]) -> list[Look]:
    """One Look per Catalogue outcome file the Slots look dresses (its `outcomes` and its texture edits of those
    files): they go through `edit_effect` like any slot's file, and change nothing in the party model."""
    outcomes = lk.data.get("outcomes") or {}
    if not isinstance(outcomes, dict):
        problems.append(f"{where}: outcomes must be a table of effect files")
        return []
    t = lk.textures
    textured = {str(x.path).split("/")[-1].removesuffix(".BIN")
                for x in [*t.replace, *t.recolour, *t.paste]} | {str(x[0]).split("/")[-1].removesuffix(".BIN")
                                                                  for x in t.transparent}
    allowed = SIDE_FILES.get((lk.who, lk.slot), ())
    every = {f for fs in SIDE_FILES.values() for f in fs}
    files = set(outcomes) | (textured & every)
    if files - set(allowed):
        problems.append(f"{where}: outcomes belong to Cait Sith's Slots (2-1) and Uncle Leo's forms' attack files")
        return []
    out = []
    for eff in sorted(files):
        d = outcomes.get(eff) or {}
        if not isinstance(d, dict) or set(d) - {"meshes", "code"}:
            problems.append(f"{where}: outcomes.{eff}: an outcome file ({', '.join(allowed)}) "
                            "with meshes and code only")
            continue
        out.append(Look(lk.who, lk.slot, lk.source, None, {"effect": eff, **d}, lk.textures, outcome=eff))
    return out


def slot_effects(disc, patch: limits.Patch | None = None) -> dict[tuple[str, str], str]:
    """(party key, slot) -> the MAGIC/ file stem the Snap! there plays (after `patch`'s records and slots)."""
    from .kernel import Kernel
    base = limits.Base.from_disc(disc, Kernel(disc.read("INIT/KERNEL.BIN")))
    table = dict(base.table)
    if patch is not None:
        for lid, fields in patch.limits.items():
            table[lid] = limits.build_record(lid, fields, base.table)
        slots = limits.final_slots(patch, base)
    else:
        slots = {k: limits.slots_of(base.growth, i) for i, k in enumerate(limits.CHARACTERS)}
    files = limits.effect_files(disc.read("BATTLE/BATTLE.X"), disc)
    out = {}
    for key, ids in slots.items():
        for s, lid in zip(limits.SLOTS, ids):
            if lid != limits.NONE:
                eff = table[lid][0x0D]
                if eff < len(files):
                    out[(key, s)] = files[eff].split("/")[-1].removesuffix(".BIN").split(";")[0]
    return out


def validate(looks: list[Look], disc=None, patch: limits.Patch | None = None) -> list[str]:
    """What a build would refuse: files that don't say what they're for, clips that don't decode or don't fit,
    two Snap!s on one effect file or one model slot."""
    problems = []
    effects = slot_effects(disc, patch) if disc is not None else {}
    plan = plans(disc, patch) if disc is not None else {}
    for lk in looks:
        if lk.who in plan:
            _, fin, pl = plan[lk.who]
            lk.index = ordinal(fin, lk.slot)
            lk.from_script = pl[lk.index] if lk.index in pl else lk.index
    by_file: dict[str, dict[int, Look]] = {}       # effect file -> container entry -> the look that fills it
    by_model: dict[tuple[str, int], Look] = {}
    for lk in looks:
        where = f"mod/limits/{lk.source} [snap.{lk.slot!r}]"
        d = lk.data
        for k in set(d) - {"version", "who", "slot", "effect", "clips", "model", "script", "intro", "about", "meshes",
                           "code", "camera", "battle", "form", "stored", "scripts", "reels", "template", "scratch", "outcomes"}:
            problems.append(f"{where}: look file: unknown key {k!r}")
        if d.get("slot", lk.slot) != lk.slot:
            problems.append(f"{where}: the look file is for slot {d.get('slot')}")
        if lk.outcome:
            where += f" outcomes.{lk.outcome}"
        eff = lk.outcome or effects.get((lk.who, lk.slot))
        if disc is not None and eff is None:
            problems.append(f"{where}: no Snap! in that slot")
            continue
        if d.get("effect") and eff and d["effect"].upper() != eff:
            problems.append(f"{where}: the look is for {d['effect']}, the Snap! in {lk.slot} plays {eff}")
        if d.get("clips") and eff:             # two Snap!s may share an effect file, not a container entry
            mine = by_file.setdefault(eff, {})
            for i in d["clips"]:
                other = mine.get(int(i))
                if other is not None and other is not lk:
                    problems.append(f"{where}: {eff} entry {i} is also filled by [snap.{other.slot!r}]")
                mine[int(i)] = lk
        for s in (d.get("model") or {}):
            if int(s) not in MODEL_SLOTS:
                problems.append(f"{where}: model slot {s}: use {' or '.join(map(str, MODEL_SLOTS))}")
            other = by_model.get((lk.who, int(s)))
            if other is not None:
                problems.append(f"{where}: model slot {s} is also used by [snap.{other.slot!r}]")
            by_model[(lk.who, int(s))] = lk
        if "form" in d:
            form = d["form"]
            expected = FORM_MODELS.get(lk.slot) if lk.who == "vincent" else None
            if not isinstance(form, dict) or form.get("model") != expected or expected is None:
                problems.append(f"{where}: form must be Vincent's own transformation for this slot")
            elif disc is not None:
                try:
                    fm = installed_form(disc, expected)
                    edit_form(fm, form)
                except (ValueError, KeyError, bm.ModelError) as e:
                    problems.append(f"{where}: form: {e}")
        if "script" in d and "intro" in d:
            problems.append(f"{where}: give script or intro, not both")
        if "script" in d:
            try:
                code = bytes.fromhex(d["script"])
                if not code or code[-1] != 0xEE:
                    problems.append(f"{where}: the script must end in EE")
            except ValueError:
                problems.append(f"{where}: script is not hex")
        if "intro" in d and not (isinstance(d["intro"], int) and 0 <= d["intro"] < 0x8E):
            problems.append(f"{where}: intro = {d['intro']!r} must be a body slot 0-141")
        if disc is not None and eff and d.get("meshes"):
            have = {o: n for o, n, _ in snapkit.meshes(effect_source(disc, [lk], eff))}
            for at in d["meshes"]:
                if int(at, 0) not in have:
                    problems.append(f"{where}: {eff} has no mesh at {at} (fs7.snapkit.meshes lists them)")
        if disc is not None and eff:
            problems += [f"{where}: {p}" for p in snapcode.check(lk, disc)]
            try:
                edit_effect(effect_source(disc, [lk], eff), lk, eff)
                for name in MODELS[lk.who]:
                    edit_model(bm.BattleModel.parse(_lzs(disc, name), name), lk)
            except (ValueError, KeyError, snapkit.PackError, bm.ModelError) as e:
                problems.append(f"{where}: {e}")
    try:
        snapcode.battle_patches(looks)          # two looks' battle-code hooks must not overlap (T388)
    except (ValueError, KeyError) as e:
        problems.append(f"mod/limits [snap]: {e}")
    return problems


def _lzs(disc, name: str) -> bytes:
    from . import lzss
    return lzss.decompress(disc.read(f"ENEMY6/{name}.LZS"))


def tracks_of(who: str) -> int:
    from . import config
    from .disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        return len(bm.BattleModel.parse(_lzs(d, MODELS[who][0])).skeleton.bones)
    finally:
        d.close()


def effect_source(disc, looks: list[Look], eff: str) -> bytes:
    """An isolated effect remix: cereal gets its own copy of Dynamite.

    Its original remains Frank's Waterpik. Every source body clip must be
    replaced for Jerry's skeleton before this copy can be installed.
    """
    templates = [lk.data.get("template") for lk in looks]
    if all(t is None for t in templates):
        return disc.read(f"MAGIC/{eff}.BIN")
    if any(t != "DYNAMITE" for t in templates) or eff != "CLIMB" or any(lk.who != "cloud" for lk in looks):
        raise ValueError("only Jerry's isolated CLIMB <- DYNAMITE remix is supported")
    return disc.read("MAGIC/DYNAMITE.BIN")


def edit_effect(blob: bytes, lk: "Look | list[Look]", eff: str, tracks: int | None = None) -> tuple[bytes, dict]:
    """The effect file (FF7's bytes) with the texture edits and clips of the looks that play it; returns it and
    what was done."""
    looks = lk if isinstance(lk, list) else [lk]
    path = f"MAGIC/{eff}.BIN"
    ops = [op for x in looks for op in file_ops(x).get(path, [])]
    what: dict = {}
    if ops:
        blob, done = summons.edit_file(path, blob, ops)
        what["textures"] = done
    for x in looks:                          # the effect's own meshes, replaced in place (snapkit.put_mesh)
        for at, m in (x.data.get("meshes") or {}).items():
            replacement = mesh(m)
            if eff == "GOSPEL" and int(at, 0) == 0x23AE4:
                from collections import Counter
                original = bm.Mesh.parse(blob, int(at, 0))[0]
                if (len(replacement.vertices) != len(original.vertices)
                        or Counter(p.kind for p in replacement.polys) != Counter(p.kind for p in original.polys)):
                    raise ValueError("GOSPEL angel requires native vertex and polygon group counts (fixed work buffers)")
            blob = snapkit.put_mesh(blob, int(at, 0), replacement)
            what.setdefault("meshes", []).append(at)
    blob, code = snapcode.effect(blob, looks)    # the effect's own step counts (T326)
    if code:
        what["code"] = code
    clips = {i: c for x in looks for i, c in (x.data.get("clips") or {}).items()}
    scratch = [p for x in looks for p in (x.data.get("scratch") or [])]
    if scratch and not clips:
        raise ValueError("scratch requires rebuilt animation clips")
    if clips:
        tracks = tracks or tracks_of(looks[0].who)
        template = looks[0].data.get("template")
        pack = snapkit.pack_of(template or eff, blob, tracks_of("cid") if template else tracks)
        if template and set(pack.body) - {int(i) for i in clips}:
            raise ValueError("a cross-skeleton remix must replace every source body clip")
        body = {int(i): clip(c["body"], tracks) for i, c in clips.items() if "body" in c}
        weapon = {int(i): clip(c["weapon"], 1) for i, c in clips.items() if "weapon" in c}
        span = pack.span
        patches = scratch_regions(scratch, pack.at, span)
        if patches:
            pack.span = patches[0][0] - pack.at
        what["clips"] = snapkit.fit(pack, body, weapon) | {"entries": sorted(int(i) for i in clips)}
        pack.span = span
        out = bytearray(blob)
        out[pack.at:pack.at + pack.span] = pack.encode()
        for at, raw in patches:
            if any(out[at:at + len(raw)]):
                raise ValueError(f"scratch at {at:#x} overlaps packed animation data")
            out[at:at + len(raw)] = raw
        if patches:
            what["scratch"] = [f"{at:#x}+{len(raw)}" for at, raw in patches]
        blob = bytes(out)
    return blob, what


def scratch_regions(entries: list[dict], start: int, span: int) -> list[tuple[int, bytes]]:
    """Bound auxiliary effect code/meshes to a pack's unused tail, without growing the overlay."""
    patches = sorted((int(str(p["at"]), 0), bytes.fromhex(p["hex"])) for p in entries)
    end = start
    for at, raw in patches:
        if not raw or at < start or at + len(raw) > start + span:
            raise ValueError(f"scratch at {at:#x} must be nonempty and inside the animation container")
        if at < end:
            raise ValueError(f"scratch at {at:#x} overlaps another scratch region")
        end = at + len(raw)
    return patches


def file_ops(lk: Look) -> dict[str, list]:
    t = lk.textures
    return summons.file_edits([summons.Patch(Path(lk.source), summons.SUMMONS[0], replace=t.replace,
                                             transparent=t.transparent, recolour=t.recolour, paste=t.paste)])


def edit_model(model: bm.BattleModel, lk: Look, base1: bytes | None = None, *, check_budget: bool = True) -> dict:
    """The party model with the look's script and model-slot clips (in place). `base1`: FF7's section 1, which the
    script edit starts from (default: the model's own). Returns what was done."""
    d = lk.data
    what: dict = {}
    sec1 = base1 if base1 is not None else model.sections[1]
    code = None
    if "script" in d:
        code = bytes.fromhex(d["script"])
    elif "intro" in d:
        old = GENERIC if lk.index is not None and lk.from_script is None else \
            snapkit.script_bytes(sec1)[lk.from_script if lk.from_script is not None else lk.script_index]
        if INTRO not in old:
            raise ValueError(f"script {lk.script_index} has no close-up ({INTRO.hex(' ')}) to give slot {d['intro']}")
        code = old.replace(INTRO, bytes([0xFC, d["intro"], 0xE0]), 1)
    if code is not None:
        what["script"] = {lk.script_index: code.hex(" ")}
    for i, c in (d.get("scripts") or {}).items():
        # Extra scripts past every limit's (T396: a follow-up action's script that BATTLE.X's table names,
        # e.g. Finishing Touch's second phase, moved off the 4-1 Snap!'s script 67).
        if not EXTRA_SCRIPTS[0] <= int(i) <= EXTRA_SCRIPTS[1]:
            raise ValueError(f"scripts.{i}: extra scripts go in {EXTRA_SCRIPTS[0]}-{EXTRA_SCRIPTS[1]}")
        what.setdefault("script", {})[int(i)] = c
    if "reels" in d:
        if lk.who != "cait_sith" or lk.slot != "2-1" or lk.path is None:
            raise ValueError("reel artwork belongs to Cait Sith's Slots look")
        edit_reels(model, lk.path.parent / d["reels"])
        what["reels"] = d["reels"]
    if "stored" in d:
        # Peterman's Slots presentation lives in KETCY itself. Replacing its
        # three native clips avoids duplicating them into scarce free slots.
        if lk.who != "cait_sith" or lk.slot != "2-1" or set(d["stored"]) - {"12", "13", "14"}:
            raise ValueError("stored clips are only Cait Sith's Slots presentation (12-14)")
        before = bm.BattleModel.parse(model.encode(), model.name) if check_budget else None
        _replace_body_clips(model, {s: c["body"] for s, c in d["stored"].items()})
        body, weapons, _ = model.clips()
        for s, c in d["stored"].items():
            if "weapon" in c:
                slot = int(s)
                if slot not in weapons:
                    raise ValueError(f"{model.name}: no weapon clip {slot}")
                anim = clip(c["weapon"], 1)
                if len(anim.frames) != len(body[slot][1].frames):
                    raise ValueError(f"{model.name}: weapon {slot} must retain the body clock")
                model.sections[weapons[slot][0]] = anim.encode()
        problems = bm.budget_problems(before, model.encode()) if before else []
        if problems:
            raise ValueError(f"{model.name}: " + "; ".join(problems))
        what["stored_slots"] = sorted(map(int, d["stored"]))
    tracks = len(model.skeleton.bones)
    for s, c in (d.get("model") or {}).items():
        s = int(s)
        if "body" in c:
            model.sections[model.animation_slots()[s]] = clip(c["body"], tracks).encode()
        if "weapon" in c:
            _anim_sections(model, PARTY_BODY_SLOTS + s + 1)
            model.sections[model.animation_slots()[PARTY_BODY_SLOTS + s]] = clip(c["weapon"], 1).encode()
        what.setdefault("model_slots", []).append(s)
    return what


def edit_reels(model: bm.BattleModel, png: Path) -> None:
    """Keep Peterman's face atlas and repair the UI sprites sharing its TIM.

    The tiger eye occupied the reel faces' rectangle. Move that 64px tile
    into the unused lower-right corner and update its UVs before drawing
    the catalogue. Palette zero remains the model's; rows 1/2 are the reels.
    """
    from PIL import Image
    from .tim import Tim, from_rgba
    if model.name != "KETCY" or model.tim_index is None:
        raise ValueError("reel artwork requires KETCY's TIM")
    t = Tim.parse(model.sections[model.tim_index])
    art = Image.open(png)
    if art.mode != "P" or art.size != (128, 160) or (t.width, t.height, t.clut_h) != (128, 224, 3):
        raise ValueError("reels need a 128x160 indexed PNG and KETCY's 128x224, three-palette TIM")
    im = t.to_image()
    moved = False
    for bone in model.skeleton.bones:
        for p in bone.mesh.polys if bone.mesh else []:
            if p.uv and all(0 <= u <= 64 and 64 <= v <= 128 for u, v in p.uv):
                p.uv = tuple((min(u + 64, 127), min(v + 96, 223)) for u, v in p.uv)
                moved = True
    eye = im.crop((0, 64, 64, 128) if moved else (64, 160, 128, 224))
    im.paste(art, (0, 64))
    im.paste(eye, (64, 160))
    im.putpalette(art.getpalette())
    im.info["transparency"] = 0
    for row in (1, 2):
        t = Tim.parse(t.import_image(im, palette=row))
    # These are solid UI icons; importing a palette normally preserves the
    # old STP bits, which is wrong for new symbols and non-idempotent for black.
    palette = art.getpalette()
    for row in (1, 2):
        for i in range(16):
            value = from_rgba(*palette[3*i:3*i+3], 0 if i == 0 else 255)
            at = t.clut_off + 2 * (row * t.clut_w + i)
            t.blob[at:at+2] = value.to_bytes(2, "little")
    model.sections[model.tim_index] = bytes(t.blob)


def _replace_body_clips(model, clips):
    body, _, _ = model.clips()
    for key, data in clips.items():
        slot = int(key)
        if slot not in body:
            raise ValueError(f"{model.name}: no body clip {slot}")
        section, old = body[slot]
        anim = clip(data, len(model.skeleton.bones))
        if len(anim.frames) != len(old.frames):
            raise ValueError(f"{model.name}: clip {slot} must retain its {len(old.frames)}-frame clock")
        model.sections[section] = anim.encode()


def edit_form(model: bm.BattleModel, form: dict) -> None:
    """A transformed Leo uses stored model clips, not a MAGIC animation pack.

    Only existing clips/bones can be replaced. Preserve the skeleton and script
    clocks, and check the same model memory budget used by ordinary imports.
    `meshes` {bone: mesh} replaces a bone's mesh, `add` {bone: mesh} appends
    flat polygons to the installed one (the head keeps its engine eyes: Ear
    Hair's tufts, T392), `recolour` {bone: {"rgb": [r, g, b], "keep": 0.6}}
    repaints a bone's flat polygons, each corner keeping that share of its
    shading relative to the part's median (the coat as fur, a bathrobe).
    """
    if set(form) - {"model", "clips", "meshes", "add", "recolour"}:
        raise ValueError("unknown transformation fields")
    before = bm.BattleModel.parse(model.encode(), model.name)
    _replace_body_clips(model, form.get("clips", {}))
    for key, data in form.get("meshes", {}).items():
        bone = int(key)
        if not 0 < bone < len(model.skeleton.bones):
            raise ValueError(f"{model.name}: invalid prop bone {bone}")
        model.skeleton.bones[bone].mesh = mesh(data)
    for key, data in form.get("add", {}).items():
        bone = int(key)
        if not 0 < bone < len(model.skeleton.bones):
            raise ValueError(f"{model.name}: invalid bone {bone} to add to")
        model.skeleton.bones[bone].mesh = joined(model.skeleton.bones[bone].mesh, mesh(data))
    for key, data in form.get("recolour", {}).items():
        bone = int(key)
        if not 0 < bone < len(model.skeleton.bones) or model.skeleton.bones[bone].mesh is None:
            raise ValueError(f"{model.name}: no mesh on bone {bone} to recolour")
        recolour_mesh(model.skeleton.bones[bone].mesh, data["rgb"], float(data.get("keep", .6)))
    problems = bm.budget_problems(before, model.encode())
    if problems:
        raise ValueError(f"{model.name}: " + "; ".join(problems))


def installed_form(disc, name: str) -> bm.BattleModel:
    """A form's model as a build has it before the looks: FF7's file with mod/models/battle/<name>'s glTF (Leo's
    head on the form, T234), which is what `edit_form` changes and budgets in a build."""
    from . import config
    model = bm.BattleModel.parse(_lzs(disc, name), name)
    gltf = config.MOD / "models" / "battle" / name / f"{name}.glb"
    if gltf.exists():
        model, _ = bm.import_gltf(model, gltf)
    return model


def joined(old: bm.Mesh | None, extra: bm.Mesh) -> bm.Mesh:
    """`old` with `extra`'s vertices and flat polygons appended (its textured polygons and pages stay)."""
    if old is None:
        return extra
    if any(p.kind[0] == "t" for p in extra.polys):
        raise ValueError("only flat polygons can be added to a form's mesh")
    n = len(old.vertices)
    polys = list(old.polys) + [bm.Poly(p.kind, tuple(v + n for v in p.v), rgb=p.rgb, code=p.code, extra=p.extra)
                               for p in extra.polys]
    return bm.Mesh(list(old.vertices) + list(extra.vertices), polys, old.pages)


def recolour_mesh(m: bm.Mesh, rgb, keep: float = .6) -> None:
    """Every flat polygon of `m` in `rgb`, each corner as much lighter or darker than the part's median as it was
    (to the power `keep`), clamped to 0.55-1.45: the form's own shading stays, its colour goes."""
    flat = [p for p in m.polys if p.kind[0] == "c"]
    if not flat:
        return
    lum = sorted(sum(c) / 3 for p in flat for c in p.rgb)
    mid = max(lum[len(lum) // 2], 1.0)
    for p in flat:
        p.rgb = tuple(tuple(int(min(255, max(0, round(k * min(1.45, max(.55, (max(sum(c) / 3, 1) / mid) ** keep))))))
                            for k in rgb) for c in p.rgb)


def _anim_sections(model: bm.BattleModel, count: int) -> None:
    """Grow the model's animation sections to `count` with empty ones, inserted before its TIM: a party file has
    weapon clips only for body slots 0-41 (sections 2-95), and the battle reads the weapon clip of body slot s
    from animation section 52 + s, so a clip put in slot 42 or 43 needs one there. The TIM stays the 17th
    section from the end, which is how the battle finds where the body ends (docs/FORMATS.md)."""
    have = len(model.animation_slots())
    if have >= count:
        return
    at = model.tim_index
    if at is None or at != 2 + have:
        raise ValueError(f"{model.name}: the TIM does not follow the animations")
    n = count - have
    model.sections[at:at] = [snapkit.EMPTY] * n
    model.kinds[at:at] = ["empty"] * n
    model.weapons = {i + n if i >= at else i: w for i, w in model.weapons.items()}


def plans(base, patch: limits.Patch | None) -> dict[str, tuple[list[int], list[int], dict[int, int | None]]]:
    """Per party member: (FF7's slot ids, the final ones, `script_plan`) for every member with a plan to carry out."""
    from .kernel import Kernel
    b = limits.Base.from_disc(base, Kernel(base.read("INIT/KERNEL.BIN")))
    final = limits.final_slots(patch, b) if patch is not None else {}
    out = {}
    for i, key in enumerate(limits.CHARACTERS):
        ff7 = limits.slots_of(b.growth, i)
        fin = final.get(key, ff7)
        out[key] = (ff7, fin, script_plan(ff7, fin, patch))
    return out


# Peterman's Game Over and Death Joker play DEATH and LV5DETH, which the Death spell (magic 0x18) and L5 Death (enemy
# skill 0x13) load as well (T377's side effect). T395 keeps them apart: the disc file holds FF7's bytes (to their
# whole sectors) and then the dressed copy, and BATTLE.X's effect loader is hooked so that only the limit table's
# path (command 0x14: the Catalogue's outcomes) reads the copy; every other path reads FF7's first part, clamped to
# FF7's size whatever the file table's entry says. Docs: docs/LIMITS.md "Peterman's Catalogue outcomes".
PRIVATE_OUTCOMES = {"DEATH": 0x3D, "LV5DETH": 0x3C}     # outcome file -> its limit effect id
BATTLE_BASE = 0x800A0000
FILE_TABLE = 0x800EEBB8              # (u32 LBA, u32 bytes) per MAGIC/ file
LIMIT_FILES = 0x800EF838             # s16 file number per limit effect id
LOADER_LIMIT_JUMP = 0x800D1400       # the loader's limit path: j 0x800D14F8 (delay slot: sll v0, v0, 3)
LOADER_COMMON = 0x800D14F8           # a0, a1 = the file table's entry v0 / 8
LOADER_CALL = 0x800D1518             # jal 0x800D088C (the CD read: a0 LBA, a1 bytes, to 0x801B0000)
LOADER_DONE = 0x800D1520             # the loader's epilogue
CD_LOAD = 0x800D088C
DEBUG_STUB = 0x800D1530              # FF7's 4 KB nop function; `jr ra` first frees the rest (Double Dip, T388)
PRIVATE_CODE = 0x800D1540            # the hook's routines: 0x800D1540-0x800D15FF (docs/LIMITS.md)
PRIVATE_END = 0x800D1600


def private_loader(files: dict[int, tuple[int, int]]) -> tuple[bytes, int]:
    """The loader hook's routines at PRIVATE_CODE for `files` {file number: (FF7's bytes, the copy's bytes)}, both
    whole sectors; returns the code and where the clamp routine starts."""
    from .battlecode import assemble, hi_lo
    src: list = []
    for n, (ff7, copy) in sorted(files.items()):
        hi, lo = hi_lo(FILE_TABLE + 8 * n)
        src += [("ori", "t0", "zero", 8 * n), ("bne", "v0", "t0", f"other{n}"), ("lui", "at", hi),
                ("lw", "a0", (lo, "at")), ("lui", "a1", copy >> 16), ("ori", "a1", "a1", copy & 0xFFFF),
                ("jal", CD_LOAD), ("addiu", "a0", "a0", ff7 // 2048),       # the copy: after FF7's sectors
                ("j", LOADER_DONE), ("nop",), f"other{n}"]
    src += [("j", LOADER_COMMON), ("nop",), "clamp"]
    for n, (ff7, _) in sorted(files.items()):
        src += [("ori", "t0", "zero", 8 * n), ("bne", "v0", "t0", f"keep{n}"), ("nop",),
                ("lui", "a1", ff7 >> 16), ("ori", "a1", "a1", ff7 & 0xFFFF), f"keep{n}"]
    src += [("j", CD_LOAD), ("nop",)]
    code = assemble(src, PRIVATE_CODE)
    clamp = PRIVATE_CODE + 4 * sum(1 for x in src[:src.index("clamp")] if not isinstance(x, str))
    if PRIVATE_CODE + len(code) > PRIVATE_END:
        raise ValueError(f"the private-outcome loader is {len(code)} bytes, room for {PRIVATE_END - PRIVATE_CODE}")
    return code, clamp


def private_outcome(base, eff: str, blob: bytes) -> tuple[bytes, int, tuple[int, int]]:
    """The disc file for a dressed PRIVATE_OUTCOMES file: FF7's bytes to their whole sectors, then `blob`. Returns
    it, the file's number and (FF7's bytes, the copy's bytes)."""
    import struct
    ff7 = base.read(f"MAGIC/{eff}.BIN")
    module = base.module("BATTLE/BATTLE.X")
    n = struct.unpack_from("<h", module, LIMIT_FILES - BATTLE_BASE + 2 * PRIVATE_OUTCOMES[eff])[0]
    lba, size = struct.unpack_from("<II", module, FILE_TABLE - BATTLE_BASE + 8 * n)
    if lba != base.iso.find(f"MAGIC/{eff}.BIN").lba or size < len(ff7) or size % 2048:
        raise ValueError(f"{eff}: limit effect {PRIVATE_OUTCOMES[eff]:#x} is not FF7's file {n} ({lba}, {size})")
    copy = -(-len(blob) // 2048) * 2048
    return ff7.ljust(size, b"\0") + blob, n, (size, copy)


def private_hooks(disc, base, files: dict[int, tuple[int, int]]) -> list[str]:
    """Hook BATTLE.X's effect loader for `files` (private_loader), each site checked against FF7's bytes."""
    j = lambda op, t: (op << 26 | (t >> 2) & 0x3FFFFFF).to_bytes(4, "little")    # noqa: E731
    code, clamp = private_loader(files)
    sites = [(DEBUG_STUB, bytes(8), (0x03E00008).to_bytes(4, "little") + bytes(4),
              "FF7's empty debug stub returns at once"),
             (PRIVATE_CODE, bytes(PRIVATE_END - PRIVATE_CODE), code.ljust(PRIVATE_END - PRIVATE_CODE, b"\0"),
              "private Catalogue outcome loader"),
             (LOADER_LIMIT_JUMP, j(2, LOADER_COMMON), j(2, PRIVATE_CODE), "limit path: the outcome's copy"),
             (LOADER_CALL, j(3, CD_LOAD), j(3, clamp), "other paths: FF7's bytes only")]
    ff7, now = base.module("BATTLE/BATTLE.X"), disc.module("BATTLE/BATTLE.X")
    for at, old, new, about in sites:
        o = at - BATTLE_BASE
        if bytes(ff7[o:o + len(old)]) != old:
            raise ValueError(f"BATTLE.X {at:#x} ({about}): FF7 has {bytes(ff7[o:o + len(old)]).hex()}")
        have = bytes(now[o:o + len(old)])
        ours = at == PRIVATE_CODE and bytes(now[LOADER_LIMIT_JUMP - BATTLE_BASE:][:4]) == j(2, PRIVATE_CODE)
        if have not in (old, new) and not ours:          # an earlier build's routines (other copy sizes)
            raise ValueError(f"BATTLE.X {at:#x} ({about}): the build has {have.hex()}, neither FF7's nor the hook")
        disc.patch_module("BATTLE/BATTLE.X", o, new, f"Snap! {about}")
    return [f"BATTLE.X: private Catalogue outcome files {sorted(files)} (loader hook at {PRIVATE_CODE:#x})"]


def _party_model_with_clips(raw, native, gltf, looks, plan):
    """Install the final scripts and clips, reserving their measured size on a geometry retry."""
    name = native.name
    original = bm.BattleModel.parse(raw, name)
    sec1 = native.sections[1]
    old = snapkit.script_bytes(sec1)
    growth = 0
    for compact in (False, True):
        model = bm.BattleModel.parse(raw, name)
        if compact:
            packed, report = bm.import_gltf(native, gltf, extra_body_bytes=growth)
            for joint in report.changed:
                if joint.startswith("bone"):
                    i = int(joint[4:])
                    model.skeleton.bones[i].mesh = packed.skeleton.bones[i].mesh
        scripts = {i: (old[src] if src is not None else GENERIC) for i, src in plan.items()}
        for lk in looks:
            edits = edit_model(model, lk, sec1, check_budget=False)
            for i, code in edits.get("script", {}).items():
                scripts[i] = bytes.fromhex(code)
        model.sections[1] = snapkit.with_scripts(sec1, scripts)
        new = model.encode()
        over = bm.budget_problems(native, new)
        if not over:
            return new, compact
        if compact or not gltf.exists():
            raise ValueError(f"{name}: " + "; ".join(over))
        growth = max(0, bm.footprint(model).heap - bm.footprint(original).heap)


def apply(disc, mod: Path, cast: dict | None = None, patch: limits.Patch | None = None, base=None,
          log=print) -> list[str]:
    """Write every look onto `disc`, and move each party member's limit scripts to where their slots now need them
    (`script_plan`): effect files and party models made again from `base`'s bytes (the base disc: what FF7 has,
    so applying twice does the same). Returns notes for the build log."""
    from . import config, lzss
    from .disc import Disc
    looks, problems = load(mod, cast)
    if problems:
        raise ValueError("mod/limits [snap]: " + "; ".join(problems))
    own = base is None
    base = base or Disc.open(config.base_bin(1))
    notes = []
    try:
        plan = plans(base, patch)
        members = sorted({lk.who for lk in looks} | {k for k, (_, _, pl) in plan.items() if pl})
        if not members:
            return []
        # FF7's effect table (the base disc's): a build's own may point a Snap! at its private copy, a file with no
        # name, and the recorder applies the looks to a clone of a build (T391)
        effects = slot_effects(base, patch)
        files: dict[str, list[Look]] = {}
        for lk in looks:
            ff7, fin, pl = plan[lk.who]
            lk.index = ordinal(fin, lk.slot)
            lk.from_script = pl[lk.index] if lk.index in pl else lk.index
            eff = lk.outcome or effects.get((lk.who, lk.slot))
            if eff is None:
                raise ValueError(f"mod/limits/{lk.source} [snap.{lk.slot!r}]: no Snap! in that slot")
            files.setdefault(eff, []).append(lk)
        private: dict[int, tuple[int, int]] = {}
        for eff, mine in sorted(files.items()):
            blob, what = edit_effect(effect_source(base, mine, eff), mine, eff)
            who = ", ".join(f"{x.who} {x.slot}" for x in mine)
            if eff in PRIVATE_OUTCOMES and all(x.outcome == eff for x in mine):
                blob, n, private[n] = private_outcome(base, eff, blob)
                what = [*what, "kept behind FF7's bytes for the Catalogue alone"]
            if blob != disc.read(f"MAGIC/{eff}.BIN"):
                disc.replace(f"MAGIC/{eff}.BIN", blob, f"Snap! {who}: " + ", ".join(what))
            notes.append(f"{who} ({eff}): {', '.join(what) or 'nothing'}")
        for lk in looks:
            form = lk.data.get("form")
            if not form:
                continue
            name = FORM_MODELS.get(lk.slot) if lk.who == "vincent" else None
            if name is None or form.get("model") != name:
                raise ValueError("a form must belong to this Vincent Snap")
            model = installed_form(base, name)          # not the disc's: a build a look was already put on
            edit_form(model, form)
            disc.replace(f"ENEMY6/{name}.LZS", lzss.compress(model.encode()), f"Snap! Leo form {name}")
            notes.append(f"{name}: transformation choreography and props")
        if private:
            notes += private_hooks(disc, base, private)
        from . import snapsound
        notes += snapsound.apply(disc, base, mod)
        notes += snapcode.cameras(disc, looks, base, log)
        notes += snapcode.battle(disc, looks, base)
        for who in members:
            mine = [lk for lk in looks if lk.who == who]
            _, _, pl = plan[who]
            for name in MODELS[who]:
                raw = lzss.decompress(disc.read(f"ENEMY6/{name}.LZS"))
                native = bm.BattleModel.parse(_lzs(base, name), name)
                gltf = mod / "models" / "battle" / name / f"{name}.glb"
                new, compact = _party_model_with_clips(raw, native, gltf, mine, pl)
                if compact:
                    notes.append(f"{name}: compact quads keep the complete Snap clips inside party RAM")
                if new != raw:
                    disc.replace(f"ENEMY6/{name}.LZS", lzss.compress(new), f"Snap! scripts/clips for {who}")
            if pl:
                notes.append(f"{who}: limit scripts moved to their slots " +
                             ", ".join(f"{i}<-{src if src is not None else 'generic'}" for i, src in sorted(pl.items())))
    finally:
        if own:
            base.close()
    return notes


def sources(mod: Path, who: str, slot: str, cast: dict | None = None) -> dict:
    """The files this checkout makes `who`'s Snap! in `slot` from (a recording is stale when they change): the
    member's own mod/limits file(s) (records, slots, growth, every look's table), the slot's look and its PNGs, and
    those of any look on the same effect file (two Snap!s that share HAKOU or TIFA.BIN change each other). Another
    member's Snap!s do not make this one stale (T337: every landing staled every recording)."""
    import hashlib
    out = {}
    # Recordings include the actual sound bank and battle reaction code, not only the animation JSON.
    for rel in ("mod/music/samples.toml", "references/audio/sitcom-laughter-cc0.mp3",
                "src/fs7/snapsound.py", "src/fs7/battlecode.py"):
        path = mod.parent / rel
        if path.exists():
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    stems = limits.character_files(cast)
    for p in sorted((mod / "limits").glob("*.toml")):
        if not p.name.startswith(".") and stems.get(p.stem.lower()) == who:
            out[f"mod/limits/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    looks, _ = load(mod, cast)
    mine = [lk for lk in looks if (lk.who, lk.slot) == (who, slot)]
    effects = {str(lk.data.get("effect", "")).upper() for lk in mine if lk.data.get("effect")}
    for lk in looks:
        if any(lk is m for m in mine) or str(lk.data.get("effect", "")).upper() in effects:
            files = ([lk.path] if lk.path else []) + [r.png for r in lk.textures.paste + lk.textures.replace]
            if lk.path and lk.data.get("reels"):
                files.append(lk.path.parent / lk.data["reels"])
            for f in files:
                out[str(f.relative_to(mod.parent))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


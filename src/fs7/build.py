"""Build a patched disc image from the sources in mod/.

Inputs (all optional):

* mod/cast.toml               party names, start-of-game names, name swaps
                              (field dialog, KERNEL text, battle names)
* mod/text/field/<MAP>.txt    per-map dialog overrides (see textfile.py)
* mod/text/kernel/NN-*.txt    item/materia/menu text overrides (KERNEL section NN)
* mod/text/battle/sceneNNN.txt  battle lines (AI script strings) of scene NNN (see battle.py)
* mod/battle/*.toml           enemy / attack / spell stat overrides (see combat.py)
* mod/limits/<who>.toml       limit breaks (Snap!s): records, slots, learning, names (limits.py); their looks:
                              clips, scripts, effect sheets (snaps.py)
* mod/summons/*.toml          Cameo (summon) stats, effect swaps, creature models, textures (summons.py)
* mod/text/menus.toml         fixed-width executable/MENU overlay string tables
* mod/music/hooks.toml        field-script points that play a sting (see fieldmusic.py)
* mod/graphics/menu/<N>.png   48x48 menu portraits replacing MENU/<N>.TIM
* mod/graphics/title.png      320x224 title logo (BATTLE/TITLE.BIN)
* mod/graphics/tim/<PATH>/... any embedded TIM, named as unpacked (see textures.py)
* mod/graphics/patches/*.toml small texel patches (a glyph, an icon) to any TIM (texpatch.py)
* mod/models/field/<NAME>.glb edited field models: CLOUD … (party BCX), <MAP>-<NN> (see fieldmodel/mod.py)
* mod/models/battle/<NAME>/   a glTF of battle model <NAME> (geometry, textures; battlemodel.py)
* mod/models/frog/            a glTF of the party's frog, the Frog status's model inside BATTLE.X (partyfrog.py)
* mod/backgrounds/<MAP>/      small field background edits: logos, signs, lettering (background.py)

Variants (for testing; never for release):

* normal       the mod as players would get it
* debug-room   New Game jumps straight to FF7's own debug room (STARTMAP)
* warp:<id>[:<n>]  New Game jumps straight to field <id> (entry point n)
* naming:<n>   New Game opens the naming screen for party member n (0-8)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from . import config, dialog, font, lzss, scenes, text, textfile
from .disc import Change, Disc, Layout
from .field import FieldDat, u16
from . import battle, combat, limits, rawrgb, superbosses, texpatch, textures, menus
from .kernel import SECTION_NAMES, TEXT_BUFFER, Kernel, decoded_texts, encode_text_table, gzip_like, uses_references
from .tim import Tim

PARTY = ["cloud", "barret", "tifa", "aeris", "red_xiii", "yuffie", "cait_sith", "vincent", "cid"]
NAME_SLOT = 12
KERNEL_RECORD = 0x84
KERNEL_NAME = 0x10
OPENING_FIELD = "MD1STIN"
DEBUG_ROOM = 65
_TOKEN = re.compile(r"\{\{|\}\}|\{[^{}]*\}")
_NAME_TOKEN = re.compile("|".join(re.escape(t) for t in font.NAME_TOKENS))
# MENU/NAMEMENU.MNU embeds its own copies of these portrait TIMs, in this
# order (docs/FORMATS.md "Naming screen"); the naming screen draws them.
NAMING_SLOTS = ("CLOUD", "BARRE", "TIFA", "EARITH", "RED", "YUFI", "KETC", "BINS", "CIDO", "CHOCO")
NAMING_FIRST, NAMING_STRIDE, NAMING_TIM = 7804, 2852, 2848


def _clone(src: Path, dst: Path) -> None:
    """Copy a disc image, using an APFS clone (instant, no space) when possible."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True).returncode != 0:
        shutil.copyfile(src, dst)


def _name_bytes(name: str, pad: int) -> bytes:
    raw = text.encode(name)
    if len(raw) > NAME_SLOT:
        raise ValueError(f"name {name!r} is too long (max {NAME_SLOT - 1} bytes)")
    return raw.ljust(NAME_SLOT, bytes([pad]))


def naming_portraits(menu: bytes, tims: dict[str, tuple[bytes, bytes]]) -> bytes:
    """MENU/NAMEMENU.MNU with its embedded portrait copies replaced.

    `tims` maps a menu slot (CLOUD …) to (FF7's MENU/<slot>.TIM, ours). Each
    embedded copy is byte for byte FF7's standalone TIM (same CLUT and VRAM
    position), so ours goes in as it is; a copy that is not FF7's TIM is
    refused rather than overwritten."""
    blob = bytearray(menu)
    for i, slot in enumerate(NAMING_SLOTS):
        if slot not in tims:
            continue
        old, new = tims[slot]
        o = NAMING_FIRST + NAMING_STRIDE * i
        if len(old) < NAMING_TIM or len(new) < NAMING_TIM or bytes(blob[o:o + NAMING_TIM]) != old[:NAMING_TIM]:
            raise ValueError(f"NAMEMENU.MNU: the copy of {slot} at {o:#x} is not MENU/{slot}.TIM")
        blob[o:o + NAMING_TIM] = new[:NAMING_TIM]
    return bytes(blob)


def replace_words(s: str, swaps: dict[str, str]) -> str:
    """Whole-word swaps outside {TOKENS}."""
    if not swaps:
        return s
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(swaps, key=len, reverse=True)) + r")\b")
    out, pos = [], 0
    for m in _TOKEN.finditer(s):
        out.append(pattern.sub(lambda w: swaps[w.group(1)], s[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(pattern.sub(lambda w: swaps[w.group(1)], s[pos:]))
    return "".join(out)


def battle_lines(scenes: list, overrides: dict[int, dict[int, str]],
                 swaps: dict[str, str]) -> dict[int, dict[int, bytes]]:
    """Battle-line rewrites per scene ({scene: {line: FF7 bytes}}): the
    mod/text/battle overrides, each copied to every scene showing the same
    original line unless that scene has its own, then the cast swaps."""
    by_scene = {sc.index: [battle.decode_line(x.raw) for x in battle.lines(sc.raw)] for sc in scenes}
    shared: dict[str, dict[str, int]] = {}      # original line -> {override: scene that set it}
    for scene, lines in sorted(overrides.items()):
        if scene not in by_scene or not by_scene[scene]:
            raise ValueError(f"mod/text/battle/scene{scene:03d}.txt: scene {scene} has no battle lines")
        for i, line in lines.items():
            if i >= len(by_scene[scene]):
                raise ValueError(f"mod/text/battle/scene{scene:03d}.txt ## {i}: "
                                 f"scene has only {len(by_scene[scene])} lines")
            shared.setdefault(by_scene[scene][i], {}).setdefault(line, scene)
    out: dict[int, dict[int, bytes]] = {}
    for scene, lines in by_scene.items():
        for i, original in enumerate(lines):
            line = overrides.get(scene, {}).get(i)
            if line is None and original in shared:
                if len(shared[original]) > 1:
                    raise ValueError(f"battle scenes {sorted(shared[original].values())} rewrite "
                                     f"{original!r} differently; give scene {scene:03d} its own override")
                line = next(iter(shared[original]))
            new = replace_words(original if line is None else line, swaps)
            if new != original:
                try:
                    out.setdefault(scene, {})[i] = battle.encode_line(new)
                except text.EncodeError as e:
                    raise ValueError(f"battle scene {scene:03d} line {i}: {e}") from None
    return out


class Builder:
    def __init__(self, disc: Disc, mod: Path, log=print):
        self.disc = disc
        self.mod = mod
        self.log = log
        self.cast = {}
        if (mod / "cast.toml").exists():
            import tomllib
            self.cast = tomllib.loads((mod / "cast.toml").read_text())
        self.pending_fields: dict[str, FieldDat] = {}
        self._kernel: Kernel | None = None
        self._maps: dict[str, dialog.MapText] | None = None
        self._font: font.Font | None = None
        self.kernel_notes: list[str] = []
        self._limits: limits.Patch | None = None
        self.resized: list[tuple[str, int, dialog.Window, dialog.Window]] = []   # map, dialog id, old, new
        self.resized_cast: list[tuple[str, int, dialog.Window, dialog.Window]] = []   # the same, for FF7's lines

    @property
    def kernel(self) -> Kernel:
        if self._kernel is None:
            self._kernel = Kernel(self.disc.read("INIT/KERNEL.BIN"))
        return self._kernel

    @property
    def limit_patch(self) -> limits.Patch:
        if self._limits is None:
            self._limits = limits.load(self.mod, self.cast)
        return self._limits

    @property
    def maps(self) -> dict[str, dialog.MapText]:
        """dialog.load_maps of the original disc: string tables and where each line is shown."""
        if self._maps is None:
            self._maps = dialog.load_maps(self.disc)
        return self._maps

    @property
    def swaps(self) -> dict[str, str]:
        return self.cast.get("dialog", {}).get("replace", {})

    # -- names ------------------------------------------------------------
    def names(self) -> None:
        party = self.cast.get("party", {})
        start = {int(k): v for k, v in self.cast.get("kernel_names", {}).items()}
        if not party and not start:
            return
        k = self.kernel
        init = bytearray(k.sections[3].raw)
        for slot, key in enumerate(PARTY):
            o = slot * KERNEL_RECORD + KERNEL_NAME
            current = init[o:o + NAME_SLOT]
            # Slot 0 starts as "Ex-SOLDIER" and slot 7 as "Sephiroth" (Kalm
            # flashback); those only change through [kernel_names].
            own_name = current[0] != 0xFF and slot not in (0, 7)
            new = start.get(slot, party.get(key) if own_name else None)
            if new is not None:
                init[o:o + NAME_SLOT] = _name_bytes(new, 0xFF)
        k.replace(3, bytes(init))
        self.kernel_notes.append("new-game names")

        if party:
            menu = self.disc.read("MENU/NAMEMENU.MNU")
            table = menu.find(_name_bytes("Cloud", 0x00)[:6] + b"\x00" * 6 + text.encode("Barret"))
            if table < 0:
                raise ValueError("naming-screen default table not found in NAMEMENU.MNU")
            blob = bytearray(menu)
            for slot, key in enumerate(PARTY):
                if key in party:
                    o = table + NAME_SLOT * slot
                    blob[o:o + NAME_SLOT] = _name_bytes(party[key], 0x00)
            self.disc.replace("MENU/NAMEMENU.MNU", bytes(blob), "naming-screen defaults")

    # -- dialog -----------------------------------------------------------
    def _field(self, name: str) -> FieldDat:
        if name not in self.pending_fields:
            self.pending_fields[name] = FieldDat.from_file(self.disc.read(f"FIELD/{name}.DAT"))
        return self.pending_fields[name]

    def dialog(self) -> None:
        overrides: dict[str, dict[int, str]] = {}
        for path in sorted((self.mod / "text" / "field").glob("[!.]*.txt")):
            overrides[path.stem.upper()] = textfile.load(path)
        swaps = self.cast.get("dialog", {}).get("replace", {})
        overrides = self._propagate(overrides)
        names = set(overrides)
        if swaps:
            names |= {e.path[6:-4] for e in self.disc.iso.entries()
                      if e.path.startswith("FIELD/") and e.path.endswith(".DAT")}
        for name in sorted(names):
            try:
                f = self._field(name)
            except (KeyError, ValueError):
                if name in overrides:
                    raise
                continue
            strings = f.strings()
            new = list(strings)
            rewritten: dict[int, tuple[str, str]] = {}
            cast: dict[int, tuple[str, str]] = {}     # FF7's lines the cast's names may lengthen
            for i, s in enumerate(strings):
                decoded = text.decode(s, stop_at_end=False)
                # cast swaps apply to rewritten lines too: writers may use FF7's
                # names ("Biggs") and the cast sheet decides who that is
                replacement = replace_words(overrides[name][i] if i in overrides.get(name, {}) else decoded, swaps)
                if replacement != decoded:
                    new[i] = text.encode(replacement, terminate=False)
                    if i in overrides.get(name, {}):
                        rewritten[i] = (decoded, replacement)
                    else:
                        cast[i] = (decoded, replacement)
                elif "{" in decoded and i not in overrides.get(name, {}) and _NAME_TOKEN.search(decoded):
                    cast[i] = (decoded, decoded)            # party names print the cast's
            for i in overrides.get(name, {}):
                if i >= len(strings):
                    raise ValueError(f"{name}: no string {i} (map has {len(strings)})")
            if new != strings:
                f = f.with_strings(new)
            fitted = self._fit_windows(name, f, rewritten, self.resized)
            fitted = self._fit_windows(name, fitted, cast, self.resized_cast)
            if new != strings or fitted is not f:
                self.pending_fields[name] = fitted
        if self.resized:
            self.log(f"dialog: {len(self.resized)} windows enlarged for rewritten lines")
            for name, i, old, big in self.resized:
                self.log(f"  {name} ## {i}: {old.w}x{old.h} at {old.x},{old.y} -> {big.w}x{big.h} at {big.x},{big.y}")
        if self.resized_cast:
            self.log(f"dialog: {len(self.resized_cast)} windows enlarged for FF7 lines the cast's names lengthen")

    def _fit_windows(self, name: str, f: FieldDat, rewritten: dict[int, tuple[str, str]],
                     log: list | None = None) -> FieldDat:
        """Enlarge the WINDOW/WSIZW before each MESSAGE/ASK whose line
        ({index: (FF7's text, the text it shows)}) needs more room, where
        dialog.py can tell that window for certain. Same bytes count, so the
        script doesn't move; `fs7 check` warns about the rest."""
        m = self.maps.get(name)
        if m is None:
            return f
        rewritten = {i: v for i, v in rewritten.items() if any(x.window for x in m.sites.get(i, ()))}
        if not rewritten:
            return f
        if self._font is None:
            self._font = font.Font.from_disc(self.disc)
        party = font.party_names(self.mod)
        measured = {i: (font.measure(self._font, old, font.ORIGINAL_NAMES), font.measure(self._font, new, party))
                    for i, (old, new) in rewritten.items()}
        patches = dialog.resized_windows(m, measured)
        if not patches:
            return f
        s = bytearray(f.script)
        for site, big in patches:
            o = big.offset
            if s[o] not in (dialog.WINDOW, dialog.WSIZW) or s[o + 1] != site.window_id:
                raise ValueError(f"{name}: no WINDOW/WSIZW {site.window_id} at script offset {o:#x}")
            s[o + 2:o + 10] = big.pack()
            (self.resized if log is None else log).append((name, site.dialog, site.window, big))
        return FieldDat.parse(f.raw[:0x1C] + bytes(s) + b"".join(f.sections[1:]))

    def _propagate(self, overrides: dict[str, dict[int, str]]) -> dict[str, dict[int, str]]:
        """Copy each override to every map sharing the same original string
        table (see dialog.py). A map's own override wins for that map."""
        if not overrides:
            return overrides
        effective, self.propagated = dialog.propagate(overrides, dialog.groups(self.maps))
        if self.propagated:
            self.log(f"dialog: {self.propagated} overrides copied to maps sharing a string table")
        return effective

    # -- music stings in field scripts -----------------------------------------
    def music_hooks(self, cues: dict[str, bytes] | None = None) -> None:
        """mod/music/hooks.toml: play a sting at a script point, then the map's
        music again (fs7.fieldmusic). Cues come from fs7.soundtrack (T028) unless
        given (stand-ins for tests). Runs after dialog() so both edit one map."""
        path = self.mod / "music" / "hooks.toml"
        if not path.exists():
            return
        from . import fieldmusic
        hooks = fieldmusic.load(path)
        if not hooks:
            return
        if cues is None:
            try:
                from .soundtrack import cues as compile_cues
            except ImportError:
                self.log("music hooks: skipped, fs7.soundtrack.cues is not there yet (T028)")
                return
            cues = compile_cues(self.mod)
        maps = fieldmusic.by_map(hooks)
        for name, group in sorted(maps.items()):
            try:
                f = self._field(name)
            except KeyError:
                raise ValueError(f"mod/music/hooks.toml: no map {name} on this disc") from None
            self.pending_fields[name], _ = fieldmusic.apply(f, group, cues)
        self.log(f"music hooks: {len(hooks)} stings in {len(maps)} maps")

    # -- story script inserts (T328) --------------------------------------------
    def story_inserts(self) -> None:
        """mod/story/inserts.toml: FF7 field code added at a script point (fs7.storyinserts),
        including the Midgar recruitment. After dialog() and music_hooks()."""
        from . import airbud, midgar, storyinserts
        for name in midgar.specimen_fields(self.mod):
            self.pending_fields[name] = midgar.specimen_scripts(self._field(name))
        airbud.apply(self)
        inserts = storyinserts.load(self.mod)
        for name, group in sorted(storyinserts.by_map(inserts).items()):
            try:
                f = self._field(name)
            except KeyError:
                raise ValueError(f"mod/story/inserts.toml: no map {name} on this disc") from None
            lines = self.mod / "story" / "dialogue" / f"{name}.txt"
            if lines.exists():
                extra = textfile.load(lines)
                strings = f.strings()
                first = len(strings)
                if sorted(extra) != list(range(first, first + len(extra))):
                    raise ValueError(f"{lines}: added dialogue must be consecutive from ## {first}")
                strings.extend(text.encode(replace_words(extra[i], self.swaps), terminate=False)
                               for i in sorted(extra))
                f = f.with_strings(strings, append=True)
            self.pending_fields[name] = storyinserts.apply(f, group)
            self.log(f"story inserts: {name}: " + "; ".join(i.what or i.code.hex(" ") for i in group))

    # -- KERNEL text (items, materia, menus) ---------------------------------
    def kernel_text(self) -> None:
        """Cast swaps plus mod/text/kernel/<NN>-*.txt overrides (same `## n` format
        as the dump in work/assets/common/text/kernel/)."""
        overrides: dict[int, dict[int, str]] = {}
        for path in sorted((self.mod / "text" / "kernel").glob("[0-9][0-9]-*.txt")):
            overrides[int(path.name[:2])] = textfile.load(path)
        conflicts = limits.text_conflicts(self.limit_patch, self.mod)
        if conflicts:
            raise ValueError("; ".join(conflicts))
        for sec, items in limits.text_overrides(self.limit_patch).items():
            overrides.setdefault(sec, {}).update(items)      # Snap! names/help from mod/limits
        if not self.swaps and not overrides:
            return
        k = self.kernel
        changed = []
        for sec in range(9, len(k.sections)):
            strings = decoded_texts(k.sections[sec].raw)
            new = list(strings)
            for i, raw in enumerate(strings):
                decoded = text.decode(raw, stop_at_end=False)
                replacement = replace_words(overrides.get(sec, {}).get(i, decoded), self.swaps)
                if replacement != decoded:
                    new[i] = text.encode(replacement, terminate=False)
            for i in overrides.get(sec, {}):
                if i >= len(strings):
                    raise ValueError(f"kernel section {sec}: no string {i} (has {len(strings)})")
            if new != strings:
                k.replace(sec, encode_text_table(new, references=uses_references(k.sections[sec].raw)))
                changed.append(SECTION_NAMES.get(sec, str(sec)))
        total = sum(len(k.sections[i].raw) for i in range(9, len(k.sections)))
        if total > TEXT_BUFFER:
            raise ValueError(f"KERNEL text sections 9-26 are {total} bytes; the game's buffer holds "
                             f"{TEXT_BUFFER} ({total - TEXT_BUFFER} over): shorten item/materia/help text")
        if changed:
            self.kernel_notes.append("text: " + ", ".join(changed))

    # -- world map text -----------------------------------------------------
    def world_text(self) -> None:
        """mod/text/world/messages.txt overrides and the cast swaps (fs7.worldtext)."""
        from . import worldtext
        changed = worldtext.apply(self.disc, self.mod, self.swaps, self.log)
        if changed:
            self.log(f"world map text: messages {' '.join(map(str, changed))}")

    # -- fixed menu/overlay text --------------------------------------------
    def fixed_menu_text(self) -> None:
        path = self.mod / "text" / "menus.toml"
        if path.exists():
            menus.apply(self.disc, menus.load(path))

    # -- limit breaks -------------------------------------------------------
    def limit_breaks(self) -> None:
        """mod/limits/*.toml: records in LIMTMENU.MNU's limit table, slots and
        learning in KERNEL section 2, new-game state in section 3 (names and
        help go through kernel_text)."""
        patch = self.limit_patch
        if not patch:
            return
        k = self.kernel
        base = limits.Base.from_disc(self.disc, k)
        problems, warnings = limits.validate(patch, base, self.mod)
        if problems:
            raise ValueError("mod/limits: " + "; ".join(problems))
        for w in warnings:
            self.log(f"warning: {w}")
        if patch.limits:
            blob = self.disc.read(limits.LIMIT_FILE)
            self.disc.replace(limits.LIMIT_FILE, limits.apply_table(blob, patch),
                              f"{len(patch.limits)} limit records")
        k.replace(limits.GROWTH, limits.apply_growth(k.sections[limits.GROWTH].raw, patch))
        k.replace(limits.INIT, limits.apply_init(k.sections[limits.INIT].raw, patch))
        if patch.characters:
            self.kernel_notes.append("limits: " + ", ".join(sorted(patch.characters)))

    # -- battle names ---------------------------------------------------------
    def battle(self) -> None:
        """Battle scenes: cast-sheet name swaps, then mod/battle/*.toml overrides
        (enemy and attack stats/names), then battle lines (mod/text/battle plus
        cast swaps); KERNEL player attacks from [spell.N], items from [item.N]."""
        swaps = dict(self.swaps)
        swaps.update(self.cast.get("battle", {}).get("replace", {}))
        overrides = combat.load_overrides(self.mod)
        line_overrides = battle.load_line_overrides(self.mod)
        entrances = battle.load_entrances(self.mod)
        if overrides["spell"]:
            k = self.kernel
            k.replace(combat.KERNEL_ATTACKS, combat.apply_spells(k.sections[combat.KERNEL_ATTACKS].raw,
                                                                 overrides["spell"]))
            self.kernel_notes.append(f"{len(overrides['spell'])} spell stats")
        if overrides["item"]:
            k = self.kernel
            k.replace(combat.KERNEL_ITEMS, combat.apply_items(k.sections[combat.KERNEL_ITEMS].raw, overrides["item"]))
            self.kernel_notes.append(f"{len(overrides['item'])} item records")
            if any(combat.NEW_GAME in f for f in overrides["item"].values()):
                k.replace(combat.KERNEL_INIT, combat.apply_new_game(k.sections[combat.KERNEL_INIT].raw, overrides["item"]))
        if not swaps and not overrides["enemy"] and not overrides["attack"] and not line_overrides and not entrances:
            return
        blob = self.disc.read("BATTLE/SCENE.BIN")
        index = combat.Battles(blob)
        problems = combat.validate(overrides, index)
        if problems:
            raise ValueError("mod/battle: " + "; ".join(problems))
        raws = {sc.index: bytearray(sc.raw) for sc in index.scenes}
        for sc in index.scenes:
            raw = raws[sc.index]
            slots = [battle.ENEMY_NAMES + battle.ENEMY_RECORD * i for i, eid in enumerate(sc.enemy_ids())
                     if eid != 0xFFFF]
            slots += [battle.ATTACK_NAMES + battle.NAME * i for i in range(32)
                      if raw[battle.ATTACK_IDS + 2 * i:battle.ATTACK_IDS + 2 * i + 2] != b"\xff\xff"]
            for o in slots:
                name = bytes(raw[o:o + battle.NAME]).split(b"\xff", 1)[0]
                decoded = text.decode(name, stop_at_end=False)
                new = replace_words(decoded, swaps)
                if new != decoded:
                    battle.set_name(raw, o, text.encode(new))
        for eid, fields in overrides["enemy"].items():
            for ref in index.enemies[eid]:
                combat.apply_enemy(raws[ref.scene], ref, fields)
        for aid, fields in overrides["attack"].items():
            for ref in index.attacks[aid]:
                combat.apply_attack(raws[ref.scene], ref,
                                    combat.attack_fields_for(fields, index.scenes[ref.scene].enemy_ids()))
        said = battle_lines(index.scenes, line_overrides, swaps)
        if said:
            from .font import Font, party_names
            for w in battle.too_wide(said, Font.from_disc(self.disc), party_names(self.mod)):
                self.log(f"warning: {w}")
        for scene, new in said.items():
            try:
                raws[scene][:] = battle.with_lines(bytes(raws[scene]), new)
            except battle.AIFull as e:
                raise ValueError(f"battle scene {scene:03d}: {e}; shorten its lines") from None
        ai = superbosses.patch_scenes(raws, self.mod)       # Mulligan / Final Notice AI (T125)
        if entrances:
            from .font import Font
            font = Font.from_disc(self.disc)
            by_scene: dict[int, dict[int, bytes]] = {}
            for fid, line in entrances.items():
                if fid // 4 not in raws or battle.line_width(font, line) > battle.MESSAGE_WIDTH:
                    raise ValueError(f"entrances.toml: missing formation or overwide caption for {fid}: {line}")
                by_scene.setdefault(fid // 4, {})[fid % 4] = battle.encode_line(line)
            for scene, captions in by_scene.items():
                raws[scene][:] = battle.with_entrances(bytes(raws[scene]), captions)
        blocks = battle.split(blob)
        changed = 0
        for sc in index.scenes:
            if bytes(raws[sc.index]) != sc.raw:
                blocks[sc.block][sc.slot] = gzip_like(bytes(raws[sc.index]), blocks[sc.block][sc.slot])
                changed += 1
        if changed:
            note = f"battle: {changed} scenes"
            if overrides["enemy"] or overrides["attack"]:
                note += f" ({len(overrides['enemy'])} enemy, {len(overrides['attack'])} attack overrides)"
            if said:
                note += f", {sum(map(len, said.values()))} lines"
            if ai:
                note += ", " + ", ".join(ai)
            for i, members in enumerate(blocks):
                if 64 + sum((len(m) + 3) & ~3 for m in members if m) > battle.BLOCK:
                    blocks[i] = [battle.compact_member(m) if m else None for m in members]
            try:
                packed = battle.pack(blocks)
            except battle.BlockFull as e:
                if not entrances:
                    scenes = " ".join(f"{sc.index:03d}" for sc in index.scenes if sc.block == e.block)
                    raise ValueError(f"{e} (scenes {scenes}); shorten what changed there") from None
                groups = battle.regroup(blocks)
                packed = battle.pack(groups)
                # The engine reads one block at a time using this 64-byte table.
                section = bytearray(self.kernel.sections[2].raw)
                directory = slice(0xF1C, 0xF5C)
                if section[directory] != battle.block_starts(blocks):
                    raise ValueError("KERNEL scene directory disagrees with the source SCENE.BIN")
                section[directory] = battle.block_starts(groups)
                self.kernel.replace(2, bytes(section))
                self.kernel_notes.append("battle scene directory")
            if entrances:
                note += f", {len(entrances)} formation entrances"
            self.disc.replace("BATTLE/SCENE.BIN", packed, note)

    # -- graphics ---------------------------------------------------------
    def title(self) -> None:
        """Legacy battle logo plus the actual pre-menu opening title/credits."""
        folder = self.mod / "graphics" / "opening"
        if folder.exists():
            from . import opening
            self.disc.replace("STARTUP/SCEAP.LZS", opening.presenter(folder / "presenter.png"),
                              "Pendant Publishing presents, with AI attribution")
            path = "MOVIE/OPENING.BIN"
            self.disc.replace(path, opening.patch(self.disc.read(path), folder),
                              "opening title, parody publisher and Claude/ChatGPT credits")
            self.disc.replace("FIELD/ENDING.X", opening.patch_script(self.disc.read("FIELD/ENDING.X")),
                              "opening credits: original FFVII developers and Seinfeld cast")
        png = self.mod / "graphics" / "title.png"
        if not png.exists():
            return
        from PIL import Image
        original = self.disc.read("BATTLE/TITLE.BIN")
        raw = rawrgb.encode(Image.open(png), size=(320, 224))
        self.disc.replace("BATTLE/TITLE.BIN", gzip_like(raw, original), "title logo")

    def summons(self) -> None:
        """mod/summons/*.toml: summon attack records (KERNEL) and MAGIC/ files."""
        from . import summons
        self.kernel_notes += summons.build(self.disc, self.kernel, self.mod, self.log)

    def textures(self) -> None:
        """mod/graphics/tim/<PATH>/<unpacked name>.png replaces that embedded TIM;
        mod/graphics/patches/*.toml then writes small rectangles of texels (texpatch.py)."""
        reps, problems = textures.find(self.mod)
        if problems:
            raise ValueError("mod/graphics/tim: " + "; ".join(problems))
        patches, problems = texpatch.load(self.mod)
        if problems:
            raise ValueError("mod/graphics/patches: " + "; ".join(problems))
        by_file: dict[str, list] = {}
        for r in reps:
            by_file.setdefault(r.path, []).append(r)
        patched = texpatch.by_file(patches)
        read = texpatch.reader(self.disc)
        from . import supernova
        effects = supernova.replacements(self.mod)
        for path in sorted(set(by_file) | set(patched) | set(effects)):
            try:
                data = self.disc.read(path)
            except KeyError:
                continue   # not on this disc (e.g. SNOVA/ is disc 3 only)
            c = textures.Container(path, data)
            items = by_file.get(path, [])
            for r in items:
                textures.apply(c, r)
            texpatch.apply(c, patched.get(path, []), read)
            if path in effects:
                supernova.apply(c, effects[path])
            packed = c.pack()
            if packed != data:
                what = [f"{len(items)} texture(s)"] if items else []
                what += [f"patch {p.name}" for p in patched.get(path, [])]
                if path in effects:
                    what.append("Super Nova effect")
                self.disc.replace(path, packed, ", ".join(what))

    def highway_models(self) -> None:
        """The playable getaway has its own models and face atlas in MINI/."""
        from . import highway
        for path, data in highway.patch(self.disc, self.mod).items():
            self.disc.replace(path, data, "mobility scooter and overloaded golf cart")

    def world_models(self) -> None:
        """The world map's party models (WORLD/WM0-3.BSZ): the mod's field models of the cast on
        FF7's (worldmodel.py, T606), so the map is walked by Jerry, Elaine or Frank, not Cloud."""
        from . import worldmodel
        self.log("world map: the cast's models")
        for path, data in worldmodel.patch(self.disc, self.mod, log=self.log).items():
            self.disc.replace(path, data, "the cast on the world map")

    def racing_models(self) -> None:
        """Chocobo racing birds (MINI/CHOCOBO.DAT streams 4 and 5, slots 0-5; T568)."""
        from . import racing
        for path, data in racing.patch(self.disc, self.mod, log=self.log).items():
            self.disc.replace(path, data, "racing chickens")

    def field_models(self) -> None:
        """mod/models/field/<NAME>.glb|.gltf replaces that field model (fieldmodel/mod.py);
        mod/models/field/faces/ the eyes and mouths the engine draws on them (fieldmodel/faces.py)."""
        from .fieldmodel import faces as fieldfaces
        from .fieldmodel import mod as fieldmod
        from .fieldmodel.importer import Result
        srcs, problems = fieldmod.sources(self.mod)
        if problems:
            raise ValueError("; ".join(problems))
        result = Result({}, [])
        if srcs:
            pending = {f"FIELD/{name}.DAT": field.raw for name, field in self.pending_fields.items()}
            # fit=True: every map into the field-model RAM budget, or the build fails (T345)
            result = fieldmod.apply(self.disc, srcs, overrides=pending, fit=True, mod=self.mod)
            # Face bindings share DAT files with dialog, music and movie edits.
            # Compose them into the pending field, so flush cannot restore an
            # older face table over the importer output.
            for path in list(result.files):
                if path.startswith("FIELD/") and path.endswith(".DAT"):
                    self.pending_fields[path[6:-4]] = FieldDat.parse(result.files.pop(path))
        if "FIELD/BALLET.BCX" in result.files:
            from .cine import planetarium
            party = "FIELD/BALLET.BCX"
            room = "FIELD/BUGIN1C.BSX"
            stock_room = lzss.decompress(self.disc.read(room))
            self.pending_fields["BUGIN1C"] = planetarium.fit(
                self._field("BUGIN1C"), lzss.decompress(self.disc.read(party)), stock_room,
                result.files[party], result.files.get(room, stock_room))
        fieldfaces.apply(self.disc, self.mod, result.files, self.log)
        if "FIELD/MTCRL_3.BSX" in result.files:
            from .cine.field_models import biskdead_grip, biskdead_reaction, cliff_budget
            path = "FIELD/MTCRL_3.BSX"
            # Import results are raw; the fitting helper takes on-disc files.
            original = self.disc.read(path)
            reaction = biskdead_reaction(original, lzss.compress(result.files[path]))
            fitted = biskdead_grip(original, reaction)
            result.files[path] = lzss.decompress(fitted)
            if fitted != reaction:
                heap = cliff_budget(self.disc, result.files, self.pending_fields.get("MTCRL_3"))
                if heap.margin < 0:
                    raise ValueError(f"MTCRL_3 cliff grip exceeds the model heap by {-heap.margin} bytes")
            self.log("MTCRL_3: fit the cliff actors to the BISKDEAD camera")
        if result.files or result.reports:
            fieldmod.write(self.disc, result, self.log)

    def backgrounds(self) -> None:
        """mod/backgrounds/<MAP>/edits.toml: small edits fitted into that map's
        background tiles and palettes (FIELD/<MAP>.MIM only)."""
        from . import background
        problems = background.apply_mod(self.disc, self.mod, self.log)
        from .cine import backdrops
        problems += backdrops.apply_mod(self.disc, self.mod, self.log)
        if problems:
            raise ValueError("; ".join(problems))

    def battle_models(self) -> None:
        """mod/models/battle/<NAME>/*.gltf|.glb replaces that battle model's
        meshes and texture (after textures(), so both can apply to a file)."""
        from . import battlemodel
        problems = battlemodel.apply_mod(self.disc, self.mod, self.log)
        if problems:
            raise ValueError("; ".join(problems))

        from . import chickendrop, forestbattle
        chickendrop.install(self.disc, self.mod, self.log)
        forestbattle.apply(self.disc, self.mod, self.log)

    def snaps(self) -> None:
        """mod/limits [snap."<slot>"]: what each Snap! looks like (snaps.py): the attacker's clips in its effect
        file, the party model's script and close-up clip, the effect file's sheets. After the battle models: it
        edits their files."""
        from . import snaps
        for note in snaps.apply(self.disc, self.mod, self.cast, self.limit_patch, log=self.log):
            self.log(f"snap: {note}")

    def party_frog(self) -> None:
        """mod/models/frog/*.glb replaces the model a party member becomes under the Frog status
        (Potato): a container inside BATTLE.X, written back where FF7's was (partyfrog.py)."""
        from . import partyfrog
        problems = partyfrog.apply_mod(self.disc, self.mod, self.log)
        if problems:
            raise ValueError("; ".join(problems))

    def condition_tints(self) -> None:
        """The colour the battle engine lays over a fighter with a condition: Petrify (Spray Tan)
        orange instead of FF7's grey (spraytan.py: one table in BATTLE.X, docs/FORMATS.md)."""
        from . import spraytan
        problems = spraytan.apply_mod(self.disc, self.log)
        if problems:
            raise ValueError("; ".join(problems))

    def battle_code(self) -> None:
        """George's Do the Opposite (T386): BATTLE.X hooks that flip an Opposite member's battle-menu input and
        multiply his damage, and his pink tint (battlecode.py). After party_frog: the routines live in the zero
        tail of the frog's container."""
        from . import battlecode
        problems = battlecode.apply(self.disc, self.log)
        if problems:
            raise ValueError("; ".join(problems))

    def near_field_room(self) -> None:
        """First (T488): move the shared MOVIE/ head files FF7 finds through file tables to the end of the disc,
        so the field files the mod moves sit beside the party models instead of ~190,000 sectors away
        (fs7.disc.NEAR_FIELD_MOVES)."""
        moved = self.disc.make_room_near_field()
        if moved:
            self.log(f"near FIELD/: {len(moved)} MOVIE/ files ({sum(-(-c.new_size // 2048) for c in moved):,} "
                     f"sectors) moved to the end of the disc; moved field files go to LBA 126,964-135,640")

    def cd_stream(self) -> None:
        """Streamed CD reads (T488, cdstream.py): the executable's CD driver reads each LZSS file in one go
        through a ring instead of 9-sector chunks with a drive pause each; byte-identical decoding."""
        from . import cdstream
        cdstream.install(self.disc, self.log)

    def portraits(self) -> None:
        """mod/graphics/menu/<SLOT>.png -> MENU/<SLOT>.TIM, and the same TIM
        into the naming screen's own copy in NAMEMENU.MNU (T051)."""
        from PIL import Image
        done: dict[str, tuple[bytes, bytes]] = {}
        for png in sorted((self.mod / "graphics" / "menu").glob("*.png")):
            slot = png.stem.upper()
            target = f"MENU/{slot}.TIM"
            old = self.disc.read(target)
            new = Tim.parse(old).import_image(Image.open(png))
            self.disc.replace(target, new, f"portrait {png.name}")
            done[slot] = (old, new)
        named = [s for s in NAMING_SLOTS if s in done]
        if named:
            menu = self.disc.read("MENU/NAMEMENU.MNU")
            self.disc.replace("MENU/NAMEMENU.MNU", naming_portraits(menu, done),
                              "naming-screen portraits " + " ".join(named))

    def movies(self) -> None:
        """mod/movies/<NAME>.toml re-encodes that movie in place (docs/FMV.md)."""
        from . import movie as mv
        specs, problems = mv.load_specs(self.mod)
        if problems:
            raise ValueError("mod/movies: " + "; ".join(problems))
        cache = config.WORK / "cache" / "movies"
        # FS7_MISSING_MOVIES=keep (fs7 build --keep-missing-movies, T634): a movie whose re-made picture or
        # sound isn't here (a fresh clone: the renders live under $FS7_WORK, made by fs7 cine) keeps FF7's
        # own, with its field timing; by default a missing render stops the build
        keep_missing = os.environ.get("FS7_MISSING_MOVIES") == "keep"
        for spec in specs:
            missing = mv.spec_files_missing(spec) if keep_missing else []
            if missing:
                self.log(f"{spec.name}: FF7's own movie stays (not here: {', '.join(map(str, missing))})")
                continue
            self.movie_waits(spec.toml)
            if spec.name == "WH2E2" and spec.video is not None:
                # Field maps are shared across discs, including those without
                # the movie file. Keep their visibility scripts consistent.
                from .cine.field_overlay import white2_vision
                self.pending_fields["WHITE2"] = white2_vision(self._field("WHITE2"))
                self.log("WHITE2: hide live actors during the WH2E2 vision")
            if spec.name == "SOUTHMK" and spec.video is not None:
                from .cine.field_overlay import southmk_scene
                self.pending_fields["SOUTHMK2"] = southmk_scene(self._field("SOUTHMK2"))
                self.log("SOUTHMK2: align Jerry's hanging hand and preserve the movie entry")
            path = mv.find_path(self.disc, spec.name)
            if path is None:
                continue   # not on this disc
            e = self.disc.iso.find(path)
            m = mv.Movie.parse(path.rsplit("/", 1)[-1], self.disc.image.raw(e.lba, e.sectors))
            raw, stats = mv.apply_spec(m, spec, cache, self.log)
            self.disc.image.write_sectors(e.lba, raw)
            what = []
            if spec.video is not None:
                what.append(f"video q{stats.get('qscale_median')}-{stats.get('qscale_max')}")
            if spec.audio != "keep":
                what.append(f"audio {spec.audio if isinstance(spec.audio, str) else spec.audio.name}")
            if spec.cues:
                what.append("cues " + ", ".join(c.describe() for c in spec.cues))
            if spec.subtitles is not None:
                what.append(f"subtitles ({len(spec.subtitles.lines)} lines)")
            note = ", ".join(what) + (" (cached)" if stats.get("cached") else "")
            self.disc.changes.append(Change(path, e.size, e.size, note))

    def movie_waits(self, toml: Path) -> None:
        """[[wait]] in a movie spec: move or add the frame waits of the maps
        that play it (fs7.fieldmovie). Field maps are the same on every disc,
        so every disc gets them."""
        from . import fieldmovie
        edits, problems = fieldmovie.spec_waits(toml)
        if problems:
            raise ValueError("; ".join(problems))
        by_map: dict[str, list] = {}
        for e in edits:
            by_map.setdefault(e.map, []).append(e)
        for name, group in sorted(by_map.items()):
            self.pending_fields[name] = fieldmovie.apply_waits(self._field(name), group)
            self.log(f"movie waits: {name}: " + ", ".join(e.describe() for e in group))

    # -- test variants ----------------------------------------------------
    def jump_from_opening(self, entry: scenes.Entry) -> None:
        """Make the opening map's director script 0 `RET; MAPJUMP; RET`.

        Script 0 is the init part up to the first RET, then the main part the
        engine runs every frame. A MAPJUMP in the init part is ignored (New
        Game then sits on a black screen), so the init part is just the RET
        and the jump goes in the main part (verified in the emulator, T002)."""
        self._opening_main(scenes.mapjump(entry), "a MAPJUMP")

    def _opening_main(self, op: bytes, what: str) -> None:
        """The opening's director script 0 becomes `RET; <op>; RET`."""
        f = self._field(OPENING_FIELD)
        s = bytearray(f.script)
        table = 32 + 8 * s[2] + 4 * u16(s, 6)
        init = u16(s, table)
        code = b"\x00" + op + b"\x00"
        if u16(s, table + 2) - init < len(code):
            raise ValueError(f"opening init script too short for {what}")
        s[init:init + len(code)] = code
        f2 = FieldDat.parse(f.raw[:0x1C] + bytes(s) + b"".join(f.sections[1:]))
        self.pending_fields[OPENING_FIELD] = f2

    def naming_from_opening(self, who: int) -> None:
        """New Game opens the naming screen for party member `who` (0 Cloud …
        8 Cid, 100 a chocobo): `MENU 0,6,who` (opcode 0x49, as MD1_1 names
        Cloud) in the opening's main script. It runs every frame, so the
        screen comes back after each name; it is for looking at the screen."""
        self._opening_main(bytes([0x49, 0x00, 0x06, who]), "a MENU")

    def variant(self, spec: str) -> None:
        if spec in ("", "normal"):
            return
        table = scenes.field_table(self.disc.iso)
        entries = scenes.harvest_entries(self.disc.iso, table)
        if spec.startswith("naming:"):
            who = int(spec.split(":")[1])
            if not (0 <= who <= 8 or who == 100):
                raise ValueError(f"naming:{who}: party member 0-8, or 100 for a chocobo")
            self.log(f"variant {spec}: New Game -> the naming screen for {who}")
            self.naming_from_opening(who)
            return
        if spec == "debug-room":
            fid, n = DEBUG_ROOM, 0
        elif spec.startswith("warp:"):
            parts = spec.split(":")
            fid = int(parts[1])
            n = int(parts[2]) if len(parts) > 2 else 0
        else:
            raise ValueError(f"unknown variant {spec!r}")
        options = entries.get(fid)
        if not options:
            raise ValueError(f"field {fid} has no known entry point")
        entry = options[n]
        self.log(f"variant {spec}: New Game -> {entry.field} ({fid}) at {entry.x},{entry.y} tri {entry.triangle}")
        self.jump_from_opening(entry)

    # -- music (docs/MUSIC.md) --------------------------------------------
    def music(self, tail: bytes | None = None) -> None:
        """The Seinfeld samples, cues and re-voiced tracks (fs7.soundtrack). The title
        and the NEW GAME menu keep FF7's own music and code (T317: the show's theme
        plays once, in the opening movie)."""
        if not (self.mod / "music").exists():
            return
        from . import soundtrack
        soundtrack.apply(self, self.log, tail)

    # -- write ------------------------------------------------------------
    def flush(self) -> None:
        if self._kernel is not None and any(sec.changed for sec in self._kernel.sections):
            self.disc.replace("INIT/KERNEL.BIN", self._kernel.build(), "; ".join(self.kernel_notes))
        for name, f in sorted(self.pending_fields.items()):
            path = f"FIELD/{name}.DAT"
            original = self.disc.read(path)
            if f.raw == lzss.decompress(original):
                continue
            packed = lzss.compress(f.raw)
            self.disc.replace(path, packed, "dialog/script")
        self.pending_fields.clear()


def apply_variant(source: Path, target: Path, spec: str, log=print) -> Path:
    """Clone an already-built image and apply only a test variant (fast)."""
    _clone(source, target)
    disc = Disc.open(target, writable=True)
    try:
        b = Builder(disc, config.MOD, log)
        b.variant(spec)
        b.flush()
        disc.finish()
    finally:
        disc.close()
    config.write_cue(target)
    return target


def build_demo(source: Path, out: Path | None = None, mod: Path | None = None, log=print) -> Path:
    """The Demo: Reactor disc (T310): a clone of a built regular disc 1 with
    mod/demo/demo.toml's field edits on top (fs7.demo). This is the only place
    they are applied: the regular build (`build`, `build_all`) never imports
    fs7.demo, so its discs carry none of them (tests/test_demo.py)."""
    from . import demo
    source = Path(source).with_suffix(".bin")
    if not source.exists():
        raise FileNotFoundError(f"{source} missing: build disc 1 first (make build1)")
    out = Path(out) if out else demo.demo_image(source)
    _clone(source, out)
    disc = Disc.open(out, writable=True)
    try:
        b = Builder(disc, mod or config.MOD, log)
        notes = demo.apply(b, demo.load(demo.path(b.mod)))
        b.flush()
        disc.finish()
        changes = disc.changes
    finally:
        disc.close()
    config.write_cue(out)
    meta = source.with_suffix(".json")
    manifest = json.loads(meta.read_text()) if meta.exists() else {}
    manifest.update({"variant": "demo", "demo_of": source.name, "demo": notes,
                     "demo_changes": [asdict(c) | {"headroom": c.headroom} for c in changes],
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")})
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    log(f"demo disc: {len(changes)} files changed over {source.name} -> {out}")
    return out


def image_name(disc_no: int, variant: str = "normal") -> str:
    suffix = "" if variant in ("", "normal") else "-" + variant.replace(":", "-")
    return f"final-seinfeld-7-disc{disc_no}{suffix}.bin"


def build(disc_no: int, out: Path | None = None, variant: str = "normal",
          mod: Path | None = None, log=print, layout: Layout | None = None) -> Path:
    """Build one disc. `layout` is shared by the discs of one build
    (`build_all`); a disc built on its own gets its own, which places moved
    files as the same build of another disc would as long as both move the
    same files in the same order (the mod treats every disc alike)."""
    base = config.base_bin(disc_no)
    if not base.exists():
        raise FileNotFoundError(f"{base} missing: run `make discs` first")
    if out is None:
        from .tasks import channel
        out = config.OUT / channel() / image_name(disc_no, variant)
    t0 = time.time()
    _clone(base, out)
    disc = Disc.open(out, writable=True, layout=layout)
    try:
        b = Builder(disc, mod or config.MOD, log)
        b.near_field_room()
        b.names()
        b.kernel_text()
        b.fixed_menu_text()
        b.limit_breaks()
        b.battle()
        b.dialog()
        b.world_text()
        b.music()
        b.music_hooks()
        b.story_inserts()
        b.portraits()
        b.textures()
        from . import bitprops
        bitprops.install(disc, b.mod)
        b.highway_models()
        b.world_models()
        b.racing_models()
        b.field_models()
        b.backgrounds()
        b.summons()
        b.battle_models()
        b.snaps()
        from . import soundtrack, spellgags
        spellgags.apply(disc, b.mod, log)
        # Snaps and spell effects add instrument headers after the score is built.
        choir = disc.read("SOUND/INSTR2.DAT")
        final_bank = soundtrack.final_battle_bank(disc.read("SOUND/INSTR.DAT"), choir)
        if final_bank != choir:
            disc.replace("SOUND/INSTR2.DAT", final_bank, "keep resident sounds during Safer's choir")
        from . import supernova
        supernova.frame_bosses(disc, b.mod)
        b.party_frog()
        b.condition_tints()
        b.battle_code()
        b.title()
        b.movies()
        b.cd_stream()                 # after title(): it rewrites ENDING.X, whose decoder calls cdstream moves
        b.variant(variant)
        b.flush()
        disc.finish()
        changes = disc.changes
    finally:
        disc.close()
    config.write_cue(out)
    manifest = {
        "disc": disc_no,
        "variant": variant,
        "base_sha1": config.discs()[disc_no]["sha1"],
        "commit": subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "changes": [asdict(c) | {"headroom": c.headroom} for c in changes],
    }
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    moved = [c for c in changes if c.moved_to is not None]
    tight = [c for c in changes if 0 <= c.headroom < 64 and c.new_size != c.old_size]
    log(f"disc {disc_no}: {len(changes)} files changed in {time.time() - t0:.1f}s -> {out}")
    for c in moved:
        log(f"  moved: {c.path} ({c.old_size} -> {c.new_size} bytes) to LBA {c.moved_to}")
    note = party_models_moved(changes)
    if note:
        log(f"  load time: {note}")
    for note in battle_files_moved(changes):
        log(f"  battle load time: {note}")
    for c in tight:
        log(f"  tight: {c.path} has {c.headroom} bytes left")
    return out


def party_models_moved(changes) -> str | None:
    """What a build's party-model move costs, or None if they kept FF7's place (T185). Since T488 they move
    beside FIELD/ (fs7.disc.NEAR_ZONES) when there is room: a map load then seeks as FF7's does."""
    from .disc import MOVED_LBA, TOGETHER
    group = set(TOGETHER[0])
    moved = [c for c in changes if c.path in group and c.moved_to is not None]
    if not moved:
        return None
    over = [f"{c.path[6:]} {c.new_size:,} > {_sectors(c.old_size):,}" for c in changes
            if c.path in group and c.new_size > _sectors(c.old_size)]
    if all(c.moved_to < MOVED_LBA for c in moved):
        return (f"the party models and FIELD.TDB moved beside FIELD/ (LBA {min(c.moved_to for c in moved):,}): a map "
                "load seeks as FF7's does. Over FF7's sectors: " + (", ".join(over) or "none"))
    return ("the party models and FIELD.TDB moved to the end of the disc, so every map load seeks there: "
            "about 22 frames (0.37 s) slower than FF7's (docs/MODELS.md \"Disc\"). Over FF7's sectors: "
            + (", ".join(over) or "none (moved with another file)"))


# Read at the start of every battle, whatever the formation (T482: the battle camera files).
EVERY_BATTLE = ("STAGE1/CAMDAT0.LZS", "STAGE1/CAMDAT1.LZS", "STAGE1/CAMDAT2.LZS",
                "BATTLE/BATTLE.X", "BATTLE/BATINI.X", "BATTLE/SCENE.BIN", "ENEMY6/SEFFECT.LZS")


def battle_files_moved(changes) -> list[str]:
    """What moved battle files cost (T482, docs/FORMATS.md "Battle loads and seeks"). A battle reads
    BATTLE.X, SCENE.BIN, a CAMDAT, the stage, the enemies and each party member's ENEMY6 model back to
    back from LBA ~17,700-31,000; one of them elsewhere is a seek there and one back: to the free gap beside
    MENU/ (`fs7.disc.ZONES`, LBA ~54,300, T488) ~24,000 sectors, to the end of the disc ~285,000."""
    from .disc import MOVED_LBA, ZONES
    out = []
    for c in changes:
        if c.moved_to is None or not (c.path.startswith(("STAGE", "ENEMY")) or c.path in EVERY_BATTLE):
            continue
        size = f"{c.new_size:,} > {_sectors(c.old_size):,} bytes"
        menu = any(lo <= c.moved_to < hi for _, lo, hi in ZONES)
        where = (f"beside MENU/ (LBA {c.moved_to:,})" if menu else f"beside FIELD/ (LBA {c.moved_to:,})"
                 if c.moved_to < MOVED_LBA else "to the end of the disc")
        far = 0 if menu else 1 if c.moved_to < MOVED_LBA else 2
        if c.path in EVERY_BATTLE:
            out.append(f"{c.path} moved {where} ({size}): every battle seeks there and back, about "
                       + ("25 frames (0.4 s)", "45 frames (0.75 s)", "85 frames (1.4 s)")[far] + " more than FF7's")
        else:
            out.append(f"{c.path} moved {where} ({size}): a battle that loads it takes about "
                       + ("20 frames (0.3 s)", "35 frames (0.6 s)", "50 frames (0.8 s)")[far] + " more")
    return out


def _sectors(n: int) -> int:
    return -(-n // 2048) * 2048


@contextmanager
def _opened(images: dict[int, Path]):
    """{disc: built Disc}, {disc: FF7's Disc}, read-only, closed afterwards."""
    opened: list[Disc] = []
    try:
        built = {n: Disc.open(p) for n, p in images.items()}
        opened += built.values()
        base = {n: Disc.open(config.base_bin(n)) for n in images}
        opened += base.values()
        yield built, base
    finally:
        for d in opened:
            d.close()


def check_built(images: dict[int, Path]) -> list[str]:
    """Problems with a set of built discs taken together (T147,
    `fs7.disc.check_discs`): files they share at different sectors, files
    FF7 places per disc moved, resident file tables that differ."""
    from .disc import check_discs
    with _opened(images) as (built, base):
        return check_discs(built, base)


def build_all(discs: list[int] | None = None, variant: str = "normal", out_dir: Path | None = None,
              mod: Path | None = None, log=print, passes: int = 3) -> list[Path]:
    """Build discs (default: all three) with one shared Layout, so a file they
    share sits at the same sector, with the same size, on each: FF7 keeps the
    booted disc's file tables across a disc change (T147). Then check that it
    does. When a later disc needed a shared file bigger than an earlier disc
    had placed it, every disc is built again with that file at its largest
    size (at most `passes` builds); what is still wrong raises DiscsDisagree."""
    from .disc import DiscsDisagree, check_discs, misplaced
    discs = sorted(discs or config.discs())
    if out_dir is None:
        from .tasks import channel
        out_dir = config.OUT / channel()
    sizes: dict[str, int] = {}
    for attempt in range(1, passes + 1):
        layout = Layout(sizes=dict(sizes))
        outs = [build(n, out=out_dir / image_name(n, variant), variant=variant, mod=mod, log=log, layout=layout)
                for n in discs]
        if len(outs) < 2:
            return outs
        images = dict(zip(discs, outs))
        with _opened(images) as (built, base):
            problems = check_discs(built, base)
            grow = {m.path: max(v[1] for v in m.now.values() if v is not None)
                    for m in misplaced({n: d.iso for n, d in built.items()}, {n: d.iso for n, d in base.items()})
                    if m.shared}
        if not problems:
            log(f"discs {', '.join(map(str, discs))}: every file they share sits at the same sector on each")
            break
        if attempt == passes or all(sizes.get(k, 0) >= v for k, v in grow.items()):
            raise DiscsDisagree(f"the built discs disagree (pass {attempt}):\n  " + "\n  ".join(problems))
        sizes |= {k: max(v, sizes.get(k, 0)) for k, v in grow.items()}
        log(f"pass {attempt}: the discs placed {', '.join(sorted(grow))} differently; "
            f"building again with each at its largest size")
    if variant in ("", "normal"):
        m3u = out_dir / "final-seinfeld-7.m3u"
        m3u.write_text("".join(p.with_suffix(".cue").name + "\n" for p in outs))
        log(f"playlist {m3u}")
    return outs

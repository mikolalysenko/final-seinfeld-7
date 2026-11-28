"""`fs7 check`: fast lint of everything agents edit, without building a disc.

* mod/cast.toml: names fit and use only FF7 glyphs
* mod/text/field/*.txt, mod/text/kernel/*.txt: every block encodes, and
  (when the base disc is present) the map/table and string index exist
* mod/battle/*.toml: known fields, values in range, ids that exist
* mod/text/battle/superbosses.toml: the superboss lines encode and fit the message box
* mod/limits/*.toml: characters, slots, records, references, names (limits.py)
* mod/summons/*.toml: summon names, attack fields, effects, TIMs and glTF models they name
* mod/text/menus.toml: fixed table offsets, original labels and slot budgets
* mod/graphics: portrait and title sizes / colours / opacity; mod/graphics/tim names,
  sizes and the TIM they replace; mod/graphics/patches, a dry run on the base disc
* mod/models/field: names, and the glTF import itself (skeleton, limits, textures)
* mod/models/battle: each glTF imports into its battle model (with the base disc)
* mod/backgrounds/<MAP>: edits.toml and its decals; with the base disc, a dry run of the
  import (planes, tiles, palettes, size limits)
* mod/movies/*.toml: keys, files, the movie exists, subtitle lines fit the movie
* mod/movies/storyboard/*.md: one `## shot N` section per shot of the extraction (info.json)
* mod/movies/cine/<NAME>/*.py: each cut's CUT parses and fits its shot; mod/movies/cast/*.cine.json
* art lint (check_art_lint): model polygon budgets, battle models' RAM and VRAM footprint (party
  body slot, the 4,096 bytes copied of a weapon, the load buffer, the texture's VRAM: T159), skeleton
  and animation counts against the original, texture colour/alpha limits per bpp, a boss model replaced in only some of the
  files its fights load, concept-sheet names and sizes, Cameo name widths in FF7's font
* animation template (check_anim_templates, warnings only): each mod glTF's own skeleton and
  animations against FF7's original (fs7.preview.animcheck; `fs7 preview` draws the ghost overlay)
* mod/concept/briefs/: the concept briefs (fs7.briefs): schema, unique ids, board asset ids, T094
  template keys, reference files, dependencies, and the likeness/branding lint (no real-person names,
  no "looks like" or "in the style of <person>"); board coverage gaps are warnings
* tasks/: every task file parses, ids are unique, dependencies exist
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from PIL import Image

from . import config, text, textfile

PORTRAITS = {"CLOUD": "Jerry", "PCLOUD": "Jerry (flashback)", "BARRE": "George", "TIFA": "Elaine",
             "EARITH": "Susan", "RED": "Air Bud", "YUFI": "Kramer", "KETC": "Peterman",
             "BINS": "Uncle Leo", "CIDO": "Frank", "PCEFI": "Newman", "CHOCO": "White rooster"}


def _encodes(s: str, where: str, problems: list[str], limit: int | None = None) -> None:
    try:
        raw = text.encode(s, terminate=False)
    except text.EncodeError as e:
        problems.append(f"{where}: {e}")
        return
    if limit is not None and len(raw) > limit:
        problems.append(f"{where}: {s!r} is {len(raw)} bytes, max {limit}")


def check_cast(mod: Path, problems: list[str]) -> None:
    path = mod / "cast.toml"
    if not path.exists():
        return
    try:
        cast = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        problems.append(f"{path}: {e}")
        return
    for key, name in cast.get("party", {}).items():
        _encodes(name, f"cast.toml [party] {key}", problems, limit=9)
    for slot, name in cast.get("kernel_names", {}).items():
        _encodes(name, f"cast.toml [kernel_names] {slot}", problems, limit=11)
    for table in (cast.get("dialog", {}).get("replace", {}), cast.get("battle", {}).get("replace", {})):
        for old, new in table.items():
            _encodes(new, f"cast.toml replace {old!r}", problems)


def _disc():
    path = config.base_bin(1)
    if not config.readable(path):
        return None
    from .disc import Disc
    return Disc.open(path)


def check_text(mod: Path, problems: list[str], warnings: list[str]) -> None:
    disc = _disc()
    if disc is None:
        warnings.append("base disc 1 not readable (not extracted, or the NAS is not responding): "
                        "skipping map/index checks")
    overridden: dict[str, dict[int, str]] = {}
    try:
        for path in sorted((mod / "text" / "field").glob("[!.]*.txt")):
            try:
                blocks = textfile.load(path)
            except ValueError as e:
                problems.append(f"{path.name}: {e}")
                continue
            overridden[path.stem.upper()] = blocks
            count = None
            if disc is not None:
                from .field import FieldDat
                try:
                    count = len(FieldDat.from_file(disc.read(f"FIELD/{path.stem.upper()}.DAT")).strings())
                except KeyError:
                    problems.append(f"{path.name}: no map FIELD/{path.stem.upper()}.DAT")
            for i, s in blocks.items():
                _encodes(s, f"{path.name} ## {i}", problems)
                if count is not None and i >= count:
                    problems.append(f"{path.name} ## {i}: map has only {count} strings")
            if disc is not None and count is not None:
                fit_warnings(disc, path.stem.upper(), blocks, mod, warnings)
        if disc is not None:
            warnings += cast_fit_warnings(disc, overridden, mod)
        kernel = None
        if disc is not None:
            from .kernel import Kernel
            kernel = Kernel(disc.read("INIT/KERNEL.BIN"))
        for path in sorted((mod / "text" / "kernel").glob("[!.]*.txt")):
            if not path.name[:2].isdigit() or not 9 <= int(path.name[:2]) <= 26:
                problems.append(f"{path.name}: name must start with the KERNEL section number 09-26")
                continue
            blocks = textfile.load(path)
            count = None
            if kernel is not None:
                from .kernel import decoded_texts
                count = len(decoded_texts(kernel.sections[int(path.name[:2])].raw))
            for i, s in blocks.items():
                _encodes(s, f"{path.name} ## {i}", problems)
                if count is not None and i >= count:
                    problems.append(f"{path.name} ## {i}: table has only {count} strings")
        menu_path = mod / "text" / "menus.toml"
        if menu_path.exists():
            try:
                from . import menus
                tables = menus.load(menu_path)
                if disc is not None:
                    menus.check(disc, tables)
            except (ValueError, text.EncodeError) as e:
                problems.append(f"menus.toml: {e}")
    finally:
        if disc is not None:
            disc.close()


_DIALOG_CACHE: dict = {}


def cast_swaps(mod: Path) -> dict[str, str]:
    try:
        return tomllib.loads((mod / "cast.toml").read_text()).get("dialog", {}).get("replace", {})
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def fit_warnings(disc, map_name: str, blocks: dict[int, str], mod: Path, warnings: list[str]) -> None:
    """Warn when a rewritten line is wider, or a page longer, than its window.
    Windows the build enlarges for the line (dialog.resize) don't count."""
    from . import dialog, font
    maps, group_of, fnt = _dialog_cache(disc)
    if map_name not in maps:
        return
    from .build import replace_words
    party = font.party_names(mod)
    original_names = font.ORIGINAL_NAMES
    swaps = cast_swaps(mod)
    for i, new in blocks.items():
        new = replace_words(new, swaps)   # measure what the game will print
        if i >= len(maps[map_name].strings):
            continue
        orig = text.decode(maps[map_name].strings[i], stop_at_end=False)
        pages = font.measure(fnt, new, party)
        max_w, max_lines, why = dialog.limits(maps, group_of[map_name], i, font.measure(fnt, orig, original_names),
                                              new_widths=pages)
        if max_w is None:
            continue   # no window to overflow: not shown in one (map names, menus), or the build enlarges them all
        widest = max([w for p in pages for w in p] + [0])
        lines = max([len(p) for p in pages] + [0])
        if widest > max_w:
            warnings.append(f"{map_name}.txt ## {i}: widest line {widest}px > {max_w}px ({why}); "
                            f"shorten it or split it with {{NEW}}")
        if lines > max_lines:
            warnings.append(f"{map_name}.txt ## {i}: {lines} lines on a page > {max_lines} (original; {why}); "
                            f"a window that shows it won't grow; split it with {{NEW}}")


def _dialog_cache(disc):
    from . import dialog, font
    if "maps" not in _DIALOG_CACHE:
        _DIALOG_CACHE["maps"] = dialog.load_maps(disc)
        _DIALOG_CACHE["groups"] = dialog.groups(_DIALOG_CACHE["maps"])
        _DIALOG_CACHE["font"] = font.Font.from_disc(disc)
    return _DIALOG_CACHE["maps"], _DIALOG_CACHE["groups"], _DIALOG_CACHE["font"]


def cast_overflows(disc, overridden: dict[str, dict[int, str]], mod: Path) -> list[dict]:
    """FF7's own lines (no override reaches them) that the cast makes too wide
    for a window the build can't enlarge: the [dialog.replace] swaps
    (Shinra -> Vandelay) and party names print longer than FF7's. One entry
    per table group and line: {map, index, widest, limit, why, text}."""
    from . import dialog, font
    from .build import replace_words
    maps, group_of, fnt = _dialog_cache(disc)
    swaps = cast_swaps(mod)
    party = font.party_names(mod)
    reached = {(g, i) for name, blocks in overridden.items() for g in group_of.get(name, [name]) for i in blocks}
    out, seen = [], set()
    for name, m in sorted(maps.items()):
        for i in sorted(m.shown):
            key = (group_of[name][0], i)
            if key in seen or (name, i) in reached:
                continue
            seen.add(key)
            orig = text.decode(m.strings[i], stop_at_end=False)
            shown = replace_words(orig, swaps)
            if shown == orig and not any(t in orig for t in font.NAME_TOKENS):
                continue
            old, new = font.measure(fnt, orig, font.ORIGINAL_NAMES), font.measure(fnt, shown, party)
            widest = max([w for p in new for w in p] + [0])
            if widest <= max([w for p in old for w in p] + [0]):
                continue
            max_w, _, why = dialog.limits(maps, group_of[name], i, old, new_widths=new)
            if max_w is not None and widest > max_w:
                out.append({"map": name, "index": i, "widest": widest, "limit": max_w, "why": why, "text": shown})
    return out


def cast_fit_warnings(disc, overridden: dict[str, dict[int, str]], mod: Path) -> list[str]:
    return [f"{o['map']} ## {o['index']} (FF7's line): the cast's names make it {o['widest']}px > {o['limit']}px "
            f"({o['why']}); rewrite it in mod/text/field/{o['map']}.txt"
            for o in cast_overflows(disc, overridden, mod)]


def check_kernel_text(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """The build's KERNEL text step (cast swaps + mod/text/kernel + Snap! names) against the game's text buffer
    (T572: T555 and T557 together put it 6 bytes over, and only the disc build noticed)."""
    disc = _disc()
    if disc is None:
        return
    from .build import Builder
    try:
        Builder(disc, mod, log=lambda *a: None).kernel_text()
    except ValueError as e:
        problems.append(f"mod/text/kernel: {e}")


def check_battle(mod: Path, problems: list[str]) -> None:
    from . import combat
    try:
        overrides = combat.load_overrides(mod)
    except (ValueError, tomllib.TOMLDecodeError) as e:
        problems.append(f"mod/battle: {e}")
        return
    if not any(overrides.values()):
        return
    disc = _disc()
    try:
        index = combat.Battles(disc.read("BATTLE/SCENE.BIN")) if disc is not None else None
    finally:
        if disc is not None:
            disc.close()
    problems += [f"mod/battle: {p}" for p in combat.validate(overrides, index)]


def check_superboss_lines(mod: Path, problems: list[str]) -> None:
    """mod/text/battle/superbosses.toml: known keys, every line present,
    encodable and inside the battle message box (fs7.superbosses, T125)."""
    from . import superbosses
    if not mod.joinpath(*superbosses.LINES_FILE).exists():
        return
    disc = _disc()
    try:
        from .font import Font, party_names
        font = Font.from_disc(disc) if disc is not None else None
        problems += superbosses.problems(mod, font, party_names(mod))
    finally:
        if disc is not None:
            disc.close()


def check_limits(mod: Path, problems: list[str], warnings: list[str]) -> None:
    from . import limits
    try:
        cast = tomllib.loads((mod / "cast.toml").read_text()) if (mod / "cast.toml").exists() else {}
    except tomllib.TOMLDecodeError:
        cast = {}                          # check_cast reports it
    patch = limits.load(mod, cast)
    if not patch and not patch.problems:
        return
    disc = _disc()
    try:
        base = limits.Base.from_disc(disc) if disc is not None else None
    finally:
        if disc is not None:
            disc.close()
    found, warned = limits.validate(patch, base, mod)
    problems += found
    warnings += warned
    from . import snaps
    looks, bad = snaps.load(mod, cast)
    problems += bad
    if looks and not bad:
        disc = _disc()
        try:
            problems += snaps.validate(looks, disc, patch if not found else None)
        finally:
            if disc is not None:
                disc.close()


def check_summons(mod: Path, problems: list[str]) -> None:
    if not (mod / "summons").exists():
        return
    from . import summons
    disc = _disc()
    try:
        problems += [f"mod/{p}" if p.startswith("summons/") else f"mod/summons: {p}"
                     for p in summons.validate(mod, disc)]
    finally:
        if disc is not None:
            disc.close()


def check_art(mod: Path, problems: list[str], warnings: list[str]) -> None:
    folder = mod / "graphics" / "menu"
    for slot in PORTRAITS:
        path = folder / f"{slot}.png"
        if not path.exists():
            warnings.append(f"portrait {slot}.png missing (the original stays)")
            continue
        img = Image.open(path)
        if img.size != (48, 48):
            problems.append(f"{path.name}: size {img.size}, need 48x48")
        rgba = img.convert("RGBA")
        if img.mode != "P" and len(rgba.getcolors(1 << 16) or []) > 256:
            problems.append(f"{path.name}: more than 256 colours (save as indexed PNG)")
        if any(a < 255 for *_, a in rgba.get_flattened_data()):
            problems.append(f"{path.name}: has transparent pixels; portraits must be opaque")
    for path in sorted(folder.glob("*.png")):
        if path.stem not in PORTRAITS:
            problems.append(f"{path.name}: not a known portrait slot ({', '.join(PORTRAITS)})")
    from . import texpatch, textures
    disc = _disc()
    try:
        problems += [f"mod/graphics/tim: {p}" for p in textures.validate(mod, disc)]
        problems += [f"mod/graphics/patches/{p}" for p in texpatch.validate(mod, disc)]
    finally:
        if disc is not None:
            disc.close()
    title = mod / "graphics" / "title.png"
    if title.exists() and Image.open(title).size != (320, 224):
        problems.append(f"title.png: size {Image.open(title).size}, need 320x224")


def check_battle_models(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """mod/models/battle/<NAME>/: one glTF per known model that imports cleanly."""
    from . import battlemodel
    found, layout = battlemodel.mod_models(mod)
    disc = _disc() if found else None
    if disc is None:
        problems += layout
        for name, path in found.items():
            try:
                battlemodel.Gltf(path)
            except (OSError, ValueError) as e:
                problems.append(f"mod/models/battle/{name}: {e}")
        return
    try:
        problems += battlemodel.apply_mod(disc, mod, log=lambda m: warnings.append(m.removeprefix("warning: ")),
                                          dry_run=True)
    finally:
        disc.close()


def check_party_frog(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """mod/models/frog/: one glTF that imports onto FF7's party frog and fits its 17,724 bytes of BATTLE.X."""
    from . import partyfrog
    gltf, layout = partyfrog.mod_gltf(mod)
    problems += layout
    if gltf is None:
        return
    disc = _disc()
    if disc is None:
        return
    try:
        problems += partyfrog.apply_mod(disc, mod, log=lambda m: warnings.append(m.removeprefix("warning: ")),
                                        dry_run=True)
    finally:
        disc.close()


def check_backgrounds(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """mod/backgrounds/<MAP>/edits.toml: keys, decals, and the import itself on base disc 1."""
    from . import background
    folders = background.mod_maps(mod)
    if not folders:
        return
    disc = _disc()
    if disc is None:
        warnings.append("base disc 1 not readable: mod/backgrounds checked without a dry run")
        for f in folders:
            problems += [f"mod/backgrounds/{p}" for p in background.load_edits(f)[1]]
        return
    try:
        for f in folders:
            try:
                disc.entry(f"FIELD/{f.name.upper()}.MIM")
            except KeyError:
                warnings.append(f"mod/backgrounds/{f.name}: no map {f.name.upper()} on disc 1 (not dry-run)")
        problems += background.apply_mod(disc, mod, log=lambda m: m.startswith("  ") and warnings.append(
            "mod/backgrounds: " + m.strip().removeprefix("backgrounds ")), dry_run=True)
    finally:
        disc.close()


def check_movies(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """mod/movies/*.toml: keys, files, and that the movie exists on some disc."""
    from . import movie
    specs, found = movie.load_specs(mod)
    problems.extend(found)
    if not specs:
        return
    known: set[str] = set()
    for n in (1, 2, 3):
        path = config.base_bin(n)
        if config.readable(path, timeout=4.0):
            from .disc import Disc
            d = Disc.open(path)
            known |= {p.rsplit("/", 1)[-1].rsplit(".", 1)[0] for p in movie.movie_paths(d)}
            d.close()
    for spec in specs:
        where = f"mod/movies/{spec.toml.name}"
        if known and spec.name not in known:
            problems.append(f"{where}: no movie {spec.name} on any disc (fs7 movie ls)")
        for p in movie.spec_files_missing(spec):
            # masters on the NAS may be unreachable from this machine
            (warnings if str(p).startswith(str(config.WORK)) else problems).append(f"{where}: missing {p}")
        if spec.subtitles is not None:
            check_subtitles(spec, where, problems)


def check_subtitles(spec, where: str, problems: list[str], work: Path | None = None) -> None:
    """Subtitle lines fit the movie's frames and width (needs its extraction's
    info.json and FF7's font from disc 1; skipped without them)."""
    import json
    from . import subtitles
    info = (work or config.WORK) / "movies" / spec.name / "info.json"
    if not config.readable(info, timeout=4.0):
        return
    meta = json.loads(info.read_text())
    try:
        fnt = subtitles.base_font()
    except subtitles.SubtitleError:
        return
    lettering = subtitles.Lettering(spec.subtitles, fnt, meta["width"], meta["height"], spec.names())
    problems += [f"{where} subtitles: {p}" for p in lettering.check(meta["frames"])]


def check_cine(mod: Path, problems: list[str], warnings: list[str], work: Path | None = None) -> None:
    """mod/movies/cine/<NAME>/<cut>.py (docs/FMV.md "Cine"): every cut's CUT parses and it has a
    build(c); with the extraction reachable, each cut lies inside its shot and cuts overlap only
    by their dissolves; cast recipes (mod/movies/cast/*.cine.json) name a primary head."""
    import ast
    import json
    from .cine import cuts
    root = (work or config.WORK) / "movies"
    reachable = config.readable(root / "index.json", timeout=4.0)
    names = sorted(p.name for p in cuts.root(mod).iterdir() if p.is_dir()) if cuts.root(mod).exists() else []
    for name in names:
        try:
            found = cuts.find(name, mod)
        except cuts.CineError as e:
            problems.append(str(e))
            continue
        for c in found:
            tree = ast.parse(c.path.read_text())
            if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
                problems.append(f"{c.path.relative_to(mod.parent)}: no build(c)")
        info = root / name.upper() / "info.json"
        if reachable and info.exists():
            problems += cuts.check(found, json.loads(info.read_text()).get("shots", []))
        elif found:
            warnings.append(f"mod/movies/cine/{name}: extraction not reachable: cuts not checked against the shots")
    for p in sorted((mod / "movies" / "cast").glob("*.cine.json")):
        if p.name.startswith("."):                 # the NAS's ._name AppleDouble files
            continue
        try:
            r = json.loads(p.read_text())
        except ValueError as e:
            problems.append(f"mod/movies/cast/{p.name}: {e}")
            continue
        if not r.get("body") or not r.get("heads") or "swap" not in r:
            problems.append(f"mod/movies/cast/{p.name}: needs body, heads and swap")
        elif r.get("primary") not in r["heads"]:
            problems.append(f"mod/movies/cast/{p.name}: primary must be one of its heads")
        m = r.get("movie")
        if m is not None and not (isinstance(m, dict) and isinstance(m.get("height", 1.0), (int, float))):
            problems.append(f"mod/movies/cast/{p.name}: \"movie\" is the canonical definition: {{\"height\": metres, \"look\": {{...}}}}")
        for part, ops in ((m or {}).get("look") or {}).items():
            for op in ops:
                if op.get("op", "tone") not in ("tone", "mirror", "cloth") or len(op.get("box", [])) != 4:     # tools/cine/look.py OPS
                    problems.append(f"mod/movies/cast/{p.name}: look {part}: an op is {{\"op\": \"tone\", \"mirror\" or \"cloth\", \"box\": [x0, x1, z0, z1], ...}}")
                elif op.get("op") == "cloth":
                    color = op.get("color", [])
                    threshold = op.get("threshold", [0.27, 0.35])
                    if not (isinstance(color, list) and len(color) == 3 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in color)):
                        problems.append(f"mod/movies/cast/{p.name}: look {part}: cloth needs an RGB color in 0..1")
                    if not (isinstance(threshold, list) and len(threshold) == 2 and all(isinstance(v, (int, float)) for v in threshold)
                            and 0 <= threshold[0] < threshold[1] <= 1):
                        problems.append(f"mod/movies/cast/{p.name}: look {part}: cloth threshold must increase within 0..1")
    from .cine import consistency                 # every movie shows a character as its definition says
    problems += [f"mod/movies/cine/{x}" for x in consistency.static_cast(mod)]


def check_storyboards(mod: Path, problems: list[str], warnings: list[str], work: Path | None = None) -> None:
    """mod/movies/storyboard/<NAME>.md: one `## shot N` section per shot of
    the movie's extraction ($FS7_WORK/movies/<NAME>/info.json)."""
    import json
    from . import movie
    boards = sorted((mod / "movies" / "storyboard").glob("*.md"))
    if not boards:
        return
    root = (work or config.WORK) / "movies"
    if not config.readable(root / "index.json", timeout=4.0):
        warnings.append(f"movie extraction not reachable ({root}): storyboard shots not checked")
        return
    index = json.loads((root / "index.json").read_text())
    for path in boards:
        info = root / path.stem / "info.json"
        if not info.exists():
            if path.stem in index:
                warnings.append(f"mod/movies/storyboard/{path.name}: {path.stem} has no info.json "
                                f"(fs7 movie extract {path.stem}): shots not checked")
            else:
                problems.append(f"mod/movies/storyboard/{path.name}: no movie {path.stem} (fs7 movie ls)")
            continue
        found, warned = movie.storyboard_check(path, json.loads(info.read_text()).get("shots", []))
        problems += found
        warnings += warned


def check_movie_waits(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """[[wait]] in mod/movies/*.toml: shape, and a dry run on base disc 1."""
    from . import fieldmovie
    from .fieldmusic import HookError
    edits = []
    for toml in sorted((mod / "movies").glob("*.toml")):
        found, bad = fieldmovie.spec_waits(toml)
        problems.extend(bad)
        edits += [(toml.name, e) for e in found]
    if not edits:
        return
    disc = _disc()
    if disc is None:
        warnings.append("base disc 1 not readable: movie waits not dry-run")
        return
    try:
        from .field import FieldDat
        for name in sorted({e.map for _, e in edits}):
            group = [e for _, e in edits if e.map == name]
            try:
                fieldmovie.apply_waits(FieldDat.from_file(disc.read(f"FIELD/{name}.DAT")), group)
            except (HookError, KeyError) as err:
                problems.append(f"mod/movies: waits in {name}: {err}")
    finally:
        disc.close()


def check_models(mod: Path, problems: list[str], warnings: list[str]) -> None:
    from .fieldmodel import mod as fieldmod
    from .fieldmodel import faces as fieldfaces
    srcs, found = fieldmod.sources(mod)
    sheets, bad = fieldfaces.load(mod)
    if not srcs and not found and not sheets and not bad:
        return
    disc = _disc()
    if disc is None:
        warnings.append("base disc 1 not readable: mod/models/field checked by name only")
    try:
        p, w = fieldmod.validate(mod, disc)
        p += fieldfaces.validate(mod, disc)
    finally:
        if disc is not None:
            disc.close()
    problems += p
    warnings += w


# -- art lint ------------------------------------------------------------------------------

CONCEPT_MAX = 1600          # docs/ART_PLAN.md: concept sheets at most 1600 px on the long side


def _gltf_doc(path: Path) -> dict:
    import json
    import struct
    data = path.read_bytes()
    if data[:4] == b"glTF":
        n = struct.unpack_from("<I", data, 12)[0]
        return json.loads(data[20:20 + n])
    return json.loads(data)


def _skeleton_lint(where: str, doc: dict, bones: int, anims: int, problems: list[str], warnings: list[str]) -> None:
    import re
    names = [n.get("name", "") for n in doc.get("nodes", [])]
    have = sorted({int(m.group(1)) for n in names if (m := re.fullmatch(r"bone(\d+)(?:\.\d+)?", n))})
    if have and have != list(range(bones)):
        missing = sorted(set(range(bones)) - set(have))
        extra = sorted(set(have) - set(range(bones)))
        problems.append(f"{where}: skeleton differs from the original's {bones} bones"
                        + (f"; missing bone{', bone'.join(f'{i:02d}' for i in missing)}" if missing else "")
                        + (f"; extra bone{', bone'.join(f'{i:02d}' for i in extra)}" if extra else ""))
    got = len(doc.get("animations", []))
    if got and got != anims:
        warnings.append(f"{where}: the glTF has {got} animations, the model {anims}; the import keeps FF7's "
                        f"{anims} and ignores the glTF's (animation edits are not imported)")


def _texture_lint(where: str, png: Path, bpp: int, problems: list[str], warnings: list[str]) -> None:
    img = Image.open(png)
    limit = 1 << bpp if bpp in (4, 8) else None
    rgba = img.convert("RGBA")
    alphas = {a for *_, a in rgba.get_flattened_data()}
    if alphas - {0, 255}:
        warnings.append(f"{where}: semi-transparent pixels; the PS1 has 1-bit transparency (each pixel ends up "
                        "opaque or fully transparent)")
    if limit is None:
        return
    if img.mode == "P":
        top = max(img.get_flattened_data(), default=0)
        if top >= limit:
            problems.append(f"{where}: palette index {top} in a {bpp} bpp texture (max {limit - 1}); "
                            f"use a {limit}-colour palette")
        return
    colours = len(rgba.getcolors(1 << 20) or [])
    if colours > limit:
        warnings.append(f"{where}: {colours} colours; the build quantises it to {limit} ({bpp} bpp). "
                        f"Save it indexed with {limit} colours to choose them yourself")


def check_art_lint(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """Budgets and limits the importers don't refuse but the game or the art plan cares about."""
    import re
    from . import battlemodel, textures
    from .review import PEOPLE
    found, _ = battlemodel.mod_models(mod)
    field_dir = mod / "models" / "field"
    field_srcs = sorted(p for p in field_dir.glob("[!.]*") if p.suffix.lower() in (".glb", ".gltf")) \
        if field_dir.exists() else []
    needs_disc = bool(found or field_srcs or (mod / "summons").exists() or (mod / "text" / "kernel").exists())
    disc = _disc() if needs_disc else None
    try:
        # battle models: polygons, skeleton, animation count, palette textures
        for name, gltf in found.items():
            where = f"mod/models/battle/{name}"
            try:
                doc = _gltf_doc(gltf)
            except (OSError, ValueError):
                continue                      # check_battle_models reports unreadable files
            if disc is None:
                continue
            try:
                model = battlemodel.load(disc, name)
                new, _ = battlemodel.import_gltf(model, gltf)
            except (KeyError, ValueError):
                continue                      # ... and failed imports
            body, _, _ = model.animations()
            _skeleton_lint(where, doc, len(model.skeleton.bones), len(body), problems, warnings)
            # RAM and VRAM: nothing FF7's own model doesn't use (T159; the build refuses the same)
            problems += [f"{where}: {p}" for p in battlemodel.budget_problems(model, new)]
            polys = sum(len(b.mesh.polys) for b in new.skeleton.bones if b.mesh)
            if polys >= battlemodel.HANGS:
                problems.append(f"{where}: {polys} polygons; at 4,827 a solo Cloud hung the battle "
                                "(docs/FORMATS.md); stay near FF7's 2,809")
            elif polys > 3639:
                warnings.append(f"{where}: {polys} polygons, more than tested in battle (3,639 worked, 4,827 hung)")
            tex = model.texture()
            for png in sorted(gltf.parent.glob("*.png")):
                if tex is not None:
                    _texture_lint(f"{where}/{png.name}", png, tex[0].bpp, problems, warnings)
        # the same boss in several files: replace them all
        for w in PEOPLE:
            for b in w.battle:
                names = (b.model, *b.copies)
                done = [n for n in names if n in found]
                if done and len(done) != len(names):
                    warnings.append(f"mod/models/battle: {', '.join(done)} replaced but {', '.join(n for n in names if n not in done)} "
                                    f"(the same {w.ff7} model, loaded by other fights) still show FF7's; copy the folder")
        # field models: polygons and skeleton
        if disc is not None and field_srcs:
            from .fieldmodel import Library, views
            from .fieldmodel import mod as fieldmod
            from .fieldmodel.importer import ImportError_
            for src in field_srcs:
                where = f"mod/models/field/{src.name}"
                try:
                    view = views(Library(disc), src.stem)[0]
                    _skeleton_lint(where, _gltf_doc(src), len(view.bones), len(view.animations), problems, warnings)
                    result = fieldmod.apply(disc, [src])
                    lib = Library(disc, overrides=result.files)
                    new = views(lib, src.stem)[0]
                except (ImportError_, ValueError, KeyError, OSError):
                    continue                  # check_models reports it
                polys = sum(len(m.polys) for _, _, m in new.parts())
                if polys > 1586:
                    warnings.append(f"{where}: {polys} polygons, more than any field model in the game (1,586); "
                                    "each map it is on must still fit its field-model RAM budget "
                                    "(docs/MODELS.md \"Field-model RAM per map\")")
        # textures: mod/graphics/tim and summon [textures.replace]
        reps, _ = textures.find(mod)
        for r in reps:
            _texture_lint(f"mod/{r.png.relative_to(mod).as_posix()}", r.png, r.bpp, problems, warnings)
        if (mod / "summons").exists():
            from . import summons
            patches, _ = summons.load(mod)
            for p in patches:
                for r in p.replace:
                    _texture_lint(f"mod/summons/{r.png.relative_to(mod / 'summons').as_posix()}", r.png, r.bpp,
                                  problems, warnings)
        # concept sheets
        concept = mod / "graphics" / "concept"
        for png in sorted(concept.glob("*")) if concept.exists() else []:
            if png.name.startswith(".") or png.name == "README.md":
                continue
            if not re.fullmatch(r"CA-\d\d-[A-Za-z0-9_-]+\.png", png.name):
                problems.append(f"mod/graphics/concept/{png.name}: name it <CA id>-<name>.png "
                                "(CA-10-jerry.png; docs/ART_PLAN.md)")
                continue
            size = Image.open(png).size
            if max(size) > CONCEPT_MAX:
                problems.append(f"mod/graphics/concept/{png.name}: {size[0]}x{size[1]}; at most {CONCEPT_MAX} px "
                                "on the long side (the layered master goes on the NAS, work/art/<ID>/)")
        if disc is not None:
            _name_widths(mod, disc, warnings)
    finally:
        if disc is not None:
            disc.close()


WIP_MAX = 1600              # mod/graphics/wip exports: long side, like concept sheets
WIP_BYTES = 2 << 20         # and at most 2 MB each (the layered or big versions go on the NAS)
WIP_IMAGES = (".png", ".jpg", ".jpeg")
WIP_SOURCES = (".blend", ".blend1", ".kra", ".psd", ".psb", ".ora", ".exr", ".xcf", ".tif", ".tiff", ".clip",
               ".glb", ".gltf", ".bin", ".fbx", ".obj", ".mtl", ".usd", ".usdz", ".max", ".ma", ".mb", ".spp")


def check_wip_lint(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """mod/graphics/wip/<asset id>/ holds small PNG/JPEG exports for the board's WIP
    stage (T093); working sources (.blend, .kra, .psd, models) belong on the NAS at
    $FS7_WORK/art/<asset id>/ (T104)."""
    root = mod / "graphics" / "wip"
    if not root.exists():
        return
    from .review import inventory
    known = {a.id for a in inventory(mod)}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.name == "README.md":
            continue
        rel = path.relative_to(root)
        where = f"mod/graphics/wip/{rel.as_posix()}"
        parts = rel.parent.parts
        asset = next(("/".join(parts[:k]) for k in range(len(parts), 0, -1) if "/".join(parts[:k]) in known), None)
        if asset is None:
            folder = rel.parent.as_posix()
            problems.append(f"{where}: " + (f"{folder!r} is not an asset id the review board knows "
                                             "(`fs7 review list`; e.g. mod/graphics/wip/jerry/battle/CLOUD/)"
                                             if parts else "put WIP exports in a folder named after the asset id "
                                             "(mod/graphics/wip/jerry/battle/CLOUD/)"))
            continue
        ext = path.suffix.lower()
        if ext in WIP_SOURCES:
            problems.append(f"{where}: a working source; it belongs on the NAS at $FS7_WORK/art/{asset}/ "
                            "(listed on the board, not in git); export a PNG for the WIP stage")
            continue
        if ext not in WIP_IMAGES:
            problems.append(f"{where}: only PNG or JPEG exports go in mod/graphics/wip (sources: $FS7_WORK/art/{asset}/)")
            continue
        size = path.stat().st_size
        if size > WIP_BYTES:
            problems.append(f"{where}: {size / (1 << 20):.1f} MB; at most {WIP_BYTES >> 20} MB per export (scale it "
                            f"down or save as JPEG; the full size goes on the NAS, $FS7_WORK/art/{asset}/)")
        try:
            w, h = Image.open(path).size
        except OSError:
            problems.append(f"{where}: not a readable image")
            continue
        if max(w, h) > WIP_MAX:
            problems.append(f"{where}: {w}x{h}; at most {WIP_MAX} px on the long side "
                            f"(the full size goes on the NAS, $FS7_WORK/art/{asset}/)")


def check_field_cast(mod: Path, warnings: list[str]) -> None:
    """The named cast in the maps (T089, fieldmodel/cast.py): a character replaced in some of its
    BSX copies or costumes but not the others still shows FF7's there (like the boss copies above)."""
    folder = mod / "models" / "field"
    have = {p.stem.upper() for p in folder.glob("[!.]*") if p.suffix.lower() in (".glb", ".gltf")} \
        if folder.is_dir() else set()
    if not have:
        return
    from .fieldmodel import cast
    from .review import PEOPLE
    warnings += cast.lint(have, {w.key: w.field[0] for w in PEOPLE if w.field})


def anim_template_sources(mod: Path) -> list[tuple[str, str, Path, str]]:
    """(kind, model name, glTF, where) for every mod model glTF: field, battle, summon creatures."""
    from . import battlemodel
    out = []
    field_dir = mod / "models" / "field"
    for p in sorted(field_dir.glob("[!.]*")) if field_dir.exists() else []:
        if p.suffix.lower() in (".glb", ".gltf"):
            out.append(("field", p.stem.upper(), p, f"mod/models/field/{p.name}"))
    found, _ = battlemodel.mod_models(mod)
    for name, p in sorted(found.items()):
        out.append(("battle", name, p, f"mod/models/battle/{name}"))
    if (mod / "summons").exists():
        from . import summons
        try:
            patches, _ = summons.load(mod)
        except (ValueError, KeyError, OSError):
            patches = []
        for pt in patches:
            for f, p in sorted(pt.gltf.items()):
                out.append(("summon", f, p, f"mod/summons/{p.relative_to(mod / 'summons').as_posix()}"))
    return out


def check_anim_templates(mod: Path, warnings: list[str]) -> None:
    """Warn when a mod glTF's skeleton or animations stray from FF7's template."""
    srcs = [s for s in anim_template_sources(mod) if s[2].exists()]
    if not srcs:
        return
    if not config.readable(config.base_bin(1)):
        warnings.append("base disc 1 not readable: animation template check skipped")
        return
    from .preview.animcheck import run
    for kind, name, gltf, where in srcs:
        try:
            rep = run(kind, name, gltf, ghost=False, file=name if kind == "summon" else None)
        except (KeyError, ValueError, OSError) as e:
            warnings.append(f"{where}: animation template check failed ({e})")
            continue
        if rep.level != "ok":
            shown = name.split(".")[0] if kind == "summon" else name
            warnings.append(f"{where}: animation template: {rep.summary()} (`fs7 preview {kind} {shown}"
                            + (f" --gltf {gltf}" if kind == "summon" else "") + "` shows the ghost overlay)")


def _name_widths(mod: Path, disc, warnings: list[str]) -> None:
    """Cameo names (summon menu, materia, the attack banner) no wider in FF7's font
    than the widest original in the same list."""
    from . import font
    from .kernel import SECTION_NAMES, Kernel, decoded_texts
    from .summons import ATTACK_BASE, MATERIA_BASE, SUMMONS
    n = len(SUMMONS)
    lists = {18: range(ATTACK_BASE, ATTACK_BASE + n), 23: range(MATERIA_BASE, MATERIA_BASE + n), 26: range(0, n)}
    kernel = fnt = None
    for section, idx in lists.items():
        path = mod / "text" / "kernel" / f"{section:02d}-{SECTION_NAMES[section]}.txt"
        if not path.exists():
            continue
        try:
            mine = textfile.load(path)
        except ValueError:
            continue
        if kernel is None:
            kernel = Kernel(disc.read("INIT/KERNEL.BIN"))
            fnt = font.Font.from_disc(disc)
        orig = [text.decode(s, stop_at_end=False) for s in decoded_texts(kernel.sections[section].raw)]
        width = lambda s: max([w for page in font.measure(fnt, s) for w in page] + [0])  # noqa: E731
        widest = max(width(orig[i]) for i in idx if i < len(orig))
        for i in idx:
            if i in mine:
                try:
                    w = width(mine[i])
                except (KeyError, ValueError, text.EncodeError):
                    continue
                if w > widest:
                    warnings.append(f"{path.name} ## {i}: {mine[i]!r} is {w}px wide, wider than any original summon "
                                    f"name there ({widest}px); check the menu or banner in game")


def check_tasks(root: Path, problems: list[str]) -> None:
    from .tasks import TaskError, board
    try:
        tasks = board(root)
    except TaskError as e:
        problems.append(str(e))
        return
    names: dict[str, list[str]] = {}
    for path in sorted((root / "tasks").glob("T[0-9]*.md")):
        names.setdefault(path.name.split("-", 1)[0], []).append(path.name)
    for t in tasks.values():
        if not t.path.name.startswith(t.id + "-"):
            problems.append(f"{t.path.name}: file name must start with its id {t.id}")
        for d in t.depends:
            if d not in tasks:
                problems.append(f"{t.id}: depends on unknown task {d}")
        if t.status == "claimed" and not t.meta.get("owner"):
            problems.append(f"{t.id}: claimed without an owner")
    for tid, files in names.items():
        if len(files) > 1:
            problems.append(f"duplicate task id {tid}: {files}")


def check_briefs(mod: Path, root: Path, problems: list[str], warnings: list[str]) -> None:
    """Concept briefs (T114, docs/ART.md 'Concept briefs')."""
    from . import briefs
    p, w = briefs.validate(mod, root)
    problems += p
    warnings += w


def check_music(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """The soundtrack: cues compile and fit, samples fit SPU RAM, pitches, voices (fs7.audiocheck)."""
    from . import audiocheck
    p, w = audiocheck.lint(mod)
    problems += p
    warnings += w


def check_hardware(mod: Path, problems: list[str], warnings: list[str]) -> None:
    """Real-PS1 static hardware checks: R3000A MIPS hazards across all code patches + SPU RAM budget (T658)."""
    from . import hwcheck
    problems += hwcheck.check_code_patches(mod)
    p, w = hwcheck.check_spu_budget(mod)
    problems += p
    warnings += w


def run(mod: Path | None = None, root: Path | None = None) -> tuple[list[str], list[str]]:
    mod = mod or config.MOD
    root = root or config.ROOT
    problems: list[str] = []
    warnings: list[str] = []
    check_cast(mod, problems)
    check_text(mod, problems, warnings)
    check_kernel_text(mod, problems, warnings)
    check_battle(mod, problems)
    check_superboss_lines(mod, problems)
    check_limits(mod, problems, warnings)
    check_summons(mod, problems)
    check_art(mod, problems, warnings)
    check_battle_models(mod, problems, warnings)
    check_party_frog(mod, problems, warnings)
    check_backgrounds(mod, problems, warnings)
    check_movies(mod, problems, warnings)
    check_storyboards(mod, problems, warnings)
    check_cine(mod, problems, warnings)
    check_movie_waits(mod, problems, warnings)
    check_models(mod, problems, warnings)
    check_art_lint(mod, problems, warnings)
    check_wip_lint(mod, problems, warnings)
    check_field_cast(mod, warnings)
    check_anim_templates(mod, warnings)
    check_music(mod, problems, warnings)
    check_hardware(mod, problems, warnings)
    check_briefs(mod, root, problems, warnings)
    check_tasks(root, problems)
    return problems, warnings

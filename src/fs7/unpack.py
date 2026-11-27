"""Unpack every asset on the three discs into a browsable workspace.

    $FS7_WORK/assets/
      README.md         what is where (generated)
      manifest.csv      one row per file: discs, LBA, size, compression, kind, editable
      common/           files identical on all three discs (almost everything)
      disc1..3/         files that differ or exist on one disc only (movies, exe, SNOVA)
        raw/<PATH>          exact bytes; XA/Form 2 streams as raw 2352-byte sectors
        decoded/<PATH>      decompressed copies (LZSS, gzip, KERNEL sections, battle scenes)
        images/<PATH>/…png  every TIM image found in raw or decoded data
      common/fields/<MAP>/  script/walkmesh/… sections, info.json, VRAM view of the background
      common/text/          field dialog, KERNEL text, battle names and lines, world map messages (readable dumps)

Re-running skips steps whose output exists unless `force` is set.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zlib
from pathlib import Path

from . import battle, config, lzss, mim, rawrgb, scenes, text, textfile
from .disc import Disc
from .field import FieldDat
from .kernel import SECTION_NAMES, Kernel, decoded_texts
from .tim import scan

STEPS = ("raw", "decoded", "images", "fields", "text", "battle")

KINDS = [  # (prefix or suffix test, kind, editable today)
    ("FIELD/FIELD.BIN", "field module + field file table", "no"),
    ("FIELD/*.DAT", "field map: scripts + dialog + walkmesh", "dialog (mod/text/field)"),
    ("FIELD/*.MIM", "field background (VRAM uploads)", "no"),
    ("FIELD/*.BSX", "field models for one map", "no"),
    ("FIELD/*.BCX", "party field model", "no"),
    ("FIELD/*", "field module data", "no"),
    ("INIT/KERNEL.BIN", "kernel: new-game data + menu/item text", "names (mod/cast.toml)"),
    ("INIT/WINDOW.BIN", "font + window graphics", "no"),
    ("INIT/YAMADA.BIN", "file table", "updated by build"),
    ("MENU/NAMEMENU.MNU", "naming screen overlay", "default names (mod/cast.toml)"),
    ("MENU/*.TIM", "menu portrait", "yes (mod/graphics/menu)"),
    ("MENU/*", "menu overlay", "no"),
    ("BATTLE/SCENE.BIN", "battle scenes: enemies, attacks, AI", "stats, names, lines (mod/battle, mod/text/battle)"),
    ("BATTLE/*", "battle module", "no"),
    ("ENEMY", "battle model (enemy / party)", "no"),
    ("STAGE", "battle stage", "no"),
    ("MAGIC/*", "spell / summon effect", "no"),
    ("WORLD/WORLD.BIN", "world map program + messages", "messages (mod/text/world)"),
    ("WORLD/*", "world map", "no"),
    ("MINI/*", "minigame", "no"),
    ("SOUND/*", "instruments / sound effects", "no"),
    ("MOVIE/*", "FMV / movie data", "no"),
    ("SNOVA/*", "Supernova summon (disc 3)", "no"),
    ("STARTUP/*", "startup screen", "no"),
    ("MINT/*", "disc info", "no"),
    ("SCUS_", "main executable", "no"),
    ("SYSTEM.CNF", "boot config", "no"),
]


def kind_of(path: str) -> tuple[str, str]:
    for pattern, kind, editable in KINDS:
        if "*" in pattern:
            head, tail = pattern.split("*")
            if path.startswith(head) and path.endswith(tail):
                return kind, editable
        elif path.startswith(pattern):
            return kind, editable
    return "other", "no"


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _decode(path: str, data: bytes) -> tuple[str, list[tuple[str, bytes]]]:
    """(compression, [(relative name, decoded bytes)])."""
    if path == "INIT/KERNEL.BIN":
        k = Kernel(data)
        return "gzip sections", [(f"{i:02d}-{SECTION_NAMES.get(i, f'type{s.kind}')}.bin", s.raw)
                                 for i, s in enumerate(k.sections)]
    if path == "BATTLE/SCENE.BIN":
        return "gzip scenes", [(f"scene{s.index:03d}.bin", s.raw) for s in battle.scenes(data)]
    if path == "INIT/WINDOW.BIN":   # same section format as KERNEL.BIN: UI graphics, font, font widths
        names = ["ui-graphics.tim", "font.tim", "font-widths.bin"]
        k = Kernel(data)
        return "gzip sections", [(f"{i:02d}-{names[i] if i < len(names) else 'section'}", s.raw)
                                 for i, s in enumerate(k.sections)]
    for off in (0, 8):
        if data[off:off + 2] == b"\x1f\x8b":
            try:
                return f"gzip@{off}", [("", zlib.decompressobj(31).decompress(data[off:]))]
            except zlib.error:
                pass
    if lzss.looks_compressed(data):
        try:
            raw = lzss.decompress(data)
            if raw:
                return "lzss", [("", raw)]
        except ValueError:
            pass
    return "none", []


class Unpacker:
    def __init__(self, dest: Path | None = None, discs=(1, 2, 3), steps=STEPS, force=False, log=print):
        self.dest = dest or config.WORK / "assets"
        self.discs = list(discs)
        self.steps = set(steps)
        self.force = force
        self.log = log
        self.opened = {n: Disc.open(config.base_bin(n)) for n in self.discs}
        self.rows: list[dict] = []

    def close(self) -> None:
        for d in self.opened.values():
            d.close()

    # -- placement --------------------------------------------------------
    def plan(self) -> dict[str, dict[int, tuple]]:
        """path -> {disc: (entry, sha1)}"""
        files: dict[str, dict[int, tuple]] = {}
        for n, d in self.opened.items():
            for e in d.iso.entries():
                data = d.iso.read_raw(e) if e.is_form2 else d.iso.read(e)
                files.setdefault(e.path, {})[n] = (e, hashlib.sha1(data).hexdigest())
        return files

    def home(self, versions: dict[int, tuple]) -> list[tuple[str, int]]:
        """Where a file is unpacked: [(tree, disc to read from)]."""
        if len(versions) == len(self.discs) and len({h for _, h in versions.values()}) == 1:
            return [("common", min(versions))]
        return [(f"disc{n}", n) for n in sorted(versions)]

    # -- steps ------------------------------------------------------------
    def run(self) -> None:
        t0 = time.time()
        files = self.plan()
        self.log(f"{len(files)} paths on discs {self.discs}")
        for path, versions in sorted(files.items()):
            for tree, n in self.home(versions):
                self.file(tree, n, path, versions[n][0])
        if "fields" in self.steps:
            self.fields()
        if "text" in self.steps:
            self.text()
        if "battle" in self.steps:
            self.battle_data()
        if {"raw", "decoded", "images"} <= self.steps:   # partial runs keep the full-run summary
            self.manifest(files)
            self.readme()
        for junk in self.dest.rglob("._*"):   # macOS AppleDouble files on the NFS share
            junk.unlink(missing_ok=True)
        self.log(f"unpacked in {time.time() - t0:.0f}s -> {self.dest}")

    def file(self, tree: str, n: int, path: str, e) -> None:
        d = self.opened[n]
        root = self.dest / tree
        row = {"path": path, "tree": tree, "lba": e.lba, "size": e.size, "compression": "xa" if e.is_form2 else "",
               "decoded": "", "images": 0}
        row["kind"], row["editable"] = kind_of(path)
        if e.is_form2:
            if "raw" in self.steps:
                target = root / "raw" / path
                if self.force or not target.exists():
                    _write(target, d.iso.read_raw(e))
            self.rows.append(row)
            return
        data = d.iso.read(e)
        if "raw" in self.steps:
            target = root / "raw" / path
            if self.force or not target.exists():
                _write(target, data)
        compression, parts = _decode(path, data)
        row["compression"] = compression
        if parts and "decoded" in self.steps:
            for name, blob in parts:
                target = root / "decoded" / path / name if name else root / "decoded" / path
                if self.force or not target.exists():
                    _write(target, blob)
            row["decoded"] = f"{tree}/decoded/{path}"
        if "images" in self.steps:
            for name, blob in parts:
                if blob[:8] == b"RAW RGB ":
                    target = root / "images" / path / f"{name or 'decoded'}-raw-rgb.png"
                    if self.force or not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        rawrgb.decode(blob).save(target)
            sources = [("", data)] + [(name or "decoded", blob) for name, blob in parts]
            count = 0
            for label, blob in sources:
                for off, t in scan(blob):
                    folder = root / "images" / path
                    stem = f"{label + '-' if label else ''}{off:06x}-{t.width}x{t.height}-{t.bpp}bpp"
                    rows = max(1, t.clut_h) if t.clut_off is not None else 1
                    for p in range(min(rows, 16)):
                        target = folder / (stem + (f"-pal{p}" if rows > 1 else "") + ".png")
                        if self.force or not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                t.to_image(p).save(target)
                            except (ValueError, IndexError):
                                continue
                    count += 1
            row["images"] = count
        self.rows.append(row)

    def fields(self) -> None:
        d = self.opened[self.discs[0]]
        table = scenes.field_table(d.iso)
        entries = scenes.harvest_entries(d.iso, table)
        by_name = {info["name"]: fid for fid, info in table.items()}
        out = self.dest / "common" / "fields"
        names = ["script", "walkmesh", "tilemap", "camera", "triggers", "encounters", "models"]
        count = 0
        for e in d.iso.entries():
            if not (e.path.startswith("FIELD/") and e.path.endswith(".DAT")):
                continue
            name = e.path[6:-4]
            folder = out / name
            if (folder / "info.json").exists() and not self.force:
                count += 1
                continue
            try:
                f = FieldDat.from_file(d.iso.read(e))
            except ValueError:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            for i, sec in enumerate(f.sections):
                (folder / f"{i + 1}-{names[i]}.bin").write_bytes(sec)
            fid = by_name.get(name)
            info = {"map": name, "field_id": fid, "internal_name": f.map_name, "entities": f.entity_names,
                    "strings": len(f.strings()), "walkmesh_triangles": len(scenes.walkmesh(f)),
                    "load_address": hex(f.pointers[0] - 0x1C),
                    "entry_points": [x.as_dict() for x in entries.get(fid, [])] if fid is not None else []}
            try:
                tiles, palettes = mim.vram_view(lzss.decompress(d.read(f"FIELD/{name}.MIM")))
                if tiles is not None:
                    tiles.save(folder / "background-vram-8bpp.png")
                    info["background_vram"] = "background-vram-8bpp.png (raw tile pages, CLUT 0)"
                if palettes is not None:
                    palettes.save(folder / "background-palettes.png")
            except (KeyError, ValueError):
                pass
            (folder / "info.json").write_text(json.dumps(info, indent=1))
            count += 1
        self.log(f"fields: {count} maps")

    def text(self) -> None:
        d = self.opened[self.discs[0]]
        out = self.dest / "common" / "text"
        (out / "field").mkdir(parents=True, exist_ok=True)
        total = 0
        from . import dialog
        maps = dialog.load_maps(d)
        group_of = dialog.groups(maps)
        for name, m in sorted(maps.items()):
            strings = {i: text.decode(raw, stop_at_end=False) for i, raw in enumerate(m.strings)}
            group = group_of[name]
            notes = {}
            for i in strings:
                where = dialog.shown_in(maps, group, i)
                notes[i] = f"shown in {' '.join(where)}" if where else ""
            others = [g for g in group if g != name]
            title = (f"{name}: {len(strings)} strings; this map shows {len(m.shown)} of them\n"
                     + (f"Same table as: {' '.join(others)} (an override here is copied to all of them)\n"
                        if others else "")
                     + "Copy a block into mod/text/field/<MAP>.txt to rewrite it.")
            (out / "field" / f"{name}.txt").write_text(textfile.dumps(strings, title, notes), encoding="utf-8")
            total += len(strings)
        for stale in (out / "field").glob("*.txt"):   # maps that turned out to have no text (LAS4_42, T151)
            if stale.stem not in maps and not stale.name.startswith("._"):
                stale.unlink()
        k = Kernel(d.read("INIT/KERNEL.BIN"))
        (out / "kernel").mkdir(exist_ok=True)
        for i in range(9, len(k.sections)):
            strings = {j: text.decode(s, stop_at_end=False) for j, s in enumerate(decoded_texts(k.sections[i].raw))}
            (out / "kernel" / f"{i:02d}-{SECTION_NAMES[i]}.txt").write_text(
                textfile.dumps(strings, f"KERNEL section {i}: {SECTION_NAMES[i]} (read-only dump)"), encoding="utf-8")
        init = k.sections[3].raw
        names = [text.decode(init[0x10 + 0x84 * c:0x10 + 0x84 * c + 12]) for c in range(9)]
        (out / "kernel" / "03-new-game-names.txt").write_text(
            "# New-game character record names (slot: name). Edit via mod/cast.toml.\n"
            + "".join(f"{c}: {n}\n" for c, n in enumerate(names)), encoding="utf-8")
        from . import worldtext
        (out / "world").mkdir(exist_ok=True)
        (out / "world" / "messages.txt").write_text(
            worldtext.dump(worldtext.decode_module(d.read(worldtext.PATH))), encoding="utf-8")
        sc = battle.scenes(d.read("BATTLE/SCENE.BIN"))
        lines = ["# Battle scenes (BATTLE/SCENE.BIN): enemy and attack names (read-only dump).",
                 "# Scenes 0-2 are Japanese debug leftovers.", ""]
        for s in sc:
            enemies = [text.decode(x, stop_at_end=False) for x in s.enemy_names()]
            attacks = [f"{aid:#06x} {text.decode(x, stop_at_end=False)}" for aid, x in s.attacks()]
            if enemies or attacks:
                lines.append(f"## scene {s.index:03d}")
                lines += [f"enemy: {x}" for x in enemies] + [f"attack: {x}" for x in attacks] + [""]
        (out / "battle-scenes.txt").write_text("\n".join(lines), encoding="utf-8")
        said = self.battle_lines(sc, out / "battle")
        self.log(f"text: {total} field strings, {len(k.sections) - 9} kernel tables, {len(sc)} battle scenes "
                 f"({said} battle lines), {worldtext.COUNT} world map messages")

    def battle_lines(self, sc: list, folder: Path) -> int:
        """text/battle/sceneNNN.txt: what each scene's AI scripts say, in the
        mod/text/battle/ format, with where each line sits in the scripts."""
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("scene*.txt"):
            old.unlink()
        said = {s.index: battle.lines(s.raw) for s in sc}
        where: dict[bytes, list[int]] = {}
        for index, lines in said.items():
            for line in lines:
                if index not in where.setdefault(line.raw, []):
                    where[line.raw].append(index)
        total = 0
        for s in sc:
            if not said[s.index]:
                continue
            names = {}
            for slot, eid in enumerate(s.enemy_ids()):
                if eid != 0xFFFF:
                    o = battle.ENEMY_NAMES + battle.ENEMY_RECORD * slot
                    names[slot] = text.decode(s.raw[o:o + battle.NAME].split(b"\xff", 1)[0], stop_at_end=False).strip()
            strings, notes = {}, {}
            for i, line in enumerate(said[s.index]):
                strings[i] = battle.decode_line(line.raw)
                who = f" {names[line.owner]}" if line.area == "enemy" and line.owner in names else ""
                others = [n for n in where[line.raw] if n != s.index]
                also = ""
                if others:
                    shown = " ".join(f"{n:03d}" for n in others[:12])
                    also = f"; also in {len(others)} other scene{'s' if len(others) > 1 else ''}: {shown}" + (
                        " …" if len(others) > 12 else "")
                notes[i] = (f"{line.area} {line.owner}{who}, script {line.script} "
                            f"({battle.SCRIPT_NAMES[line.script]}) @{line.pos:#06x}{also}")
            enemies = ", ".join(n for n in dict.fromkeys(names.values()) if n)
            title = (f"Battle scene {s.index:03d}: {enemies or 'no enemies'}. "
                     f"{len(strings)} line{'s' if len(strings) > 1 else ''} the AI scripts show in the battle message box.\n"
                     "Header: AI owner (enemy slot or formation), script (when it runs), byte offset in the script.\n"
                     f"Copy a block into mod/text/battle/scene{s.index:03d}.txt to rewrite it (any length that fits;\n"
                     "make check tells you if not). An override also applies to the other scenes listed\n"
                     "with the same line, unless they have their own. {CHAR xxxx} = a character's name.")
            (folder / f"scene{s.index:03d}.txt").write_text(textfile.dumps(strings, title, notes), encoding="utf-8")
            total += len(strings)
        return total

    def battle_data(self) -> None:
        """Enemy, attack and spell stats as TOML you can copy into mod/battle/."""
        import json
        from . import combat
        from .kernel import Kernel, decoded_texts
        d = self.opened[self.discs[0]]
        out = self.dest / "common" / "battle"
        out.mkdir(parents=True, exist_ok=True)
        index = combat.Battles(d.read("BATTLE/SCENE.BIN"))
        head = ("# {what} (generated by `fs7 unpack`; reference only, re-run to refresh).\n"
                "# Copy a table into mod/battle/<any>.toml and keep only the fields you change.\n\n")
        lines = [head.format(what="Enemies in BATTLE/SCENE.BIN, keyed by enemy id")]
        for eid in sorted(index.enemies):
            e = index.enemy(eid)
            drops = ", ".join(f"{'steal' if x['steal'] else 'drop'} {x['item']:#06x} ({x['chance']}/64)" for x in e["drops"])
            lines.append(f"[enemy.{eid:#06x}]")
            lines.append(f"# scenes {' '.join(map(str, e['scenes'][:12]))}{' …' if len(e['scenes']) > 12 else ''}"
                         + (f"; {e['variants']} stat variants across scenes" if e["variants"] > 1 else ""))
            lines.append(f"# attacks {' '.join(f'{a:#06x}' for a in e['attacks'])}" + (f"; {drops}" if drops else ""))
            lines.append(f"name = {json.dumps(e['name'].rstrip())}")
            lines += [f"{k} = {e[k]}" for k in combat.ENEMY_FIELDS]
            lines.append("")
        (out / "enemies.toml").write_text("\n".join(lines), encoding="utf-8")
        lines = [head.format(what="Enemy attacks in BATTLE/SCENE.BIN, keyed by attack id")]
        for aid in sorted(index.attacks):
            a = index.attack(aid)
            lines.append(f"[attack.{aid:#06x}]")
            lines.append(f"# scenes {' '.join(map(str, a['scenes'][:12]))}{' …' if len(a['scenes']) > 12 else ''}")
            lines.append(f"name = {json.dumps(a['name'].rstrip())}")
            lines += [f"{k} = {a[k]}" for k in combat.ATTACK_FIELDS]
            lines.append("")
        (out / "attacks.toml").write_text("\n".join(lines), encoding="utf-8")
        k = Kernel(d.read("INIT/KERNEL.BIN"))
        names = [text.decode(x, stop_at_end=False) for x in decoded_texts(k.sections[18].raw)]
        lines = [head.format(what="Player attacks (KERNEL section 1: magic, summons, enemy skills), keyed by index")
                 + "# Rename them in mod/text/kernel/18-magic-names.txt, not here.\n"]
        for i, sp in enumerate(combat.kernel_spells(k.sections[combat.KERNEL_ATTACKS].raw, names)):
            lines.append(f"[spell.{i}]  # {sp['name']}")
            lines += [f"{f} = {sp[f]}" for f in combat.ATTACK_FIELDS]
            lines.append("")
        (out / "spells.toml").write_text("\n".join(lines), encoding="utf-8")
        self.log(f"battle: {len(index.enemies)} enemies, {len(index.attacks)} attacks, "
                 f"{len(k.sections[combat.KERNEL_ATTACKS].raw) // combat.ATTACK_RECORD} spells")

    def manifest(self, files: dict) -> None:
        self.dest.mkdir(parents=True, exist_ok=True)
        cols = ["path", "tree", "lba", "size", "compression", "kind", "editable", "decoded", "images"]
        with open(self.dest / "manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for row in sorted(self.rows, key=lambda r: (r["path"], r["tree"])):
                w.writerow({k: row.get(k, "") for k in cols})

    def readme(self) -> None:
        from collections import Counter
        kinds = Counter((r["kind"], r["editable"]) for r in self.rows)
        images = sum(r["images"] for r in self.rows)
        lines = [
            "# FF7 asset workspace (generated by `fs7 unpack`; do not edit, re-run instead)", "",
            "Game data: local only, never commit. Mod sources live in the repo under mod/.", "",
            "* `common/` holds files identical on all three discs; `disc1..3/` hold the rest (movies, exe, SNOVA).",
            "* `raw/` has exact bytes, `decoded/` decompressed copies, `images/` every TIM as PNG.",
            "* `common/fields/<MAP>/` has map sections, info.json (field id, entities, entry points) and a VRAM view of the background tiles.",
            "* `common/text/` is the readable text: field dialog (copy blocks into mod/text/field/ to change them),",
            "  KERNEL tables, battle names, battle lines (text/battle/, copy blocks into mod/text/battle/)",
            "  and the world map messages (text/world/messages.txt, copy blocks into mod/text/world/messages.txt).",
            "* FMVs (`MOVIE/*.MOV`) are kept as raw 2352-byte sectors. FF7 uses its own MDEC frame",
            "  variant, so they need a converter that knows it (roadmap M3).", "", f"Images found: {images}", "",
            "| Kind | Files | Editable through the build today |", "| --- | ---: | --- |"]
        for (kind, editable), n in sorted(kinds.items(), key=lambda x: -x[1]):
            lines.append(f"| {kind} | {n} | {editable} |")
        (self.dest / "README.md").write_text("\n".join(lines) + "\n")


def unpack(discs=(1, 2, 3), steps=STEPS, force=False, log=print) -> Path:
    u = Unpacker(discs=discs, steps=steps, force=force, log=log)
    try:
        u.run()
    finally:
        u.close()
    return u.dest

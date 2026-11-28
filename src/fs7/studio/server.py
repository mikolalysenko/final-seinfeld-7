"""fs7 studio: browse and edit the mod in a browser.

    uv run fs7 studio            # http://127.0.0.1:8472

Viewers for dialog (original vs mod, where it is shown, FF7-font preview,
fit warnings), battle data (enemies, attacks, spells), KERNEL text, every
embedded image (original vs replacement), maps and build reports. Editors
save to mod/ in the checkout the studio runs from, and only when that is a
task worktree (or --edit): the shared main checkout is read-only, like
every other agent rule (AGENTS.md).

Studio-written files: dialog and KERNEL text go to the same files as hand
edits (comments above the first block are kept); battle edits go to
mod/battle/studio.toml (ids defined in other battle files are read-only here).

The Models tab (3D viewer) and the Review board live in board.py and
models.py; review state is written to the NAS store (fs7.review) from any
checkout, since it is not mod/.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import tomllib
from pathlib import Path

from aiohttp import web

from .. import combat, config, dialog, font, text, textfile
from ..disc import Disc
from ..kernel import SECTION_NAMES, Kernel, decoded_texts

STATIC = Path(__file__).parent / "static"
STUDIO_BATTLE = "studio.toml"
SAFE = re.compile(r"^[A-Za-z0-9_./-]+$")
STUDIO_KEY = web.AppKey("studio", object)


def is_worktree(root: Path) -> bool:
    """True for a git task worktree (both pre-T203 local *-worktrees/ and NAS /worktrees/),
    False for the shared main checkout."""
    return (root / ".git").is_file() or "-worktrees/" in str(root) or "/worktrees/" in str(root)


def clean_bakeoffs(name: str, found: list) -> list[dict]:
    """The clean-plate bake-offs (fs7 cine clean, docs/FMV.md "Clean plates"): per cut with a
    clean plate, the plate it had next to the clean one, bare and under the cast."""
    from ..cine import clean
    out = []
    for c in found:
        try:
            spec = clean.spec_of(c)
        except Exception:                    # a broken sidecar shows as an error, not a crash
            spec = {"note": "unreadable " + clean.sidecar(c).name}
        if spec is None:
            continue
        d = clean.cache_dir(c)
        rel = f"{name}/clean/{c.name}"
        rep = {}
        try:
            rep = json.loads((d / "bakeoff.json").read_text())
        except (OSError, ValueError):
            pass
        out.append({"cut": c.name, "first": c.first, "last": c.last, "uses": clean.uses_clean(c),
                    "note": spec.get("note", ""), "report": rep or None,
                    "compare": f"{rel}/compare.mp4" if (d / "compare.mp4").exists() else None,
                    "final": f"{rel}/final.mp4" if (d / "final.mp4").exists() else None,
                    "sheet": f"{rel}/compare.png" if (d / "compare.png").exists() else None,
                    "temporal": f"{rel}/temporal.mp4" if (d / "temporal.mp4").exists() else None,
                    "curve": f"{rel}/flicker.png" if (d / "flicker.png").exists() else None,
                    "preview": f"{rel}/preview.png" if (d / "preview.png").exists() else None})
    return out


class Studio:
    def __init__(self, mod: Path | None = None, editable: bool | None = None):
        self.mod = mod or config.MOD
        self.disc = Disc.open(config.base_bin(1))
        self.maps = dialog.load_maps(self.disc)
        self.groups = dialog.groups(self.maps)
        self.font = font.Font.from_disc(self.disc)
        self.battles = combat.Battles(self.disc.read("BATTLE/SCENE.BIN"))
        self.kernel = Kernel(self.disc.read("INIT/KERNEL.BIN"))
        self.magic_names = [text.decode(s, stop_at_end=False) for s in decoded_texts(self.kernel.sections[18].raw)]
        self.branch = subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()
        self.editable = editable if editable is not None else is_worktree(config.ROOT)
        self.board = None          # board.Board, made on first use

    def close(self) -> None:
        self.disc.close()

    # -- dialog -------------------------------------------------------------
    def overrides(self) -> dict[str, dict[int, str]]:
        out = {}
        for path in sorted((self.mod / "text" / "field").glob("[!.]*.txt")):
            try:
                out[path.stem.upper()] = textfile.load(path)
            except ValueError:
                pass
        return out

    def effective(self, name: str, own: dict[str, dict[int, str]]) -> dict[int, tuple[str, str]]:
        """index -> (text, file it comes from) for overrides reaching this map:
        its own file first, then any map sharing its string table (as the build does)."""
        out = {i: (line, name) for i, line in own.get(name, {}).items()}
        for other in self.groups.get(name, [name]):
            if other != name:
                for i, line in own.get(other, {}).items():
                    out.setdefault(i, (line, other))
        return out

    def map_list(self) -> list[dict]:
        own = self.overrides()
        rows = []
        for name, m in sorted(self.maps.items()):
            eff = self.effective(name, own)
            rows.append({"name": name, "strings": len(m.strings), "shown": len(m.shown),
                         "group": len(self.groups[name]), "overrides": len(eff)})
        return rows

    def map_detail(self, name: str) -> dict:
        m = self.maps[name]
        own = self.overrides()
        eff = self.effective(name, own)
        names = font.party_names(self.mod)
        rows = []
        for i, raw in enumerate(m.strings):
            orig = text.decode(raw, stop_at_end=False)
            mod_text, source = eff.get(i, (None, None))
            max_w, max_lines, why = dialog.limits(self.maps, self.groups[name], i,
                                                  font.measure(self.font, orig, font.ORIGINAL_NAMES))
            row = {"index": i, "original": orig, "mod": mod_text, "source": source,
                   "shown_in": dialog.shown_in(self.maps, self.groups[name], i),
                   "limit": {"width": max_w, "lines": max_lines, "why": why} if max_w else None}
            if mod_text is not None:
                row["warnings"] = self.fit(mod_text, max_w, max_lines, names)
            rows.append(row)
        return {"name": name, "group": self.groups[name], "rows": rows}

    def fit(self, line: str, max_w: int, max_lines: int, names) -> list[str]:
        warnings = []
        try:
            text.encode(line)
        except text.EncodeError as e:
            return [str(e)]
        if max_w is None:
            return warnings
        from ..build import replace_words
        from ..check import cast_swaps
        pages = font.measure(self.font, replace_words(line, cast_swaps(self.mod)), names)
        widest = max([w for p in pages for w in p] + [0])
        if widest > max_w:
            warnings.append(f"widest line {widest}px > {max_w}px")
        if max(len(p) for p in pages) > max_lines:
            warnings.append(f"{max(len(p) for p in pages)} lines on a page > {max_lines}")
        return warnings

    def save_line(self, name: str, index: int, line: str | None) -> dict:
        self._editable()
        if name not in self.maps or not 0 <= index < len(self.maps[name].strings):
            raise web.HTTPNotFound(text=f"no string {name} ## {index}")
        path = self.mod / "text" / "field" / f"{name}.txt"
        current = textfile.load(path) if path.exists() else {}
        if line is None:
            current.pop(index, None)
        else:
            try:
                text.encode(line)
            except text.EncodeError as e:
                raise web.HTTPBadRequest(text=str(e))
            current[index] = line
        textfile.save(path, current)
        return {"saved": str(path.relative_to(config.ROOT)) if path.is_relative_to(config.ROOT) else str(path)}

    def preview(self, name: str | None, index: int | None, line: str | None) -> bytes:
        width = None
        if name and index is not None and name in self.maps:
            orig = text.decode(self.maps[name].strings[index], stop_at_end=False)
            max_w, _, _ = dialog.limits(self.maps, self.groups[name], index,
                                        font.measure(self.font, orig, font.ORIGINAL_NAMES))
            width = max_w + dialog.WRAP if max_w else None
            line = orig if line is None else line
        from ..build import replace_words
        from ..check import cast_swaps
        buf = io.BytesIO()
        shown = replace_words(line or "", cast_swaps(self.mod))   # as the game prints it
        font.render(self.font, shown, font.party_names(self.mod), width=width).save(buf, "PNG")
        return buf.getvalue()

    def search(self, query: str, limit: int = 200) -> list[dict]:
        pat = re.compile(query, re.I)
        own = self.overrides()
        out, seen = [], set()
        for name, m in sorted(self.maps.items()):
            eff = self.effective(name, own)
            for i, raw in enumerate(m.strings):
                key = (tuple(self.groups[name]), i)
                if key in seen:
                    continue
                orig = text.decode(raw, stop_at_end=False)
                mod_text = eff.get(i, (None,))[0]
                if pat.search(orig) or (mod_text and pat.search(mod_text)):
                    seen.add(key)
                    out.append({"map": name, "index": i, "original": orig, "mod": mod_text,
                                "shown_in": dialog.shown_in(self.maps, self.groups[name], i)})
                    if len(out) >= limit:
                        return out
        return out

    # -- battle ---------------------------------------------------------------
    def battle_overrides(self) -> tuple[dict, dict]:
        """(merged overrides, which file defines each (kind, id))."""
        merged = {"enemy": {}, "attack": {}, "spell": {}}
        owner = {}
        folder = self.mod / "battle"
        for path in sorted(folder.glob("*.toml")) if folder.exists() else []:
            data = tomllib.loads(path.read_text())
            for kind in merged:
                for key, fields in data.get(kind, {}).items():
                    ident = int(str(key), 0)
                    merged[kind][ident] = dict(fields)
                    owner[(kind, ident)] = path.name
        return merged, owner

    def enemy_list(self) -> list[dict]:
        ov, _ = self.battle_overrides()
        rows = []
        for eid in sorted(self.battles.enemies):
            e = self.battles.enemy(eid)
            rows.append({"id": eid, "name": ov["enemy"].get(eid, {}).get("name", e["name"].rstrip()),
                         "original_name": e["name"].rstrip(), "level": e["level"], "hp": e["hp"],
                         "scenes": len(e["scenes"]), "overridden": eid in ov["enemy"]})
        return rows

    def enemy_detail(self, eid: int) -> dict:
        ov, owner = self.battle_overrides()
        e = self.battles.enemy(eid)
        e["attack_names"] = {f"{a:#06x}": self.battles.attack(a)["name"] for a in e["attacks"]
                             if a in self.battles.attacks}
        return {"id": eid, "original": e, "override": ov["enemy"].get(eid, {}),
                "file": owner.get(("enemy", eid)), "fields": list(combat.ENEMY_FIELDS)}

    def attack_list(self) -> list[dict]:
        ov, owner = self.battle_overrides()
        return [{"id": aid, **{k: v for k, v in self.battles.attack(aid).items() if k != "scenes"},
                 "scenes": len(self.battles.attacks[aid]), "override": ov["attack"].get(aid, {}),
                 "file": owner.get(("attack", aid))}
                for aid in sorted(self.battles.attacks)]

    def spell_list(self) -> list[dict]:
        ov, owner = self.battle_overrides()
        spells = combat.kernel_spells(self.kernel.sections[combat.KERNEL_ATTACKS].raw, self.magic_names)
        return [{"id": i, **s, "override": ov["spell"].get(i, {}), "file": owner.get(("spell", i))}
                for i, s in enumerate(spells)]

    def save_battle(self, kind: str, ident: int, fields: dict) -> dict:
        self._editable()
        if kind not in ("enemy", "attack", "spell"):
            raise web.HTTPBadRequest(text="kind must be enemy, attack or spell")
        _, owner = self.battle_overrides()
        if owner.get((kind, ident), STUDIO_BATTLE) != STUDIO_BATTLE:
            raise web.HTTPConflict(text=f"{kind} {ident:#x} is defined in mod/battle/{owner[(kind, ident)]}; edit it there")
        path = self.mod / "battle" / STUDIO_BATTLE
        data = tomllib.loads(path.read_text()) if path.exists() else {}
        table = data.setdefault(kind, {})
        key = f"{ident:#06x}" if kind != "spell" else str(ident)
        clean = {k: v for k, v in fields.items() if v is not None and v != ""}
        if clean:
            table[key] = clean
        else:
            table.pop(key, None)
        problems = combat.validate({k: {int(i, 0): v for i, v in data.get(k, {}).items()}
                                    for k in ("enemy", "attack", "spell")}, self.battles)
        if problems:
            raise web.HTTPBadRequest(text="; ".join(problems))
        _write_battle_toml(path, data)
        return {"saved": f"mod/battle/{STUDIO_BATTLE}"}

    # -- KERNEL text ------------------------------------------------------------
    def kernel_tables(self) -> list[dict]:
        return [{"section": i, "name": SECTION_NAMES[i], "count": len(decoded_texts(self.kernel.sections[i].raw))}
                for i in range(9, 27)]

    def kernel_file(self, section: int) -> Path:
        return self.mod / "text" / "kernel" / f"{section:02d}-{SECTION_NAMES[section]}.txt"

    def kernel_detail(self, section: int) -> dict:
        path = self.kernel_file(section)
        own = textfile.load(path) if path.exists() else {}
        rows = [{"index": i, "original": text.decode(s, stop_at_end=False), "mod": own.get(i)}
                for i, s in enumerate(decoded_texts(self.kernel.sections[section].raw))]
        return {"section": section, "name": SECTION_NAMES[section], "rows": rows}

    def save_kernel(self, section: int, index: int, line: str | None) -> dict:
        self._editable()
        path = self.kernel_file(section)
        current = textfile.load(path) if path.exists() else {}
        if line is None:
            current.pop(index, None)
        else:
            try:
                text.encode(line)
            except text.EncodeError as e:
                raise web.HTTPBadRequest(text=str(e))
            current[index] = line
        textfile.save(path, current)
        return {"saved": f"mod/text/kernel/{path.name}"}

    # -- images, maps, builds -----------------------------------------------------
    def image_dirs(self) -> list[dict]:
        root = config.WORK / "assets" / "common" / "images"
        mod_root = self.mod / "graphics" / "tim"
        rows = []
        for folder in sorted(p for p in root.glob("*/*") if p.is_dir()) if root.exists() else []:
            rel = folder.relative_to(root).as_posix()
            pngs = sorted(p.name for p in folder.glob("*.png") if not p.name.startswith("._"))
            replaced = sorted(p.name for p in (mod_root / rel).glob("*.png")) if (mod_root / rel).exists() else []
            rows.append({"path": rel, "images": pngs, "replaced": replaced})
        return rows

    def field_info(self, name: str) -> dict:
        path = config.WORK / "assets" / "common" / "fields" / name / "info.json"
        if not path.exists():
            raise web.HTTPNotFound(text="run make unpack for map info")
        return json.loads(path.read_text())

    def builds(self) -> list[dict]:
        out = []
        for manifest in sorted(config.OUT.rglob("final-seinfeld-7-disc*.json")) if config.OUT.exists() else []:
            if manifest.name.startswith("._"):
                continue
            try:
                data = json.loads(manifest.read_text())
            except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
                # A rebuild can replace or rewrite the manifest during this scan.
                continue
            changes = data.get("changes", [])
            out.append({"file": str(manifest.relative_to(config.OUT).with_suffix("")), "built": data.get("built"),
                        "commit": data.get("commit"), "variant": data.get("variant"), "changes": len(changes),
                        "moved": [c["path"] for c in changes if c.get("moved_to") is not None],
                        "tight": [f"{c['path']} ({c['headroom']})" for c in changes
                                  if 0 <= c.get("headroom", 99) < 64 and c["new_size"] != c["old_size"]]})
        return out

    # -- movies ----------------------------------------------------------------
    def _movie_dirs(self):
        root = config.WORK / "movies"
        return sorted(p for p in root.iterdir() if (p / "info.json").exists()) if root.exists() else []

    def _movie_state(self, name: str) -> dict:
        from ..tasks import channel
        gen = config.WORK / "movies" / name / "gen"
        shots = sorted(p for p in gen.glob("shot*") if p.is_dir()) if gen.exists() else []
        return {"spec": (self.mod / "movies" / f"{name}.toml").exists(),
                "encoded": (config.OUT / channel() / "movies" / f"{name}.mp4").exists(),
                "prepped": len(shots), "generated": sum(1 for d in shots if (d / "out.mp4").exists())}

    def movie_list(self) -> list[dict]:
        rows = []
        for d in self._movie_dirs():
            info = json.loads((d / "info.json").read_text())
            rows.append({"name": d.name, "seconds": info["seconds"], "frames": info["frames"],
                         "sound": "audio" in info, "camera": info.get("camera", False),
                         "shots": len(info.get("shots", [])), "discs": info.get("discs", []),
                         **self._movie_state(d.name)})
        return rows

    def movie_detail(self, name: str) -> dict:
        d = config.WORK / "movies" / name
        if not SAFE.match(name) or not (d / "info.json").exists():
            raise web.HTTPNotFound(text="run fs7 movie extract first")
        info = json.loads((d / "info.json").read_text())
        spec = self.mod / "movies" / f"{name}.toml"
        gen = d / "gen"
        for shot in info.get("shots", []):
            sd = gen / f"shot{shot['shot']:02d}"
            meta = json.loads((sd / "shot.json").read_text()) if (sd / "shot.json").exists() else {}
            from .board import gen_label
            shot.update(prompt=meta.get("prompt", ""), generated=(sd / "out.mp4").exists(), gen=gen_label(sd),
                        camera_frames=sum(max(0, min(b, shot["last"]) - max(a, shot["first"]) + 1)
                                          for a, b in info.get("camera_ranges", [])))
        return {**info, "name": name, "spec": spec.read_text() if spec.exists() else None,
                "cine": self._cine(name, info), **self._movie_state(name)}

    def _cine(self, name: str, info: dict) -> dict | None:
        """The movie's cine cuts (docs/FMV.md "Cine"): what is rendered, with the files the
        Movies tab plays, and the rigged cast's check sheets."""
        from ..cine import cuts, deps, notes, render
        try:
            found = cuts.find(name, self.mod)
        except cuts.CineError as e:
            return {"error": str(e), "cuts": [], "cast": [], "review": None, "shots": []}
        if not found:
            return None
        base = config.WORK / "movies" / name
        rows, cast = [], {}
        ck = deps.Checker(fingerprint=False)
        try:
            rework = notes.read(name, self.mod)
        except Exception as e:                       # a broken notes.toml shows, it doesn't stop the page
            rework = [notes.Note(name, 0, "", f"unreadable notes: {e}")]
        for c in found:
            d = render.cut_dir(c)
            rel = f"{name}/cine/{c.name}"
            meta = {}
            try:
                meta = json.loads((d / "cut.json").read_text())
            except (OSError, ValueError):
                pass
            for who in meta.get("actors", {}):
                cast.setdefault(who, None)
            st = ck.check(c, meta or None)
            rows.append({"name": c.name, "shot": c.shot, "first": c.first, "last": c.last, "note": c.note,
                         "state": st.line(), "stale": st.status not in ("current", "untracked"),
                         "notes": [{"id": n.id, "text": n.text, "frames": n.frames, "who": n.who, "date": n.date,
                                    "inbox": n.inbox, "state": notes.state(n, st.rendered)} for n in rework if n.cut == c.name],
                         "sheet": f"{rel}/sheet.png" if (d / "sheet.png").exists() else None,
                         "video": f"{rel}/cut.mp4" if meta.get("complete") and (d / "cut.mp4").exists() else None})
        people = []
        for who in sorted(cast):
            sheet = render.cast_dir() / f"{who}.png"
            people.append({"name": who, "sheet": f"{who}.png" if sheet.exists() else None})
        shots = [s["shot"] for s in info.get("shots", [])
                 if (base / "gen" / f"shot{s['shot']:02d}" / "compare-cine.mp4").exists()]
        review = base / f"{name}-cine-review.mp4"
        ok, why = render.assembly_state(name, found)
        # review clips a task left for Mikola (before/after with the movie's own sound, contact
        # sheets): $FS7_WORK/movies/<NAME>/review/*.mp4|png|jpg, newest first
        rdir = base / "review"
        clips = sorted((p for p in rdir.glob("*") if p.suffix.lower() in (".mp4", ".png", ".jpg")
                        and not p.name.startswith("._")), key=lambda p: p.stat().st_mtime, reverse=True) if rdir.is_dir() else []
        return {"cuts": rows, "cast": people, "shots": shots, "clean": clean_bakeoffs(name, found),
                "review": f"{name}/{name}-cine-review.mp4" if review.exists() else None,
                "clips": [f"{name}/review/{p.name}" for p in clips],
                "assembly": "" if ok else why}

    def cine_cast(self) -> list[dict]:
        """The Cast view (docs/FMV.md "Consistency and rework"): each character's canonical definition,
        its turntable and check sheet, and every cut whose render shows it, with that cut's status."""
        from ..cine import cuts, deps, render
        ck = deps.Checker(fingerprint=False)
        out = {}
        for p in sorted((self.mod / "movies" / "cast").glob("*.cine.json")):
            if p.name.startswith("."):
                continue
            name = p.name[:-len(".cine.json")]
            try:
                r = json.loads(p.read_text())
            except ValueError:
                continue
            m = r.get("movie") or {}
            out[name] = {"name": name, "height": m.get("height"), "heads": sorted(r.get("heads", {})),
                         "look": [f"{part}: " + ", ".join(op.get("note") or op.get("op", "tone") for op in ops)
                                  for part, ops in (m.get("look") or {}).items()],
                         "sheet": f"{name}.png" if (render.cast_dir() / f"{name}.png").exists() else None,
                         "turn": f"{name}-turn.png" if (render.cast_dir() / f"{name}-turn.png").exists() else None,
                         "uses": []}
        for c in cuts.find(mod=self.mod):
            try:
                meta = json.loads((render.cut_dir(c) / "cut.json").read_text())
            except (OSError, ValueError):
                continue
            rec = meta.get("deps") or {}
            if not rec.get("cast"):
                continue
            st = ck.check(c, meta)
            for actor, e in rec["cast"].items():
                who = out.get(e.get("cast", actor))
                if who is None:
                    continue
                heads = ", ".join(f"{h} f{deps.spans([f for a, b in rr for f in range(a, b + 1)])}"
                                  for h, rr in sorted(e.get("heads", {}).items()))
                who["uses"].append({"movie": c.movie, "cut": c.name, "heads": heads, "overrides": e.get("overrides", {}),
                                    "state": st.line(), "stale": st.status not in ("current", "untracked")})
        return list(out.values())

    def cine_note(self, name: str, body: dict) -> dict:
        """A rework note from the studio, into the movie's NAS inbox (the studio's checkout is read-only;
        docs/FMV.md "Consistency and rework"); or `done` ids: inbox notes marked reviewed."""
        from ..cine import cuts, notes
        if body.get("done"):
            gone = [n for n in notes.read(name, self.mod) if n.id in set(body["done"]) and n.inbox]
            notes.remove(name, {n.id for n in gone}) if gone else None
            return {"done": [n.id for n in gone]}
        c = next((c for c in cuts.find(name, self.mod) if c.name == body.get("cut")), None)
        text = str(body.get("text", "")).strip()
        if c is None or not text:
            raise web.HTTPBadRequest(text="want a cut of this movie and a text")
        fr = body.get("frames")
        fr = [int(fr[0]), int(fr[-1])] if fr else None
        n = notes.add(c, text, str(body.get("who", "mikola")), fr, inbox=True, mod=self.mod)
        return {"id": n.id}


    def _editable(self) -> None:
        if not self.editable:
            raise web.HTTPForbidden(text="read-only: run the studio from a task worktree to edit "
                                         "(uv run fs7 task start <id> --owner <you>)")


def _write_battle_toml(path: Path, data: dict) -> None:
    lines = ["# Written by fs7 studio. Hand edits are fine; the studio rewrites this file.", ""]
    for kind in ("enemy", "attack", "spell"):
        for key, fields in sorted(data.get(kind, {}).items(), key=lambda kv: int(kv[0], 0)):
            lines.append(f"[{kind}.{key}]")
            for k, v in fields.items():
                lines.append(f"{k} = {json.dumps(v)}")
            lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def make_app(studio: Studio | None = None) -> web.Application:
    app = web.Application(client_max_size=8 << 20)
    app[STUDIO_KEY] = studio
    owns_studio = studio is None

    def S(request) -> Studio:
        if request.app[STUDIO_KEY] is None:
            request.app[STUDIO_KEY] = Studio()
        return request.app[STUDIO_KEY]

    async def on_cleanup(app):
        st = app[STUDIO_KEY]
        if owns_studio and st is not None and hasattr(st, "close"):
            st.close()
    app.on_cleanup.append(on_cleanup)

    async def favicon(request):
        return web.Response(status=204)

    async def index(request):
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    async def meta(request):
        s = S(request)
        return web.json_response({"editable": s.editable, "branch": s.branch, "mod": str(s.mod),
                                  "party": font.party_names(s.mod)})

    async def maps(request):
        return web.json_response(S(request).map_list())

    async def map_detail(request):
        name = request.match_info["name"].upper()
        if name not in S(request).maps:
            raise web.HTTPNotFound()
        return web.json_response(S(request).map_detail(name))

    async def put_line(request):
        body = await request.json()
        return web.json_response(S(request).save_line(request.match_info["name"].upper(),
                                                       int(request.match_info["index"]), body.get("text")))

    async def preview(request):
        q = request.query
        png = S(request).preview(q.get("map", "").upper() or None,
                                 int(q["index"]) if q.get("index") else None, q.get("text"))
        return web.Response(body=png, content_type="image/png")

    async def search(request):
        return web.json_response(S(request).search(request.query.get("q", "") or "^$"))

    async def enemies(request):
        return web.json_response(S(request).enemy_list())

    async def enemy(request):
        return web.json_response(S(request).enemy_detail(int(request.match_info["id"], 0)))

    async def attacks(request):
        return web.json_response(S(request).attack_list())

    async def spells(request):
        return web.json_response(S(request).spell_list())

    async def put_battle(request):
        body = await request.json()
        return web.json_response(S(request).save_battle(request.match_info["kind"],
                                                        int(request.match_info["id"], 0), body))

    async def kernel(request):
        return web.json_response(S(request).kernel_tables())

    async def kernel_detail(request):
        return web.json_response(S(request).kernel_detail(int(request.match_info["section"])))

    async def put_kernel(request):
        body = await request.json()
        return web.json_response(S(request).save_kernel(int(request.match_info["section"]),
                                                        int(request.match_info["index"]), body.get("text")))

    async def images(request):
        return web.json_response(S(request).image_dirs())

    async def asset(request):
        rel = request.match_info["path"]
        if ".." in rel or not SAFE.match(rel):
            raise web.HTTPBadRequest()
        root = config.WORK / "assets" if request.match_info["kind"] == "assets" else S(request).mod / "graphics" / "tim"
        path = root / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def put_image(request):
        s = S(request)
        s._editable()
        rel = request.match_info["path"]
        if ".." in rel or not SAFE.match(rel) or not rel.endswith(".png"):
            raise web.HTTPBadRequest()
        target = s.mod / "graphics" / "tim" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(await request.read())
        from .. import textures
        problems = [p for p in textures.validate(s.mod, s.disc) if target.name in p]
        if problems:
            target.unlink()
            raise web.HTTPBadRequest(text="; ".join(problems))
        return web.json_response({"saved": f"mod/graphics/tim/{rel}"})

    async def field(request):
        return web.json_response(S(request).field_info(request.match_info["name"].upper()))

    async def builds(request):
        return web.json_response(S(request).builds())

    async def movies(request):
        return web.json_response(S(request).movie_list())

    async def movie(request):
        return web.json_response(S(request).movie_detail(request.match_info["name"].upper()))

    async def cine_cast(request):
        return web.json_response(S(request).cine_cast())

    async def cine_note(request):
        name = request.match_info["name"].upper()
        if not SAFE.match(name):
            raise web.HTTPBadRequest()
        return web.json_response(S(request).cine_note(name, await request.json()))

    async def movie_file(request):
        """Extracted movies ($FS7_WORK/movies), encode previews (out/<branch>/movies) and the movie
        cast's check sheets ($FS7_WORK/movie-cast/cine)."""
        from ..tasks import channel
        rel = request.match_info["path"]
        if ".." in rel or not SAFE.match(rel):
            raise web.HTTPBadRequest()
        kind = request.match_info["kind"]
        root = (config.WORK / "movies" if kind == "movies" else config.WORK / "movie-cast" / "cine" if kind == "cast"
                else config.OUT / channel() / "movies")
        path = root / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    r = app.router
    r.add_get("/", index)
    r.add_get("/favicon.ico", favicon)
    r.add_get("/api/meta", meta)
    r.add_get("/api/maps", maps)
    r.add_get("/api/maps/{name}", map_detail)
    r.add_put("/api/maps/{name}/{index}", put_line)
    r.add_get("/api/preview", preview)
    r.add_get("/api/search", search)
    r.add_get("/api/enemies", enemies)
    r.add_get("/api/enemies/{id}", enemy)
    r.add_get("/api/attacks", attacks)
    r.add_get("/api/spells", spells)
    r.add_put("/api/battle/{kind}/{id}", put_battle)
    r.add_get("/api/kernel", kernel)
    r.add_get("/api/kernel/{section}", kernel_detail)
    r.add_put("/api/kernel/{section}/{index}", put_kernel)
    r.add_get("/api/images", images)
    r.add_get("/files/{kind:assets|mod}/{path:.+}", asset)
    r.add_put("/api/images/{path:.+}", put_image)
    r.add_get("/api/fields/{name}", field)
    r.add_get("/api/builds", builds)
    r.add_get("/api/movies", movies)
    r.add_get("/api/movies/{name}", movie)
    r.add_post("/api/movies/{name}/cine/note", cine_note)
    r.add_get("/api/cine/cast", cine_cast)
    r.add_get("/files/{kind:movies|encoded|cast}/{path:.+}", movie_file)
    from .board import add_routes
    add_routes(app, S)
    from .music import add_routes as music_routes
    music_routes(app, S)
    from .combat import add_routes as combat_routes
    combat_routes(app, S)
    from .playlink import add_routes as play_routes
    play_routes(app, S)
    from .cameos import add_routes as cameo_routes
    cameo_routes(app, S)
    from .snaps import add_routes as snap_routes
    snap_routes(app, S)
    from .playtest import add_routes as playtest_routes
    playtest_routes(app, S)
    from .trailer import add_routes as trailer_routes    # the Trailer tab (T624)
    trailer_routes(app, S)
    from .design import add_routes as design_routes      # the Design tab and the Ideas board (T320)
    design_routes(app, S)
    r.add_static("/static/", STATIC)
    return app


def _tailnet(port: int, on: bool) -> str | None:
    """Publish (or withdraw) the studio on the tailnet with tailscale serve, like the play server."""
    args = ["tailscale", "serve", "--bg", f"--https={port}", f"http://127.0.0.1:{port}"] if on else \
        ["tailscale", "serve", f"--https={port}", "off"]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        print(f"fs7 studio: tailscale serve failed: {(r.stderr or r.stdout).strip()}")
        return None
    if not on:
        return None
    st = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True)
    try:
        dns = json.loads(st.stdout)["Self"]["DNSName"].rstrip(".")
    except (ValueError, KeyError):
        dns = "<this machine>.<tailnet>.ts.net"
    return f"https://{dns}:{port}/"


def main(host: str = "127.0.0.1", port: int = 8472, edit: bool | None = None, tailnet: bool = False) -> None:
    import signal
    studio = Studio(editable=edit)
    mode = "editing mod/ in this worktree" if studio.editable else "read-only (not a task worktree)"
    print(f"fs7 studio: http://{host}:{port}/ — {mode}; review board writes to {studio_review_root()}")
    url = _tailnet(port, True) if tailnet else None
    if url:
        print(f"fs7 studio: on the tailnet at {url} (withdrawn when the studio stops)")

    def hangup(*_):
        raise web.GracefulExit()
    signal.signal(signal.SIGHUP, hangup)      # tmux kill-session sends SIGHUP: still withdraw the proxy
    try:
        web.run_app(make_app(studio), host=host, port=port, print=None)
    finally:
        studio.close()
        if url:
            _tailnet(port, False)
            print("fs7 studio: tailnet proxy removed")


def studio_review_root() -> Path:
    from ..review import store_root
    return store_root()

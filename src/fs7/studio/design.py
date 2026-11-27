"""The studio's Design tab and Ideas board (T320).

The Design tab is generated on every request from the repo's sources of truth, never from a kept copy:

    cast       mod/cast.toml, docs/GAME_DESIGN.md §3 §4 §6 §7.4, fs7.review's cast (models and review cards),
               mod/movies/cast/*.cine.json (the movie cast's turntables), the Cameos a cast member plays
    statuses   mod/text/conditions.toml, GAME_DESIGN §5's table, mod/text/peeves.toml's `cond` links
    snaps      mod/ideas/snaps.toml (the pitches and the built set), mod/text/kernel/18-magic-names.txt (the name
               in game), mod/limits/*.toml (built = it has a [snap] look), the Snaps tab's recordings
    cameos     fs7.summons, mod/summons/*.toml, the Cameo text in mod/text/kernel, GAME_DESIGN §7.1, recordings
    bosses     GAME_DESIGN §7.2, fs7.review's bosses (review cards)
    material   mod/text/peeves.toml (Material, Bits, commands, battle Stuff), mod/cast.toml's item swaps
    movies     mod/movies/storyboard, the keyframe briefs, mod/movies/cine, mod/movies/*.toml

Each section is made on its own: a source that fails to read shows its error in place of the section. Every
row carries the ideas (mod/ideas, with the board's inbox applied) whose `refs` name it.

    GET  /api/design                       every section
    GET  /api/ideas                        the ideas, the inbox applied ("pending" = not synced into mod/ideas)
    POST /api/ideas/{id}                   an action into the inbox: {action, option, text, status, who}
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import tomllib
from pathlib import Path

from aiohttp import web

from .. import config, ideas

KERNEL_PREFIX = '{SQUARE}"'


# -- helpers -----------------------------------------------------------------------------------------------------

def md_section(text: str, heading: str) -> str:
    """The body of the markdown section whose heading starts with `heading` (up to the next heading of its level)."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        m = re.match(r"^(#+) (.*)$", ln)
        if m and m.group(2).startswith(heading):
            level = len(m.group(1))
            out = []
            for nxt in lines[i + 1:]:
                mm = re.match(r"^(#+) ", nxt)
                if mm and len(mm.group(1)) <= level:
                    break
                out.append(nxt)
            return "\n".join(out)
    raise KeyError(f"no section {heading!r}")


def md_table(text: str) -> list[dict]:
    """The first markdown table in `text` as dicts keyed by its header (cells as written)."""
    rows, head = [], None
    for ln in text.split("\n"):
        if not ln.startswith("|"):
            if head is not None:
                break
            continue
        body = ln.strip()
        body = body[1:-1] if body.endswith("|") else body[1:]
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", body)]
        if head is None:
            head = cells
        elif set("".join(cells)) <= set("-: "):
            continue
        else:
            rows.append(dict(zip(head, cells + [""] * (len(head) - len(cells)))))
    return rows


def plain(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*|\*(.+?)\*", lambda m: m.group(1) or m.group(2), s or "").strip()


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def kernel_names(mod: Path, section: int = 18) -> dict[int, str]:
    from .. import textfile
    p = next((mod / "text" / "kernel").glob(f"{section:02d}-*.txt"), None) if (mod / "text" / "kernel").is_dir() else None
    if p is None:
        return {}
    return {i: s.replace(KERNEL_PREFIX, "") for i, s in textfile.load(p).items()}


def doc(root: Path, name: str) -> str:
    return (root / "docs" / name).read_text(encoding="utf-8")


class Ctx:
    """What every section shares: the ideas by ref, the cast sheet, the review inventory (made once)."""

    def __init__(self, mod: Path, root: Path, inbox: Path | None = None):
        self.mod, self.root = mod, root
        self.ideas_error = None
        try:
            self.ideas = ideas.merged(mod, inbox)["ideas"]
        except Exception as e:                          # the ideas files are a source too: say so, don't blank
            self.ideas, self.ideas_error = [], f"mod/ideas: {e}"
        self.by_ref: dict[str, list[dict]] = {}
        for i in self.ideas:
            for r in i.get("refs", []):
                self.by_ref.setdefault(r, []).append(i)
        self._inv = None

    def refs(self, *keys: str) -> list[dict]:
        seen, out = set(), []
        for k in keys:
            for i in self.by_ref.get(k, []):
                if i["id"] not in seen:
                    seen.add(i["id"])
                    out.append(brief(i))
        return out

    def inventory(self):
        if self._inv is None:
            try:
                from .. import review
                self._inv = review.inventory(self.mod)
            except Exception:
                self._inv = []
        return self._inv

    def assets(self, subject: str) -> list[dict]:
        return [{"id": a.id, "kind": a.kind, "title": a.title} for a in self.inventory()
                if a.subject == subject and a.kind in ("battle-model", "field-model", "summon", "portrait")]


def brief(i: dict) -> dict:
    return {"id": i["id"], "kind": i["kind"], "title": i["title"], "status": i["status"], "tags": i.get("tags", []),
            "name": i.get("picked") or i.get("recommended") or "", "picked": i.get("picked", ""),
            "pending": bool(i.get("pending"))}


def revisit(rows: list[dict]) -> bool:
    return any("to-revisit" in i["tags"] and i["status"] not in ("built", "rejected") for i in rows)


# -- cast -----------------------------------------------------------------------------------------------------

def cast_groups(text: str) -> dict[str, list[tuple[str, str, str]]]:
    """[dialog.replace] of mod/cast.toml by its comment headings: {heading: [(FF7, FS7, comment)]}."""
    out: dict[str, list] = {}
    group, inside, blank = "", False, True
    for ln in text.split("\n"):
        s = ln.strip()
        if s.startswith("["):
            inside = s == "[dialog.replace]"
            group = ""
            continue
        if not inside:
            continue
        if not s:
            blank = True
            continue
        if s.startswith("#"):
            if blank:
                group = s.lstrip("# ").split(":")[0].split("(")[0].strip(" -")
            blank = False
            continue
        blank = False
        m = re.match(r'^("?)(.+?)\1\s*=\s*"(.*?)"\s*(?:#\s*(.*))?$', s) or re.match(r"^(')(.+?)'\s*=\s*'(.*?)'\s*(?:#\s*(.*))?$", s)
        if m:
            out.setdefault(group, []).append((m.group(2), m.group(3), (m.group(4) or "").strip()))
    return out


def cine_turn(mod: Path, names: list[str]) -> dict | None:
    for n in names:
        if (mod / "movies" / "cast" / f"{n}.cine.json").exists():
            d = config.WORK / "movie-cast" / "cine"
            return {"name": n, "turn": f"/files/cast/{n}-turn.png" if (d / f"{n}-turn.png").exists() else None,
                    "sheet": f"/files/cast/{n}.png" if (d / f"{n}.png").exists() else None}
    return None


def sec_cast(c: Ctx) -> dict:
    from .. import review, summons
    text = (c.mod / "cast.toml").read_text(encoding="utf-8")
    sheet = tomllib.loads(text)
    gd = doc(c.root, "GAME_DESIGN.md")
    party6 = {plain(r["Character (FF7)"]).split(" (")[0]: r for r in md_table(md_section(gd, "6. The party"))}
    cameo_by_name = {s.cameo: s.key for s in summons.SUMMONS}
    whos = {w.ff7.lower(): w for w in review.PARTY + review.CAST}
    try:
        from ..fieldmodel.cast import NPCS
        npcs = {n.ff7.lower(): n for n in NPCS}
    except Exception:
        npcs = {}

    def person(ff7: str, name: str, note: str, group: str, extra: dict | None = None) -> dict:
        w = whos.get(ff7.lower()) or npcs.get(ff7.lower())
        key = w.key if w else slug(name)
        words = [slug(name), key, slug(name.split()[-1]), slug(name.split()[0])]
        row = {"group": group, "ff7": ff7, "name": w.name if w else name, "word": name, "note": note, "key": key,
               "assets": c.assets(key), "cine": cine_turn(c.mod, words),
               "cameo": cameo_by_name.get(name), "ideas": c.refs(f"cast:{key}", f"boss:{key}")}
        if extra:
            row.update(extra)
        return row

    rows = []
    for k, name in sheet.get("party", {}).items():
        ff7 = {"red_xiii": "Red XIII", "cait_sith": "Cait Sith"}.get(k, k.title())
        note = next((cm for f, n, cm in cast_groups(text).get("party members spelled out in plain text", [])
                     if f == ff7), "")
        m = re.search(rf"^{k}\s*=.*?#\s*(.*)$", text, re.M)
        p6 = party6.get(name, {})
        rows.append(person(ff7, name, (m.group(1).strip() if m else note), "party",
                           {"identity": plain(p6.get("Battle identity", "")), "weapon": plain(p6.get("Weapon family", "")),
                            "snaps": plain(p6.get("Signature Snap!", ""))}))
    groups = cast_groups(text)
    done = {r["ff7"].lower() for r in rows}
    for heading, label in (("the enemy", "villains"), ("allies and everyone else", "supporting")):
        for ff7, name, note in groups.get(heading, []):
            if ff7.lower() in done:
                continue
            done.add(ff7.lower())
            rows.append(person(ff7, name, note, "world" if ff7 in ("SOLDIER", "AVALANCHE") else label))
    for w in review.CAST:                              # the cast who fight but aren't a cast-sheet swap (Farfel...)
        if w.ff7.lower() not in done:
            done.add(w.ff7.lower())
            rows.append(person(w.ff7, w.name, "in the review cast (fs7.review), not a cast-sheet word", "villains"))
    for r in md_table(md_section(gd, "7.4 Who else")):
        if plain(r.get("Cameo", "")) in ("kept", ""):
            continue
        rows.append({"group": "proposed", "ff7": plain(r["FF7"]), "name": plain(r["Cameo"]), "note": plain(r.get("Why", "")),
                     "key": slug(plain(r["Cameo"])), "assets": [], "cine": None, "cameo": None,
                     "ideas": c.refs(f"cast:{slug(plain(r['Cameo']))}")})
    for r in md_table(md_section(gd, "3. The world")):
        rows.append({"group": "world", "ff7": plain(r["FF7"]), "name": plain(r["Final Seinfeld 7"]),
                     "note": plain(r.get("What it is", "")), "key": slug(plain(r["Final Seinfeld 7"])), "assets": [],
                     "cine": None, "cameo": None, "ideas": []})
    for r in md_table(md_section(gd, "4. Systems vocabulary")):
        rows.append({"group": "vocabulary", "ff7": plain(r["FF7"]), "name": plain(r["Final Seinfeld 7"]),
                     "note": plain(r.get("Status", "")), "key": slug(plain(r["Final Seinfeld 7"])), "assets": [],
                     "cine": None, "cameo": None, "ideas": []})
    return {"rows": rows, "groups": ["party", "villains", "supporting", "proposed", "world", "vocabulary"]}


# -- statuses ---------------------------------------------------------------------------------------------------

def peeve_links(mod: Path) -> dict[str, list[dict]]:
    data = tomllib.loads((mod / "text" / "peeves.toml").read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for table, rows in data.items():
        if not isinstance(rows, dict) or table in ("term", "applied"):
            continue
        for n, r in rows.items():
            if isinstance(r, dict):
                for k in r.get("cond", []):
                    out.setdefault(k, []).append({"table": table, "n": n, "name": r.get("name", ""), "ff7": r.get("ff7", ""),
                                                  "help": r.get("help", "")})
    return out


def sec_statuses(c: Ctx) -> dict:
    cond = tomllib.loads((c.mod / "text" / "conditions.toml").read_text(encoding="utf-8"))
    table = {}
    try:
        for r in md_table(md_section(doc(c.root, "GAME_DESIGN.md"), "5. Conditions")):
            table[plain(r.get("FF7 status", "")).split(" (")[0]] = r
    except KeyError:
        pass
    links = peeve_links(c.mod)
    rows = []
    for k, v in cond.get("condition", {}).items():
        t = table.get(k, {})
        ids = c.refs(f"condition:{k}")
        rows.append({"ff7": k, "name": v.get("name", ""), "short": v.get("short", ""),
                     "applied": cond.get("applied", {}).get(k, ""), "what": plain(t.get("What it is", "")),
                     "inflicted": plain(t.get("Inflicted by", "")), "cured": plain(t.get("Cured / prevented by", "")),
                     "links": links.get(k, []), "ideas": ids, "revisit": revisit(ids)})
    return {"rows": rows}


# -- snaps ------------------------------------------------------------------------------------------------------

SLOT_ORDER = ["reel", "1-1", "1-2", "1-3", "2-1", "2-2", "2-3", "3-1", "3-2", "3-3", "4-1", "4-2", "4-3"]


def limit_files(mod: Path, cast: dict) -> dict[str, dict]:
    from .. import limits
    stems = limits.character_files(cast)
    out = {}
    for p in sorted((mod / "limits").glob("*.toml")) if (mod / "limits").is_dir() else []:
        k = stems.get(p.stem)
        if k:
            out[k] = tomllib.loads(p.read_text(encoding="utf-8"))
    return out


def snap_recordings() -> dict[str, dict]:
    try:
        from .. import snaprec
        out = {}
        for r in snaprec.recordings():
            out.setdefault(r.get("key", ""), r)       # newest first
        return out
    except Exception:
        return {}


def sec_snaps(c: Ctx) -> dict:
    from .. import limits, snaprec
    cast = tomllib.loads((c.mod / "cast.toml").read_text(encoding="utf-8"))
    names = kernel_names(c.mod)
    lfiles = limit_files(c.mod, cast)
    recs = snap_recordings()
    snap_ideas: dict[tuple[str, str], list[dict]] = {}
    for i in c.ideas:
        s = i.get("snap") or {}
        if i["kind"] == "snap" and s.get("who"):
            snap_ideas.setdefault((s["who"], s["slot"]), []).append(i)
    party = []
    rank = {s: n for n, s in enumerate(ideas.STATUSES)}
    for who in limits.CHARACTERS:
        person = cast.get("party", {}).get(who, who)
        lf = lfiles.get(who, {})
        built = set((lf.get("snap") or {}).keys())
        override = {k: int(v) for k, v in (lf.get("slots") or {}).items()}
        extra_names = {int(k, 0): v.get("name", "") for k, v in (lf.get("limit") or {}).items() if isinstance(v, dict)}
        slots = sorted({s for (w, s) in snap_ideas if w == who} | built,
                       key=lambda s: (SLOT_ORDER.index(s) if s in SLOT_ORDER else 99, s))
        rows = []
        for slot in slots:
            group = sorted(snap_ideas.get((who, slot), []),
                           key=lambda i: (i["status"] in ("parked", "rejected"), -rank.get(i["status"], 0)))
            main = group[0] if group else None
            s = (main or {}).get("snap", {})
            lid = override.get(slot, s.get("limit"))
            if lid is None and s.get("ff7"):
                lid = limits.BY_NAME.get(s["ff7"].lower())
            ingame = extra_names.get(lid) or (names.get(lid) if lid is not None else None) or ""
            key = snaprec.snap_key(who, slot, cast) if re.fullmatch(r"\d-\d", slot) else None
            r = recs.get(key) if key else None
            rows.append({
                "slot": slot, "ff7": s.get("ff7", ""), "limit": lid, "ingame": ingame, "built": slot in built,
                "key": key, "clip": ({"branch": r["branch"], "recorded": r.get("recorded"), "stale_name": r.get("name"),
                                       "video": f"/files/snaps/{r['branch']}/{key}/" + next(
                                           (f for f in ("mod.mp4", "compare.mp4") if f in r.get("files", [])), ""),
                                       "sheet": f"/files/snaps/{r['branch']}/{key}/pairs.png" if "pairs.png" in r.get("files", []) else None}
                                      if r else None),
                "pitch": ({"id": main["id"], "status": main["status"], "name": main.get("picked") or main.get("recommended", ""),
                           "recommended": main.get("recommended", ""), "picked": main.get("picked", ""),
                           "options": main.get("options", []), "summary": s.get("summary", ""), "gag": s.get("gag", ""),
                           "risk": s.get("risk", ""), "alternate": s.get("alternate", ""), "help": s.get("help", ""),
                           "decision": main.get("decision", ""), "quote": main.get("quote", ""),
                           "pending": bool(main.get("pending"))} if main else None),
                "others": [brief(i) for i in group[1:]],
                "ideas": c.refs(f"snap:{who}:{slot}"),
            })
        party.append({"who": who, "name": person, "slots": rows})
    return {"party": party}


# -- cameos, bosses ---------------------------------------------------------------------------------------------

def sec_cameos(c: Ctx) -> dict:
    from .. import cameos, summons
    try:
        patches, _ = summons.load(c.mod)
    except Exception as e:
        patches, perr = [], str(e)
    else:
        perr = ""
    t71 = {}
    try:
        for r in md_table(md_section(doc(c.root, "GAME_DESIGN.md"), "7.1 Cameos")):
            t71[plain(r["FF7"]).lower()] = r
    except KeyError:
        pass
    try:
        recs = {}
        for r in cameos.recordings():
            recs.setdefault(r.get("summon", ""), r)
    except Exception:
        recs = {}
    rows = []
    for s in summons.SUMMONS:
        mine = [p for p in patches if p.summon.key == s.key]
        txt = cameos.cameo_text(c.mod, s)
        t = t71.get(s.ff7.lower()) or t71.get(s.ff7.lower().replace("typhon", "typhon")) or {}
        r = recs.get(s.key)
        rows.append({"key": s.key, "ff7": s.ff7, "cameo": s.cameo, "name": txt.get(18, (0, s.cameo))[1],
                     "banner": txt.get(26, (0, ""))[1], "attack": plain(t.get("Attack", "")), "joke": plain(t.get("The joke", "")),
                     "reshot": any(p.gltf for p in mine), "toml": sorted({f"mod/summons/{p.path.name}" for p in mine if getattr(p, "path", None)}),
                     "asset": f"summon/{s.key}",
                     "clip": ({"branch": r["branch"], "recorded": r.get("recorded"),
                               "video": f"/files/cameos/{r['branch']}/{s.key}/" + next(
                                   (f for f in ("mod.mp4", "compare.mp4") if f in r.get("files", [])), "")} if r else None),
                     "ideas": c.refs(f"cameo:{s.key}")})
    return {"rows": rows, "warning": perr}


def sec_bosses(c: Ctx) -> dict:
    from .. import review
    whos = list(review.BOSSES) + list(review.CAST)
    rows = []
    for r in md_table(md_section(doc(c.root, "GAME_DESIGN.md"), "7.2 Bosses")):
        ff7, cameo = plain(r.get("FF7 boss", "")), plain(r.get("Cameo", ""))
        hit = [w for w in whos if w.ff7.lower() in ff7.lower() or (w.name.lower() in cameo.lower() and len(w.name) > 3)]
        assets = [{"id": f"{w.key}/battle/{b.model}", "kind": "battle-model", "title": f"{w.name}: {b.label}"}
                  for w in hit for b in w.battle if b.model.startswith("ENEMY")]
        keys = [w.key for w in hit]
        rows.append({"ff7": ff7, "where": plain(r.get("Where", "")), "cameo": cameo, "joke": plain(r.get("The joke / mechanic", "")),
                     "keys": keys, "assets": assets, "ingame": "(in game)" in r.get("Cameo", ""),
                     "ideas": c.refs(*[f"boss:{k}" for k in keys])})
    return {"rows": rows}


# -- Material, Bits, Stuff ----------------------------------------------------------------------------------------

TABLES = {"peeve": ("Coupons", 23, 15), "bit": ("Bits", 18, 10), "command": ("Commands", 17, 9),
          "item": ("Battle Stuff", 19, 11), "cameo": ("Cameo banners", 26, None)}


def sec_material(c: Ctx) -> dict:
    data = tomllib.loads((c.mod / "text" / "peeves.toml").read_text(encoding="utf-8"))
    rows = []
    for table, (label, name_section, help_section) in TABLES.items():
        names = kernel_names(c.mod, name_section)
        help_lines = kernel_names(c.mod, help_section) if help_section else {}
        for n, r in sorted((data.get(table) or {}).items(), key=lambda kv: int(kv[0])):
            keep = r.get("keep", "")
            rows.append({"table": label, "n": int(n), "ff7": r.get("ff7", ""), "name": names.get(int(n), r.get("name", "")),
                         "help": help_lines.get(int(n), r.get("help", "")), "visual": r.get("visual", ""), "alt": r.get("alt", []), "keep": keep, "cond": r.get("cond", []),
                         "flagged": "flagged" in keep, "ideas": c.refs(f"item:{n}") if table == "item" else []})
    text = (c.mod / "cast.toml").read_text(encoding="utf-8")
    tomllib.loads(text)                              # a cast sheet that doesn't parse is an error here too
    groups = cast_groups(text)
    stuff = []
    for heading, pairs in groups.items():
        if heading.startswith(("Stat items", "Everything else", "The currency")):
            for ff7, name, note in pairs:
                stuff.append({"table": "Stuff names (cast sheet)", "n": None, "ff7": ff7, "name": name, "help": note,
                              "alt": [], "keep": "", "cond": [], "flagged": False, "ideas": []})
    return {"term": data.get("term", {}), "categories": data.get("category", {}), "rows": rows + stuff}


# -- movies -----------------------------------------------------------------------------------------------------

def sec_movies(c: Ctx) -> dict:
    sb = c.mod / "movies" / "storyboard"
    kf = c.mod / "concept" / "briefs" / "keyframes"
    cine = c.mod / "movies" / "cine"
    names = sorted({p.stem for p in sb.glob("*.md")} if sb.is_dir() else set())
    counts: dict[str, int] = {}
    for p in kf.glob("KF-*.toml") if kf.is_dir() else []:
        m = re.match(r"^KF-(.+)-\d+$", p.stem)
        if m:
            counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    rows = []
    for n in names:
        cuts = sorted(p.stem for p in (cine / n).glob("*.py")) if (cine / n).is_dir() else []
        has_cine = (cine / n).is_dir()
        spec = (c.mod / "movies" / f"{n}.toml").exists()
        state = "cine" if has_cine else "spec" if spec else "not started" if counts.get(n) else "keeps FF7's"
        rows.append({"name": n, "keyframes": counts.get(n, 0), "cine": has_cine, "cuts": len(cuts), "spec": spec,
                     "state": state, "ideas": c.refs(f"movie:{n}")})
    return {"rows": rows}


SECTIONS = {
    "cast": (sec_cast, ["mod/cast.toml", "docs/GAME_DESIGN.md §3 §4 §6 §7.4", "fs7.review", "mod/movies/cast"]),
    "statuses": (sec_statuses, ["mod/text/conditions.toml", "docs/GAME_DESIGN.md §5", "mod/text/peeves.toml"]),
    "snaps": (sec_snaps, ["mod/ideas/snaps.toml", "mod/text/kernel/18-magic-names.txt", "mod/limits/*.toml", "out/*/snaps"]),
    "cameos": (sec_cameos, ["fs7.summons", "mod/summons/*.toml", "mod/text/kernel", "docs/GAME_DESIGN.md §7.1", "out/*/cameos"]),
    "bosses": (sec_bosses, ["docs/GAME_DESIGN.md §7.2", "fs7.review"]),
    "material": (sec_material, ["mod/text/peeves.toml", "mod/text/kernel", "mod/cast.toml"]),
    "movies": (sec_movies, ["mod/movies/storyboard", "mod/concept/briefs/keyframes", "mod/movies/cine", "mod/movies/*.toml"]),
}


def design(mod: Path | None = None, root: Path | None = None, inbox: Path | None = None) -> dict:
    c = Ctx(mod or config.MOD, root or config.ROOT, inbox)
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "sections": {}, "ideas_error": c.ideas_error}
    for name, (fn, sources) in SECTIONS.items():
        try:
            out["sections"][name] = {"sources": sources, **fn(c)}
        except Exception as e:                         # a broken source shows here, it doesn't blank the tab
            out["sections"][name] = {"sources": sources, "error": f"{type(e).__name__}: {e}"}
    return out


def ideas_board(mod: Path | None = None, inbox: Path | None = None) -> dict:
    try:
        m = ideas.merged(mod, inbox)
    except Exception as e:
        return {"error": str(e), "ideas": [], "kinds": ideas.KINDS, "statuses": ideas.STATUSES}
    about = {}
    for p in ideas.files(mod):
        try:
            a = ideas.read_file(p).get("about") or {}
        except ideas.IdeasError:
            continue
        if a.get("note"):
            about[p.name] = a["note"]
    return {"ideas": m["ideas"], "pending": m["pending"], "unknown": len(m["unknown"]), "about": about,
            "kinds": ideas.KINDS, "statuses": ideas.STATUSES, "inbox": str(ideas.inbox_dir())}


def add_routes(app: web.Application, S) -> None:
    async def blocking(fn, *a, limit: float = 60):
        return await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, fn, *a), limit)

    async def get_design(request):
        s = S(request)
        try:
            data = await blocking(design, s.mod)
        except asyncio.TimeoutError:
            return web.json_response({"error": "timed out reading the sources (is the NAS slow?)"}, status=503)
        resp = web.json_response(data)
        resp.enable_compression()
        return resp

    async def get_ideas(request):
        s = S(request)
        try:
            data = await blocking(ideas_board, s.mod)
        except asyncio.TimeoutError:
            return web.json_response({"error": "timed out reading the inbox (is the NAS slow?)"}, status=503)
        from .board import who_from_headers
        data["who"] = who_from_headers(request)
        resp = web.json_response(data)
        resp.enable_compression()
        return resp

    async def post_idea(request):
        from .board import who_from_headers
        s = S(request)
        iid = request.match_info["id"]
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="want JSON") from None
        try:
            known = {i["id"] for i in ideas.load(s.mod)}
        except ideas.IdeasError as e:
            raise web.HTTPConflict(text=str(e)) from None
        if iid not in known:
            raise web.HTTPNotFound(text=f"no idea {iid}")
        who = who_from_headers(request) or str(body.get("who") or "")
        try:
            ev = ideas.add_event(iid, str(body.get("action", "")), who=who, text=str(body.get("text") or ""),
                                 option=str(body.get("option") or ""), status=str(body.get("status") or ""))
        except ideas.IdeasError as e:
            raise web.HTTPBadRequest(text=str(e)) from None
        return web.json_response(ev)

    r = app.router
    r.add_get("/api/design", get_design)
    r.add_get("/api/ideas", get_ideas)
    r.add_post("/api/ideas/{id}", post_idea)

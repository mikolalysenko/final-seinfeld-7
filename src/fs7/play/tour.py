"""The Playtest tour (T291): the play page's first tab, one entry per new
thing to look at in a build, each a cached scene state that loads at once.

    uv run python -m fs7.play.tour list  [--build main]     # the tour, ready (*) or not, and why not
    uv run python -m fs7.play.tour warm  [--build main]     # make every entry's state (one emulator process)
    uv run python -m fs7.play.tour verify [--build main] [--url URL]   # play every entry in a play server, keep a frame
    uv run python -m fs7.play.tour sheet [--build main]     # contact sheet of every entry (review card, <=1600 px)
    uv run python -m fs7.play.tour export [--build main] [--out DIR]   # every prepared state + manifest.json

It is not a scene system of its own: every entry is a scene id of the scene
library (fs7.play.library) on some disc of a build, cached the same way.

* **Scenario files tagged ``playtest``** (tests/scenarios/) bring their cases,
  shown as the file's ``[playtest]`` table says::

      tags = ["summons", "battle", "playtest"]
      [playtest]
      group = "Cameos"                       # a tour section (GROUPS orders the known ones)
      title = "{summon.cameo} ({summon.ff7})" # filled with the case's variables
      note = "Jerry's turn: Cameo, then pick it"
      steps = 2                              # steps to run before handing over (default: play_from)
      cases = ["shiva", "ifrit"]             # default: every case, in this order
      order = 10                             # within the group
      build = "demo"                         # a build of its own (default: the build picked on the page)
      disc = 1
      [playtest.broken]                      # cases that don't work yet, and why (shown, not hidden)
      ifrit = "the effect hangs at frame 300 (T999)"
      [playtest.wip]                         # cases to review but not feature: last in the group, "work in progress"
      knights = "too strong and unpolished"

  Per case, a ``[[case]]`` table's ``playtest_title``, ``playtest_steps`` and
  ``playtest_group`` win over the table's.
* **The intro**: ``movie:OPENINGE``, a few seconds before New Game plays it.
* **Re-made movies**: every movie the build replaces (its manifest's MOVIE/
  changes; mod/movies/ when there is no manifest), as ``movie:NAME`` scenes
  on the disc whose field plays it. One no field script plays (the ending's
  own player), or that fs7.moviescene never reached headless, is listed as
  not working with why.
* **Party leads**: Wall Market's item shop (MKT_IA), where all nine can walk,
  once per leader (``warp:MKT_IA`` cached per leader).

An entry that failed to build on this build says why (the library keeps a
.error next to the cache); Play still tries again.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from .. import config
from . import library as LIB

INTRO = "OPENINGE"
LEADS_MAP = "MKT_IA"
GROUPS = ["Demo disc", "Intro", "Cameos", "Conditions", "Kramer", "Party leads", "Re-made movies"]
TABLE_KEYS = {"group", "title", "note", "steps", "cases", "order", "build", "disc", "broken", "wip"}
NOT_A_FIELD_MOVIE = {
    "ENDING2E": "the ending's own player starts it after the last battle, not a field script: "
                "python -m fs7.emu.ending reaches it (~9,500 frames); no play scene yet",
}


def validate_table(t, tagged: bool) -> list[str]:
    """Problems with a scenario file's [playtest] table (fs7.scenario.validate calls this)."""
    if not isinstance(t, dict):
        return ["playtest: must be a table"]
    out = [f"playtest: unknown key {k!r} ({', '.join(sorted(TABLE_KEYS))})" for k in t if k not in TABLE_KEYS]
    if not tagged:
        out.append('playtest: the file also needs the "playtest" tag')
    if "steps" in t and not (isinstance(t["steps"], int) and t["steps"] >= 0):
        out.append("playtest.steps: a number of steps")
    if "cases" in t and not (isinstance(t["cases"], list) and all(isinstance(c, str) for c in t["cases"])):
        out.append("playtest.cases: a list of case names")
    for k in ("broken", "wip"):
        if k in t and not isinstance(t[k], dict):
            out.append(f"playtest.{k}: a table of case = why")
    if "disc" in t and t["disc"] not in (1, 2, 3):
        out.append("playtest.disc: 1, 2 or 3")
    return out


def _entry(**kw) -> dict:
    e = {"group": "", "title": "", "note": "", "scene": "", "build": None, "disc": 1, "leader": None,
         "order": 0, "broken": None, "wip": False}
    e.update(kw)
    e["id"] = LIB.slug(f"{e['build'] or ''}-{e['scene']}-{e['leader'] or ''}")
    return e


# -- the entries -----------------------------------------------------------------------------

def scenario_entries(image: Path | None) -> list[dict]:
    """Cases of the scenario files tagged "playtest"."""
    from .. import scenario as SC
    out = []
    for n in SC.names():
        try:
            s = SC.load(n)
        except Exception:         # noqa: BLE001 (a broken file is the scene library's to show)
            continue
        if "playtest" not in [str(t) for t in s.data.get("tags", [])]:
            continue
        t = s.data.get("playtest", {})
        try:
            cases = SC.case_list(s, image)
        except Exception as e:    # noqa: BLE001 (generated cases read the disc)
            out.append(_entry(group=t.get("group", "Playtest"), title=s.title, scene=f"scenario:{n}",
                              broken=f"its cases: {e}", order=int(t.get("order", 0))))
            continue
        want = t.get("cases")
        steps = t.get("steps")
        broken = t.get("broken", {})
        wip = t.get("wip", {})
        top_about = s.data.get("about", "").split("\n\n")[0]
        for i, (case, vars_) in enumerate(cases):
            if want is not None and case not in want:
                continue
            title = vars_.get("playtest_title") or vars_.get("title")
            if not title:
                title = SC.fill(t["title"], vars_) if t.get("title") else (f"{s.title}: {case}" if case else s.title)
            at = vars_.get("playtest_steps", steps)
            scene = f"scenario:{n}" + (f"/{case}" if case else "") + (f"@{at}" if at is not None else "")
            rank = (want.index(case) if want is not None else i) + (900 if case in wip else 0)   # wip: last
            note_vars = {"about": top_about, **vars_}
            note = SC.fill(t.get("note", ""), note_vars) or top_about
            if case in wip:
                title, note = f"{title} (work in progress)", f"work in progress: {wip[case]}. {note}"
            out.append(_entry(group=vars_.get("playtest_group") or t.get("group", "Playtest"), title=str(title), scene=scene,
                              note=note, wip=case in wip,
                              build=t.get("build"), disc=int(t.get("disc", 1)),
                              order=int(t.get("order", 0)) * 1000 + rank, broken=broken.get(case)))
    return out


def remade_movies(build: str | None = None, rows: list[dict] | None = None) -> list[str]:
    """Movies the build replaces: MOVIE/ changes in its manifests (every disc),
    else the movies mod/movies/ re-makes (a spec or cine cuts). `rows`: a
    `LIB.builds()` listing to use."""
    data = LIB._movie_data()
    known = set(data["movies"])          # debug_only too: ENDING2E has no field play (shown as not working)
    names: set[str] = set()
    try:
        b = next((x for x in (LIB.builds() if rows is None else rows) if x["name"] == (build or "main")), None)
    except OSError:
        b = None
    for cue in (b or {}).get("discs", {}).values():
        meta = Path(cue).with_suffix(".json")
        try:
            changes = json.loads(meta.read_text()).get("changes", []) if meta.exists() else []
        except (OSError, ValueError):
            changes = []
        for c in changes:
            m = re.fullmatch(r"MOVIE/([A-Z0-9_]+)\.(MOV|STR|BIN)", str(c.get("path", "")))
            if m and m.group(1) in known:
                names.add(m.group(1))
    if not names:
        mov = config.MOD / "movies"
        names = {p.stem for p in mov.glob("*.toml") if p.stem in known} | \
                {p.name for p in (mov / "cine").iterdir() if p.is_dir() and p.name in known} if mov.exists() else set()
    return sorted(names)


def movie_entries(build: str | None = None, rows: list[dict] | None = None) -> list[dict]:
    """The intro and every re-made movie, each on the disc a field plays it."""
    data = LIB._movie_data()
    reached = {d: {p.stem[6:].upper() for p in (config.WORK / "scenes" / f"disc{d}").glob("movie-*.json")}
               for d in (1, 2, 3) if (config.WORK / "scenes" / f"disc{d}").exists()}
    out = []
    names = remade_movies(build, rows)
    if INTRO not in names:
        names = [INTRO] + names
    for name in names:
        plays = [p for p in data["plays"] if p["movie"] == name and not p["debug"]]
        discs = sorted({d for p in plays for d in p["discs"]}) or \
            sorted(int(k) for k in data["movies"].get(name, {}).get("ids", {}))   # no field plays it: its disc
        tested = [d for d in discs if name in reached.get(d, set())]
        disc = (tested or discs or [1])[0]
        where = next((p for p in plays if disc in p["discs"]), None)
        broken = None
        if not plays:
            broken = NOT_A_FIELD_MOVIE.get(name, "no field script plays it (fs7 movie hooks)")
        elif not tested:
            broken = ("fs7.moviescene has not reached it headless: its field wants walking or talking first "
                      "(T082/T105); built on first play, which may fail")
        intro = name == INTRO
        out.append(_entry(group="Intro" if intro else "Re-made movies",
                          title="Intro: OPENINGE, from New Game" if intro else f"{name}"
                          + (f" ({where['map']}, disc {disc})" if where else f" (disc {disc})"),
                          note=(f"{LIB.LEAD:g} s before {where['map']} plays it; press ○ through any lines and it follows"
                                if where else ""),
                          scene=f"movie:{name}", disc=disc, order=0 if intro else len(out), broken=broken))
    return out


def lead_entries(image: Path | None) -> list[dict]:
    """Each of the nine walking Wall Market's item shop."""
    chars = LIB.characters(image) if image else []
    out = []
    for c in chars:
        out.append(_entry(group="Party leads", title=f"{LIB.char_label(c)} leads ({LEADS_MAP})",
                          note="Wall Market's item shop: every party member has a player entity here",
                          scene=f"warp:{LEADS_MAP}", leader=c["ff7"], order=c["id"]))
    return out


def entries(build: str = "main") -> list[dict]:
    """The whole tour for `build` (the page's picked build): entries in
    order, each with the cue it plays on. One `LIB.builds()` listing serves
    every entry: each listing walks all of out/ on the NAS (about a second
    with 150 builds), and one per entry took the tour past the page's 60 s
    wait (T481)."""
    try:
        listing = LIB.builds()
    except OSError:
        listing = []
    try:
        image1 = LIB.resolve_build(build, 1, listing)
    except LIB.SceneError:
        image1 = None
    rows = scenario_entries(image1) + movie_entries(build, listing) + lead_entries(image1)
    for e in rows:
        b = e["build"] or build
        try:
            e["image"] = str(LIB.resolve_build(b, e["disc"], listing))
        except LIB.SceneError as err:
            e["image"] = None
            e["broken"] = e["broken"] or str(err)
        e["build"] = b
    rank = {g: i for i, g in enumerate(GROUPS)}
    rows.sort(key=lambda e: (rank.get(e["group"], len(GROUPS)), e["group"], e["order"], e["title"]))
    return rows


def status(rows: list[dict]) -> list[dict]:
    """Add cached / thumb / error (this build's cache) to each entry."""
    keys: dict[str, str | None] = {}
    for e in rows:
        e["cached"], e["thumb"], e["error"] = False, None, None
        if not e.get("image"):
            continue
        if e["image"] not in keys:
            keys[e["image"]] = LIB.image_key_or_none(Path(e["image"]))
        key = keys[e["image"]]
        if not key:
            continue
        from ..scenario import CACHE
        name = LIB.cache_name(e["scene"], e["leader"])
        p = CACHE / key / f"{name}.state"
        if p.exists():
            e["cached"] = True
            e["thumb"] = f"cache/{key}/{name}.jpg"
            try:
                e["seconds"] = json.loads(p.with_suffix(".json").read_text()).get("seconds")
            except (OSError, ValueError):
                pass
        else:
            e["error"] = LIB.cached_error(Path(e["image"]), e["scene"], e["leader"])
    return rows


def tour(build: str = "main") -> dict:
    rows = status(entries(build))
    return {"build": build, "entries": rows, "ready": sum(e["cached"] for e in rows), "count": len(rows)}


# -- warming and the contact sheet ------------------------------------------------------------

def warm(build: str = "main", log=print, only: list[str] | None = None, again: bool = False) -> dict:
    """Make every uncached tour entry's state, disc by disc, in this process
    (one emulator: the core starts once per process)."""
    from ..emu.boot import Machine
    rows = status(entries(build))
    todo = [e for e in rows if e.get("image") and (again or not e["cached"]) and (not only or e["id"] in only)]
    by_image: dict[str, list] = {}
    for e in todo:
        by_image.setdefault(e["image"], []).append((e["scene"], e["leader"]) if e["leader"] else e["scene"])
    out: dict = {}
    if not todo:
        log("every tour entry is ready")
        return out
    m = Machine(Path(next(iter(by_image))))
    try:
        for image, ids in by_image.items():
            log(f"{image}: {len(ids)} entries")
            out.update(LIB.warm(Path(image), ids, log=log, machine=m))
    finally:
        m.close()
    return out


def verify_dir(build: str) -> Path:
    return config.OUT / build / "shots" / "playtest" / "verify"


async def _verify(url: str, rows: list[dict], out: Path, log) -> list[dict]:
    """Load each entry in the play server at `url` as the page does (the scene command), let it play
    (a movie: until its frame counter has run ~2 s), and keep the last streamed frame."""
    import asyncio
    import io
    from aiohttp import ClientSession, WSMsgType
    from PIL import Image, ImageStat
    results = []
    async with ClientSession() as http:
        ws = await http.ws_connect(url.rstrip("/") + "/ws", max_msg_size=1 << 24)
        state = {"frame": None, "status": {}, "events": []}

        async def reader():
            async for msg in ws:
                if msg.type == WSMsgType.BINARY and msg.data[:1] == b"\x01":
                    state["frame"] = msg.data[1:]
                elif msg.type == WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    if m["type"] == "status":
                        state["status"] = m
                    elif m["type"] in ("scene_loaded", "error"):
                        state["events"].append(m)
        task = asyncio.create_task(reader())
        await ws.send_json({"type": "client", "quality": 85, "fps_div": 1, "audio": False})
        try:
            for i, e in enumerate(rows, 1):
                t0 = time.time()
                state["events"].clear()
                await ws.send_json({"type": "cmd", "cmd": "scene", "id": e["scene"], "image": e["image"],
                                    **({"leader": e["leader"]} if e["leader"] else {})})
                ev = None
                while time.time() - t0 < 300 and ev is None:
                    await asyncio.sleep(0.2)
                    ev = next((x for x in state["events"] if x["type"] == "error" or x.get("id") == e["scene"]), None)
                row = {"id": e["id"], "scene": e["scene"], "leader": e["leader"], "title": e["title"],
                       "load_seconds": round(time.time() - t0, 1), "cached": bool(ev and ev.get("cached"))}
                if ev is None or ev["type"] == "error":
                    row["error"] = (ev or {}).get("message", "no answer in 5 min")
                else:
                    t1 = time.time()
                    if e["scene"].startswith("movie:"):                 # the movie: until it has played ~2 s
                        start = None
                        pressed = False
                        while time.time() - t1 < 60:
                            await asyncio.sleep(0.25)
                            g = (state["status"].get("game") or {})
                            if g.get("request") == "movie" and start is None:
                                start = time.time()
                                if pressed:                              # stop pressing (a macro runs at max speed)
                                    await ws.send_json({"type": "cmd", "cmd": "macro", "buttons": 0, "frames": 1})
                            if start is None and not pressed and time.time() - t1 > 6:
                                # still no movie: lines to press through, as fs7.moviescene does (Circle every 24 frames)
                                await ws.send_json({"type": "cmd", "cmd": "macro", "buttons": 1 << 8, "on": 4, "off": 20,
                                                    "frames": 60 * 120})
                                pressed = True
                            if start and time.time() - start > 2.5:
                                break
                        row["movie_started"] = start is not None
                    else:
                        await asyncio.sleep(1.5)
                    st = state["status"]
                    row["game"] = st.get("game")
                    row["player"] = (st.get("player") or {}).get("char")
                    row["in_battle"] = bool(st.get("battle"))
                    if state["frame"]:
                        img = Image.open(io.BytesIO(state["frame"])).convert("RGB")
                        img.save(out / f"{e['id']}.jpg", quality=90)
                        row["brightness"] = round(ImageStat.Stat(img.convert("L")).mean[0], 1)
                results.append(row)
                log(f"[{i}/{len(rows)}] {e['title']}: " + (f"ERROR {row['error']}" if "error" in row else
                    f"{row['load_seconds']} s{' (cached)' if row['cached'] else ''}, brightness {row.get('brightness')}, "
                    f"{(row.get('game') or {}).get('module')}"))
        finally:
            task.cancel()
            await ws.close()
    return results


def verify(build: str = "main", url: str | None = None, log=print, only: list[str] | None = None) -> list[dict]:
    """Play every tour entry in a play server (a throwaway one unless `url`), keep each one's frame in
    out/<build>/shots/playtest/verify/ (+ verify.json); the sheet uses those frames."""
    import asyncio
    rows = [e for e in status(entries(build)) if e.get("image") and (not only or e["id"] in only)]
    out = verify_dir(build)
    out.mkdir(parents=True, exist_ok=True)
    proc = None
    if url is None:
        from .smoke import start_server
        proc, port = start_server("play-tour-verify.log")
        url = f"http://127.0.0.1:{port}/"
    try:
        res = asyncio.run(_verify(url, rows, out, log))
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(10)
    old = {}
    if only and (out / "verify.json").exists():
        old = {r["id"]: r for r in json.loads((out / "verify.json").read_text())}
    old.update({r["id"]: r for r in res})
    (out / "verify.json").write_text(json.dumps(list(old.values()), indent=1))
    return res


def sheet(build: str = "main", dest: Path | None = None, cols: int = 8) -> Path:
    """A contact sheet of every tour entry, each labelled, at most 1600 px
    either way: the review card of a tour. The frame is the one `verify`
    kept after playing the entry in a play server, else the cached state's
    hand-over frame."""
    from PIL import Image, ImageDraw
    from ..scenario import CACHE
    rows = status(entries(build))
    n = len(rows)
    cols = max(cols, -(-n // 7))                    # at most ~7 rows, so the card stays within 1600 px both ways
    cell_w = min(320, 1600 // cols)
    cell_h, text_h = cell_w * 3 // 4, 26
    sheet_img = Image.new("RGB", (cols * cell_w, ((n + cols - 1) // cols) * (cell_h + text_h)), (20, 17, 15))
    d = ImageDraw.Draw(sheet_img)
    for i, e in enumerate(rows):
        x, y = (i % cols) * cell_w, (i // cols) * (cell_h + text_h)
        thumb = None
        seen = verify_dir(build) / f"{e['id']}.jpg"
        if seen.exists():
            thumb = Image.open(seen).convert("RGB").resize((cell_w - 4, cell_h - 4))
        elif e["cached"] and e["thumb"]:
            key, name = e["thumb"].split("/")[1:3]
            full = CACHE / key / name.replace(".jpg", "-full.jpg")
            p = full if full.exists() else CACHE / key / name
            if p.exists():
                thumb = Image.open(p).convert("RGB").resize((cell_w - 4, cell_h - 4))
        if thumb:
            sheet_img.paste(thumb, (x + 2, y + 2))
        else:
            d.rectangle([x + 2, y + 2, x + cell_w - 3, y + cell_h - 3], outline=(160, 60, 50))
            d.text((x + 10, y + cell_h // 2 - 10), "NOT WORKING" if (e["broken"] or e["error"]) else "not built",
                   fill=(230, 120, 100))
            why = (e["error"] or e["broken"] or "")[:120]
            w = max(10, cell_w // 7)
            for k in range(0, min(len(why), w * 5), w):
                d.text((x + 6, y + cell_h // 2 + 6 + k // w * 12), why[k:k + w], fill=(200, 180, 170))
        d.text((x + 4, y + cell_h + 1), f"{e['group'][:14]} · d{e['disc']}", fill=(180, 160, 140))
        d.text((x + 4, y + cell_h + 13), e["title"][:cell_w // 6], fill=(250, 240, 230))
    dest = dest or (config.OUT / build / "shots" / "playtest" / "tour-sheet.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet_img.save(dest)
    return dest


def core_facts() -> dict:
    """The emulator core that makes the states (sources.lock.json's pin, the built library's size and date)."""
    out: dict = {"core": "PCSX ReARMed (libretro)", "bios": "scph5501.bin (SCPH-5501, NTSC-U; not included)"}
    try:
        lock = json.loads((config.ROOT / "sources.lock.json").read_text())
        pin = next(s for s in lock["sources"] if s["name"].startswith("PCSX ReARMed"))
        out |= {"commit": pin.get("commit"), "url": pin.get("url")}
    except (OSError, ValueError, StopIteration, KeyError):
        pass
    try:
        from ..emu.boot import CORE_OPTIONS, core_path
        p = core_path()
        if p:
            out |= {"library": p.name, "built": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                    "bytes": p.stat().st_size}
        out["options"] = dict(CORE_OPTIONS) if isinstance(CORE_OPTIONS, dict) else CORE_OPTIONS
    except Exception:          # noqa: BLE001 (facts only)
        pass
    return out


def export(build: str = "main", dest: Path | None = None) -> Path:
    """Copy every prepared tour state of `build` into one folder, with what each is: `<id>.state`
    (a libretro save state of the core in manifest.json, made on the disc image it names),
    `<id>.jpg` (its hand-over frame) and manifest.json. These are emulator save states, not
    memory-card saves: they load in the same core (same commit, same BIOS) on the same build."""
    import shutil
    from ..scenario import CACHE
    rows = status(entries(build))
    dest = dest or (config.OUT / build / "playtest-states")
    dest.mkdir(parents=True, exist_ok=True)
    items = []
    for e in rows:
        if not e["cached"]:
            items.append({k: e.get(k) for k in ("id", "title", "group", "scene", "leader", "disc")}
                         | {"state": None, "why": e.get("error") or e.get("broken") or "not prepared"})
            continue
        key, name = e["thumb"].split("/")[1:3]
        src = CACHE / key / name.replace(".jpg", ".state")
        shutil.copyfile(src, dest / f"{e['id']}.state")
        full = CACHE / key / name.replace(".jpg", "-full.jpg")
        if full.exists():
            shutil.copyfile(full, dest / f"{e['id']}.jpg")
        image = Path(e["image"])
        meta = image.with_suffix(".json")
        commit = None
        try:
            commit = json.loads(meta.read_text()).get("commit")
        except (OSError, ValueError):
            pass
        items.append({k: e.get(k) for k in ("id", "title", "group", "note", "scene", "leader", "disc", "build")}
                     | {"state": f"{e['id']}.state", "frame": f"{e['id']}.jpg" if full.exists() else None,
                        "image": image.name, "build_key": key, "build_commit": commit, "wip": e.get("wip", False)})
    manifest = {"build": build, "exported": time.strftime("%Y-%m-%d %H:%M:%S"), "core": core_facts(),
                "format": "libretro serialize() blob of the core below (retro_serialize); load with retro_unserialize "
                          "after loading the same disc image",
                "entries": items}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return dest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.play.tour", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("action", choices=["list", "warm", "verify", "sheet", "export"])
    p.add_argument("--url", help="verify: a running play server (default: start a throwaway one)")
    p.add_argument("--build", default="main", help="a build name from `python -m fs7.play.library builds`")
    p.add_argument("--again", action="store_true", help="warm: rebuild entries that are cached already")
    p.add_argument("--out", help="sheet/export: where to write it")
    p.add_argument("ids", nargs="*", help="warm: only these tour entry ids")
    a = p.parse_args(argv)
    if a.action == "list":
        t = tour(a.build)
        for e in t["entries"]:
            mark = "*" if e["cached"] else ("x" if e["broken"] or e["error"] else " ")
            print(f"  {mark} {e['group'][:14]:14} d{e['disc']} {e['scene'] + (' +' + e['leader'] if e['leader'] else ''):44} "
                  f"{e['title']}" + (f"\n        not working: {e['error'] or e['broken']}" if not e["cached"] and (e["error"] or e["broken"]) else ""))
        print(f"{t['ready']}/{t['count']} ready on {a.build}")
        return 0
    if a.action == "verify":
        res = verify(a.build, a.url, only=a.ids or None)
        bad = [r for r in res if "error" in r]
        print(f"{len(res) - len(bad)} played, {len(bad)} failed" + "".join(f"\n  {r['title']}: {r['error']}" for r in bad))
        return 1 if bad else 0
    if a.action == "sheet":
        print(sheet(a.build, Path(a.out) if a.out else None))
        return 0
    if a.action == "export":
        d = export(a.build, Path(a.out) if a.out else None)
        m = json.loads((d / "manifest.json").read_text())
        print(f"{sum(1 for e in m['entries'] if e['state'])} states -> {d} (core {m['core'].get('commit', '?')[:7]})")
        return 0
    t0 = time.time()
    res = warm(a.build, only=a.ids or None, again=a.again)
    bad = [k for k, v in res.items() if isinstance(v, str)]
    print(f"{len(res) - len(bad)} built, {len(bad)} failed in {time.time() - t0:.0f} s" + (f": {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

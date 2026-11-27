"""The play server's scene library: every build, and every way into the game
it knows, with save states cached per build (T123).

    uv run python -m fs7.play.library builds                 # what the build picker lists
    uv run python -m fs7.play.library list  [--image CUE]    # the scenes of a build, cached or not
    uv run python -m fs7.play.library warm  [--image CUE] [ID ...]   # prebuild states (own process)

Scene ids (also the `scene=` of a play link, docs/PLAY.md):

* ``scenario:NAME[/CASE][@STEPS]`` a file in tests/scenarios/. Files tagged
  ``scene`` are story scenes, grouped by their ``chapter-N`` tag; their
  ``[[case]]`` tables are one scene each. Playing one runs its start, setup
  and first ``play_from`` steps (scene files: all steps when it is absent),
  the same code as `fs7 scenario run` (fs7.scenario.run_case, T081/T105).
  ``@STEPS`` runs that many steps instead (the Playtest tour, fs7.play.tour:
  e.g. a condition's STATUS column held open, a step past the file's play_from).
* ``movie:NAME`` a few seconds before a field movie plays (fs7.moviescene, T050).
* ``warp:FIELD[:ENTRY]`` a map by id or name, at one of its entry points
  (fs7 scenes: MAPJUMPs, section 5 gateways, walkmesh; T010), from the
  after-opening state.
* ``saved:DISC/ID`` a state someone saved from the play page
  ($FS7_WORK/scenes/discN/); loads as saved, on whatever build is loaded.
* ``report:DATE/ID`` the moment of a playtest report (fs7.play.report,
  $FS7_WORK/playtest/), on the build it was made on when that still exists.

A scene's state at hand-over is cached under
out/scenario-cache/<build key>/scene-<id>[-lead-<who>].state (+ .jpg, .json;
a scene that could not be built leaves a .error with why), next to the
scenario runner's start states: the build key (fs7.scenario.image_key:
size, mtime and manifest of the .bin) changes with every build, so a new
build rebuilds each scene on first use (or `warm`), and old builds' caches
are pruned with the scenario runner's.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from .. import config

LEAD = 3.0          # seconds before a movie that its scene starts
KINDS = ("scenario", "movie", "warp", "saved", "report")
DEMO = "demo"       # out/demo/: the demo disc (`make demo`), "Demo disc" in the build picker


class SceneError(ValueError):
    pass


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")[:80] or "scene"


def disc_of(image: Path | str) -> int:
    m = re.search(r"disc(\d)", Path(image).name)
    return int(m.group(1)) if m else 1


# -- builds ----------------------------------------------------------------------------------

_heads: tuple[float, dict[str, str]] = (0.0, {})


def branch_heads() -> dict[str, str]:
    """local branch -> short commit (cached 30 s)."""
    global _heads
    if time.time() - _heads[0] < 30:
        return _heads[1]
    heads = {}
    try:
        out = subprocess.run(["git", "-C", str(config.ROOT), "for-each-ref", "--format=%(refname:short) %(objectname:short)",
                              "refs/heads"], capture_output=True, text=True, timeout=10).stdout
        heads = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
    except (OSError, subprocess.SubprocessError):
        pass
    _heads = (time.time(), heads)
    return heads


def branch_of(folder: str) -> str:
    """out/ folder -> git branch (out/task-T123 holds task/T123's builds)."""
    m = re.fullmatch(r"task-(T\d+)", folder)
    return f"task/{m.group(1)}" if m else folder


def _build_cues(root: Path) -> list[Path]:
    """Find nested builds without traversing the unplayable state and try caches."""
    ignored = {"scenario-cache", "try"}

    def scan(folder: Path) -> list[Path]:
        cues = []
        for parent, dirs, files in os.walk(folder):
            dirs[:] = [name for name in dirs if name not in ignored]
            cues.extend(Path(parent) / name for name in files
                        if name.endswith(".cue") and not name.startswith("._"))
        return cues

    # Every branch has a separate output tree. A sequential network walk of
    # old art and capture archives can exceed the play server's NAS deadline.
    folders, cues = [], []
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if entry.name not in ignored:
                    folders.append(Path(entry.path))
            elif entry.name.endswith(".cue") and not entry.name.startswith("._"):
                cues.append(Path(entry.path))
    with ThreadPoolExecutor(max_workers=8) as workers:
        for branch in workers.map(scan, folders):
            cues.extend(branch)
    return sorted(cues)


def builds(name_filter: str | None = None) -> list[dict]:
    """Every playable image set: out/<branch>/ builds (main first, then the
    newest), then the original discs. Each: name, branch, discs {n: cue},
    built, commit, head (the branch's commit now, if the branch exists),
    key (disc 1's build key), cached (scene states for that key)."""
    from ..scenario import CACHE, image_key
    heads = branch_heads()
    rows = []
    groups: dict[str, dict] = {}
    if config.OUT.exists():
        if name_filter is None:
            cues = _build_cues(config.OUT)
        else:
            name = re.sub(r"^task/(T[0-9]+)$", r"task-\1", name_filter)
            folder = config.OUT if name == "out" else config.OUT / name
            if (not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_./-]*", name)
                    or not folder.resolve().is_relative_to(config.OUT.resolve()) or ".." in Path(name).parts):
                return []
            cues = sorted(c for c in folder.glob("*.cue") if not c.name.startswith("._"))
        for cue in cues:
            rel = cue.parent.relative_to(config.OUT)
            name = str(rel) if str(rel) != "." else "out"
            if not re.search(r"disc\d", cue.name):
                continue
            g = groups.setdefault(name, {"name": name, "kind": "demo" if name == DEMO else "build",
                                         "branch": branch_of(name), "discs": {}, "built": None, "commit": None,
                                         "label": "Demo disc" if name == DEMO else name})
            n = disc_of(cue)
            if n in g["discs"] and not cue.name.startswith("final-seinfeld-7"):
                continue
            g["discs"][n] = str(cue)
            meta = cue.with_suffix(".json")
            if meta.exists():
                try:
                    m = json.loads(meta.read_text())
                except ValueError:
                    m = {}
                if (m.get("built") or "") > (g["built"] or ""):
                    g["built"], g["commit"] = m.get("built"), m.get("commit")
    for g in groups.values():
        g["head"] = heads.get(g["branch"])
        first = Path(g["discs"][min(g["discs"])])
        try:
            g["key"] = image_key(first)
            d = CACHE / g["key"]
            g["cached"] = len(list(d.glob("scene-*.state"))) if d.exists() else 0
        except OSError:
            g["key"], g["cached"] = None, 0
        rows.append(g)
    rows.sort(key=lambda g: g["built"] or "", reverse=True)
    rows.sort(key=lambda g: (g["name"] != "main", g["name"] != DEMO))   # stable: main, the demo disc, then newest
    disc_dir = config.WORK / "disc"
    if name_filter in (None, "original") and disc_dir.exists():
        discs = {disc_of(c): str(c) for c in sorted(disc_dir.glob("ff7-disc*.cue")) if not c.name.startswith("._")}
        if discs:
            rows.append({"name": "original", "kind": "original", "branch": None, "discs": discs, "built": None,
                         "commit": None, "head": None, "key": None, "cached": 0, "label": "original"})
    return rows


def resolve_build(name: str, disc: int = 1, rows: list[dict] | None = None) -> Path:
    """A build name from the picker (main, task-T123, original, ...) -> the disc's cue.
    `rows`: a `builds()` listing to look in (it walks all of out/ on the NAS,
    about a second with 150 builds: resolve many names from one listing)."""
    for b in builds(name) if rows is None else rows:
        if b["name"] == name or b["branch"] == name:
            cue = b["discs"].get(disc) or b["discs"].get(str(disc))
            if not cue:
                raise SceneError(f"build {name} has no disc {disc} (discs {sorted(b['discs'])})")
            return Path(cue)
    raise SceneError(f"no build {name!r} (fs7 build writes out/<branch>/)")


def allowed_image(image: Path | str) -> bool:
    """A disc image the server may load: an existing .cue (builds, original
    discs, the server's own clones, tests' fakes)."""
    p = Path(image)
    return p.suffix == ".cue" and p.is_file()


# -- the catalogue ---------------------------------------------------------------------------

def _chapter(tags: list[str]) -> int | None:
    for t in tags:
        m = re.fullmatch(r"chapter-?(\d+)", str(t))
        if m:
            return int(m.group(1))
    return None


def scenario_scenes() -> list[dict]:
    """Story scenes (tagged "scene", one per case) and test scenarios (one
    entry each, with its cases) from tests/scenarios/."""
    from .. import scenario as SC
    out = []
    for n in SC.names():
        try:
            s = SC.load(n)
        except Exception as e:   # a broken file shows up with its error
            out.append({"id": f"scenario:{n}", "title": n, "group": "Test scenarios", "kind": "scenario",
                        "error": str(e), "cases": []})
            continue
        tags = [str(t) for t in s.data.get("tags", [])]
        steps = len(s.data.get("step", []))
        if "scene" in tags:
            ch = _chapter(tags)
            group = f"Chapter {ch}" if ch is not None else "Story scenes"
            cases = s.data.get("case") or [{}]
            for i, c in enumerate(cases):
                case = str(c.get("name") or i) if c else ""
                out.append({"id": f"scenario:{n}" + (f"/{case}" if case else ""), "kind": "scenario",
                            "title": c.get("title") or (f"{s.title}: {case}" if case else s.title),
                            "group": group, "chapter": ch, "note": c.get("about") or s.data.get("about", ""),
                            "steps": steps, "play_from": int(s.data.get("play_from", steps)), "order": i})
        else:
            try:
                cases = [c for c, _ in SC.case_list(s, None)]
            except Exception as e:   # generated cases read the base disc (NAS)
                cases = []
                out.append({"id": f"scenario:{n}", "title": n, "group": "Test scenarios", "kind": "scenario",
                            "error": f"cases: {e}", "cases": []})
                continue
            out.append({"id": f"scenario:{n}", "kind": "scenario", "title": s.title, "group": "Test scenarios",
                        "cases": cases if len(cases) > 1 or cases != [""] else [], "steps": steps,
                        "play_from": int(s.data.get("play_from", 0)), "note": s.data.get("about", "")})
    return sorted(out, key=lambda r: (r.get("chapter") is None, r.get("chapter") or 0, r["group"],
                                      r["id"].split("/")[0], r.get("order", 0)))


@lru_cache(maxsize=1)
def _movie_data() -> dict:
    from .. import fieldmovie as fm
    return fm.load()


def movie_scenes(disc: int) -> list[dict]:
    """The story movies a field plays on `disc` (fs7 movie hooks); `tested`
    = T050's fs7.moviescene reached it (its play-server scene exists)."""
    data = _movie_data()
    seen = set()
    out = []
    reached = {p.stem[6:].upper() for p in (config.WORK / "scenes" / f"disc{disc}").glob("movie-*.json")} \
        if (config.WORK / "scenes" / f"disc{disc}").exists() else set()
    for p in data["plays"]:
        if not p["movie"] or p["debug"] or disc not in p["discs"] or p["movie"] in seen:
            continue
        seen.add(p["movie"])
        out.append({"id": f"movie:{p['movie']}", "kind": "movie", "title": f"{p['movie']} ({p['map']})",
                    "group": "Movies", "tested": p["movie"] in reached,
                    "note": f"{LEAD:g} s before {p['map']} {p['entity_name']}.{p['script']} plays it"
                            + ("" if p["movie"] in reached else "; not reached headless yet (may need walking: T082/T105)")})
    return sorted(out, key=lambda r: (not r["tested"], r["id"]))


def saved_scenes(disc: int) -> list[dict]:
    d = config.WORK / "scenes" / f"disc{disc}"
    out = []
    if d.exists():
        for p in sorted(d.glob("*.json")):
            if p.name.startswith("._") or p.stem.startswith("movie-"):
                continue
            try:
                meta = json.loads(p.read_text())
            except ValueError:
                continue
            out.append({"id": f"saved:{disc}/{meta.get('id', p.stem)}", "kind": "saved", "title": meta.get("name", p.stem),
                        "group": "Saved", "note": meta.get("note", ""), "created": meta.get("created"),
                        "image": meta.get("image"), "build": meta.get("build"), "key": meta.get("key"),
                        "who": meta.get("who"), "thumb": f"scenes/{disc}/{meta.get('id', p.stem)}.jpg"})
    return sorted(out, key=lambda r: r.get("created") or "", reverse=True)


def image_key_or_none(image: Path) -> str | None:
    from ..scenario import image_key
    try:
        return image_key(Path(image))
    except OSError:
        return None


def cache_dir(image: Path) -> Path:
    from ..scenario import CACHE, image_key
    return CACHE / image_key(image)


def cache_name(scene_id: str, leader=None) -> str:
    return "scene-" + slug(scene_id) + (f"-lead-{slug(str(leader))}" if leader not in (None, "") else "")


def characters(image: Path) -> list[dict]:
    """The nine party members: id, FF7 name, the build's names for them."""
    try:
        from ..emu import names as N
        from ..emu.names import CHARACTERS
        shown = N.load(str(image)).shown.get("character", {})
        return [{"id": i, "ff7": c, "names": [n for n in shown.get(i, []) if n.lower() != c.replace("_", " ")][:2]}
                for i, c in enumerate(CHARACTERS)]
    except Exception:   # noqa: BLE001 (names are a nicety)
        return [{"id": i, "ff7": c, "names": []} for i, c in enumerate(["cloud", "barret", "tifa", "aeris", "red_xiii",
                                                                        "yuffie", "cait_sith", "vincent", "cid"])]


def char_label(c: dict) -> str:
    """"Jerry (Cloud)", as the page's leader picker writes it."""
    ff7 = c["ff7"].replace("_", " ").title()
    other = [n for n in c["names"] if n.replace("_", " ").lower() != ff7.lower()]
    mod = next((n for n in other if re.search(r"[A-Z]", n)), None) or (other[0].replace("_", " ").title() if other else "")
    return f"{mod} ({ff7})" if mod else ff7


def library(image: Path) -> dict:
    """The scene list for a build: chapters, test scenarios, movies, saved.
    Each scene says whether its state is cached for this build."""
    from ..scenario import image_key
    image = Path(image)
    disc = disc_of(image)
    key = image_key(image)
    d = cache_dir(image)
    cached = {p.stem: json.loads(p.with_suffix(".json").read_text()) if p.with_suffix(".json").exists() else {}
              for p in d.glob("scene-*.state")} if d.exists() else {}
    scenes = (scenario_scenes() if disc == 1 else []) + movie_scenes(disc) + saved_scenes(disc)
    chars = characters(image)
    for s in scenes:
        meta = cached.get(cache_name(s["id"]))
        s["cached"] = meta is not None
        if meta:
            s["seconds"] = meta.get("seconds")
            s["thumb"] = s.get("thumb") or f"cache/{key}/{cache_name(s['id'])}.jpg"
    return {"image": str(image), "disc": disc, "key": key, "scenes": scenes, "characters": chars}


# -- building states -------------------------------------------------------------------------

def parse_id(scene_id: str) -> tuple[str, str]:
    kind, _, rest = str(scene_id).partition(":")
    if kind not in KINDS or not rest:
        raise SceneError(f"scene id {scene_id!r}: use scenario:NAME[/CASE][@STEPS], movie:NAME, warp:FIELD[:ENTRY], saved:DISC/ID or report:DATE/ID")
    return kind, rest


def warp_target(rest: str, disc: int = 1) -> list[int]:
    """warp:FIELD[:ENTRY] (FIELD = id or map name) -> [field, x, y, triangle, direction]."""
    field, _, entry = rest.partition(":")
    path = config.WORK / f"scenes-disc{disc}.json"
    if not path.exists():
        from ..cli import main as cli
        cli(["scenes", "--disc", str(disc)])
    for f in json.loads(path.read_text())["fields"]:
        if str(f["id"]) == field or f["name"].upper() == field.upper():
            if not f["entries"]:
                raise SceneError(f"{f['name']} has no entry point")
            k = int(entry or 0)
            if not 0 <= k < len(f["entries"]):
                raise SceneError(f"{f['name']} has {len(f['entries'])} entry points (0-{len(f['entries']) - 1})")
            e = f["entries"][k]
            return [f["id"], e["x"], e["y"], e["triangle"], e["direction"]]
    raise SceneError(f"no map {field!r} on disc {disc}")


def saved_path(rest: str) -> Path:
    disc, _, sid = rest.partition("/")
    if not disc.isdigit() or not sid or slug(sid) != sid:
        raise SceneError(f"saved scene {rest!r}: use saved:DISC/ID")
    return config.WORK / "scenes" / f"disc{disc}" / f"{sid}.state"


def visible(m, limit: int = 600) -> int:
    """Run until the picture has faded in (big maps take ~400 frames after
    the jump); returns the frames it took."""
    start = m.frames
    while m.brightness() < 12 and m.frames - start < limit:
        m.run(4)
    return m.frames - start


def peek_frame(m, limit: int = 600):
    """A frame worth a thumbnail: run ahead until something is visible, then
    go back to where we were."""
    state = m.save_state()
    visible(m, limit)
    frame = m.frame.copy() if m.frame is not None else None
    m.load_state(state)
    return frame


def split_steps(rest: str) -> tuple[str, int | None]:
    """NAME[/CASE][@STEPS] -> (NAME[/CASE], STEPS or None)."""
    base, at, n = rest.partition("@")
    if not at:
        return rest, None
    if not n.isdigit():
        raise SceneError(f"scenario:{rest}: @STEPS must be a number of steps")
    return base, int(n)


def build_state(m, image: Path, scene_id: str, log=lambda s: None, leader=None) -> tuple[bytes, dict, object]:
    """Drive Machine `m` (headless, or attached to the play server's core) to
    `scene_id` on `image`; return its state, what to restore with it
    (toggles: battle toggles the scene's steps turned on) and a thumbnail
    frame. Map scenes are handed over once the picture has faded in. With
    `leader`, that party member walks the map (a warp: set before the jump;
    anything else: the map re-entered with them, fs7.emu.leader.switch)."""
    from ..emu import battle as B
    kind, rest = parse_id(scene_id)
    image = Path(image)
    info: dict = {"id": scene_id, "toggles": {}}
    t0, f0 = time.time(), m.frames
    if kind == "scenario":
        from .. import scenario as SC
        from ..emu import names as N
        rest, steps_at = split_steps(rest)
        name, _, case = rest.partition("/")
        s = SC.load(name)
        cases = dict(SC.case_list(s, image))
        if case not in cases:
            if case:
                raise SceneError(f"{name} has no case {case!r} ({', '.join(cases)})")
            case = next(iter(cases))
        steps = s.data.get("step", [])
        scene = "scene" in [str(t) for t in s.data.get("tags", [])]
        until = steps_at if steps_at is not None else int(s.data.get("play_from", len(steps) if scene else 0))
        outdir = config.WORK / "shots" / "scenarios"
        outdir.mkdir(parents=True, exist_ok=True)
        res = SC.run_case(m, image, s, case, cases[case], outdir, N.load(str(image)), until=until, log=log, checks=False)
        m.hooks.clear()
        if res.error:
            raise SceneError(f"{scene_id}: {res.error}")
        ran = [st for st in steps[:until] if isinstance(st, dict) and "battle" in st]
        info["toggles"] = {t: True for st in ran for t in B.TOGGLES if st.get(t)}
        info["title"] = s.title + (f" / {case}" if case else "")
        info["fade_in"] = visible(m)
    elif kind == "movie":
        from .. import moviescene as MS
        plays = [p for p in _movie_data()["plays"] if p["movie"] == rest.upper() and not p["debug"]
                 and disc_of(image) in p["discs"]]
        if not plays:
            raise SceneError(f"no story map plays {rest} on disc {disc_of(image)}")
        m.load(image)              # reach() starts from power-on
        state, ahead = MS.reach(m, plays[0], disc_of(image), lead=LEAD, log=log)
        m.load_state(state)
        m.run(1)
        info["title"] = f"{rest.upper()} ({plays[0]['map']}), {ahead / 60:.1f} s before it plays"
    elif kind == "warp":
        from .. import scenario as SC
        target = warp_target(rest, disc_of(image))
        SC.reach_start(m, image, {"from": "opening"}, log=log)
        if leader not in (None, ""):
            from ..emu import leader as LD
            LD.set_leader(m, leader, image=image)
        m.warp(*target, settle=60)
        info["title"] = f"warp {rest}" + (f", {leader} leading" if leader not in (None, "") else "")
        info["fade_in"] = visible(m)
    elif kind == "report":
        from . import report as RP
        try:
            p = RP.folder(rest) / "state.state"
        except ValueError as e:
            raise SceneError(str(e)) from None
        if not p.exists():
            raise SceneError(f"no playtest report {rest}")
        if Path(getattr(m, "image", "") or "").resolve() != image.resolve():
            m.load(image)
        m.load_state(p.read_bytes())
        m.run(1)
        info["title"] = f"report {rest}"
    else:
        p = saved_path(rest)
        if not p.exists():
            raise SceneError(f"no saved scene {rest}")
        if Path(getattr(m, "image", "") or "").resolve() != image.resolve():
            m.load(image)
        m.load_state(p.read_bytes())
        m.run(1)
    if leader not in (None, "") and kind != "warp":
        from ..emu import leader as LD
        LD.switch(m, leader, image=image)
        info["fade_in"] = visible(m)
    if leader not in (None, ""):
        info["leader"] = leader
    info["seconds"] = round(time.time() - t0, 2)
    info["frames"] = m.frames - f0
    return m.save_state(), info, peek_frame(m)


def cached(image: Path, scene_id: str, leader=None) -> tuple[bytes, dict] | None:
    d = cache_dir(Path(image))
    p = d / f"{cache_name(scene_id, leader)}.state"
    if not p.exists():
        return None
    meta = p.with_suffix(".json")
    return p.read_bytes(), (json.loads(meta.read_text()) if meta.exists() else {})


def store(image: Path, scene_id: str, state: bytes, info: dict, frame=None, leader=None) -> Path:
    """Write a scene's state (+ thumbnail, + info) into the build's cache, atomically."""
    from ..scenario import _prune_cache
    d = cache_dir(Path(image))
    if not d.exists():
        _prune_cache()
        d.mkdir(parents=True, exist_ok=True)
    base = d / cache_name(scene_id, leader)
    base.with_suffix(".error").unlink(missing_ok=True)
    tmp = base.with_suffix(".tmp")
    tmp.write_bytes(state)
    tmp.replace(base.with_suffix(".state"))
    if frame is not None:
        from PIL import Image
        img = Image.fromarray(frame)
        img.save(base.with_name(base.name + "-full.jpg"), quality=88)    # the tour's contact sheet
        img.thumbnail((160, 120))
        img.save(base.with_suffix(".jpg"), quality=80)
    base.with_suffix(".json").write_text(json.dumps({**info, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                     "image": str(image)}))
    return base.with_suffix(".state")


def store_error(image: Path, scene_id: str, error: str, leader=None) -> None:
    """Remember why a scene could not be built on this build (the tour shows it)."""
    try:
        d = cache_dir(Path(image))
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{cache_name(scene_id, leader)}.error").write_text(json.dumps(
            {"id": scene_id, "leader": leader, "error": str(error)[:600], "when": time.strftime("%Y-%m-%d %H:%M:%S")}))
    except OSError:
        pass


def cached_error(image: Path, scene_id: str, leader=None) -> str | None:
    try:
        p = cache_dir(Path(image)) / f"{cache_name(scene_id, leader)}.error"
        return json.loads(p.read_text()).get("error") if p.exists() else None
    except (OSError, ValueError):
        return None


def warm(image: Path, ids: list | None = None, log=print, machine=None) -> dict:
    """Build every uncached scenario and tested-movie scene of `image` (or
    `ids`: scene ids, or (id, leader) pairs for a scene with someone else
    leading) in this process. Returns {id or id+leader: seconds or error};
    a failure is also kept next to the cache (store_error)."""
    from ..emu.boot import Machine
    image = Path(image)
    lib = library(image)
    todo = ids or [s["id"] for s in lib["scenes"] if not s["cached"] and s["kind"] in ("scenario", "movie")
                   and (s["kind"] != "movie" or s.get("tested")) and s.get("group") != "Test scenarios"]
    out = {}
    m = machine or Machine(image)
    try:
        for i, item in enumerate(todo, 1):
            sid, who = (item if isinstance(item, (tuple, list)) else (item, None))
            key = sid + (f"+{who}" if who else "")
            t = time.time()
            try:
                state, info, frame = build_state(m, image, sid, leader=who)
                store(image, sid, state, info, frame, leader=who)
                out[key] = round(time.time() - t, 1)
                log(f"[{i}/{len(todo)}] {key}: {out[key]} s")
            except Exception as e:   # noqa: BLE001 (report and go on)
                out[key] = f"error: {e}"
                store_error(image, sid, f"{type(e).__name__}: {e}", leader=who)
                log(f"[{i}/{len(todo)}] {key}: {e}")
    finally:
        if machine is None:
            m.close()
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.play.library", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("action", choices=["builds", "list", "warm"])
    p.add_argument("ids", nargs="*", help="warm: scene ids (default: every uncached scene and tested movie)")
    p.add_argument("--image", help="a .cue (default: this branch's disc 1 build, else main's)")
    p.add_argument("--build", help="a build name from `builds` instead of --image")
    p.add_argument("--disc", type=int, default=1)
    a = p.parse_args(argv)
    if a.action == "builds":
        for b in builds():
            print(f"{b['name']:14} discs {','.join(map(str, sorted(b['discs'])))}  built {b['built'] or '-':19}  "
                  f"commit {b['commit'] or '-':8} head {b['head'] or '-':8} cached {b['cached']}")
        return 0
    if a.image:
        image = Path(a.image)
    else:
        from ..tasks import channel
        image = resolve_build(a.build or channel(), a.disc) if (a.build or (config.OUT / channel()).exists()) \
            else resolve_build("main", a.disc)
    if a.action == "list":
        lib = library(image)
        print(f"{image} (build key {lib['key']})")
        for s in lib["scenes"]:
            print(f"  {'*' if s['cached'] else ' '} {s['group'][:14]:14} {s['id']:40} {s['title']}")
        return 0
    res = warm(image, a.ids or None)
    bad = [k for k, v in res.items() if isinstance(v, str)]
    print(f"{len(res) - len(bad)} built, {len(bad)} failed" + (f": {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

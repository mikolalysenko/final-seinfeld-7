"""Watch and hear a movie in context: drive the emulator to the field script
that plays it, then record the picture and the game's own sound around it.

    uv run python -m fs7.moviescene EARITHDD                 # this branch's disc build
    uv run python -m fs7.moviescene EARITHDD --image work/disc/ff7-disc1.cue
    uv run python -m fs7.moviescene --try-all --disc 1        # which movies get reached

How (docs/FMV.md "Review in the emulator"): New Game, and in the ~200
frames MD1STIN idles before the opening, set the game moment the movie's
script tests (`moment == 669` for EARITHDD), warp to the map's first known
entry, then follow the route’s dialogue choices and button presses until
the field asks for the movie (request byte 3/4 with the movie id). The state
from `--lead` seconds before that is saved as a play-server scene
(`$FS7_WORK/scenes/discN/movie-<name>.*`; load it from the play page), and
the recording replays those exact inputs from that state: `<NAME>-scene.mp4` (30 fps) and `.wav`
(44.1 kHz, everything the game plays: the movie's XA track and the field's
sound effects and music) in out/<branch>/movies/.

This reaches movies whose script runs on its own once the moment is set
(map entry, a director's main loop, dialog). Ones that need the player to
walk somewhere, talk to someone or have an item time out (`--try-all` lists
them); start those from a save or the play server instead.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import struct
import subprocess
import sys
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import config
from . import fieldmovie as fm

FPS = 60                  # PCSX ReARMed NTSC frames per second
CIRCLE_EVERY = 24         # frames between Circle presses while waiting for the movie


def moment_for(guards: list[str]) -> int | None:
    """A game moment that satisfies the play's moment guards, if it has any."""
    lo, hi, eq = 0, 0xFFFF, None
    for g in guards:
        parts = g.split()
        if parts[0] != "moment" or not parts[2].isdigit():
            continue
        v = int(parts[2])
        if parts[1] == "==":
            eq = v
        elif parts[1] == ">":
            lo = max(lo, v + 1)
        elif parts[1] == ">=":
            lo = max(lo, v)
        elif parts[1] == "<":
            hi = min(hi, v - 1)
        elif parts[1] == "<=":
            hi = min(hi, v)
    if eq is not None:
        return eq
    if (lo, hi) == (0, 0xFFFF):
        return None
    return lo if lo > 0 else hi


# Field variable banks kept in the savemap (offset from its start, 16-bit?)
# (docs/FORMATS.md RAM map; the community savemap layout). Banks 5/6 are the
# temporary bank, not saved, and reset by scripts: their guards are not poked.
BANKS = {1: (0x0BA4, False), 2: (0x0BA4, True), 3: (0x0CA4, False), 4: (0x0CA4, True),
         11: (0x0DA4, False), 12: (0x0DA4, True), 13: (0x0EA4, False), 14: (0x0EA4, True),
         7: (0x0FA4, False), 15: (0x0FA4, True)}


def guard_pokes(m, guards: list[str]) -> list[str]:
    """Set saved field variables so the play's guards hold (best effort:
    == > >= < <= and bit tests on constants). Returns what it set."""
    from .emu import ram as R
    done = []
    for g in guards:
        parts = g.split()
        if not parts[0].startswith("B") or not parts[-1].lstrip("-").isdigit():
            continue
        bank, var = int(parts[0][1:parts[0].index("[")]), int(parts[0][parts[0].index("[") + 1:-1], 16)
        if bank not in BANKS:
            continue
        base, wide = BANKS[bank]
        addr = R.SAVEMAP + base + var
        op, v = " ".join(parts[1:-1]), int(parts[-1])
        if op in ("bit on", "bit off"):
            old = m.u8(addr)
            m.poke(addr, bytes([old | (1 << v) if op == "bit on" else old & ~(1 << v) & 0xFF]))
        else:
            value = {"==": v, ">=": v, ">": v + 1, "<=": v, "<": v - 1}.get(op)
            if value is None:
                continue
            m.poke(addr, value.to_bytes(2 if wide else 1, "little", signed=value < 0))
        done.append(g)
    return done


def entry(disc: int, field_id: int, image: Path | None = None) -> dict | None:
    path = config.WORK / f"scenes-disc{disc}.json"
    if not path.exists():
        from .cli import main as cli
        cli(["scenes", "--disc", str(disc)])
    for f in json.loads(path.read_text())["fields"]:
        if f["id"] == field_id and f["entries"]:
            return f["entries"][0]
    if image is None:
        return None
    # no MAPJUMP leads there: stand in the middle of walkmesh triangle 0
    from .disc import Disc
    from .field import FieldDat
    from .scenes import field_table, walkmesh
    d = Disc.open(image.with_suffix(".bin"))
    try:
        name = field_table(d.iso)[field_id]["name"]
        tri = walkmesh(FieldDat.from_file(d.read(f"FIELD/{name}.DAT")))[0]
    finally:
        d.close()
    return {"x": sum(v[0] for v in tri) // 3, "y": sum(v[1] for v in tri) // 3, "triangle": 0, "direction": 0}


MOVIE_TABLE = 0x8009A1F4   # MINT/MOVIE_ID.BIN, resident in RAM (found on disc 1 after New Game)


def new_game(m, disc: int) -> None:
    """New Game into MD1STIN on the machine's image. Discs 2 and 3 can't start
    one (the title only offers Continue), so for those: New Game on disc 1
    (this build's, else the base disc), then swap the disc-2/3 image in under
    the same state and put that disc's movie table where the game keeps it,
    and its instrument bank where its own boot would have (SPU RAM and the
    INSTR.DAT table: the mod's cues play on slots 93 and up, which FF7's disc 1
    leaves empty, and the sound driver crashes on an empty slot; T137).
    Every other file sits at the same sector on all three base discs
    (checked), and on the discs of one build (T147: the build moves files to
    the same sectors on each), so maps load from the swapped image as they
    would after a disc change. A build's disc 3 next to an older build's disc 1
    may not match (`fs7 build --check`)."""
    image = Path(m.image)
    if disc == 1:
        m.new_game()
        m.wait_field(116, 3000)
        return
    from .disc import Disc
    one = image.with_name(image.name.replace(f"disc{disc}", "disc1"))
    if not one.exists() or one == image:
        one = config.WORK / "disc" / "ff7-disc1.cue"
    m.load(one)
    m.new_game()
    m.wait_field(116, 3000)
    state = m.save_state()
    m.load(image)
    m.load_state(state)
    d = Disc.open(image.with_suffix(".bin"))
    try:
        m.poke(MOVIE_TABLE, d.read(fm.TABLE))
        from . import soundtrack
        soundtrack.install_bank(m, d.read("SOUND/INSTR.ALL"), d.read("SOUND/INSTR.DAT"))
    finally:
        d.close()


# -- reaching movies that need the player (T082) -----------------------------------------

RECIPES = Path(__file__).with_name("data") / "movie_recipes.toml"
SAVED_BANKS = (1, 2, 3, 4, 7, 11, 12, 13, 14, 15)      # fs7.emu.flags: set before the warp; 5/6 after


@functools.lru_cache(maxsize=1)
def recipes() -> dict:
    """Per-movie recipes (src/fs7/data/movie_recipes.toml) for what the scripts
    alone can't tell: the play to use, story flags, the entry, the steps."""
    return tomllib.loads(RECIPES.read_text()) if RECIPES.exists() else {}


@functools.lru_cache(maxsize=64)
def map_info(disc: int, name: str) -> dict:
    """What a map's scripts say about its entities (base disc): names, LINE
    coordinates, models placed by XYZI (and their walkmesh part), who REQs
    which script, the walkmesh's parts."""
    from . import dialog
    from . import fieldmusic as fmu
    from .disc import Disc
    from .emu.walk import Mesh
    from .field import FieldDat
    d = Disc.open(config.base_bin(disc))
    try:
        f = FieldDat.from_file(d.read(f"FIELD/{name}.DAT"))
    finally:
        d.close()
    s = f.script
    eps = fmu.entry_points(s)
    mesh = Mesh.parse(f.sections[1])
    part = mesh.part_of()
    slots = fm.script_slots(s)
    starts = sorted({q for ptrs in eps for q in ptrs})
    ents = []
    for e, ptrs in enumerate(eps):
        info = {"index": e, "name": f.entity_names[e], "kind": None}
        a = ptrs[0]
        if s[a] == 0xD0:
            x1, y1, z1, x2, y2, z2 = struct.unpack_from("<6h", s, a + 1)
            # the point of the line on the walkmesh nearest its middle (lift doors and
            # gateways sit at the walkmesh's edge, their middle sometimes just off it)
            on = sorted(((x1 + (x2 - x1) * i / 16, y1 + (y2 - y1) * i / 16) for i in range(17)),
                        key=lambda q: abs(q[0] - (x1 + x2) / 2) + abs(q[1] - (y1 + y2) / 2))
            mx, my = next((q for q in on if mesh.locate(*q) is not None), on[0])
            t = mesh.locate(mx, my)
            info.update(kind="line", at=[mx, my], part=part[t] if t is not None else None)
        else:
            end = min([p for p in set(ptrs) if p > a] + [fmu.u16(s, 4)])
            ins = dialog.disassemble(s, a, end) or []
            if any(s[o] == 0xA1 for o in ins):                       # CHAR: a model
                info["kind"] = "model"
                xyz = next((o for o in ins if s[o] == 0xA5), None)      # XYZI: bank bytes, x, y, z, triangle
                if xyz is not None:
                    x, y, z, t = struct.unpack_from("<hhhH", s, xyz + 3)
                    info.update(at=[x, y], part=part[t] if t < len(part) else None)
        # the buttons each script tests (IFKEY / IFKEYON: a lift's line waits for Circle)
        info["keys"] = {}
        for k, p in enumerate(ptrs):
            if k and p == ptrs[k - 1]:
                continue
            end = min([q for q in starts if q > p] + [fmu.u16(s, 4)])     # the next script of any entity
            for o in dialog.disassemble(s, p, end) or []:
                if s[o] in (0x30, 0x31):
                    info["keys"][k] = info["keys"].get(k, 0) | fmu.u16(s, o + 1)
        ents.append(info)
    callers: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for a, b in dialog.script_ranges(s):
        ce, ck = slots.get(a, [(-1, -1)])[0]
        for o in dialog.disassemble(s, a, b) or []:
            if s[o] in fm.REQS:
                callers.setdefault((s[o + 1], s[o + 2] & 0x1F), set()).add((ce, ck))
    return {"entities": ents, "callers": callers, "part": part, "mesh": mesh}


def triggers(play: dict, disc: int, depth: int = 4) -> list[dict]:
    """How a player sets the movie's script going, from the scripts: a LINE
    whose script runs it (walk across the line), a model's talk script
    (script 1: talk to it) or contact script (2: walk into it), or script 0
    (it runs as the map does). Follows the REQs that run the script up to
    `depth` callers back; nearest first, the map's own running last."""
    info = map_info(disc, play["map"])
    ents = info["entities"]
    seen, out = set(), []
    frontier = [(play["entity"], play["script"], 0)]
    while frontier:
        e, k, dpt = frontier.pop(0)
        if (e, k) in seen or not 0 <= e < len(ents):
            continue
        seen.add((e, k))
        ent = ents[e]
        if k == 0:
            out.append({"how": "auto", "via": f"{ent['name'] or e}.0", "depth": dpt})
        elif ent["kind"] == "line":
            # script 1 runs on Circle while on the line; others that test Circle (IFKEY
            # 0x20: JUNELE2's lift door, script 4) want it held there, not walked across
            circle = k == 1 or bool(ent["keys"].get(k, 0) & 0x20)
            out.append({"how": "walk", "entity": e, "name": ent["name"], "slot": k, "part": ent.get("part"),
                        "via": f"{ent['name'] or e}.{k}" + (" + Circle" if circle else ""), "depth": dpt,
                        "circle": circle, "at": [round(v) for v in ent["at"]]})
        elif ent["kind"] == "model" and k in (1, 2):
            out.append({"how": "talk" if k == 1 else "touch", "entity": e, "name": ent["name"], "slot": k,
                        "part": ent.get("part"), "via": f"{ent['name'] or e}.{k}", "depth": dpt})
        if dpt < depth:
            frontier += [(ce, ck, dpt + 1) for ce, ck in sorted(info["callers"].get((e, k), ()))]
    acts = sorted((t for t in out if t["how"] != "auto"), key=lambda t: t["depth"])
    return acts + [t for t in out if t["how"] == "auto"][:1] or [{"how": "auto", "via": "(none found)", "depth": 0}]


def entry_sources(disc: int, play: dict) -> list[str]:
    """The maps whose MAPJUMPs (or gateways) lead into the play's map, story maps first."""
    path = config.WORK / f"scenes-disc{disc}.json"
    f = next((f for f in json.loads(path.read_text())["fields"] if f["id"] == play["field_id"]), None) \
        if path.exists() else None
    out = []
    for e in (f or {}).get("entries", []):
        src = e.get("source") or ""
        if src and not src.startswith(fm.DEBUG_MAPS) and src not in out:
            out.append(src)
    return out


def entry_for(disc: int, play: dict, part: int | None) -> list[int] | None:
    """An entry point onto walkmesh part `part` of the play's map (story
    maps' MAPJUMPs before the debug rooms'), else the first entry."""
    path = config.WORK / f"scenes-disc{disc}.json"
    if not path.exists():
        from .cli import main as cli
        cli(["scenes", "--disc", str(disc)])
    f = next((f for f in json.loads(path.read_text())["fields"] if f["id"] == play["field_id"]), None)
    if not f or not f["entries"]:
        return None
    entries = sorted(f["entries"], key=lambda e: str(e.get("source", "")).startswith(fm.DEBUG_MAPS))
    if part is not None:
        p = map_info(disc, play["map"])["part"]
        on = [e for e in entries if e["triangle"] < len(p) and p[e["triangle"]] == part]
        if on:
            entries = on
        else:                       # no MAPJUMP lands on that part: onto it, at its first triangle
            mesh = map_info(disc, play["map"])["mesh"]
            t = p.index(part)
            x, y = mesh.centroid(t)
            return [play["field_id"], round(x), round(y), t, 0]
    e = entries[0]
    return [play["field_id"], e["x"], e["y"], e["triangle"], e["direction"]]


WAYS = Path(__file__).with_name("data") / "movie_ways.json"     # movie -> the way that reached it (--try-all --save)


def known_ways() -> dict:
    try:
        return json.loads(WAYS.read_text())
    except (OSError, ValueError):
        return {}


def plan(name: str, disc: int | None = None, data: dict | None = None) -> list[dict]:
    """The ways to try for movie `name`: [{play, disc, vars, after, warp, steps,
    choices, via}], the recipe's first (src/fs7/data/movie_recipes.toml), then
    one per trigger the scripts show for each story map that plays it."""
    data = data or fm.load()
    plays = [p for p in data["plays"] if p["movie"] == name.upper() and not p["debug"]
             and (disc is None or disc in p["discs"])]
    out = []
    rec = recipes().get(name.upper())
    for r in ([rec] if isinstance(rec, dict) else rec or []):
        play = next((p for p in plays if p["map"] == r.get("map", p["map"])), None)
        if play is None:
            continue
        out.append({"play": play, "disc": r.get("disc", play["discs"][0]), "vars": r.get("vars", play["guards"]),
                    "setup": r.get("setup"),
                    "after": r.get("after", []), "warp": r.get("warp"), "steps": r.get("steps", []),
                    "choices": r.get("choices", []), "via": "recipe: " + r.get("why", ""),
                    "press": r.get("press", "circle"), "press_after": r.get("press_after", 0),
                    "limit": r.get("limit")})
    for play in plays:
        d = disc or play["discs"][0]
        ts = triggers(play, d)
        # scripts often gate a scene on the moment one level up (the caller's IF,
        # the map's director): with no moment guard of its own, also try each
        # moment the map's scripts test, for its nearest trigger
        moments = [] if any(g.startswith("moment") for g in play["guards"]) else sorted(set(play.get("map_moments", [])))
        moments = [v for v in moments if fm.DISC_MOMENTS[d][0] <= v <= fm.DISC_MOMENTS[d][1]][:6]
        ts = ts + [{**ts[0], "moment": v} for v in moments]
        # a scene that plays as you arrive often checks where from (the director reads
        # the previous map, or the lift / ropeway that brought you): every way in
        auto = next((t for t in ts if t["how"] == "auto"), None)
        if auto is not None:
            ts = ts + [{**auto, "from": src} for src in entry_sources(d, play)[:5]]
        for t in ts:
            if t["how"] == "auto":
                steps = []
            elif t["how"] == "walk" and t.get("circle"):
                steps = [{"walk": t["at"]}]      # stand on the line: the wait's Circle presses do the rest
            elif t["how"] == "walk":
                steps = [{"walk": t["entity"]}]
            elif t["how"] == "talk":
                steps = [{"talk": t["entity"]}]
            else:
                steps = [{"walk": t["entity"]}]
            vars_ = play["guards"] + ([f"moment == {t['moment']}"] if "moment" in t else [])
            out.append({"play": play, "disc": d, "vars": vars_, "after": [],
                        "warp": f"{play['map']} from {t['from']}" if "from" in t else None,
                        "steps": steps, "choices": [], "part": t.get("part"),
                        "via": f"{play['map']} {t['how']} {t['via']}"
                               + (f" at moment {t['moment']}" if "moment" in t else "")
                               + (f" entering from {t['from']}" if "from" in t else "")})
    worked = known_ways().get(name.upper(), {}).get("via")
    return sorted(out, key=lambda w: w["via"] != worked)        # stable: the way that worked first


def _set_guards(m, guards, saved: bool) -> list[str]:
    """Make guard strings hold (or set {variable: value}): the savemap's
    variables (saved=True, before the warp) or the temporary bank's (after).
    Guards between two variables (B6[0x00] == B6[0x06]) are left alone."""
    from .emu import flags
    keep = []
    items = list(guards.items()) if isinstance(guards, dict) else [(g, None) for g in guards or []]
    for g, v in items:
        name = g.split()[0]
        if name in ("moment", "music_lock"):
            bank = 2
        elif name.startswith("B") and "[" in name:
            bank = int(name[1:name.index("[")])
        else:
            continue
        if (bank in SAVED_BANKS) != saved:
            continue
        try:
            if v is None:
                flags.satisfy(m, [g])
            else:
                flags.put(m, g, v)
            keep.append(g if v is None else f"{g} = {v}")
        except ValueError:
            continue
    return keep


def do_steps(m, steps: list[dict], log=print, movie_id: int | None = None) -> list[dict]:
    """Recipe steps, in scenario-step syntax (docs/TESTING.md): walk, talk,
    dialog, vars, run (+ buttons), tap, until_free, wait (frames)."""
    from .emu import field as F
    from .emu import flags
    from .emu import walk as W
    from .emu import ram as R
    from .emu import walk as W
    done = []
    for st in steps:
        if m.u8(R.REQUEST) in (3, 4) and movie_id in (None, m.u16(R.REQUEST_ARG)):
            done.append({"movie": m.u16(R.REQUEST_ARG)})          # the movie came on the way
            break
        try:
            done.append(_step(m, st))
        except W.WalkError:
            why = W.interrupted(m)
            if why is None:
                raise
            done.append({"took_over": why})          # a scene started on the way: let it run
            break
    return done


def _step(m, st: dict) -> dict:
    from .emu import field as F
    from .emu import flags
    from .emu import walk as W
    if "walk" in st:
        w = st["walk"]
        kw = {"x": w[0], "y": w[1]} if isinstance(w, list) else dict(w) if isinstance(w, dict) else {"to": w}
        r = W.walk_to(m, **kw, run=bool(st.get("running")), limit=int(st.get("frames", 4000)))
        return {"walk": w, "stopped": r["stopped"], "reached": r["reached"], "frames": r["frames"]}
    if "talk" in st:
        r = W.talk(m, st["talk"], limit=int(st.get("frames", 3000)))
        return {"talk": st["talk"], "frames": r["frames"]}
    if "dialog" in st:
        d = F.converse(m, [] if st["dialog"] is True else list(st["dialog"]))
        return {"dialog": d["chosen"], "pages": len(d["texts"])}
    if "vars" in st:
        v = st["vars"]
        return {"vars": flags.satisfy(m, v) if isinstance(v, list) else flags.set(m, v)}
    if "run" in st:
        m.run(int(st["run"]), st.get("buttons"))
        return {"run": st["run"]}
    if "tap" in st:
        m.tap(st["tap"])
        return {"tap": st["tap"]}
    if "until_free" in st:
        return {"until_free": W.until_free(m, int(st.get("frames", 6000)))}
    if "place" in st:
        w = st["place"]
        kw = {"x": w[0], "y": w[1]} if isinstance(w, list) else dict(w)
        r = W.place(m, **kw)
        m.run(int(st.get("settle", 2)))
        return {"place": w, "at": [round(v) for v in W.position(m)[:2]]}
    if "face" in st:
        w = st["face"]
        if not isinstance(w, list):
            e = W.entity(m, w)
            w = [e.x, e.y]
        return {"face": W.face(m, float(w[0]), float(w[1]))}
    if "wait" in st:
        m.run(int(st["wait"]))
        return {"wait": st["wait"]}
    if "win" in st:
        return _win(m, int(st.get("frames", 6000)), bool(st.get("until_free", True)))
    if "windows" in st:
        return _windows(m, int(st.get("first", 600)), int(st.get("quiet", 60)), int(st.get("frames", 4000)))
    raise ValueError(f"recipe step {st}: walk, talk, dialog, vars, run, tap, until_free, place, face, wait, "
                     "win or windows")


def _fight(m, limit: int = 6000) -> None:
    """Win the fight the field started: Battle.finish sets the enemies' HP to 0 and
    presses through the spoils; it stops as soon as the field is back (a scene that
    fades to black and asks for its movie at once, FR_E, or a scripted fight whose
    battle flag stays up, RCKT32, would otherwise run on through the movie)."""
    from .emu import ram as R
    from .emu.battle import Battle
    m.run(400)

    def back(m):
        if R.field_loaded(m) and m.u8(R.REQUEST) != 2:
            raise _FieldBack
    m.hooks.append(back)
    try:
        Battle(m).finish(limit=limit)
    except Exception:  # noqa: BLE001 (the movie request check reports what happened)
        pass
    finally:
        m.hooks.remove(back)


def _win(m, limit: int = 6000, free: bool = True) -> dict:
    """The `win` step: Circle through the scene until it starts a fight, win it, then
    Circle until the player has control (PILLAR_3: Reno's fight comes before Tifa can
    be talked to)."""
    from .emu import field as F
    from .emu import ram as R
    from .emu import walk as W
    start = m.frames
    while m.u8(R.REQUEST) != 2:
        if m.u8(R.REQUEST) in (3, 4):
            return {"win": "a movie came first"}
        if m.frames - start > limit:
            raise W.WalkError(f"no fight in {limit} frames ({R.snapshot(m)})")
        if any(w.state in (4, 6, 14) for w in F.windows(m)):
            m.tap("circle", 4, 10)
        else:
            m.run(10)
    fought = m.frames - start
    _fight(m)
    return {"win": fought, "free": W.until_free(m) if free else None}


def _windows(m, first: int = 600, quiet: int = 60, limit: int = 4000) -> dict:
    """The `windows` step: wait up to `first` frames for a window, then Circle on each
    window that waits for it (states 4, 6, 14: field.WAITING leaves out 4, a page the
    script holds, TIN_1's whisper) until none has been open for `quiet` frames."""
    from .emu import field as F
    from .emu import ram as R
    from .emu import walk as W
    start = m.frames
    while not F.windows(m) and m.frames - start < first and not m.u8(R.REQUEST):
        m.run(2)
    idle, pages = 0, 0
    while idle < quiet and not m.u8(R.REQUEST):
        if m.frames - start > limit:
            raise W.WalkError(f"windows still open after {limit} frames")
        ws = F.windows(m)
        if not ws:
            idle += 2
            m.run(2)
            continue
        idle = 0
        if any(w.state in (4, 6, 14) for w in ws):
            m.tap("circle", 4, 12)
            pages += 1
        else:
            m.run(2)
    return {"windows": pages, "frames": m.frames - start}


MD1_1 = [117, 1237, 345, 78, 192]     # the first street, where jumps that never land from MD1STIN go through
BLIN1 = [234, 2029, 101, 0, 192]      # Shinra HQ's lobby, a bigger walkmesh, for the ones MD1_1 doesn't let land


def _jump(m, target: list[int], settle: int = 0, seen: _Watch | None = None) -> None:
    """Warp to `target`; from MD1STIN's pre-opening idle some jumps never land
    (BLIN1 at triangle 216, BUGIN1C, BUGIN1B): through MD1_1 they do. Others
    land from neither (MTNVL2's 197, MTCRL_3's 170-190, LAS4_2's 106; MD1STIN
    has 39 triangles, MD1_1 100): through BLIN1 (247) they do, without the
    target's scripts running twice. A movie `seen` asked for on the way counts
    as landed."""
    before = m.save_state()
    tries = [[], [MD1_1], [MD1_1, BLIN1]]
    for i, via in enumerate(tries):
        try:
            if i:
                m.load_state(before)
            for hop in via:
                m.warp(*hop, limit=900, settle=30)
            if seen is not None:
                seen.reset(m)
            m.warp(*target, limit=3000 if i == 1 else 900, settle=settle)
            return
        except Exception:      # noqa: BLE001
            if seen is not None and seen.asked is not None:
                return
            if i == len(tries) - 1:
                raise


@functools.lru_cache(maxsize=4)
def _names(image: str):
    from .emu import names as N
    return N.load(image)


class _FieldBack(Exception):
    """The field is back after a fight (or a fight started): the wait takes over."""


class _Watch:
    """A per-frame Machine hook: a state every 10 frames (the last `keep`)
    until the field asks for movie `movie_id`, and the frame it did."""

    def __init__(self, m, movie_id: int, keep: int):
        self.movie_id = movie_id
        self.ring: collections.deque = collections.deque(maxlen=keep)
        self.reset(m)

    def reset(self, m) -> None:
        """From the next frame on (the states are taken after the jump is asked
        for: one from before it would stay on the old map)."""
        self.ring.clear()
        self.asked = None
        self.armed = m.frames

    def __call__(self, m) -> None:
        if self.asked is not None:
            return
        from .emu import ram as R
        if m.u8(R.REQUEST) in (3, 4) and m.u16(R.REQUEST_ARG) == self.movie_id:
            self.asked = m.frames
        elif not self.ring or (m.frames - self.armed) % 10 == 0:
            self.ring.append((m.frames, m.save_state()))


def reach(m, play: dict, disc: int, moment: int | None = None, limit: int = 6000,
          lead: float = 3.0, log=print, way: dict | None = None,
          replay: list[int] | None = None) -> tuple[bytes, int]:
    """From power-on to the field's movie request. Returns (state `lead`
    seconds before the request and the number of frames to the request).
    When supplied, replay receives the corresponding per-frame controller masks.

    With no `way`, the ways `plan` lists for the movie are tried in turn (a
    recipe first, then the triggers its scripts show), each from power-on."""
    if way is None:
        ways = plan(play["movie"], disc) or [{"play": play, "disc": disc, "vars": play["guards"], "after": [],
                                               "warp": None, "steps": [], "choices": [], "via": "auto"}]
        errors = []
        for w in ways:
            try:
                m.load(m.image)
                got = reach(m, w["play"], disc, moment, limit, lead, log, way=w, replay=replay)
                reach.last_way = w
                return got
            except Exception as e:    # noqa: BLE001 (each way gets its go)
                errors.append(f"{w['via']}: {e}")
                log(f"    {w['via']}: {e}")
        raise RuntimeError("; ".join(errors[-4:]))
    controls = {}

    def record_input(machine):
        controls[machine.frames] = machine.core.buttons[0]

    if replay is not None:
        m.hooks.append(record_input)
    try:
        state, saved, asked = _reach_way(m, way, disc, moment, limit, lead, log)
        if replay is not None:
            replay[:] = [controls[tick] for tick in range(saved + 1, asked + 1)]
        return state, asked - saved
    finally:
        if replay is not None:
            m.hooks.remove(record_input)


def _reach_way(m, way, disc, moment, limit, lead, log) -> tuple[bytes, int, int]:
    from .emu import field as F
    from .emu import ram as R
    from .emu import walk as W
    from .scenario import warp_entry
    play = way["play"]
    limit = max(limit, int(way.get("limit") or 0))
    new_game(m, disc)
    if moment is None and isinstance(way["vars"], list):
        moment = moment_for(way["vars"])
    if moment is not None:
        m.poke(R.GAME_MOMENT, moment.to_bytes(2, "little"))
    poked = _set_guards(m, way["vars"], saved=True)
    if way.get("setup"):
        # party, items, gil before the map loads (its IFPRTYQ / IFMEMBQ / CKITM read them);
        # no party refresh: MD1STIN's pre-opening idle locks the field menu
        from .emu import savemap as SM
        setup = SM.Setup.parse(dict(way["setup"]), _names(str(m.image)))
        SM.poke(m, setup)
        if setup.party:   # the field's own copy too: IFPRTYQ and PC read savemap + 0xCAD (B3[0x09..0x0b])
            m.poke(R.FIELD_PARTY, bytes(setup.party + [0xFF] * (3 - len(setup.party))))
        poked.append(f"setup {way['setup']}")
    if way.get("warp"):
        if isinstance(way["warp"], str):
            try:
                target = warp_entry(way["warp"])
            except Exception:      # noqa: BLE001 (no entry from there: pass through it, then MAP's first entry)
                target = warp_entry(way["warp"].partition(" from ")[0])
        else:
            target = list(way["warp"])
    else:
        target = entry_for(disc, play, way.get("part"))
        if target is None:
            e = entry(disc, play["field_id"], Path(m.image))
            if e is None:
                raise RuntimeError(f"{play['map']} has no known entry point")
            target = [play["field_id"], e["x"], e["y"], e["triangle"], e["direction"]]
    src = str(way.get("warp") or "").partition(" from ")[2].strip()
    if src and target[0] != m.field_id():
        # arrive from that map, so the scripts that read the last map (LSTMP) see it
        before = m.save_state()
        try:
            _jump(m, warp_entry(src), settle=30)
        except Exception:     # noqa: BLE001 (a map with no entry of its own: go straight in)
            m.load_state(before)
    # A movie the map plays as it starts (an arrival by lift or ropeway: the director
    # reads LSTMP) can be asked for, and be over, while the warp and the wait for the
    # map are still running: watch every frame from the jump on.
    seen = _Watch(m, play["movie_id"], int(lead * FPS) // 10 + 2)
    m.hooks.append(seen)
    try:
        if target[0] != m.field_id():                     # New Game already stands in MD1STIN
            _jump(m, target, settle=0, seen=seen)
        log(f"  {play['map']} via {way['via']} (moment {moment}{', ' + ', '.join(poked) if poked else ''}) "
            f"at frame {m.frames}")
        if seen.asked is None and (way["steps"] or way["after"] or isinstance(way["vars"], list)):
            def fight(m):
                if m.u8(R.REQUEST) == 2:
                    raise _FieldBack
            m.hooks.append(fight)
            try:
                W.ready(m)
            except W.WalkError:
                if way["steps"] and m.u8(R.REQUEST) not in (3, 4):
                    raise
            except _FieldBack:
                if way["steps"]:
                    raise RuntimeError("a fight started before the steps") from None
            finally:
                m.hooks.remove(fight)
    finally:
        m.hooks.remove(seen)
    if seen.asked is not None:
        log(f"    the movie came as the map started ({seen.asked - seen.armed} frames after the jump)")
        got = next(((f, s) for f, s in seen.ring if f >= max(seen.asked - lead * FPS, seen.armed)), None)
        if got is None:
            raise RuntimeError("the movie was asked for on the jump's first frame: no state before it")
        return got[1], got[0], seen.asked
    if way["steps"] or way["after"] or isinstance(way["vars"], list):
        _set_guards(m, way["vars"], saved=False)
        _set_guards(m, way["after"], saved=False) if isinstance(way["after"], (list, dict)) else None
        if way["steps"]:
            W.no_encounters(m)
            log(f"    steps: {do_steps(m, way['steps'], log, play['movie_id'])}")
    armed = m.frames
    ring: collections.deque = collections.deque(maxlen=int(lead * FPS) // 10 + 2)
    choices = list(way.get("choices") or [])
    press = way.get("press", "circle")                # the button pulsed while waiting ("" none)
    press_after = int(way.get("press_after", 0))      # frames before the first press
    battles = 0
    others: list[int] = []
    playing, behind = None, False
    start = m.frames
    while m.frames - start < limit:
        if (m.frames - start) % 10 == 0:
            ring.append((m.frames, m.save_state()))
        if m.u8(R.REQUEST) in (3, 4):
            if m.u16(R.REQUEST_ARG) == play["movie_id"]:
                break
            other = m.u16(R.REQUEST_ARG)
            if other != playing:                         # another movie: one before ours in the scene,
                if len(others) >= 3:                     # or one the field plays behind itself
                    raise RuntimeError(f"the field asked for movies {others + [other]}, not {play['movie_id']}")
                others.append(other)
                playing, behind = other, m.frames == start   # on already when the steps ended: behind the field
        elif playing is not None:
            if not behind:                               # it ended: the scene starts after it, with a fresh
                armed = start = m.frames                 # limit (BUGIN1C: BOOGSTAR 1,689 frames after BOOGDEMO)
                ring.append((m.frames, m.save_state()))
            playing = None
        if m.u8(R.REQUEST) == F.NAMING:
            F.accept_name(m)
            continue
        if m.u8(R.REQUEST) == 2 and battles < 3:          # a fight on the way (scripted or random): win it
            battles += 1
            _fight(m)
            armed = m.frames
            continue
        if choices and any(w.state == 6 and w.cursor is not None for w in F.windows(m)):
            F.choose(m, choices.pop(0))
            continue
        on = (m.frames - start) % CIRCLE_EVERY < 6 and m.frames - start >= press_after
        m.run(1, press if on and press else None)
    else:
        raise TimeoutError(f"no movie request in {limit} frames ({m.state()})")
    asked = m.frames
    frame, state = next((f, s) for f, s in ring if f >= max(asked - lead * FPS, armed))
    return state, frame, asked


def capture(m, frames: int, mp4: Path | None, press_until: int | Sequence[int] = 0) -> np.ndarray:
    """Record every other video frame plus game audio. A button sequence replays
    the field route exactly. An integer pulses Circle for that many frames."""
    from PIL import Image
    proc = None
    if mp4:
        mp4.parent.mkdir(parents=True, exist_ok=True)
        h = m.frame.shape[0]
        w = 2 * round(h * 2 / 3)
        proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{w}x{h}", "-r", str(FPS // 2), "-i", "-", "-c:v", "libx264", "-crf", "18",
                                 "-pix_fmt", "yuv420p", str(mp4.with_suffix(".video.mp4"))], stdin=subprocess.PIPE)
    m.record()
    try:
        for i in range(frames):
            if isinstance(press_until, int):
                buttons = "circle" if i < press_until and i % CIRCLE_EVERY < 6 else None
            else:
                buttons = press_until[i] if i < len(press_until) else None
            m.run(1, buttons)
            if proc and i % 2 == 0:
                frame = m.frame
                if frame.shape[:2] != (h, w):
                    frame = Image.fromarray(frame).resize((w, h), Image.Resampling.BOX)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg could not encode the scene")
    return m.recorded()


def mux(mp4: Path, wav: Path) -> None:
    video = mp4.with_suffix(".video.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(wav), "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(mp4)], check=True)
    video.unlink()


def save_scene(m, disc: int, name: str, state: bytes, note: str, image: Path) -> Path:
    """Write a play-server scene ($FS7_WORK/scenes/discN/<id>.state/.json/.jpg)."""
    from PIL import Image
    d = config.WORK / "scenes" / f"disc{disc}"
    d.mkdir(parents=True, exist_ok=True)
    sid = f"movie-{name.lower()}"
    (d / f"{sid}.state").write_bytes(state)
    now = m.save_state()
    m.load_state(state)
    m.run(1)
    img = Image.fromarray(m.frame)
    img.thumbnail((160, 120))
    img.save(d / f"{sid}.jpg", quality=80)
    m.load_state(now)
    (d / f"{sid}.json").write_text(json.dumps({
        "id": sid, "name": f"movie {name}", "note": note, "image": str(image),
        "created": time.strftime("%Y-%m-%d %H:%M"), "frame": m.frames}))
    return d / f"{sid}.state"


def story_plays(data: dict, disc: int) -> list[dict]:
    return [p for p in data["plays"] if p["movie"] and not p["debug"] and disc in p["discs"]]


def scene_sheet(mp4: Path, name: str, start: float, seconds: float) -> Path:
    """Eight frames of the movie as the game played it, 4x2, for the review board's
    "in game" stage: out/<branch>/shots/movies/<name>-sheet.png (`review.ingame_shots`)."""
    sheet = mp4.parent.parent / "shots" / "movies" / f"{name.lower()}-sheet.png"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    rate = 8 / max(seconds, 0.5)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{seconds:.2f}", "-i", str(mp4),
                    "-vf", f"fps={rate:.4f},scale=320:-2,tile=4x2", "-frames:v", "1", str(sheet)], check=True)
    return sheet


def record_scene(m, name: str, play: dict, disc: int, image: Path, data: dict, out: Path,
                 moment: int | None = None, lead: float = 3.0, tail: float = 5.0, scene: bool = True) -> Path:
    """Reach movie `name` on machine `m` (booted on `image`), record it from `lead`
    seconds before the field asks for it to `tail` seconds after: <out>/<NAME>-scene.mp4
    and .wav, a play-server scene (unless `scene` is false) and the review sheet."""
    frames = data["movies"][name].get("frames") or data["movies"][name]["frames_to_play"]
    print(f"{name}: {play['map']} {play['entity_name']}.{play['script']} on {image}")
    replay: list[int] = []
    state, ahead = reach(m, play, disc, moment, lead=lead, replay=replay)
    if scene:
        print(f"  scene: {save_scene(m, disc, name, state, f'{lead:g} s before {name}', image)}")
    m.load_state(state)
    total = ahead + int(frames / fm.FPS * FPS) + int(tail * FPS)
    mp4 = out / f"{name}-scene.mp4"
    pcm = capture(m, total, mp4, press_until=replay)
    wav = m.save_wav(out / f"{name}-scene.wav", pcm)
    mux(mp4, wav)
    print(f"  {total} frames: {mp4}\n  {wav} (the field asks for the movie {ahead / FPS:.2f} s in)")
    print(f"  sheet: {scene_sheet(mp4, name, ahead / FPS, frames / fm.FPS)}", flush=True)
    return mp4


def main(argv: list[str] | None = None) -> int:
    from .emu.boot import Machine
    from .tasks import channel
    p = argparse.ArgumentParser(prog="python -m fs7.moviescene", description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="*", metavar="name",
                   help="movies, e.g. EARITHDD ONTRAIN: one emulator records them in turn "
                        "(with --try-all: try just those; NAME,NAME,... also works)")
    p.add_argument("--image", help="disc image (default: this branch's build of the movie's disc)")
    p.add_argument("--disc", type=int, help="with --try-all: the disc")
    p.add_argument("--map", help="the map to use when several play the movie")
    p.add_argument("--moment", type=int, help="game moment to set (default: from the script's guard)")
    p.add_argument("--lead", type=float, default=3.0, help="seconds before the movie to start from")
    p.add_argument("--tail", type=float, default=5.0, help="seconds after the movie to keep recording")
    p.add_argument("--out", help="directory for the mp4/wav (default out/<branch>/movies)")
    p.add_argument("--no-scene", action="store_true", help="don't save a play-server scene")
    p.add_argument("--try-all", action="store_true", help="try every story movie of --disc, report which work")
    p.add_argument("--save", action="store_true", help="with --try-all: save a play-server scene for each reached")
    p.add_argument("--redo", action="store_true", help="with --try-all: also movies that have a scene already")
    a = p.parse_args(argv)
    data = fm.load()
    out = Path(a.out) if a.out else config.OUT / channel() / "movies"
    if a.try_all:
        disc = a.disc or 1
        image = Path(a.image) if a.image else config.WORK / "disc" / f"ff7-disc{disc}.cue"
        scenes = config.WORK / "scenes" / f"disc{disc}"
        names = sorted({p["movie"] for p in story_plays(data, disc)})
        if a.names:
            names = [n for n in names if n in {x.upper() for arg in a.names for x in arg.split(",")}]
        elif not a.redo:
            names = [n for n in names if not (scenes / f"movie-{n.lower()}.json").exists()]
        rows, ways = {}, known_ways()
        with Machine(image) as m:
            for name in names:
                t = time.time()
                play = next(p for p in story_plays(data, disc) if p["movie"] == name)
                try:
                    m.load(image)
                    state, ahead = reach(m, play, disc, lead=a.lead, limit=4000, log=lambda s: None)
                    way = reach.last_way
                    rows[name] = {"reached": True, "via": way["via"], "lead": round(ahead / FPS, 2)}
                    if a.save:
                        save_scene(m, disc, name, state, f"{ahead / FPS:.1f} s before {name} ({way['via']})", image)
                        ways[name] = {"disc": disc, "via": way["via"]}
                        WAYS.write_text(json.dumps(dict(sorted(ways.items())), indent=1) + "\n")
                except Exception as err:   # noqa: BLE001 (a report, not control flow)
                    rows[name] = {"reached": False, "error": str(err)[:400]}
                rows[name]["seconds"] = round(time.time() - t)
                print(f"{name:9} {'reached via ' + rows[name]['via'] if rows[name]['reached'] else rows[name]['error']}"
                      f" ({rows[name]['seconds']}s)", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"try-all-disc{disc}.json").write_text(json.dumps(rows, indent=1))
        print(f"{sum(r['reached'] for r in rows.values())}/{len(rows)} reached; {out / f'try-all-disc{disc}.json'}")
        return 0
    if not a.names:
        p.error("name a movie (or --try-all)")
    jobs = []                    # every name checked before the emulator boots
    for arg in a.names:
        name = arg.upper()
        plays = [q for q in data["plays"] if q["movie"] == name and not q["debug"]
                 and (a.map is None or q["map"] == a.map.upper())]
        if not plays:
            sys.exit(f"no story map plays {name} (python -m fs7.fieldmovie show {name})")
        play = plays[0]
        disc = play["discs"][0]
        image = Path(a.image) if a.image else config.OUT / channel() / f"final-seinfeld-7-disc{disc}.cue"
        if not image.exists():
            print(f"{image} not built (make build): using the base disc")
            image = config.WORK / "disc" / f"ff7-disc{disc}.cue"
        jobs.append((name, play, disc, image))
    # PCSX ReARMed can be initialised once per process (fs7.emu.boot.Machine): one Machine
    # records every movie, booting each one's disc with load() (T588: a Machine per name
    # stopped at the second with "one Machine per core per process")
    failed = []
    with Machine(jobs[0][3]) as m:
        for i, (name, play, disc, image) in enumerate(jobs):
            if i:
                m.load(image)
            try:
                record_scene(m, name, play, disc, image, data, out, moment=a.moment, lead=a.lead,
                             tail=a.tail, scene=not a.no_scene)
            except Exception as err:   # noqa: BLE001 (the next movie still gets its go; reported below)
                if len(jobs) == 1:
                    raise
                failed.append(name)
                print(f"{name}: not recorded: {err}", flush=True)
    if failed:
        print(f"{len(jobs) - len(failed)}/{len(jobs)} recorded; not recorded: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

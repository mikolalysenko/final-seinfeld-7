"""Game-logic test scenarios: a short TOML file sets up the party, starts a
battle or scene, drives the menus, checks the game state and captures
screenshots. docs/TESTING.md is the guide; tests/scenarios/ has examples.

    uv run fs7 scenario list
    uv run fs7 scenario run summons conditions      # -> out/<branch>/scenarios/<name>/report.html
    uv run fs7 scenario run summons --case shiva --image out/main/final-seinfeld-7-disc1.cue

A file:

    title = "Every Cameo casts"
    cases = "summons"                 # one case per summon ({summon.key}, {summon.index}, ...)

    [start]
    from = "new_game"                 # new_game | opening | state:<file>
    warp = "MD1_1"                    # a map name or [field, x, y, triangle, direction]

    [setup]                           # fs7.emu.savemap.Setup
    party = ["jerry"]
    jerry = { hp = 999, mp = 999, materia = ["{summon.ff7}"] }

    [[step]]
    battle = 324
    [[step]]
    summon = "{summon.index}"
    sheet = 120                       # a thumbnail every 120 frames while it plays
    expect = ["after[4]['hp'] < before[4]['hp']"]

Start states are cached per build (out/scenario-cache/<build key>/), so
only the first run of a build boots the game.

Every case runs on a budget (LIMITS; `[timeout]` in a file or a [[case]],
`--timeout`): frames, wall-clock seconds, and seconds without a finished
frame. `run` runs the cases in a worker process (worker_main), so a case that
hangs the core itself (retro_run never returns, T195) fails as a timeout and
the next case gets a fresh worker (T200, docs/TESTING.md "Time limits").

A case known to fail is marked with the task that fixes it (`[[xfail]]` in a
file, `xfail` in a [[case]]): it reads XFAIL and doesn't fail the run, and
one that passes reads XPASS and does, so the mark is removed (T204,
docs/TESTING.md "Expected failures").
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import tomllib
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from . import config

SCENARIOS = config.ROOT / "tests" / "scenarios"
CACHE = config.OUT / "scenario-cache"
STARTS = ("new_game", "opening", "demo")   # demo: Continue from the build's Demo: Reactor card (fs7.demo)
KEEP_BUILDS = 8               # start-state caches kept (newest first); ~5 MB per state
# A case's budget (docs/TESTING.md "Time limits"): frames from its start (a cold boot to the opening is
# ~14,000; the longest case in the suite ~17,000), wall-clock seconds, and seconds without a finished
# frame (the core hung in native code). [timeout] in a file, then a [[case]]'s timeout, override them.
LIMITS = {"frames": 60_000, "seconds": 900.0, "stall": 30.0}
WATCHDOG_GRACE = 5.0          # the worker's watchdog reports a case still busy this long past its seconds
KILL_GRACE = 30.0             # the runner kills a worker silent this long past a case's seconds
STARTUP_LIMIT = 180.0         # seconds a new worker may take to load the core and the image
STEP_ACTIONS = ("battle", "turn", "attack", "magic", "summon", "item", "limit", "do", "confirm", "inflict", "clear",
                "run", "tap", "wait_text", "choose", "advance", "warp", "finish", "spoils", "freeze_enemies", "set_hp", "setup", "note",
                "listen", "until_song", "status", "use", "close_menu",
                "walk", "talk", "place", "face", "vars", "dialog", "until_free", "until_movie", "until_battle",
                "until_naming", "materia", "world", "world_walk", "world_battles")
STEP_KEYS = set(STEP_ACTIONS) | {"who", "target", "on", "hold", "frames", "buttons", "freeze", "immortal", "full_atb",
                                 "hold_atb", "page",
                                 "shot", "sheet",
                                 "expect", "name", "kill", "wait", "what", "when",
                                 "until_shown", "until_condition", "via", "keep", "record", "cue",
                                 "near", "running", "stop", "choices", "disc", "battles", "play", "wait_moves",
                                 "box", "ground", "seed"}
TOP_KEYS = {"title", "about", "tags", "cases", "case", "start", "setup", "step", "play_from", "timeout", "xfail",
            "playtest"}   # playtest: how the play page's Playtest tour shows the file (fs7.play.tour)
XFAIL_KEYS = {"case", "task", "reason"}
TASK_ID = re.compile(r"^T\d{3,}$")
THUMB = (160, 120)


class ScenarioError(ValueError):
    pass


# -- files and cases ---------------------------------------------------------------

@dataclass
class Scenario:
    name: str
    path: Path
    data: dict

    @property
    def title(self) -> str:
        return self.data.get("title", self.name)

    def cases(self, image: Path | None = None) -> list[tuple[str, dict]]:
        """(case name, variables) for every case; one unnamed case if none."""
        return case_list(self, image)


def find(name: str) -> Path:
    p = Path(name)
    if p.suffix == ".toml" and p.exists():
        return p
    p = SCENARIOS / f"{name}.toml"
    if not p.exists():
        raise ScenarioError(f"no scenario {name!r} (tests/scenarios/: {', '.join(names())})")
    return p


def names() -> list[str]:
    return sorted(p.stem for p in SCENARIOS.glob("*.toml") if not p.name.startswith("._")) if SCENARIOS.exists() else []


def load(name: str) -> Scenario:
    path = find(name)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ScenarioError(f"{path.name}: {e}") from None
    s = Scenario(path.stem, path, data)
    problems = validate(s)
    if problems:
        raise ScenarioError(f"{path.name}: " + "; ".join(problems))
    return s


def from_data(name: str, data: dict) -> Scenario:
    """A scenario that is not a file yet (the studio's combat tester, the
    play server's inline setups), validated like one."""
    s = Scenario(name, SCENARIOS / f"{name}.toml", data)
    problems = validate(s)
    if problems:
        raise ScenarioError(f"{name}: " + "; ".join(problems))
    return s


def validate(s: Scenario) -> list[str]:
    """Problems found without the emulator (`make check` runs this on every file)."""
    d = s.data
    out = [f"unknown key {k!r}" for k in d if k not in TOP_KEYS]
    if "playtest" in d:
        from .play.tour import validate_table
        out += validate_table(d["playtest"], "playtest" in [str(t) for t in d.get("tags", [])])
    start = d.get("start", {})
    frm = start.get("from", "new_game")
    if frm not in STARTS and not str(frm).startswith("state:"):
        out.append(f"start.from {frm!r}: use {', '.join(STARTS)} or state:<file>")
    for k in start:
        if k not in ("from", "warp", "run", "vars"):
            out.append(f"start: unknown key {k!r}")
    for k in (start.get("vars") or {}) if isinstance(start.get("vars"), dict) else []:
        try:
            from .emu.flags import parse
            parse(_template_probe(k))
        except ValueError as e:
            out.append(f"start.vars: {e}")
    if d.get("cases") and d["cases"] not in GENERATORS:
        out.append(f"cases {d['cases']!r}: built-ins are {', '.join(GENERATORS)} (or [[case]] tables)")
    for i, st in enumerate(d.get("step", [])):
        if not isinstance(st, dict):
            out.append(f"step {i + 1}: must be a table")
            continue
        unknown = set(st) - STEP_KEYS
        if unknown:
            out.append(f"step {i + 1}: unknown keys {sorted(unknown)}")
        acts = [k for k in st if k in STEP_ACTIONS]
        if "until_condition" in st and ("magic" not in st or "target" not in st or st.get("hold")):
            out.append(f"step {i + 1}: until_condition needs a magic action with a target and no hold")
        if len(acts) > 1:
            out.append(f"step {i + 1}: one action per step, got {acts}")
        if not acts and not ({"shot", "expect"} & set(st)):
            out.append(f"step {i + 1}: no action ({', '.join(STEP_ACTIONS)}), shot or expect")
        condition = st.get("when")
        if isinstance(condition, str):
            try:
                compile(_template_probe(condition), "<when>", "eval")
            except SyntaxError as err:
                out.append(f"step {i + 1}: when {condition!r}: {err.msg}")
        elif condition is not None and not isinstance(condition, bool):
            out.append(f"step {i + 1}: when must be a boolean or expression")
        for e in _list(st.get("expect")):
            try:
                compile(_template_probe(e), "<expect>", "eval")
            except SyntaxError as err:
                out.append(f"step {i + 1}: expect {e!r}: {err.msg}")
    cases = d.get("case", [])          # generated cases need the disc: not expanded here
    if not isinstance(cases, list) or not all(isinstance(c, dict) for c in cases):
        out.append("[[case]] entries must be tables")
    else:
        for i, c in enumerate(cases):
            out += [f"case {c.get('name') or i}: {p}" for p in _timeout_problems(c.get("timeout"))]
            if "xfail" in c:
                out += [f"case {c.get('name') or i}: {p}" for p in _xfail_problems(c["xfail"], in_case=True)]
    out += _timeout_problems(d.get("timeout"))
    xf = d.get("xfail", [])
    if not isinstance(xf, list) or not all(isinstance(x, dict) for x in xf):
        out.append("[[xfail]] entries must be tables: case, task, reason")
    else:
        known = None if d.get("cases") or not isinstance(cases, list) else \
            {str(c.get("name") or i) for i, c in enumerate(cases) if isinstance(c, dict)} or {""}
        for x in xf:
            out += [f"xfail {x.get('case', '*')}: {p}" for p in _xfail_problems(x)]
            names_ = x.get("case")
            for n in [names_] if isinstance(names_, str) else names_ if isinstance(names_, list) else []:
                if known is not None and n not in known:
                    out.append(f"xfail: no case {n!r} in this file")
    return out


def _xfail_problems(x, in_case: bool = False) -> list[str]:
    """An expected failure: {task = "T195", reason = "..."}, plus `case` (a name or a list;
    none = every case of the file) in a file's [[xfail]]."""
    if not isinstance(x, dict):
        return ["xfail: a table {task = \"T…\", reason = \"…\"}"]
    keys = XFAIL_KEYS - {"case"} if in_case else XFAIL_KEYS
    out = [f"xfail: unknown key {k!r} ({', '.join(sorted(keys))})" for k in x if k not in keys]
    task = x.get("task")
    if not isinstance(task, str) or not TASK_ID.match(task):
        out.append(f"xfail: task {task!r}: the id of the task that fixes it (T123)")
    elif config.ROOT.joinpath("tasks").is_dir() and not any(config.ROOT.joinpath("tasks").glob(f"{task}-*.md")):
        out.append(f"xfail: task {task} not found in tasks/ (`fs7 task new` files one)")
    if not isinstance(x.get("reason"), str) or not x["reason"].strip():
        out.append("xfail: a reason (what fails and why)")
    c = x.get("case")
    if c is not None and not (isinstance(c, str) or (isinstance(c, list) and all(isinstance(n, str) for n in c))):
        out.append(f"xfail: case {c!r}: a case name or a list of them")
    return out


def xfail_of(s: Scenario, case: str, vars_: dict) -> dict | None:
    """The expected failure a case is marked with ({task, reason}), or None: its own
    `xfail` ([[case]] tables), else the first of the file's [[xfail]] naming it (or every case)."""
    own = vars_.get("xfail")
    if isinstance(own, dict):
        return {"task": own.get("task"), "reason": own.get("reason")}
    for x in s.data.get("xfail", []) if isinstance(s.data.get("xfail"), list) else []:
        names_ = x.get("case")
        if names_ is None or case == names_ or (isinstance(names_, list) and case in names_):
            return {"task": x.get("task"), "reason": x.get("reason")}
    return None


def verdict(res) -> str:
    """PASS, FAIL, XFAIL (failed as expected: doesn't fail the run) or XPASS (marked
    expected-fail but passed: fails the run, so the stale mark is removed)."""
    ok, xf = (res.get("ok"), res.get("xfail")) if isinstance(res, dict) else (res.ok, res.xfail)
    if xf:
        return "XPASS" if ok else "XFAIL"
    return "PASS" if ok else "FAIL"


def _timeout_problems(spec) -> list[str]:
    """`timeout = 600` (seconds) or a table of LIMITS keys, each a positive number."""
    def bad(v):
        return isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
    if spec is None:
        return []
    if not isinstance(spec, dict):
        return [f"timeout {spec!r}: seconds (a positive number) or a table of {', '.join(LIMITS)}"] if bad(spec) else []
    return [f"timeout: unknown key {k!r} ({', '.join(LIMITS)})" for k in spec if k not in LIMITS] + \
        [f"timeout.{k} {v!r}: a positive number" for k, v in spec.items() if k in LIMITS and bad(v)]


def case_limits(s: Scenario, vars_: dict, seconds: float | None = None) -> dict:
    """A case's budget: LIMITS, then the file's [timeout], then the case's own `timeout`
    ([[case]] tables), then `seconds` (--timeout) for the wall clock."""
    out = dict(LIMITS)
    for spec in (s.data.get("timeout"), vars_.get("timeout")):
        if isinstance(spec, dict):
            out.update({k: v for k, v in spec.items() if k in LIMITS})
        elif spec is not None:
            out["seconds"] = spec
    if seconds:
        out["seconds"] = seconds
    return {"frames": int(out["frames"]), "seconds": float(out["seconds"]), "stall": float(out["stall"])}


def _template_probe(expr: str) -> str:
    return re.sub(r"\{[a-z_]+(\.[a-z_0-9]+)*\}", "0", expr)


def _list(x) -> list:
    return [] if x is None else x if isinstance(x, list) else [x]


def gen_summons():
    from .summons import SUMMONS
    for s in SUMMONS:
        yield s.key, {"summon": {"index": s.index, "key": s.key, "ff7": s.ff7, "cameo": s.cameo,
                                 "materia": s.materia}}


def gen_snaps(image: Path | None = None):
    """Every limit record mod/limits/ defines, with the character and slot it
    sits in (from the built image when given, else the patch + base disc)."""
    from . import limits
    from .disc import Disc
    patch = limits.load(config.MOD, config.cast())
    if not patch.limits:
        return
    src = Path(image).with_suffix(".bin") if image else config.base_bin(1)
    d = Disc.open(src)
    try:
        base = limits.Base.from_disc(d)
    finally:
        d.close()
    slots = limits.final_slots(patch, base) if not image else {
        key: limits.slots_of(base.growth, who) for who, key in enumerate(limits.CHARACTERS)}
    cast = config.cast().get("party", {})
    for lid, fields in sorted(patch.limits.items()):
        where = [(key, i) for key, ids in slots.items() for i, x in enumerate(ids) if x == lid]
        if not where:
            yield f"{lid:#04x}", {"snap": {"id": lid, "name": fields.get("name", ""), "char": None,
                                           "error": f"limit {lid:#04x} sits in no character's slots"}}
            continue
        key, i = where[0]
        level, n = divmod(i, 3)
        learned = limits.SLOTS[3 * level:3 * level + n + 1]
        if key == "tifa" and "1-1" not in learned:
            learned = ["1-1", *learned]     # New Game's: her reel chain starts at it (Beat Rush; snaprec.setup keeps it)
        # a record with no target flags (Double Dip: target 0) lands on the caster with no cursor to steer and no
        # HP or condition change to see: keep the game's default target and check only that it was used (T390)
        flags = fields.get("target", base.table[lid][0x0C] if lid < len(base.table) else 0x03)
        caster = flags == 0
        # Toupee drains MP and It's Not You ejects its target. The Scorpion has
        # no MP and is immune to eject. Formation 305 has two Mono Drives.
        formation = 305 if lid in (0x89, 0x8A) else 324
        landed = "after[4]['hp'] < before[4]['hp'] or after[4]['conditions'] != before[4]['conditions']"
        if lid == 0x89:
            landed = "after[4]['mp'] < before[4]['mp']"
        elif lid == 0x8A:
            landed = "before[4]['hp'] > 0 and (4 not in after or after[4]['hp'] == 0)"
        yield f"{cast.get(key, key).lower().replace(' ', '-')}-{level + 1}-{n + 1}", {"snap": {
            "id": lid, "name": fields.get("name", ""), "char": key, "cast": cast.get(key, key),
            "slot": limits.SLOTS[i], "level": level + 1, "row": n,
            "learned": learned, "target": None if caster else 4, "formation": formation,
            "landed": "True" if caster else landed}}


def gen_conditions(image: Path | None = None):
    """Every condition with a battle label (mod/text/menus.toml), with what
    cures it: the first item, else the first spell, whose KERNEL record
    cures it and shows the STATUS column (condition submenu 2)."""
    from . import attack
    from .disc import Disc
    from .emu.battle import condition_table
    from .kernel import Kernel, decoded_texts
    from . import text as T
    d = Disc.open(Path(image).with_suffix(".bin") if image else config.base_bin(1))
    try:
        k = Kernel(d.read("INIT/KERNEL.BIN"))
    finally:
        d.close()
    items, spells = k.sections[4].raw, k.sections[1].raw
    item_names = [T.decode(x, stop_at_end=False) for x in decoded_texts(k.sections[19].raw)]
    spell_names = [T.decode(x, stop_at_end=False) for x in decoded_texts(k.sections[18].raw)]

    def cures(rec: bytes, bit: int) -> bool:
        """Cures `bit`, shows the STATUS column, and can pick one party member
        (not "all" without "toggle", like Holy Torch)."""
        a = attack.decode(rec)
        single = not (a["target"] & 4) or a["target"] & 8
        return a["restore_type"] == 2 and a["status_chance"] != 0xFF and a["status_chance"] & 0x40 \
            and a["status"] >> bit & 1 and single
    def gives(rec: bytes, bit: int) -> bool:
        """Always inflicts just `bit` (chance 63/63, no cure flag) on one target."""
        a = attack.decode(rec)
        single = not (a["target"] & 4) or a["target"] & 8
        return a["status_chance"] != 0xFF and a["status_chance"] & 0xC0 == 0 and a["status_chance"] & 0x3F == 63 \
            and a["status"] == 1 << bit and single and a["restore_type"] == 0xFF

    for row in condition_table():
        if not row["label"] or row["bit"] == 19:      # Dual: unused, kept as FF7's
            continue
        bit = row["bit"]
        cure = next((("item", item_names[i]) for i in range(128) if cures(items[28 * i:28 * i + 28], bit)), None) \
            or next((("magic", spell_names[i]) for i in range(54) if cures(spells[28 * i:28 * i + 28], bit)), None)
        give = next((item_names[i] for i in range(128) if gives(items[28 * i:28 * i + 28], bit)), None)
        yield row["ff7"], {"cond": {**row, "command": cure[0] if cure else None, "cure": cure[1] if cure else None,
                                    "inflict_item": give}}


GENERATORS = {"summons": gen_summons, "snaps": gen_snaps, "conditions": gen_conditions}


def gen_music():
    """Every map a cue is placed in: hooks.toml stings and save points, mapsongs.toml swaps,
    and the inn jingle's maps (from the build's song places when known)."""
    import tomllib
    from . import soundtrack as st
    hooks = tomllib.loads((config.MOD / "music" / "hooks.toml").read_text())
    seen = {}
    for h in hooks.get("hook", []):
        seen.setdefault((h["map"], h["cue"]), h.get("moment", ""))
    sp = hooks.get("save_points", {})
    for mp in sp.get("maps", []):
        seen.setdefault((mp, sp.get("cue", "answering-machine")), "save point")
    for w in st.load_mapsongs(config.MOD):
        for mp in w["maps"]:
            seen.setdefault((mp, w["cue"]), w.get("moment", f"replaces song {w['song']}"))
    try:
        fields = {f["name"].upper(): f for f in json.loads((config.WORK / "scenes-disc1.json").read_text())["fields"]}
    except (OSError, ValueError, KeyError):
        fields = {}
    for (mp, cue), what in sorted(seen.items()):
        f = fields.get(mp.upper())
        # maps no gateway leads into get a raw warp: the field loads, which is all the check needs
        warp = mp if f is None or f.get("entries") else [f["id"], 0, 0, 0, 0]
        yield f"{mp}-{cue}", {"music": {"map": mp, "cue": cue, "what": what, "warp": warp}}


GENERATORS["music"] = gen_music


SAVE_MOMENTS = {"MDS7PLR1": 0}    # where "just past the map's last scene" starts a fight on the pillar
# story flags a save-point map's arrival scene sets, so it is over (T204: found by diffing the savemap's banks
# across the scene)
SAVE_FLAGS = {"SINBIL_1": {"B3[0xA8] bit 6": 1}}    # the party's argument at the Shinra building's door
# where a map's arrival scene leaves the leader, for maps whose entry is a step from the way back out
SAVE_WARPS = {"SINBIL_1": [227, -17, -2951, 45, 128]}
# maps whose entry's way to the save point is shut without the story that leads there: warp near it
SAVE_NEAR = {"BLIN64": "the way from the lift is shut: the leader stops a step out of it",
             "BLIN67_1": "the walk from BLIN66_1's stairs sticks", "BLIN671B": "the walk from BLIN66_1's stairs sticks"}


def gen_save_points():
    """Every save point the answering machine is placed on (hooks.toml
    [save_points]): the map, an entry point (story maps' MAPJUMPs first)
    on the same part of the walkmesh as the save point's line, so a `walk =
    "save point"` can get there, and a game moment just past the last disc-1
    moment the map's scripts test (so its scenes have played)."""
    import tomllib
    from . import fieldmovie, fieldmusic
    from .disc import Disc
    from .emu.walk import Mesh
    from .field import FieldDat
    hooks = tomllib.loads((config.MOD / "music" / "hooks.toml").read_text())
    sp = hooks.get("save_points", {})
    try:
        fields = {f["name"].upper(): f for f in json.loads((config.WORK / "scenes-disc1.json").read_text())["fields"]}
    except (OSError, ValueError, KeyError):
        fields = {}
    d = Disc.open(config.base_bin(1))
    try:
        for mp in sp.get("maps", []):
            f = fields.get(mp.upper())
            vars_ = {"map": mp, "cue": sp.get("cue", "answering-machine"), "flags": SAVE_FLAGS.get(mp, {})}
            try:
                dat = FieldDat.from_file(d.read(f"FIELD/{mp}.DAT"))
                mesh = Mesh.parse(dat.sections[1])
                # just past the last disc-1 moment the map's scripts test: its scenes are over
                tested = [v for v in fieldmovie.map_facts(dat)[0] if v < fieldmovie.DISC_MOMENTS[2][0]]
                vars_["moment"] = SAVE_MOMENTS.get(mp, max(tested) + 1 if tested else 0)
                # the opening locks the music (MULCK) until the reactor: unlocked, so the cue can play
                vars_["vars"] = {"music_lock": 0, "moment": vars_["moment"], **vars_["flags"]}
                line = dat.script[fieldmusic.entry_points(dat.script)[fieldmusic.save_point(dat)][0]:][1:13]
                x1, y1, _, x2, y2, _ = struct.unpack("<6h", line)
                t = mesh.locate((x1 + x2) / 2, (y1 + y2) / 2)
                part = mesh.part_of()
                entries = sorted((f or {}).get("entries", []), key=lambda e: e.get("source", "").startswith("BLACKBG"))
                e = next((e for e in entries if t is not None and e["triangle"] < len(mesh)
                          and part[e["triangle"]] == part[t]), None)
                if t is not None and (e is None or mp in SAVE_NEAR):
                    # no MAPJUMP lands there (a lift or a scene leads in), or the way from it is shut:
                    # warp onto that part of the walkmesh, to the triangle nearest 250 units from the
                    # line and clear of the map's other LINEs (TRNAD_2's warp sat on a jump line: the
                    # first step hopped off), and walk
                    k = _near_spot(mesh, part, t, ((x1 + x2) / 2, (y1 + y2) / 2),
                                   _lines(dat, but=fieldmusic.save_point(dat)))
                    cx, cy = mesh.centroid(k)
                    vars_["warp"] = [f["id"] if f else 0, round(cx), round(cy), k, 0]
                    vars_["source"] = ("warp onto the save point's part of the walkmesh"
                                       + (f" ({SAVE_NEAR[mp]})" if mp in SAVE_NEAR else ""))
                elif e is None:
                    vars_["error"] = "the save point's line is off the walkmesh"
                elif mp in SAVE_WARPS:
                    vars_["warp"] = SAVE_WARPS[mp]
                    vars_["source"] = f"where {e.get('source')}'s arrival scene leaves the leader"
                else:
                    vars_["warp"] = [f["id"], e["x"], e["y"], e["triangle"], e["direction"]]
                    vars_["source"] = e.get("source")
            except Exception as err:   # noqa: BLE001 (reported as the case's error)
                vars_["error"] = str(err)
            yield mp, {"save": vars_}
    finally:
        d.close()


GENERATORS["save_points"] = gen_save_points


def _near_spot(mesh, part: list[int], t: int, at: tuple[float, float], lines: list) -> int:
    """A triangle to warp to and walk from to point `at` (on triangle t): on its part of the
    walkmesh, clear of the map's other LINEs (100 units), about 250 units away over the walkmesh
    (BLIN64's nearest triangles by air are in the nap room, whose door line asks a question)."""
    def clear(k):
        return min((_to_segment(mesh.centroid(k), ln) for ln in lines), default=999) >= 100

    def walked(k):
        tris = mesh.route(k, mesh.centroid(k), t, at) or []
        pts = [mesh.centroid(k)] + [mesh.centroid(q) for q in tris[1:-1]] + [at]
        return sum(math.dist(a, b) for a, b in zip(pts, pts[1:])) if tris else float("inf")
    same = [k for k in range(len(mesh)) if part[k] == part[t]]
    near = sorted((k for k in same if clear(k) and 120 <= math.dist(mesh.centroid(k), at) <= 400),
                  key=lambda k: abs(math.dist(mesh.centroid(k), at) - 250))[:40]
    good = [(abs(w - 250), k) for k in near if (w := walked(k)) < 1.5 * math.dist(mesh.centroid(k), at)]
    if good:
        return min(good)[1]
    return min(same, key=lambda k: (not clear(k), abs(math.dist(mesh.centroid(k), at) - 250)))


def _lines(dat, but: int | None = None) -> list[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) of every LINE entity of a field (its script 0 starts with LINE, 0xD0), but entity `but`."""
    from . import fieldmusic
    s, out = dat.script, []
    for e, ptrs in enumerate(fieldmusic.entry_points(s)):
        if e != but and s[ptrs[0]] == 0xD0:
            x1, y1, _, x2, y2, _ = struct.unpack("<6h", s[ptrs[0] + 1:ptrs[0] + 13])
            out.append((x1, y1, x2, y2))
    return out


def _to_segment(p, ln) -> float:
    """Distance from point p to the segment ln = (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = ln
    dx, dy = x2 - x1, y2 - y1
    t = max(0.0, min(1.0, ((p[0] - x1) * dx + (p[1] - y1) * dy) / ((dx * dx + dy * dy) or 1)))
    return math.dist(p, (x1 + t * dx, y1 + t * dy))


def case_list(s: Scenario, image: Path | None = None) -> list[tuple[str, dict]]:
    """Every (case name, variables) of a scenario; generated cases read the
    image under test when given."""
    spec = s.data.get("cases")
    out = (list(generated(spec, image)) if spec else []) + [
        (str(c.get("name") or i), dict(c)) for i, c in enumerate(s.data.get("case", []))]
    return out or [("", {})]


def generated(spec: str, image: Path | None = None):  # noqa: D103
    if spec in ("snaps", "conditions"):
        return GENERATORS[spec](image)
    return GENERATORS[spec]()


_VAR = re.compile(r"\{([a-z_]+(?:\.[a-z_0-9]+)*)\}")


def fill(value, vars_: dict):
    """Substitute {var.attr} from the case variables (other {TOKENS} stay)."""
    if isinstance(value, dict):
        return {fill(k, vars_): fill(v, vars_) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, vars_) for v in value]
    if not isinstance(value, str):
        return value

    def look(path: str):
        cur = vars_
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise KeyError(path)
        return cur
    m = _VAR.fullmatch(value)
    if m:
        try:
            return look(m.group(1))
        except KeyError:
            return value

    def sub(mm):
        try:
            return str(look(mm.group(1)))
        except KeyError:
            return mm.group(0)
    return _VAR.sub(sub, value)


# -- images and the start cache -------------------------------------------------------

def default_image() -> Path:
    from .tasks import channel
    return config.OUT / channel() / "final-seinfeld-7-disc1.cue"


def image_key(image: Path) -> str:
    """Identifies a build without hashing 700 MB: size + mtime of the .bin and
    the build manifest (.json) when there is one."""
    b = Path(image).with_suffix(".bin")
    st = b.stat()
    h = hashlib.sha1(f"{b.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    meta = b.with_suffix(".json")
    if meta.exists():
        h.update(meta.read_bytes())
    return h.hexdigest()[:16]


def warp_entry(name) -> list[int]:
    """A map name (its first entry point in work/scenes-disc1.json), "MAP
    from SOURCE" (the entry SOURCE's MAPJUMP uses: the first entry of many
    maps is a debug room's, which can stand on a stray part of the
    walkmesh), or [field, x, y, triangle, direction]."""
    if isinstance(name, list):
        return [int(v) for v in name] + [0] * (5 - len(name))
    path = config.WORK / "scenes-disc1.json"
    want, _, source = str(name).partition(" from ")
    source = source.strip().upper()
    data = json.loads(path.read_text()) if path.is_file() else {}
    while True:
        field = next((f for f in data.get("fields", []) if f["name"].upper() == want.strip().upper()), None)
        entries = field["entries"] if field else []
        # Keep the entry chosen by older catalogues when a source has several doors.
        for entry in entries:
            if not source or entry.get("source", "").upper() == source:
                return [field["id"], entry["x"], entry["y"], entry["triangle"], entry["direction"]]
        for entry in entries:
            if source in entry.get("also_from", {}):
                return [field["id"], entry["x"], entry["y"], entry["triangle"], entry["also_from"][source]]
        if data and (data.get("entry_sources") or not (source and entries)):
            break
        from .cli import main as cli
        cli(["scenes", "--disc", "1"])
        data = json.loads(path.read_text())
    if entries:
        sources = {origin for e in entries for origin in (e.get("source", ""), *e.get("also_from", {}))}
        raise ScenarioError(f"no entry into {want} from {source} (sources: {sorted(sources)})")
    raise ScenarioError(f"no map {name!r} with an entry point in {path}")


def _set_vars(m, v) -> dict:
    """Story flags: {"moment": 669, "B3[0x83] bit 0": 1} sets them, a list of
    fs7.fieldmovie guard strings ("moment == 669") makes each hold."""
    from .emu import flags
    return flags.satisfy(m, list(v)) if isinstance(v, list) else flags.set(m, dict(v))


def _stages(start: dict) -> list[tuple[str, object]]:
    st = [("from", start.get("from", "new_game"))]
    if start.get("vars"):                      # story flags before the map loads: its scripts read them
        st.append(("vars", start["vars"]))
    if start.get("warp") is not None:
        st.append(("warp", warp_entry(start["warp"])))
    if start.get("run"):
        st.append(("run", int(start["run"])))
    return st


def _stage_key(stages) -> str:
    def part(k, v):
        if k == "from":
            return str(v)
        if k == "vars":
            return "vars-" + hashlib.sha1(json.dumps(v, sort_keys=True).encode()).hexdigest()[:10]
        return f"{k}-" + ("-".join(map(str, v)) if isinstance(v, list) else str(v))
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", "+".join(part(k, v) for k, v in stages))


@contextmanager
def _cache_lock():
    import fcntl

    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / ".write.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _evict_old_builds() -> None:
    import shutil

    dirs = sorted((d for d in CACHE.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in dirs[KEEP_BUILDS - 1:]:
        shutil.rmtree(d, ignore_errors=True)


def _prune_cache() -> None:
    """Make room for a new build's scenes, also used by the play library."""
    with _cache_lock():
        _evict_old_builds()


def _write_start_state(dest: Path, blob: bytes) -> None:
    """Publish a whole state under the same lock that protects build eviction."""
    with _cache_lock():
        if not dest.parent.exists():
            _evict_old_builds()
            dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(blob)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


def reach_start(m, image: Path, start: dict, log=print) -> dict:
    """Put the machine at the scenario's start: the newest cached stage for
    this build (new game / opening, then the warp, then `run` frames), and
    boot the rest, caching each stage. Returns timing."""
    from .emu import ram as R
    key_dir = CACHE / image_key(image)
    t0 = time.time()
    if getattr(m, "image", None) is None or Path(m.image).resolve() != Path(image).resolve():
        m.load(image)
    stages = _stages(start)
    frm = stages[0][1]
    if frm == "demo":       # the card `make demo-save` wrote next to this build; a new card, new states
        from .demo import card_for, card_key
        card = card_for(image)
        if not card.exists():
            raise ScenarioError(f"no Demo: Reactor card for this build ({card}): run `make demo-save IMAGE={image}`")
        stages[0] = ("from", f"demo-{card_key(card)}")
    cacheable = not str(frm).startswith("state:")
    have = -1
    if cacheable:
        for i in range(len(stages) - 1, -1, -1):
            try:
                blob = (key_dir / f"{_stage_key(stages[:i + 1])}.state").read_bytes()
            except FileNotFoundError:       # a miss, including an eviction during lookup
                continue
            m.load_state(blob)
            m.run(2)
            have = i
            break
    for i in range(have + 1, len(stages)):
        kind, v = stages[i]
        if kind == "from" and v in ("new_game", "opening"):
            m.load(image)
            m.new_game()
            if v == "opening":
                m.run_until(lambda: m.u8(R.REQUEST) in (3, 4), 2000, what="opening movie request")
                m.wait_field(116, 15000)
            else:
                m.wait_field(116, 6000)
        elif kind == "from" and str(v).startswith("demo-"):
            from .demo import card_for, continue_from_card
            from .emu import walk as W
            continue_from_card(m, card_for(image).read_bytes())
            W.until_free(m)
        elif kind == "from":
            p = Path(str(v)[6:])
            m.load_state((p if p.is_absolute() else config.ROOT / p).read_bytes())
            m.run(2)
        elif kind == "warp":
            m.warp(*v)
        elif kind == "vars":
            _set_vars(m, v)
        elif kind == "run":
            m.run(v)
        if cacheable:
            blob = m.save_state()
            _write_start_state(key_dir / f"{_stage_key(stages[:i + 1])}.state", blob)
            if i == len(stages) - 1:
                # continue from the state just cached, as every later run will: a cold first run
                # otherwise starts 2 frames earlier, and the battle RNG with it (T108)
                m.load_state(blob)
                m.run(2)
    return {"cached": have == len(stages) - 1, "from_cache": _stage_key(stages[:have + 1]) if have >= 0 else None,
            "seconds": round(time.time() - t0, 2), "key": _stage_key(stages)}


# -- running ------------------------------------------------------------------------

@dataclass
class CaseResult:
    scenario: str
    case: str
    ok: bool = True
    error: str | None = None
    steps: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    shots: list[str] = field(default_factory=list)
    setup: dict | None = None
    start: dict | None = None
    seconds: float = 0.0
    frames: int = 0
    audio: list[dict] = field(default_factory=list)
    timeout: dict | None = None      # the budget ran out: {limit, step, action, frames, seconds, limits, ...}
    xfail: dict | None = None        # marked expected-fail: {task, reason} (xfail_of)
    verdict: str = ""                # PASS, FAIL, XFAIL or XPASS (set by _finish_case)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class CaseTimeout(Exception):
    """A case ran past its frame or wall-clock limit (raised by Budget after a frame)."""


def _timeout_info(kind: str, limits: dict, step: int, action: str, frames: int, seconds: float,
                  name: str | None = None) -> dict:
    why = {"frames": f"the case ran {limits['frames']} frames, its limit",
           "seconds": f"the case ran {limits['seconds']:g} s, its wall-clock limit",
           "stall": f"no frame finished for {limits['stall']:g} s: the emulator hung inside the core",
           "killed": f"the worker stopped answering and was killed {KILL_GRACE:g} s past the "
                     f"{limits['seconds']:g} s limit"}[kind]
    where = f"step {step} ({action}{': ' + name if name else ''})" if step else "the start and setup"
    seconds = round(seconds, 1)
    return {"limit": kind, "message": f"timeout: {why}; in {where}, frame {frames} of the case, after {seconds} s",
            "step": step, "action": action, "name": name, "frames": frames, "seconds": seconds,
            "limits": dict(limits)}


class Budget:
    """A case's limits while it runs (case_limits). Machine.watch calls it after
    every frame: past the frame limit or the wall-clock deadline it raises
    CaseTimeout, which ends the case like any error. A frame that never ends
    (the core hung) can't be seen from inside; the worker's watchdog thread
    watches `last` for that (worker_main). `notify(step, action, frames, name)`
    hears every step start (the worker passes it on to the runner)."""

    def __init__(self, limits: dict, notify=None):
        self.limits = {**LIMITS, **limits}
        self.notify = notify
        self.step, self.action, self.name = 0, "start", None
        self.fired: dict | None = None
        self.res: CaseResult | None = None
        self.m = None
        self.armed = False
        self.f0 = 0
        self.t0 = self.last = self.deadline = time.monotonic()
        self.frame_end = 0

    def arm(self, m, res: CaseResult) -> None:
        self.m, self.res = m, res
        self.f0 = m.frames
        self.t0 = self.last = time.monotonic()
        self.frame_end = self.f0 + int(self.limits["frames"])
        self.deadline = self.t0 + float(self.limits["seconds"])
        self.armed = True
        m.watch = self

    def disarm(self) -> None:
        self.armed = False
        if self.m is not None and self.m.watch is self:
            self.m.watch = None

    def at(self, step: int, action: str, name: str | None = None) -> None:
        self.step, self.action, self.name = step, action, name
        if self.notify:
            self.notify(step, action, self.m.frames - self.f0, name)

    def __call__(self, m) -> None:
        self.last = now = time.monotonic()
        if m.frames >= self.frame_end:
            self.expire("frames")
        if now >= self.deadline:
            self.expire("seconds")

    def expire(self, kind: str) -> None:
        if self.fired is None:
            self.fired = self.describe(kind)
        raise CaseTimeout(self.fired["message"])

    def describe(self, kind: str) -> dict:
        frames = (self.m.frames - self.f0) if self.m is not None else 0
        return _timeout_info(kind, self.limits, self.step, self.action, frames, time.monotonic() - self.t0,
                             self.name)


def _action_of(st: dict) -> str:
    act = next((k for k in st if k in STEP_ACTIONS), None)
    if act == "do":
        act = str(st["do"])
    return act or ("expect" if "expect" in st else "shot")


class Context:
    """What a running case can see: the machine, the battle, the last action."""

    def __init__(self, m, image: Path, outdir: Path, vars_: dict, names_):
        self.m = m
        self.image = image
        self.outdir = outdir
        self.vars = vars_
        self.names = names_
        self.battle = None
        self.last: dict = {}
        self.last_inflict: dict = {}
        self.thumbs: list = []
        self.songs: list[int] = []           # song ids the last listen / until_song / record step heard, in order
        self.played = 0.0                    # seconds the last until_song step's song played on (its `play`)
        self.screens: list[dict] = []        # every field Status screen read this case (status steps), in order
        self.used: dict = {}                 # the last field item use (use steps)
        self.walked: dict = {}               # the last walk step's result (fs7.emu.walk.walk_to)
        self.talked: dict = {}               # the last talk step's result
        self.transcript: list[str] = []      # pages the last talk/dialog step went through
        self.load: int | None = None         # the last warp step's map load: frames until the field loop ran (T185)
        self.world: dict = {}                # the last world / world_walk / world_battles step's result (T342)

    def font(self) -> dict:
        """The dialog font's VRAM against WINDOW.BIN on this image (fs7.emu.vram, T159): words that
        differ in the glyph image and its CLUT, and where. A damaged font also saves the VRAM as a PNG."""
        from .emu import vram
        v = vram.read(self.m)
        d = vram.damage(v, vram._window_tims(str(self.image))[1])
        if d["image"] or d["clut"]:
            vram.save_png(v, self.outdir / f"vram-{self.m.frames}.png")
        return d

    def glyphs(self, name: str) -> dict:
        """Where texture patch `name` (mod/graphics/patches, fs7.texpatch) shows on the screen now:
        {"mod": [(x, y), ...] where its texels are drawn, "ff7": [...] where FF7's texels of the same
        rectangle are} (T198)."""
        from . import texpatch
        return texpatch.on_screen(self.m.frame, name)

    def namespace(self) -> dict:
        from .emu import field as F
        from .emu import ram as R
        from .emu import savemap as SM
        from .emu.battle import condition_bit
        m, b = self.m, self.battle
        in_battle = b is not None and b.in_battle()
        actors = {k: a.as_dict() for k, a in b.actors().items()} if in_battle else {}
        ns = {
            "m": m, "R": R, "u8": m.u8, "u16": m.u16, "s16": m.s16, "u32": m.u32,
            "field_id": m.field_id(), "moment": m.u16(R.GAME_MOMENT), "gil": m.u32(R.GIL),
            "actors": actors, "a": actors,
            "party": {k: v for k, v in actors.items() if k < 4},
            "enemies": {k: v for k, v in actors.items() if k >= 4},
            "last": self.last, "before": self.last.get("before", {}), "after": self.last.get("after", {}),
            "last_inflict": self.last_inflict,
            "action": self.last.get("action"), "result": b.result if b else None,
            "messages": [t for _, t in b.messages] if b else [],
            "battle": b, "in_battle": in_battle,
            "text": F.shown(m), "windows": [w.as_dict() for w in F.windows(m)], "flat": F.flat,
            "column": b.status_column() if in_battle else None,
            "labels": b.labels() if in_battle else [],
            "magenta": lambda row: column_magenta(m, row),
            "has": lambda k, c: bool(actors.get(k, {}) and b.actor(k).status >> condition_bit(c) & 1),
            "conditions": lambda k: actors.get(k, {}).get("conditions", []),
            "savemap": lambda: SM.read(m), "names": self.names,
            "item": lambda n: self.names.id("item", n), "spell": lambda n: self.names.id("magic", n),
            "song": m.u16(R.SONG), "songs": list(self.songs), "played": self.played,
            "cue_id": lambda name: _cue_id(name), "cue_loaded": lambda name: cue_loaded(m, name),
            "screen": self.screens[-1] if self.screens else None, "screens": list(self.screens), "used": self.used,
            "bit": condition_bit, "status_name": lambda c: _status_name(c), "header_name": lambda c: _header_name(c),
            "var": lambda name: _var(m, name), "walked": self.walked, "talked": self.talked,
            "transcript": list(self.transcript), "said": lambda t: any(F.flat(t) in F.flat(x) for x in self.transcript),
            "movie_id": movie_id,
            "leader": _leader(m), "entity": lambda who: _entity(m, who), "free": lambda: _free(m),
            "font": self.font, "font_intact": lambda: not any(v for k, v in self.font().items() if k != "where"),
            "load": self.load,
            "glyphs": self.glyphs,
            "world": self.world,
        }
        ns.update(self.vars)
        return ns


def _var(m, name: str) -> int:
    from .emu import flags
    return flags.get(m, name)


def _leader(m) -> dict | None:
    from .emu import ram as R
    from .emu import walk as W
    if not R.field_loaded(m):
        return None
    try:
        return W.leader(m).as_dict()
    except Exception:          # noqa: BLE001 (no leader on this map: a None in the namespace)
        return None


def _entity(m, who) -> dict:
    from .emu import walk as W
    return W.entity(m, who).as_dict()


def _free(m) -> bool:
    from .emu import walk as W
    return W.free(m)


def _walk_target(spec) -> dict:
    """walk = [x, y] | {x, y} | {triangle} | "entity name" | entity index."""
    if isinstance(spec, list):
        return {"x": float(spec[0]), "y": float(spec[1])}
    if isinstance(spec, dict):
        bad = set(spec) - {"x", "y", "triangle", "to"}
        if bad:
            raise ScenarioError(f"walk: unknown keys {sorted(bad)} (x, y, triangle, to)")
        return dict(spec)
    return {"to": spec}


def movie_id(name, disc: int = 1) -> int:
    """A movie's id in a disc's MINT/MOVIE_ID.BIN (what the field's movie request carries)."""
    if isinstance(name, int) or str(name).isdigit():
        return int(name)
    from . import fieldmovie as fm
    for row in fm.load()["tables"][str(disc)]:
        if (row.get("name") or "").upper() == str(name).upper():
            return int(row["id"])
    raise ScenarioError(f"no movie {name!r} on disc {disc} (fs7 movie hooks)")


def _until_movie(m, limit: int, choices: list[str] | None = None) -> dict:
    """Run until the field asks for a movie (request 3/4), pressing Circle on
    finished windows, answering choices (the first option unless `choices`
    says) and keeping the offered name on a naming screen, like
    fs7.moviescene. Returns {id, frames} (id None: no movie)."""
    from .emu import field as F
    from .emu import ram as R
    start = m.frames
    choices = list(choices or [])
    named = False
    while m.frames - start < limit:
        if m.u8(R.REQUEST) in (3, 4):
            return {"id": m.u16(R.REQUEST_ARG), "frames": m.frames - start, "named": named}
        if m.u8(R.REQUEST) == F.NAMING:
            F.accept_name(m)
            named = True
            continue
        ws = F.windows(m)
        ask = next((w for w in ws if w.state == 6 and w.cursor is not None), None)
        if ask is not None and choices:
            F.choose(m, choices.pop(0))
        elif any(w.state in F.WAITING for w in ws):
            m.run(F.HAND_SETTLE)            # a choice's hand is placed a few frames after its text
            if not any(w.state == 6 and w.cursor is not None for w in F.windows(m)) or not choices:
                m.tap("circle", 4, 10)
        else:
            m.run(2)
    return {"id": None, "frames": m.frames - start, "state": R.snapshot(m)}


def _until_naming(m, limit: int, choices: list[str] | None = None) -> dict:
    """Run a scene on until its naming screen (a party member joins: FF7's MENU 0,6,n), pressing
    Circle on finished windows and answering choices (the first option unless `choices` says),
    keep the offered name, then run until the screen after it is up (T328: Kramer's join).
    Returns {named, frames, after}."""
    from .emu import field as F
    from .emu import ram as R
    start = m.frames
    choices = list(choices or [])
    while m.frames - start < limit:
        if m.u8(R.REQUEST) == F.NAMING:
            m.run(60)                   # let the screen settle, or Circle types a letter
            F.accept_name(m)
            m.run(240)                  # the screen after it (the PHS, for a join) fades in
            return {"named": True, "frames": m.frames - start, "after": R.snapshot(m)}
        ws = F.windows(m)
        ask = next((w for w in ws if w.state == 6 and w.cursor is not None), None)
        if ask is not None and choices:
            F.choose(m, choices.pop(0))
        elif any(w.state in F.WAITING for w in ws):
            m.run(F.HAND_SETTLE)
            if not any(w.state == 6 and w.cursor is not None for w in F.windows(m)) or not choices:
                m.tap("circle", 4, 10)
        else:
            m.run(2)
    return {"named": False, "frames": m.frames - start, "state": R.snapshot(m)}


def _until_battle(m, limit: int):
    """Run a scene on until the battle its field script starts is up (the
    Guard Scorpion's, the pillar's Bob), pressing Circle on finished windows
    and keeping offered names, and return (a Battle attached to it, info).
    The battle is "in" while no field map is in RAM (R.field_loaded), so
    `finish` and `in_battle` work as for `battle = ID` even when the call
    comes after the battle started loading (T294; T158 asked for this)."""
    from .emu import field as F
    from .emu import ram as R
    from .emu import walk as W
    from .emu.battle import MENU, Battle, present
    b = Battle(m)
    b.field_id = m.field_id()
    b.in_battle = lambda: not R.field_loaded(m)
    start = m.frames
    quiet = 0
    while not (b.in_battle() and m.u16(MENU) == 0xFFFF and m.brightness() > 10
               and any(k >= 4 for k in present(m)) and b._actors_valid()):
        if m.frames - start > limit:
            raise ScenarioError(f"no battle within {limit} frames ({R.snapshot(m)})")
        if b.in_battle() or m.u8(R.REQUEST) == 2:
            m.run(2)
            continue
        if m.u8(R.REQUEST) == F.NAMING:
            F.accept_name(m)
            continue
        ws = F.windows(m)
        if any(w.state == 6 and w.cursor is not None for w in ws):
            raise ScenarioError(f"a choice is up before the battle ({ws[0].lines}): answer it with a dialog step")
        if any(w.state in F.WAITING for w in ws):
            m.run(F.HAND_SETTLE)
            m.tap("circle", 4, 10)
            quiet = 0
            continue
        quiet += 1
        # a scene can wait on a line whose window isn't drawn until a button
        # (NMKIN_5's bomb scene): Circle now and then, never while the player walks
        if quiet % 60 == 0 and not W.free(m):
            m.tap("circle", 4, 10)
        m.run(2)
    # The actors are filled while the battle still swirls in, but a kill then doesn't stick (the
    # Pig Man's, BLIN68_2: finish timed out with the enemies alive). Wait for the battle loop:
    # the party's ATB is set, then ticks (a party all at 0xFFFF never ticks: the cap).
    from .emu.battle import U_ATB, ui_addr
    atb = lambda: tuple(m.u16(ui_addr(k) + U_ATB) for k in (0, 1, 2))   # noqa: E731
    seen, t0 = [atb()], m.frames
    while len(seen) < 3 and m.frames - t0 < 900:
        m.run(2)
        if atb() != seen[-1]:
            seen.append(atb())
    b.last = b.actors()
    m.hooks.append(b._watch)
    b._note("start", battle="field", frames=m.frames - start)
    return b, {"frames": m.frames - start, "field": b.field_id}


def _cue_id(name: str) -> int:
    from . import soundtrack as st
    return st.song_id(config.MOD, name)


def cue_loaded(m, name: str) -> bool:
    """The loaded field map carries this cue: an AKAO header with the cue's song id
    and the mod's stamp (fs7.soundtrack.STAMP) in the field DAT in RAM."""
    from . import soundtrack as st
    from .emu import ram as R
    sid = _cue_id(name)
    data = m.read(R.FIELD_DAT, 80000)
    at = data.find(b"AKAO")
    while at >= 0:
        if int.from_bytes(data[at + 4:at + 6], "little") == sid and data[at + 10:at + 16] == st.STAMP:
            return True
        at = data.find(b"AKAO", at + 4)
    return False


def _field_name(m) -> str | None:
    try:
        data = json.loads((config.WORK / "scenes-disc1.json").read_text())
    except (OSError, ValueError):
        return None
    fid = m.field_id()
    return next((f["name"] for f in data.get("fields", []) if f.get("id") == fid), None)


def column_magenta(m, row: int) -> int:
    """Magenta pixels in the party window's STATUS column, party row `row`
    (where the battle condition labels are drawn; T065)."""
    import numpy as np
    f = m.frame
    if f is None:
        return 0
    sx, sy = f.shape[1] / 320, f.shape[0] / 240
    y0 = int((178 + 16 * row) * sy)
    crop = f[y0:int(y0 + 18 * sy), int(178 * sx):int(270 * sx), :3].astype(int)
    return int(np.count_nonzero((crop[..., 0] > 150) & (crop[..., 2] > 150) & (crop[..., 1] < 100)))


def _actor(v) -> int | None:
    if v is None or v == "default":
        return None
    if isinstance(v, int):
        return v
    s = str(v).strip().lower()
    mm = re.fullmatch(r"(enemy|party)\s*(\d)", s)
    if mm:
        return int(mm.group(2)) + (3 if mm.group(1) == "enemy" else -1)
    return int(s, 0)


def run_step(ctx: Context, st: dict, res: CaseResult, idx: int) -> dict:
    from .emu import field as F
    from .emu import ram as R
    from .emu.battle import Battle
    m = ctx.m
    out = {"step": idx, "name": st.get("name")}
    t0, f0 = time.time(), m.frames
    if st.get("when") is not None:
        check = evaluate(ctx, st["when"])
        if "error" in check:
            raise ScenarioError(f"step {idx} when {st['when']!r}: {check['error']}")
        if not check["ok"]:
            out.update(skipped=True, when=st["when"], why=check["value"])
            return out
    act = next((k for k in st if k in STEP_ACTIONS), None)
    if act == "do":
        act = st["do"]
        st = {**st, act: st.get("what", True)}
    out["action"] = act
    shots_every = st.get("sheet")
    thumbs: list = []
    listening = bool(st.get("record")) or act in ("listen", "until_song")
    if listening:
        ctx.songs = []

        def hear(mm):
            sid = mm.u16(R.SONG)
            if not ctx.songs or ctx.songs[-1] != sid:
                ctx.songs.append(sid)
        m.hooks.append(hear)
        m.record()

    def grab(mm):
        if shots_every and (mm.frames - f0) % int(shots_every) == 0 and mm.frame is not None:
            from PIL import Image
            thumbs.append(Image.fromarray(mm.frame).resize(THUMB))
    b = ctx.battle
    who = st.get("who")
    target = _actor(st.get("target"))
    if act == "battle":
        ctx.battle = b = Battle(m).start(int(st["battle"]))
        for toggle in ("freeze", "immortal", "full_atb"):
            if st.get(toggle):
                b.toggle(toggle)
        if st.get("hold_atb") is not None:        # these actors (party slots too) never get a turn
            b.freeze(*(_actor(k) for k in _list(st["hold_atb"])))
        out["battle"] = int(st["battle"])
    elif act == "freeze_enemies":
        b.freeze_enemies()
    elif act == "set_hp":
        import struct
        from .emu.battle import A_HP, U_HP, actor_addr, ui_addr
        for k, hp in (st["set_hp"].items() if isinstance(st["set_hp"], dict) else
                      [(k, st["set_hp"]) for k in b.enemies()]):
            k = _actor(k)
            m.poke(actor_addr(k) + A_HP, struct.pack("<II", int(hp), int(hp)))
            m.poke(ui_addr(k) + U_HP, struct.pack("<H", min(int(hp), 0xFFFF)))
        out["set_hp"] = st["set_hp"]
    elif act == "turn":
        out["slot"] = b.wait_turn(None if st["turn"] in (True, "any") else int(st["turn"]))
    elif act in ("attack", "magic", "summon", "item", "limit"):
        if b is None:
            raise ScenarioError(f"step {idx}: {act} needs a battle step first")
        what = st[act]
        if act == "item":
            what = ctx.names.id("item", what) if not isinstance(what, int) else what
        elif act == "magic":
            what = ctx.names.id("magic", what)
        elif act == "summon":
            what = ctx.names.id("summon", what)
        elif act == "limit" and not elaine_reels_for(m, what, who):
            what = limit_row(m, what, who)
        elif act == "attack":
            target = _actor(st.get("target", what if what is not True else None))
            what = None
        if act == "limit" and elaine_reels_for(m, st[act], who):
            entry = elaine_limit(b, str(st[act]), who, shots=grab if shots_every else None)
        elif st.get("hold"):
            entry = b.act(act, what, target, who, wait=False, hold=True)
        elif act == "magic" and "until_condition" in st:
            # Status spells can miss. Stop as soon as the effect lands:
            # casting Mini or Toad again would reverse the transformation.
            for casts in range(1, 9):
                entry = b.act(act, what, target, who, shots=grab if shots_every else None)
                if b.actor(target).has(st["until_condition"]):
                    break
            out["casts"] = casts
        else:
            entry = b.act(act, what, target, who, shots=grab if shots_every else None)
        ctx.last = entry
        out.update({k: entry.get(k) for k in ("who", "action", "command_id", "target", "before", "after")})
    elif act == "confirm":
        entry = b.confirm(_actor(st["confirm"]) if st["confirm"] is not True else None,
                          shots=grab if shots_every else None)
        ctx.last = entry
        out.update({k: entry.get(k) for k in ("who", "action", "target", "before", "after")})
    elif act == "inflict":
        via = st.get("via")            # [party slot, item]: an action on the member refreshes its STATUS list
        if via is not None:
            via = (int(via[0]), ctx.names.id("item", via[1]))
        out["inflict"] = ctx.last_inflict = b.inflict(_actor(st.get("on", 0)), *_list(st["inflict"]),
                                                      until_shown=bool(st.get("until_shown")), via=via,
                                                      keep=bool(st.get("keep")))
        b.actors()
    elif act == "clear":
        b.clear(_actor(st.get("on", 0)), *_list(st["clear"]))
    elif act == "finish":
        out["result"] = b.finish(kill=st.get("kill", True))
    elif act == "spoils":
        out["spoils"] = b.spoils(kill=st.get("kill", True), limit=int(st.get("frames", 6000)))
    elif act == "run":
        n = int(st["run"])
        for i in range(n):
            m.run(1, st.get("buttons"))
            grab(m)
    elif act == "tap" and st.get("until_shown"):
        # press again and again until a window with text opens: a cabinet, a sign or a person whose
        # script takes the press only once its own startup is over (T497: kramer-gbike-arcade's one
        # tap right after the warp only worked at one load timing)
        limit, t0, presses = int(st.get("frames", 1200)), m.frames, 0
        while not any(w.text.strip() for w in F.windows(m)):
            if m.frames - t0 > limit:
                raise AssertionError(f"tap {st['tap']}: no window in {limit} frames ({presses} presses, {R.snapshot(m)})")
            m.run(8, st["tap"])
            presses += 1
            for _ in range(30):
                m.run(1)
                if any(w.text.strip() for w in F.windows(m)):
                    break
        out["presses"] = presses
    elif act == "tap":
        m.tap(st["tap"])
    elif act == "wait_text":
        w = F.wait_text(m, st["wait_text"], int(st.get("frames", 6000)))
        out["window"] = w.as_dict()
    elif act == "choose":
        out["window"] = F.choose(m, str(st["choose"]), int(st.get("frames", 600))).as_dict()
    elif act == "advance":
        F.advance(m, int(st.get("frames", 3000)))
    elif act == "warp":
        m.warp(*warp_entry(st["warp"]))
        ctx.load = out["load"] = m.last_load
    elif act == "setup":
        res.setup = _apply_setup(ctx, st["setup"])
    elif act == "status":
        from .emu import menu
        screen = menu.status(m, int(st["status"]), int(st.get("page", 0)))
        ctx.screens.append(screen)
        out["screen"] = {k: v for k, v in screen.items() if k != "labels"}
    elif act == "use":
        from .emu import menu
        item = ctx.names.id("item", st["use"]) if not isinstance(st["use"], int) else st["use"]
        ctx.used = menu.use_item(m, item, int(st.get("target", 0)))
        out["use"] = ctx.used
    elif act == "close_menu":
        from .emu import menu
        menu.close(m)
    elif act == "listen":
        m.run(int(float(st["listen"]) * 60))
    elif act == "until_song":
        want = int(st["until_song"]) if not isinstance(st["until_song"], str) else _cue_id(st["until_song"])
        from .emu.boot import Timeout
        ctx.played = 0.0
        try:
            m.run_until(lambda: m.u16(R.SONG) == want, int(st.get("frames", 1800)))
        except Timeout:
            res.ok = False
            res.checks.append({"expect": f"song {want} starts within {st.get('frames', 1800)} frames", "ok": False,
                               "step": idx, "value": f"heard {ctx.songs}"})
        else:
            if st.get("play"):
                ctx.played = out["played"] = play_song(m, want, float(st["play"]))
    elif act == "walk":
        from .emu import walk as W
        if st.get("battles") is False:
            W.ready(m)
            out["encounters_were"] = W.no_encounters(m)
        limit, f0, moves = int(st.get("frames", 3600)), m.frames, []
        while True:
            r = W.walk_to(m, **_walk_target(st["walk"]), run=bool(st.get("running")), near=float(st.get("near", 8)),
                          limit=max(60, limit - (m.frames - f0)), stop=bool(st.get("stop", True)))
            # wait_moves = N: a scripted move of the leader (Mt. Corel's rail hops) that gives control back
            # within N frames, with no window or request, is waited out and the walk goes on (T204)
            if not (st.get("wait_moves") and str(r["stopped"]).startswith("scene") and len(moves) < 8):
                break
            g0, why = m.frames, r["stopped"]
            while W.interrupted(m) and m.frames - g0 < int(st["wait_moves"]):
                m.run(2)
            if W.interrupted(m):
                break
            moves.append({"why": why, "frames": m.frames - g0, "at": [round(v) for v in W.position(m)]})
        if moves:
            r = {**r, "frames": m.frames - f0, "moves": moves}
        ctx.walked = out["walk"] = r
    elif act == "talk":
        from .emu import walk as W
        r = W.talk(m, st["talk"], limit=int(st.get("frames", 2400)), run=bool(st.get("running")))
        ctx.talked = out["talk"] = r
        ctx.transcript = [w["text"] for w in r["windows"]]
        if st.get("choices") is not None or st.get("dialog") is not None:
            d = F.converse(m, [str(c) for c in _list(st.get("choices"))])
            ctx.transcript = d["texts"]
            out["dialog"] = d
    elif act == "place":
        from .emu import walk as W
        tgt = _walk_target(st["place"])
        if "to" in tgt:                    # beside an entity: the first walkmesh spot around it (T187)
            e = W.entity(m, tgt.pop("to"))
            if e.x is None:
                raise ScenarioError(f"place: entity {e.name!r} has no position (not placed on this map)")
            for dx, dy in ((0, -120), (0, 120), (-120, 0), (120, 0), (0, -240), (0, 240), (-240, 0), (240, 0)):
                try:
                    out["place"] = W.place(m, x=e.x + dx, y=e.y + dy)
                    break
                except W.WalkError:
                    continue
            else:
                raise ScenarioError(f"place: no walkmesh beside {e.name!r} at ({e.x:.0f}, {e.y:.0f})")
        else:
            out["place"] = W.place(m, **tgt)
    elif act == "face":
        from .emu import walk as W
        spec = st["face"]
        if isinstance(spec, list):
            out["face"] = W.face(m, float(spec[0]), float(spec[1]))
        else:
            e = W.entity(m, spec)
            out["face"] = W.face(m, e.x, e.y)
    elif act == "vars":
        out["vars"] = _set_vars(m, st["vars"])
    elif act == "dialog":
        d = F.converse(m, [str(c) for c in _list(st.get("choices", st["dialog"] if st["dialog"] is not True else None))],
                       limit=int(st.get("frames", 6000)))
        ctx.transcript = d["texts"]
        out["dialog"] = d
    elif act == "until_movie":
        want = movie_id(st["until_movie"], st.get("disc", 1))
        got = _until_movie(m, int(st.get("frames", 3600)), choices=[str(c) for c in _list(st.get("choices"))])
        out["movie"] = got
        if got.get("id") != want:
            res.ok = False
            res.checks.append({"expect": f"the field asks for movie {st['until_movie']} (id {want}) within "
                               f"{st.get('frames', 3600)} frames", "ok": False, "step": idx, "value": got})
    elif act == "until_free":
        from .emu import walk as W
        out["free_after"] = W.until_free(m, limit=int(st.get("frames", 6000)))
    elif act == "materia":                    # the Materia screen of party slot N: one materia off and back on
        from .emu import menu as MENU
        out["materia"] = MENU.materia_move(m, int(st["materia"]))
    elif act == "until_battle":
        ctx.battle, out["until_battle"] = _until_battle(m, int(st.get("frames", 6000)))
    elif act == "until_naming":
        got = _until_naming(m, int(st.get("frames", 6000)), choices=[str(c) for c in _list(st.get("choices"))])
        out["naming"] = got
        if not got.get("named"):
            res.ok = False
            res.checks.append({"expect": f"a naming screen within {st.get('frames', 6000)} frames", "ok": False,
                               "step": idx, "value": got})
    elif act in ("world", "world_walk", "world_battles"):
        from .emu import world as WM
        if act == "world":
            ctx.world = WM.enter(m, int(st["world"]))
        elif act == "world_walk":
            x, z = st["world_walk"]
            ctx.world = WM.walk_to(m, float(x), float(z), limit=int(st.get("frames", 20000)))
        else:
            ctx.world = WM.wander(m, ctx.image, int(st["world_battles"]), st.get("box", [0, 0, *WM.SIZE]),
                                  st.get("ground", "forest"), int(st.get("seed", 1)),
                                  limit=int(st.get("frames", 200000)))
        if ctx.world.get("at") is None:
            ctx.world["at"] = list(WM.pos(m))
        out["world"] = ctx.world
    if listening:
        m.hooks.remove(hear)
        pcm = m.recorded()
        out["audio"] = _save_audio(ctx, res, st, idx, pcm)
    out["frames"] = m.frames - f0
    out["seconds"] = round(time.time() - t0, 2)
    if thumbs:
        name = f"{_slug(res.case)}-{idx:02d}-sheet.png" if res.case else f"{idx:02d}-sheet.png"
        contact(thumbs, ctx.outdir / name)
        out["sheet"] = name
        res.shots.append(name)
    if st.get("shot"):
        name = (f"{_slug(res.case)}-" if res.case else "") + f"{_slug(str(st['shot']))}.png"
        m.shot(ctx.outdir / name)
        out["shot"] = name
        res.shots.append(name)
    for e in _list(st.get("expect")):
        check = evaluate(ctx, e)
        check["step"] = idx
        res.checks.append(check)
        if not check["ok"]:
            res.ok = False
    out["state"] = R.snapshot(m)
    return out


def play_song(m, song: int, seconds: float) -> float:
    """Run while the sound driver still plays `song`, `seconds` at most (stops on the frame it moves
    on, e.g. a jingle's resume of the map's music); the seconds it ran. until_song stops on the
    frame its song starts, so this is what puts the song itself in the step's recording."""
    from .emu import ram as R
    n, limit = 0, int(round(seconds * 60))
    while n < limit and m.u16(R.SONG) == song:
        m.run(1)
        n += 1
    return round(n / 60, 2)


def limit_row(m, slot, who) -> int:
    """Limit menu row of slot "L-N" for party slot `who` (default 0): the
    menu lists the current level's learned Snap!s in slot order."""
    from .emu import savemap as SM
    if isinstance(slot, int):
        return slot
    level, n = (int(x) for x in str(slot).split("-"))
    char = SM.party(m)[who or 0]
    learned = SM.read_char(m, char)["learned"]
    row = sum(1 for k in range(1, n) if f"{level}-{k}" in learned)
    if f"{level}-{n}" not in learned:
        raise ScenarioError(f"Snap! {slot} is not learned (learned: {learned})")
    return row


ELAINE_SLOTS = ("1-1", "1-2", "2-1", "2-2", "3-1", "3-2", "4-1")   # her limits 0x95-0x9B (as performed_tifa_slot)


def elaine_reels_for(m, slot, who) -> bool:
    """Named Elaine slots need the scenario's per-move animation proof and retry logic."""
    from . import limits
    from .emu import savemap as SM
    return not isinstance(slot, int) and SM.party(m)[who or 0] == limits.CHARACTERS.index("tifa")


def elaine_limit(b, slot: str, who, shots=None, frames: int = 3000) -> dict:
    """Elaine's Snap! in `slot` ("L-N") through her slot reels (fs7.snaprec.reels: one reel per learned
    Snap! of her level and below, each stopped with Circle; the chain then plays them in order on the
    game's target, a Miss skipping its Snap!). A reel stopped at the wrong frame is a Miss, so the reels
    are retried from a save state at the recorder's timings until the Snap!'s own body clip plays
    (snaprec.performed_tifa_slot). `action` is the Snap!'s id when its clip played, else the last one that
    did (None: none); the menu's own action is the chain's first Snap! (`menu_action`), so it can't tell.
    `chain` lists the limit ids whose clips played; `tries` each timing's [reel_start, slots, menu_action]."""
    from .emu import ram as R
    from .emu.battle import MENU, MENU_ACTION, REEL_START, TIFA_REELS
    m = b.m
    want = 44 + ELAINE_SLOTS.index(slot)          # body slots 44-50: her seven Snap!s' clips
    k = b.wait_turn(who)
    anim = R.ANIM_SLOT + R.BATTLE_MODEL_STRIDE * k
    before = b.snapshot()
    state = m.save_state()
    tried = []
    starts = (REEL_START, *range(REEL_START + 2, REEL_START + 34, 2))
    for start in starts:
        if tried:
            m.load_state(state)
        b._command(k, "limit")
        m.tap("circle", 4, 2)
        m.run_until(lambda: m.u16(MENU) == TIFA_REELS, 120, what="Elaine's slot reels")
        b.stop_reels(start, shots)
        menu_action = m.u16(MENU_ACTION) + 0x80
        played, t = [], m.frames
        while b.actor(k).atb == 0xFFFF and m.frames - t < frames and b.in_battle():
            m.run(1)
            if shots:
                shots(m)
            s = m.u8(anim)
            if 44 <= s <= 50 and s not in played:
                played.append(s)
        tried.append([start, played, menu_action])
        if want in played:
            break
    m.run(30)
    chain = [0x95 + s - 44 for s in played]       # her limits 0x95-0x9B, in slot order
    lid = 0x95 + want - 44
    entry = b._note("limit", who=k, what=slot, target=None, reel_start=start, tries=tried, chain=chain,
                    menu_action=menu_action)
    entry.update(command_id=20, action=lid if lid in chain else (chain[-1] if chain else None), before=before,
                 after=b.snapshot())
    return entry


def evaluate(ctx: Context, expr: str | bool) -> dict:
    if isinstance(expr, bool):
        return {"expect": expr, "ok": expr, "value": expr}
    try:
        ns = ctx.namespace()
        value = eval(expr, {"__builtins__": __builtins__}, ns)   # noqa: S307 (repo-local test files)
        return {"expect": expr, "ok": bool(value), "value": _short(value)}
    except Exception as e:
        return {"expect": expr, "ok": False, "error": f"{type(e).__name__}: {e}"}


def _short(v):
    s = v if isinstance(v, (bool, int, float, type(None))) else repr(v)
    return s if not isinstance(s, str) or len(s) < 300 else s[:300] + "…"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


def _save_audio(ctx: Context, res: CaseResult, st: dict, idx: int, pcm) -> dict:
    """A recorded step as a WAV in the report folder, listed for the review board:
    cue (mod/music name), song (AKAO id), file (relative to the report folder),
    score_sha1 (fs7.soundtrack.score_sha1), map, event, seconds, songs heard."""
    from . import soundtrack as st_
    if not len(pcm):                       # nothing heard (the step took no frames): no take to list
        return {"file": None, "seconds": 0, "songs": list(ctx.songs)}
    label = st.get("record") if isinstance(st.get("record"), str) else st.get("name") or f"step{idx}"
    name = (f"{_slug(res.case)}-" if res.case else "") + f"{idx:02d}-{_slug(str(label))}.wav"
    ctx.m.save_wav(ctx.outdir / name, pcm)
    heard = [x for x in ctx.songs if x]
    want = st.get("until_song")
    if want is not None:
        song = int(want) if not isinstance(want, str) else _cue_id(want)
        if not (st.get("play") and song in heard):
            song = None                     # the wait before the song (or it never came): a take of no cue
    else:                                   # the song the step brought in (else what was already playing)
        song = heard[-1] if heard else 0
    fname = _field_name(ctx.m)
    cue = None if song is None else st.get("cue") or (st_.cue_for_song(config.MOD, song, fname) if song else None)
    entry = {"cue": cue, "song": song, "file": name,
             "score_sha1": st_.score_sha1(config.MOD, cue) if cue else None,
             "map": fname, "field_id": ctx.m.field_id(), "event": st.get("name") or label,
             "seconds": round(len(pcm) / max(1, ctx.m.sample_rate), 2),
             "songs": list(ctx.songs), "case": res.case}
    res.audio.append(entry)
    return entry


def _status_name(c) -> str | None:
    """The mod's status-screen name of a condition ([status] in menus.toml)."""
    from .emu.battle import condition_bit, condition_table
    return condition_table()[condition_bit(c)]["name"]


def _header_name(c) -> str:
    from .emu.battle import condition_bit
    from .emu.menu import header_name
    return header_name(condition_bit(c))


def _apply_setup(ctx: Context, data: dict) -> dict:
    from .emu import savemap as SM
    setup = SM.Setup.parse(data, ctx.names)
    state = SM.apply(ctx.m, setup)
    return {"asked": data, "took": _jsonable(state)}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def contact(images: list, path: Path, cols: int = 8, size: tuple[int, int] = THUMB) -> Path:
    from PIL import Image
    w, h = size
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (w * min(cols, len(images)), h * rows))
    for i, im in enumerate(images):
        sheet.paste(im.convert("RGB").resize(size), (w * (i % cols), h * (i // cols)))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def prepare(m, image: Path, scenario: Scenario, vars_: dict, outdir: Path, names_, log=print,
            res: CaseResult | None = None) -> Context:
    """Start + setup of a case (what the play server runs before handing over)."""
    res = res or CaseResult(scenario.name, "")
    m.hooks.clear()                   # a battle hook left over from the previous case
    ctx = Context(m, image, outdir, vars_, names_)
    data = fill({k: v for k, v in scenario.data.items() if k in ("start", "setup")}, vars_)
    res.start = reach_start(m, image, data.get("start", {}), log=log)
    if data.get("setup"):
        res.setup = _apply_setup(ctx, data["setup"])
    return ctx


def run_case(m, image: Path, scenario: Scenario, case: str, vars_: dict, outdir: Path, names_,
             log=print, until: int | None = None, checks: bool = True, budget: Budget | None = None) -> CaseResult:
    """Run one case: start, setup, steps (only the first `until` when
    given; the play server uses that), expectations unless `checks` is
    False. Errors are recorded, not raised. With a `budget`, a case past its
    frame or wall-clock limit stops there and fails as a timeout."""
    res = CaseResult(scenario.name, case, xfail=xfail_of(scenario, case, vars_))
    t0, f0 = time.time(), m.frames
    for k in ("snap", "save"):
        if isinstance(vars_.get(k), dict) and vars_[k].get("error"):
            res.ok, res.error = False, vars_[k]["error"]
            _finish_case(res, outdir, False, log)
            return res
    if budget is not None:
        budget.arm(m, res)
    try:
        ctx = prepare(m, image, scenario, vars_, outdir, names_, log=log, res=res)
        steps = fill(scenario.data.get("step", []), vars_)
        for i, st in enumerate(steps, 1):
            if until is not None and i > until:
                break
            if not checks:
                st = {k: v for k, v in st.items() if k not in ("expect", "shot", "sheet")}
            if budget is not None:
                budget.at(i, _action_of(st), st.get("name"))
            res.steps.append(run_step(ctx, st, res, i))
    except Exception as e:
        res.ok = False
        res.error = f"{type(e).__name__}: {e}"
        res.steps.append({"error": res.error, "trace": traceback.format_exc(limit=6)})
        try:
            m.shot(outdir / _error_png(case))
            res.shots.append(_error_png(case))
        except Exception:
            pass
    finally:
        if budget is not None:
            budget.disarm()
    if budget is not None and budget.fired:      # (also when a helper swallowed the CaseTimeout)
        res.ok, res.error, res.timeout = False, budget.fired["message"], budget.fired
        res.timeout["state"] = _snapshot(m)
        m.recording = None                       # a listen step cut short
        m.hooks.clear()
    res.seconds = round(time.time() - t0, 2)
    res.frames = m.frames - f0
    _finish_case(res, outdir, checks, log)
    return res


def _error_png(case: str) -> str:
    return f"{_slug(case) if case else 'case'}-error.png"


def _snapshot(m) -> dict | None:
    from .emu import ram as R
    try:
        return R.snapshot(m)
    except Exception:          # noqa: BLE001 (a report extra)
        return None


def _finish_case(res: CaseResult, outdir: Path, checks: bool, log) -> None:
    """The case's contact sheet and its console line."""
    if res.shots and checks:
        from PIL import Image
        contact([Image.open(outdir / s) for s in res.shots if (outdir / s).exists()],
                outdir / f"{_slug(res.case) if res.case else 'case'}-contact.png", cols=4, size=(320, 240))
    res.verdict = verdict(res)
    log(f"  {_verdict_label(res.as_dict())} {res.scenario}{'/' + res.case if res.case else ''} "
        f"({res.seconds:.1f}s, {res.frames} frames){': ' + res.error if res.error else ''}"
        + "".join(f"\n      x {c['expect']}: {c.get('error') or c.get('value')}" for c in res.checks if not c["ok"])
        + (f"\n      expected to fail ({res.xfail['task']}): {res.xfail['reason']}" if res.verdict == "XFAIL" else "")
        + (f"\n      marked expected-fail for {res.xfail['task']} ({res.xfail['reason']}) but it passed: "
           f"remove the xfail if {res.xfail['task']} fixed it" if res.verdict == "XPASS" else ""))


def _verdict_label(c: dict) -> str:
    """The console's and the report's verdict: PASS, FAIL, FAIL (timeout), XFAIL (T195), XFAIL (timeout, T195), XPASS (T195)."""
    v = c.get("verdict") or verdict(c)
    task = (c.get("xfail") or {}).get("task")
    if v == "XFAIL":
        return f"XFAIL ({'timeout, ' if c.get('timeout') else ''}{task})"
    if v == "XPASS":
        return f"XPASS ({task})"
    return "FAIL (timeout)" if v == "FAIL" and c.get("timeout") else v


# -- the worker process ----------------------------------------------------------------
#
# `run` (the runner) never loads the core: it starts a worker, `python -c "from fs7.scenario
# import worker_main; worker_main(FD, RUNNER_PID)"`, and talks to it over a socket pair
# (multiprocessing Connection, pickled tuples):
#   runner -> worker: ("init", image, saves folder) once, ("case", job) per case, ("quit",)
#   worker -> runner: ("ready",) | ("fatal", error); per case ("log", line)..., ("step", i, action,
#                     frames, name)... and ("result", CaseResult as JSON data, hung)
# One worker (one Machine) serves case after case. A case past its frames or seconds stops inside
# the worker (Budget), which goes on; a frame that never ends is seen by the worker's watchdog
# thread, which sends the result and ends the process (`hung`); a worker that dies or goes silent
# is killed and reaped by the runner. The next case then gets a new worker.

class _LazyNames:
    """fs7.emu.names.load(image) on first use: a worker reads the disc's KERNEL
    names only when a step names something."""

    def __init__(self, image: Path):
        self._image = str(Path(image).resolve())
        self._names = None

    def __getattr__(self, name):
        if self._names is None:
            from .emu import names as N
            self._names = N.load(self._image)
        return getattr(self._names, name)


def _plain(res: CaseResult) -> dict:
    """A CaseResult as the JSON data report.json gets (what crosses the pipe)."""
    return json.loads(json.dumps(_jsonable(res.as_dict()), default=str))


class _WorkerChild:
    def __init__(self, conn, runner: int):
        self.conn, self.runner = conn, runner
        self.lock = threading.Lock()          # one sender at a time: the main thread or the watchdog
        self.m = None
        self.image: Path | None = None
        self.names: _LazyNames | None = None
        self.budget: Budget | None = None     # the running case's
        self.outdir: Path | None = None

    def send(self, *msg) -> None:
        with self.lock:
            self.conn.send(msg)

    def serve(self) -> None:
        while True:
            try:
                msg = self.conn.recv()
            except (EOFError, OSError):       # the runner is gone
                break
            if msg[0] == "init":
                try:
                    from .emu.boot import Machine
                    self.image = Path(msg[1])
                    self.m = Machine(self.image, saves=msg[2])   # the runner's folder: it goes with the worker
                    self.names = _LazyNames(self.image)
                except Exception as e:        # noqa: BLE001 (the runner raises it)
                    self.send("fatal", f"{type(e).__name__}: {e}")
                    break
                self.send("ready")
            elif msg[0] == "case":
                self.run(msg[1])
            else:
                break
        if self.m is not None:
            self.m.close()

    def run(self, job: dict) -> None:
        s = Scenario(job["name"], Path(job["path"]), job["data"])
        self.outdir = Path(job["outdir"])
        budget = Budget(job["limits"], notify=lambda *at: self.send("step", *at))
        self.budget = budget
        try:
            res = run_case(self.m, self.image, s, job["case"], job["vars"], self.outdir, self.names,
                           log=lambda line: self.send("log", line), budget=budget)
            data = _plain(res)
        except Exception as e:                # noqa: BLE001 (a bug in the runner itself: this case fails)
            data = _plain(CaseResult(s.name, job["case"], ok=False, error=f"{type(e).__name__}: {e}",
                                     steps=[{"error": traceback.format_exc(limit=8)}]))
        with self.lock:                       # (blocks for good if the watchdog is reporting a hang)
            self.budget = None
            self.conn.send(("result", data, False))

    def watchdog(self) -> None:
        """Ends this process when the runner is gone, and reports a case whose frame
        never ends (no frame for `stall` s) or that is still busy WATCHDOG_GRACE s past
        its seconds without reaching a frame boundary (where Budget would stop it)."""
        while True:
            time.sleep(0.25)
            if os.getppid() != self.runner:
                os._exit(0)
            b = self.budget
            if b is None or not b.armed:
                continue
            now = time.monotonic()
            if now - b.last >= b.limits["stall"]:
                kind = "stall"
            elif now >= b.deadline + WATCHDOG_GRACE:
                kind = "seconds"
            else:
                continue
            with self.lock:
                if self.budget is not b or not b.armed:
                    continue                  # it finished meanwhile
                try:
                    self.conn.send(("result", self.hung(b, kind), True))
                finally:
                    os._exit(3)               # the main thread may never come back from the core

    def hung(self, b: Budget, kind: str) -> dict:
        """The running case's result so far, failed as a timeout, with the last frame as a
        screenshot (the main thread is stuck in the core or in a loop: read, don't wait)."""
        info = b.describe(kind)
        res = b.res                           # (armed: run_case set it)
        try:
            data = _plain(res)
        except Exception:                     # noqa: BLE001 (it changed while being read)
            data = _plain(CaseResult(res.scenario, res.case, steps=list(res.steps)))
        info["state"] = _snapshot(self.m)
        data.update(ok=False, error=info["message"], timeout=info, frames=info["frames"], seconds=info["seconds"])
        data["steps"].append({"error": info["message"], "step": b.step, "action": b.action, "name": b.name})
        try:
            self.m.shot(self.outdir / _error_png(res.case))
            data["shots"].append(_error_png(res.case))
        except Exception:                     # noqa: BLE001 (no frame yet)
            pass
        out = CaseResult(**data)
        try:
            _finish_case(out, self.outdir, True, lambda line: self.conn.send(("log", line)))
        except Exception:                     # noqa: BLE001
            pass
        return _plain(out)


def worker_main(fd: int, runner: int) -> None:
    """The worker process `run` starts (see above): file descriptor `fd` is its
    end of the socket pair, `runner` the runner's pid (it exits when that
    process is gone)."""
    from multiprocessing.connection import Connection

    from .emu.libretro import block_sigchld
    # Ctrl-C is the runner's (it ends this process). Blocked, not just ignored: a worker traced
    # through an old core's PT_TRACE_ME stops even on an ignored signal (T133).
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    block_sigchld()                                # before any thread (fs7.emu.libretro)
    child = _WorkerChild(Connection(fd), runner)
    threading.Thread(target=child.watchdog, daemon=True, name="scenario-watchdog").start()
    child.serve()


def _end_process(proc: subprocess.Popen, wait: float = 0.0) -> None:
    """End `proc` for good and reap it, also when a signal stopped it. With a core
    from before T133 the worker is traced by the runner: a signal stops it,
    subprocess reports it gone (-<signal>) while it is still there, and even
    SIGKILL waits until its tracer lets it go (PT_KILL; cf. fs7.play.smoke.stop_server)."""
    if proc.returncode is None and wait:
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass
    if proc.returncode is not None:
        try:
            if os.waitpid(proc.pid, os.WNOHANG)[0]:     # a traced child is reported twice: stop, then end
                return
        except ChildProcessError:                       # reaped: gone
            return
    try:
        os.kill(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    ptrace = None
    if sys.platform == "darwin":
        import ctypes
        ptrace = ctypes.CDLL(None, use_errno=True).ptrace
        ptrace.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    for _ in range(20):
        if ptrace is not None:
            ptrace(8, proc.pid, None, 0)                # PT_KILL; fails harmlessly unless it is our stopped tracee
        try:
            _, status = os.waitpid(proc.pid, 0)
        except ChildProcessError:
            break
        if not os.WIFSTOPPED(status):                   # a tracee reports its stops (the kill's too) first
            break
    if proc.returncode is None:
        proc.returncode = -signal.SIGKILL


class _Worker:
    """The runner's side of a worker process: started on the first case, kept
    while cases come back, replaced after one that hung or killed it."""

    def __init__(self, image: Path, log=print):
        self.image, self.log = Path(image).resolve(), log
        self.proc: subprocess.Popen | None = None
        self.conn = None
        self.saves: str | None = None         # the worker's memory cards (removed with it, also a killed one)
        self.started = 0                      # worker processes started (1 + restarts)

    def start(self) -> None:
        import socket
        import tempfile
        from multiprocessing.connection import Connection
        self.saves = tempfile.mkdtemp(prefix="fs7-scenario-worker-")
        mine, theirs = socket.socketpair()
        try:
            self.proc = subprocess.Popen(      # -P: nothing from the current directory shadows a module
                [sys.executable, "-P", "-c",
                 f"from fs7.scenario import worker_main; worker_main({theirs.fileno()}, {os.getpid()})"],
                pass_fds=(theirs.fileno(),), stdin=subprocess.DEVNULL)
        except BaseException:
            mine.close()
            raise
        finally:
            theirs.close()
        self.conn = Connection(mine.detach())
        self.started += 1
        self.conn.send(("init", str(self.image), self.saves))
        msg = self._wait(time.monotonic() + STARTUP_LIMIT)
        if msg[0] != "ready":
            code = self.stop()
            raise ScenarioError(f"the scenario worker did not start: {msg[1] if msg[0] == 'fatal' else msg[0]} "
                                f"(exit {code})")

    def _wait(self, until: float, step: dict | None = None) -> tuple:
        """The worker's next answer ("ready", "fatal" or "result"), passing its log lines
        on; ("late",) once `until` (time.monotonic) passes, ("gone",) if it died."""
        while True:
            left = until - time.monotonic()
            if left <= 0:
                return ("late",)
            try:
                if not self.conn.poll(min(left, 1.0)):
                    continue
                msg = self.conn.recv()
            except (EOFError, OSError):
                return ("gone",)
            if msg[0] == "log":
                self.log(msg[1])
            elif msg[0] == "step":
                if step is not None:
                    step.update(step=msg[1], action=msg[2], frames=msg[3], name=msg[4])
            else:
                return msg

    def run_case(self, s: Scenario, case: str, vars_: dict, outdir: Path, limits: dict) -> CaseResult:
        job = {"name": s.name, "path": str(Path(s.path).resolve()), "data": s.data, "case": case, "vars": vars_,
               "outdir": str(Path(outdir).resolve()), "limits": limits}
        for _ in range(2):                    # a worker that died between cases: once more on a new one
            if self.proc is None:
                self.start()
            try:
                self.conn.send(("case", job))
                break
            except OSError:
                self.stop()
        step = {"step": 0, "action": "start", "frames": 0, "name": None}
        t0 = time.monotonic()
        msg = self._wait(t0 + limits["seconds"] + KILL_GRACE, step)
        if msg[0] == "result":
            if msg[2]:                        # it hung: the worker ends itself
                self.stop(wait=10)
            return CaseResult(**msg[1])
        code = self.stop()                    # silent past its time ("late") or dead ("gone")
        res = CaseResult(s.name, case, ok=False, seconds=round(time.monotonic() - t0, 2), frames=step["frames"],
                         xfail=xfail_of(s, case, vars_))
        if msg[0] == "late":
            res.timeout = _timeout_info("killed", limits, step["step"], step["action"], step["frames"], res.seconds,
                                        step["name"])
            res.error = res.timeout["message"]
        else:
            how = f"signal {signal.Signals(-code).name}" if code is not None and code < 0 else f"exit code {code}"
            where = f"step {step['step']} ({step['action']})" if step["step"] else "the start and setup"
            res.error = f"the emulator worker died ({how}) in {where}, frame {step['frames']} of the case"
        res.steps.append({"error": res.error, "step": step["step"], "action": step["action"]})
        _finish_case(res, outdir, False, self.log)
        return res

    def stop(self, wait: float = 0.0) -> int | None:
        """End the worker (killing it unless it exits within `wait` s) and reap it."""
        proc, self.proc = self.proc, None
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if proc is not None:
            _end_process(proc, wait)
        if self.saves is not None:
            import shutil
            shutil.rmtree(self.saves, ignore_errors=True)
            self.saves = None
        return proc.returncode if proc is not None else None

    def close(self) -> None:
        """Let an idle worker close its core and exit."""
        if self.proc is not None and self.conn is not None:
            try:
                self.conn.send(("quit",))
            except OSError:
                pass
            self.stop(wait=10)


def run(names_or_paths: list[str], image: Path | None = None, out: Path | None = None, cases: list[str] | None = None,
        machine=None, log=print, timeout: float | None = None, isolate: bool | None = None, jobs: int = 1) -> dict:
    """Run scenarios on `image` (default: this branch's build) and write
    out/<branch>/scenarios/<name>/report.{json,html}. Returns the summary.

    Cases run in a worker process (`isolate`, the default without a
    `machine`), each on its budget (case_limits; `timeout` sets every case's
    seconds): a case that hangs the core fails as a timeout and the next one
    gets a fresh worker. `jobs` > 1 runs that many workers side by side,
    taking the cases of every scenario in turn (T204). With a `machine` (or
    isolate=False) they run here, with the frame and wall-clock limits but no
    defence against a native hang."""
    from .demo import card_for, demo_image, is_demo_image
    from .tasks import channel
    image = Path(image or default_image())
    if image.suffix != ".cue":
        image = image.with_suffix(".cue")
    if not image.exists():
        raise ScenarioError(f"{image} missing: build first (`uv run fs7 build --disc 1`)")
    out = Path(out or config.OUT / channel() / "scenarios")
    scen = [load(n) for n in names_or_paths]
    order = {s.name: i for i, s in enumerate(scen)}
    t0 = time.time()
    on_demo: list[Scenario] = []
    skipped: list[dict] = []
    if not is_demo_image(image):          # demo.toml continues from the demo disc's card (T481)
        need = [s for s in scen if needs_demo_disc(s)]
        scen = [s for s in scen if not needs_demo_disc(s)]
        demo = demo_image(image).with_suffix(".cue")
        if need and demo.exists() and card_for(demo).exists():
            on_demo = need
        for s in need if not on_demo else []:
            why = (f"needs the demo disc and its card, and this build has none ({demo}); make them with "
                   f"`uv run fs7 build --demo` and `make demo-save IMAGE={image}`, or run it on a demo disc: "
                   f"`uv run fs7 scenario run {s.name} --image <demo disc .cue>`")
            skipped.append({"scenario": s, "why": why})
    summary = _run_on(scen, image, out, cases, machine, log, timeout, isolate, jobs)
    if on_demo:
        try:
            meta = json.loads(demo.with_suffix(".json").read_text())
            made = f" (built {meta.get('built')}, commit {str(meta.get('commit'))[:10]})"
        except (OSError, ValueError, AttributeError):
            made = ""
        log(f"on the demo disc {demo}{made}: {', '.join(s.name for s in on_demo)}")
        extra = _run_on(on_demo, demo, out, cases, machine, log, timeout, isolate, jobs)
        summary["scenarios"] += extra["scenarios"]
        summary["workers"] = summary.get("workers", 0) + extra.get("workers", 0)
        summary["demo_image"] = str(demo)
    for x in skipped:
        s = x["scenario"]
        n = len([c for c in case_list(s, image) if not cases or c[0] in cases])
        log(f"{s.name}: SKIPPED ({n} case{'s' if n != 1 else ''}): {x['why']}")
        rep = {"scenario": s.name, "title": s.title, "about": s.data.get("about", ""), "file": str(s.path),
               "image": str(image), "build_key": summary["build_key"], "seconds": 0, "passed": 0, "failed": 0,
               "timeouts": 0, "xfailed": 0, "xpassed": 0, "xfail_tasks": [], "skipped": n, "skip_reason": x["why"],
               "cases": [], "audio": []}
        outdir = out / s.name
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
        (outdir / "report.html").write_text(html_report(rep))
        summary["scenarios"].append({**{k: rep[k] for k in ("scenario", "title", "seconds", "passed", "failed", "timeouts",
                                                            "xfailed", "xpassed", "xfail_tasks", "audio", "skipped",
                                                            "skip_reason")},
                                     "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "build_key": rep["build_key"]})
    summary["scenarios"].sort(key=lambda x: order.get(x["scenario"], len(order)))
    summary["seconds"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    index = {"updated": summary["started"], "scenarios": {}}     # every scenario's latest run
    try:
        index = json.loads((out / "index.json").read_text())
        index["scenarios"] = {x["scenario"]: x for x in index.get("scenarios", [])}
    except (OSError, ValueError, KeyError, TypeError):
        index = {"scenarios": {}}
    for x in summary["scenarios"]:
        index["scenarios"][x["scenario"]] = x
    index.update(updated=summary["started"], image=summary["image"],
                 scenarios=[index["scenarios"][k] for k in sorted(index["scenarios"])])
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "index.html").write_text(html_index(index))
    sc = summary["scenarios"]
    xpassed, xfailed = sum(x.get("xpassed", 0) for x in sc), sum(x.get("xfailed", 0) for x in sc)
    xtasks = ", ".join(sorted({t for x in sc for t in x.get("xfail_tasks", [])}))
    nskip = sum(x.get("skipped", 0) for x in sc)
    log(f"{sum(x['passed'] for x in sc)} passed, {sum(x['failed'] for x in sc)} failed"
        + (f" ({xpassed} XPASS: expected to fail but passed)" if xpassed else "")
        + (f", {xfailed} expected failures ({xtasks})" if xfailed else "")
        + (f", {nskip} skipped ({', '.join(x['scenario'] for x in sc if x.get('skipped'))}: no demo disc)"
           if nskip else "")
        + f" in {summary['seconds']}s" + (f" on {jobs} workers" if jobs > 1 else "")
        + f"; report {out / 'index.html'}")
    return summary


def needs_demo_disc(s: Scenario) -> bool:
    """Does the scenario start from the Demo: Reactor card (start `demo`)? It
    runs only on a demo disc with the card beside it (docs/DEMO.md)."""
    return str((s.data.get("start") or {}).get("from", "")) == "demo"


def _run_on(scen: list[Scenario], image: Path, out: Path, cases, machine, log, timeout, isolate, jobs) -> dict:
    """run()'s cases of `scen` on one image; the summary without the index."""
    summary = {"image": str(image), "build_key": image_key(image), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "scenarios": []}
    if not scen:
        return summary
    if isolate is None:
        isolate = machine is None
    if isolate and machine is not None:
        raise ValueError("isolate: cases run in a worker process with its own machine")
    jobs = max(1, int(jobs or 1)) if isolate else 1
    workers: list[_Worker] = []
    m = None
    if isolate:
        def one(s, name, vars_, outdir, limits):
            return workers[0].run_case(s, name, vars_, outdir, limits)
    else:
        from .emu import names as N
        from .emu.boot import Machine
        nm = N.load(str(image.resolve()))
        m = machine or Machine(image)

        def one(s, name, vars_, outdir, limits):
            return run_case(m, image, s, name, vars_, outdir, nm, log=log, budget=Budget(limits))

    def prepare_scenario(s: Scenario) -> tuple[Path, list]:
        outdir = out / s.name
        outdir.mkdir(parents=True, exist_ok=True)
        for old in [*outdir.glob("*.png"), *outdir.glob("*.wav")]:
            old.unlink(missing_ok=True)       # (the NAS adds ._ AppleDouble twins)
        all_cases = case_list(s, image)
        n = len(all_cases)
        log(f"{s.name}: {s.title}" + (f" ({n} case{'s' if n != 1 else ''})" if jobs > 1 else ""))
        have = {name for name, _ in all_cases}
        for x in s.data.get("xfail", []):
            for n in [x["case"]] if isinstance(x.get("case"), str) else x.get("case") or []:
                if n not in have:
                    log(f"  ? xfail for {x.get('task')} names no case of {s.name}: {n!r} (stale: remove it)")
        if cases:
            all_cases = [c for c in all_cases if c[0] in cases] or all_cases[:0]
        return outdir, all_cases

    def report(s: Scenario, outdir: Path, results: list[CaseResult], seconds: float) -> None:
        rep = {"scenario": s.name, "title": s.title, "about": s.data.get("about", ""), "file": str(s.path),
               "image": str(image), "build_key": summary["build_key"], "seconds": round(seconds, 1),
               "passed": sum(r.verdict == "PASS" for r in results),
               "failed": sum(r.verdict in ("FAIL", "XPASS") for r in results),
               "timeouts": sum(bool(r.timeout) and r.verdict == "FAIL" for r in results),
               "xfailed": sum(r.verdict == "XFAIL" for r in results),
               "xpassed": sum(r.verdict == "XPASS" for r in results),
               "xfail_tasks": sorted({r.xfail["task"] for r in results if r.verdict == "XFAIL"}),
               "cases": [_jsonable(r.as_dict()) for r in results],
               "audio": [a for r in results for a in r.audio]}
        (outdir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
        (outdir / "report.html").write_text(html_report(rep))
        summary["scenarios"].append({**{k: rep[k] for k in ("scenario", "title", "seconds", "passed", "failed",
                                                            "timeouts", "xfailed", "xpassed", "xfail_tasks",
                                                            "audio")},
                                     "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "build_key": rep["build_key"]})

    try:
        if isolate:
            workers.extend(_Worker(image, log) for _ in range(jobs))
        if jobs == 1:
            for s in scen:
                outdir, all_cases = prepare_scenario(s)
                ts = time.time()
                results = [one(s, name, vars_, outdir, case_limits(s, vars_, timeout)) for name, vars_ in all_cases]
                report(s, outdir, results, time.time() - ts)
        else:
            _run_parallel(scen, prepare_scenario, report, workers, timeout)
        order = {s.name: i for i, s in enumerate(scen)}
        summary["scenarios"].sort(key=lambda x: order[x["scenario"]])
        for w in workers:
            w.close()
    finally:
        for w in workers:
            w.stop()                              # still there after an error or Ctrl-C: kill it
        if workers:
            summary["workers"] = sum(w.started for w in workers)
        if not isolate and machine is None and m is not None:
            m.close()
    return summary


def _run_parallel(scen: list[Scenario], prepare, report, workers: list, timeout: float | None) -> None:
    """Every case of every scenario on `workers` side by side (one thread each, waiting on its
    worker process); a scenario's report is written once its last case is in. Ctrl-C or an
    error stops the workers (run's finally), which ends the threads' waits."""
    import queue
    from concurrent.futures import ThreadPoolExecutor, as_completed
    planned = [(s, *prepare(s)) for s in scen]
    idle: queue.SimpleQueue = queue.SimpleQueue()
    for w in workers:
        idle.put(w)

    def task(s, name, vars_, outdir):
        w = idle.get()
        try:
            return w.run_case(s, name, vars_, outdir, case_limits(s, vars_, timeout))
        finally:
            idle.put(w)
    results: dict[tuple[int, int], CaseResult] = {}
    left = [len(cs) for _, _, cs in planned]
    for si, (s, outdir, cs) in enumerate(planned):
        if not cs:
            report(s, outdir, [], 0.0)
    pool = ThreadPoolExecutor(len(workers), thread_name_prefix="scenario-worker")
    futs = {pool.submit(task, s, name, vars_, outdir): (si, ci)
            for si, (s, outdir, cs) in enumerate(planned) for ci, (name, vars_) in enumerate(cs)}
    try:
        for f in as_completed(futs):
            si, ci = futs[f]
            results[si, ci] = f.result()
            left[si] -= 1
            if left[si] == 0:
                s, outdir, cs = planned[si]
                got = [results[si, k] for k in range(len(cs))]
                report(s, outdir, got, sum(r.seconds for r in got))
    except BaseException:
        for f in futs:
            f.cancel()
        for w in workers:
            w.stop()                              # (a thread waiting on it sees it gone)
        raise
    finally:
        pool.shutdown(wait=True)


# -- reports ------------------------------------------------------------------------

CSS = """body{font:14px/1.45 system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:20px}h2{font-size:16px;margin:24px 0 6px}table{border-collapse:collapse}
td,th{border:1px solid #ddd;padding:3px 6px;vertical-align:top;text-align:left}
.ok{color:#176b2c;font-weight:600}.bad{color:#b3261e;font-weight:600}.xf{color:#8a5a00;font-weight:600}
img{max-width:100%;image-rendering:pixelated;border:1px solid #ccc}code{background:#eee;padding:0 3px}
details{margin:4px 0}.case{background:#fff;border:1px solid #ddd;padding:8px 12px;margin:10px 0}
@media (prefers-color-scheme: dark){body{background:#161616;color:#ddd}.case{background:#1f1f1f;border-color:#333}
td,th{border-color:#333}code{background:#333}.ok{color:#6fd08c}.bad{color:#ff8a80}.xf{color:#f0c060}}"""


_VERDICT_CLASS = {"PASS": "ok", "FAIL": "bad", "XFAIL": "xf", "XPASS": "bad"}


def html_report(rep: dict) -> str:
    e = html.escape
    timeouts = rep.get("timeouts") or 0
    xfailed, xpassed = rep.get("xfailed") or 0, rep.get("xpassed") or 0
    parts = [f"<!doctype html><meta charset=utf-8><title>{e(rep['title'])}</title><style>{CSS}</style>",
             f"<h1>{e(rep['title'])}</h1><p>{e(rep.get('about', ''))}</p>",
             f"<p><span class=ok>{rep['passed']} passed</span>, <span class=bad>{rep['failed']} failed"
             f"{f' ({timeouts} timed out)' if timeouts else ''}"
             f"{f', {xpassed} XPASS (marked expected-fail but passed)' if xpassed else ''}</span>"
             f"{f', <span class=xf>{xfailed} expected failures</span>' if xfailed else ''} "
             f"in {rep['seconds']} s &middot; image <code>{e(rep['image'])}</code> (build {e(rep['build_key'])}) "
             f"&middot; <code>{e(rep['file'])}</code></p>"]
    if rep.get("skipped"):
        parts.append(f"<p class=xf>Skipped, {rep['skipped']} case{'s' if rep['skipped'] != 1 else ''}: "
                     f"{e(rep.get('skip_reason') or '')}</p>")
    for c in rep["cases"]:
        name = c["case"] or rep["scenario"]
        t = c.get("timeout")
        v = c.get("verdict") or verdict(c)
        parts.append(f"<div class=case><h2 id='{e(_slug(name))}'><span class={_VERDICT_CLASS[v]}>"
                     f"{e(_verdict_label(c))}</span> {e(name)} "
                     f"<small>({c['seconds']} s, {c['frames']} frames"
                     f"{', start cached' if (c.get('start') or {}).get('cached') else ''})</small></h2>")
        if c.get("xfail"):
            xf = c["xfail"]
            parts.append(f"<p class=xf>Expected to fail: <b>{e(str(xf.get('task')))}</b> {e(str(xf.get('reason')))}"
                         + (". It passed: remove the <code>xfail</code> if the task fixed it.</p>" if v == "XPASS"
                            else "</p>"))
        if c.get("error"):
            parts.append(f"<p class={'xf' if v == 'XFAIL' else 'bad'}>{e(c['error'])}</p>")
        if t:
            lim = t.get("limits") or {}
            parts.append(f"<p>Stopped by the <b>{e(str(t.get('limit')))}</b> limit in step {e(str(t.get('step')))} "
                         f"(<code>{e(str(t.get('action')))}</code>) at frame {e(str(t.get('frames')))} of the case, "
                         f"{e(str(t.get('seconds')))} s in; budget {e(str(lim.get('frames')))} frames, "
                         f"{e(str(lim.get('seconds')))} s, {e(str(lim.get('stall')))} s without a frame"
                         f"{'; state ' + e(json.dumps(t['state'])) if t.get('state') else ''}. "
                         f"Override with <code>timeout</code> in the file or the case (docs/TESTING.md).</p>")
        if c["checks"]:
            parts.append("<table><tr><th>step</th><th>expect</th><th>result</th></tr>" + "".join(
                f"<tr><td>{x['step']}</td><td><code>{e(x['expect'])}</code></td><td class={'ok' if x['ok'] else 'bad'}>"
                f"{'ok' if x['ok'] else 'FAILED'} {e(str(x.get('error') or x.get('value')))}</td></tr>"
                for x in c["checks"]) + "</table>")
        contact_png = f"{_slug(c['case']) if c['case'] else 'case'}-contact.png"
        if c["shots"]:
            parts.append(f"<p><a href='{e(contact_png)}'><img src='{e(contact_png)}' alt='contact sheet'></a></p>")
            parts.append("<details><summary>shots</summary>" + "".join(
                f"<p>{e(s)}<br><img src='{e(s)}' alt='{e(s)}'></p>" for s in c["shots"]) + "</details>")
        steps = [s for s in c["steps"] if isinstance(s, dict)]
        parts.append("<details><summary>steps, setup and state</summary><pre>" + e(json.dumps(
            {"start": c.get("start"), "setup": c.get("setup"), "steps": steps}, indent=1, default=str)[:60000])
            + "</pre></details></div>")
    return "\n".join(parts)


def html_index(index: dict) -> str:
    """The latest run of every scenario (out/<branch>/scenarios/index.html)."""
    e = html.escape
    rows = "".join(f"<tr><td><a href='{e(s['scenario'])}/report.html'>{e(s['scenario'])}</a></td><td>{e(s['title'])}"
                   f"</td><td class=ok>{s['passed']}</td><td class={'bad' if s['failed'] else ''}>{s['failed']}"
                   f"{' (' + str(s['timeouts']) + ' timed out)' if s.get('timeouts') else ''}"
                   f"{' (' + str(s['xpassed']) + ' XPASS)' if s.get('xpassed') else ''}</td>"
                   f"<td class={'xf' if s.get('xfailed') else ''}>{s.get('xfailed') or ''}"
                   f"{' (' + ', '.join(s.get('xfail_tasks') or []) + ')' if s.get('xfailed') else ''}"
                   f"{str(s['skipped']) + ' skipped: no demo disc' if s.get('skipped') else ''}</td>"
                   f"<td>{s['seconds']} s</td><td>{e(s.get('ran', ''))}</td><td><code>{e(s.get('build_key', ''))}"
                   f"</code></td></tr>" for s in index["scenarios"])
    return (f"<!doctype html><meta charset=utf-8><title>Scenario runs</title><style>{CSS}</style>"
            f"<h1>Scenario runs</h1><p>updated {e(index.get('updated', ''))} &middot; last image "
            f"<code>{e(index.get('image', ''))}</code></p><table><tr><th>scenario</th><th>title</th><th>passed</th>"
            f"<th>failed</th><th>expected to fail</th><th>time</th><th>ran</th><th>build</th></tr>{rows}</table>")


# -- command line -------------------------------------------------------------------

def cli(args) -> int:
    if args.action == "list":
        for n in names():
            try:
                s = load(n)
                cs = s.cases()
                print(f"{n:16s} {s.title}  ({len(cs)} case{'s' if len(cs) != 1 else ''})")
            except Exception as e:
                print(f"{n:16s} ERROR {e}")
        return 0
    if args.action == "check":
        bad = 0
        for n in args.names or names():
            try:
                load(n)
                print(f"ok   {n}")
            except ScenarioError as e:
                bad += 1
                print(f"FAIL {e}")
        return 1 if bad else 0
    targets = args.names or names()
    summary = run(targets, image=args.image, out=args.out, cases=args.case or None,
                  timeout=getattr(args, "timeout", None), isolate=not getattr(args, "in_process", False),
                  jobs=getattr(args, "jobs", 1) or 1)
    return 1 if any(s["failed"] for s in summary["scenarios"]) else 0

"""The studio's Combat tab (T098): set up a battle on a build, run it scripted
or take the pad, watch the battle state, trace a number to its source in
mod/, and keep the setup as a regression scenario (tests/scenarios/*.toml).

A setup ("spec", the JSON the page sends) is turned into a scenario
(fs7.scenario: start, [setup], [[step]]s), so a scripted run, the play
stream and a saved file all run the same thing:

* **scripted run**: `python -m fs7.studio.combat run SPEC.json OUTDIR` in a
  worker subprocess (the emulator core starts once per process). It runs the
  scenario's steps with a per-frame `Recorder`: a per-action log (party
  actions from the steps, enemy actions from the attack id executing,
  fs7.emu.battle.ACTING), an HP/MP/condition timeline, the playing song, a
  contact sheet, a clip with the battle's audio, and writes
  out/<build channel>/combat/<run id>/run.json. Its sheet is copied to
  out/<channel>/shots/combat/<run id>/<key>-sheet.png, which the review board
  picks up as an in-game shot of every boss in the fight.
* **interactive**: a play server worker (`python -m fs7.studio.combat play
  PORT STUDIO_PID`: `fs7 play` on a local port, gone with the studio) that the
  studio proxies at /combat/play/; it is set up with the same scenario (up to
  its play_from) and keeps the debug toggles on; the page polls its battle
  state.
* **data**: the formation, each enemy's record, element rates, drops, attack
  records and AI scripts with their lines, read from the build and compared
  with FF7's and with the mod/ file that sets each value.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import time
import tomllib
from functools import lru_cache
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

from .. import attack as A
from .. import battle as BT
from .. import combat, config, text

CUE = "final-seinfeld-7-disc1.cue"
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,48}$")
RUN_ID = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]{1,48}$")
CHANNEL = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
RUN_FILE = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.(png|jpg|json|mp4|m4a|wav|html)$")
DEFAULT_START = {"from": "opening", "warp": "MD1_1"}
TURN_KINDS = ("attack", "magic", "summon", "item", "limit", "wait", "inflict", "clear", "set_hp", "finish", "raw")
MAX_RUNS = 30          # runs listed in the tab (newest first)
PLAY_IDLE = 600        # seconds without a viewer before the play worker stops

ELEMENT_RATES = {0x00: "death", 0x02: "double damage", 0x04: "half damage", 0x05: "nullify", 0x06: "absorb",
                 0x07: "full cure"}
LAYOUTS = {0: "normal", 1: "preemptive", 2: "back attack", 3: "side attack", 4: "pincer"}
# the AI ops whose meaning is certain (docs/FORMATS.md "AI scripts"); others print as their byte
AI_OPS = {0x30: "+", 0x31: "-", 0x32: "*", 0x33: "/", 0x34: "mod", 0x35: "&", 0x36: "|", 0x37: "~",
          0x40: "==", 0x41: "!=", 0x42: ">=", 0x43: "<=", 0x44: ">", 0x45: "<",
          0x50: "and", 0x51: "or", 0x52: "not", 0x73: "end", 0x90: "store"}


def u16(b, o: int) -> int:
    return int.from_bytes(b[o:o + 2], "little")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower().replace("·", "-")).strip("-")[:48] or "battle"


# -- builds --------------------------------------------------------------------------------------

def builds() -> list[dict]:
    """Disc-1 images a battle can run on: out/<channel>/ builds (main first,
    then newest), then FF7's own disc (for A/B)."""
    out = []
    for cue in sorted(config.OUT.glob(f"*/{CUE}")) if config.OUT.exists() else []:
        if cue.name.startswith("._") or not cue.with_suffix(".bin").exists():
            continue
        meta = cue.with_suffix(".json")
        try:
            info = json.loads(meta.read_text()) if meta.exists() else {}
        except ValueError:
            info = {}
        out.append({"image": str(cue), "name": cue.parent.name, "built": info.get("built"),
                    "commit": info.get("commit"), "kind": "build"})
    out = [b for b in out if b["name"] == "main"] + sorted((b for b in out if b["name"] != "main"),
                                                           key=lambda b: b["built"] or "", reverse=True)
    base = config.WORK / "disc" / "ff7-disc1.cue"
    if base.exists():
        out.append({"image": str(base), "name": "FF7 (original disc 1)", "built": None, "commit": None,
                    "kind": "original"})
    return out


def check_image(image: str | None) -> Path:
    """An image the tab offers (never an arbitrary path from a request)."""
    known = {str(Path(b["image"]).resolve()): Path(b["image"]) for b in builds()}
    if not image:
        if not known:
            raise web.HTTPConflict(text="no build of disc 1 in out/: run make build1")
        return next(iter(known.values()))
    p = known.get(str(Path(image).resolve()))
    if p is None:
        raise web.HTTPBadRequest(text=f"not a build: {image}")
    return p


def channel_of(image: Path) -> str:
    """out/<channel>/ of a build; the studio's own channel for FF7's disc."""
    try:
        rel = Path(image).resolve().relative_to(config.OUT.resolve())
        if len(rel.parts) == 2:
            return rel.parts[0]
    except ValueError:
        pass
    from ..tasks import channel
    return channel()


def _image_key(image: Path) -> str:
    from ..scenario import image_key
    return image_key(image)


@lru_cache(maxsize=4)
def _scene_raws(bin_path: str, key: str) -> tuple[bytes, ...]:
    from ..disc import Disc
    d = Disc.open(Path(bin_path))
    try:
        return tuple(s.raw for s in BT.scenes(d.read("BATTLE/SCENE.BIN")))
    finally:
        d.close()


@lru_cache(maxsize=4)
def _kernel_attacks(bin_path: str, key: str) -> bytes:
    from ..disc import Disc
    from ..kernel import Kernel
    d = Disc.open(Path(bin_path))
    try:
        return Kernel(d.read("INIT/KERNEL.BIN")).sections[combat.KERNEL_ATTACKS].raw
    finally:
        d.close()


def scene_raws(image: Path) -> tuple[bytes, ...]:
    return _scene_raws(str(Path(image).with_suffix(".bin")), _image_key(image))


def kernel_attacks(image: Path) -> bytes:
    return _kernel_attacks(str(Path(image).with_suffix(".bin")), _image_key(image))


# -- formations, bosses, where battles happen ---------------------------------------------------

def _name(raw: bytes, slot: int) -> str:
    o = BT.ENEMY_NAMES + BT.ENEMY_RECORD * slot
    return text.decode(raw[o:o + BT.NAME].split(b"\xff", 1)[0], stop_at_end=False).strip()


def formation(raw: bytes, f: int, base: bytes | None = None) -> dict:
    """Formation f (0-3) of a scene: arena (BATTLE.X STAGE file), layout and
    the enemies placed, in placement order (= battle actors 4, 5, ...)."""
    setup = raw[0x8 + 20 * f:0x8 + 20 * (f + 1)]
    ids = [u16(raw, 2 * i) for i in range(3)]
    enemies = []
    for i in range(6):
        o = 0x118 + 96 * f + 16 * i
        eid = u16(raw, o)
        if eid == 0xFFFF:
            continue
        x, y, z = struct.unpack_from("<hhh", raw, o + 2)
        slot = ids.index(eid) if eid in ids else None
        enemies.append({"actor": 4 + len(enemies), "id": eid, "slot": slot,
                        "name": _name(raw, slot) if slot is not None else f"enemy {eid:#06x}",
                        "ff7": _name(base, slot) if base is not None and slot is not None else None,
                        "x": x, "y": y, "z": z, "row": u16(raw, o + 8), "cover": u16(raw, o + 10),
                        "initial": struct.unpack_from("<I", raw, o + 12)[0]})
    return {"arena": u16(setup, 0), "stage": f"STAGE{u16(setup, 0):02d}.LZS", "next": u16(setup, 2),
            "escape": u16(setup, 4), "layout": LAYOUTS.get(setup[18], setup[18]), "camera": setup[19],
            "enemies": enemies}


def formations(image: Path) -> list[dict]:
    """Every battle id with enemies placed (scene * 4 + formation)."""
    raws = scene_raws(image)
    base = scene_raws(config.WORK / "disc" / "ff7-disc1.cue") if (config.WORK / "disc" / "ff7-disc1.cue").exists() \
        else (None,) * len(raws)
    out = []
    for s, raw in enumerate(raws):
        for f in range(4):
            fm = formation(raw, f, base[s] if s < len(base) else None)
            if fm["enemies"]:
                out.append({"id": 4 * s + f, "scene": s, "formation": f, **fm})
    return out


def bosses() -> list[dict]:
    """Story bosses and the cast who fight (fs7.review inventory): cameo, FF7
    name, review asset, enemy ids (ENEMYnnn = enemy id nnn) and keys."""
    from .. import review
    out = []
    for w in review.BOSSES + review.CAST:
        ids = [int(b.model[5:]) for b in w.battle if b.model.startswith("ENEMY") and b.model[5:].isdigit()]
        if ids:
            out.append({"key": w.key, "cameo": w.name, "ff7": w.ff7, "enemies": ids, "priority": w.priority,
                        "asset": f"{w.key}/battle/{next(b.model for b in w.battle if b.model.startswith('ENEMY'))}",
                        "keys": [review._slug(w.ff7), review._slug(w.name)]})
    return out


_WHERE: dict = {}


def battles_where(disc) -> dict[int, list[dict]]:
    """battle id -> maps that start it: field scripts (BATTLE with a literal
    id) and encounter tables (random, back/side/pincer), base disc 1. Kept
    for the studio's lifetime (~2 s to scan every map)."""
    if "map" in _WHERE:
        return _WHERE["map"]
    from .. import dialog
    from ..field import FieldDat
    out: dict[int, list[dict]] = {}
    for e in disc.iso.entries():
        if not (e.path.startswith("FIELD/") and e.path.endswith(".DAT")):
            continue
        try:
            f = FieldDat.from_file(disc.iso.read(e))
        except ValueError:
            continue
        name = e.path[6:-4]
        s = f.script
        try:
            for a, b in dialog.script_ranges(s):
                for o in dialog.disassemble(s, a, b) or []:
                    if s[o] == 0x70 and o + 4 <= len(s) and s[o + 1] == 0:
                        out.setdefault(u16(s, o + 2), []).append({"map": name, "how": "script"})
        except (IndexError, ValueError):
            pass
        enc = f.sections[5]
        for t in range(2):
            tb = enc[24 * t:24 * (t + 1)]
            if len(tb) < 24 or not tb[0]:
                continue
            for i in range(10):
                v = u16(tb, 2 + 2 * i)
                if v and (v & 0x3FF):
                    how = "random" if i < 6 else ("back attack", "back attack", "side attack", "pincer")[i - 6]
                    out.setdefault(v & 0x3FF, []).append({"map": name, "how": how})
    for k, v in out.items():
        seen, uniq = set(), []
        for x in v:
            if (x["map"], x["how"]) not in seen:
                seen.add((x["map"], x["how"]))
                uniq.append(x)
        out[k] = uniq
    _WHERE["map"] = out
    return out


# -- tracing a number to mod/ ---------------------------------------------------------------------

def overrides(mod: Path) -> tuple[dict, dict]:
    """(merged mod/battle overrides, (kind, id) -> the file that sets it)."""
    merged = {"enemy": {}, "attack": {}, "spell": {}}
    owner = {}
    folder = mod / "battle"
    for path in sorted(folder.glob("*.toml")) if folder.exists() else []:
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError:
            continue
        for kind in merged:
            for key, fields in data.get(kind, {}).items():
                ident = int(str(key), 0)
                merged[kind][ident] = dict(fields)
                owner[(kind, ident)] = f"mod/battle/{path.name}"
    return merged, owner


def _trace(fields: list[str], ff7: dict, build: dict, mod: dict, file: str | None, where: str) -> list[dict]:
    rows = []
    for f in fields:
        b, o = build.get(f), ff7.get(f)
        row = {"field": f, "ff7": o, "build": b}
        if f in mod:
            row.update(mod=mod[f], source=f"{file} [{where}] {f}")
            if mod[f] != b:
                row["warn"] = "the build differs from mod/: rebuild (make build1)"
        elif b != o:
            row["source"] = "the build (not mod/battle: cast-sheet name swaps, Snap!/Cameo patches)"
        rows.append(row)
    return rows


def _masks(rec: dict) -> dict:
    return {"elements": A.mask_names("elements", rec["elements"]), "status": A.mask_names("status", rec["status"]),
            "target": A.mask_names("target", rec["target"])}


def attack_detail(raw: bytes, base: bytes | None, aid: int, ov: dict, owner: dict) -> dict | None:
    """One enemy attack record of a scene: build vs FF7 vs mod/battle."""
    slots = [i for i in range(32) if u16(raw, BT.ATTACK_IDS + 2 * i) == aid]
    if not slots:
        return None
    i = slots[0]
    rec = A.decode(raw[combat.ATTACK_BASE + 28 * i:combat.ATTACK_BASE + 28 * (i + 1)])
    o = BT.ATTACK_NAMES + BT.NAME * i
    rec["name"] = text.decode(raw[o:o + BT.NAME].split(b"\xff", 1)[0], stop_at_end=False)
    orig = dict(rec)
    if base is not None:
        orig = A.decode(base[combat.ATTACK_BASE + 28 * i:combat.ATTACK_BASE + 28 * (i + 1)])
        orig["name"] = text.decode(base[o:o + BT.NAME].split(b"\xff", 1)[0], stop_at_end=False)
    mod = ov["attack"].get(aid, {})
    return {"id": aid, "name": rec["name"], "record": rec, **_masks(rec),
            "trace": _trace(["name", *combat.ATTACK_FIELDS], orig, rec, mod, owner.get(("attack", aid)),
                            f"attack.{aid:#06x}")}


def spell_detail(image: Path, idx: int, mod: Path) -> dict | None:
    """A KERNEL attack record (magic 0-53, summons 56-71, ...) from the build,
    with where mod/ sets it: mod/battle [spell.N] or a summon's [stats]."""
    table = kernel_attacks(image)
    if not 0 <= idx < len(table) // 28:
        return None
    rec = A.decode(table[28 * idx:28 * (idx + 1)])
    base_cue = config.WORK / "disc" / "ff7-disc1.cue"
    orig = A.decode(kernel_attacks(base_cue)[28 * idx:28 * (idx + 1)]) if base_cue.exists() else rec
    ov, owner = overrides(mod)
    sources = []
    if idx in ov["spell"]:
        sources.append(f"{owner[('spell', idx)]} [spell.{idx}]")
    from ..summons import SUMMONS
    for s in SUMMONS:
        if s.attack == idx and (mod / "summons" / f"{s.key}.toml").exists():
            sources.append(f"mod/summons/{s.key}.toml [stats]")
    rows = []
    for f in combat.ATTACK_FIELDS:
        row = {"field": f, "ff7": orig[f], "build": rec[f]}
        if rec[f] != orig[f]:
            row["source"] = " or ".join(sources) or "the build"
        rows.append(row)
    return {"id": idx, "record": rec, **_masks(rec), "sources": sources, "trace": rows}


def ai_listing(raw: bytes, slot: int, names: dict[int, str], line_index: dict, said: dict[int, str],
               base_lines: dict[int, str]) -> list[dict]:
    """The enemy's 16 AI scripts as readable lines: attacks it performs (with
    names), the lines it says (scene line number, FF7's text, the mod's),
    jumps, and the stack ops in between."""
    blocks = BT.ai_area(raw, "enemy")
    scripts = blocks[slot] if slot < len(blocks) else None
    out = []
    for si, ops in enumerate(scripts or []):
        if not ops:
            continue
        lines = []
        for k, op in enumerate(ops):
            entry = {"pos": op.pos, "code": op.code}
            if op.code == BT.SAY:
                idx = line_index.get(("enemy", slot, si, op.pos))
                entry.update(kind="say", text=BT.decode_line(op.arg[:-1]), line=idx,
                             ff7=base_lines.get(idx), mod=said.get(idx))
            elif op.code == 0x92:
                prev = [p for p in ops[max(0, k - 2):k] if p.code in (0x60, 0x61, 0x62)]
                if len(prev) == 2:
                    cmd = int.from_bytes(prev[0].arg, "little")
                    aid = int.from_bytes(prev[1].arg, "little")
                    entry.update(kind="attack", command=cmd, attack=aid,
                                 text=f"perform command {cmd:#04x}: attack {aid:#06x} {names.get(aid, '')}".rstrip())
                else:
                    entry.update(kind="op", text="perform (command and attack from the stack)")
            elif op.code in BT.JUMPS:
                target = u16(op.arg, 0)
                entry.update(kind="jump", target=target,
                             text={0x70: "jump if false", 0x71: "jump if not equal", 0x72: "jump"}[op.code]
                             + f" to {target:#06x}")
            elif op.code in (0x60, 0x61, 0x62):
                v = int.from_bytes(op.arg, "little")
                entry.update(kind="push", text=f"push {v:#x}" + (f" ({names[v]})" if op.code == 0x61 and v in names
                                                                     else ""))
            elif op.code in (0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13):
                entry.update(kind="push", text=("push value at " if op.code < 0x10 else "push address ")
                             + f"{u16(op.arg, 0):#06x}")
            elif op.code == BT.DEBUG:
                entry.update(kind="op", text="debug print " + op.arg[1:].split(b"\0")[0].decode("ascii", "replace"))
            else:
                entry.update(kind="op", text=AI_OPS.get(op.code, f"op {op.code:#04x}"))
            lines.append(entry)
        out.append({"script": si, "name": BT.SCRIPT_NAMES[si], "ops": lines})
    return out


def battle_detail(image: Path, battle_id: int, mod: Path, names=None) -> dict:
    """Everything the data panel shows for one battle id."""
    raws = scene_raws(image)
    s, f = divmod(battle_id, 4)
    if not 0 <= s < len(raws):
        raise web.HTTPNotFound(text=f"no battle {battle_id}")
    raw = raws[s]
    base_cue = config.WORK / "disc" / "ff7-disc1.cue"
    base = scene_raws(base_cue)[s] if base_cue.exists() else None
    fm = formation(raw, f, base)
    ov, owner = overrides(mod)
    said = BT.load_line_overrides(mod).get(s, {})
    native_lines = BT.lines(base) if base is not None else []
    # The entrance card is already shown in the selected formation's AI.
    # New formation scripts do not have entries in the retail sceneNNN.txt index.
    native_scripts = {(line.area, line.owner, line.script) for line in native_lines}
    all_lines = [line for line in BT.lines(raw) if base is None or line.area != "formation"
                 or (line.area, line.owner, line.script) in native_scripts]
    index = {(ln.area, ln.owner, ln.script, ln.pos): i for i, ln in enumerate(all_lines)}
    base_lines = {i: BT.decode_line(ln.raw) for i, ln in enumerate(native_lines)}
    attack_names = {}
    for i in range(32):
        aid = u16(raw, BT.ATTACK_IDS + 2 * i)
        if aid != 0xFFFF:
            o = BT.ATTACK_NAMES + BT.NAME * i
            attack_names[aid] = text.decode(raw[o:o + BT.NAME].split(b"\xff", 1)[0], stop_at_end=False)
    enemies = []
    seen = set()
    for e in fm["enemies"]:
        if e["slot"] is None or e["slot"] in seen:
            enemies.append({**e, "same_as": next((x["actor"] for x in enemies if x["id"] == e["id"]), None)})
            continue
        seen.add(e["slot"])
        o = combat.ENEMY_BASE + combat.ENEMY_RECORD * e["slot"]
        st_b = combat.enemy_stats(raw[o:o + combat.ENEMY_RECORD])
        st_o = combat.enemy_stats(base[o:o + combat.ENEMY_RECORD]) if base is not None else st_b
        mod_e = ov["enemy"].get(e["id"], {})
        drops = []
        for d in st_b["drops"]:
            kind = "item" if d["item"] < 128 else "weapon" if d["item"] < 256 else "armor" if d["item"] < 288 \
                else "accessory"
            drops.append({**d, "name": names.name(kind, d["item"]) if names else f"item {d['item']:#x}"})
        enemies.append({
            **e, "stats": st_b,
            "trace": _trace(["name", *combat.ENEMY_FIELDS], st_o, st_b, mod_e, owner.get(("enemy", e["id"])),
                            f"enemy.{e['id']:#06x}"),
            "elements": [{"element": A.ELEMENTS[x["element"]] if x["element"] < 16 else x["element"],
                          "rate": ELEMENT_RATES.get(x["rate"], f"{x['rate']:#04x}")} for x in st_b["elements"]],
            "immune": A.mask_names("status", st_b["status_immunities"] ^ 0xFFFFFFFF)
            if st_b["status_immunities"] != 0xFFFFFFFF else [],
            "drops": drops,
            "attacks": [x for x in (attack_detail(raw, base, aid, ov, owner) for aid in st_b["attacks"]) if x],
            "ai": ai_listing(raw, e["slot"], attack_names, index, said, base_lines),
        })
    form_ai = [{"script": si, "name": BT.SCRIPT_NAMES[si],
                "lines": [BT.decode_line(op.arg[:-1]) for op in ops if op.code == BT.SAY]}
               for si, ops in enumerate((BT.ai_area(raw, "formation")[f] or []) if f < 4 else []) if ops]
    return {"id": battle_id, "scene": s, "formation": f, **{k: v for k, v in fm.items() if k != "enemies"},
            "enemies": enemies, "attack_names": {f"{k:#06x}": v for k, v in attack_names.items()},
            "formation_ai": form_ai, "lines_file": f"mod/text/battle/scene{s:03d}.txt",
            "lines": [{"index": i, "text": BT.decode_line(ln.raw), "ff7": base_lines.get(i), "mod": said.get(i),
                       "owner": f"{ln.area} {ln.owner}", "script": BT.SCRIPT_NAMES[ln.script]}
                      for i, ln in enumerate(all_lines)]}


# -- setups: presets, spec <-> scenario, TOML ----------------------------------------------------

PARTY_KEYS = ("level", "hp", "mp", "str", "vit", "mag", "spr", "dex", "lck", "weapon", "armor", "accessory",
              "materia", "armor_materia", "limit_level", "limit_gauge", "learned", "row")
SUMMON_MATERIA = ["Choco/Mog", "Shiva", "Ifrit", "Ramuh", "Titan", "Odin", "Leviathan", "Bahamut"]
PRESETS = [
    {"key": "jerry-tough", "title": "Jerry alone, level 30, every element",
     "party": [{"who": "jerry", "level": 30, "hp": 3000, "mp": 400,
                "materia": ["Fire:master", "Ice:master", "Lightning:master", "Earth:master", "Restore:master"]}],
     "items": {"Potion": 9, "Hi-Potion": 5, "Phoenix Down": 5, "Remedy": 5, "Ether": 5}},
    {"key": "opening", "title": "Jerry and George as after New Game", "party": [{"who": "jerry"}, {"who": "george"}],
     "items": {"Potion": 3, "Phoenix Down": 1}},
    {"key": "trio-20", "title": "Jerry, George, Elaine at level 20",
     "party": [{"who": "jerry", "level": 20, "hp": 1200, "mp": 150, "materia": ["Fire", "Restore"]},
               {"who": "george", "level": 20, "hp": 1400, "mp": 100, "materia": ["Ice"]},
               {"who": "elaine", "level": 20, "hp": 1100, "mp": 120, "materia": ["Lightning"]}],
     "items": {"Potion": 9, "Hi-Potion": 5, "Phoenix Down": 3, "Remedy": 3}},
    {"key": "snap-ready", "title": "Jerry with a full Snap! gauge (level 1)",
     "party": [{"who": "jerry", "hp": 999, "limit_level": 1, "limit_gauge": "full", "learned": ["1-1", "1-2"]}],
     "items": {"Potion": 3}},
    {"key": "cameos", "title": "Jerry with the first eight Cameos",
     "party": [{"who": "jerry", "hp": 999, "mp": 999, "materia": SUMMON_MATERIA}], "items": {"Ether": 5}},
]


def party_members(mod: Path | None = None) -> list[dict]:
    """The nine party members: the key setups use (the cast name as a slug:
    jerry, george, air-bud), the cast name and FF7's key, in FF7's order."""
    from ..emu.names import CHARACTERS
    try:
        party = (tomllib.loads(((mod or config.MOD) / "cast.toml").read_text()).get("party") or {})
    except (OSError, tomllib.TOMLDecodeError):
        party = {}
    return [{"key": slug(party.get(k, k)), "name": party.get(k, k), "ff7": k} for k in CHARACTERS]


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


def to_scenario(spec: dict) -> dict:
    """A combat setup -> scenario tables (fs7.scenario), the battle first:
    toggles on the battle step, enemy HP and conditions as pokes, then the
    turns. play_from stops before the first turn."""
    battle = int(spec["battle"])
    party = spec.get("party") or []
    if not 1 <= len(party) <= 3:
        raise ValueError("the party needs 1 to 3 members")
    setup: dict = {"party": [p["who"] for p in party]}
    if spec.get("items"):
        setup["items"] = {str(k): int(v) for k, v in spec["items"].items() if v}
    for p in party:
        fields = _clean({k: p.get(k) for k in PARTY_KEYS})
        for k in ("level", "hp", "mp", "str", "vit", "mag", "spr", "dex", "lck", "limit_level"):
            if k in fields:
                fields[k] = int(fields[k])
        if "limit_gauge" in fields and fields["limit_gauge"] != "full":
            fields["limit_gauge"] = int(fields["limit_gauge"])
        if fields:
            setup[p["who"]] = fields
    debug = spec.get("debug") or {}
    first = {"battle": battle, **{t: True for t in ("freeze", "immortal", "full_atb") if debug.get(t)}}
    steps = [first]
    hp = {str(k): int(v) for k, v in (debug.get("enemy_hp") or {}).items() if str(v).strip()}
    if hp:
        steps.append({"set_hp": hp})
    for c in debug.get("conditions") or []:
        if c.get("what"):
            steps.append({"inflict": c["what"], "on": int(c.get("on", 0)), **({"keep": True} if c.get("keep") else {})})
    play_from = len(steps)
    for t in spec.get("turns") or []:
        steps.append(turn_step(t))
    data = {"title": spec.get("title") or f"Battle {battle}",
            "about": spec.get("about") or "Set up in the studio's Combat tab (docs/STUDIO.md).",
            "tags": ["battle", "combat-tester"], "play_from": play_from,
            "start": dict(spec.get("start") or DEFAULT_START), "setup": setup, "step": steps}
    return data


def turn_step(t: dict) -> dict:
    kind = t.get("do")
    if kind not in TURN_KINDS:
        raise ValueError(f"turn: unknown action {kind!r} ({', '.join(TURN_KINDS)})")
    if kind == "raw":
        return dict(t.get("step") or {})
    st: dict = {}
    if kind == "attack":
        st["attack"] = int(t["target"]) if t.get("target") not in (None, "") else True
    elif kind in ("magic", "summon", "item", "limit"):
        if t.get("what") in (None, ""):
            raise ValueError(f"turn: {kind} needs what to use")
        st[kind] = t["what"]
        if t.get("target") not in (None, ""):
            st["target"] = int(t["target"])
    elif kind == "wait":
        st["run"] = int(t.get("frames") or 600)
    elif kind in ("inflict", "clear"):
        st[kind] = t.get("what") or "poison"
        st["on"] = int(t.get("target") or 0)
    elif kind == "set_hp":
        st["set_hp"] = {str(t.get("target") or 4): int(t.get("what") or 1)}
    elif kind == "finish":
        st["finish"] = True
        if t.get("kill") is False:
            st["kill"] = False
    if kind in ("attack", "magic", "summon", "item", "limit") and t.get("who") not in (None, ""):
        st["who"] = int(t["who"])
    for k in ("name", "shot"):
        if t.get(k):
            st[k] = str(t[k])
    expect = [e for e in (t.get("expect") or []) if str(e).strip()]
    if expect:
        st["expect"] = expect
    return st


def from_scenario(data: dict, name: str = "") -> dict:
    """Scenario tables -> a combat setup (the inverse of to_scenario; steps
    the tab has no form for come back as "raw" turns and are kept)."""
    steps = list(data.get("step") or [])
    first = next((i for i, st in enumerate(steps) if "battle" in st), None)
    if first is None:
        raise ValueError("no battle step")
    b = steps[first]
    debug: dict = {t: True for t in ("freeze", "immortal", "full_atb") if b.get(t)}
    setup = dict(data.get("setup") or {})
    party = []
    for who in setup.get("party", []):
        party.append({"who": who, **(setup.get(who) or {})})
    turns = []
    play_from = int(data.get("play_from", first + 1))
    for i, st in enumerate(steps[first + 1:], first + 1):
        if i < play_from and "set_hp" in st and not st.get("expect"):
            debug["enemy_hp"] = {**debug.get("enemy_hp", {}), **st["set_hp"]}
            continue
        if i < play_from and "inflict" in st and set(st) <= {"inflict", "on", "keep"}:
            debug.setdefault("conditions", []).append({"what": st["inflict"], "on": st.get("on", 0),
                                                       "keep": st.get("keep", False)})
            continue
        turns.append(step_turn(st))
    return {"name": name, "title": data.get("title", ""), "about": data.get("about", ""),
            "battle": int(b["battle"]), "start": data.get("start") or DEFAULT_START, "party": party,
            "items": setup.get("items") or {}, "debug": debug, "turns": turns}


def step_turn(st: dict) -> dict:
    extra = {k: st[k] for k in ("name", "shot", "expect") if k in st}
    known = {"who", "target", "name", "shot", "expect"}
    if "attack" in st and set(st) <= known | {"attack"}:
        tgt = st.get("target", st["attack"] if st["attack"] is not True else None)
        return {"do": "attack", "who": st.get("who"), "target": tgt, **extra}
    for kind in ("magic", "summon", "item", "limit"):
        if kind in st and set(st) <= known | {kind}:
            return {"do": kind, "what": st[kind], "who": st.get("who"), "target": st.get("target"), **extra}
    if "run" in st and set(st) <= known | {"run"}:
        return {"do": "wait", "frames": st["run"], **extra}
    if "finish" in st and set(st) <= known | {"finish", "kill"}:
        return {"do": "finish", **({"kill": False} if st.get("kill") is False else {}), **extra}
    return {"do": "raw", "step": st}


_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(k) -> str:
    k = str(k)
    return k if _BARE.match(k) else json.dumps(k, ensure_ascii=False)


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + " }" if v else "{}"
    raise TypeError(f"can't write {type(v).__name__} to TOML")


def to_toml(data: dict) -> str:
    """Scenario tables as a TOML file in the shape of tests/scenarios/."""
    out = []
    for k in ("title", "about", "tags", "play_from"):
        if k not in data:
            continue
        v = data[k]
        if k == "about" and "\n" in v:
            out.append(f'about = """{v.strip()}"""'.replace("\\", "\\\\") if '"""' not in v else f"about = {_value(v)}")
        else:
            out.append(f"{k} = {_value(v)}")
    for k, v in data.items():
        if k not in ("title", "about", "tags", "play_from", "start", "setup", "step"):
            out.append(f"{_key(k)} = {_value(v)}")
    for table in ("start", "setup"):
        if data.get(table):
            out += ["", f"[{table}]"] + [f"{_key(k)} = {_value(v)}" for k, v in data[table].items()]
    for st in data.get("step", []):
        out += ["", "[[step]]"] + [f"{_key(k)} = {_value(v)}" for k, v in st.items()]
    text_ = "\n".join(out) + "\n"
    tomllib.loads(text_)          # it must read back
    return text_


def check_setup(data: dict, image: Path) -> list[str]:
    """Problems found without the emulator: the scenario rules, and every
    name in [setup] resolved against the build's and FF7's KERNEL text."""
    from .. import scenario as SC
    from ..emu import names as N
    from ..emu import savemap as SM
    problems = SC.validate(SC.Scenario("combat", SC.SCENARIOS / "combat.toml", data))
    try:
        SM.Setup.parse(data.get("setup") or {}, N.load(str(Path(image).resolve())))
    except (KeyError, ValueError) as e:
        problems.append(f"setup: {str(e).strip(chr(34) + chr(39))}")
    nm = N.load(str(Path(image).resolve()))
    for i, st in enumerate(data.get("step", []), 1):
        for kind, table in (("magic", "magic"), ("summon", "summon"), ("item", "item")):
            if kind in st and not isinstance(st[kind], int) and not str(st[kind]).startswith("{"):
                try:
                    nm.id(table, st[kind]) if kind != "item" else N.inventory_id(nm, st[kind])
                except KeyError as e:
                    problems.append(f"step {i}: {str(e).strip(chr(34))}")
    return problems


def suggest_expectations(run: dict) -> dict[int, list[str]]:
    """Expectations that hold for what a run did, per scenario step number:
    the action picked, damage or healing on the target, MP paid, conditions
    gained, the battle's result, the enemy lines shown (for saving a run as
    a regression scenario; edit before saving)."""
    out: dict[int, list[str]] = {}
    for row in run.get("log", []):
        step = row.get("step")
        if not step or row.get("side") != "party" or row.get("error"):
            continue
        ex = out.setdefault(step, [])
        if row.get("action_id") is not None and row.get("kind") in ("magic", "summon", "item", "limit"):
            ex.append(f"action == {row['action_id']}")
        for eff in row.get("effects", []):
            k = eff["actor"]
            if eff.get("hp", 0) < 0:
                ex.append(f"after[{k}]['hp'] < before[{k}]['hp']")
            elif eff.get("hp", 0) > 0:
                ex.append(f"after[{k}]['hp'] > before[{k}]['hp']")
            if eff.get("mp", 0) < 0 and k < 4:
                ex.append(f"after[{k}]['mp'] < before[{k}]['mp']")
            for c in eff.get("gained", []):
                ex.append(f"'{c}' in after[{k}]['conditions']")
            for c in eff.get("lost", []):
                ex.append(f"'{c}' not in after[{k}]['conditions']")
    last = max((s.get("step", 0) for s in run.get("steps", [])), default=0)
    if run.get("result") and last:
        out.setdefault(last, []).append(f"result == '{run['result']}'")
    for msg in dict.fromkeys(t for _, t in run.get("messages", [])):
        if last:
            out.setdefault(last, []).append(f"{msg!r} in messages")
    return {k: list(dict.fromkeys(v)) for k, v in out.items() if v}


# -- scripted runs: the worker ---------------------------------------------------------------------

CLIP_SIZE = (320, 240)
SHEET_COLS = 8
SHEET_MAX = 64          # thumbnails on a contact sheet; the interval doubles past this
SAMPLE_EVERY = 30       # timeline sample at least every N frames (and on every HP/MP/condition change)


def _snap(m) -> dict[int, tuple[int, int, int, int]]:
    from ..emu import battle as B
    out = {}
    for k in B.PARTY_SLOTS + B.ENEMY_SLOTS:
        a = m.read(B.actor_addr(k), 0x34)
        hp, max_hp = struct.unpack_from("<II", a, B.A_HP)
        if 0 < max_hp <= B.MAX_HP and hp <= max_hp:
            out[k] = (hp, struct.unpack_from("<H", a, B.A_MP)[0], struct.unpack_from("<I", a, B.A_STATUS)[0],
                      m.u16(B.ui_addr(k) + B.U_ATB))
    return out


class Recorder:
    """Per-frame Machine hook for a scripted run, armed at the battle step:
    every HP/MP/condition change (frame, actor, delta), the attack id
    executing (ACTING) when it changes, enemies' turns ending (their ATB
    leaving "ready"), song changes, timeline samples, a contact-sheet
    thumbnail every `sheet` frames, clip frames at 30 fps piped to ffmpeg and
    the sound (Machine.record). build_log turns it into the action log."""

    def __init__(self, m, outdir: Path, sheet: int = 60, clip: bool = True, emit=None):
        self.m, self.outdir, self.sheet, self.clip = m, outdir, max(1, int(sheet)), clip
        self.emit = emit or (lambda *_: None)
        self.armed = False
        self.t0: int | None = None
        self.samples: list = []
        self.maxes: dict[int, tuple[int, int]] = {}
        self.changes: list[dict] = []
        self.acting: list[tuple[int, int]] = []
        self.actions: list[tuple[int, dict]] = []    # (frame, action) each time a new action starts (CURRENT; T109)
        self._action_key = None
        self.turn_ends: list[tuple[int, int]] = []
        self.songs: list[dict] = []
        self.thumbs: list = []
        self.prev: dict = {}
        self.cur = 0
        self.song: int | None = None
        self._key = None
        self._last = -10 ** 9
        self._live = 0.0
        self.ff = None
        self.clip_frames = 0
        self.video_tmp = outdir / "video.mp4"

    def arm(self) -> None:
        self.armed = True
        self.m.record()
        if self.clip and shutil.which("ffmpeg"):
            w, h = CLIP_SIZE
            fps = (self.m.info.fps if getattr(self.m, "info", None) else 59.94) / 2
            self.ff = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                 "-pix_fmt", "yuv420p", str(self.video_tmp)], stdin=subprocess.PIPE)

    def t(self, frame: int) -> int:
        return max(0, frame - (self.t0 or frame))

    def __call__(self, m) -> None:
        if not self.armed:
            return
        from PIL import Image

        from ..emu import battle as B
        from ..emu.battle import condition_names
        f = m.frames
        if self.t0 is None:
            self.t0 = f
        t = f - self.t0
        frame = m.frame
        if frame is not None and (self.ff is not None and t % 2 == 0 or t % self.sheet == 0):
            img = Image.fromarray(frame[..., :3])
            if self.ff is not None and t % 2 == 0:
                try:
                    self.ff.stdin.write((img if img.size == CLIP_SIZE else img.resize(CLIP_SIZE)).tobytes())
                    self.clip_frames += 1
                except (BrokenPipeError, OSError):
                    self.ff = None
            if t % self.sheet == 0:
                self.thumbs.append((t, img.resize((160, 120))))
                if len(self.thumbs) > SHEET_MAX:
                    self.thumbs = self.thumbs[::2]
                    self.sheet *= 2
        if not B.loaded(m):
            return
        snap = _snap(m)
        if snap.keys() - self.maxes.keys() or t - self._last >= SAMPLE_EVERY:
            for k in snap:
                self.maxes[k] = (m.u32(B.actor_addr(k) + B.A_MAX_HP), m.u16(B.actor_addr(k) + B.A_MAX_MP))
        for k, v in snap.items():
            p = self.prev.get(k)
            if p is None:
                continue
            if p[:3] != v[:3]:
                was, now = set(condition_names(p[2])), condition_names(v[2])
                self.changes.append({"frame": t, "actor": k, "hp": v[0] - p[0], "mp": v[1] - p[1],
                                     "gained": [c for c in now if c not in was],
                                     "lost": [c for c in condition_names(p[2]) if c not in now]})
            if k >= 4 and p[3] == 0xFFFF and v[3] != 0xFFFF:
                self.turn_ends.append((t, k))
        cur = m.u16(B.ACTING)
        if cur != self.cur:
            self.acting.append((t, cur))
            self.cur = cur
        raw = m.read(B.CURRENT, 8)
        if raw != self._action_key:
            self._action_key = raw
            a = B.current_action(m)
            if a is not None:
                self.actions.append((t, a))
        song = m.u16(B.SONG)
        if song != self.song:
            self.songs.append({"frame": t, "song": song})
            self.song = song
        key = {k: v[:3] for k, v in snap.items()}
        if key != self._key or t - self._last >= SAMPLE_EVERY:
            self.samples.append([t, {k: list(v) for k, v in snap.items()}])
            self._key, self._last = key, t
        self.prev = snap
        now = time.monotonic()
        if now - self._live > 0.5:
            self._live = now
            self.emit({"type": "live", "frame": t, "song": song, "acting": cur or None,
                       "actors": {k: v[:2] for k, v in snap.items()}})

    def finish(self) -> dict:
        """Close the clip (muxed with the sound), the sheet and the sound (AAC)."""
        from ..scenario import contact
        files = {}
        pcm = self.m.recorded() if self.m.recording is not None else None
        wav = self.outdir / "battle.wav"
        if pcm is not None and len(pcm):
            self.m.save_wav(wav, pcm)
            files["audio"] = "battle.wav"
        if self.ff is not None:
            self.ff.stdin.close()
            self.ff.wait(timeout=120)
            if self.video_tmp.exists() and self.clip_frames:
                cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(self.video_tmp)]
                if "audio" in files:
                    cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "128k", "-shortest"]
                cmd += ["-c:v", "copy", "-movflags", "+faststart", str(self.outdir / "clip.mp4")]
                if subprocess.run(cmd, capture_output=True).returncode == 0:
                    files["clip"] = "clip.mp4"
            self.video_tmp.unlink(missing_ok=True)
        if "audio" in files and shutil.which("ffmpeg"):
            m4a = self.outdir / "battle.m4a"
            r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "128k",
                                str(m4a)], capture_output=True)
            if r.returncode == 0:
                wav.unlink()
                files["audio"] = m4a.name
        if self.thumbs:
            contact([im for _, im in self.thumbs], self.outdir / "sheet.png", cols=SHEET_COLS, size=(160, 120))
            files["sheet"] = "sheet.png"
        return files


def _cast_names() -> dict[int, str]:
    from ..emu.names import CHARACTERS
    try:
        party = config.cast().get("party") or {}
    except OSError:
        party = {}
    return {i: party.get(key, key) for i, key in enumerate(CHARACTERS)}


def run_spec(spec: dict, outdir: Path, emit=print, machine=None) -> dict:
    """One scripted run (the worker's job): reach the start, set the party
    up, run the steps with a Recorder, write run.json. Errors are recorded."""
    from .. import scenario as SC
    from ..emu import names as N
    from ..emu import savemap as SM
    from ..emu.boot import Machine
    image = Path(spec["image"])
    outdir.mkdir(parents=True, exist_ok=True)
    data = to_scenario(spec)
    name = spec.get("name") or slug(data["title"])
    run: dict = {"id": outdir.name, "name": name, "title": data["title"], "spec": spec, "scenario": data,
                 "image": str(image), "build_key": SC.image_key(image), "channel": channel_of(image),
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": True, "error": None, "steps": [], "log": [],
                 "checks": [], "timings": {}}
    t_all = time.time()
    emit({"type": "progress", "what": "starting the emulator"})
    m = machine or Machine(image)
    rec = Recorder(m, outdir, sheet=int(spec.get("sheet") or 60), clip=spec.get("clip", True), emit=emit)
    res = SC.CaseResult(name, "")
    ctx = None
    windows: list[dict] = []
    try:
        s = SC.from_data(name, data)
        nm = N.load(str(image.resolve()))
        t0 = time.time()
        emit({"type": "progress", "what": "start state and party setup"})
        ctx = SC.prepare(m, image, s, {}, outdir, nm, res=res, log=lambda *_: None)
        run["timings"]["start"] = res.start
        run["timings"]["setup_s"] = round(time.time() - t0 - (res.start or {}).get("seconds", 0), 2)
        m.hooks.insert(0, rec)
        steps = data["step"]
        for i, st in enumerate(steps, 1):
            act = next((k for k in st if k in SC.STEP_ACTIONS), "check")
            emit({"type": "progress", "what": f"step {i}/{len(steps)}: {act}", "step": i, "of": len(steps)})
            if act == "battle":
                rec.arm()
            f0, w0 = m.frames, time.time()
            out = SC.run_step(ctx, st, res, i)
            out.pop("state", None)
            out["kind"] = act
            out["wall"] = round(time.time() - w0, 2)
            run["steps"].append(out)
            windows.append({"step": i, "kind": act, "st": st, "out": out, "f0": rec.t(f0), "f1": rec.t(m.frames)})
            if act == "battle":
                run["timings"]["battle_on_frames"] = out["frames"]
                run["timings"]["battle_on_s"] = out["seconds"]
            if not res.ok and any(not c["ok"] for c in res.checks if c.get("step") == i):
                emit({"type": "progress", "what": f"step {i}: an expectation failed (the run goes on)"})
    except Exception as e:
        import traceback
        res.ok, res.error = False, f"{type(e).__name__}: {e}"
        run["trace"] = traceback.format_exc(limit=8)
        try:
            m.shot(outdir / "error.png")
            res.shots.append("error.png")
        except Exception:
            pass
    finally:
        if rec in m.hooks:
            m.hooks.remove(rec)
        files = rec.finish()
    b = ctx.battle if ctx else None
    party = SM.party(m) if ctx else []
    names = _cast_names()
    actor_names = {k: names.get(c, f"party {k}") for k, c in enumerate(party)}
    fm = formation(scene_raws(image)[int(spec["battle"]) // 4], int(spec["battle"]) % 4)
    for e in fm["enemies"]:
        actor_names[e["actor"]] = e["name"]
    run.update(ok=res.ok and not res.error, error=res.error, checks=res.checks, shots=res.shots, files=files,
               setup=res.setup, result=b.result if b else None,
               messages=[[rec.t(f), t] for f, t in (b.messages if b else [])],
               actors={str(k): v for k, v in actor_names.items()}, formation=fm)
    run["log"] = build_log(windows, rec, b, actor_names, scene_raws(image)[int(spec["battle"]) // 4])
    run["timeline"] = {"samples": rec.samples, "songs": rec.songs, "acting": rec.acting, "turn_ends": rec.turn_ends,
                       "actions": rec.actions,
                       "changes": rec.changes, "max": {str(k): list(v) for k, v in rec.maxes.items()}}
    run["frames"] = (rec.samples[-1][0] if rec.samples else 0)
    run["seconds"] = round(time.time() - t_all, 2)
    run["timings"]["total_s"] = run["seconds"]
    run["timings"]["emulated_frames"] = res.frames or sum(s.get("frames", 0) for s in run["steps"])
    run["clip_frames"] = rec.clip_frames
    _write_json(outdir / "run.json", run)
    if machine is None:
        m.close()
    emit({"type": "done", "ok": run["ok"], "error": run["error"]})
    return run


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


BURST_GAP = 4           # changes this close (frames) belong to one action landing
ACTIONS = ("attack", "magic", "summon", "item", "limit")
POKES = ("battle", "set_hp", "inflict", "clear", "finish")


def _merge(changes: list[dict]) -> list[dict]:
    acc: dict[int, dict] = {}
    for c in changes:
        e = acc.setdefault(c["actor"], {"actor": c["actor"], "hp": 0, "mp": 0, "gained": [], "lost": []})
        e["hp"] += c["hp"]
        e["mp"] += c["mp"]
        for x in c["gained"]:
            if x in e["lost"]:
                e["lost"].remove(x)
            elif x not in e["gained"]:
                e["gained"].append(x)
        for x in c["lost"]:
            if x in e["gained"]:
                e["gained"].remove(x)
            elif x not in e["lost"]:
                e["lost"].append(x)
    return [e for e in sorted(acc.values(), key=lambda e: e["actor"]) if e["hp"] or e["mp"] or e["gained"] or e["lost"]]


def build_log(windows: list[dict], rec: Recorder, b, actor_names: dict, raw: bytes) -> list[dict]:
    """The per-action log, in frame order. Every HP/MP/condition change the
    Recorder saw is grouped into bursts (one action landing) and given to:
    the step that poked it (enemy HP, conditions, the finishing kill); an
    enemy action when the action executing then (CURRENT, recorded each time
    one starts: actor, command, attack; T109) is an enemy's, or, in runs
    recorded without it, when the attack executing (ACTING) is one of the
    scene's enemy attacks, the enemy being the one whose turn ends next;
    else the party action running then, if the burst hits an enemy, that
    action's target or its user's MP. Every enemy action that started gets
    a row, even one that changes nothing (Search Scope) or repeats the
    attack before it (ACTING does not change then; CURRENT's serial does)."""
    from ..emu import battle as B
    from ..emu import names as N
    attack_names = {}
    for i in range(32):
        aid = u16(raw, BT.ATTACK_IDS + 2 * i)
        if aid != 0xFFFF:
            o = BT.ATTACK_NAMES + BT.NAME * i
            attack_names[aid] = text.decode(raw[o:o + BT.NAME].split(b"\xff", 1)[0], stop_at_end=False)
    revives = [(rec.t(ev["frame"]), k) for ev in (b.log if b is not None else []) if ev.get("event") == "revive"
               for k in ev["actors"]]
    rows: list[dict] = []
    for t, k in revives:
        rows.append({"frame": t, "end": t, "side": "debug", "kind": "revive",
                     "what": f"kept alive: {actor_names.get(k, k)} refilled (party can't die)", "effects": []})
    changes = [c for c in rec.changes
               if not (c["hp"] > 0 and any(k == c["actor"] and rt - 2 <= c["frame"] <= rt + 2 for rt, k in revives))]
    bursts: list[dict] = []
    for c in sorted(changes, key=lambda c: c["frame"]):
        if bursts and c["frame"] - bursts[-1]["last"] <= BURST_GAP:
            bursts[-1]["changes"].append(c)
            bursts[-1]["last"] = c["frame"]
        else:
            bursts.append({"frame": c["frame"], "last": c["frame"], "changes": [c]})

    def acting_at(t: int) -> int:
        cur = 0
        for f, a in rec.acting:
            if f > t:
                break
            cur = a
        return cur

    actions = getattr(rec, "actions", [])

    def action_at(t: int) -> tuple[int, dict] | None:
        cur = None
        for f, a in actions:
            if f > t:
                break
            cur = (f, a)
        return cur

    def enemy_attack(t: int) -> bool:
        if actions:
            cur = action_at(t + 2)
            return cur is not None and cur[1]["actor"] >= 4
        return acting_at(t + 2) in attack_names

    party_w = [w for w in windows if w["kind"] in ACTIONS]
    poke_w = [w for w in windows if w["kind"] in POKES]
    owned: dict[int, list] = {id(w): [] for w in windows}
    enemy_bursts = []
    for bu in bursts:
        t, actors = bu["frame"], {c["actor"] for c in bu["changes"]}
        w = next((w for w in poke_w if w["f0"] - 1 <= t <= w["f0"] + 3), None)
        if w is None and not enemy_attack(t):
            w = next((w for w in party_w if w["f0"] <= t <= w["f1"] and (
                any(a >= 4 for a in actors) or w["out"].get("target") in actors
                or any(c["actor"] == w["out"].get("who") and c["mp"] for c in bu["changes"]))), None)
        if w is not None:
            owned[id(w)].append(bu)
        else:
            enemy_bursts.append(bu)
    seen_acting = set()
    seen_actions = set()
    for bu in enemy_bursts:
        t = bu["frame"]
        cur = action_at(t + 2) if actions else None
        if cur is not None and cur[1]["actor"] >= 4:
            seen_actions.add(cur[0])
            who, aid, targets = cur[1]["actor"], cur[1]["attack"] or 0, cur[1]["targets"]
        else:
            aid = acting_at(t + 2)
            aid = aid if aid in attack_names else 0
            who, targets = next((k for f, k in rec.turn_ends if f >= t), None), None
            start = next((f for f, a in reversed(rec.acting) if a and f <= t), None)
            if start is not None:
                seen_acting.add(start)
        rows.append({"frame": t, "end": bu["last"], "side": "enemy", "who": who,
                     "who_name": actor_names.get(who, "an enemy") if who is not None else "an enemy",
                     "kind": "enemy attack", "what": attack_names.get(aid, "") if aid else "",
                     "attack": aid or None, "targets": targets, "effects": _merge(bu["changes"])})
    if actions:
        for f, a in actions:
            if a["actor"] >= 4 and a["command"] == B.ENEMY_ATTACK and f not in seen_actions:
                rows.append({"frame": f, "end": f, "side": "enemy", "who": a["actor"],
                             "who_name": actor_names.get(a["actor"], "an enemy"), "kind": "enemy attack",
                             "what": attack_names.get(a["attack"], "") if a["attack"] else "", "attack": a["attack"],
                             "targets": a["targets"], "effects": []})
    else:
        for f, a in rec.acting:
            if a in attack_names and f not in seen_acting and not any(r["side"] == "enemy" and f <= r["frame"] <= f + 60 for r in rows):
                who = next((k for ft, k in rec.turn_ends if ft >= f), None)
                rows.append({"frame": f, "end": f, "side": "enemy", "who": who,
                             "who_name": actor_names.get(who, "an enemy") if who is not None else "an enemy",
                             "kind": "enemy attack", "what": attack_names.get(a, ""), "attack": a, "effects": []})
    nm = None
    for w in windows:
        out, st, kind = w["out"], w["st"], w["kind"]
        eff = _merge([c for bu in owned[id(w)] for c in bu["changes"]])
        if kind not in ACTIONS:
            if kind in POKES + ("run", "check") or out.get("skipped"):
                rows.append({"frame": w["f0"], "end": w["f1"], "side": "step", "step": w["step"], "kind": kind,
                             "what": _step_text(st, out), "effects": eff})
            continue
        if out.get("before") is None:
            rows.append({"frame": w["f0"], "end": w["f1"], "side": "party", "step": w["step"], "kind": kind,
                         "what": str(st.get(kind)), "error": "the action did not land", "effects": eff})
            continue
        who, aid, what = out.get("who"), out.get("action"), st.get(kind)
        if kind in ("magic", "summon", "item") and b is not None and aid is not None:
            nm = nm or N.load(str(Path(b.m.image).resolve()))
            what = nm.name("item" if kind == "item" else kind, aid)
        landed = owned[id(w)][0]["frame"] if owned[id(w)] else w["f1"]
        rows.append({"frame": landed, "chosen": w["f0"], "end": w["f1"], "side": "party", "step": w["step"],
                     "who": who, "who_name": actor_names.get(who, f"party {who}"), "kind": kind,
                     "what": "Attack" if kind == "attack" else str(what), "action_id": aid,
                     "command_id": out.get("command_id"), "target": out.get("target"),
                     "target_name": actor_names.get(out.get("target")), "effects": eff,
                     "kernel": aid if kind == "magic" else (56 + aid if kind == "summon" and aid is not None else None),
                     **({} if eff else {"note": "no HP, MP or condition change (a miss, or nothing to heal)"})})
    for f, t in (b.messages if b is not None else []):
        f = rec.t(f)
        row = min((r for r in rows if r["side"] == "enemy" and abs(r["frame"] - f) <= 90),
                  key=lambda r: abs(r["frame"] - f), default=None)
        if row is not None:
            row.setdefault("lines", []).append(t)
        else:
            rows.append({"frame": f, "end": f, "side": "line", "kind": "line", "what": t, "effects": []})
    for sg in rec.songs:
        rows.append({"frame": sg["frame"], "end": sg["frame"], "side": "music", "kind": "song", "song": sg["song"],
                     "what": song_name(sg["song"]), "effects": []})
    order = {"step": 0, "music": 1, "party": 2, "enemy": 2, "line": 3, "debug": 4}
    rows.sort(key=lambda r: (r["frame"], order.get(r["side"], 5)))
    for r in rows:
        for e in r["effects"]:
            e["name"] = actor_names.get(e["actor"], str(e["actor"]))
    return rows


def _step_text(st: dict, out: dict) -> str:
    if out.get("skipped"):
        return f"skipped (when {st.get('when')})"
    if "battle" in st:
        on = [t for t in ("freeze", "immortal", "full_atb") if st.get(t)]
        return f"battle {st['battle']}" + (f" ({', '.join(on)})" if on else "")
    if "finish" in st:
        return f"finish: {out.get('result')}"
    if "set_hp" in st:
        return "enemy HP " + ", ".join(f"{k}={v}" for k, v in st["set_hp"].items())
    if "inflict" in st:
        return f"inflict {st['inflict']} on {st.get('on', 0)}"
    if "clear" in st:
        return f"clear {st['clear']} on {st.get('on', 0)}"
    if "run" in st:
        return f"wait {st['run']} frames"
    return json.dumps(st)


@lru_cache(maxsize=1)
def _song_names() -> dict[int, str]:
    """song id -> what plays: FF7's title (akao.KNOWN, mod/music/revoice.toml)
    and the mod's cue that replaces it (everywhere, or in the swap's maps)."""
    from .. import akao
    out = dict(akao.KNOWN)
    try:
        for key, t in tomllib.loads((config.MOD / "music" / "revoice.toml").read_text()).items():
            if isinstance(t, dict) and "akao" in t:
                out[int(t["akao"])] = f"{t.get('track', key)}, re-voiced"
    except (OSError, tomllib.TOMLDecodeError):
        pass
    swaps = {}
    try:
        for sw in tomllib.loads((config.MOD / "music" / "mapsongs.toml").read_text()).get("swap", []):
            swaps[sw["cue"]] = sw.get("maps", [])
    except (OSError, tomllib.TOMLDecodeError, KeyError):
        pass
    try:
        from .. import music, soundtrack
        for path in music.score_paths(config.MOD / "music"):
            try:
                sid = soundtrack.song_id(config.MOD, path.stem)
            except Exception:
                continue
            ff7 = out.get(sid)
            where = f" in {', '.join(swaps[path.stem])}" if path.stem in swaps else ""
            out[sid] = f"the {path.stem} cue{where}" + (f" (FF7: {ff7})" if ff7 else "")
    except ImportError:
        pass
    return out


def song_name(sid: int | None) -> str:
    if sid is None:
        return ""
    return f"song {sid}" + (f": {_song_names()[sid]}" if sid in _song_names() else "")


def board_keys(image: Path, battle_id: int) -> list[str]:
    """Review-board shot keys for a battle's enemies: battle-enemyNNN (every
    boss asset's first key) for each enemy model placed."""
    fm = formation(scene_raws(image)[battle_id // 4], battle_id % 4)
    return list(dict.fromkeys(f"battle-enemy{e['id']:03d}" for e in fm["enemies"]))


def attach_sheet(run: dict, outdir: Path) -> list[str]:
    """Copy a finished run's sheet to out/<channel>/shots/combat/<run id>/<key>-sheet.png
    (fs7.review.ingame_shots picks those up for each boss in the fight)."""
    sheet = outdir / "sheet.png"
    if not run.get("ok") or not sheet.exists():
        return []
    dest = config.OUT / run["channel"] / "shots" / "combat" / run["id"]
    dest.mkdir(parents=True, exist_ok=True)
    keys = board_keys(Path(run["image"]), int(run["spec"]["battle"]))
    for k in keys:
        shutil.copyfile(sheet, dest / f"{k}-sheet.png")
    return keys


# -- the server: scripted runs ---------------------------------------------------------------------

def run_dir(rid: str) -> Path | None:
    if not RUN_ID.match(rid):
        return None
    hits = [d for d in config.OUT.glob(f"*/combat/{rid}") if d.is_dir()] if config.OUT.exists() else []
    return hits[0] if hits else None


def run_summary(run: dict) -> dict:
    return {"id": run.get("id"), "title": run.get("title"), "name": run.get("name"),
            "battle": (run.get("spec") or {}).get("battle"), "channel": run.get("channel"),
            "image": Path(run.get("image", "")).parent.name, "ok": run.get("ok"), "error": run.get("error"),
            "result": run.get("result"), "seconds": run.get("seconds"), "started": run.get("started"),
            "files": run.get("files", {})}


class Runs:
    """Scripted runs: one worker process each, one at a time (they share the
    box with other agents' emulators); progress kept in memory, results in
    out/<channel>/combat/<id>/run.json."""

    def __init__(self):
        self.live: dict[str, dict] = {}
        self.lock = asyncio.Lock()
        self.tasks: set = set()

    def start(self, spec: dict) -> dict:
        image = Path(spec["image"])
        name = slug(spec.get("name") or spec.get("title") or f"battle-{spec['battle']}")
        rid = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"[:64]
        while rid in self.live or run_dir(rid):
            rid = f"{rid[:57]}-{secrets.token_hex(2)}"
        outdir = config.OUT / channel_of(image) / "combat" / rid
        outdir.mkdir(parents=True, exist_ok=True)
        _write_json(outdir / "spec.json", spec)
        st = {"id": rid, "state": "queued", "progress": [], "live": None, "console": [], "dir": str(outdir),
              "title": spec.get("title") or f"Battle {spec['battle']}", "queued": time.time()}
        self.live[rid] = st
        task = asyncio.get_running_loop().create_task(self._work(st, outdir))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {"id": rid}

    async def _work(self, st: dict, outdir: Path) -> None:
        async with self.lock:
            st["state"], st["began"] = "running", time.time()
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "fs7.studio.combat", "run", str(outdir / "spec.json"), str(outdir),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, cwd=str(config.ROOT))
            st["proc"] = proc
            try:
                await asyncio.wait_for(self._read(st, proc), timeout=20 * 60)
                await proc.wait()
            except asyncio.TimeoutError:
                proc.kill()
                st["console"].append("killed after 20 minutes")
            st.pop("proc", None)
            st["state"] = "done" if (outdir / "run.json").exists() else "failed"
            st["ended"] = time.time()

    async def _read(self, st: dict, proc) -> None:
        while True:
            line = await proc.stdout.readline()
            if not line:
                return
            s = line.decode(errors="replace").rstrip()
            try:
                msg = json.loads(s)
            except ValueError:
                st["console"] = (st["console"] + [s])[-60:]
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("type") == "live":
                st["live"] = msg
            else:
                st["progress"] = (st["progress"] + [{**msg, "t": round(time.time() - st.get("began", time.time()), 2)}])[-40:]

    def get(self, rid: str) -> dict:
        st = self.live.get(rid)
        d = Path(st["dir"]) if st else run_dir(rid)
        if d is None:
            raise web.HTTPNotFound(text=f"no run {rid}")
        out = {k: v for k, v in (st or {"id": rid, "state": "done"}).items() if k != "proc"}
        if out["state"] in ("done", "failed") and (d / "run.json").exists():
            try:
                out["run"] = json.loads((d / "run.json").read_text())
            except ValueError:
                pass
            out["url"] = f"/files/combat/{d.parent.parent.name}/{rid}/"
        return out

    def list(self) -> list[dict]:
        rows = {}
        if config.OUT.exists():
            found = sorted(config.OUT.glob("*/combat/*/run.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for p in found[:MAX_RUNS]:
                try:
                    rows[p.parent.name] = run_summary(json.loads(p.read_text()))
                except (OSError, ValueError):
                    continue
        for rid, st in self.live.items():
            if st["state"] in ("queued", "running"):
                rows[rid] = {"id": rid, "title": st["title"], "state": st["state"]}
        return sorted(rows.values(), key=lambda r: r["id"][:15], reverse=True)[:MAX_RUNS]

    def stop(self) -> None:
        for st in self.live.values():
            proc = st.get("proc")
            if proc is not None and proc.returncode is None:
                proc.kill()


# -- the server: the interactive play worker ----------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Player:
    """One play server (`fs7 play`) on a local port, owned by the studio and
    proxied at /combat/play/; set up from a combat setup, stopped after
    PLAY_IDLE seconds without a viewer."""

    def __init__(self):
        self.proc = None
        self.port: int | None = None
        self.http: ClientSession | None = None
        self.ws = None
        self.monitor = None
        self.status: dict | None = None
        self.messages: list[dict] = []
        self.viewers = 0
        self.seen = time.monotonic()
        self.spec: dict | None = None
        self.log = config.SCRATCH / "combat-play.log"

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and self.port is not None

    async def ensure(self) -> None:
        if self.running and self.ws is not None and not self.ws.closed:
            return
        await self.stop()
        port = _free_port()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        logf = open(self.log, "ab")
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "fs7.studio.combat", "play", str(port), str(os.getpid()),
            stdout=logf, stderr=asyncio.subprocess.STDOUT, cwd=str(config.ROOT))
        logf.close()
        self.http = ClientSession(timeout=ClientTimeout(total=None, sock_connect=5))
        for _ in range(150):
            if self.proc.returncode is not None:
                raise web.HTTPInternalServerError(text=f"the play worker exited ({self.log})")
            try:
                async with self.http.get(f"http://127.0.0.1:{port}/") as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            await asyncio.sleep(0.2)
        else:
            raise web.HTTPGatewayTimeout(text="the play worker did not start in 30 s")
        self.port = port
        self.ws = await self.http.ws_connect(f"http://127.0.0.1:{port}/ws", max_msg_size=1 << 24, heartbeat=20)
        await self.ws.send_json({"type": "client", "quality": 20, "fps_div": 1 << 30, "audio": False})
        self.monitor = asyncio.get_running_loop().create_task(self._watch(self.ws))
        self.seen = time.monotonic()

    async def _watch(self, ws) -> None:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            try:
                m = json.loads(msg.data)
            except ValueError:
                continue
            if m.get("type") == "status":
                self.status = m
            elif m.get("type") in ("toast", "error", "loaded"):
                self.messages = (self.messages + [{**m, "t": time.time()}])[-20:]

    async def send(self, cmd: dict) -> None:
        if self.ws is None or self.ws.closed:
            raise web.HTTPConflict(text="no play session: press Play first")
        await self.ws.send_json({"type": "cmd", **cmd})

    async def setup(self, spec: dict, image: Path) -> dict:
        await self.ensure()
        data = to_scenario(spec)
        self.spec, self.messages = spec, []
        current = (self.status or {}).get("image")
        if not current or Path(current).resolve() != image.resolve():
            await self.send({"cmd": "load", "image": str(image)})
        await self.send({"cmd": "scenario", "name": slug(spec.get("name") or "combat"), "data": data,
                         "steps": data["play_from"]})
        return {"url": "/combat/play/", "play_from": data["play_from"]}

    def state(self) -> dict:
        self.seen = time.monotonic()
        st = self.status or {}
        battle = st.get("battle")
        if battle:
            battle = {**battle, "acting_name": None, "song_name": song_name(battle.get("song"))}
        return {"running": self.running, "viewers": self.viewers, "image": st.get("image"), "busy": st.get("busy"),
                "fps": st.get("fps"), "game": st.get("game"), "battle": battle, "toggles": st.get("toggles", {}),
                "error": st.get("error"), "messages": self.messages[-8:], "spec": self.spec}

    async def stop(self) -> None:
        if self.monitor is not None:
            self.monitor.cancel()
            self.monitor = None
        if self.ws is not None:
            await self.ws.close()
            self.ws = None
        if self.http is not None:
            await self.http.close()
            self.http = None
        if self.proc is not None and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
        self.proc, self.port, self.status = None, None, None

    async def reaper(self) -> None:
        while True:
            await asyncio.sleep(30)
            if self.running and self.viewers == 0 and time.monotonic() - self.seen > PLAY_IDLE:
                await self.stop()


# -- routes -------------------------------------------------------------------------------------------

COMBAT_KEY = web.AppKey("combat", dict)


def add_routes(app: web.Application, S) -> None:
    runs, player = Runs(), Player()
    app[COMBAT_KEY] = {"runs": runs, "player": player}

    async def on_startup(app):
        app[COMBAT_KEY]["reaper"] = asyncio.get_running_loop().create_task(player.reaper())

    async def on_cleanup(app):
        t = app[COMBAT_KEY].get("reaper")
        if t is not None:
            t.cancel()
        runs.stop()
        await player.stop()
    async def on_shutdown(app):           # before aiohttp waits on open handlers: ends the proxied streams
        await player.stop()
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)

    async def blocking(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def image_of(request, body: dict | None = None) -> Path:
        return check_image((body or {}).get("image") or request.query.get("image"))

    async def catalog(request):
        s = S(request)
        bl = await blocking(builds)
        from ..tasks import channel
        here = channel()
        default = next((b["image"] for b in bl if b["name"] == here), None) or \
            next((b["image"] for b in bl if b["kind"] == "build"), None) or (bl[0]["image"] if bl else None)
        return web.json_response({"builds": bl, "default_image": default, "presets": PRESETS,
                                  "party": party_members(s.mod), "bosses": await blocking(bosses),
                                  "editable": s.editable, "branch": s.branch, "turns": TURN_KINDS,
                                  "start": DEFAULT_START})

    async def get_formations(request):
        image = image_of(request)
        s = S(request)

        def work():
            rows = formations(image)
            where = battles_where(s.disc)
            boss_of = {}
            for b in bosses():
                for eid in b["enemies"]:
                    boss_of.setdefault(eid, b)
            for r in rows:
                r["where"] = where.get(r["id"], [])[:8]
                hit = next((boss_of[e["id"]] for e in r["enemies"] if e["id"] in boss_of), None)
                r["boss"] = {"key": hit["key"], "cameo": hit["cameo"], "ff7": hit["ff7"]} if hit else None
                r["enemies"] = [{k: e[k] for k in ("actor", "id", "name", "ff7")} for e in r["enemies"]]
            return rows
        return web.json_response(await blocking(work))

    async def get_battle(request):
        image = image_of(request)
        s = S(request)
        bid = int(request.match_info["id"])

        def work():
            from ..emu import names as N
            d = battle_detail(image, bid, s.mod, N.load(str(image.resolve())))
            d["where"] = battles_where(s.disc).get(bid, [])
            d["board_keys"] = board_keys(image, bid)
            ids = {e["id"] for e in d["enemies"]}
            d["bosses"] = [b for b in bosses() if ids & set(b["enemies"])]
            return d
        return web.json_response(await blocking(work))

    async def get_spell(request):
        image = image_of(request)
        d = await blocking(spell_detail, image, int(request.match_info["id"]), S(request).mod)
        if d is None:
            raise web.HTTPNotFound()
        return web.json_response(d)

    async def get_names(request):
        image = image_of(request)

        def work():
            from ..emu import names as N
            nm, base = N.load(str(image.resolve())), N.load(None)
            out = {}
            for kind in ("item", "weapon", "armor", "accessory", "materia", "magic", "summon"):
                rows = []
                for ident, names in sorted(nm.shown.get(kind, {}).items()):
                    b = base.shown.get(kind, {}).get(ident) or names    # FF7's spelling: the base disc's KERNEL text
                    ff7, mod = (b[1] if kind == "summon" and len(b) > 1 else b[0]), names[0]
                    if ff7.strip():
                        rows.append({"id": ident, "value": ff7, "label": mod if mod != ff7 else ""})
                out[kind] = rows
            return out
        return web.json_response(await blocking(work))

    async def post_toml(request):
        body = await request.json()
        spec = body.get("spec") or body
        image = image_of(request, spec)
        try:
            data = to_scenario(spec)
        except (KeyError, ValueError, TypeError) as e:
            raise web.HTTPBadRequest(text=f"setup: {e}") from None
        problems = await blocking(check_setup, data, image)
        return web.json_response({"toml": to_toml(data), "scenario": data, "problems": problems})

    async def list_scenarios(request):
        from .. import scenario as SC

        def work():
            out = []
            for n in SC.names():
                try:
                    d = tomllib.loads(SC.find(n).read_text())
                except (OSError, tomllib.TOMLDecodeError, SC.ScenarioError):
                    continue
                if any(isinstance(st, dict) and "battle" in st for st in d.get("step", [])) and not d.get("cases"):
                    out.append({"name": n, "title": d.get("title", n), "tags": d.get("tags", [])})
            return out
        return web.json_response(await blocking(work))

    async def get_scenario(request):
        from .. import scenario as SC
        name = request.match_info["name"]
        if not SAFE_NAME.match(name):
            raise web.HTTPBadRequest(text="scenario names are lower-case letters, digits and dashes")
        try:
            data = tomllib.loads(SC.find(name).read_text())
            return web.json_response(from_scenario(data, name))
        except (SC.ScenarioError, OSError) as e:
            raise web.HTTPNotFound(text=str(e)) from None
        except (ValueError, KeyError) as e:
            raise web.HTTPBadRequest(text=f"{name}: {e}") from None

    async def put_scenario(request):
        from .. import scenario as SC
        s = S(request)
        if not s.editable:
            raise web.HTTPForbidden(text="read-only: run the studio in a task worktree to save scenarios "
                                         "(uv run fs7 task start <id> --owner <you>)")
        name = request.match_info["name"]
        if not SAFE_NAME.match(name):
            raise web.HTTPBadRequest(text="scenario names are lower-case letters, digits and dashes")
        body = await request.json()
        spec = body.get("spec") or {}
        image = image_of(request, spec)
        try:
            data = to_scenario({**spec, "name": name})
        except (KeyError, ValueError, TypeError) as e:
            raise web.HTTPBadRequest(text=f"setup: {e}") from None
        problems = await blocking(check_setup, data, image)
        if problems:
            raise web.HTTPBadRequest(text="; ".join(problems))
        path = SC.SCENARIOS / f"{name}.toml"
        if path.exists() and not body.get("overwrite"):
            raise web.HTTPConflict(text=f"tests/scenarios/{name}.toml exists (overwrite it?)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_toml(data), encoding="utf-8")
        SC.load(name)
        rel = path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path
        return web.json_response({"saved": str(rel), "run": f"uv run fs7 scenario run {name}"})

    async def post_run(request):
        spec = await request.json()
        image = image_of(request, spec)
        spec["image"] = str(image)
        try:
            data = to_scenario(spec)
        except (KeyError, ValueError, TypeError) as e:
            raise web.HTTPBadRequest(text=f"setup: {e}") from None
        problems = await blocking(check_setup, data, image)
        if problems:
            raise web.HTTPBadRequest(text="; ".join(problems))
        return web.json_response(runs.start(spec))

    async def get_runs(request):
        return web.json_response(await blocking(runs.list))

    async def get_run(request):
        out = await blocking(runs.get, request.match_info["id"])
        run = out.get("run")
        if run:
            out["suggest"] = suggest_expectations(run)
        return web.json_response(out)

    async def attach(request):
        from .. import review
        from .board import who_from_headers
        rid = request.match_info["id"]
        d = await blocking(run_dir, rid)
        if d is None or not (d / "sheet.png").exists():
            raise web.HTTPNotFound(text="no sheet for that run")
        body = await request.json()
        asset = str(body.get("asset") or "")
        if asset not in {b["asset"] for b in bosses()}:
            raise web.HTTPBadRequest(text=f"not a boss asset on the board: {asset}")
        who = who_from_headers(request) or body.get("who") or ""
        run = json.loads((d / "run.json").read_text())
        note = (body.get("note") or "").strip() or \
            f"combat tester: battle {run['spec']['battle']} on {run['channel']} ({run['id']})"
        ev = await blocking(lambda: review.Store().add(asset, who, "shot", text=note, file=d / "sheet.png",
                                                       stage="ingame"))
        return web.json_response({"event": ev.id, "asset": asset})

    async def run_file(request):
        chan, rid, name = (request.match_info[k] for k in ("chan", "id", "name"))
        if not CHANNEL.match(chan) or not RUN_ID.match(rid) or not RUN_FILE.match(name):
            raise web.HTTPBadRequest()
        path = config.OUT / chan / "combat" / rid / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def play_start(request):
        spec = await request.json()
        image = image_of(request, spec)
        spec["image"] = str(image)
        try:
            data = to_scenario(spec)
        except (KeyError, ValueError, TypeError) as e:
            raise web.HTTPBadRequest(text=f"setup: {e}") from None
        problems = await blocking(check_setup, data, image)
        if problems:
            raise web.HTTPBadRequest(text="; ".join(problems))
        return web.json_response(await player.setup(spec, image))

    async def play_state(request):
        return web.json_response(player.state())

    async def play_toggles(request):
        body = await request.json()
        await player.send({"cmd": "toggles", **{k: bool(body[k]) for k in ("freeze", "immortal", "full_atb")
                                                 if k in body}})
        return web.json_response({"ok": True})

    async def play_stop(request):
        await player.stop()
        return web.json_response({"stopped": True})

    async def play_proxy(request):
        """The play worker's page, files and WebSocket, under /combat/play/."""
        if not player.running or player.http is None:
            raise web.HTTPNotFound(text="no play session: set a battle up in the Combat tab and press Play")
        tail = request.match_info["tail"]
        if ".." in tail.split("/"):
            raise web.HTTPBadRequest()
        base = f"http://127.0.0.1:{player.port}"
        if tail == "ws":
            client = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 22)
            await client.prepare(request)
            player.viewers += 1
            try:
                async with player.http.ws_connect(f"{base}/ws", max_msg_size=1 << 24) as up:
                    async def pump_up():
                        async for msg in client:
                            if msg.type == web.WSMsgType.TEXT:
                                await up.send_str(msg.data)
                            elif msg.type == web.WSMsgType.BINARY:
                                await up.send_bytes(msg.data)

                    async def pump_down():
                        async for msg in up:
                            if msg.type == web.WSMsgType.TEXT:
                                await client.send_str(msg.data)
                            elif msg.type == web.WSMsgType.BINARY:
                                await client.send_bytes(msg.data)
                    tasks = [asyncio.ensure_future(pump_up()), asyncio.ensure_future(pump_down())]
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for t in tasks:
                        t.cancel()
            except (OSError, ConnectionResetError):
                pass
            finally:
                player.viewers -= 1
                player.seen = time.monotonic()
            return client
        async with player.http.get(f"{base}/{tail}", params=request.query) as r:
            body = await r.read()
            return web.Response(body=body, status=r.status, headers={
                "Content-Type": r.headers.get("Content-Type", "application/octet-stream"),
                "Cache-Control": "no-cache"})

    r = app.router
    r.add_get("/api/combat", catalog)
    r.add_get("/api/combat/formations", get_formations)
    r.add_get(r"/api/combat/battle/{id:\d+}", get_battle)
    r.add_get(r"/api/combat/spell/{id:\d+}", get_spell)
    r.add_get("/api/combat/names", get_names)
    r.add_post("/api/combat/toml", post_toml)
    r.add_get("/api/combat/scenarios", list_scenarios)
    r.add_get("/api/combat/scenarios/{name}", get_scenario)
    r.add_put("/api/combat/scenarios/{name}", put_scenario)
    r.add_post("/api/combat/runs", post_run)
    r.add_get("/api/combat/runs", get_runs)
    r.add_get("/api/combat/runs/{id}", get_run)
    r.add_post("/api/combat/runs/{id}/attach", attach)
    r.add_get("/files/combat/{chan}/{id}/{name}", run_file)
    r.add_post("/api/combat/play", play_start)
    r.add_get("/api/combat/play", play_state)
    r.add_post("/api/combat/play/toggles", play_toggles)
    r.add_delete("/api/combat/play", play_stop)
    r.add_route("GET", "/combat/play/{tail:.*}", play_proxy)
    app[COMBAT_KEY]["proxy"] = play_proxy      # the studio's /play/ links reuse it (fs7.studio.playlink)


def play_worker(port: int, parent: int) -> None:
    """The play server on 127.0.0.1:`port` for the studio (process `parent`);
    it exits when the studio does, even one killed outright."""
    import threading

    from ..emu.libretro import block_sigchld
    from ..play.server import main as serve
    block_sigchld()                 # before any thread (fs7.emu.libretro)

    def watch():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(0)
    threading.Thread(target=watch, daemon=True, name="parent-watch").start()
    serve(host="127.0.0.1", port=port)


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="python -m fs7.studio.combat")
    p.add_argument("action", choices=["run", "play"])
    p.add_argument("spec", help="run: a combat setup (JSON, what the Combat tab sends); play: the port")
    p.add_argument("outdir", help="run: where the results go; play: the studio's process id")
    a = p.parse_args(argv)
    if a.action == "play":
        play_worker(int(a.spec), int(a.outdir))
        return 0
    spec = json.loads(Path(a.spec).read_text())

    def emit(obj):
        print(json.dumps(obj), flush=True)
    run = run_spec(spec, Path(a.outdir), emit=emit)
    run["board"] = attach_sheet(run, Path(a.outdir))
    _write_json(Path(a.outdir) / "run.json", run)
    return 0 if run["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

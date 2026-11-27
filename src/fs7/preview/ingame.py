"""`fs7 model try` / `fs7 battlemodel try`: patch one edited model into an
existing build and watch it in the headless emulator, next to the same run
on the unpatched build.

* The base is a build (out/<branch>/, else out/main/, else out/, else the
  base disc), copied once to build/try/ on the local disk; every try is an
  APFS clone of that copy with just the one model replaced (the field or
  battle file table moves it when it grows: disc.Disc.replace and its pad
  allocator, as in a full build).
* Field: New Game, warp in the ~200 idle frames before the opening movie to
  MD1_1 (or --map), walk up, right, down and left. Another party member
  walks as the field leader (fs7.emu.leader, T087): the field party is set
  before the warp, so the map's own entity for that character is the player,
  with its own animations. The default map has that character (LEAD_MAPS);
  on a --map without them, the edited BCX is written over CLOUD.BCX instead
  (a stand-in: its own skeleton and stand/walk/run, its face textures, the
  map's runtime buffer raised). A party model's buffer growth is applied to
  the try map only, not to every map.
* Battle: New Game, savemap party = the character alone (party models),
  then the battle request: battle 300 (two MPs) for party models, the first
  formation with the enemy for enemies. Idle, the enemies' attack (hurt),
  then Circle on Attack until every enemy (HP poked to 1) is dead, the
  victory. The party's HP is topped up meanwhile.
* The same script runs on the unpatched copy; the frame-by-frame difference
  finds the model on screen (field: the crop to zoom on) and proves the
  patch shows up (0 changed pixels = it didn't).

Writes out/<branch>/try/<kind>-<NAME>/: sheet.png, compare.mp4 (original |
mod), try.mp4, try.gif (field crop), report.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config, lzss
from . import sheets

FIELD_MAP = "MD1_1"
WALK = (("up", 40), ("right", 40), ("down", 40), ("left", 40))
EVERY = 2                          # capture every 2nd frame (30 per second)
PARTY_AT = 0x4F8                   # savemap: the 3 party slots (character ids, 0xFF = empty)
# field model file -> savemap character id; character byte of the BSX header = PARTY_FILES key
FIELD_IDS = {"CLOUD": 0, "BALLET": 1, "TIFA": 2, "EARITH": 3, "RED": 4, "YUFI": 5, "KETCY": 6, "VINCENT": 7, "CID": 8}
# default try map per party model: one where the build draws that character's BCX as the leader.
# Verified headless on main's build (T153, 2026-11-21): a tinted model patched in shows in every
# frame and the player entity is that character. A PC entity alone is not enough: MDS7 makes
# Tifa the player but draws its map-owned lighter Tifa, not TIFA.BCX (the build's RAM fit, docs/MODELS.md
# "Field-model RAM per map"); MKT_IA makes Susan the player but the patched EARITH.BCX never shows
# (no RAM fit there; cause not looked into). CLOUD is documentation only: try_model walks Jerry on
# FIELD_MAP without a leader switch.
LEAD_MAPS = {"CLOUD": "MD1_1", "BALLET": "MD1_1", "TIFA": "MKT_IA", "EARITH": "CHURCH", "RED": "MKT_IA",
             "YUFI": "MKT_IA", "KETCY": "MKT_IA", "VINCENT": "MKT_IA", "CID": "MKT_IA"}
LEAD_MAP_ANY = "MKT_IA"            # Wall Market's item shop has a player entity for all nine
BATTLE_IDS = {"CLOUD": 0, "BARRETT": 1, "BARRETT2": 1, "BARRETT3": 1, "BARRETT4": 1, "TIFA": 2, "EARITH": 3,
              "RED13": 4, "YUFI": 5, "KETCY": 6, "VINSENT": 7, "VINSENT2": 7, "VINSENT3": 7, "CID": 8}
PARTY_BATTLE = 300                 # two MPs, 30 HP each
ACTORS = 0x800F83E0                # battle actors, 0x68 bytes: 0-2 party, 4-9 enemies (limits.py)
ACTOR, HP, MAX_HP = 0x68, 0x2C, 0x30


# -- images ---------------------------------------------------------------------

def find_build(image: str | Path | None = None) -> tuple[Path, str]:
    """The image to patch into, and what it is."""
    if image:
        p = Path(image)
        return (p.with_suffix(".bin") if p.suffix == ".cue" else p), "given"
    from ..tasks import channel
    for p, what in ((config.OUT / channel() / "final-seinfeld-7-disc1.bin", "this branch's build"),
                    (config.OUT / "main" / "final-seinfeld-7-disc1.bin", "main's build"),
                    (config.OUT / "final-seinfeld-7-disc1.bin", "the last build in out/")):
        if p.exists():
            return p, what
    return config.base_bin(1), "the base disc (no build found: fs7 build --disc 1)"


TRY_BASES = int(os.environ.get("FS7_TRY_BASES", "2"))   # base discs kept in the shared cache (~750 MB each)
_PINS: dict[Path, int] = {}


def try_dir() -> Path:
    """This checkout's folder for try clones: local (APFS) scratch, next to
    the shared base cache so that clones of it are instant and take no space."""
    folder = config.SCRATCH / "try"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _pin(path: Path) -> None:
    """Hold a shared lock on a cached base for the rest of this process, so
    another checkout's local_copy never evicts it while it is in use."""
    import fcntl
    if path in _PINS:
        return
    fd = os.open(path, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_SH)
    _PINS[path] = fd


def unpin(path: Path) -> None:
    """Let go of a cached base this process no longer uses (a long-running
    server switching builds), so the cache can evict it."""
    fd = _PINS.pop(path, None)
    if fd is not None:
        os.close(fd)


def _in_use(path: Path) -> bool:
    import fcntl
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def evict_bases(folder: Path, keep: int = TRY_BASES) -> list[Path]:
    """Drop the least recently used base discs beyond `keep`, skipping any a
    running process has pinned. Returns what was removed."""
    gone = []
    old = sorted(folder.glob("base-*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)[keep:]
    for p in old:
        if p in _PINS or _in_use(p):
            continue
        p.unlink(missing_ok=True)
        p.with_suffix(".cue").unlink(missing_ok=True)
        gone.append(p)
    for tmp in folder.glob("base-*.tmp-*"):           # copies interrupted over an hour ago
        if time.time() - tmp.stat().st_mtime > 3600:
            tmp.unlink(missing_ok=True)
    return gone


def local_copy(src: Path) -> Path:
    """A copy of `src` on the local disk (clones of it are instant: the
    emulator reads the NAS slowly). One cache in config.LOCAL/try serves every
    checkout; it keeps the FS7_TRY_BASES (2) most recently used copies, and
    a copy stays pinned until this process exits."""
    st = src.stat()
    folder = config.LOCAL / "try"
    folder.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:8]
    dest = folder / f"base-{src.stem}-{tag}-{st.st_size}-{int(st.st_mtime)}.bin"
    if not dest.exists():
        evict_bases(folder, TRY_BASES - 1)
        tmp = dest.with_name(f"{dest.stem}.tmp-{os.getpid()}")
        try:
            shutil.copyfile(src, tmp)
            tmp.rename(dest)
        finally:
            tmp.unlink(missing_ok=True)
    if not dest.with_suffix(".cue").exists():
        config.write_cue(dest)
    os.utime(dest)                       # most recently used (mtime: atime is not kept on every volume)
    _pin(dest)
    return dest


def clone(src: Path, dest: Path) -> Path:
    if dest.exists():
        dest.unlink()
    if subprocess.run(["cp", "-c", str(src), str(dest)], capture_output=True).returncode:
        shutil.copyfile(src, dest)
    config.write_cue(dest)
    return dest


def entry_point(map_name: str, n: int = 0) -> tuple[int, tuple[int, int, int, int]]:
    """(field id, (x, y, triangle, direction)) of a map's n-th known entry (`fs7 scenes`)."""
    data = None
    cache = config.WORK / "scenes-disc1.json"
    if cache.exists():
        data = json.loads(cache.read_text())["fields"]
    else:
        from .. import scenes
        from ..disc import Disc
        d = Disc.open(config.base_bin(1))
        try:
            table = scenes.field_table(d.iso)
            ent = scenes.harvest_entries(d.iso, table)
            data = [{"id": k, "name": v["name"], "entries": [e.as_dict() for e in ent.get(k, [])]}
                    for k, v in table.items()]
        finally:
            d.close()
    for f in data:
        if f["name"].upper() == map_name.upper():
            if not f["entries"]:
                raise KeyError(f"{map_name}: no known entry point to warp to (fs7 scenes)")
            if not 0 <= n < len(f["entries"]):
                raise KeyError(f"{map_name}: entry {n} of {len(f['entries'])} (0-{len(f['entries']) - 1})")
            e = f["entries"][n]
            return f["id"], (e["x"], e["y"], e["triangle"], e["direction"])
    raise KeyError(f"no map {map_name}")


# -- patching ---------------------------------------------------------------------

def patch_field(img: Path, name: str, gltf: Path | None, map_name: str, log=print,
                stand_in: bool = True) -> list[str]:
    """`gltf` into the image (None: only the stand-in), as the build would,
    but with a party model's buffer growth on the try map only. `stand_in`:
    also write a party member's BCX over CLOUD.BCX (when they can't lead there)."""
    from ..disc import Disc
    from ..fieldmodel import Library
    from ..fieldmodel.importer import Result, import_all
    from ..fieldmodel.mod import write
    from ..fieldmodel.psx import PARTY_FILES, ModelFile
    from .sources import named_as
    notes = []
    name = name.upper()
    bsx = f"FIELD/{map_name.upper()}.BSX"
    d = Disc.open(img, writable=True)
    try:
        files: dict[str, bytes] = {}
        reports = []
        refit = None
        if gltf is not None:
            with named_as(gltf, name) as src:
                res = import_all(Library(d), [src], party_maps=[bsx])
            files, reports = dict(res.files), res.reports
            refit = res.refits.get(name)
        if stand_in and name in FIELD_IDS and name != "CLOUD":
            raw = files.get(f"FIELD/{name}.BCX") or lzss.decompress(d.read(f"FIELD/{name}.BCX"))
            cloud = ModelFile.parse(lzss.decompress(d.read("FIELD/CLOUD.BCX")))
            grow = ModelFile.parse(raw).own_buffer() - cloud.own_buffer()
            files["FIELD/CLOUD.BCX"] = raw
            mf = ModelFile.parse(files.get(bsx) or lzss.decompress(d.read(bsx)))
            character = {v: k for k, v in PARTY_FILES.items()}[name]
            for m in mf.models:
                if m.character == 1:
                    h = bytearray(m.header)
                    h[0] = character - 1           # the face textures (FIELD.TDB) of that character
                    m.header = bytes(h)
            if refit is not None:                  # new bone lengths (T145): Cloud's map animations follow
                from ..fieldmodel.proportions import refit_file
                refit_file(mf, [i for i, m in enumerate(mf.models) if m.character == 1], refit)
            mf.buffer += max(0, grow)
            files[bsx] = mf.build()
            notes.append(f"{name}.BCX also written over CLOUD.BCX as a stand-in (only Cloud walks on {map_name}); "
                         f"{map_name}'s runtime buffer {grow:+d}")
        from ..fieldmodel import faces as fieldfaces
        fieldfaces.apply(d, config.MOD, files, lambda s: notes.append(s))    # the build's face sheets (T217)
        write(d, Result(files, reports), lambda s: notes.append(s))
        d.finish()
        notes += [f"{c.path}: {c.old_size} -> {c.new_size} bytes" + (f", moved to LBA {c.moved_to}" if c.moved_to
                                                                       else "") for c in d.changes]
    finally:
        d.close()
    return notes


def patch_battle(img: Path, name: str, gltf: Path) -> list[str]:
    from .. import battlemodel as bm
    from ..disc import Disc
    d = Disc.open(img, writable=True)
    try:
        path = bm.resolve(d, name)
        data = d.read(path)
        model = bm.BattleModel.parse(lzss.decompress(data), path.rsplit("/", 1)[-1][:-4])
        new, rep = bm.import_gltf(model, gltf)
        raw = new.encode()
        limits = bm.weapon_limit_patches(d, new, rep)
        notes = [f"geometry changed: {' '.join(rep.changed) or 'nothing'}; textures: "
                 f"{', '.join(rep.textures) or 'unchanged'}"] + rep.warnings
        # tried anyway, so the damage can be seen; the build refuses it (T159)
        notes += [f"OVER BUDGET, the build refuses this model: {p}" for p in bm.budget_problems(model, raw)]
        if raw != lzss.decompress(data):
            d.replace(path, lzss.compress(raw), "try")
        for limit_path, limit_raw in limits.items():
            d.replace(limit_path, limit_raw, "try: limit weapon attachment")
        d.finish()
        notes += [f"{c.path}: {c.old_size} -> {c.new_size} bytes" + (f", moved to LBA {c.moved_to}" if c.moved_to
                                                                       else "") for c in d.changes]
    finally:
        d.close()
    return notes


def formation_for(disc, model_name: str) -> int:
    """The first battle id (scene * 4 + formation) whose enemies include
    ENEMYnnn, preferring a normal layout."""
    from .. import battle
    m = model_name.upper()
    if not (m.startswith("ENEMY") and m[5:].isdigit()):
        raise KeyError(f"{model_name} is not an enemy model (ENEMYnnn)")
    eid = int(m[5:])
    found = []
    for sc in battle.scenes(disc.read("BATTLE/SCENE.BIN"))[3:]:
        for f in range(4):
            ids = [struct.unpack_from("<H", sc.raw, 0x118 + 96 * f + 16 * k)[0] for k in range(6)]
            if eid in ids:
                layout = sc.raw[0x08 + 20 * f + 16]
                found.append((layout != 0, sum(i != 0xFFFF for i in ids), sc.index * 4 + f))
    if not found:
        raise KeyError(f"no formation uses {model_name}")
    return min(found)[2]


# -- running ------------------------------------------------------------------------

class Recorder:
    def __init__(self, m, every: int = EVERY):
        self.m = m
        self.every = every
        self.frames: list[np.ndarray] = []
        self.marks: list[tuple[str, int]] = []    # (label, index into frames)
        self.player: int | None = None            # field: the character the player entity is, after arriving

    def run(self, n: int, buttons=None) -> None:
        for _ in range(n):
            self.m.run(1, buttons)
            if self.m.frames % self.every == 0 and self.m.frame is not None:
                self.frames.append(self.m.frame.copy())

    def mark(self, label: str) -> None:
        self.marks.append((label, len(self.frames)))


def boot(m, image: Path) -> None:
    m.load(image.with_suffix(".cue"))
    m.new_game()
    m.wait_field(116, 3000)


def run_field(m, image: Path, map_name: str, leader: int | None = None) -> Recorder:
    from ..emu import ram as R
    boot(m, image)
    fid, (x, y, tri, d) = entry_point(map_name)
    if leader is not None:
        from ..emu.leader import set_leader
        set_leader(m, leader)
    if map_name.upper() != FIELD_MAP:
        # MD1STIN before the opening movie can't jump to every map (MDS7 stalls
        # with the jump pending); MD1_1 can: go through it
        hop, (hx, hy, ht, hd) = entry_point(FIELD_MAP)
        m.warp(hop, hx, hy, ht, hd, settle=10)
    m.warp(fid, x, y, tri, d, settle=0)
    t = m.frames
    while m.brightness() < 12 and m.frames - t < 300:     # the map fades in
        m.run(2)
    rec = Recorder(m)
    rec.mark("arrive")
    rec.run(20)
    from ..emu.leader import player
    p = player(m)
    rec.player = p["char"] if p else None
    for direction, n in WALK:
        rec.mark(direction)
        rec.run(n, direction)
    rec.mark("stand")
    rec.run(30)
    if m.u16(R.FIELD_ID) != fid:
        rec.marks.append((f"left the map (field {m.u16(R.FIELD_ID)})", len(rec.frames)))
    return rec


def _actors(m) -> dict[int, tuple[int, int]]:
    out = {}
    for k in (0, 1, 2, 4, 5, 6, 7, 8, 9):
        a = ACTORS + ACTOR * k
        mx = m.u32(a + MAX_HP)
        if 0 < mx < 100000:
            out[k] = (m.u32(a + HP), mx)
    return out


def run_battle(m, image: Path, battle_id: int, party: int | None, limit: int = 3600) -> Recorder:
    from ..emu import ram as R
    boot(m, image)
    if party:
        # another party member than Cloud: let the opening movie play first; from the state before it,
        # their first action ends in "Push L1+R1+Select for Reset" (T100, docs/FORMATS.md); then MD1_1
        m.run_until(lambda: m.u8(R.REQUEST) == 3, 3000, what="the opening movie")
        m.wait_field(116, 20000)
        fid, (x, y, tri, d) = entry_point(FIELD_MAP)
        m.warp(fid, x, y, tri, d)
    m.run(60)
    if party is not None:
        m.poke(R.SAVEMAP + PARTY_AT, bytes([party, 0xFF, 0xFF]))
    for addr, data in R.battle_request(battle_id):
        m.poke(addr, data)
    rec = Recorder(m)
    start = m.frames
    while (not any(k < 4 for k in _actors(m)) or m.brightness() < 12) and m.frames - start < 1500:
        m.run(2)                                    # the swirl and the load: nothing to see
    rec.mark("intro and idle")
    rec.run(150)
    hp0 = {k: v[0] for k, v in _actors(m).items() if k < 4}
    rec.mark("enemies act (hurt)")
    t = m.frames
    while m.frames - t < 900 and all(_actors(m).get(k, (h, 0))[0] >= h for k, h in hp0.items()):
        rec.run(10)
    rec.run(60)
    rec.mark("Attack")
    for k, (hp, _) in _actors(m).items():
        if k >= 4 and hp > 1:
            m.poke(ACTORS + ACTOR * k + HP, struct.pack("<I", 1))
    t = m.frames
    won = False
    while m.frames - t < limit:
        acts = _actors(m)
        for k, (hp, mx) in acts.items():
            if k < 4 and hp < mx:
                m.poke(ACTORS + ACTOR * k + HP, struct.pack("<I", mx))
        if acts and all(hp == 0 for k, (hp, _) in acts.items() if k >= 4):
            won = True
            break
        rec.run(4, "circle")
        rec.run(26)
    rec.mark("victory" if won else f"no victory in {limit} frames")
    rec.run(240 if won else 60)
    return rec


# -- pictures ---------------------------------------------------------------------------

def diff_boxes(after: list[np.ndarray], before: list[np.ndarray] | None, size=(120, 90),
               slack: int = 3) -> tuple[list, int]:
    """A crop box per frame centred on what changed between the runs (the
    model), and how many frames differed. Each frame is compared with the
    closest of the original run's frames within `slack` captures, so a
    load that took a frame longer does not count as a change."""
    if not before:
        return [None] * len(after), 0
    boxes = []
    centre = None
    changed = 0
    h, w = after[0].shape[:2]
    for k, a in enumerate(after):
        near = [before[j] for j in range(max(0, k - slack), min(len(before), k + slack + 1))
                if before[j].shape == a.shape]
        if not near:
            boxes.append(None)
            continue
        diffs = [np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) for b in near]
        d = min(diffs, key=lambda x: int((x > 24).sum())) > 24
        ys, xs = np.nonzero(d)
        if len(xs) > 3:
            changed += 1
            c = (float(np.median(xs)), float(np.median(ys)))
            centre = c if centre is None else (0.6 * centre[0] + 0.4 * c[0], 0.6 * centre[1] + 0.4 * c[1])
        if centre is None:
            boxes.append(None)
            continue
        x0 = int(min(max(0, centre[0] - size[0] / 2), w - size[0]))
        y0 = int(min(max(0, centre[1] - size[1] / 2), h - size[1]))
        boxes.append((x0, y0, x0 + size[0], y0 + size[1]))
    # frames before the first change take the first box
    first = next((b for b in boxes if b is not None), None)
    return [b or first for b in boxes], changed


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a).convert("RGB")


def contact(rec: Recorder, before: Recorder | None, boxes, zoom: int, per_row: int = 6) -> Image.Image:
    rows = []
    marks = rec.marks + [("end", len(rec.frames))]
    for (label, s), (_, e) in zip(marks, marks[1:]):
        if e <= s:
            continue
        pick = np.unique(np.linspace(s, e - 1, min(per_row, e - s)).round().astype(int))
        for which, r in (("mod", rec), ("original", before)):
            if r is None:
                continue
            ims = []
            for k in pick:
                fr = r.frames[min(k, len(r.frames) - 1)]
                im = _img(fr)
                if boxes[k] is not None:
                    im = im.crop(boxes[k])
                ims.append(sheets.scaled(im, zoom))
            rows.append(sheets.label(sheets.grid(ims, per_row), f"{label} ({which})", 12))
    return sheets.stack(*rows, pad=3)


def try_model(kind: str, name: str, gltf: Path | None, image=None, map_name: str | None = None,
              battle: int | None = None, out: Path | None = None, compare: bool = True, log=print,
              machine=None) -> dict:
    """Patch, run (mod, then original), write the sheet and clips; returns
    the report. Pass `machine` to reuse a Machine (one core per process)."""
    from ..emu.boot import Machine
    t0 = time.time()
    timings = {}
    name = name.upper()
    src, what = find_build(image)
    log(f"base: {src} ({what})")
    base = local_copy(src)
    timings["copy base"] = time.time() - t0
    if out is None:
        from ..tasks import channel
        out = config.OUT / channel() / "try" / f"{kind}-{name}"
    out.mkdir(parents=True, exist_ok=True)
    folder = try_dir()
    t = time.time()
    after = clone(base, folder / f"try-{kind}-{name}.bin")
    before_img = base
    notes: list[str] = []
    party = None
    leader = None
    if kind == "field":
        char = FIELD_IDS.get(name)
        if not map_name and char:
            map_name = LEAD_MAPS.get(name, LEAD_MAP_ANY)
        map_name = (map_name or (name.split("-")[0] if "-" in name else FIELD_MAP)).upper()
        if char:
            from ..emu.leader import map_leaders
            if char in map_leaders(map_name):
                leader = char
        notes = patch_field(after, name, gltf, map_name, log, stand_in=bool(char) and leader is None)
        if leader is not None:
            notes.append(f"{name} walks {map_name} as the field leader (fs7.emu.leader; no stand-in)")
        if compare and char and leader is None:
            before_img = clone(base, folder / f"try-{kind}-{name}-original.bin")
            patch_field(before_img, name, None, map_name)
    else:
        from .. import battlemodel as bm
        from ..disc import Disc
        d = Disc.open(base)
        try:
            model_name = bm.resolve(d, name).rsplit("/", 1)[-1][:-4]
            if battle is None:
                battle = PARTY_BATTLE if model_name in BATTLE_IDS else formation_for(d, model_name)
        finally:
            d.close()
        party = BATTLE_IDS.get(model_name)
        if gltf is not None:
            notes = patch_battle(after, name, gltf)
    timings["patch"] = time.time() - t
    for n in notes:
        log(f"  {n}")
    report = {"kind": kind, "name": name, "gltf": str(gltf) if gltf else None, "base": str(src), "notes": notes}
    m = machine or Machine(after.with_suffix(".cue"))
    try:
        runs = {}
        for label, img in (("mod", after), ("original", before_img if compare else None)):
            if img is None:
                continue
            t = time.time()
            if kind == "field":
                runs[label] = run_field(m, img, map_name, leader)
            else:
                runs[label] = run_battle(m, img, battle, party)
            timings[f"emulate {label}"] = time.time() - t
    finally:
        if machine is None:
            m.close()
    t = time.time()
    rec, orig = runs["mod"], runs.get("original")
    if kind == "field":
        boxes, changed = diff_boxes(rec.frames, orig.frames if orig else None)
        zoom = 3
    else:
        boxes, changed = diff_boxes(rec.frames, orig.frames if orig else None, (160, 120))
        zoom = 2
    if not changed:
        boxes = [None] * len(rec.frames)
        zoom = 1
    contact(rec, orig, boxes, zoom).save(out / "sheet.png")
    frames = [sheets.scaled(_img(f), 2) for f in rec.frames]
    sheets.write_mp4(frames, out / "try.mp4", 60 / EVERY)
    if orig is not None:
        n = min(len(rec.frames), len(orig.frames))
        pair = [sheets.scaled(sheets.beside(sheets.label(_img(orig.frames[k]), "original"),
                                            sheets.label(_img(rec.frames[k]), "mod")), 2) for k in range(n)]
        sheets.write_mp4(pair, out / "compare.mp4", 60 / EVERY)
    if kind == "field" and boxes and boxes[0] is not None:
        crops = [sheets.scaled(_img(f).crop(b), 3) for f, b in zip(rec.frames, boxes)]
        sheets.write_gif(crops, out / "try.gif", 60 / EVERY)
    timings["pictures"] = time.time() - t
    timings["total"] = time.time() - t0
    if kind == "field":
        report["player"] = rec.player
        if leader is not None and rec.player != leader:
            report["warning"] = (f"the player on {map_name} is character {rec.player}, not {leader}: the map's "
                                 f"PC entity for it did not take the lead (pick another map: LEAD_MAPS)")
    report.update({"map": map_name, "battle": battle, "party": party, "leader": leader, "frames": len(rec.frames),
                   "marks": rec.marks, "frames_that_differ": changed if orig is not None else None,
                   "timings": {k: round(v, 1) for k, v in timings.items()}})
    if orig is not None and gltf is not None and changed < max(3, len(rec.frames) // 20):
        report["warning"] = (f"the edit shows in only {changed} of {len(rec.frames)} frames: the model is "
                             f"probably not on screen here (an NPC placed by the story? try --map)"
                             if changed else "the mod run looks exactly like the original: the edit did not "
                             "reach the screen")
    report["folder"] = str(out)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for k in (folder / f"try-{kind}-{name}.bin", folder / f"try-{kind}-{name}-original.bin"):
        for p in (k, k.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    return report


# -- summon creatures (`fs7 summons try`, T088) ---------------------------------------------

SUMMON_FRAMES = 1500               # after the confirm: 25 s, the whole effect of most summons
SUMMON_SEGMENT = 4                 # seconds per contact-sheet row


SUMMON_EVERY = 4                   # captures: every 4th frame (battle models move every 4 vsyncs)


def run_cast(m, image: Path, s, frames: int, state: bytes | None = None) -> tuple[Recorder, bytes]:
    """Cast summon `s` in battle 324 (summons.begin_cast) on `image`, recording
    every 4th frame from the confirm on. The first run boots New Game and returns
    the field state; later runs load `image` and that state (the battle and its
    MAGIC/ files are read from the new image), which saves a boot."""
    from .. import summons
    if state is None:
        boot(m, image)
        m.run(60)
        state = m.save_state()
    else:
        m.load(image.with_suffix(".cue"))
        m.load_state(state)
    summons.begin_cast(m, s)
    rec = Recorder(m, SUMMON_EVERY)
    hp0 = m.u16(summons.ENEMY_HP)
    per = 60 * SUMMON_SEGMENT
    for k in range(0, frames, per):
        rec.mark(f"cast +{k // 60} s")
        rec.run(min(per, frames - k))
    rec.hp = (hp0, m.u16(summons.ENEMY_HP))
    return rec, state


def try_summon(name: str, gltf: Path | None, file: str | None = None, image=None, out: Path | None = None,
               compare: bool = True, frames: int = SUMMON_FRAMES, log=print, machine=None) -> dict:
    """`fs7 summons try`: the creature glTF patched into a clone of the newest
    build (only its MAGIC/ file changes), cast headless in battle 324 next to
    the unpatched build with the same inputs. Writes sheet.png (mod rows above
    FF7's), compare.mp4, try.mp4 and report.json to out/<branch>/try/summon-<KEY>/,
    and the sheet as out/<branch>/shots/summons-try/<key>-sheet.png (the board's
    in-game stage for that summon)."""
    from .. import summons
    from ..emu.boot import Machine
    t0 = time.time()
    timings = {}
    s = summons.find(int(name) if str(name).isdigit() else name)
    files = [f for f in s.files if f in summons.MODEL_AT]
    if not files:
        raise KeyError(f"{s.ff7} has no creature model")
    f = (file or files[0]).upper()
    if "." not in f:
        f = next((x for x in files if x.split(".")[0] == f), f)
    if f not in files:
        raise KeyError(f"{s.ff7}'s creature files are {', '.join(files)}")
    src, what = find_build(image)
    log(f"base: {src} ({what})")
    base = local_copy(src)
    timings["copy base"] = time.time() - t0
    from ..tasks import channel
    out = out or config.OUT / channel() / "try" / f"summon-{s.key.upper()}"
    out.mkdir(parents=True, exist_ok=True)
    folder = try_dir()
    t = time.time()
    after = clone(base, folder / f"try-summon-{s.key}.bin")
    patch = summons.patch_creature(after, f, Path(gltf)) if gltf is not None else {}
    timings["patch"] = time.time() - t
    report = {"kind": "summon", "name": s.key, "summon": s.ff7, "cameo": s.cameo, "file": f,
              "gltf": str(gltf) if gltf else None, "base": str(src), "patch": patch, "battle": summons.BATTLE}
    m = machine or Machine(after.with_suffix(".cue"))
    runs = {}
    state = None
    try:
        for label, img in (("mod", after), ("original", base if compare else None)):
            if img is None:
                continue
            t = time.time()
            runs[label], state = run_cast(m, img, s, frames, state)
            timings[f"emulate {label}"] = time.time() - t
    finally:
        if machine is None:
            m.close()
    t = time.time()
    rec, orig = runs["mod"], runs.get("original")
    _, changed = diff_boxes(rec.frames, orig.frames if orig else None)
    rows = []
    marks = rec.marks + [("end", len(rec.frames))]
    for (label, a), (_, b) in zip(marks, marks[1:]):
        if b <= a:
            continue
        pick = np.unique(np.linspace(a, b - 1, min(6, b - a)).round().astype(int))
        for which, r in (("mod", rec), ("FF7", orig)):
            if r is None:
                continue
            ims = [_img(r.frames[min(k, len(r.frames) - 1)]).resize((160, 120), Image.BILINEAR) for k in pick]
            rows.append(sheets.label(sheets.grid(ims, 6), f"{label} ({which})", 11))
    title = f"{s.cameo} ({s.ff7}), {f}: cast in battle {summons.BATTLE}, mod above FF7"
    sheet = sheets.label(sheets.stack(*rows, pad=3), title, 13)
    sheet.save(out / "sheet.png")
    shots = config.OUT / channel() / "shots" / "summons-try"
    shots.mkdir(parents=True, exist_ok=True)
    sheet.save(shots / f"{s.key}-sheet.png")
    sheets.write_mp4([_img(fr) for fr in rec.frames], out / "try.mp4", 60 / SUMMON_EVERY)
    if orig is not None:
        n = min(len(rec.frames), len(orig.frames))
        sheets.write_mp4([sheets.beside(sheets.label(_img(orig.frames[k]), "FF7"),
                                        sheets.label(_img(rec.frames[k]), "mod"))
                          for k in range(n)], out / "compare.mp4", 60 / SUMMON_EVERY)
    timings["pictures"] = time.time() - t
    timings["total"] = time.time() - t0
    report.update({"frames": len(rec.frames), "marks": rec.marks, "frames_that_differ": changed if orig else None,
                   "enemy_hp": {"mod": list(rec.hp), **({"original": list(orig.hp)} if orig else {})},
                   "timings": {k: round(v, 1) for k, v in timings.items()}, "folder": str(out)})
    if orig is not None and gltf is not None and changed < max(3, len(rec.frames) // 60):
        report["warning"] = (f"the creature shows in only {changed} of {len(rec.frames)} frames"
                             if changed else "the mod run looks exactly like the original: the creature did not "
                             "reach the screen")
    if rec.hp[1] >= rec.hp[0]:
        report.setdefault("warning", "the Guard Scorpion took no damage: the cast may not have happened")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for p in (after, after.with_suffix(".cue")):
        p.unlink(missing_ok=True)
    return report

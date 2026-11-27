"""`fs7 frog record`: the Frog condition (Potato) in a battle, FF7's next to the mod's (T248; hurt and KO: T286).

Headless, on this machine: New Game, the first field, a party of two (Cloud and Tifa: the
mod's Jerry and Elaine) with the Transform materia, battle 300 (two MPs, held). The same script runs on FF7's disc and on the newest
build with this checkout's mod/models/frog/ model put in (partyfrog.patch_image):

    the Bit      party slot 0 casts Toad on slot 1: the transformation
    idle         slot 1 stands there (FF7: the frog's idle; the mod: the potato rocking)
    attack       slot 1 attacks an enemy (the hop there, the hit, the hop back)
    the cure     slot 0 uses Maiden's Kiss on slot 1: back to themselves
    hurt         (Toad again, not recorded) slot 0 hits slot 1
    KO           slot 1 at 1 HP, slot 0 hits it again: down

Written to out/<branch>/potato/ (game footage: it stays on the NAS):

    compare.mp4  FF7 | the mod, the parts in a row, the mod's sound
    ff7.mp4, mod.mp4
    card.png     three stills of each part side by side and the idle close up (at most 1600 px:
                 the review card; a copy goes to out/<branch>/shots/potato/ for the board)
    sheet.png    a frame every quarter second, FF7's row above the mod's
    report.json  the build, what was put in, both sides' conditions before and after, timings
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, partyfrog

EVERY = 2                       # frames kept: every 2nd (30 a second)
FPS = 60 / EVERY
BATTLE = 300                    # two MPs
VICTIM = "tifa"                 # party slot 1, who gets the condition (the mod's Elaine: anyone becomes the same potato)
PARTS = (("bit", "the Bit lands"), ("idle", "idle"), ("attack", "the attack"), ("cure", "the cure"), ("hurt", "hurt"),
         ("ko", "KO"))
STILLS = {"bit": (.55, .8, .99), "idle": (.1, .5, .9), "attack": (.3, .5, .72), "cure": (.45, .75, .99),
          "hurt": (.35, .55, .75), "ko": (.4, .7, .99)}
FILES = ("compare.mp4", "mod.mp4", "ff7.mp4", "card.png", "sheet.png", "report.json")
SIZE = (240, 320, 3)


def folder(branch: str | None = None) -> Path:
    from .tasks import channel
    return config.OUT / (branch or channel()) / "potato"


class Take:
    """One run: the frames of each part (every EVERY-th), the sound of each, where slot 1 is on screen
    before the attack, and what the battle said."""

    def __init__(self):
        self.frames: dict[str, list[np.ndarray]] = {}
        self.pcm: dict[str, np.ndarray] = {}
        self.rate = 44100
        self.point: tuple[int, int] | None = None
        self.facts: dict = {}


def _same(frame: np.ndarray) -> np.ndarray:
    if frame.shape == SIZE:
        return frame.copy()
    return np.asarray(Image.fromarray(frame).convert("RGB").resize((SIZE[1], SIZE[0]), Image.NEAREST))


def run(m, image: Path, log=print) -> Take:
    """The script on `image` (a .bin with its .cue beside it)."""
    from . import scenario
    from .emu import savemap
    import struct
    from .emu.battle import A_HP, Battle, actor_addr
    from .emu.names import load as names
    nm = names(str(image))
    del m.hooks[:]                                 # a battle before this one left its watchers
    take = Take()
    take.rate = m.sample_rate
    scenario.reach_start(m, image, {"from": "opening", "warp": "MD1_1"}, log=lambda *a, **k: None)
    setup = {"party": ["cloud", VICTIM], "items": {"Maiden's Kiss": 5, "Potion": 5},
             "cloud": {"hp": 999, "mp": 999, "materia": ["Transform:master"]}, VICTIM: {"hp": 999, "mp": 999}}
    savemap.apply(m, savemap.Setup.parse(setup, nm))
    b = Battle(m).start(BATTLE)
    b.freeze_enemies()
    m.run(90)
    kept: list[np.ndarray] = []

    def grab(mm):
        if mm.frames % EVERY == 0 and mm.frame is not None:
            kept.append(_same(mm.frame))

    def part(key: str, fn) -> None:
        kept.clear()
        m.record()
        m.hooks.append(grab)
        try:
            fn()
        finally:
            m.hooks.remove(grab)
        take.frames[key] = list(kept)
        take.pcm[key] = m.recorded()
        log(f"  {key}: {len(kept)} frames")

    toad, kiss = nm.id("magic", "Toad"), nm.id("item", "Maiden's Kiss")
    take.facts["names"] = {"bit": nm.shown["magic"][toad][0], "cure": nm.shown["item"][kiss][0]}
    b.magic(toad, target=1, who=0, hold=True)

    def cast():
        b.confirm(target=1)
        m.run(40)
    part("bit", cast)
    take.facts["after the Bit"] = b.actor(1).conditions
    part("idle", lambda: m.run(210))
    b.attack(target=4, who=1, hold=True)
    take.point = b.target_point(1)
    hp = b.actor(4).hp

    def attack():
        b.confirm(target=4)
        m.run(30)
    part("attack", attack)
    take.facts["attack damage"] = hp - b.actor(4).hp
    b.item(kiss, target=1, who=0, hold=True)

    def cure():
        b.confirm(target=1)
        m.run(80)
    part("cure", cure)
    take.facts["after the cure"] = b.actor(1).conditions
    # hurt and KO (T286): the condition again, then slot 0 hits slot 1, and once more at 1 HP
    # Toad can miss. Record the hit and KO only after the second transformation lands.
    for _ in range(5):
        b.magic(toad, target=1, who=0)
        m.run(30)
        if "frog" in b.actor(1).conditions:
            break
    else:
        raise partyfrog.FrogError("the fighter never transformed again for the Potato hit and KO")
    take.facts["before the hit"] = b.actor(1).conditions
    b.attack(target=1, who=0, hold=True)

    def hurt():
        b.confirm(target=1)
        m.run(20)
    part("hurt", hurt)
    take.facts["after the hit"] = b.actor(1).conditions
    m.poke(actor_addr(1) + A_HP, struct.pack("<I", 1))
    b.attack(target=1, who=0, hold=True)

    def ko():
        b.confirm(target=1)
        m.run(90)
    part("ko", ko)
    take.facts["after the KO"] = b.actor(1).conditions
    take.facts["KO hp"] = b.actor(1).hp
    return take


# -- pictures -----------------------------------------------------------------------------------------

def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a).convert("RGB")


def _pick(frames: list, t: float) -> np.ndarray:
    return frames[min(len(frames) - 1, int(round(t * (len(frames) - 1))))]


def _crop(point: tuple[int, int] | None, size=(96, 72)) -> tuple[int, int, int, int]:
    """A box round the fighter the target cursor points at (the cursor's point is over its head)."""
    x, y = point if point else (160, 120)
    w, h = size
    x0 = int(np.clip(x - w // 2, 0, SIZE[1] - w))
    y0 = int(np.clip(y - 14, 0, 174 - h))                    # the party's windows cover the rows below
    return x0, y0, x0 + w, y0 + h


def card(mod: Take, ff7: Take | None, title: str) -> Image.Image:
    """The review card: per part three stills, FF7's beside the mod's; the idle close up below. At most 1600 px."""
    from .preview import sheets
    w, h = 256, 192
    rows = []
    for key, label in PARTS:
        tiles = []
        for side in (ff7, mod):
            if side is None:
                continue
            tiles += [_img(_pick(side.frames[key], t)).resize((w, h), Image.BILINEAR) for t in STILLS[key]]
        rows.append(sheets.label(sheets.grid(tiles, len(tiles)), f"{label}: " + ("FF7 | the mod" if ff7 else "the mod"), 12))
    close = []
    for side in (ff7, mod):
        if side is None:
            continue
        box = _crop(side.point)
        n = len(side.frames["idle"])
        close += [_img(side.frames["idle"][i]).crop(box).resize((192, 144), Image.NEAREST) for i in (n // 2, n // 2 + 1, n // 2 + 2, n // 2 + 3)]
    rows.append(sheets.label(sheets.grid(close, len(close)), "idle, four frames in a row, twice the size: "
                             + ("FF7 | the mod" if ff7 else "the mod"), 12))
    out = sheets.label(sheets.stack(*rows, pad=4), title, 13)
    if max(out.size) > 1600:
        k = 1600 / max(out.size)
        out = out.resize((int(out.width * k), int(out.height * k)), Image.LANCZOS)
    return out


def sheet(mod: Take, ff7: Take | None, title: str) -> Image.Image:
    from .preview import sheets
    rows = []
    step = int(FPS // 4)
    for key, label in PARTS:
        for side, who in ((ff7, "FF7"), (mod, "the mod")):
            if side is None:
                continue
            idx = list(range(0, len(side.frames[key]), step))[:40]
            tiles = [_img(side.frames[key][i]).resize((160, 120), Image.BILINEAR) for i in idx]
            rows.append(sheets.label(sheets.grid(tiles, 10, [f"{i / FPS:.2f} s" for i in idx]), f"{label}: {who}", 12))
    return sheets.label(sheets.stack(*rows, pad=3), title, 13)


def _timeline(mod: Take, ff7: Take | None) -> tuple[list[np.ndarray], list[np.ndarray] | None, np.ndarray]:
    """The parts in a row, each as long as the longer side's (the shorter one holds its last frame), and the
    mod's sound cut or padded to match."""
    a, b, pcm = [], [], []
    per = mod.rate / FPS
    for key, _ in PARTS:
        fa = mod.frames[key]
        fb = ff7.frames[key] if ff7 else fa
        n = max(len(fa), len(fb))
        a += fa + [fa[-1]] * (n - len(fa))
        b += fb + [fb[-1]] * (n - len(fb))
        want = int(round(n * per))
        s = np.asarray(mod.pcm[key]).reshape(-1, 2)[:want]
        pcm.append(np.vstack([s, np.zeros((want - len(s), 2), s.dtype)]) if len(s) < want else s)
    return a, (b if ff7 else None), np.vstack(pcm)


def write(out: Path, mod: Take, ff7: Take | None, title: str) -> dict:
    from . import cameos
    from .preview import sheets
    out.mkdir(parents=True, exist_ok=True)
    for n in FILES:
        (out / n).unlink(missing_ok=True)
    a, b, pcm = _timeline(mod, ff7)
    sound = cameos.Take([], pcm, mod.rate, (0, 0))
    with tempfile.TemporaryDirectory(prefix="fs7-frog-") as td:
        tmp = Path(td)
        if sheets.write_mp4([_img(f) for f in a], out / "mod.mp4", FPS):
            cameos._mux(out / "mod.mp4", sound, tmp)
        if b is not None:
            sheets.write_mp4([_img(f) for f in b], out / "ff7.mp4", FPS)
            both = [_img(np.hstack([x, y])) for x, y in zip(b, a)]
            if sheets.write_mp4(both, out / "compare.mp4", FPS):
                cameos._mux(out / "compare.mp4", sound, tmp)
    card(mod, ff7, title).save(out / "card.png")
    sheet(mod, ff7, title).save(out / "sheet.png")
    differ = None
    if ff7 is not None:
        n = min(len(mod.frames["idle"]), len(ff7.frames["idle"]))
        box = _crop(mod.point)
        differ = int(sum(bool(np.any(mod.frames["idle"][i][box[1]:box[3], box[0]:box[2]]
                                     != ff7.frames["idle"][i][box[1]:box[3], box[0]:box[2]])) for i in range(n)))
    return {"seconds": round(len(a) / FPS, 1), "parts": {k: len(mod.frames[k]) for k, _ in PARTS},
            "idle_frames_that_differ": differ}


def record(gltf: Path | None = None, image=None, out: Path | None = None, compare: bool = True,
           mod: Path | None = None, log=print) -> dict:
    """Record the condition (module docstring). Returns the report (also report.json in the folder)."""
    from .emu.boot import Machine
    from .preview import ingame
    from .tasks import channel, git
    t0 = time.time()
    mod = mod or config.MOD
    if gltf is None:
        gltf, bad = partyfrog.mod_gltf(mod)
        if gltf is None:
            raise partyfrog.FrogError("; ".join(bad) or "no mod/models/frog/ model to record (or pass --gltf)")
    src, what = ingame.find_build(image)
    log(f"Potato (FF7's Frog): the mod on {src} ({what})")
    board = out is None
    out = out or folder()
    after = ingame.clone(ingame.local_copy(src), ingame.try_dir() / "potato.bin")
    try:
        patched = partyfrog.patch_image(after, Path(gltf))
        ff7 = None
        with Machine(after) as m:                  # one machine a process: FF7's disc boots on the same core
            take = run(m, after, log)
            if compare:
                log("FF7:")
                ff7 = run(m, ingame.local_copy(config.base_bin(1)), log)
    finally:
        for p in (after, after.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    built = None
    manifest = Path(src).with_suffix(".json")
    if manifest.exists():
        try:
            j = json.loads(manifest.read_text())
            built = {"commit": j.get("commit"), "built": j.get("built")}
        except ValueError:
            pass
    title = f"Potato (FF7's Frog) in battle {BATTLE}: FF7 and the mod ({channel()})"
    report = {"branch": channel(), "commit": git("rev-parse", "--short", "HEAD", check=False),
              "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "build": {"image": str(src), "what": what, **(built or {})},
              "model": str(gltf), "patched": patched, "mod": take.facts, **({"ff7": ff7.facts} if ff7 else {})}
    report |= write(out, take, ff7, title)
    warnings = []
    if "frog" not in take.facts.get("after the Bit", []):
        warnings.append("the mod's party member did not get the condition")
    if "frog" in take.facts.get("after the cure", []):
        warnings.append("the mod's party member still has the condition after the cure")
    if ff7 is not None and not report["idle_frames_that_differ"]:
        warnings.append("the mod's idle looks like FF7's in every frame: the model did not change on screen")
    report |= {"warnings": warnings, "seconds_taken": round(time.time() - t0, 1), "folder": str(out),
               "files": [n for n in FILES if (out / n).exists() or n == "report.json"]}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    if board:
        shots = config.OUT / channel() / "shots" / "potato"
        shots.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "card.png", shots / "potato-sheet.png")
    for junk in out.glob("._*"):
        junk.unlink()
    return report


def cli(args) -> None:
    import sys
    try:
        rep = record(Path(args.gltf) if args.gltf else None, args.image, Path(args.out) if args.out else None,
                     compare=not args.no_compare)
    except (partyfrog.FrogError, KeyError, ValueError) as e:
        sys.exit(f"fs7 frog record: {e.args[0] if isinstance(e, KeyError) else e}")
    for w in rep["warnings"]:
        print(f"warning: {w}")
    print(json.dumps({k: rep[k] for k in ("folder", "files", "mod", "seconds_taken") if k in rep}, indent=1))

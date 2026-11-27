"""`fs7 summons record`: a Cameo cast in the headless emulator, recorded whole (T241).

    uv run fs7 summons record shiva ifrit ramuh
    uv run fs7 summons record shiva --gltf out/task-T242/wip/SIVA.glb

For each named Cameo, two casts in battle 324 (Cloud alone against the Guard
Scorpion, `summons.begin_cast`), every 2nd frame kept with the sound:

* **FF7**: the base disc, untouched.
* **the mod**: a clone of the newest build (this branch's, else main's) with
  *this checkout's* version of that one Cameo put in: its MAGIC/ files made
  again from FF7's bytes by mod/summons/<cameo>.toml (the creature glTF, or
  `--gltf`; effect recolours and colour constants), its attack record
  ([stats], [effect]) and its own KERNEL text (name, help, materia, banner).
  So a build that is days older than mod/ still shows the Cameo as it is in
  the checkout; everything else on screen is the build's.

Each take runs 12 s past its length, and the two are lined up on the screen's
brightness (the effect dims and flashes the arena at the same moments whatever
the creature is): the one whose cast began later (its enemy acted first) loses
its head, so both start where the earlier cast starts. `--battle N` casts in
another formation than 324 (300, two MPs: Odin's sword, which the Death-immune
Guard Scorpion never gets). Odin is recorded in 300 unless a battle is named
(BATTLES): `--battle 324` is his Gunge Lance. Written to out/<branch>/cameos/<key>/:

    compare.mp4   FF7 | the mod, the mod's sound
    mod.mp4       the mod alone, 2x
    ff7.mp4       FF7 alone, 2x
    sheet.png     a frame every second, FF7's row above the mod's
    pairs.png     three moments, FF7 | mod, 2x: the Cameo's own (MOMENTS: the reveal, the
                  close-up, the strike), `--moments 8,11.5,16`, or where the two differ most
    report.json   what was recorded, from which build and files, the damage, timings

The studio's Cameos tab (fs7.studio.cameos) lists these for every branch and
records again on request. Recordings are game footage: out/ only, never git.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, summons, textfile, textures
from .preview import sheets

FRAMES = 1800                 # after the confirm: 30 s, the whole of every summon but Bahamut ZERO and the Knights
LONG = {"bahamut-zero": 4200, "knights": 5700, "neo-bahamut": 2400, "bahamut": 2100, "typhon": 2400,
        "hades": 2100, "alexander": 2100, "kujata": 2100, "odin": 2100, "phoenix": 2100}
SLACK = 720                   # frames recorded past the take: the casts are lined up within these 12 s
EVERY = 2                     # frames kept: every 2nd (30 a second)
FPS = 60 / EVERY
SIZE = (240, 320, 3)          # a take's frames: the battle's 320 x 240
VIEW = 176                    # rows of the 240 that are the arena (the party's windows are below)
# seconds after the confirm worth a side-by-side still: the reveal, the close-up, the strike
MOMENTS: dict[str, tuple[float, ...]] = {
    "choco-mog": (6.4, 7.2, 12.0),       # Rusty: the can, his tail and the green cloud in FF7's close-up; the gallop; the can dazed, his face to the lens
    "alexander": (10.3, 15.6, 17.4),     # Mr. Stein: his back and the arms in FF7's first close shot, behind the enemy, the thumb
    "bahamut-zero": (27.6, 35.2, 40.6),  # Estelle ZERO: round the planet on the telephone, whole in the aura, shouting down the line
    "neo-bahamut": (26.3, 34.3, 35.5),   # Neo Estelle: beside the enemy on its rock with the spoon, the breath in curlers, the flare in her mouth
    "bahamut": (15.6, 19.0, 21.9),       # Estelle: fists on her hips in the sky, the finger from behind, the flare in her mouth
    "phoenix": (15.3, 16.2, 16.8),       # Junior Mint: the patient up through the fire, the mint beside his face, the gown from behind
    "kujata": (20.8, 23.0, 25.5),        # Sacamano: the boxes out of the light, the hold from behind, from the front: no face
    "hades": (26.4, 29.4, 31.8),         # Merv Griffin: the host in FF7's reveal close-up, stirring the mug, arms wide
    "ifrit": (7.0, 13.2, 14.6),          # Soup Nazi: up through the fire in his pot, the fire at his mouth, the arm out
    "knights": (53.43, 70.83, 74.67),     # Bear takes a drink, the sunglasses, the last shot
    "leviathan": (10.2, 11.2, 14.1),     # The Whale: the ball in the blowhole at his feet, the whale beside the enemy, the ball held up
    "odin": (12.8, 14.6, 20.5),          # Bookman (the sword, battle 300): on the cliff with the stamp up, the cart rears, the stamp comes down
    "ramuh": (14.0, 15.6, 16.6),         # The Wiz: on the rock, the remote up, the point under the lightning
    "shiva": (9.9, 11.0, 13.5),          # Face Painter: the yell into the close camera, fists up, number one
    "titan": (6.65, 10.75, 11.4),        # Frank: out of the mound with the pole, the yell, his hands under the floor
    "typhon": (19.0, 23.4, 26.5),        # Bad Lighting: the kiss blown (FF7's fire), the good side close, the bad side under the lights
}
# the formation a Cameo is recorded in when none is named: Odin's own attack kills outright, which the Guard Scorpion
# (324) is immune to, so there he only ever throws the Gunge Lance; two MPs (300) get the sword
BATTLES: dict[str, int] = {"odin": 300}
FILES = ("compare.mp4", "mod.mp4", "ff7.mp4", "sheet.png", "pairs.png", "report.json")
# the Cameo's own strings: KERNEL text section -> index for summon n
TEXT = {10: lambda n: 56 + n, 15: lambda n: 74 + n, 18: lambda n: 56 + n, 23: lambda n: 74 + n, 26: lambda n: n}


def folder(key: str, branch: str | None = None) -> Path:
    from .tasks import channel
    return config.OUT / (branch or channel()) / "cameos" / key


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cameo_text(mod: Path, s: summons.Summon) -> dict[int, tuple[int, str]]:
    """section -> (index, text): what mod/text/kernel gives this Cameo (name, help, materia, banner)."""
    out = {}
    for path in sorted((mod / "text" / "kernel").glob("[0-9][0-9]-*.txt")):
        sec = int(path.name[:2])
        if sec in TEXT:
            line = textfile.load(path).get(TEXT[sec](s.index))
            if line is not None:
                out[sec] = (TEXT[sec](s.index), line)
    return out


def sources(mod: Path, s: summons.Summon, gltf: dict[str, Path] | None = None) -> dict:
    """What this checkout makes the Cameo from: the files that, when they change, make a recording stale."""
    patches, problems = summons.load(mod)
    if problems:
        raise ValueError("mod/summons: " + "; ".join(problems))
    mine = [p for p in patches if p.summon.key == s.key]
    files = {}
    for p in mine:
        files[str(p.path.relative_to(mod.parent))] = sha(p.path)
        if p.rock_mesh:
            files[str(p.rock_mesh.relative_to(mod.parent))] = sha(p.rock_mesh)
        for f, g in sorted(p.gltf.items()):
            if not (gltf and f in gltf):
                files[str(Path(g).resolve().relative_to(mod.parent.resolve()))] = sha(g)
    for f, g in sorted((gltf or {}).items()):
        files[str(g)] = sha(g)
    return {"files": files, "text": {str(k): v[1] for k, v in cameo_text(mod, s).items()}}


def patch_cameo(img: Path, s: summons.Summon, mod: Path, gltf: dict[str, Path] | None = None, log=print) -> dict:
    """This checkout's Cameo `s` into the disc image `img` (in place): its MAGIC/ files made
    from the base disc's by mod/summons (as a build does; `gltf`: creature file -> glTF to
    use instead), its attack records, and its own KERNEL strings from mod/text/kernel."""
    from . import text as fftext
    from .disc import Disc
    from .kernel import Kernel, decoded_texts, encode_text_table, uses_references
    patches, problems = summons.load(mod)
    if problems:
        raise ValueError("mod/summons: " + "; ".join(problems))
    mine = [p for p in patches if p.summon.key == s.key]
    if gltf:
        if not mine:
            mine = [summons.Patch(mod / "summons" / f"{s.key}.toml", s)]
        mine = [replace(p, hide=False, gltf=(p.gltf | gltf) if i == 0 else p.gltf) for i, p in enumerate(mine)]
    done = {"files": [], "records": False, "text": []}
    base = Disc.open(config.base_bin(1))
    d = Disc.open(img, writable=True)
    try:
        if any(p.final_shot for p in mine):
            summons.finale_damage(d)
        for path, ops in sorted(summons.file_edits(mine).items()):
            packed, what = summons.edit_file(path, base.read(path), ops, log)
            if packed != d.read(path):
                d.replace(path, packed, "cameo record: " + ", ".join(what))
            done["files"].append({"file": path, "what": what})
        k = Kernel(d.read("INIT/KERNEL.BIN"))
        table = k.sections[summons.KERNEL_ATTACKS].raw
        new = summons.apply_records(table, mine)
        if new != table:
            k.replace(summons.KERNEL_ATTACKS, new)
            done["records"] = True
        for sec, (i, line) in sorted(cameo_text(mod, s).items()):
            raw = k.sections[sec].raw
            strings = decoded_texts(raw)
            enc = fftext.encode(line, terminate=False)
            if i < len(strings) and strings[i] != enc:
                strings[i] = enc
                k.replace(sec, encode_text_table(strings, references=uses_references(raw)))
                done["text"].append(line)
        if any(sec.changed for sec in k.sections):
            d.replace("INIT/KERNEL.BIN", k.build(), "cameo record: its record and text")
        d.finish()
    finally:
        d.close()
        base.close()
    return done


# -- the two runs -------------------------------------------------------------------------------

class Take:
    """One cast: frames (every EVERY-th, from the confirm), the sound, the Scorpion's HP."""

    def __init__(self, frames: list[np.ndarray], pcm: np.ndarray, rate: int, hp: tuple[int, int]):
        self.frames, self.pcm, self.rate, self.hp = frames, pcm, rate, hp

    def brightness(self) -> np.ndarray:
        return np.array([float(f[::4, ::4].mean()) for f in self.frames])

    def loudness(self) -> np.ndarray:
        """The sound's level per kept frame: the effect's sounds come at the same moments whatever the creature is."""
        a = np.asarray(self.pcm, float)
        if a.ndim > 1:
            a = a.mean(1)
        per = self.rate / FPS
        n = int(len(a) // per) if per > 0 else 0
        if n == 0:
            return np.zeros(0)
        cuts = (np.arange(n + 1) * per).astype(int)
        return np.array([float(np.sqrt((a[cuts[i]:cuts[i + 1]] ** 2).mean())) if cuts[i + 1] > cuts[i] else 0.0 for i in range(n)])


def enemy_hp(m) -> int:
    """The enemies' HP together (battle actors 4-9), whatever the formation."""
    from .preview.ingame import ACTOR, ACTORS, HP, MAX_HP
    total = 0
    for k in range(4, 10):
        a = ACTORS + ACTOR * k
        if 0 < m.u32(a + MAX_HP) < 100000:
            total += m.u32(a + HP)
    return total


def run(m, image: Path, s: summons.Summon, frames: int, battle: int = summons.BATTLE) -> Take:
    """Boot `image` (New Game to the first field), cast `s` in `battle`, keep every EVERY-th frame and the
    sound for `frames` + SLACK frames (the slack: the cast starts later when the enemy acts first)."""
    m.load(image.with_suffix(".cue"))
    m.new_game()
    m.wait_field(116, 15000)
    m.run(60)
    before: list[int] = []            # read with the summon's row highlighted: FF7 takes the damage off the enemy's
    summons.begin_cast(m, s, at_menu=lambda: before.append(enemy_hp(m)), battle=battle)       # record as the cast starts
    hp0 = before[0]
    m.record()
    kept = []
    for i in range(frames + SLACK):
        m.run(1)
        if i % EVERY == 0 and m.frame is not None:
            kept.append(same_size(m.frame, kept[0].shape if kept else SIZE))
    return Take(kept, m.recorded(), m.sample_rate, (hp0, enemy_hp(m)))


def trimmed(take: Take, start: int, count: int) -> Take:
    """`count` frames of the take from frame `start`, with their sound."""
    per = take.rate / FPS
    a = int(round(start * per))
    return Take(take.frames[start:start + count], take.pcm[a:a + int(round(count * per))], take.rate, take.hp)


def in_step(mod: Take, ff7: Take, frames: int) -> tuple[Take, Take, int]:
    """The two takes cut to the same `frames` (kept frames), starting where the earlier cast starts: the one
    whose cast began later (its enemy acted first) loses its head. Returns them and how many kept frames
    later FF7's cast was than the mod's (negative: the mod's was later).

    The lag is read off the screen's brightness. A creature that fills the screen with something much brighter or
    darker than FF7's changes that curve (the Whale: lined up 7.1 s out, T261), so when the sound disagrees with the
    picture by more than two seconds, the sound's lag is taken: the effect's sounds do not depend on the creature."""
    k = lag(mod.brightness(), ff7.brightness())
    loud = mod.loudness(), ff7.loudness()
    if len(loud[0]) and len(loud[1]):
        heard = lag(*loud)
        if abs(heard - k) > 2 * FPS and alike(*loud, heard) - alike(*loud, k) > .3:       # the sound is sure, and not of the picture's mind
            k = heard
    return trimmed(mod, max(-k, 0), frames), trimmed(ff7, max(k, 0), frames), k


def same_size(frame: np.ndarray, shape) -> np.ndarray:
    """The frame at `shape` (rows, columns, 3): some effects switch the video mode while they play
    (Bahamut ZERO's is 364 wide for a while), and a clip needs one size."""
    if frame.shape[:2] == tuple(shape[:2]):
        return frame.copy()
    return np.asarray(Image.fromarray(frame).convert("RGB").resize((shape[1], shape[0]), Image.BILINEAR))


def lag(a: np.ndarray, b: np.ndarray, most: int | None = None) -> int:
    """How many frames later `b` shows what `a` shows (by brightness over time; -most..most)."""
    most = int(SLACK / EVERY) if most is None else most
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    if n < 2 * most + 8 or not a.any() or not b.any():
        return 0
    best, at = None, 0
    for k in range(-most, most + 1):
        x, y = (a[:n - k], b[k:]) if k >= 0 else (a[-k:], b[:n + k])
        score = float((x * y).sum()) / max(len(x), 1)
        if best is None or score > best:
            best, at = score, k
    return at


def alike(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """How well `b`, `k` frames later, follows `a` (their correlation, -1..1; 0 when either is flat)."""
    n = min(len(a), len(b))
    x, y = (a[:n - k], b[k:n]) if k >= 0 else (a[-k:n], b[:n + k])
    if len(x) < 8 or not np.ptp(x) or not np.ptp(y):
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def shifted(frames: list, k: int) -> list:
    """`frames` moved `k` frames earlier (k > 0) or later, the same length, ends held."""
    n = len(frames)
    return [frames[min(max(i + k, 0), n - 1)] for i in range(n)]


def differences(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """Per frame, the share of the arena's pixels that differ clearly between the two runs."""
    out = []
    for x, y in zip(a, b):
        d = np.abs(x[:VIEW:2, ::2].astype(np.int16) - y[:VIEW:2, ::2].astype(np.int16)).max(-1) > 40
        out.append(float(d.mean()))
    return np.array(out)


def moments(diff: np.ndarray, count: int = 3, apart: float = 2.0) -> list[int]:
    """The frames where the runs differ most, at least `apart` seconds from each other, in time order."""
    order = np.argsort(-diff)
    picked: list[int] = []
    for i in order:
        if diff[i] <= 0:
            break
        if all(abs(int(i) - p) >= apart * FPS for p in picked):
            picked.append(int(i))
        if len(picked) == count:
            break
    return sorted(picked)


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a).convert("RGB")


def _mux(video: Path, take: Take, tmp: Path) -> None:
    """The take's sound into the MP4 (left as it is when ffmpeg can't)."""
    exe = shutil.which("ffmpeg")
    if exe is None or not len(take.pcm) or not video.exists():
        return
    import wave
    wav = tmp / "sound.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(take.rate)
        w.writeframes(np.ascontiguousarray(take.pcm, "<i2").tobytes())
    out = tmp / ("sound-" + video.name)
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav), "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)],
                       capture_output=True)
    if r.returncode == 0 and out.exists():
        shutil.move(str(out), str(video))


def write(out: Path, s: summons.Summon, mod: Take, ff7: Take | None, title: str,
          at: tuple[float, ...] | None = None) -> dict:
    """The pictures and clips of one recording; returns the facts for the report."""
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        (out / name).unlink(missing_ok=True)
    facts: dict = {"frames": len(mod.frames), "fps": FPS, "seconds": round(len(mod.frames) / FPS, 1)}
    with tempfile.TemporaryDirectory(dir=out) as t:
        tmp = Path(t)
        sheets.write_mp4([sheets.scaled(_img(f), 2) for f in mod.frames], out / "mod.mp4", FPS)
        _mux(out / "mod.mp4", mod, tmp)
        step = int(FPS)
        ticks = list(range(0, len(mod.frames), step))
        rows = []
        if ff7 is not None:
            theirs = ff7.frames[:len(mod.frames)] + [ff7.frames[-1]] * max(0, len(mod.frames) - len(ff7.frames))
            diff = differences(mod.frames, theirs)
            at = at or MOMENTS.get(s.key)
            picks = sorted({min(int(round(x * FPS)), len(mod.frames) - 1) for x in at}) if at else moments(diff)
            facts |= {"frames_that_differ": int((diff > 0.002).sum()),
                      "moments": [{"second": round(i / FPS, 2), "pixels_that_differ": round(float(diff[i]), 3)}
                                  for i in picks]}
            sheets.write_mp4([sheets.scaled(_img(f), 2) for f in ff7.frames], out / "ff7.mp4", FPS)
            _mux(out / "ff7.mp4", ff7, tmp)
            sheets.write_mp4([sheets.beside(sheets.label(sheets.scaled(_img(a), 2), "FF7", 18),
                                            sheets.label(sheets.scaled(_img(b), 2), f"the mod: {s.cameo}", 18))
                              for a, b in zip(theirs, mod.frames)], out / "compare.mp4", FPS)
            _mux(out / "compare.mp4", mod, tmp)
            if picks:
                pairs = [sheets.label(sheets.beside(sheets.scaled(_img(theirs[i]), 2), sheets.scaled(_img(mod.frames[i]), 2)),
                                      f"{i / FPS:.1f} s after the cast: FF7 | the mod", 13) for i in picks]
                sheets.label(sheets.stack(*pairs, pad=6), title, 14).save(out / "pairs.png")
            for a in range(0, len(ticks), 8):
                part = ticks[a:a + 8]
                names = [f"{i / FPS:.0f} s" for i in part]
                rows.append(sheets.label(sheets.grid([_img(theirs[i]).resize((160, 120), Image.BILINEAR) for i in part], 8, names), "FF7", 11))
                rows.append(sheets.label(sheets.grid([_img(mod.frames[i]).resize((160, 120), Image.BILINEAR) for i in part], 8), "the mod", 11))
        else:
            for a in range(0, len(ticks), 8):
                part = ticks[a:a + 8]
                names = [f"{i / FPS:.0f} s" for i in part]
                rows.append(sheets.grid([_img(mod.frames[i]).resize((160, 120), Image.BILINEAR) for i in part], 8, names))
        sheets.label(sheets.stack(*rows, pad=3), title, 13).save(out / "sheet.png")
    return facts


def record(name, gltf: Path | None = None, file: str | None = None, image=None, out: Path | None = None,
           frames: int | None = None, compare: bool = True, mod: Path | None = None, log=print, machine=None,
           at: tuple[float, ...] | None = None, battle: int | None = None) -> dict:
    """Record one Cameo (module docstring). Returns the report (also report.json in the folder)."""
    from .emu.boot import Machine
    from .preview import ingame
    t0 = time.time()
    mod = mod or config.MOD
    s = summons.find(int(name) if str(name).isdigit() else name)
    frames = frames or LONG.get(s.key, FRAMES)
    battle = BATTLES.get(s.key, summons.BATTLE) if battle is None else int(battle)
    override = None
    if gltf is not None:
        creatures = [f for f in s.files if f in summons.MODEL_AT]
        if not creatures:
            raise KeyError(f"{s.ff7} has no creature model")
        f = (file or creatures[0]).upper()
        f = next((x for x in creatures if x.split(".")[0] == f.split(".")[0]), f)
        if f not in creatures:
            raise KeyError(f"{s.ff7}'s creature files are {', '.join(creatures)}")
        override = {f: Path(gltf)}
    src, what = ingame.find_build(image)
    log(f"{s.cameo} ({s.ff7}): the mod on {src} ({what})")
    base = ingame.local_copy(src)
    board = out is None                  # the default folder: also the review board's in-game picture
    out = out or folder(s.key)
    timings = {"copy": round(time.time() - t0, 1)}
    t = time.time()
    after = ingame.clone(base, ingame.try_dir() / f"cameo-{s.key}.bin")
    try:
        patched = patch_cameo(after, s, mod, override, log)
        timings["patch"] = round(time.time() - t, 1)
        m = machine or Machine(after.with_suffix(".cue"))
        try:
            t = time.time()
            take = run(m, after, s, frames, battle)
            timings["cast the mod"] = round(time.time() - t, 1)
            ff7 = None
            if compare:
                t = time.time()
                ff7 = run(m, ingame.local_copy(config.base_bin(1)), s, frames, battle)
                timings["cast FF7"] = round(time.time() - t, 1)
        finally:
            if machine is None:
                m.close()
    finally:
        for p in (after, after.with_suffix(".cue")):
            p.unlink(missing_ok=True)
    t = time.time()
    from .tasks import channel, git
    built = None
    manifest = Path(src).with_suffix(".json")
    if manifest.exists():
        try:
            j = json.loads(manifest.read_text())
            built = {"commit": j.get("commit"), "built": j.get("built")}
        except ValueError:
            pass
    step = 0
    if ff7 is not None:
        take, ff7, step = in_step(take, ff7, frames // EVERY)
    else:
        take = trimmed(take, 0, frames // EVERY)
    title = f"{s.cameo} ({s.ff7}) cast in battle {battle}: FF7 and the mod ({channel()})"
    report = {"summon": s.key, "ff7": s.ff7, "cameo": s.cameo, "branch": channel(),
              "commit": git("rev-parse", "--short", "HEAD", check=False), "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "build": {"image": str(src), "what": what, **(built or {})}, "patched": patched,
              "sources": sources(mod, s, override), "wip_gltf": str(gltf) if gltf else None,
              "battle": battle, "enemy_hp": {"mod": list(take.hp), **({"ff7": list(ff7.hp)} if ff7 else {})},
              "ff7_lag_frames": step, "ff7_lag_seconds": round(step / FPS, 2)}
    report |= write(out, s, take, ff7, title, at)
    warnings = []
    if take.hp[1] >= take.hp[0]:
        warnings.append("the enemy took no damage on the mod: the cast may not have happened")
    if ff7 is not None and report["frames_that_differ"] < len(take.frames) // 60:
        warnings.append("the mod's cast looks like FF7's in nearly every frame: the creature did not change on screen")
    timings["pictures"] = round(time.time() - t, 1)
    timings["total"] = round(time.time() - t0, 1)
    report |= {"warnings": warnings, "timings": timings, "folder": str(out),
               "files": [n for n in FILES if (out / n).exists() or n == "report.json"]}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    if board and gltf is None and (out / "pairs.png").exists():
        # what the review board shows as this summon's in-game stage (as `fs7 summons try` does)
        shots = config.OUT / channel() / "shots" / "summons-try"
        shots.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "pairs.png", shots / f"{s.key}-sheet.png")
    return report


# -- what the studio lists ---------------------------------------------------------------------

def recordings(key: str | None = None) -> list[dict]:
    """Every recording under out/<branch>/cameos/, newest first: its report plus `stale`
    (what this checkout makes the Cameo from has changed since)."""
    out = []
    if not config.OUT.is_dir():
        return out
    for path in config.OUT.glob(f"*/cameos/{key or '*'}/report.json"):
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        r["branch"] = path.parents[2].name
        r["files"] = [n for n in FILES if (path.parent / n).exists()]
        out.append(r)
    out.sort(key=lambda r: r.get("recorded", ""), reverse=True)
    return out


def stale(report: dict, mod: Path | None = None) -> bool:
    """Whether this checkout's Cameo differs from what the recording was made from."""
    try:
        now = sources(mod or config.MOD, summons.find(report["summon"]))
    except (KeyError, ValueError, OSError):
        return False
    return now != report.get("sources") or bool(report.get("wip_gltf"))


def prune(log=print) -> list[Path]:
    """Delete the recordings task branches left (out/task-*/cameos/<key>/) for every Cameo that has one on
    main at least as new: they only clutter the studio's selector once the work has landed."""
    main = {r["summon"]: r.get("recorded", "") for r in recordings() if r["branch"] == "main"}
    gone = []
    for path in sorted(config.OUT.glob("task-*/cameos/*/report.json")):
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if main.get(r.get("summon"), "") >= r.get("recorded", "~"):
            shutil.rmtree(path.parent)
            gone.append(path.parent)
            log(f"removed {path.parent}")
    return gone


def cli(args) -> None:
    import sys
    if getattr(args, "prune", False):
        print(f"{len(prune())} task-branch recordings removed (their Cameos have a newer one on main)")
        if not args.names:
            return
    if not args.names:
        sys.exit("fs7 summons record: name the Cameos (shiva, \"Soup Nazi\", 3)")
    if args.gltf and len(args.names) != 1:
        sys.exit("fs7 summons record: --gltf goes with one Cameo")
    from .emu.boot import Machine
    m = None
    try:
        for name in args.names:
            try:
                s = summons.find(int(name) if name.isdigit() else name)
            except KeyError as e:
                sys.exit(f"fs7 summons record: {e.args[0]}")
            try:
                if m is None:
                    from .preview import ingame
                    m = Machine(ingame.local_copy(config.base_bin(1)).with_suffix(".cue"))
                rep = record(s.key, Path(args.gltf) if args.gltf else None, args.file, args.image,
                             (Path(args.out) / s.key) if args.out else None, args.frames, not args.no_compare, machine=m,
                             at=tuple(float(x) for x in args.moments.split(",") if x) or None, battle=args.battle)
            except (KeyError, ValueError, FileNotFoundError) as e:
                sys.exit(f"fs7 summons record: {e.args[0] if isinstance(e, KeyError) else e}")
            hp = rep["enemy_hp"]
            print(f"{rep['cameo']} ({rep['ff7']}): {rep['seconds']} s recorded in battle {rep['battle']}; enemy HP "
                  f"{hp['mod'][0]} -> {hp['mod'][1]}"
                  + (f"; {rep['frames_that_differ']} of {rep['frames']} frames differ from FF7's" if "frames_that_differ" in rep else ""))
            for w in rep["warnings"]:
                print(f"  WARNING: {w}")
            print("  " + ", ".join(f"{k} {v}s" for k, v in rep["timings"].items()))
            print(f"  {rep['folder']}: {', '.join(rep['files'])}")
    finally:
        if m is not None:
            m.close()

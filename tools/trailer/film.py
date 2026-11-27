"""Film trailer scenes in the emulator (docs/TRAILER.md "Filming scenes").

A scene is a scenario's steps (a tests/scenarios file and case, or a scenario
written inline in the scenes file) run on this branch's build, filmed from a
chosen step: picture every other frame (~30 fps, 640x480) and the game's sound,
straight off the emulator core, so whatever the steps do (warps, walks, talks,
battles, Cameos, menus) is on the take.

    uv run python tools/trailer/film.py [mod/trailer/scenes.toml] [--only NAME ...] [--image CUE] [--out DIR] [--sfx]

-> <out>/<name>.mp4 and <name>.json (steps, frames, errors), out = out/<branch>/trailer/scenes.
--sfx films with the sound driver's music held silent (Machine.mute_music): the take's sound
is its sound effects alone, to go under the cut's music (T622); the picture is the same.

scenes.toml:

    [[scene]]
    name = "kalm-inn"              # the take's file name
    scenario = "talk"              # tests/scenarios/<name>.toml ...
    case = "kalm"                  # ... and its case (default: the first)
    film = 2                       # start filming at this step (1-based; default 1, after start and setup)
    steps = 4                      # run steps up to this one (default: all)
    tail = 90                      # frames filmed after the last step (default 60)
    names = { vincent = "Uncle Leo" }   # optional: names written into the savemap (the naming screen's job)
    read = 75                      # optional: frames each finished dialog window stays up before Circle (default: at once)

    [[scene]]
    name = "muffins"
    film = 1
    [scene.data]                   # or a scenario inline: start, setup, step, as in tests/scenarios
    start = { from = "opening" }
    step = [{ run = 120 }]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import tomllib
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fs7 import config  # noqa: E402
from fs7 import scenario as S  # noqa: E402
from fs7 import text as T  # noqa: E402
from fs7.emu import field as F  # noqa: E402
from fs7.emu import ram as R  # noqa: E402
from fs7.emu import savemap as SM  # noqa: E402
from fs7.tasks import channel  # noqa: E402

W, H = 640, 480


class _Tee(bytearray):
    """The core's audio buffer, also copying what the core adds into `sink` while it is set."""
    sink: bytearray | None = None

    def __iadd__(self, other):
        if self.sink is not None:
            self.sink.extend(other)
        return super().__iadd__(other)


class Film:
    """A tap on a Machine's core: while rolling, every other frame goes to
    ffmpeg and all sound to a buffer, whoever runs the core (Machine.run,
    the scenario's helpers, core.run itself)."""

    def __init__(self, m):
        self.core = m.core
        self.rate = int(round(m.core.info.sample_rate))
        self.fps = float(m.core.info.fps)
        self.proc: subprocess.Popen | None = None
        self.pcm = bytearray()
        self.n = 0
        self._run = self.core.run
        self.core.run = self._tap
        self._wrap()

    def _wrap(self) -> None:
        if not isinstance(self.core.audio, _Tee):          # (fs7.emu.walk replaces the buffer)
            tee = _Tee(self.core.audio)
            if self.proc is not None:
                self.pcm.extend(tee)
            self.core.audio = tee
        self.core.audio.sink = self.pcm if self.proc is not None else None

    def _tap(self, frames: int = 1) -> None:
        for _ in range(frames):
            self._run(1)
            self._wrap()
            if self.proc is not None:
                if self.n % 2 == 0:
                    self._frame()
                self.n += 1

    def _frame(self) -> None:
        f = self.core.frame
        if f is None:
            return
        img = Image.fromarray(np.ascontiguousarray(f[..., :3]))
        if img.size != (W, H):
            up = img.size[0] <= W and img.size[1] <= H
            img = img.resize((W, H), Image.Resampling.NEAREST if up else Image.Resampling.BOX)
        self.proc.stdin.write(img.tobytes())
        self.frames += 1

    def roll(self, mp4: Path) -> None:
        mp4.parent.mkdir(parents=True, exist_ok=True)
        self.mp4 = mp4
        self.pcm.clear()
        self.n = self.frames = 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", f"{self.fps / 2:.6f}", "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", str(mp4.with_suffix(".video.mp4"))], stdin=subprocess.PIPE)
        self._wrap()

    def cut(self) -> dict:
        """Stop rolling: mux the picture with the sound into the mp4."""
        import wave
        proc, self.proc = self.proc, None
        self._wrap()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg could not encode the take")
        wav = self.mp4.with_suffix(".wav")
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(bytes(self.pcm))
        video = self.mp4.with_suffix(".video.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(wav), "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(self.mp4)], check=True)
        video.unlink()
        return {"frames": self.frames, "seconds": round(self.frames * 2 / self.fps, 2),
                "sound_seconds": round(len(self.pcm) / 4 / self.rate, 2)}


def load_scenes(path: Path) -> list[dict]:
    scenes = tomllib.loads(path.read_text()).get("scene", [])
    seen = set()
    for sc in scenes:
        if not sc.get("name") or sc["name"] in seen:
            raise SystemExit(f"{path}: every [[scene]] needs a unique name ({sc.get('name')!r})")
        seen.add(sc["name"])
        if ("scenario" in sc) == ("data" in sc):
            raise SystemExit(f"{path}: scene {sc['name']}: give scenario = NAME or a [scene.data] table, not both")
    return scenes


def scenario_of(sc: dict) -> tuple[S.Scenario, str, dict]:
    s = S.load(sc["scenario"]) if "scenario" in sc else S.from_data(f"trailer-{sc['name']}", sc["data"])
    cases = S.case_list(s)
    want = sc.get("case")
    for name, vars_ in cases:
        if want is None or name == want:
            return s, name, vars_
    raise SystemExit(f"scene {sc['name']}: {s.name} has no case {want!r} (has {', '.join(n for n, _ in cases)})")


def name_party(m, names_, names: dict) -> None:
    """`names = { cait_sith = "Peterman" }`: write these names into the savemap's character
    records, as the naming screen does when they join (a setup from the opening has the
    not-yet-joined members' records as the new game leaves them)."""
    for who, name in names.items():
        raw = T.encode(name, terminate=False)[:SM_NAME_LEN - 1]
        at = R.SAVEMAP + 0x54 + 0x84 * names_.id("character", who) + SM.NAME_AT
        m.poke(at, raw + b"\xff" * (SM_NAME_LEN - len(raw)))


SM_NAME_LEN = 12


@contextmanager
def reading(frames: int):
    """`read = N`: the steps' Circle waits until a finished dialog window has been up N frames, as a
    player reads it (fs7.emu.field.wait_text and converse press as soon as a window settles, so a
    line is fully up for a few frames at most)."""
    if not frames:
        yield
        return
    orig = F._settled

    def settled(m, w, since):
        return orig(m, w, since) and m.frames - since[(w.id, w.state, w.text)] >= frames

    F._settled = settled
    try:
        yield
    finally:
        F._settled = orig


def shoot(m, film: Film, image: Path, names_, sc: dict, out: Path, log=print) -> dict:
    """Run one scene's scenario, filming from its `film` step; the report."""
    s, case, vars_ = scenario_of(sc)
    first = int(sc.get("film", 1))
    last = sc.get("steps")
    tail = int(sc.get("tail", 60))
    mp4 = out / f"{sc['name']}.mp4"
    rep = {"scene": sc["name"], "scenario": s.name, "case": case, "image": str(image), "steps": [], "ok": True}
    t0 = time.time()
    res = S.CaseResult(s.name, case)
    try:
        ctx = S.prepare(m, image, s, vars_, out / "shots", names_, log=lambda *a: None, res=res)
        name_party(m, names_, sc.get("names", {}))
        steps = S.fill(s.data.get("step", []), vars_)
        if last is not None:
            steps = steps[:int(last)]
        if first <= 1:
            film.roll(mp4)
        for i, st in enumerate(steps, 1):
            if i == first and film.proc is None:
                film.roll(mp4)
            st = {k: v for k, v in st.items() if k not in ("expect", "shot", "sheet")}
            with reading(int(sc.get("read", 0)) if i >= first else 0):
                rep["steps"].append(S._jsonable(S.run_step(ctx, st, res, i)))
        if film.proc is None:
            film.roll(mp4)
        m.run(tail)
    except Exception as e:                     # noqa: BLE001 (the take so far is kept, the error reported)
        rep["ok"] = False
        rep["error"] = f"{type(e).__name__}: {e}"
        rep["trace"] = traceback.format_exc(limit=6)
    finally:
        if film.proc is not None:
            rep.update(film.cut())
    rep["wall_seconds"] = round(time.time() - t0, 1)
    (out / f"{sc['name']}.json").write_text(json.dumps(rep, indent=1, default=str))
    log(f"{sc['name']}: {'ok' if rep['ok'] else 'ERROR ' + rep['error']} "
        f"{rep.get('seconds', 0)} s filmed -> {mp4}")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenes", nargs="?", default=str(ROOT / "mod/trailer/scenes.toml"))
    ap.add_argument("--only", nargs="*", help="just these scenes")
    ap.add_argument("--image", help="disc 1 image (default: this branch's build)")
    ap.add_argument("--out", help="output folder (default out/<branch>/trailer/scenes)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--sfx", action="store_true", help="the music silent: the takes carry the sound effects alone")
    a = ap.parse_args(argv)
    scenes = load_scenes(Path(a.scenes))
    if a.only:
        unknown = set(a.only) - {sc["name"] for sc in scenes}
        if unknown:
            raise SystemExit(f"no scene {', '.join(sorted(unknown))}")
        scenes = [sc for sc in scenes if sc["name"] in a.only]
    if a.list:
        for sc in scenes:
            print(f"{sc['name']:20} {sc.get('scenario', '(inline)')} {sc.get('case', '')}")
        return 0
    image = Path(a.image) if a.image else S.default_image()
    out = Path(a.out) if a.out else config.OUT / channel() / "trailer" / "scenes"
    out.mkdir(parents=True, exist_ok=True)
    from fs7.emu import names as N
    from fs7.emu.boot import Machine
    names_ = N.load(str(image.resolve()))
    bad = 0
    with Machine(image) as m:
        if a.sfx:
            m.mute_music()             # before Film wraps the core's frame step
        film = Film(m)
        for sc in scenes:
            bad += not shoot(m, film, image, names_, sc, out)["ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

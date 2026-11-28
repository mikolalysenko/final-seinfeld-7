"""Headless boot driver: run a disc image with no window, scripted input,
and checks on RAM and the framebuffer.

    from fs7.emu.boot import Machine
    with Machine("out/final-seinfeld-7-disc1.cue") as m:
        m.new_game()                    # logos, intro, title -> NEW GAME
        m.wait_field(116, 12000)        # the opening movie, then MD1STIN
        m.shot("out/shots/station.png")
        m.warp(144, 1685, -3480, 68)    # runtime warp, no rebuilt image
        m.battle(300)                   # start a battle (the first fight) right there

From the shell, `uv run python -m fs7.emu.boot IMAGE STEP...` (steps below);
`tests/test_boot.py` uses the same calls for `make test-all`. Headless PCSX
ReARMed runs about 13x real time on the mini (~800 fps).

FF7 confirms with Circle (Cross is cancel). Libretro cores keep global
state and PCSX ReARMed exits the process if it is initialised twice, so make
one Machine per process and use `Machine.load` to boot another image.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .. import config
from . import ram as R
from .libretro import BIT, PSX, Core

CORE_NAME = "pcsx_rearmed_libretro.dylib"
CORE_OPTIONS = {
    # PCSX ReARMed: the real BIOS from the ROM library when it is there.
    "pcsx_rearmed_bios": "auto",
    "pcsx_rearmed_region": "NTSC",
    "pcsx_rearmed_memcard2": "none",
    # the accurate CD drive (T490): headless runs, tests and scenarios keep FF7's own load
    # timing unless they ask for fast loading (fast_cd_options(), $FS7_FASTCD)
    "pcsx_rearmed_fs7_fastcd": os.environ.get("FS7_FASTCD", "disabled").replace("off", "disabled"),
}
# Fast loading (T490, docs/PLAY.md "Fast loading"): our core's patch
# (tools/pcsx_rearmed/fs7-fastcd.patch) reads data sectors 8x faster than the drive, seeks and
# pauses at once, and keeps real-time timing whenever XA audio, CD-DA or a movie streams.
# The play server and the release player run with it; `FS7_FASTCD=off` turns it off there,
# `FS7_FASTCD=8` turns it on for headless runs (Machine) too.
FAST_CD = "8"


def fast_cd_options() -> dict[str, str]:
    """CORE_OPTIONS for the players (the play server): fast loading unless $FS7_FASTCD says
    otherwise ('off'/'disabled', or another speed: 2, 4, 16, 32)."""
    want = os.environ.get("FS7_FASTCD", FAST_CD).replace("off", "disabled")
    return {**CORE_OPTIONS, "pcsx_rearmed_fs7_fastcd": want}

TITLE_FRAMES = 1200   # power-on to the earliest point worth pressing anything
LOAD_LIMIT = 900      # frames a map may take to load after its jump request clears (FF7: 78-126; T185)
FADE = 30             # frames warp() lets the map run once its field loop starts (the fade-in)


class Timeout(AssertionError):
    pass


def core_path() -> Path | None:
    """The PCSX ReARMed core: $FS7_CORE, else the shared local scratch's
    (config.LOCAL/cores: the main checkout's build/cores, which task worktrees
    use too), else this checkout's own build/cores."""
    env = os.environ.get("FS7_CORE")
    candidates = [Path(env).expanduser()] if env else []
    candidates += [config.LOCAL / "cores" / CORE_NAME, config.ROOT / "build" / "cores" / CORE_NAME]
    return next((p for p in candidates if p.exists()), None)


def mask(buttons: str | int | list[str] | None) -> int:
    """'circle+up' / ['circle', 'up'] / a RetroPad bit mask -> bit mask."""
    if not buttons:
        return 0
    if isinstance(buttons, int):
        return buttons
    names = buttons.split("+") if isinstance(buttons, str) else buttons
    out = 0
    for n in names:
        n = n.strip().lower()
        out |= BIT[PSX.get(n, n)]
    return out


class Machine:
    _used: set[str] = set()   # cores initialised in this process
    last_load: int | None = None   # the last warp's map load: frames until the field loop ran (warp())
    # called after every frame like a hook, but kept when hooks are cleared: a scenario case's
    # budget (fs7.scenario.Budget), which raises to stop a case that runs too long
    watch: Callable[["Machine"], None] | None = None
    music: bool = True   # False: only the sound effects play (mute_music)

    def __init__(self, image: str | Path, core: str | Path | None = None, saves: str | Path | None = None,
                 options: dict[str, str] | None = None, log: Callable[[str], None] | None = None):
        path = Path(core) if core else core_path()
        if path is None or not path.exists():
            raise FileNotFoundError("no PCSX ReARMed core: run `make core` (docs/PLAY.md) or set FS7_CORE")
        if str(path.resolve()) in Machine._used:
            raise RuntimeError("one Machine per core per process: PCSX ReARMed exits when initialised "
                               "twice; use Machine.load() to boot another image")
        self._tmp = None
        if saves is None:   # memory cards go to a throwaway dir, never the NAS
            self._tmp = tempfile.TemporaryDirectory(prefix="fs7-boot-")
            saves = self._tmp.name
        self.log = log or (lambda m: None)
        self.recording: bytearray | None = None   # s16le stereo while record() is on
        self.hooks: list[Callable[["Machine"], None]] = []
        self.image = Path(image)
        self.core = Core(path, config.BIOS, saves, {**CORE_OPTIONS, **(options or {})}, log=self.log)
        Machine._used.add(str(path.resolve()))
        self.closed = False
        if os.environ.get("FS7_MUSIC", "1") == "0":
            self.mute_music()
        try:
            self.load(self.image)
        except Exception:
            self.close()
            raise

    @classmethod
    def attach(cls, core: Core, image: str | Path, log: Callable[[str], None] | None = None) -> "Machine":
        """A Machine over a Core that is already running `image` (the play
        server's), so fs7.emu helpers and scenarios can drive it. Its
        close() leaves the core alone."""
        m = cls.__new__(cls)
        m._tmp = None
        m.log = log or (lambda s: None)
        m.hooks = []
        m.recording = None
        m.image = Path(image)
        m.core = core
        m.info = core.info
        m.boot_frame = core.frame_count
        m.closed = True        # not ours to close
        return m

    def load(self, image: str | Path) -> None:
        """Boot `image` from power-on, on the same core. The core loads the
        game executable straight into RAM (no BIOS logo), so RAM is not wiped;
        only the field id from a previous image is cleared for new_game()."""
        self.image = Path(image)
        self.info = self.core.load(self.image)
        self.poke(R.FIELD_ID, b"\0\0")
        self.boot_frame = self.frames

    def change_disc(self, image: str | Path, open_frames: int = 60) -> None:
        """A disc change as a player makes one: open the tray, run
        `open_frames`, put `image` in and close it. Unlike load(), the game
        keeps running (RAM, the booted disc's executable) and sees the lid
        (FF7's "Please insert disc N" waits for it). The core reports the lid
        closed two seconds of wall-clock time later; keep running frames."""
        self.core.open_tray()
        self.run(open_frames)
        self.core.close_tray(image)
        self.image = Path(image)

    def movement_copy(self) -> "Machine":
        """A separate core for speculative pad input. Unserializing a live PCSX
        state mid-draw can corrupt later GPU commands even when RAM matches."""
        core = self.core
        if core.movement_copy is None:
            with ExitStack() as resources:
                directory = resources.enter_context(tempfile.TemporaryDirectory(prefix="fs7-probe-"))
                # Each loaded library owns independent libretro globals.
                source = Path(core.path)
                library = Path(directory) / source.name
                shutil.copyfile(source, library)
                probe = resources.enter_context(Machine(self.image, core=library, options=core.options))
                core.resources.enter_context(resources.pop_all())
                core.movement_copy = probe
        probe = core.movement_copy
        if probe.image != self.image:
            probe.load(self.image)
        for key, value in core.options.items():
            if probe.core.options.get(key) != value:
                probe.core.set_option(key, value)
        probe.load_state(self.save_state())
        return probe

    def close(self) -> None:
        if not self.closed:
            self.core.close()
            self.closed = True
        if self._tmp:
            self._tmp.cleanup()
            self._tmp = None

    def __enter__(self) -> "Machine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def frames(self) -> int:
        return self.core.frame_count

    @property
    def frame(self) -> np.ndarray | None:
        return self.core.frame

    # -- input ------------------------------------------------------------
    def run(self, frames: int = 1, buttons: str | int | None = None) -> None:
        """Run `frames` frames holding `buttons`. Callables in `self.hooks`
        run after every frame (e.g. fs7.emu.battle holding enemies' ATB),
        then `self.watch`."""
        b = mask(buttons)
        hooks, watch = self.hooks, self.watch
        for _ in range(frames):
            self.core.buttons[0] = b
            self.core.run(1)
            for h in tuple(hooks):
                h(self)
            if watch is not None:
                watch(self)
        self.core.buttons[0] = 0
        if self.recording is not None:
            self.recording += self.core.audio
        self.core.audio.clear()

    def mute_music(self, on: bool = True) -> None:
        """Hold the sound driver's music volume (ram.MUSIC_VOLUME) at 0 around
        every frame the core runs, however it is run (Machine.run, the walk
        helpers' and recorders' own core.run), so the music and its reverb
        are silent and only the sound effects play: a take's effects can go
        under other music (T622). FS7_MUSIC=0 in the environment starts every
        Machine this way, for recorders that make their own. The volume the
        game set comes back once the music is on again and the game sets it."""
        unmuted = getattr(self.core, "unmuted_run", None)
        if on and unmuted is None:
            run, ram = self.core.run, self.ram
            o = R.MUSIC_VOLUME & 0x1FFFFF

            def muted(frames: int = 1) -> None:
                for _ in range(frames):
                    ram()[o] = 0
                    run(1)
                    ram()[o] = 0
            self.core.unmuted_run = run
            self.core.run = muted
        elif not on and unmuted is not None:
            self.core.run = unmuted
            del self.core.unmuted_run
        self.music = not on

    def tap(self, buttons: str | int, on: int = 8, off: int = 30) -> None:
        self.run(on, buttons)
        self.run(off)

    def run_until(self, cond: Callable[[], bool], limit: int, buttons: str | int | None = None,
                  on: int = 6, off: int = 6, what: str = "") -> int:
        """Run until cond() holds, pulsing `buttons` (on/off frames) meanwhile.
        Returns the frames it took; raises Timeout after `limit` frames."""
        start = self.frames
        pulse = mask(buttons)
        while not cond():
            if self.frames - start >= limit:
                raise Timeout(f"{what or getattr(cond, '__name__', 'condition')} not reached in {limit} frames "
                              f"(frame {self.frames}, {R.snapshot(self)})")
            phase = (self.frames - start) % (on + off)
            self.run(1, pulse if pulse and phase < on else 0)
        return self.frames - start

    # -- FF7 flow ---------------------------------------------------------
    def new_game(self, limit: int = 8000) -> int:
        """From power-on: through the logos and intro to the title, then NEW
        GAME. Repeats Up, Circle (skips the intro; starts a game from the
        title), then Cross (backs out of the memory card screen should Circle
        land on Continue) until the field id is set. Returns the frame."""
        start = self.frames
        self.run(max(0, TITLE_FRAMES - (self.frames - self.boot_frame)))
        while not self.field_id():
            if self.frames - start > limit:
                raise Timeout(f"New Game not started in {limit} frames ({R.snapshot(self)})")
            self.tap("up")
            self.tap("circle")
            for _ in range(30):
                self.run(10)
                if self.field_id():
                    return self.frames
            self.tap("cross")
        return self.frames

    def wait_field(self, field_id: int | None = None, limit: int = 15000, buttons: str | int | None = None) -> int:
        """Run until a field is up and idle (module field, no request pending),
        optionally a given field id."""
        def ready():
            return (self.u8(R.MODULE) == 7 and self.u8(R.REQUEST) == 0 and self.field_id() != 0
                    and (field_id is None or self.field_id() == field_id))
        return self.run_until(ready, limit, buttons, what=f"field {field_id if field_id is not None else 'any'}")

    def field_loop(self, limit: int = LOAD_LIMIT) -> int:
        """Run until the field's main loop makes a pass (R.FIELD_TICK changes)
        or the map raises a request; returns the frames it took. A field that
        wait_field() calls idle may still be reading its map's files: the pad
        does nothing until the loop runs (T185)."""
        tick, start = self.u8(R.FIELD_TICK), self.frames
        while self.u8(R.FIELD_TICK) == tick and self.u8(R.REQUEST) == 0:
            if self.frames - start >= limit:
                raise Timeout(f"field {self.field_id()}: its main loop did not run in {limit} frames "
                              f"(the map's files failed to load?) ({R.snapshot(self)})")
            self.run(1)
        return self.frames - start

    def warp(self, field_id: int, x: int, y: int, triangle: int, direction: int = 0,
             limit: int = 600, settle: int = 120) -> int:
        """Runtime warp: fill the field engine's jump request, wait for the
        new map, then `settle` frames for its fade-in. Only valid on a field
        with nothing pending.

        The request clears before the map's files are read, so with `settle`
        > 0 the warp also waits until the field's main loop runs and has run
        min(settle, FADE) frames: the map is on screen and takes the pad. A
        map whose files sit far apart on the disc loads slower (T185: ~50
        frames once the party models moved to its end); a fixed settle
        pressed △ into a map that was still loading. `self.last_load` is the
        frames from the request clearing to the loop's first pass (None with
        settle 0)."""
        if self.u8(R.MODULE) != 7 or self.u8(R.REQUEST) != 0:
            raise RuntimeError(f"warp needs an idle field ({R.snapshot(self)})")
        for addr, data in R.jump_request(field_id, x, y, triangle, direction):
            self.poke(addr, data)
        self.run(1)
        n = self.wait_field(field_id, limit)
        idle = self.frames
        self.last_load = None
        if settle > 0:
            self.last_load = self.field_loop()
            ran = self.frames
            self.run(max(idle + settle - self.frames, ran + min(settle, FADE) - self.frames, 0))
        return n + self.frames - idle + 1

    def battle(self, battle_id: int, settle: int = 600) -> int:
        """Start battle `battle_id` (scene * 4 + formation) from an idle field
        and run `settle` frames: the swirl (~100 frames), loading (~250, black),
        the camera intro; the party and enemies are on screen by ~600 frames
        (battle 300 on disc 1). The module byte keeps reading 7 (field) for an
        on-demand battle; the request byte stays 2 until it ends."""
        if self.u8(R.MODULE) != 7 or self.u8(R.REQUEST) != 0:
            raise RuntimeError(f"battle needs an idle field ({R.snapshot(self)})")
        for addr, data in R.battle_request(battle_id):
            self.poke(addr, data)
        self.run(settle)
        if self.u8(R.REQUEST) != 2 or self.brightness() < 10:
            raise Timeout(f"battle {battle_id} not on screen after {settle} frames ({R.snapshot(self)})")
        return settle

    # -- RAM --------------------------------------------------------------
    def ram(self) -> np.ndarray:
        return self.core.ram()

    def read(self, addr: int, n: int) -> bytes:
        o = addr & 0x1FFFFF
        return self.ram()[o:o + n].tobytes()

    def u8(self, addr: int) -> int:
        return int(self.ram()[addr & 0x1FFFFF])

    def u16(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 2), "little")

    def s16(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 2), "little", signed=True)

    def u32(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 4), "little")

    def poke(self, addr: int, data: bytes) -> None:
        o = addr & 0x1FFFFF
        self.ram()[o:o + len(data)] = np.frombuffer(data, dtype=np.uint8)

    def find(self, needle: bytes) -> list[int]:
        """Every RAM address (0x80xxxxxx) where `needle` occurs."""
        hay = self.ram().tobytes()
        out, i = [], hay.find(needle)
        while i >= 0:
            out.append(R.BASE + i)
            i = hay.find(needle, i + 1)
        return out

    def field_id(self) -> int:
        return self.u16(R.FIELD_ID)

    def state(self) -> dict:
        return R.snapshot(self)

    # -- sound ---------------------------------------------------------------
    def record(self) -> None:
        """Keep the sound the core makes from now on (it is dropped otherwise)."""
        self.core.audio.clear()
        self.recording = bytearray()

    def recorded(self, stop: bool = True) -> np.ndarray:
        """The sound since record(): int16 (samples, 2) at `sample_rate`."""
        pcm = np.frombuffer(bytes(self.recording or b""), "<i2").reshape(-1, 2).copy()
        if stop:
            self.recording = None
        return pcm

    @property
    def sample_rate(self) -> int:
        return int(round(self.info.sample_rate))

    def save_wav(self, path: str | Path, pcm: np.ndarray) -> Path:
        import wave
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(np.ascontiguousarray(pcm, "<i2").tobytes())
        return path

    # -- framebuffer and states --------------------------------------------
    def brightness(self) -> float:
        f = self.frame
        return float(f.mean()) if f is not None else 0.0

    def shot(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.frame is None:
            raise RuntimeError("no frame yet")
        Image.fromarray(self.frame).save(path)
        return path

    def vram(self) -> np.ndarray:
        """VRAM now, 512 rows x 1024 u16 (from a save state: fs7.emu.vram)."""
        from . import vram
        return vram.read(self)

    def save_state(self) -> bytes:
        return self.core.save_state()

    def load_state(self, blob: bytes) -> None:
        self.core.load_state(blob)


# -- step scripts ---------------------------------------------------------
STEP_HELP = """steps (run in order):
  newgame               logos, intro, title -> NEW GAME
  field[:ID]            run until a field (that field) is up and idle
  run:N[:BUTTONS]       run N frames holding BUTTONS (e.g. run:60:circle+up)
  tap:BUTTONS           press for 8 frames, release for 30
  until:EXPR:N[:BTNS]   run until the Python expression EXPR over m and R
                        (fs7.emu.ram) holds, at most N frames, pulsing BTNS
                        e.g. 'until:m.u16(R.GIL)>0:3000:circle'
  warp:ID:X:Y:TRI[:DIR] runtime warp (on an idle field)
  battle:ID[:FRAMES]    start battle ID (scene*4+formation, 300 = first fight)
                        on an idle field, then run FRAMES (default 600)
  shot:NAME             screenshot to OUTDIR/NAME.png
  state                 print module, field, request, story moment, gil
  save:NAME / load:NAME save or load OUTDIR/NAME.state (a state saved on the
                        title screen can't start a New Game after loading;
                        field states are fine)
"""


def run_steps(m: Machine, steps: list[str], outdir: Path, log=print) -> None:
    for step in steps:
        kind, _, rest = step.partition(":")
        t0 = m.frames
        if kind == "newgame":
            m.new_game()
        elif kind == "field":
            m.wait_field(int(rest) if rest else None)
        elif kind == "run":
            n, _, b = rest.partition(":")
            m.run(int(n), b or None)
        elif kind == "tap":
            m.tap(rest)
        elif kind == "until":
            parts = rest.split(":")
            expr, n, b = parts[0], int(parts[1]), (parts[2] if len(parts) > 2 else None)
            fn = eval(f"lambda: {expr}", {"m": m, "R": R})   # noqa: S307 (local test scripts)
            m.run_until(fn, n, b, what=expr)
        elif kind == "warp":
            m.warp(*[int(v) for v in rest.split(":")])
        elif kind == "battle":
            m.battle(*[int(v) for v in rest.split(":")])
        elif kind == "shot":
            log(f"  {m.shot(outdir / f'{rest}.png')}")
        elif kind == "state":
            log(f"  {json.dumps(m.state())}")
        elif kind == "save":
            (outdir / f"{rest}.state").write_bytes(m.save_state())
        elif kind == "load":
            m.load_state((outdir / f"{rest}.state").read_bytes())
        else:
            raise ValueError(f"unknown step {step!r}\n{STEP_HELP}")
        log(f"{step}: frame {m.frames} (+{m.frames - t0})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.emu.boot", description=(__doc__ or "").split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=STEP_HELP)
    p.add_argument("image", help="a .cue disc image")
    p.add_argument("steps", nargs="*")
    p.add_argument("--out", help="where shots and states go (default out/<branch>/shots)")
    p.add_argument("--core", help=f"libretro core (default build/cores/{CORE_NAME})")
    a = p.parse_args(argv)
    if a.out:
        outdir = Path(a.out)
    else:
        from ..tasks import channel
        outdir = config.OUT / channel() / "shots"
    outdir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with Machine(a.image, a.core) as m:
        print(f"{m.info.name} {m.info.version}: {a.image}")
        run_steps(m, a.steps, outdir)
        dt = time.time() - t
        print(f"{m.frames} frames in {dt:.1f}s ({m.frames / dt:.0f} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Streaming playtest server.

One emulator runs on this machine; any number of browsers connect over a
WebSocket. The server streams JPEG frames and 16-bit PCM audio, and takes
joypad input plus debug commands (pause/step/speed, save states, named test
scenes, warps, RAM peek/poke/watch/search).

    uv run fs7 play --host 127.0.0.1 --port 8470
    # then expose it on the tailnet with `tailscale serve` (see docs/PLAY.md)

Wire format, server -> browser: binary messages start with one type byte
(1 = JPEG frame, 2 = PCM s16le stereo), text messages are JSON.
Browser -> server: JSON only.

The scene library (fs7.play.library, T123): `{"cmd": "scene", "id":
"scenario:NAME/CASE" | "movie:NAME" | "warp:MAP[:ENTRY]" | "saved:DISC/ID",
"image": CUE, "leader": "tifa"}` loads the image if needed, then the
scene's state from the build's cache (out/scenario-cache/<build key>/),
building it on this core the first time; `{"cmd": "leader", "who": "tifa"}`
re-enters the current map with another party member as the field leader
(fs7.emu.leader, T087). A page opened as `/?build=main&scene=ID&leader=W`
asks to load that scene (docs/PLAY.md "Links").

The studio's Combat tab (fs7.studio.combat, T098) runs this server as a
worker on a local port and proxies it, and its other tabs link to it
through /play/ (fs7.studio.playlink): it sets a battle up with an inline
scenario (`{"cmd": "scenario", "data": {...}}`), turns on battle toggles
(`{"cmd": "toggles", "freeze": true, "immortal": true, "full_atb": false}`,
applied every frame while a battle is loaded) and reads the battle state
that the status message carries (`battle`: fs7.emu.battle.state).
"""

from __future__ import annotations

import asyncio
import io
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image

from .. import config
from ..emu import battle as B
from ..emu import leader as LD
from ..emu import ram as R
from . import library as LIB
from .storage import write_save
from ..emu.boot import CORE_NAME, core_path, fast_cd_options
from ..emu.libretro import BIT, Core, block_sigchld

STATIC = Path(__file__).parent / "static"
DEFAULT_CORE = core_path() or config.LOCAL / "cores" / CORE_NAME
RAM_BASE = 0x80000000
NAS_TIMEOUT = 15.0   # seconds before an API call reports the NAS as stuck


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "scene"


def disc_of(image: Path) -> int:
    m = re.search(r"disc(\d)", image.name)
    return int(m.group(1)) if m else 1


def ram_offset(addr: int) -> int:
    """Accept PS1 addresses (0x80xxxxxx / 0xA0xxxxxx / 0x00xxxxxx) or raw offsets."""
    return addr & 0x1FFFFF


class Client:
    def __init__(self, ws: web.WebSocketResponse):
        self.ws = ws
        self.quality = 75
        self.fps_div = 1
        self.audio = True
        self.video: bytes | None = None
        self.out: deque = deque(maxlen=64)
        self.wake = asyncio.Event()

    def push_video(self, data: bytes) -> None:
        self.video = data
        self.wake.set()

    def push(self, item) -> None:
        self.out.append(item)
        self.wake.set()

    async def pump(self) -> None:
        while not self.ws.closed:
            await self.wake.wait()
            self.wake.clear()
            try:
                while self.out:
                    item = self.out.popleft()
                    if isinstance(item, (bytes, bytearray)):
                        await self.ws.send_bytes(item)
                    else:
                        await self.ws.send_str(json.dumps(item))
                if self.video is not None:
                    frame, self.video = self.video, None
                    await self.ws.send_bytes(frame)
            except (ConnectionResetError, RuntimeError):
                return


class Session:
    """Owns the emulator thread. All core calls happen on that thread."""

    def __init__(self, core_path: Path, loop: asyncio.AbstractEventLoop):
        self.core_path = core_path
        self.loop = loop
        self.cmds: queue.Queue = queue.Queue()
        self.clients: set[Client] = set()
        self.core: Core | None = None
        self.image: Path | None = None
        self.paused = False
        self.speed = 1          # 1, 2, 4 or 0 for "as fast as possible"
        self.steps = 0
        self.macro: list[int] = []   # per-frame button masks, consumed first
        self.script = None           # generator yielding per-frame masks (new_game)
        self.buttons = 0
        self.watch: list[dict] = [{"addr": a, "size": n, "label": label} for label, a, n in R.WATCHES]
        self.search: dict | None = None
        self.fps = 0.0
        self.error = ""
        self.busy = ""
        self.stopping = False
        self.toggles: dict[str, bool] = {}   # battle toggles (fs7.emu.battle.TOGGLES), every frame in battle
        self.key: str | None = None          # build key of the loaded image (fs7.scenario.image_key)
        self.scene: dict | None = None       # the scene last loaded: id, title, cached, seconds
        self._attached = None                # a Machine over the core, for the fs7.emu.battle readers
        self.movie: dict | None = None       # the movie last asked for: id, name, frame, playing (reports)
        self.thread = threading.Thread(target=self._main, name="emulator", daemon=True)
        self.thread.start()

    # -- helpers called from asyncio --------------------------------------
    def send(self, cmd: dict) -> None:
        self.cmds.put(cmd)

    def broadcast(self, item) -> None:
        for c in list(self.clients):
            self.loop.call_soon_threadsafe(c.push, item)

    def reply(self, client: Client | None, item) -> None:
        if client is not None:
            self.loop.call_soon_threadsafe(client.push, item)

    # -- emulator thread --------------------------------------------------
    def stop(self) -> None:
        self.stopping = True
        self.thread.join(timeout=2)

    def _main(self) -> None:
        next_t = time.perf_counter()
        last_status = 0.0
        frames = 0
        fps_t = time.perf_counter()
        while not self.stopping:
            try:
                while True:
                    self._command(self.cmds.get_nowait())
            except queue.Empty:
                pass
            except Exception as e:  # report and keep serving
                self.error = f"{type(e).__name__}: {e}"
                self.broadcast({"type": "error", "message": self.error})
            now = time.perf_counter()
            if now - last_status > 0.25:
                last_status = now
                self._status()
                try:
                    self._track_movie()
                except Exception:   # noqa: BLE001 (a nicety for reports)
                    pass
            core = self.core
            if self.script is not None and not self.macro:
                try:
                    self.macro = next(self.script)
                except StopIteration:
                    self.script = None
                    self.broadcast({"type": "toast", "message": "New Game: in the field"})
            if core is None or (self.paused and not self.steps and not self.macro):
                time.sleep(0.01)
                next_t = time.perf_counter()
                continue
            fast = self.speed == 0 or bool(self.macro)
            n = 1 if self.steps else (self.speed or 1)
            deadline = time.perf_counter() + 1 / 60
            ran = 0
            while True:
                if self.macro:
                    core.buttons[0] = self.macro.pop(0)
                else:
                    core.buttons[0] = self.buttons
                core.run(1)
                if self.toggles:
                    self._toggle_frame()
                ran += 1
                if self.steps:
                    self.steps -= 1
                    break
                if fast:
                    if time.perf_counter() > deadline or (not self.macro and self.speed != 0):
                        break
                elif ran >= n:
                    break
            frames += ran
            audio = core.take_audio()
            if audio and self.speed == 1 and not fast and not self.paused:
                self._audio(audio)
            self._video()
            if time.perf_counter() - fps_t >= 1:
                self.fps = frames / (time.perf_counter() - fps_t)
                frames, fps_t = 0, time.perf_counter()
            if fast:
                next_t = time.perf_counter()
                continue
            next_t += 1 / (core.info.fps if core.info else 60)
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.25:
                next_t = time.perf_counter()

    def _audio(self, pcm: bytes) -> None:
        msg = b"\x02" + pcm
        for c in list(self.clients):
            if c.audio:
                self.loop.call_soon_threadsafe(c.push, msg)

    def _video(self) -> None:
        core = self.core
        if core is None or core.frame is None or not self.clients:
            return
        encoded: dict[int, bytes] = {}
        for c in list(self.clients):
            if core.frame_count % c.fps_div:
                continue
            q = c.quality
            if q not in encoded:
                buf = io.BytesIO()
                buf.write(b"\x01")
                Image.fromarray(core.frame).save(buf, "JPEG", quality=q)
                encoded[q] = buf.getvalue()
            self.loop.call_soon_threadsafe(c.push_video, encoded[q])

    def _game(self) -> dict | None:
        """FF7 state from RAM (fs7.emu.ram); `idle` = a field with nothing
        pending, the only time a runtime jump is safe."""
        core = self.core
        if core is None or not core.loaded or len(core.ram()) < 0x200000:
            return None
        ram = core.ram()
        u8 = lambda a: int(ram[a & 0x1FFFFF])                                         # noqa: E731
        u16 = lambda a: int.from_bytes(ram[a & 0x1FFFFF:(a & 0x1FFFFF) + 2].tobytes(), "little")  # noqa: E731
        module, request, field = u8(R.MODULE), u8(R.REQUEST), u16(R.FIELD_ID)
        on_field = u16(R.FIELD_SCRIPT) == R.FIELD_MAGIC        # 0 while a battle is loaded
        name = R.MODULES.get(module, module)
        if module == 7 and field and not on_field and request in (0, 2):
            name = "battle"
        return {"field": field, "module": name, "request": R.REQUESTS.get(request, request),
                "moment": u16(R.GAME_MOMENT), "idle": module == 7 and request == 0 and field != 0 and on_field}

    def _machine(self):
        from ..emu.boot import Machine
        if self._attached is None or self._attached.core is not self.core:
            self._attached = Machine.attach(self.core, self.image or "")
        return self._attached

    def _toggle_frame(self) -> None:
        m = self._machine()
        if B.loaded(m):
            for name, on in self.toggles.items():
                if on:
                    B.TOGGLES[name](m)

    def _battle(self) -> dict | None:
        core = self.core
        if core is None or not core.loaded or len(core.ram()) < 0x200000:
            return None
        try:
            return B.state(self._machine())
        except Exception:   # a half-loaded battle: report nothing rather than garbage
            return None

    def _player(self) -> dict | None:
        core = self.core
        if core is None or not core.loaded or len(core.ram()) < 0x200000:
            return None
        try:
            return LD.player(self._machine())
        except Exception:
            return None

    def _status(self) -> None:
        if not self.clients:
            return
        watch = []
        if self.core is not None and self.core.loaded:
            ram = self.core.ram()
            for w in self.watch:
                o = ram_offset(w["addr"])
                raw = ram[o:o + w["size"]].tobytes()
                watch.append({**w, "value": int.from_bytes(raw, "little") if raw else None})
        self.broadcast({
            "type": "status",
            "image": str(self.image) if self.image else None,
            "disc": disc_of(self.image) if self.image else None,
            "core": f"{self.core.info.name} {self.core.info.version}" if self.core and self.core.info else None,
            "paused": self.paused, "speed": self.speed, "fps": round(self.fps, 1),
            "frame": self.core.frame_count if self.core else 0,
            "macro": len(self.macro) + (1 if self.script else 0), "busy": self.busy, "error": self.error,
            "watch": watch, "game": self._game(), "battle": self._battle(), "player": self._player(),
            "buttons": self.buttons, "key": self.key, "build": build_name(self.image), "scene": self.scene,
            "toggles": {k: v for k, v in self.toggles.items() if v},
            "search": None if not self.search else {"count": int(self.search["mask"].sum()),
                                                   "width": self.search["width"]},
        })

    def _ensure_core(self) -> Core:
        if self.core is None:
            if not self.core_path.exists():
                raise FileNotFoundError(f"no emulator core at {self.core_path} (see docs/PLAY.md)")
            (config.WORK / "saves").mkdir(parents=True, exist_ok=True)
            # fast loading (T490): FF7's loads at 8x with instant seeks, movies and XA in real time
            self.core = Core(self.core_path, config.BIOS, config.WORK / "saves", fast_cd_options())
        return self.core

    def _command(self, cmd: dict) -> None:
        kind = cmd["cmd"]
        client = cmd.get("client")
        core = self.core
        if kind == "load":
            image = Path(cmd["image"])
            if not LIB.allowed_image(image):
                raise ValueError(f"not a build or disc image: {image}")
            c = self._ensure_core()
            c.load(image)
            self.image = image
            self.key = LIB.image_key_or_none(image)
            self.scene, self.movie = None, None
            self.paused = False
            self.error = ""
            self.macro, self.script = [], None
            c.ram()[ram_offset(R.FIELD_ID):ram_offset(R.FIELD_ID) + 2] = 0   # see fs7.emu.boot.Machine.load
            self.broadcast({"type": "loaded", "image": str(image), "disc": disc_of(image)})
        elif kind == "input":
            self.buttons = int(cmd["buttons"]) & 0xFFFF
        elif kind == "pause":
            self.paused = bool(cmd.get("value", not self.paused))
        elif kind == "step":
            self.paused = True
            self.steps += max(1, int(cmd.get("frames", 1)))
        elif kind == "speed":
            self.speed = int(cmd["value"])
        elif kind == "reset" and core:
            core.reset()
            self.macro, self.script = [], None
            core.ram()[ram_offset(R.FIELD_ID):ram_offset(R.FIELD_ID) + 2] = 0
        elif kind == "new_game" and core:
            self.script = self._new_game()
        elif kind == "jump" and core:
            self._jump(int(cmd["field"]), int(cmd["x"]), int(cmd["y"]), int(cmd["triangle"]),
                       int(cmd.get("direction", 0)))
        elif kind == "macro":
            # pulse one button: `on` frames pressed, `off` released, for `frames` total
            mask = int(cmd["buttons"])
            on, off, total = int(cmd.get("on", 4)), int(cmd.get("off", 20)), int(cmd["frames"])
            seq = ([mask] * on + [0] * off) * (total // (on + off) + 1)
            self.macro = seq[:total]
        elif kind == "save_scene" and core:
            sid = self._save_scene(cmd["name"], cmd.get("note", ""), cmd.get("who", ""))
            self.reply(client, {"type": "scenes_changed"})
            self.reply(client, {"type": "saved", "id": f"saved:{disc_of(self.image)}/{sid}",
                                "build": build_name(self.image), "disc": disc_of(self.image)})
        elif kind == "load_scene" and core:
            path = self._scene_dir() / f"{cmd['id']}.state"
            core.load_state(path.read_bytes())
            self.steps, self.macro = 0, []
            self.broadcast({"type": "toast", "message": f"loaded scene {cmd['id']}"})
        elif kind == "delete_scene":
            for ext in (".state", ".json", ".jpg"):
                (self._scene_dir() / f"{cmd['id']}{ext}").unlink(missing_ok=True)
            self.reply(client, {"type": "scenes_changed"})
        elif kind == "quick_save" and core:
            write_save(self._quick_path(int(cmd["slot"])), core.save_state())
            self.broadcast({"type": "toast", "message": f"saved slot {cmd['slot']}"})
        elif kind == "quick_load" and core:
            path = self._quick_path(int(cmd["slot"]))
            if path.exists():
                core.load_state(path.read_bytes())
                self.steps, self.macro = 0, []
            else:
                self.reply(client, {"type": "toast", "message": "This quick slot is empty on this build."})
        elif kind == "screenshot" and core and core.frame is not None:
            shots = config.WORK / "shots"
            shots.mkdir(parents=True, exist_ok=True)
            path = shots / f"{time.strftime('%Y%m%d-%H%M%S')}-f{core.frame_count}.png"
            Image.fromarray(core.frame).save(path)
            self.reply(client, {"type": "screenshot", "url": f"shots/{path.name}"})
        elif kind == "peek" and core:
            o = ram_offset(int(cmd["addr"]))
            n = max(1, min(int(cmd.get("len", 256)), 4096))
            data = core.ram()[o:o + n].tobytes()
            self.reply(client, {"type": "peek", "addr": RAM_BASE + o, "hex": data.hex()})
        elif kind == "poke" and core:
            o = ram_offset(int(cmd["addr"]))
            data = bytes.fromhex(cmd["hex"])
            core.ram()[o:o + len(data)] = np.frombuffer(data, dtype=np.uint8)
        elif kind == "watch":
            self.watch = [{"addr": int(w["addr"]), "size": int(w.get("size", 2)), "label": w.get("label", "")}
                          for w in cmd["items"]][:32]
        elif kind == "search_start" and core:
            width = int(cmd.get("width", 2))
            snap = self._typed(core.ram(), width).copy()
            self.search = {"width": width, "prev": snap, "mask": np.ones(len(snap), dtype=bool)}
            self.reply(client, self._search_result())
        elif kind == "search_filter" and core and self.search:
            cur = self._typed(core.ram(), self.search["width"]).copy()
            prev = self.search["prev"]
            op = cmd["op"]
            value = int(cmd.get("value", 0))
            cond = {"eq": cur == value, "changed": cur != prev, "same": cur == prev,
                    "up": cur > prev, "down": cur < prev}[op]
            self.search["mask"] &= cond
            self.search["prev"] = cur
            self.reply(client, self._search_result())
        elif kind == "option" and core:
            core.set_option(cmd["key"], cmd["value"])
        elif kind == "warp":
            self._warp(cmd["spec"])
        elif kind == "scenario":
            self._scenario(cmd.get("name") or "studio", cmd.get("case") or "", cmd.get("steps"), cmd.get("data"))
        elif kind == "toggles":
            for name in B.TOGGLES:
                if name in cmd:
                    self.toggles[name] = bool(cmd[name])
        elif kind == "scene":
            self._scene(cmd["id"], cmd.get("image"), cmd.get("leader"), bool(cmd.get("rebuild")))
        elif kind == "leader" and core:
            self._leader(cmd["who"])
        elif kind == "report" and core:
            rec = self._report(str(cmd.get("note", ""))[:4000], str(cmd.get("who", ""))[:80])
            self.reply(client, {"type": "reported", "id": rec["id"], "path": f"work/playtest/{rec['id']}/",
                                "movie": rec.get("movie")})

    def _new_game(self):
        """Per-frame masks from power-on to NEW GAME, at max speed: the same
        steps as fs7.emu.boot.Machine.new_game (Up, Circle; Cross backs out
        of the memory card screen), until the field id is set."""
        up, circle, cross = BIT["up"], BIT["a"], BIT["b"]   # BIT holds masks
        field = lambda: self._game() and self._game()["field"]   # noqa: E731
        for _ in range(200):
            if field():
                return
            yield [up] * 8 + [0] * 30 + [circle] * 8 + [0] * 30
            for _ in range(30):
                if field():
                    return
                yield [0] * 10
            yield [cross] * 8 + [0] * 30

    def _jump(self, field: int, x: int, y: int, triangle: int, direction: int) -> None:
        """Runtime warp: fill the field engine's jump request (docs/FORMATS.md
        "RAM map"). Refused unless a field is up with nothing pending."""
        game = self._game()
        if not game or not game["idle"]:
            raise RuntimeError("jump needs a field with nothing pending (not a battle, menu or movie)")
        ram = self.core.ram()
        for addr, data in R.jump_request(field, x, y, triangle, direction):
            o = ram_offset(addr)
            ram[o:o + len(data)] = np.frombuffer(data, dtype=np.uint8)
        self.broadcast({"type": "toast", "message": f"jump to field {field}"})

    @staticmethod
    def _typed(ram: np.ndarray, width: int) -> np.ndarray:
        n = len(ram) // width * width
        return ram[:n].view({1: np.uint8, 2: np.uint16, 4: np.uint32}[width])

    def _search_result(self) -> dict:
        s = self.search
        idx = np.flatnonzero(s["mask"])[:64]
        return {"type": "search", "count": int(s["mask"].sum()), "width": s["width"],
                "hits": [{"addr": RAM_BASE + int(i) * s["width"], "value": int(s["prev"][i])} for i in idx]}

    def _quick_path(self, slot: int) -> Path:
        # Builds with synthetic images in tests may have no manifest or companion .bin.
        key = self.key or hashlib.sha256(str(self.image.resolve()).encode()).hexdigest()[:16]
        folder = config.WORK / "play-quick" / key
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"slot-{slot}.state"

    def _scene_dir(self) -> Path:
        d = config.WORK / "scenes" / f"disc{disc_of(self.image) if self.image else 1}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _save_scene(self, name: str, note: str, who: str = "") -> str:
        core = self.core
        sid = slug(name)
        d = self._scene_dir()
        base = sid
        suffix = 1
        state = core.save_state()
        while True:
            try:
                write_save(d / f"{sid}.state", state, replace=False)
                break
            except FileExistsError:
                suffix += 1
                sid = f"{base}-{suffix}"
        try:
            if core.frame is not None:
                img = Image.fromarray(core.frame)
                img.thumbnail((160, 120))
                thumb = io.BytesIO()
                img.save(thumb, format="JPEG", quality=80)
                write_save(d / f"{sid}.jpg", thumb.getvalue())
            game, player = self._game() or {}, self._player() or {}
            meta = json.dumps({
                "id": sid, "name": name, "note": note, "image": str(self.image), "build": build_name(self.image),
                "key": self.key, "who": who, "field": game.get("field"), "module": game.get("module"),
                "leader": player.get("char"), "scene": (self.scene or {}).get("id"),
                "created": time.strftime("%Y-%m-%d %H:%M"), "frame": core.frame_count}).encode()
            write_save(d / f"{sid}.json", meta)
        except BaseException:
            for ext in (".state", ".jpg", ".json"):
                (d / f"{sid}{ext}").unlink(missing_ok=True)
            raise
        return sid

    def _scenario(self, name: str, case: str, steps: int | None, data: dict | None = None) -> None:
        """Set the game up like a test scenario (tests/scenarios/NAME.toml, or
        `data`, the same tables inline): its start (cached per build) and
        party setup, then its first `steps` steps (default: the file's
        play_from, else none), and hand the pad back. The battle step's
        toggles (freeze, immortal, full_atb) stay on as session toggles.
        Runs on the emulator thread; the loaded image is used."""
        from .. import scenario as SC
        from ..emu import names as N
        from ..emu.boot import Machine
        if self.image is None:
            raise RuntimeError("load a build first")
        s = SC.from_data(name, data) if data is not None else SC.load(name)
        cases = dict(SC.case_list(s, self.image))
        if case not in cases:
            case = next(iter(cases))
        if steps is None:
            steps = int(s.data.get("play_from", 0))
        self.busy = f"scenario {name}{'/' + case if case else ''}…"
        self.paused, self.macro, self.script = False, [], None
        self._status()
        try:
            m = Machine.attach(self._ensure_core(), self.image)
            outdir = config.WORK / "shots" / "scenarios"
            outdir.mkdir(parents=True, exist_ok=True)
            res = SC.run_case(m, self.image, s, case, cases[case], outdir, N.load(str(self.image)), until=steps,
                              log=lambda msg: None, checks=False)
            m.hooks.clear()
            self.image = m.image
            ran = [st for st in s.data.get("step", [])[:steps] if isinstance(st, dict) and "battle" in st]
            self.toggles = {t: True for st in ran for t in B.TOGGLES if st.get(t)}
        finally:
            self.busy = ""
        if res.error:
            raise RuntimeError(f"scenario {name}: {res.error}")
        self.broadcast({"type": "toast", "message": f"{s.title}{' / ' + case if case else ''}: your turn"})

    def _scene(self, scene_id: str, image: str | None = None, leader=None, rebuild: bool = False) -> None:
        """Load a library scene (fs7.play.library): the build's cached state,
        else build it here (busy meanwhile) and cache it. A warp on an idle
        field is a runtime jump instead (instant). Then the leader, if asked."""
        kind, rest = LIB.parse_id(scene_id)
        if image and (self.image is None or Path(image).resolve() != self.image.resolve()):
            self._command({"cmd": "load", "image": image})
        if self.image is None:
            raise RuntimeError("load a build first")
        game = self._game()
        if kind == "warp" and game and game["idle"] and leader in (None, ""):
            self._jump(*LIB.warp_target(rest, disc_of(self.image)))
            self.scene = {"id": scene_id, "title": f"warp {rest}", "cached": True, "seconds": 0}
            self.broadcast({"type": "scene_loaded", **self.scene})
            return
        t0 = time.time()
        self.movie = None
        lead = leader if leader not in (None, "") else None
        once = kind in ("saved", "report")
        hit = None if rebuild or once else (lead and LIB.cached(self.image, scene_id, lead)) or None
        if hit:
            lead = None                     # cached with them leading already (the Playtest tour's leads)
        elif not rebuild and not once:
            hit = LIB.cached(self.image, scene_id)
        self.paused, self.macro, self.script, self.steps = False, [], None, 0
        if hit:
            state, info = hit
            self.core.load_state(state)
            cached = True
        else:
            self.busy = f"building scene {scene_id} (first time on this build)…"
            self._status()
            bake = lead if kind == "warp" else None      # a warp takes its leader before the jump
            try:
                m = self._machine()
                state, info, frame = LIB.build_state(m, self.image, scene_id, leader=bake)
                self.image = m.image
                m.hooks.clear()
                if not once:
                    LIB.store(self.image, scene_id, state, info, frame, leader=bake)
            except Exception as e:
                if not once:
                    LIB.store_error(self.image, scene_id, f"{type(e).__name__}: {e}", leader=bake)
                raise
            finally:
                self.busy = ""
            if bake:
                lead = None
            cached = False
        self.toggles = dict(info.get("toggles") or {})
        self.scene = {"id": scene_id, "title": info.get("title", scene_id), "cached": cached,
                      "seconds": round(time.time() - t0, 2)}
        self.broadcast({"type": "toast", "message": f"{self.scene['title']}: "
                        + ("from the cache" if cached else f"built in {self.scene['seconds']} s") + ", your turn"})
        self.broadcast({"type": "scene_loaded", **self.scene})
        if lead:
            try:
                self._leader(lead)
            except Exception as e:   # the scene stays; say why the leader didn't change
                self.broadcast({"type": "error", "message": f"leader: {e}"})

    def _report(self, note: str, who: str = "") -> dict:
        """A playtest report (fs7.play.report): the state, the frame, the note and where it was."""
        from . import report as RP
        core = self.core
        game, player = self._game() or {}, self._player() or {}
        disc = disc_of(self.image) if self.image else None
        names = field_names(disc) if disc else {}
        facts = {"build": build_name(self.image), "disc": disc, "key": self.key, **RP.build_facts(self.image),
                 "scene_id": (self.scene or {}).get("id"), "scene": (self.scene or {}).get("title"),
                 "field": game.get("field"), "map": names.get(game.get("field")), "module": game.get("module"),
                 "request": game.get("request"), "moment": game.get("moment"), "leader": player.get("char"),
                 "frame": core.frame_count, "battle": bool(self._battle()) if game.get("module") == "battle" else False}
        mv = self.movie
        scene = (self.scene or {}).get("id") or ""
        if mv and (mv["playing"] or time.time() - mv["seen"] < 120):
            facts["movie"] = (RP.movie_link(mv["name"], mv["frame"]) or {"name": None, "frame": mv["frame"]}) \
                | {"playing": mv["playing"], "id": mv["id"]}
        elif scene.startswith("movie:"):
            facts["movie"] = RP.movie_link(scene[6:].upper(), None) | {"playing": False,
                                                                         "before": "the scene starts a few seconds before it"}
        rec = RP.save(core.save_state(), core.frame, note, facts, who=who)
        self.broadcast({"type": "toast", "message": f"report saved: work/playtest/{rec['id']}/"})
        return rec

    def _track_movie(self) -> None:
        """Which movie plays, and its frame (the report names them): the last movie id the field asked
        for, playing while the frame counter MVIEF reads moves."""
        core = self.core
        if core is None or not core.loaded or len(core.ram()) < 0x200000:
            return
        ram = core.ram()
        u8 = lambda a: int(ram[a & 0x1FFFFF])                                         # noqa: E731
        u16 = lambda a: int.from_bytes(ram[a & 0x1FFFFF:(a & 0x1FFFFF) + 2].tobytes(), "little")  # noqa: E731
        now = time.time()
        mv = self.movie
        if u8(R.REQUEST) in (3, 4):
            mid = u16(R.REQUEST_ARG)
            if not mv or mv["id"] != mid or now - mv["seen"] > 5:
                mv = self.movie = {"id": mid, "name": movie_name(disc_of(self.image) if self.image else 1, mid),
                                   "frame": 0, "playing": False, "seen": now, "moved": now}
        if mv:
            f = u16(R.MOVIE_FRAME)
            if f != mv["frame"]:
                mv["frame"], mv["moved"], mv["seen"] = f, now, now
            mv["playing"] = now - mv["moved"] < 0.6

    def _leader(self, who) -> None:
        """Re-enter this map at the player's spot with `who` leading (T087)."""
        m = self._machine()
        c = LD.char_id(who, self.image)
        name = LD.CHARACTERS[c] if c < 9 else str(c)
        game = self._game()
        if not game or not game["idle"]:
            raise RuntimeError("the leader can change on a field with nothing pending (not in a battle, menu or movie)")
        if c not in LD.map_leaders(m.field_id()):
            raise RuntimeError(f"{name} has no player entity on this map (fs7 scenes lists each map's leaders; "
                               f"every one walks Wall Market's item shop, MKT_IA)")
        pokes = LD.rejoin(m)
        LD.set_leader(m, c)
        for addr, data in pokes:
            m.poke(addr, data)
        self.broadcast({"type": "toast", "message": f"{name} leads (the map reloads)"})

    def _warp(self, spec: str) -> None:
        """Clone the current image (APFS, no space) and patch New Game to jump."""
        from ..build import apply_variant
        from ..preview.ingame import local_copy, unpin
        if self.image is None:
            raise RuntimeError("load a disc image first")
        self.busy = f"building {spec}…"
        self._status()
        try:
            source = self.image.with_suffix(".bin")
            play = config.SCRATCH / "play"
            play.mkdir(parents=True, exist_ok=True)
            if source.is_relative_to(play):    # already a variant: warp from the build it was made from
                base = config.LOCAL / "try" / (re.sub(r"-(warp|debug-room).*", "", source.stem) + ".bin")
                if not base.exists():
                    raise RuntimeError("this variant's build has left the local cache: load the build again")
            else:
                # the build's local copy is the shared, capped base cache (fs7.preview.ingame.local_copy,
                # pinned while this server uses it); variants clone it
                base = local_copy(source)
                last = getattr(self, "warp_base", None)
                if last is not None and last != base:
                    unpin(last)
                self.warp_base = base
            target = play / f"{base.stem}-{slug(spec)}.bin"
            for old in play.glob("*.bin"):     # one variant at a time (and no pre-T203 full copies)
                if old != target:
                    old.unlink()
                    old.with_suffix(".cue").unlink(missing_ok=True)
            apply_variant(base, target, spec, log=lambda m: self.broadcast({"type": "toast", "message": m}))
            self._command({"cmd": "load", "image": str(target.with_suffix(".cue"))})
            self.script = self._new_game()
            self.broadcast({"type": "toast", "message": f"{spec}: booting to New Game"})
        finally:
            self.busy = ""


def images() -> list[dict]:
    out = []
    for folder, kind in ((config.OUT, "build"), (config.WORK / "disc", "original")):
        if folder.exists():
            for cue in sorted(folder.rglob("*.cue")):   # builds live in out/<branch>/
                if cue.name.startswith("._"):   # macOS AppleDouble files on the NAS
                    continue
                meta = cue.with_suffix(".json")
                built = json.loads(meta.read_text()).get("built") if meta.exists() else None
                rel = cue.relative_to(folder).with_suffix("")
                out.append({"path": str(cue), "name": str(rel), "kind": kind, "built": built,
                            "disc": disc_of(cue)})
    return out


def build_name(image: Path | None) -> str | None:
    """out/<name>/x.cue -> name (main, task-T123, ...); original discs -> original."""
    if image is None:
        return None
    p = Path(image)
    try:
        rel = p.resolve().parent.relative_to(config.OUT.resolve())
        return str(rel) if str(rel) != "." else "out"
    except ValueError:
        return "original" if p.name.startswith("ff7-") else p.parent.name


class Warmer:
    """One `python -m fs7.play.library warm` worker at a time (its own
    emulator process), so a whole build's scenes cache while you play."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.image: str | None = None
        self.log = config.SCRATCH / "play-warm.log"
        self.started = 0.0

    def start(self, image: str, tour: str | None = None) -> dict:
        """Warm `image`'s scene library, or with `tour` (a build name) that build's Playtest tour."""
        if self.running:
            return self.state()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        argv = ["-m", "fs7.play.tour", "warm", "--build", tour] if tour else \
            ["-m", "fs7.play.library", "warm", "--image", image]
        with open(self.log, "wb") as f:
            self.proc = subprocess.Popen([sys.executable, *argv],
                                         stdout=f, stderr=subprocess.STDOUT, cwd=str(config.ROOT))
        self.image, self.started, self.tour = image, time.time(), tour
        return self.state()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def state(self) -> dict:
        tail = self.log.read_text(errors="replace").splitlines()[-6:] if self.log.exists() else []
        return {"running": self.running, "image": self.image, "tour": getattr(self, "tour", None), "log": tail,
                "seconds": round(time.time() - self.started, 1) if self.started else None,
                "exit": None if self.proc is None or self.running else self.proc.returncode}

    def stop(self) -> None:
        if self.running:
            self.proc.terminate()


def scenes_for(disc: int) -> list[dict]:
    d = config.WORK / "scenes" / f"disc{disc}"
    if not d.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json")) if not p.name.startswith("._")]


def warps_for(disc: int) -> list[dict]:
    path = config.WORK / f"scenes-disc{disc}.json"
    if not path.exists():
        from ..cli import main as cli
        cli(["scenes", "--disc", str(disc)])
    data = json.loads(path.read_text())
    if data["fields"] and "leaders" not in data["fields"][0]:     # made before T010/T087: refresh
        from ..cli import main as cli
        cli(["scenes", "--disc", str(disc)])
        data = json.loads(path.read_text())
    return [{"id": f["id"], "name": f["name"], "entries": len(f["entries"]),
             "from": sorted({e["source"] for e in f["entries"] if e["source"]})[:4],
             "kinds": sorted({e.get("kind", "mapjump") for e in f["entries"]}),
             "leaders": f.get("leaders", []),
             "entry": {k: f["entries"][0][k] for k in ("x", "y", "triangle", "direction")}}
            for f in data["fields"] if f["entries"]]


def movie_name(disc: int, movie_id: int) -> str | None:
    """The movie a field's movie id means on that disc (fs7 movie hooks' tables)."""
    try:
        for row in LIB._movie_data()["tables"].get(str(disc), []):
            if row["id"] == movie_id:
                return row.get("name")
    except Exception:   # noqa: BLE001
        return None
    return None


def field_names(disc: int) -> dict[int, str]:
    path = config.WORK / f"scenes-disc{disc}.json"
    if not path.exists():
        return {}
    return {f["id"]: f["name"] for f in json.loads(path.read_text())["fields"]}


def scenarios() -> list[dict]:
    """Scenario files the Scenes tab offers (name, title, cases, play_from)."""
    from .. import scenario as SC
    out = []
    for n in SC.names():
        try:
            s = SC.load(n)
            cases = [c for c, _ in SC.case_list(s, None)]
        except Exception as e:   # a broken file shows up with its error
            out.append({"name": n, "title": f"{n} (error: {e})", "cases": [], "play_from": 0})
            continue
        out.append({"name": n, "title": s.title, "cases": cases, "play_from": int(s.data.get("play_from", 0)),
                    "steps": len(s.data.get("step", []))})
    return out


SESSION_KEY = web.AppKey("session", Session)
WARMER_KEY = web.AppKey("warmer", Warmer)


def make_app(core_path: Path) -> web.Application:
    app = web.Application()

    async def on_startup(app):
        app[SESSION_KEY] = Session(core_path, asyncio.get_running_loop())
        app[WARMER_KEY] = Warmer()

    async def on_cleanup(app):
        app[SESSION_KEY].stop()
        app[WARMER_KEY].stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    async def index(request):
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    async def off_loop(fn, *args):
        """Run NAS-touching work in a thread with a timeout, so a stuck NFS
        mount can't freeze the event loop (and every stream with it)."""
        try:
            return await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, fn, *args), NAS_TIMEOUT)
        except asyncio.TimeoutError:
            raise web.HTTPServiceUnavailable(text=json.dumps({"error": "NAS not responding (work/ and out/ live there)"}),
                                             content_type="application/json")

    async def api_images(request):
        return web.json_response(await off_loop(images))

    async def api_scenes(request):
        disc = int(request.query.get("disc", 1))
        scenes, warps, names = await off_loop(lambda: (scenes_for(disc), warps_for(disc), field_names(disc)))
        return web.json_response({"scenes": scenes, "warps": warps, "fields": names})

    async def api_scenarios(request):
        return web.json_response(await off_loop(scenarios))

    async def api_builds(request):
        return web.json_response(await off_loop(LIB.builds, request.query.get("build")))

    async def api_library(request):
        image = request.query.get("image")
        if not image:
            build, disc = request.query.get("build", "main"), int(request.query.get("disc", 1))
            try:
                image = str(await off_loop(LIB.resolve_build, build, disc))
            except LIB.SceneError as e:
                return web.json_response({"error": str(e)}, status=404)
        if not LIB.allowed_image(image):
            return web.json_response({"error": "not a build or disc image"}, status=400)
        try:
            return web.json_response(await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, LIB.library, Path(image)), 60))
        except asyncio.TimeoutError:
            return web.json_response({"error": "NAS not responding"}, status=503)

    async def api_warm(request):
        warmer: Warmer = request.app[WARMER_KEY]
        if request.method == "POST":
            body = await request.json()
            image = body.get("image") or ""
            if not LIB.allowed_image(image):
                return web.json_response({"error": "not a build or disc image"}, status=400)
            return web.json_response(warmer.start(image))
        if request.method == "DELETE":
            warmer.stop()
        return web.json_response(warmer.state())

    async def api_tour(request):
        """The Playtest tour of a build (fs7.play.tour): entries in order, ready or not, and why not."""
        from . import tour as TOUR
        build = request.query.get("build", "main")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", build):
            return web.json_response({"error": "bad build name"}, status=400)
        try:
            return web.json_response(await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, TOUR.tour, build), 60))
        except asyncio.TimeoutError:
            return web.json_response({"error": "NAS not responding"}, status=503)

    async def api_tour_warm(request):
        warmer: Warmer = request.app[WARMER_KEY]
        body = await request.json()
        build = str(body.get("build") or "main")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", build):
            return web.json_response({"error": "bad build name"}, status=400)
        return web.json_response(warmer.start("", tour=build))

    async def scene_state(request):
        """A saved scene's .state, to download or attach to a task."""
        disc, sid = request.match_info["disc"], request.match_info["id"]
        path = config.WORK / "scenes" / f"disc{disc}" / f"{slug(sid)}.state"
        if not disc.isdigit() or not await off_loop(path.exists):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Disposition": f'attachment; filename="fs7-disc{disc}-{slug(sid)}.state"'})

    async def cache_thumb(request):
        key, name = request.match_info["key"], request.match_info["name"]   # name may end -full (the tour)
        if not re.fullmatch(r"[0-9a-f]{16}", key) or not re.fullmatch(r"scene-[a-z0-9-]+", name):
            raise web.HTTPBadRequest()
        from ..scenario import CACHE
        path = CACHE / key / f"{name}.jpg"
        if not await off_loop(path.exists):
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def scene_thumb(request):
        disc, sid = request.match_info["disc"], request.match_info["id"]
        path = config.WORK / "scenes" / f"disc{disc}" / f"{slug(sid)}.jpg"
        if not await off_loop(path.exists):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def shot(request):
        path = config.WORK / "shots" / Path(request.match_info["name"]).name
        if not await off_loop(path.exists):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def ws_handler(request):
        session: Session = request.app[SESSION_KEY]
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        client = Client(ws)
        session.clients.add(client)
        pump = asyncio.create_task(client.pump())
        session.send({"cmd": "noop"})
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                t = data.pop("type", "cmd")
                if t == "client":   # per-viewer stream settings
                    client.quality = max(20, min(int(data.get("quality", client.quality)), 95))
                    client.fps_div = max(1, int(data.get("fps_div", client.fps_div)))
                    client.audio = bool(data.get("audio", client.audio))
                    continue
                data["client"] = client
                session.send(data)
        finally:
            session.clients.discard(client)
            pump.cancel()
        return ws

    app.router.add_get("/", index)
    app.router.add_get("/api/images", api_images)
    app.router.add_get("/api/scenes", api_scenes)
    app.router.add_get("/api/scenarios", api_scenarios)
    app.router.add_get("/api/builds", api_builds)
    app.router.add_get("/api/library", api_library)
    app.router.add_route("*", "/api/library/warm", api_warm)
    app.router.add_get("/api/tour", api_tour)
    from .report import add_route as report_route
    report_route(app)                                    # POST /api/report (fs7.play.report: any client)
    app.router.add_post("/api/tour/warm", api_tour_warm)
    app.router.add_get("/scenes/{disc}/{id}.state", scene_state)
    app.router.add_get("/cache/{key}/{name}.jpg", cache_thumb)
    app.router.add_get("/scenes/{disc}/{id}.jpg", scene_thumb)
    app.router.add_get("/shots/{name}", shot)
    app.router.add_get("/ws", ws_handler)
    app.router.add_static("/static/", STATIC)
    return app


def main(host: str = "127.0.0.1", port: int = 8470, core: str | None = None) -> None:
    block_sigchld()   # before any thread starts (fs7.emu.libretro: the fallback for cores from before T133)
    path = Path(core).expanduser() if core else DEFAULT_CORE
    print(f"fs7 play: http://{host}:{port}/ (core: {path})")
    web.run_app(make_app(path), host=host, port=port, print=None, shutdown_timeout=5)
    # SIGTERM / Ctrl-C: run_app has stopped the site, the emulator thread and
    # the warmer (on_cleanup). Leave now: a normal interpreter exit joins every
    # executor thread first, and off_loop's NAS work (a tour listing, a scene
    # build) keeps running after its request timed out, queued behind each
    # other: the server sat at 300% CPU for minutes after SIGTERM (T481).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

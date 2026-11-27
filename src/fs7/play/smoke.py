"""End-to-end smoke test of playing in the browser, without a browser: build
disc 1, start a play server on a free local port, load the build, load a
scene from the library, send input, receive frames, switch the field
leader, save the moment and load it back, New Game from power-on; then the
last viewer starts a battle, falls behind and drops off the network, tmux
resizes the server's window, and the server must still stream to the next
viewer (T133). `make play-smoke`; report and a frame in out/<branch>/smoke/.

    uv run python -m fs7.play.smoke                  # builds first (~80 s)
    uv run python -m fs7.play.smoke --no-build       # this branch's existing build
    uv run python -m fs7.play.smoke --cold           # also rebuild the scene's cached state

It speaks the page's own WebSocket protocol (fs7.play.server), so a pass
means the server, the scene cache, the emulator and the stream work
together; the page itself is checked by fs7.play.uicheck (Playwright).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

from .. import config

SCENE = "scenario:scenes-chapter-1/reactor-bridge"   # MD1_1: Cloud leads, Barret can
LEADER = "barret"
RIGHT = 1 << 7          # MD1_1: left leads through the gateway to MD1STIN within a second


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Fail(AssertionError):
    pass


async def drop_viewer(ws, stall: float = 3.0) -> None:
    """Leave like a phone that falls behind and then loses the network: stop
    reading for `stall` seconds (the server's send buffer fills up), then
    reset the TCP connection without a WebSocket close. The server's next
    write to it fails with EPIPE and raises SIGPIPE, every time (T133: with a
    core from before T133 that stopped the server)."""
    await asyncio.sleep(stall)
    ws.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    ws._response.connection.transport.abort()    # aiohttp has no public abort for a client WebSocket


def stop_server(proc: subprocess.Popen) -> None:
    """End a play server, also one a signal stopped. With a core from before
    T133 the server is traced by us, its parent: a signal stops it,
    subprocess reports it as gone (-<signal>) while it still exists, and
    even SIGKILL waits until its tracer lets it go (PT_KILL)."""
    if proc.returncode is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            pass
    try:
        if os.waitpid(proc.pid, os.WNOHANG)[0]:  # reaped just now (a traced child is reported twice)
            return
    except ChildProcessError:                    # reaped before: gone for sure
        return
    try:
        os.kill(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    if sys.platform == "darwin":
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.ptrace.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        libc.ptrace(8, proc.pid, None, 0)        # PT_KILL; fails harmlessly unless we trace it
    os.waitpid(proc.pid, 0)
    if proc.returncode is None:
        proc.returncode = -signal.SIGKILL


def start_server(log_name: str = "play-smoke.log") -> tuple[subprocess.Popen, int]:
    """A throwaway play server (its own emulator process) on a free local
    port; the caller terminates it. Logs to config.SCRATCH/<log_name>."""
    import urllib.request
    port = free_port()
    log_path = config.SCRATCH / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as f:
        proc = subprocess.Popen([sys.executable, "-c", f"from fs7.play.server import main; main(port={port})"],
                                cwd=str(config.ROOT), stdout=f, stderr=subprocess.STDOUT)
    for _ in range(150):
        if proc.poll() is not None:
            raise Fail(f"the play server exited ({log_path})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as r:
                if r.status == 200:
                    return proc, port
        except OSError:
            time.sleep(0.2)
    proc.terminate()
    raise Fail("the play server did not answer in 30 s")


async def _session(port: int, image: Path, scene: str, out: Path, steps: list[dict], log) -> None:
    from aiohttp import ClientSession, WSMsgType
    from PIL import Image, ImageStat

    def step(name, t0, **kw):
        row = {"step": name, "seconds": round(time.time() - t0, 2), **kw}
        steps.append(row)
        log(f"  ok {name} ({row['seconds']} s){'  ' + json.dumps(kw) if kw else ''}")

    async with ClientSession() as http:
        t = time.time()
        async with http.get(f"http://127.0.0.1:{port}/api/builds") as r:
            builds = await r.json()
        names = [b["name"] for b in builds if image.resolve() in {Path(c).resolve() for c in b["discs"].values()}]
        if not names:
            raise Fail(f"{image} not in the build picker ({[b['name'] for b in builds]})")
        step("build listed", t, build=names[0])
        async with http.get(f"http://127.0.0.1:{port}/api/library", params={"image": str(image)}) as r:
            lib = await r.json()
        if not any(s["id"] == scene for s in lib["scenes"]):
            raise Fail(f"{scene} not in the library")
        step("library", t, scenes=len(lib["scenes"]), cached=sum(s["cached"] for s in lib["scenes"]), key=lib["key"])
        ws = await http.ws_connect(f"http://127.0.0.1:{port}/ws", max_msg_size=1 << 24)
        state: dict = {}
        frames: list[bytes] = []
        audio = [0]
        events: list[dict] = []

        async def pump():
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if msg.data[0] == 1:
                        frames.append(msg.data[1:])
                    elif msg.data[0] == 2:
                        audio[0] += 1
                elif msg.type == WSMsgType.TEXT:
                    m = json.loads(msg.data)
                    if m.get("type") == "status":
                        state.clear()
                        state.update(m)
                    else:
                        events.append(m)
        reader = asyncio.ensure_future(pump())

        async def send(**cmd):
            await ws.send_json({"type": "cmd", **cmd})

        async def until(cond, timeout, what):
            t0 = time.time()
            while time.time() - t0 < timeout:
                try:
                    if cond():
                        return
                except (KeyError, TypeError):
                    pass
                await asyncio.sleep(0.05)
            errors = [e.get("message") for e in events if e.get("type") == "error"]
            raise Fail(f"{what}: not reached in {timeout} s (status {json.dumps({k: state.get(k) for k in ('game', 'player', 'busy', 'error')})}"
                       f"{', errors ' + '; '.join(errors) if errors else ''})")

        try:
            await ws.send_json({"type": "client", "quality": 70, "fps_div": 1, "audio": True})
            t = time.time()
            await send(cmd="load", image=str(image))
            await until(lambda: any(e.get("type") == "loaded" for e in events), 30, "load")
            step("load build", t)
            t = time.time()
            events.clear()
            await send(cmd="scene", id=scene, image=str(image))
            await until(lambda: any(e.get("type") == "scene_loaded" for e in events), 300, f"scene {scene}")
            await until(lambda: state["game"]["idle"] and state["player"] and not state["busy"], 60, "idle field")
            loaded = next(e for e in events if e.get("type") == "scene_loaded")
            step("load scene", t, scene=scene, cached=loaded["cached"], field=state["game"]["field"],
                 server_seconds=loaded["seconds"])
            t = time.time()
            n0 = len(frames)
            await asyncio.sleep(1.0)
            got = len(frames) - n0
            if got < 20:
                raise Fail(f"only {got} frames in 1 s")
            img = Image.open(io.BytesIO(frames[-1]))
            img.load()
            out.mkdir(parents=True, exist_ok=True)
            img.save(out / "frame.png")
            bright = ImageStat.Stat(img.convert("L")).mean[0]
            if bright < 8:
                raise Fail(f"the picture is black (mean {bright:.1f})")
            step("frames", t, per_second=got, size=list(img.size), brightness=round(bright, 1), audio_packets=audio[0])
            t = time.time()
            a = dict(state["player"])
            await send(cmd="input", buttons=RIGHT)
            await until(lambda: state["buttons"] == RIGHT, 2, "held input in the status")
            await asyncio.sleep(0.6)
            await send(cmd="input", buttons=0)
            await asyncio.sleep(0.3)
            b = dict(state["player"])
            dist = abs(a["x"] - b["x"]) + abs(a["y"] - b["y"])
            if dist < 20:
                raise Fail(f"the leader did not walk ({a} -> {b})")
            img = Image.open(io.BytesIO(frames[-1]))
            img.save(out / "after-input.png")
            step("input walks", t, moved=dist, start=[a["x"], a["y"]], end=[b["x"], b["y"]])
            t = time.time()
            spot = dict(state["player"])
            await send(cmd="leader", who=LEADER)
            await until(lambda: state["player"]["char"] == 1 and state["game"]["idle"]
                        and abs(state["player"]["x"] - spot["x"]) + abs(state["player"]["y"] - spot["y"]) < 64,
                        30, f"{LEADER} leads in place")
            await asyncio.sleep(0.5)
            Image.open(io.BytesIO(frames[-1])).save(out / "leader.png")
            step("leader switch", t, leader=LEADER, at=[state["player"]["x"], state["player"]["y"]])
            t = time.time()
            events.clear()
            name = f"smoke {time.strftime('%Y%m%d-%H%M%S')}"
            await send(cmd="save_scene", name=name, who="smoke")
            await until(lambda: any(e.get("type") == "saved" for e in events), 20, "save")
            saved = next(e for e in events if e.get("type") == "saved")
            field = state["game"]["field"]
            await send(cmd="input", buttons=RIGHT)
            await asyncio.sleep(0.5)
            await send(cmd="input", buttons=0)
            events.clear()
            await send(cmd="scene", id=saved["id"], image=str(image))
            await until(lambda: any(e.get("type") == "scene_loaded" for e in events), 30, "saved scene")
            await until(lambda: state["game"]["field"] == field and state["player"]["char"] == 1, 10, "saved state back")
            step("save and reload", t, id=saved["id"], link=f"?build={saved['build']}&scene={saved['id']}")
            await send(cmd="delete_scene", id=saved["id"].split("/")[-1])
            t = time.time()                              # the page's New Game button: power-on, title, NEW GAME
            events.clear()
            await send(cmd="load", image=str(image))
            await until(lambda: any(e.get("type") == "loaded" for e in events), 30, "reload for New Game")
            await until(lambda: state["game"]["field"] == 0 and state["game"]["module"] == "title", 10, "power-on")
            await send(cmd="new_game")
            await until(lambda: state["game"]["field"] != 0 and state["macro"] == 0, 120, "New Game reaches a field")
            await asyncio.sleep(0.5)
            Image.open(io.BytesIO(frames[-1])).save(out / "new-game.png")
            step("new game (title to field)", t, field=state["game"]["field"], module=state["game"]["module"])
        finally:
            await ws.close()
            reader.cancel()


async def _last_viewer_leaves(port: int, proc, image: Path, steps: list[dict], log) -> None:
    """T133, on a fresh server: the only viewer loads the build, starts a
    battle, plays a while, falls behind and drops off the network (the
    server gets a SIGPIPE), then tmux resizes the server's window (SIGWINCH);
    the server must live on and stream to the next viewer. With a core built
    before T133 either signal stopped it (subprocess: -13; uv run: exit 1)."""
    from aiohttp import ClientSession, WSMsgType
    t = time.time()
    async with ClientSession() as http:
        ws = await http.ws_connect(f"http://127.0.0.1:{port}/ws", max_msg_size=1 << 24)
        await ws.send_json({"type": "cmd", "cmd": "load", "image": str(image)})
        await ws.send_json({"type": "cmd", "cmd": "scenario", "name": "battle-basics", "steps": 1})
        in_battle, said, until_t = False, "", None
        while time.time() - t < 180 and (until_t is None or time.time() < until_t):
            if until_t is None and "your turn" in said and in_battle:
                until_t = time.time() + 10           # play on a while (the repro died after ~12 s in battle)
            try:
                msg = await ws.receive(timeout=1)
            except asyncio.TimeoutError:
                continue
            if msg.type == WSMsgType.TEXT:
                m = json.loads(msg.data)
                if m.get("type") == "error":
                    raise Fail(f"battle scenario: {m.get('message')}")
                if m.get("type") == "toast":
                    said = m.get("message", "")
                if m.get("type") == "status" and m.get("battle"):
                    in_battle = True
            elif msg.type in (WSMsgType.CLOSED, WSMsgType.ERROR):
                break
        await drop_viewer(ws)
    await asyncio.sleep(1.0)
    os.kill(proc.pid, signal.SIGWINCH)          # what tmux sends when its window changes size
    await asyncio.sleep(2.0)
    if proc.poll() is not None:
        raise Fail(f"the play server stopped or exited ({proc.returncode}) when the last viewer dropped off "
                   f"a battle (T133)")
    frames = 0
    async with ClientSession() as http:
        ws = await http.ws_connect(f"http://127.0.0.1:{port}/ws", max_msg_size=1 << 24)
        t1 = time.time()
        while time.time() - t1 < 1.5:
            try:
                msg = await ws.receive(timeout=0.5)
            except asyncio.TimeoutError:
                continue
            frames += msg.type == WSMsgType.BINARY and msg.data[0] == 1
        await ws.close()
    if frames < 20:
        raise Fail(f"after the last viewer left a battle, a new viewer got {frames} frames (T133)")
    steps.append({"step": "last viewer leaves a battle", "seconds": round(time.time() - t, 2), "in_battle": in_battle,
                  "next_viewer_frames": frames})
    log(f"  ok last viewer leaves a battle ({steps[-1]['seconds']} s)  "
        f"{json.dumps({'in_battle': in_battle, 'next_viewer_frames': frames})}")


def run(build: bool = True, image: Path | None = None, scene: str = SCENE, cold: bool = False,
        out: Path | None = None, log=print) -> dict:
    from ..tasks import channel
    from . import library as LIB
    t_all = time.time()
    steps: list[dict] = []
    out = out or config.OUT / channel() / "smoke"
    rep: dict = {"scene": scene, "steps": steps, "ok": False}
    proc = None
    try:
        if build:
            t = time.time()
            r = subprocess.run([sys.executable, "-m", "fs7.cli", "build", "--disc", "1"], cwd=str(config.ROOT),
                               capture_output=True, text=True)
            if r.returncode:
                raise Fail(f"fs7 build failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            steps.append({"step": "build disc 1", "seconds": round(time.time() - t, 1)})
            log(f"  ok build disc 1 ({steps[-1]['seconds']} s)")
        image = Path(image) if image else config.OUT / channel() / "final-seinfeld-7-disc1.cue"
        if not image.exists():
            raise Fail(f"no build at {image} (run without --no-build)")
        rep["image"] = str(image)
        if cold:
            for p in LIB.cache_dir(image).glob(f"{LIB.cache_name(scene)}.*"):
                p.unlink()
        t = time.time()
        proc, port = start_server()
        steps.append({"step": "start play server", "seconds": round(time.time() - t, 2), "port": port})
        log(f"  ok start play server on :{port} ({steps[-1]['seconds']} s)")
        asyncio.run(_session(port, image, scene, out, steps, log))
        stop_server(proc)
        proc, port = start_server()
        asyncio.run(_last_viewer_leaves(port, proc, image, steps, log))
        rep["ok"] = True
    except Fail as e:
        rep["error"] = str(e)
        log(f"  FAIL {e}")
    finally:
        if proc is not None:
            stop_server(proc)
    rep["seconds"] = round(time.time() - t_all, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke.json").write_text(json.dumps(rep, indent=1))
    log(f"{'PASS' if rep['ok'] else 'FAIL'} play smoke in {rep['seconds']} s -> {out}/smoke.json")
    return rep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.play.smoke", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--no-build", action="store_true", help="use this branch's existing disc 1 build")
    p.add_argument("--image", help="a .cue instead of this branch's build (implies --no-build)")
    p.add_argument("--scene", default=SCENE)
    p.add_argument("--cold", action="store_true", help="drop the scene's cached state first (time a first play)")
    p.add_argument("--out")
    a = p.parse_args(argv)
    rep = run(build=not (a.no_build or a.image), image=Path(a.image) if a.image else None, scene=a.scene,
              cold=a.cold, out=Path(a.out) if a.out else None)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

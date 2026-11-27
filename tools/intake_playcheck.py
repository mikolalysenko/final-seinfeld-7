"""See intaken models in game through the play server (T124 proof).

    uv run fs7 play --port 8494 &                     # a test server (not the playtest one on 8470)
    uv run python tools/intake_playcheck.py --port 8494 --image out/<branch>/final-seinfeld-7-disc1.cue \
        [--only field,battle,summon] [--out out/<branch>/intake-play]

Drives the server over its WebSocket like the browser does: loads the build,
then per scene:

* field: New Game, a jump to MD1_1 before the opening movie (as `fs7 model try`), Jerry walks
  up, right, down, left;
* battle: the battle-basics scenario's start (battle 300 with Jerry and George),
  then Circle, Circle: Jerry attacks;
* summon: the summons scenario's start for Choco/Mog (battle 324, the materia on
  Jerry), then by hand: down to Cameo (until the summon menu opens), Circle, Circle.

Keeps the streamed JPEG frames (every 4th) and writes <scene>.png (a contact
sheet), <scene>.gif and play.json (the server's status at each mark).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
from pathlib import Path

import aiohttp
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fs7.emu.libretro import BIT, PSX  # noqa: E402


def mask(*names: str) -> int:
    return sum(BIT[PSX.get(n, n)] for n in names)


class Viewer:
    def __init__(self, ws):
        self.ws = ws
        self.frame: bytes | None = None
        self.count = 0
        self.status: dict = {}
        self.toasts: list[str] = []
        self.keep: list[Image.Image] = []
        self.recording = False

    async def read(self):
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.BINARY and msg.data[:1] == b"\x01":
                self.frame = msg.data[1:]
                self.count += 1
                if self.recording and self.count % 4 == 0:
                    self.keep.append(Image.open(io.BytesIO(self.frame)).convert("RGB"))
            elif msg.type == aiohttp.WSMsgType.TEXT:
                j = json.loads(msg.data)
                if j.get("type") == "status":
                    self.status = j
                elif j.get("type") in ("toast", "error"):
                    self.toasts.append(f"{j['type']}: {j.get('message')}")

    async def cmd(self, **kw):
        await self.ws.send_str(json.dumps(kw))

    async def until(self, cond, timeout: float, what: str):
        t = 0.0
        while not cond():
            await asyncio.sleep(0.25)
            t += 0.25
            if t > timeout:
                raise TimeoutError(f"{what}: not after {timeout:.0f} s (status {self.status.get('game')}, "
                                   f"busy {self.status.get('busy')!r}, toasts {self.toasts[-3:]})")

    async def press(self, buttons: int, hold: float = 0.12, gap: float = 0.4):
        await self.cmd(cmd="input", buttons=buttons)
        await asyncio.sleep(hold)
        await self.cmd(cmd="input", buttons=0)
        await asyncio.sleep(gap)

    def game(self) -> dict:
        return self.status.get("game") or {}


def sheet(frames: list[Image.Image], title: str, cols: int = 6, rows: int = 4) -> Image.Image:
    from fs7.preview import sheets
    if not frames:
        return Image.new("RGB", (320, 40))
    n = min(len(frames), cols * rows)
    pick = [frames[round(i * (len(frames) - 1) / max(1, n - 1))] for i in range(n)]
    return sheets.label(sheets.grid([f.resize((320, 240)) for f in pick], cols), title, 13)


async def scene_field(v: Viewer, log, map_name: str = "MD1_1"):
    from fs7.preview.ingame import entry_point
    fid, (x, y, tri, d) = entry_point(map_name)
    await v.cmd(cmd="new_game")
    await v.until(lambda: v.game().get("module") == "field" and v.game().get("idle"), 120, "New Game to the field")
    await v.cmd(cmd="jump", field=fid, x=x, y=y, triangle=tri, direction=d)   # before the opening movie, as the try
    await v.until(lambda: v.game().get("field") == fid and v.game().get("idle"), 60, f"the jump to {map_name}")
    log(f"field {v.game().get('field')} ({map_name})")
    await asyncio.sleep(2.0)
    v.recording = True
    for d in ("up", "right", "down", "left"):
        await v.cmd(cmd="input", buttons=mask(d))
        await asyncio.sleep(1.2)
    await v.cmd(cmd="input", buttons=0)
    await asyncio.sleep(1.0)
    v.recording = False


def menu(v: Viewer):
    return (v.status.get("battle") or {}).get("menu")


async def scene_scenario(v: Viewer, name: str, case: str, presses: list[str], log, wait: float):
    """A scenario's start, then, once Jerry's command menu is open, `presses`
    ("cameo" = down until Circle opens the Cameo menu)."""
    await v.cmd(cmd="scenario", name=name, case=case, steps=None)
    await v.until(lambda: any("your turn" in t for t in v.toasts), 600, f"scenario {name}")
    log(f"{name}/{case}: {v.game()}")
    v.recording = True
    await v.until(lambda: menu(v) == "command", 60, "Jerry's command menu")
    await asyncio.sleep(0.5)
    for p in presses:
        if p == "cameo":
            for _ in range(4):
                await v.press(mask("down"))
                await v.press(mask("circle"), gap=0.6)
                if menu(v) == "summon":
                    break
                await v.press(mask("cross"), gap=0.6)
            log(f"menu: {menu(v)}")
        else:
            await v.press(mask(p))
    await asyncio.sleep(wait)
    v.recording = False


async def main_async(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"image": a.image, "scenes": {}}
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"http://127.0.0.1:{a.port}/ws", max_msg_size=1 << 24) as ws:
            v = Viewer(ws)
            reader = asyncio.create_task(v.read())
            await v.cmd(type="client", quality=90, audio=False, fps_div=1)
            for scene in a.only.split(","):
                v.keep, v.toasts = [], []
                await v.cmd(cmd="load", image=str(Path(a.image).resolve()))
                await asyncio.sleep(1.0)
                if scene == "field":
                    await scene_field(v, print)
                elif scene == "battle":
                    await scene_scenario(v, "battle-basics", "", ["circle", "circle"], print, 8.0)
                else:
                    await scene_scenario(v, "summons", "choco-mog", ["cameo", "circle", "circle"], print, 22.0)
                sheet(v.keep, f"play server: {scene} on {Path(a.image).name}").save(out / f"{scene}.png")
                if v.keep:
                    v.keep[0].save(out / f"{scene}.gif", save_all=True, append_images=v.keep[1::2], duration=133,
                                   loop=0)
                report["scenes"][scene] = {"frames": len(v.keep), "status": v.status.get("game"),
                                           "battle": bool(v.status.get("battle")), "toasts": v.toasts[-6:]}
                print(f"{scene}: {len(v.keep)} frames -> {out / (scene + '.png')}")
            reader.cancel()
    (out / "play.json").write_text(json.dumps(report, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8494)
    ap.add_argument("--image", required=True)
    ap.add_argument("--only", default="field,battle,summon")
    ap.add_argument("--out", default=str(ROOT / "out" / "intake-play"))
    return asyncio.run(main_async(ap.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())

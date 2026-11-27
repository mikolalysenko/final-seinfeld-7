"""A real playthrough of a release in the release player, headless (T302).

Boot -> New Game -> the intro movie (with sound; the show's theme from f665) -> the first battle ->
a Cameo (Junior Mint, from its quick start) with sound -> save to the memory
card (Save screen, as at a save point) -> reload the page -> Continue from
that save. Every step keeps a picture; a contact sheet (<= 1600 px) and a
JSON report go to --out. Runs in one kept browser profile, so the reload
really comes back from the browser's storage (IndexedDB card, OPFS discs).

    uv run --with playwright==1.64.1 python -m fs7.play.player.walk --url http://127.0.0.1:8473/

Sound is checked as samples reaching the speakers' worklet with a level
(peak), not heard.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from ...emu import battle as B
from ...emu import ram as R

MENU_LOCKS = R.SAVEMAP + 0xBA4 + 0x1E      # fs7.demo: bits 8-9 lock Save (save points clear them)
TITLE_HAND = 0x80077F6E                    # fs7.demo: the title hand's y (111: Continue)
SAVE_FILE = 0x2000                         # FILE 01 on the card
MOVIE_FRAME = 0x8006E114                   # u16: the playing movie's frame (docs/PLAY.md "The ending"), 15 a second


class Walk:
    def __init__(self, page, out: Path):
        self.page, self.out = page, out
        self.steps: list[dict] = []
        self.shots: list[tuple[str, Path]] = []

    def js(self, code: str, arg=None):
        return self.page.evaluate(code, arg) if arg is not None else self.page.evaluate(code)

    def u8(self, addr: int) -> int:
        return self.js("(a) => window.fs7player.ram(a, 1)", addr & 0x1FFFFF)[0]

    def u16(self, addr: int) -> int:
        b = self.js("(a) => window.fs7player.ram(a, 2)", addr & 0x1FFFFF)
        return b[0] | b[1] << 8

    def game(self) -> dict:
        field, module, request = self.u16(R.FIELD_ID), self.u8(R.MODULE), self.u8(R.REQUEST)
        on_field = self.u16(R.FIELD_SCRIPT) == R.FIELD_MAGIC
        battle = module == 2 or (module == 7 and field != 0 and not on_field and request in (0, 2))
        return {"field": field, "module": module, "request": request, "battle": battle,
                "idle": module == 7 and request == 0 and field != 0 and on_field, "moment": self.u16(R.GAME_MOMENT)}

    def press(self, names: str, ms: int = 120, after: int = 250) -> None:
        self.js(f"window.fs7player.press('{names}', {ms})")
        self.page.wait_for_timeout(ms + after)

    def until(self, cond, seconds: float, every=None, what: str = "") -> bool:
        t = time.time()
        while time.time() - t < seconds:
            if cond():
                return True
            if every:
                every()
            else:
                self.page.wait_for_timeout(250)
        print(f"    (timed out after {seconds:.0f} s: {what})", flush=True)
        return False

    def shot(self, name: str) -> None:
        p = self.out / f"{len(self.shots):02d}-{name}.png"
        self.page.screenshot(path=str(p))
        self.shots.append((name, p))

    def audio(self, seconds: float) -> dict:
        self.js("window.fs7player.audio()")
        a0 = self.js("window.fs7player.stats()")
        self.page.wait_for_timeout(int(seconds * 1000))
        a = self.js("window.fs7player.audio()")
        s = self.js("window.fs7player.stats()")
        return {"peak": round(a["peak"], 3), "context": a["state"], "rate": a["rate"],
                "underruns": s["under"] - a0["under"], "frames": s["ran"] - a0["ran"], "seconds": seconds}

    def audio_across(self, cond, seconds: float) -> dict:
        """Sound while the game runs until `cond` (movie frames, say), at most `seconds`."""
        self.js("window.fs7player.audio()")
        a0 = self.js("window.fs7player.stats()")
        t = time.time()
        self.until(cond, seconds, None, "the measured span")
        a = self.js("window.fs7player.audio()")
        s = self.js("window.fs7player.stats()")
        return {"peak": round(a["peak"], 3), "context": a["state"], "rate": a["rate"], "underruns": s["under"] - a0["under"],
                "frames": s["ran"] - a0["ran"], "seconds": round(time.time() - t, 1)}

    def step(self, name: str, ok: bool, **detail) -> bool:
        self.steps.append({"step": name, "ok": bool(ok), **detail})
        print(f"  {'PASS' if ok else 'FAIL'} {name} {json.dumps(detail) if detail else ''}", flush=True)
        return bool(ok)


def sheet(shots: list[tuple[str, Path]], dest: Path, cols: int = 4, width: int = 1600) -> Path:
    from PIL import Image, ImageDraw
    cell_w = width // cols
    cells = []
    for name, p in shots:
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell_w, cell_w))
        cells.append((name, im))
    cell_h = max(im.height for _, im in cells) + 22
    rows = (len(cells) + cols - 1) // cols
    out = Image.new("RGB", (width, rows * cell_h), (16, 14, 11))
    d = ImageDraw.Draw(out)
    for i, (name, im) in enumerate(cells):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        out.paste(im, (x + (cell_w - im.width) // 2, y))
        d.text((x + 6, y + im.height + 4), f"{i + 1}. {name}", fill=(230, 184, 74))
    out.save(dest)
    return dest


def run(url: str, out: Path, keep_profile: bool = False, headed: bool = False) -> dict:
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="fs7-walk-"))
    sep = "&" if "?" in url else "?"
    t0 = time.time()
    with sync_playwright() as p:
        from .bench import CHROMIUM_ARGS
        ctx = p.chromium.launch_persistent_context(str(profile), viewport={"width": 960, "height": 760},
                                                   args=CHROMIUM_ARGS, headless=not headed)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        w = Walk(page, out)
        try:
            # ---------------------------------------------------------- boot -> New Game
            page.goto(f"{url}{sep}autostart=1")
            page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000)
            w.step("boot", True, release=w.js("window.fs7player.release().version"), load=w.js("window.fs7player.loadInfo()"))
            page.wait_for_timeout(1500)
            w.shot("boot")
            # New Game: as fs7.play.server._new_game (Up, ○; ✕ backs out of a memory card screen)
            def new_game_tick():
                w.press("up", 130, 400)
                w.press("circle", 130, 600)
                if not w.u16(R.FIELD_ID):
                    w.press("cross", 130, 300)
            w.js("window.fs7player.setSpeed(2)")
            ok = w.until(lambda: w.u16(R.FIELD_ID) != 0, 120, new_game_tick, "New Game")
            w.js("window.fs7player.setSpeed(1)")
            w.step("new game", ok, game=w.game())
            # ---------------------------------------------------------- the intro movie, with sound
            # Gate on the movie itself: its request and its frame counter moving. Since T317 the field
            # id is set while the title is still fading out (module 0) for several seconds, so "not the
            # field module" is not "the movie"; and measure across movie frames, not wall seconds (a
            # headless browser runs the game slower). T321.
            ok = w.until(lambda: w.game()["request"] in (3, 4) and w.u16(MOVIE_FRAME) > 0, 90, None, "the intro movie")
            f0 = w.u16(MOVIE_FRAME)
            a = w.audio_across(lambda: w.u16(MOVIE_FRAME) >= f0 + 75, 60)
            a["movie_frames"] = [f0, w.u16(MOVIE_FRAME)]
            w.shot("intro movie")
            w.step("intro movie plays with sound", ok and a["peak"] > 0.02 and a["movie_frames"][1] >= f0 + 75, audio=a)
            # the show's theme from Elaine's first frame (f665, mod/movies/OPENINGE.toml): fast to just
            # before it (no sound at speed 4), then listen at speed 1 through bars 1-5 (f665-f800)
            w.js("window.fs7player.setSpeed(4)")
            w.until(lambda: w.u16(MOVIE_FRAME) >= 630, 120, None, "movie frame 630")
            w.js("window.fs7player.setSpeed(1)")
            w.until(lambda: w.u16(MOVIE_FRAME) >= 662, 30, None, "movie frame 662")
            t = w.audio_across(lambda: w.u16(MOVIE_FRAME) >= 790, 40)
            t["movie_frames"] = [662, w.u16(MOVIE_FRAME)]
            w.shot("intro: the theme (f665-)")
            w.step("intro theme plays from Elaine's first frame (f665)", t["peak"] > 0.1 and t["movie_frames"][1] >= 790, audio=t)
            # through the opening at speed 4, ○ through the lines, until the guards' battle
            w.js("window.fs7player.setSpeed(4)")
            def opening_tick():
                w.press("circle", 100, 300)
            ok = w.until(lambda: w.game()["idle"] and w.game()["moment"] > 0 or w.game()["battle"], 240, opening_tick, "the opening")
            w.step("opening done", ok, game=w.game())
            w.shot("after the opening")
            dirs = ["left", "up", "left+up", "down", "right"]
            k = [0]

            def walk_tick():
                w.js(f"window.fs7player.hold('{dirs[(k[0] // 6) % len(dirs)]}')")
                page.wait_for_timeout(500)
                w.js("window.fs7player.hold('')")
                w.press("circle", 100, 150)
                k[0] += 1
            ok = w.until(lambda: w.game()["battle"], 180, walk_tick, "the first battle")
            w.js("window.fs7player.hold(''); window.fs7player.setSpeed(1)")
            page.wait_for_timeout(5000)
            a = w.audio(4)
            w.shot("first battle")
            w.step("first battle", ok, game=w.game(), audio=a)
            # ---------------------------------------------------------- a Cameo: Junior Mint, with sound
            q = [x for x in w.js("window.fs7player.release().quick") if "phoenix" in x["id"]]
            if w.step("Junior Mint quick start listed", bool(q), title=q[0]["title"] if q else None):
                w.js("(s) => window.fs7player.quickStart(s)", q[0])
                menu = w.until(lambda: w.u16(B.MENU) == B.MENU_IDS["command"], 30, None, "Jerry's command menu")
                page.wait_for_timeout(800)
                w.shot("Junior Mint: Jerry's turn")
                w.step("Junior Mint: hands over on Jerry's turn", menu)
                w.press("down", 120, 500)         # Attack -> Cameo
                w.press("circle", 120, 1200)      # the Cameo list
                listed = w.u16(B.MENU) == B.MENU_IDS["summon"]
                # the Cameo list is every summon's fixed row, blank where Jerry has none: down to Junior Mint's
                from ... import summons as SU
                want = next(x.index for x in SU.SUMMONS if x.key == "phoenix")
                cur = B.CURSORS["summon"]
                for _ in range(20):
                    if w.u16(cur) + w.u8(cur + 9) == want:
                        break
                    w.press("down", 80, 220)
                w.shot("Junior Mint: Cameo list")
                w.press("circle", 120, 900)       # pick Junior Mint
                if w.u16(B.MENU) == B.MENU_IDS["target"]:
                    w.press("circle", 120, 900)   # its target
                cast = w.until(lambda: w.u16(B.MENU) == 0xFFFF, 10, None, "the cast starts")
                w.step("Junior Mint: Cameo menu -> cast", listed and cast)
                peaks, frames = [], 0
                for i in range(6):
                    a = w.audio(2)
                    peaks.append(a["peak"])
                    frames += a["frames"]
                    if i in (1, 3, 5):
                        w.shot(f"Junior Mint {2 * (i + 1)} s")
                w.step("Junior Mint plays with sound", max(peaks) > 0.05 and frames > 600, peaks=peaks, frames=frames,
                       game=w.game())
            # ---------------------------------------------------------- save to the memory card
            rb = [x for x in w.js("window.fs7player.release().quick") if x["id"].endswith("reactor-bridge")]
            w.js("(s) => window.fs7player.quickStart(s)", rb[0])
            page.wait_for_timeout(3000)
            idle = w.until(lambda: w.game()["idle"], 20, None, "idle field")
            field = w.game()["field"]
            before = bytes(w.js("window.fs7player.card().then(c => Array.from(c))"))
            locks = w.u16(MENU_LOCKS)
            w.js("([a, b]) => window.fs7player.poke(a, b)", [MENU_LOCKS, [(locks & 0xFCFF) & 0xFF, (locks & 0xFCFF) >> 8]])
            w.press("triangle", 120, 1200)                 # the field menu
            w.shot("field menu")
            w.press("up", 120, 500)                        # Item -> (wraps) Save
            w.press("circle", 120, 1500)                   # Save
            w.shot("save screen")

            def saved() -> bool:
                c = bytes(w.js("window.fs7player.card().then(c => Array.from(c))"))
                return c[0x80] == 0x51 and c[SAVE_FILE:SAVE_FILE + 0x200] != before[SAVE_FILE:SAVE_FILE + 0x200]
            ok = w.until(saved, 40, lambda: w.press("circle", 120, 1400), "the save on the card")
            page.wait_for_timeout(3000)
            w.shot("saved")
            stored = page.evaluate("""() => new Promise((res) => { const r = indexedDB.open('fs7-player');
                r.onsuccess = () => { const g = r.result.transaction('kv').objectStore('kv').get('card');
                g.onsuccess = () => res(g.result ? g.result.data.length : 0); }; })""")
            w.step("save to the memory card", idle and ok and stored == 128 * 1024, field=field, stored=stored)
            for _ in range(4):
                w.press("cross", 120, 500)
            page.wait_for_timeout(5000)                    # the card goes to the mini 4 s after it changes
            # ---------------------------------------------------------- reload, Continue
            page.reload()
            page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000)
            w.step("reload", True, load=w.js("window.fs7player.loadInfo()"))
            page.wait_for_timeout(1500)

            def title_tick():
                w.press("circle", 120, 700)
            # past the logo to the title; with a save on the card the hand starts on Continue
            w.js("window.fs7player.setSpeed(2)")
            for _ in range(14):
                title_tick()
                if w.u16(R.FIELD_ID):
                    break
            ok = w.until(lambda: w.u16(R.FIELD_ID) != 0, 60, title_tick, "Continue")
            w.js("window.fs7player.setSpeed(1)")
            w.until(lambda: w.game()["idle"], 30, None, "field after Continue")
            w.until(lambda: w.js("window.fs7player.luma()") > 20, 15, None, "the map fades in")
            page.wait_for_timeout(1000)
            w.shot("continued")
            w.step("Continue loads the save", ok and w.game()["field"] == field, game=w.game(), saved_field=field)
            w.step("no page errors", not errors, errors=errors[:3])
        finally:
            ctx.close()
            if not keep_profile:
                shutil.rmtree(profile, ignore_errors=True)
    res = {"ok": all(s["ok"] for s in w.steps), "url": url, "seconds": round(time.time() - t0), "steps": w.steps,
           "when": time.strftime("%Y-%m-%d %H:%M")}
    if w.shots:
        res["sheet"] = str(sheet(w.shots, out / "walk-sheet.png"))
    (out / "walk.json").write_text(json.dumps(res, indent=1))
    print(f"{sum(s['ok'] for s in w.steps)}/{len(w.steps)} steps passed in {res['seconds']} s; {out}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8473/")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--headed", action="store_true", help="a real window (real display refresh)")
    a = ap.parse_args(argv)
    if a.out is None:
        from ... import config
        from ...tasks import channel
        a.out = config.OUT / channel() / "player-walk"
    return 0 if run(a.url, a.out, headed=a.headed)["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

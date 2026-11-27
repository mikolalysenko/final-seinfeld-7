"""Headless check of the play page in a real browser (Chromium via
Playwright): desktop keyboard, a gamepad, a phone's touch pad in portrait
and landscape, sound, save-and-share links, the leader switch, the Playtest
tour (an entry plays with its leader) and the Report button (a report lands
in work/playtest/, then is removed), against a running play server. Screenshots and a JSON report go to --out.

    make play-ui-check          # = uv run --with playwright==1.64.1 python -m fs7.play.uicheck --serve
    uv run --with playwright==1.64.1 python -m fs7.play.uicheck --url http://127.0.0.1:8481 --build task-T123

What it can't prove (docs/PLAY.md "Phone and gamepad"): the gamepad is a
scripted Gamepad API object (navigator.getGamepads overridden), not a USB
or Bluetooth pad; the phone is Chromium's mobile emulation with CDP touch
events, not Safari on an iPhone; sound is checked as PCM reaching the
AudioWorklet in a secure context (127.0.0.1), not heard.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

FAKE_PAD = """
(() => {
  const pad = { id: "fs7 scripted pad (STANDARD GAMEPAD)", index: 0, connected: true, mapping: "standard",
                timestamp: 0, axes: [0, 0, 0, 0],
                buttons: Array.from({ length: 17 }, () => ({ pressed: false, touched: false, value: 0 })) };
  window.__pad = pad;
  window.__press = (i, on) => { pad.buttons[i] = { pressed: on, touched: on, value: on ? 1 : 0 }; pad.timestamp++; };
  window.__axis = (i, v) => { pad.axes[i] = v; pad.timestamp++; };
  navigator.getGamepads = () => [pad, null, null, null];
  setTimeout(() => window.dispatchEvent(Object.assign(new Event("gamepadconnected"), { gamepad: pad })), 300);
})();
"""


class Check:
    def __init__(self, out: Path):
        self.out = out
        self.rows: list[dict] = []

    def ok(self, name: str, cond: bool, detail="") -> bool:
        self.rows.append({"check": name, "ok": bool(cond), "detail": detail})
        print(f"  {'PASS' if cond else 'FAIL'} {name}{': ' + str(detail) if detail != '' else ''}", flush=True)
        return bool(cond)


def status(page) -> dict:
    return page.evaluate("window.fs7.status()")


def wait(page, js: str, timeout: float = 60, what: str = "") -> bool:
    t = time.time()
    while time.time() - t < timeout:
        try:
            if page.evaluate(js):
                return True
        except Exception:
            pass
        page.wait_for_timeout(200)
    print(f"    (timed out: {what or js})")
    return False


def field_idle(page, field: int | None = None, timeout: float = 90) -> bool:
    cond = "(s => s.game && s.game.idle && !s.busy && s.player" + (f" && s.game.field === {field}" if field else "") + ")(window.fs7.status())"
    return wait(page, cond, timeout, f"idle field {field}")


def moved(a: dict | None, b: dict | None) -> int:
    if not a or not b:
        return 0
    return abs(a["x"] - b["x"]) + abs(a["y"] - b["y"])


def run(url: str, build: str, out: Path, scene_a: str, scene_b: str) -> dict:
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    c = Check(out)
    t0 = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        # ---------------------------------------------------------------- desktop
        print("desktop (1280x800, keyboard + scripted gamepad)")
        ctx = browser.new_context(viewport={"width": 1280, "height": 800})
        ctx.add_init_script(FAKE_PAD)
        page = ctx.new_page()
        page.goto(url)
        c.ok("page connects", wait(page, "document.querySelector('#dot').classList.contains('ok')", 15))
        c.ok("build picker lists builds", wait(page, f"window.fs7.builds().some(b => b.name === '{build}')", 20),
             f"{len(page.evaluate('window.fs7.builds()'))} builds")
        page.select_option("#build", build)
        c.ok("Playtest tab: the tour loads first", wait(page, "(t => t && t.entries.length > 0)(window.fs7.tour())", 60)
             and page.is_visible("#tour li"), f"{page.evaluate('(window.fs7.tour() || {entries: []}).entries.length')} entries")
        page.screenshot(path=str(out / "desktop-tour.png"))
        page.click(".tabs button[data-tab=scenes]")
        c.ok("scene library loads", wait(page, "(l => l && l.scenes.length > 0)(window.fs7.library())", 30),
             f"{page.evaluate('(window.fs7.library() || {scenes: []}).scenes.length')} scenes")
        page.screenshot(path=str(out / "desktop-library.png"))
        title = page.evaluate(f"window.fs7.library().scenes.find(s => s.id === '{scene_a}').title")
        t = time.time()
        page.locator("#lib li", has_text=title).locator("button.primary").click()
        c.ok(f"scene {scene_a} plays", field_idle(page, None, 120), f"{time.time() - t:.1f} s")
        c.ok("frames arrive", wait(page, "window.fs7Frames > 10", 15), f"{page.evaluate('window.fs7Frames')} frames drawn")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(out / "desktop-scene.png"))
        # keyboard
        a = status(page)["player"]
        page.keyboard.down("ArrowRight")      # MD1_1: left walks through the gateway to MD1STIN
        wait(page, "window.fs7.status().buttons & 128", 2)
        held = status(page)["buttons"]
        page.wait_for_timeout(600)
        page.keyboard.up("ArrowRight")
        page.wait_for_timeout(300)
        b = status(page)["player"]
        c.ok("keyboard: held key reaches the game", held & (1 << 7) != 0, f"buttons {held:#06x}")
        c.ok("keyboard: the leader walks", moved(a, b) > 20, f"{a and (a['x'], a['y'])} -> {b and (b['x'], b['y'])}")
        # gamepad (scripted Gamepad API object)
        c.ok("gamepad: connected indicator", wait(page, "!document.querySelector('#pad-chip').hidden", 5))
        a = status(page)["player"]
        page.evaluate("window.__press(13, true)")          # d-pad down
        wait(page, "window.fs7.status().buttons & 32", 2)
        held = status(page)["buttons"]
        page.wait_for_timeout(500)
        page.evaluate("window.__press(13, false)")
        page.evaluate("window.__axis(0, -1)")               # left stick left
        wait(page, "window.fs7.status().buttons & 64", 2)
        page.wait_for_timeout(300)
        held_axis = status(page)["buttons"]
        page.evaluate("window.__axis(0, 0)")
        page.wait_for_timeout(300)
        b = status(page)["player"]
        c.ok("gamepad: d-pad reaches the game", held & (1 << 5) != 0, f"buttons {held:#06x}")
        c.ok("gamepad: stick reaches the game", held_axis & (1 << 6) != 0, f"buttons {held_axis:#06x}")
        c.ok("gamepad: the leader walks", moved(a, b) > 20, f"{a and (a['x'], a['y'])} -> {b and (b['x'], b['y'])}")
        page.evaluate("window.__press(1, true)")             # right face button = circle
        wait(page, "window.fs7.status().buttons & 256", 2)
        circ = status(page)["buttons"]
        page.evaluate("window.__press(1, false)")
        c.ok("gamepad: right face button sends circle", circ & (1 << 8) != 0, f"buttons {circ:#06x}")
        page.screenshot(path=str(out / "desktop-gamepad.png"))
        # leader switch from the UI, from a known spot: the scene again (cached: instant)
        page.locator("#lib li", has_text=title).locator("button.primary").click()
        page.wait_for_timeout(500)
        field_idle(page, None, 30)
        here = page.evaluate("(window.fs7.status().game || {}).field")
        spot = status(page)["player"]
        page.select_option("#leader", "barret")
        page.click("#leader-now")
        ok = wait(page, "(s => s.player && s.player.char === 1 && s.game && s.game.idle && Math.abs(s.player.x - %d) + "
                  "Math.abs(s.player.y - %d) < 64)(window.fs7.status())" % (spot["x"], spot["y"]), 30, "barret leads here")
        c.ok("leader switch: Barret takes over in place", ok, f"field {here}, player {status(page).get('player')}")
        page.wait_for_timeout(800)
        page.screenshot(path=str(out / "desktop-leader-barret.png"))
        page.select_option("#leader", "")
        # sound (secure context on 127.0.0.1)
        page.click("#btn-sound")
        c.ok("sound: PCM reaches the AudioWorklet", wait(page, "window.fs7Audio > 20", 10), f"{page.evaluate('window.fs7Audio')} packets")
        page.click("#btn-sound")
        # save and share
        name = f"uicheck {time.strftime('%H%M%S')}"
        page.fill("#scene-name", name)
        page.click("#scene-save")
        ok = wait(page, "!document.querySelector('#share').hidden", 15, "share link")
        link = page.locator("#share a").get_attribute("href") if ok else None
        c.ok("save: share link shown", ok and link and "scene=saved" in link, link)
        snapshot = status(page)
        saved_field, saved_player = snapshot["game"]["field"], snapshot["player"]
        # Report: the dialog pauses the game, the note lands in work/playtest/ (removed again)
        page.click("#btn-report")
        c.ok("report: dialog opens and pauses", wait(page, "!document.querySelector('#report-dlg').hidden && window.fs7.status().paused", 5))
        page.fill("#report-note", f"uicheck report {time.strftime('%H%M%S')}")
        page.screenshot(path=str(out / "desktop-report.png"))
        page.click("#report-form button[type=submit]")
        ok = wait(page, "document.querySelector('#reports-count').textContent === '1'", 15, "report saved")
        rid = page.evaluate("(document.querySelector('#reports-list .t') || {}).textContent || ''")
        from . import report as RP
        folder = None
        try:
            folder = RP.folder(rid)
        except ValueError:
            pass
        rec = json.loads((folder / "report.json").read_text()) if folder and (folder / "report.json").exists() else {}
        c.ok("report: saved with state, picture and build", ok and rec.get("build") == build and (folder / "state.state").exists()
             and (folder / "shot.png").exists(), rid)
        c.ok("report: the game runs again", wait(page, "!window.fs7.status().paused", 5))
        if folder and folder.exists():
            import shutil
            shutil.rmtree(folder, ignore_errors=True)            # don't leave test reports in the studio's list
        # the Playtest tour: a lead entry plays with that leader
        page.click(".tabs button[data-tab=tour]")
        lead = page.evaluate("((window.fs7.tour() || {entries: []}).entries.find(e => e.group === 'Party leads' && "
                             "e.leader === 'yuffie') || {})")      # no tour (it failed above): this check fails too
        if lead.get("id"):
            t = time.time()
            page.locator(f"#tour li[data-tour='{lead['id']}'] button.primary").click()
            ok = wait(page, "(s => s.player && s.player.char === 5 && s.game && s.game.idle && !s.busy)(window.fs7.status())", 180,
                      "Kramer (Yuffie) leads")
            c.ok("tour: an entry plays (Kramer leads MKT_IA)", ok, f"{time.time() - t:.1f} s, {'cached' if lead.get('cached') else 'built now'}")
            page.wait_for_timeout(1000)
            page.screenshot(path=str(out / "desktop-tour-entry.png"))
        else:
            c.ok("tour: an entry plays (Kramer leads MKT_IA)", False, "no such entry")
        ctx.close()
        # ---------------------------------------------------------------- phone portrait
        print("phone portrait (390x844, touch)")
        phone = dict(viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True, has_touch=True,
                     user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 "
                                "(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1")
        ctx = browser.new_context(**phone)
        page = ctx.new_page()
        sep = "&" if "?" in url else "?"
        page.goto(f"{url}{sep}build={build}&scene={scene_b}&leader=tifa")
        c.ok("phone: link asks before replacing the running game", wait(page, "!document.querySelector('#ask').hidden", 20))
        page.screenshot(path=str(out / "phone-portrait-ask.png"))
        page.click("#ask-yes")
        t = time.time()
        ok = field_idle(page, None, 120) and wait(page, "(s => s.player && s.player.char === 2 && (s.player.x || s.player.y))"
                                                         "(window.fs7.status())", 30, "tifa leads, placed")
        c.ok(f"phone: link plays {scene_b} with Tifa leading", ok, f"{time.time() - t:.1f} s, player {status(page).get('player')}")
        c.ok("phone: touch pad shown", page.is_visible("#pad .dpad"))
        page.wait_for_timeout(1500)
        page.screenshot(path=str(out / "phone-portrait.png"))
        cdp = ctx.new_cdp_session(page)

        def hold(selector: str, ms: int) -> int:
            box = page.locator(selector).bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
            t = time.time()
            wait(page, "window.fs7.status().buttons !== 0", 2, "touch in the status")   # status comes 4x a second
            mask = status(page)["buttons"]
            page.wait_for_timeout(max(0, ms - int((time.time() - t) * 1000)))
            cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
            page.wait_for_timeout(300)
            return mask

        a = status(page)["player"]
        mask = hold("#pad .dpad .down", 900)
        page.wait_for_timeout(200)
        b = status(page)["player"]
        c.ok("phone: d-pad touch reaches the game", mask & (1 << 5) != 0, f"buttons {mask:#06x}")
        c.ok("phone: Tifa walks", moved(a, b) > 20, f"{a and (a['x'], a['y'])} -> {b and (b['x'], b['y'])}")
        mask = hold("#pad .face .ci", 100)
        c.ok("phone: ○ touch reaches the game", mask & (1 << 8) != 0, f"buttons {mask:#06x}")
        released = status(page)["buttons"]
        c.ok("phone: release clears the pad", released == 0, f"buttons {released:#06x}")
        page.click("#btn-debug")
        page.wait_for_timeout(600)
        page.screenshot(path=str(out / "phone-portrait-scenes.png"))
        page.click("#btn-debug")
        # ---------------------------------------------------------------- phone landscape
        print("phone landscape (844x390, touch)")
        page.set_viewport_size({"width": 844, "height": 390})
        page.wait_for_timeout(800)
        screen = page.locator("#screen-wrap").bounding_box()
        dpad = page.locator("#pad .dpad").bounding_box()
        face = page.locator("#pad .face").bounding_box()
        c.ok("landscape: screen and both pad halves fit", screen["height"] <= 390 and dpad["x"] + dpad["width"] <= screen["x"] + 40
             and face["x"] >= screen["x"] + screen["width"] - 40 and face["y"] + face["height"] <= 390,
             f"screen {screen['width']:.0f}x{screen['height']:.0f}, dpad x {dpad['x']:.0f}, face x {face['x']:.0f}")
        a = status(page)["player"]
        mask = hold("#pad .dpad .up", 900)
        b = status(page)["player"]
        c.ok("landscape: d-pad touch walks", mask & (1 << 4) != 0 and moved(a, b) > 20, f"{a and (a['x'], a['y'])} -> {b and (b['x'], b['y'])}")
        page.screenshot(path=str(out / "phone-landscape.png"))
        # ---------------------------------------------------------------- shared link
        if link:
            print("shared link (the saved state, another viewer)")
            page.set_viewport_size({"width": 390, "height": 844})
            page.goto(link)
            wait(page, "!document.querySelector('#ask').hidden", 20)
            page.click("#ask-yes")
            ok = field_idle(page, saved_field, 60)
            player = status(page)["player"]
            c.ok("shared link restores field, leader and position", ok and player and player["char"] == saved_player["char"]
                 and moved(player, saved_player) == 0, f"field {saved_field}, saved {saved_player}, restored {player}")
            page.wait_for_timeout(1000)
            page.screenshot(path=str(out / "phone-shared-link.png"))
            sid = link.split("scene=")[1].split("&")[0].replace("%3A", ":").replace("%2F", "/").split("/")[-1]
            page.evaluate("([id]) => window.fs7cmd('delete_scene', { id })", [sid])     # don't leave test states behind
            wait(page, f"!window.fs7.library().scenes.some(s => s.id.endsWith('/{sid}'))", 10, "test state deleted")
        ctx.close()
        browser.close()
    rep = {"url": url, "build": build, "seconds": round(time.time() - t0, 1), "checks": c.rows,
           "passed": sum(r["ok"] for r in c.rows), "failed": sum(not r["ok"] for r in c.rows)}
    (out / "uicheck.json").write_text(json.dumps(rep, indent=1))
    print(f"{rep['passed']} passed, {rep['failed']} failed in {rep['seconds']} s -> {out}")
    return rep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.play.uicheck", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:8481/")
    p.add_argument("--serve", action="store_true", help="start a throwaway play server on a free port (and stop it)")
    p.add_argument("--build", help="build to play (default: this branch's, else main)")
    p.add_argument("--out", default=None)
    p.add_argument("--scene-a", default="scenario:scenes-chapter-1/reactor-bridge", help="desktop scene (MD1_1: Barret can lead)")
    p.add_argument("--scene-b", default="scenario:scenes-chapter-2/sector-7", help="phone scene (MDS7: Tifa can lead)")
    a = p.parse_args(argv)
    from .. import config
    from ..tasks import channel
    out = Path(a.out) if a.out else config.OUT / channel() / "ui"
    build = a.build or (channel() if (config.OUT / channel() / "final-seinfeld-7-disc1.cue").exists() else "main")
    proc = None
    url = a.url
    if a.serve:
        from .smoke import start_server
        proc, port = start_server("play-uicheck.log")
        url = f"http://127.0.0.1:{port}/"
    try:
        rep = run(url, build, out, a.scene_a, a.scene_b)
    finally:
        if proc is not None:
            stop_server(proc)
    return 1 if rep["failed"] else 0


def stop_server(proc, grace: float = 15) -> None:
    """End the throwaway play server: SIGTERM, then SIGKILL if it is still
    there after `grace` seconds (never leave an emulator running)."""
    import subprocess
    proc.terminate()
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        print(f"  (the play server did not stop in {grace:g} s after SIGTERM: killed)", flush=True)
        proc.kill()
        proc.wait(10)


if __name__ == "__main__":
    sys.exit(main())

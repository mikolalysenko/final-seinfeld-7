"""Headless check of the release player's page (T300), against a running
`fs7 player`: it boots, frames come, and every control reaches the pad state
the emulator reads (fs7player.mask()): each on-screen button by touch in
portrait and landscape, a thumb sliding ✕ -> ○, the d-pad's diagonals,
two fingers at once, the keyboard and a scripted Gamepad API pad. Then
(T507) every iPhone and iPad size in both orientations, iPad split view and
iPadOS's desktop user agent, with the notch and home-indicator insets: the
pad inside the safe area, no overlaps, thumb-sized, no scrolling; and the
failure paths: no OPFS (bounded memory), a full disc cache, WebGL context
loss, sound suspended, the page hidden, the mini's sync and report API
unreachable. Screenshots and a JSON report go to --out.

    uv run --with playwright==1.64.1 python -m fs7.play.player.check --url http://127.0.0.1:8473/
    ... --browser webkit        # WebKit with a phone viewport: the closest headless proxy for iOS Safari

What it can't prove: a real phone's touch screen, haptics, audio unlock on a
real iPhone, or a Bluetooth pad (docs/PLAY.md "Release player").
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

BIT = {"cross": 0, "square": 1, "select": 2, "start": 3, "up": 4, "down": 5, "left": 6, "right": 7,
       "circle": 8, "triangle": 9, "l1": 10, "r1": 11, "l2": 12, "r2": 13}
FAKE_PAD = """
(() => {
  const pad = { id: "fs7 scripted pad (STANDARD GAMEPAD)", index: 0, connected: true, mapping: "standard", timestamp: 0,
                axes: [0, 0, 0, 0], buttons: Array.from({ length: 17 }, () => ({ pressed: false, touched: false, value: 0 })) };
  window.__press = (i, on) => { pad.buttons[i] = { pressed: on, touched: on, value: on ? 1 : 0 }; pad.timestamp++; };
  window.__axis = (i, v) => { pad.axes[i] = v; pad.timestamp++; };
  navigator.getGamepads = () => [pad, null, null, null];
  window.__connect = () => window.dispatchEvent(Object.assign(new Event("gamepadconnected"), { gamepad: pad }));
})();
"""


@contextlib.contextmanager
def serve(releases: str | None = None):
    """A throwaway `fs7 player` on a free port (killed afterwards)."""
    import socket
    import subprocess
    import tempfile
    import urllib.request
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    sync = tempfile.TemporaryDirectory(prefix="fs7-player-sync-")
    cmd = [sys.executable, "-c",
           "import sys; from pathlib import Path; from aiohttp import web; from fs7.play.player.server import make_app; "
           "web.run_app(make_app(Path(sys.argv[2]) if sys.argv[2] else None, sync=Path(sys.argv[3])), "
           "host='127.0.0.1', port=int(sys.argv[1]), print=None)", str(port), releases or "", sync.name]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "api/releases", timeout=2)
                break
            except OSError:
                time.sleep(0.2)
        yield url
    finally:
        proc.terminate()
        proc.wait(10)
        sync.cleanup()


# Chromium flags (as fs7.play.player.bench) for measuring like a phone in the foreground: the real GPU (headless defaults to
# SwiftShader, software GL) and no background throttling. Headless Chromium still runs
# requestAnimationFrame at ~15 Hz even on a blank page, so timing numbers come from --headed.
CHROMIUM_ARGS = ["--autoplay-policy=no-user-gesture-required", "--disable-background-timer-throttling",
                 "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                 "--use-angle=metal", "--ignore-gpu-blocklist", "--enable-gpu"]


class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def ok(self, name: str, cond: bool, detail="") -> bool:
        self.rows.append({"check": name, "ok": bool(cond), "detail": detail})
        print(f"  {'PASS' if cond else 'FAIL'} {name}{': ' + str(detail) if detail != '' else ''}", flush=True)
        return bool(cond)


def bits(mask: int) -> list[str]:
    return [n for n, b in BIT.items() if mask & (1 << b)]


# T507: iPhone and iPad CSS viewports (portrait; landscape swaps them) and their safe-area insets in
# portrait / landscape (top, right, bottom, left), as iOS reports them with viewport-fit=cover
DEVICES = [
    ("iphone-se", 375, 667, 2, (20, 0, 0, 0), (0, 0, 0, 0)),
    ("iphone-16-pro", 393, 852, 3, (59, 0, 34, 0), (0, 59, 21, 59)),
    ("iphone-16-pro-max", 430, 932, 3, (59, 0, 34, 0), (0, 59, 21, 59)),
    ("ipad-air-11", 820, 1180, 2, (24, 0, 20, 0), (24, 0, 20, 0)),
    ("ipad-pro-13", 1024, 1366, 2, (24, 0, 20, 0), (24, 0, 20, 0)),
]
# iPad split view / Slide Over widths next to another app (landscape 11" iPad: 820 high)
SPLITS = [("ipad-split-375", 375, 820), ("ipad-split-507", 507, 820), ("ipad-split-678", 678, 820)]
IPADOS_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) "
             "Version/18.0 Safari/605.1.15")
LAYOUT_JS = r"""(inset) => {
  const root = document.documentElement.style;
  [["--sat", 0], ["--sar", 1], ["--sab", 2], ["--sal", 3]].forEach(([k, i]) => root.setProperty(k, inset[i] + "px"));
  window.dispatchEvent(new Event("resize"));
  return new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => {
    const W = innerWidth, H = innerHeight;
    const box = (e) => { const q = e.getBoundingClientRect(); return { l: q.left, t: q.top, r: q.right, b: q.bottom, w: q.width, h: q.height }; };
    const btns = [...document.querySelectorAll("#pad [data-btn], #pad .arm")].filter((e) => e.offsetParent !== null)
      .map((e) => ({ name: e.dataset.btn || e.dataset.dir, ...box(e) }));
    const bar = [...document.querySelectorAll("#bar button")].filter((e) => e.offsetParent !== null).map((e) => ({ name: e.id, ...box(e) }));
    const scr = box(document.querySelector("#screen"));
    const hits = btns.map((b) => ({ name: b.name, got: window.fs7player.hit(b.l + b.w / 2, b.t + b.h / 2) }));
    r({ W, H, btns, bar, scr, hits, scroll: [document.scrollingElement.scrollWidth, document.scrollingElement.scrollHeight],
        padShown: !!document.querySelector("#dpad").offsetParent, padToggle: !!document.querySelector("#btn-pad").offsetParent,
        scale: +getComputedStyle(document.documentElement).getPropertyValue("--pad-scale") });
  })));
}"""


def layout_checks(browser, browser_name: str, url: str, rep: Report, out: Path) -> None:
    """Every iPhone/iPad size and orientation, split view, iPadOS's desktop UA (T507)."""
    sep = "&" if "?" in url else "?"
    cases = []
    for name, w, h, dpr, ins_p, ins_l in DEVICES:
        cases.append((f"{name}-portrait", w, h, dpr, ins_p, None))
        cases.append((f"{name}-landscape", h, w, dpr, ins_l, None))
    for name, w, h in SPLITS:
        cases.append((name, w, h, 2, (24, 0, 20, 0), None))
    cases.append(("ipad-air-11-ipados-ua", 1180, 820, 2, (24, 0, 20, 0), IPADOS_UA))
    shots = out / "layouts"
    shots.mkdir(parents=True, exist_ok=True)
    print(f"layouts ({len(cases)}, {browser_name})")
    for name, w, h, dpr, inset, ua in cases:
        opts = dict(viewport={"width": w, "height": h}, device_scale_factor=dpr, has_touch=True)
        if ua:
            opts["user_agent"] = ua
        elif browser_name == "chromium":
            opts |= dict(is_mobile=True, user_agent=("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 "
                                                     "(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"))
        ctx = browser.new_context(**opts)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{url}{sep}autostart=1")
        page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000)
        page.wait_for_timeout(600)
        L = page.evaluate(LAYOUT_JS, list(inset))
        page.screenshot(path=str(shots / f"{browser_name}-{name}.png"))
        top, right, bottom, left = inset
        W, H = L["W"], L["H"]
        problems = []
        if not L["padShown"]:
            problems.append("no pad")
        if not L["padToggle"]:
            problems.append("no ✛ toggle")
        for b in L["btns"]:
            if b["l"] < left - 0.5 or b["r"] > W - right + 0.5 or b["t"] < top - 0.5 or b["b"] > H - bottom + 0.5:
                problems.append(f"{b['name']} outside the safe area")
        face = {"triangle", "circle", "cross", "square"}
        for i, a in enumerate(L["btns"]):
            for b in L["btns"][i + 1:]:
                if not {a["name"], b["name"]} & (face | {"select", "start", "l1", "l2", "r1", "r2"}):
                    continue        # the d-pad's arms meet by design
                if a["name"] in face and b["name"] in face:     # round: the circles must not touch
                    d = ((a["l"] + a["w"] / 2 - b["l"] - b["w"] / 2) ** 2 + (a["t"] + a["h"] / 2 - b["t"] - b["h"] / 2) ** 2) ** 0.5
                    if d < (a["w"] + b["w"]) / 2 - 1:
                        problems.append(f"{a['name']} overlaps {b['name']}")
                    continue
                ov = min(a["r"], b["r"]) - max(a["l"], b["l"]), min(a["b"], b["b"]) - max(a["t"], b["t"])
                if ov[0] > 1 and ov[1] > 1:
                    problems.append(f"{a['name']} overlaps {b['name']}")
            for c in L["bar"]:
                ov = min(a["r"], c["r"]) - max(a["l"], c["l"]), min(a["b"], c["b"]) - max(a["t"], c["t"])
                if ov[0] > 1 and ov[1] > 1:
                    problems.append(f"{a['name']} under {c['name']}")
        small = [b["name"] for b in L["btns"] if b["name"] in ("triangle", "circle", "cross", "square", "up", "down", "left", "right")
                 and min(b["w"], b["h"]) < 44]
        if small:
            problems.append(f"under 44 pt: {small}")
        wrong = [f"{x['name']}->{x['got']}" for x in L["hits"] if x["name"] not in x["got"]]
        if wrong:
            problems.append(f"hit test: {wrong[:4]}")
        if L["scroll"][0] > W + 1 or L["scroll"][1] > H + 1:
            problems.append(f"scrolls {L['scroll']} in {W}x{H}")
        s = L["scr"]
        if s["w"] < min(W, H) * 0.6 or s["l"] < -1 or s["r"] > W + 1:
            problems.append(f"picture {s['w']:.0f}x{s['h']:.0f}")
        if w >= 700 and h >= 700 and L["scale"] < 1.3:
            problems.append(f"pad scale {L['scale']:.2f} on a tablet")
        if errors:
            problems.append(f"page errors {errors[:2]}")
        rep.ok(f"layout {name} ({W}x{H}): pad in the safe area, thumb-sized, no overlap, no scroll", not problems,
               "; ".join(problems[:6]) or f"pad x{L['scale']:.2f}, picture {s['w']:.0f}x{s['h']:.0f}")
        if ua:      # iPadOS (desktop UA): the pad is on, and ✛ turns it off and on
            page.click("#btn-pad")
            page.wait_for_timeout(200)
            off = page.evaluate("!document.querySelector('#dpad').offsetParent")
            page.click("#btn-pad")
            page.wait_for_timeout(200)
            on = page.evaluate("!!document.querySelector('#dpad').offsetParent")
            rep.ok("iPadOS (Mac user agent, touch): pad shown, ✛ hides and shows it", L["padShown"] and off and on, f"off {off}, on {on}")
        ctx.close()


def failure_checks(browser, browser_name: str, url: str, rep: Report, out: Path) -> None:
    """What iOS does to a web game (T507): no OPFS, a full disc cache, WebGL context loss, sound
    suspended, the page hidden, the mini unreachable for sync and reports."""
    sep = "&" if "?" in url else "?"

    def page_for(q: str, route_fail: bool = False):
        ctx = browser.new_context(viewport={"width": 852, "height": 393}, has_touch=True)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        if route_fail:
            ctx.route("**/api/sync**", lambda r: r.abort())
            ctx.route("**/api/report", lambda r: r.abort())
        page.goto(f"{url}{sep}autostart=1{q}")
        page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000)
        return ctx, page, errors

    def ran(page) -> int:
        return page.evaluate("window.fs7player.stats()")["ran"]

    def play_tour_bits(page):
        # read a fair amount of disc: the reactor bridge, then a battle (new files) and back
        page.evaluate("(async () => { const q = window.fs7player.release().quick.find((q) => q.id === "
                      "'scenario-scenes-chapter-1-reactor-bridge'); await window.fs7player.quickStart(q); })()")
        page.wait_for_timeout(1500)
        page.evaluate("(async () => { await window.fs7player.poke(0x8009ABF6, [44, 1]); await window.fs7player.poke(0x8009ABF5, [2]); })()")
        page.wait_for_timeout(9000)

    print(f"failure paths ({browser_name})")
    # 1. no OPFS (private browsing, older iOS), memory capped at 4 MB: plays, stays bounded, drops and refetches
    ctx, page, errors = page_for("&noopfs=1&memcap=4")
    play_tour_bits(page)
    st = page.evaluate("window.fs7player.stats()")
    d = st["discs"][st["disk_index"]]
    r0 = st["ran"]
    page.wait_for_timeout(1500)
    rep.ok("no OPFS: plays from network + memory, memory bounded (cap 4 MB here, 64 MB by default)",
           not d["opfs"] and d["mem_mb"] <= 4.1 and ran(page) > r0 + 30 and not errors,
           f"memory {d['mem_mb']} MB, dropped {d['dropped']} chunks, heap {st.get('heap_mb')} MB, errors {errors[:2]}")
    ctx.close()
    # 2. the disc cache fills up mid-download (QuotaExceededError after 2 MB): keeps playing, says so
    ctx, page, errors = page_for("&quota=2")
    toasts: list[str] = []
    page.expose_function("__toast", lambda t: toasts.append(t))
    page.evaluate("(() => { const t = document.querySelector('#toast'); new MutationObserver(() => window.__toast(t.textContent)).observe(t, {childList: true, characterData: true, subtree: true}); })()")
    play_tour_bits(page)
    st = page.evaluate("window.fs7player.stats()")
    d = st["discs"][st["disk_index"]]
    r0 = st["ran"]
    page.wait_for_timeout(1500)
    opfs = d["opfs"]
    rep.ok("disc cache full mid-download: keeps playing from memory and tells the player",
           (not opfs) or (d["full"] and ran(page) > r0 + 30 and any("storage is full" in t for t in toasts) and not errors),
           ("no OPFS in this browser context (skipped)" if not opfs else
            f"full {d['full']}, persisted {d['persisted']}/{d['total']}, memory {d['mem_mb']} MB, toasts {toasts[-1:]}, errors {errors[:2]}"))
    ctx.close()
    # 3.-6. one page: WebGL context lost and restored; sound suspended (iOS "interrupted"); page hidden; mini unreachable
    ctx, page, errors = page_for("", route_fail=True)
    page.wait_for_timeout(1500)
    shown0 = page.evaluate("window.fs7player.stats()")["display"]["shown"]
    page.evaluate("(() => { const e = document.querySelector('#screen').getContext('webgl').getExtension('WEBGL_lose_context');"
                  " window.__lose = e; e.loseContext(); })()")
    page.wait_for_timeout(500)
    page.evaluate("window.__lose.restoreContext()")
    page.wait_for_timeout(3000)
    st = page.evaluate("window.fs7player.stats()")
    luma = page.evaluate("""(() => { const c = document.querySelector('#screen'), g = c.getContext('webgl'), px = new Uint8Array(4);
        g.readPixels(c.width >> 1, c.height >> 1, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); return g.isContextLost() ? -1 : px[3]; })()""")
    rep.ok("WebGL context lost and restored: pictures keep coming", st["display"]["shown"] > shown0 + 3 and luma != -1 and st["webgl"],
           f"shown {shown0} -> {st['display']['shown']}, context lost now: {luma == -1}")
    page.evaluate("window.fs7player.audioSuspend && window.fs7player.audioSuspend()")
    page.wait_for_timeout(400)
    q0 = ran(page)
    page.wait_for_timeout(1000)
    q1 = ran(page)
    btn = page.is_visible("#tap-sound")
    page.click("#tap-sound") if btn else None
    page.wait_for_timeout(500)
    a = page.evaluate("window.fs7player.audio()")
    rep.ok("sound suspended (a call, Siri, another app): the game keeps running, 'Tap for sound' shows, a tap resumes it",
           btn and a["state"] == "running" and q1 - q0 > 10, f"frames while suspended {q1 - q0}, button {btn}, state after tap {a['state']}")
    page.evaluate("""(() => { Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true });
                      document.dispatchEvent(new Event('visibilitychange')); })()""")
    page.wait_for_timeout(400)
    r1 = ran(page)
    page.wait_for_timeout(1000)
    r2 = ran(page)
    page.evaluate("""(() => { Object.defineProperty(document, 'visibilityState', { value: 'visible', configurable: true });
                      document.dispatchEvent(new Event('visibilitychange')); })()""")
    page.wait_for_timeout(1000)
    r3 = ran(page)
    rep.ok("page hidden: the game pauses, and runs again when shown", r2 - r1 <= 2 and r3 > r2 + 30, f"frames hidden {r2 - r1}, after {r3 - r2}")
    # the mini's sync and report API unreachable: save states stay local, the card sync retries quietly, play goes on
    page.evaluate("window.fs7player.saveSlot(4)")
    page.wait_for_timeout(1500)
    saved = page.evaluate("(async () => { const r = await new Promise((res) => { const q = indexedDB.open('fs7-player', 1);"
                          " q.onsuccess = () => { const g = q.result.transaction('kv').objectStore('kv').get('state:4'); g.onsuccess = () => res(g.result); }; });"
                          " return !!(r && r.data && r.data.length); })()")
    page.evaluate("window.fs7player.openSheet()")
    page.wait_for_timeout(800)
    page.evaluate("window.fs7player.closeSheet()")
    r4 = ran(page)
    page.wait_for_timeout(1000)
    rep.ok("mini unreachable (sync, report): save state kept in the browser, the game keeps running, no errors",
           saved and ran(page) > r4 + 30 and not errors, f"state in IndexedDB {saved}, errors {errors[:2]}")
    page.screenshot(path=str(out / f"failure-paths-{browser_name}.png"))
    ctx.close()


def run(url: str, out: Path, browser_name: str = "chromium", headed: bool = False) -> dict:
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    rep = Report()
    sep = "&" if "?" in url else "?"
    with sync_playwright() as p:
        bt = getattr(p, browser_name)
        browser = bt.launch(args=CHROMIUM_ARGS if browser_name == "chromium" else [], headless=not headed)
        layouts = [("portrait", {"width": 390, "height": 844}), ("landscape", {"width": 844, "height": 390})]
        for name, vp in layouts:
            print(f"phone {name} ({vp['width']}x{vp['height']}, touch, {browser_name})")
            opts = dict(viewport=vp, device_scale_factor=3, has_touch=True)
            if browser_name == "chromium":
                opts |= dict(is_mobile=True, user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) "
                             "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1")
            ctx = browser.new_context(**opts)
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            t = time.time()
            page.goto(f"{url}{sep}autostart=1")
            ready = page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000) is not None
            rep.ok(f"{name}: boots and starts", ready, f"{time.time() - t:.1f} s")
            rep.ok(f"{name}: cross-origin isolated (SharedArrayBuffer)", page.evaluate("crossOriginIsolated"))
            page.wait_for_timeout(2500)
            st = page.evaluate("window.fs7player.stats()")
            rep.ok(f"{name}: the emulator runs", st["ran"] > 60, f"{st['ran']} frames, {st['display']['shown']} shown")
            rep.ok(f"{name}: touch pad shown", page.is_visible("#dpad") and page.is_visible("#face"))
            page.screenshot(path=str(out / f"phone-{name}.png"))
            # each button: a touch at its centre presses exactly that button
            pts = page.evaluate("""() => [...document.querySelectorAll('#pad [data-btn], #pad .arm')].map(e => {
                const r = e.getBoundingClientRect(); return {name: e.dataset.btn || e.dataset.dir,
                x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height}; })""")
            cdp = ctx.new_cdp_session(page) if browser_name == "chromium" else None

            def touch(points: list[tuple[float, float]], kind: str = "touchStart"):
                if cdp:
                    cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": y, "id": i}
                                                                                        for i, (x, y) in enumerate(points)]})
                else:   # WebKit: synthesize pointer events (same handler path)
                    page.evaluate("""([pts, kind]) => {
                      const pad = document.querySelector('#pad');
                      const type = {touchStart: 'pointerdown', touchMove: 'pointermove', touchEnd: 'pointerup'}[kind];
                      (kind === 'touchEnd' ? (window.__live || []) : pts).forEach((p, i) => pad.dispatchEvent(new PointerEvent(type,
                        {pointerId: 10 + i, pointerType: 'touch', clientX: p[0], clientY: p[1], bubbles: true, cancelable: true})));
                      window.__live = kind === 'touchEnd' ? [] : pts; }""", [points, kind])
                page.wait_for_timeout(60)

            def release():
                touch([], "touchEnd")
                page.wait_for_timeout(60)

            bad = []
            for b in pts:
                touch([(b["x"], b["y"])])
                got = bits(page.evaluate("window.fs7player.mask()"))
                release()
                if got != [b["name"]]:
                    bad.append(f"{b['name']}->{got}")
            rep.ok(f"{name}: every button presses itself ({len(pts)})", not bad, ", ".join(bad) or "all")
            rep.ok(f"{name}: released = nothing pressed", page.evaluate("window.fs7player.mask()") == 0)
            pos = {b["name"]: b for b in pts}
            # slide a thumb from cross to circle without lifting
            touch([(pos["cross"]["x"], pos["cross"]["y"])])
            a = bits(page.evaluate("window.fs7player.mask()"))
            touch([(pos["circle"]["x"], pos["circle"]["y"])], "touchMove")
            b2 = bits(page.evaluate("window.fs7player.mask()"))
            release()
            rep.ok(f"{name}: slide ✕ -> ○", a == ["cross"] and b2 == ["circle"], f"{a} -> {b2}")
            # d-pad diagonal: between up and right
            up, right = pos["up"], pos["right"]
            touch([(right["x"] - right["w"] * 0.1, up["y"] + up["h"] * 0.1)])
            diag = bits(page.evaluate("window.fs7player.mask()"))
            release()
            rep.ok(f"{name}: d-pad diagonal presses up+right", sorted(diag) == ["right", "up"], diag)
            # slide round the d-pad: left -> down
            touch([(pos["left"]["x"], pos["left"]["y"])])
            l1 = bits(page.evaluate("window.fs7player.mask()"))
            touch([(pos["down"]["x"], pos["down"]["y"])], "touchMove")
            l2 = bits(page.evaluate("window.fs7player.mask()"))
            release()
            rep.ok(f"{name}: slide round the d-pad left -> down", l1 == ["left"] and l2 == ["down"], f"{l1} -> {l2}")
            # two fingers: d-pad right + circle
            touch([(right["x"], right["y"]), (pos["circle"]["x"], pos["circle"]["y"])])
            two = bits(page.evaluate("window.fs7player.mask()"))
            page.screenshot(path=str(out / f"phone-{name}-two-fingers.png"))
            release()
            rep.ok(f"{name}: two fingers at once (→ + ○)", sorted(two) == ["circle", "right"], two)
            # the page must not scroll or zoom from a touch drag
            sy = page.evaluate("[scrollX, scrollY, visualViewport ? visualViewport.scale : 1]")
            rep.ok(f"{name}: no scroll or zoom", sy == [0, 0, 1], sy)
            rep.ok(f"{name}: no page errors", not errors, errors[:3])
            ctx.close()
        # ---------------------------------------------------------------- sound and picture paths (T306)
        for label, q in (("AudioWorklet + shared ring", ""), ("AudioWorklet + MessagePort (no SharedArrayBuffer)", "&nosab=1"),
                         ("ScriptProcessor fallback", "&scriptaudio=1"), ("ScriptProcessor, no SharedArrayBuffer", "&scriptaudio=1&nosab=1"),
                         ("48 kHz device, resampled (as iOS)", "&rate=48000")):
            ctx = browser.new_context(viewport={"width": 844, "height": 390}, has_touch=True)
            page = ctx.new_page()
            page.goto(f"{url}{sep}autostart=1{q}")
            page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000)
            page.wait_for_timeout(1500)
            page.evaluate("window.fs7player.resetStats(); window.fs7player.audio()")
            page.wait_for_timeout(5000)
            a = page.evaluate("window.fs7player.audio()")
            st = page.evaluate("window.fs7player.stats()")
            d = st["display"]
            rep.ok(f"sound: {label}: playing ({a['path']}, {a['rate']} Hz)", a["state"] == "running" and a["played"] > 44100 and (st["under"] <= 1 or not headed),
                   f"played {a['played']}, peak {a['peak']:.2f}, underruns {st['under']}" + ("" if headed else " (headless: timers throttled, not judged)"))
            rep.ok(f"picture: {label}: WebGL, frames shown", st["webgl"] and d["shown"] > 30,
                   f"emulated {st['ran']}, pictures {st['pictures']}, shown {d['shown']}, dropped {d['dropped']}, shared {st['shared']}")
            ctx.close()
        # ---------------------------------------------------------------- desktop: keyboard + gamepad
        print(f"desktop (1280x800, keyboard + scripted gamepad, {browser_name})")
        ctx = browser.new_context(viewport={"width": 1280, "height": 800})
        ctx.add_init_script(FAKE_PAD)
        page = ctx.new_page()
        page.goto(f"{url}{sep}autostart=1")
        page.wait_for_function("window.fs7player && window.fs7player.started()", timeout=120000)
        rep.ok("desktop: no touch pad", not page.is_visible("#dpad"))
        bad = []
        for key, want in (("KeyX", "circle"), ("KeyZ", "cross"), ("KeyS", "triangle"), ("KeyA", "square"),
                          ("Enter", "start"), ("ArrowUp", "up"), ("ArrowLeft", "left"), ("KeyQ", "l1"), ("Digit2", "r2")):
            page.keyboard.down(key)
            page.wait_for_timeout(30)
            got = bits(page.evaluate("window.fs7player.mask()"))
            page.keyboard.up(key)
            if got != [want]:
                bad.append(f"{key}->{got}")
        rep.ok("desktop: keyboard maps (X ○, Z ✕, S △, A □, Enter, arrows, Q L1, 2 R2)", not bad, ", ".join(bad) or "all")
        page.evaluate("window.__connect()")
        page.wait_for_timeout(200)
        bad = []
        for idx, want in ((0, "cross"), (1, "circle"), (2, "square"), (3, "triangle"), (9, "start"), (12, "up"), (5, "r1")):
            page.evaluate(f"window.__press({idx}, true)")
            page.wait_for_function(f"window.fs7player.mask() !== 0", timeout=1000)
            got = bits(page.evaluate("window.fs7player.mask()"))
            page.evaluate(f"window.__press({idx}, false)")
            page.wait_for_function("window.fs7player.mask() === 0", timeout=1000)
            if got != [want]:
                bad.append(f"{idx}->{got}")
        page.evaluate("window.__axis(0, -1)")
        page.wait_for_function("window.fs7player.mask() !== 0", timeout=1500)
        stick = bits(page.evaluate("window.fs7player.mask()"))
        page.evaluate("window.__axis(0, 0)")
        rep.ok("gamepad: standard mapping (bottom ✕, right ○, left □, top △, start, d-pad, R1)", not bad, ", ".join(bad) or "all")
        rep.ok("gamepad: left stick", stick == ["left"], stick)
        page.screenshot(path=str(out / "desktop.png"))
        demo_checks(page, rep, out)
        page.click("#btn-menu")
        page.wait_for_timeout(300)
        page.screenshot(path=str(out / "desktop-menu.png"))
        ctx.close()
        layout_checks(browser, browser_name, url, rep, out)
        failure_checks(browser, browser_name, url, rep, out)
        browser.close()
    ok = all(r["ok"] for r in rep.rows)
    res = {"ok": ok, "browser": browser_name, "checks": rep.rows, "when": time.strftime("%Y-%m-%d %H:%M")}
    (out / f"check-{browser_name}.json").write_text(json.dumps(res, indent=1))
    print(f"{sum(r['ok'] for r in rep.rows)}/{len(rep.rows)} passed; screenshots in {out}")
    return res


def demo_checks(page, rep, out: Path) -> None:
    """Demo: Reactor's own disc (T310): untouched until its quick start, then in
    the drive for it; New game puts the regular disc 1 back."""
    demo = page.evaluate("window.fs7player.demoIndex()")
    if demo is None:
        rep.ok("demo disc: the release has none (skipped)", True)
        return
    st = page.evaluate("window.fs7player.stats()")
    d = st["discs"][demo]
    rep.ok("demo disc: not fetched before Demo: Reactor", d["have"] == 0 and d["net"] == 0 and st["disk_index"] == 0,
           f"{d['name']}: {d['have']}/{d['total']} chunks, {d['net']} bytes, disc in {st['disk_index']}")
    q = page.evaluate("window.fs7player.release().quick.find((q) => q.id === 'demo-reactor')")
    page.evaluate("(q) => window.fs7player.quickStart(q)", q)
    page.wait_for_function(f"window.fs7player.diskIndex() === {demo}", timeout=60000)
    page.wait_for_timeout(3000)
    st = page.evaluate("window.fs7player.stats()")
    rep.ok("demo disc: Demo: Reactor boots it", st["disk_index"] == demo and st["discs"][demo]["have"] > 0,
           f"disc in {st['disk_index']}, {st['discs'][demo]['have']} chunks cached")
    # at the title, Continue, Slot 1, File 01 (with a save on the card the hand starts on Continue)
    def ram(addr: int, n: int) -> list[int]:
        return page.evaluate("([a, n]) => window.fs7player.ram(a, n)", [addr & 0x1FFFFF, n])
    page.evaluate("window.fs7player.setSpeed(2)")
    t = time.time()
    field = 0
    while time.time() - t < 90 and not field:
        page.evaluate("window.fs7player.press('circle', 120)")
        page.wait_for_timeout(820)
        b = ram(0x8009A05C, 2)
        field = b[0] | b[1] << 8
    page.evaluate("window.fs7player.setSpeed(1)")
    page.wait_for_timeout(3000)
    party = ram(0x8009C6E4 + 0x4F8, 3)
    rep.ok("demo disc: Continue from the demo card loads the reactor's door with all three",
           field == 119 and party == [0, 1, 2] and page.evaluate("window.fs7player.diskIndex()") == demo,
           f"field {field}, party {party}")
    page.screenshot(path=str(out / "demo-reactor.png"))
    page.evaluate("window.fs7player.newGame()")
    page.wait_for_function("window.fs7player.diskIndex() === 0", timeout=60000)
    page.wait_for_timeout(2000)
    st = page.evaluate("window.fs7player.stats()")
    rep.ok("demo disc: New game puts the regular disc 1 back", st["disk_index"] == 0, f"disc in {st['disk_index']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8473/")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--browser", choices=["chromium", "webkit"], default="chromium")
    ap.add_argument("--headed", action="store_true", help="a real window: judges underruns too (headless timers are throttled)")
    ap.add_argument("--serve", action="store_true", help="start a player server on a free port for the check")
    ap.add_argument("--releases", help="with --serve: releases folder (default out/release/)")
    a = ap.parse_args(argv)
    if a.out is None:
        from ... import config
        from ...tasks import channel
        a.out = config.OUT / channel() / "player-check"
    if a.serve:
        with serve(a.releases) as url:
            return 0 if run(url, a.out, a.browser, a.headed)["ok"] else 1
    return 0 if run(a.url, a.out, a.browser, a.headed)["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

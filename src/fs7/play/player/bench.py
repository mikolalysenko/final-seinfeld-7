"""Performance numbers for the two ways to play a build in a browser (T300).

* ``stream``: the server-side `fs7 play` page (JPEG frames + PCM over a
  WebSocket from the emulator on the mini).
* ``player``: the release player (the core runs in the browser as wasm).

Both are measured the same way in Playwright: frames presented per second and
the frame-interval histogram, audio underruns (the worklet ran dry after it
started), bytes received per second, and input-to-photon latency (open FF7's
field menu with △ and time until the picture changes; the game itself needs a
few frames for that, the same in both). Optional CPU throttling (``--cpu 4``
~ a mid-range phone against an M-series Mac) and network emulation (``--net
wifi``: 40 ms RTT, 20 Mbit/s) and a phone viewport (``--phone``).

    uv run --with playwright python -m fs7.play.player.bench stream --url http://127.0.0.1:8490 \
        --scene scenario:scenes-chapter-1/reactor-bridge --phone --cpu 4
    uv run --with playwright python -m fs7.play.player.bench player --url http://127.0.0.1:8491/?qs=... --browser webkit

Prints one JSON object (and writes it with --out).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

# Chromium flags for measuring like a phone in the foreground: the real GPU (headless defaults to
# SwiftShader, software GL) and no background throttling. Headless Chromium still runs
# requestAnimationFrame at ~15 Hz even on a blank page, so timing numbers come from --headed.
CHROMIUM_ARGS = ["--autoplay-policy=no-user-gesture-required", "--disable-background-timer-throttling",
                 "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                 "--use-angle=metal", "--ignore-gpu-blocklist", "--enable-gpu"]

# Hooks for the stream page: frame presents (drawImage on the screen canvas), WebSocket bytes,
# and an underrun counter patched into its audio worklet.
STREAM_HOOKS = r"""
(() => {
  const B = window.__bench = { draws: [], bytes: 0, under: 0, blocks: 0 };
  const draw = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function (...a) {
    if (this.canvas && this.canvas.id === "screen") B.draws.push(performance.now());
    return draw.apply(this, a);
  };
  const WS = window.WebSocket;
  window.WebSocket = function (...a) {
    const ws = new WS(...a);
    ws.addEventListener("message", (e) => { B.bytes += typeof e.data === "string" ? e.data.length : e.data.byteLength; });
    return ws;
  };
  window.WebSocket.prototype = WS.prototype;
  Object.assign(window.WebSocket, { OPEN: 1, CLOSED: 3, CONNECTING: 0, CLOSING: 2 });
  if (window.AudioWorklet) {
    const add = AudioWorklet.prototype.addModule;
    AudioWorklet.prototype.addModule = async function (url, opts) {
      let src = await (await fetch(url)).text();
      src = src.replace("process(_, outputs) {", "process(_, outputs) { this.blocks = (this.blocks||0)+1; " +
        "if (this.started && this.n < 256) this.under = (this.under||0)+1; if (this.n >= 4) this.started = true; " +
        "if (this.blocks % 50 === 0) this.port.postMessage({bench: true, under: this.under||0, blocks: this.blocks});");
      return add.call(this, URL.createObjectURL(new Blob([src], { type: "text/javascript" })), opts);
    };
    const Node = window.AudioWorkletNode;
    window.AudioWorkletNode = function (...a) {
      const n = new Node(...a);
      n.port.addEventListener("message", (e) => { if (e.data && e.data.bench) { B.under = e.data.under; B.blocks = e.data.blocks; } });
      n.port.start();
      return n;
    };
    window.AudioWorkletNode.prototype = Node.prototype;
  }
})();
"""


def hist(intervals: list[float]) -> dict:
    edges = [0, 12, 20, 25, 34, 50, 100, 1e9]
    names = ["<12ms", "12-20", "20-25", "25-34", "34-50", "50-100", ">100ms"]
    out = {n: 0 for n in names}
    for v in intervals:
        for i in range(len(names)):
            if edges[i] <= v < edges[i + 1]:
                out[names[i]] += 1
                break
    return out


def summarize(draws: list[float], seconds: float) -> dict:
    iv = [b - a for a, b in zip(draws, draws[1:])]
    if not iv:
        return {"fps": 0}
    iv_sorted = sorted(iv)
    p = lambda q: round(iv_sorted[min(len(iv_sorted) - 1, int(q * len(iv_sorted)))], 1)   # noqa: E731
    return {"fps": round(len(draws) / seconds, 1), "frame_ms_median": round(statistics.median(iv), 1),
            "frame_ms_sd": round(statistics.pstdev(iv), 1), "dropped_pct_of_60": round(max(0.0, 100 * (1 - len(draws) / seconds / 60)), 1),
            "frame_ms_p95": p(0.95), "frame_ms_p99": p(0.99), "frame_ms_max": round(max(iv), 1),
            "long_frames_over_34ms": sum(1 for v in iv if v > 34), "histogram": hist(iv)}


def run(mode: str, url: str, scene: str, phone: bool, cpu: float, net: str, browser_name: str, seconds: float,
        out: Path | None, state: str | None = None, settle: float = 2, profile: Path | None = None,
        headed: bool = False) -> dict:
    from playwright.sync_api import sync_playwright
    res: dict = {"mode": mode, "url": url, "browser": browser_name, "phone": phone, "cpu_throttle": cpu, "net": net, "headed": headed,
                 "when": time.strftime("%Y-%m-%d %H:%M")}
    with sync_playwright() as p:
        bt = getattr(p, browser_name)
        args = CHROMIUM_ARGS if browser_name == "chromium" else []
        opts = dict(viewport={"width": 1280, "height": 800})
        if phone:
            opts = dict(viewport={"width": 844, "height": 390}, device_scale_factor=3, has_touch=True)
            if browser_name == "chromium":
                opts["is_mobile"] = True
        if profile:      # a kept profile: the disc cache survives between runs (warm load)
            browser = None
            ctx = bt.launch_persistent_context(str(profile), args=args, headless=not headed, **opts)
        else:
            browser = bt.launch(args=args, headless=not headed)
            ctx = browser.new_context(**opts)
        if mode == "stream":
            ctx.add_init_script(STREAM_HOOKS)
        page = ctx.pages[0] if profile and ctx.pages else ctx.new_page()
        page.on("console", lambda m: m.type == "error" and print("  console:", m.text, file=sys.stderr))
        cdp = None
        if browser_name == "chromium" and (cpu > 1 or net != "none"):
            cdp = ctx.new_cdp_session(page)
            if cpu > 1:
                cdp.send("Emulation.setCPUThrottlingRate", {"rate": cpu})
            if net == "wifi":
                cdp.send("Network.enable")
                cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": 40,
                                                               "downloadThroughput": 20e6 / 8, "uploadThroughput": 10e6 / 8})
        t_load = time.time()
        page.goto(url)
        if mode == "stream":
            page.wait_for_function("document.querySelector('#dot').classList.contains('ok')", timeout=20000)
            from ... import config
            cue = str(config.OUT / "main" / "final-seinfeld-7-disc1.cue")
            page.evaluate(f"window.fs7cmd('scene', {{id: {json.dumps(scene)}, image: {json.dumps(cue)}}})")
            page.wait_for_function("(s => s.game && s.game.idle && !s.busy)(window.fs7.status())", timeout=180000)
            res["ready_s"] = round(time.time() - t_load, 1)
            page.click("#btn-sound")
            page.wait_for_timeout(2000)
            page.evaluate("window.__bench.draws = []; window.__bench.bytes = 0; window.__bench.t0 = performance.now();"
                          "window.__bench.u0 = window.__bench.under;")
            page.wait_for_timeout(int(seconds * 1000))
            b = page.evaluate("({draws: window.__bench.draws, bytes: window.__bench.bytes, under: window.__bench.under - "
                              "window.__bench.u0, blocks: window.__bench.blocks, t: performance.now() - window.__bench.t0})")
            res |= summarize(b["draws"], b["t"] / 1000)
            res["kbytes_per_s"] = round(b["bytes"] / (b["t"] / 1000) / 1024, 1)
            res["audio_underruns"] = b["under"]
            res["audio_underruns_per_min"] = round(b["under"] / (b["t"] / 60000), 1)
            res["latency_ms"] = latency(page, mode)
        else:
            page.wait_for_function("window.fs7player && window.fs7player.ready()", timeout=300000)
            res["ready_s"] = round(time.time() - t_load, 1)
            res["load"] = page.evaluate("window.fs7player.loadInfo()")
            page.evaluate("window.fs7player.start()")
            if state:
                page.evaluate("(b) => window.fs7player.loadState(Uint8Array.from(atob(b), c => c.charCodeAt(0)))", state)
            page.wait_for_timeout(int(settle * 1000))
            page.evaluate("window.fs7player.resetStats()")
            page.wait_for_timeout(int(seconds * 1000))
            st = page.evaluate("window.fs7player.stats()")
            secs = st["t"] / 1000
            if "presents" in st:             # T300's player: pictures drawn in the worker
                res |= summarize(st["presents"], secs)
                res["unique_pictures_per_s"] = res.pop("fps")
            else:                            # T306: drawn on the page's refresh
                d = st["display"]
                made = max(1, st.get("pictures", 0))
                res |= {"unique_pictures_per_s": round(made / secs, 1), "shown_per_s": round(d["shown"] / secs, 1),
                        "dropped_pct": round(100 * d["dropped"] / made, 2), "refresh_ms_mean": d["refresh_ms_mean"],
                        "refresh_ms_sd": d["refresh_ms_sd"], "refresh_ms_p95": d["refresh_ms_p95"],
                        "refresh_ms_max": d["refresh_ms_max"], "late_refreshes": d["late_refreshes"],
                        "audio_path": st.get("audioPath"), "webgl": st.get("webgl"), "shared": st.get("shared")}
            res["fps"] = round(st["ran"] / secs, 1)       # emulated frames per second
            res["emu_ms_median"] = st.get("emu_ms_median")
            res["emu_ms_p95"] = st.get("emu_ms_p95")
            res["audio_target_ms"] = round(st.get("target", 0) / 88.2, 1)
            res["kbytes_per_s"] = round(sum(d["net"] for d in st["discs"]) / 1024 / max(1, time.time() - t_load), 1)
            res["discs"] = st["discs"]
            res["audio_underruns"] = st["under"]
            res["audio_underruns_per_min"] = round(st["under"] / (st["t"] / 60000), 1)
            res["latency_ms"] = latency(page, mode)
        (browser or ctx).close()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def latency(page, mode: str, tries: int = 5) -> dict:
    """Open and close FF7's field menu (△, then ✕): ms from the key event to the first presented
    frame whose picture differs a lot from the frame before the press."""
    probe = """async ([mode, key]) => {
      const grab = async () => mode === 'stream' ? (() => { const c = document.querySelector('#screen');
          const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let s = 0;
          for (let i = 0; i < d.length; i += 64) s += d[i] + d[i+1] + d[i+2]; return s / (d.length / 64); })()
        : await window.fs7player.luma();
      const before = await grab();
      const t0 = performance.now();
      document.body.dispatchEvent(new KeyboardEvent('keydown', {code: key, key: key, bubbles: true}));
      setTimeout(() => document.body.dispatchEvent(new KeyboardEvent('keyup', {code: key, key: key, bubbles: true})), 120);
      for (;;) {
        await new Promise((r) => requestAnimationFrame(r));
        const v = await grab();
        if (Math.abs(v - before) > 6) return performance.now() - t0;
        if (performance.now() - t0 > 3000) return null;
      }
    }"""
    vals = []
    for _ in range(tries):
        v = page.evaluate(probe, [mode, "KeyS"])     # △ opens the menu
        if v is not None:
            vals.append(v)
        page.wait_for_timeout(900)
        page.evaluate(probe, [mode, "KeyZ"])         # ✕ closes it
        page.wait_for_timeout(1200)
    return {"samples": [round(v) for v in vals], "median": round(statistics.median(vals)) if vals else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["stream", "player"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--scene", default="scenario:scenes-chapter-1/reactor-bridge")
    ap.add_argument("--phone", action="store_true")
    ap.add_argument("--cpu", type=float, default=1)
    ap.add_argument("--net", choices=["none", "wifi"], default="none")
    ap.add_argument("--browser", choices=["chromium", "webkit"], default="chromium")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--state", type=Path, help="player: load this save state first (the same moment as --scene)")
    ap.add_argument("--settle", type=float, default=2, help="seconds to run before measuring")
    ap.add_argument("--profile", type=Path, help="browser profile folder kept between runs (warm cache)")
    ap.add_argument("--headed", action="store_true", help="a real window (real display refresh): use for timing numbers")
    a = ap.parse_args(argv)
    import base64
    state = base64.b64encode(a.state.read_bytes()).decode() if a.state else None
    run(a.mode, a.url, a.scene, a.phone, a.cpu, a.net, a.browser, a.seconds, a.out, state, a.settle, a.profile, a.headed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The release player on phones and tablets, scenario by scenario (T507).

Runs real game moments in the player page, in Chromium and WebKit, at a phone
or iPad viewport, with the CPU slowed like a phone and the network shaped like
Wi-Fi or a cellular link, and records what a player would feel:

* fps (emulated frames per second), pictures dropped before the screen, audio
  underruns, emulator ms per frame (median, p95);
* stalls: the longest time the emulator worker was busy in one wake
  (``tick_ms_max``; a synchronous disc read on a cache miss shows up here),
  wakes over 50 ms, and per disc the synchronous reads (count, total, longest);
* input latency (△ opens the field menu, ms to a changed picture; field only);
* load times: ``battle``: frames and seconds from the battle request to the
  battle lit; ``world``: to the world map; ``cold``: page load to ready and to
  the title picture.

Scenarios (each in a fresh browser context, so the disc cache starts empty
unless ``--warm``):

    field   the reactor bridge (MD1_1) quick start, walking
    battle  the same state, battle 300 requested (FF7's first fight), then Circle a few turns
    movie   the intro quick start: OPENINGE, an MDEC movie with XA sound
    world   the same field, a jump to the world map (outside Kalm), walking
    cold    a first visit: page load, boot to the title

The network is shaped by a small proxy in front of the player server (both
browsers alike): a round trip per request and one shared bandwidth.

    uv run --with playwright==1.64.1 python -m fs7.play.player.mobilebench \\
        --releases out/task-T507/releases --release cand-main --browser webkit --device phone --net cell

Writes one JSON per run and prints a summary row (``--out``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

from .bench import CHROMIUM_ARGS

# viewport, scale, mobile UA (Chromium only; WebKit keeps its own UA)
DEVICES = {
    "phone": dict(viewport={"width": 852, "height": 393}, device_scale_factor=3),        # iPhone 15/16 Pro, landscape
    "phone-portrait": dict(viewport={"width": 393, "height": 852}, device_scale_factor=3),
    "ipad": dict(viewport={"width": 1180, "height": 820}, device_scale_factor=2),        # iPad Air 11", landscape
    "ipad-portrait": dict(viewport={"width": 820, "height": 1180}, device_scale_factor=2),
}
IPHONE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 "
             "(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1")
# round trip (ms), bandwidth (Mbit/s)
NETS = {"local": None, "wifi": (40, 20.0), "cell": (150, 5.0)}
SCENARIOS = ["field", "battle", "movie", "world", "cold"]
# "tour": battle 300 in and out (enemies killed, Circle through the spoils), then map jumps; each step
# must finish within 90 s (a hang is an error). With ?cdwait=<ms> it checks the drive's waits.
TOUR_JUMPS = [("MD1_2", (118, 3549, 30574, 60, 128)), ("NRTHMK", (119, 858, -3047, 6, 192)),
              ("MDS7", (151, 1487, -256, 109, 192)), ("ELM", (335, -589, -925, 99, 128))]

# RAM (fs7.emu.ram, fs7.emu.world)
REQUEST, REQUEST_ARG, JUMP_TRIANGLE, JUMP_DIRECTION = 0x8009ABF5, 0x8009ABF6, 0x8009AC16, 0x8009AC18
MODULE, FIELD_SCRIPT, FIELD_MAGIC, WORLD_POS = 0x8009A1C8, 0x80115000, 0x0502, 0x8010A560
FIELD_ID, FIELD_TICK, ACTORS, ACTOR_SIZE = 0x8009A05C, 0x8009ABF4, 0x800F83E0, 0x68


# ---------------------------------------------------------------- the network shaper
class Shaper:
    """An HTTP proxy that adds `rtt_ms` before each request is forwarded and
    sends every response body through one token bucket of `mbit` Mbit/s."""

    HOP = {"transfer-encoding", "connection", "keep-alive", "content-encoding", "host"}

    def __init__(self, upstream: str, rtt_ms: float, mbit: float):
        self.upstream, self.rtt, self.rate = upstream.rstrip("/"), rtt_ms / 1000, mbit * 1e6 / 8
        self.t_free = 0.0
        self.bytes = 0
        self.url = ""
        self._loop = None
        self._ready = threading.Event()

    async def _take(self, n: int) -> None:
        now = time.monotonic()
        self.t_free = max(self.t_free, now) + n / self.rate
        self.bytes += n
        await asyncio.sleep(max(0.0, self.t_free - now))

    async def _handle(self, request):
        from aiohttp import web
        await asyncio.sleep(self.rtt)
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in self.HOP}
        async with self._session.request(request.method, self.upstream + request.path_qs, headers=headers,
                                         data=body or None, auto_decompress=False) as r:
            resp = web.StreamResponse(status=r.status, headers={k: v for k, v in r.headers.items()
                                                                 if k.lower() not in self.HOP})
            await resp.prepare(request)
            try:
                async for chunk in r.content.iter_chunked(16384):
                    await self._take(len(chunk))
                    await resp.write(chunk)
                await resp.write_eof()
            except (ConnectionError, asyncio.CancelledError):    # the browser went away (a closed page)
                pass
            return resp

    def _run(self):
        from aiohttp import ClientSession, TCPConnector, web
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        async def main():
            self._session = ClientSession(connector=TCPConnector(limit=0))
            app = web.Application(client_max_size=64 << 20)
            app.router.add_route("*", "/{tail:.*}", self._handle)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            self.url = f"http://127.0.0.1:{port}/"
            self._ready.set()
            while True:
                await asyncio.sleep(3600)
        self._loop.run_until_complete(main())

    def start(self) -> str:
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait(10)
        return self.url


# ---------------------------------------------------------------- page helpers
JS = r"""
window.__b = {
  sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
  u8: async (a) => (await window.fs7player.ram(a, 1))[0],
  u16: async (a) => { const b = await window.fs7player.ram(a, 2); return b[0] | b[1] << 8; },
  s32: async (a) => { const b = await window.fs7player.ram(a, 4); return (b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24); },
  bright: async () => (await window.fs7player.luma()) / 3,
  emuFrames: async () => (await window.fs7player.stats()).ran,
};
"""


def _stats_row(page, secs_hint: float | None = None) -> dict:
    st = page.evaluate("window.fs7player.stats()")
    secs = st["t"] / 1000
    d = st["display"]
    made = max(1, st.get("pictures", 0))
    discs = st["discs"]
    return {
        "seconds": round(secs, 1), "fps": round(st["ran"] / secs, 1), "pictures_per_s": round(made / secs, 1),
        "shown_per_s": round(d["shown"] / secs, 1), "dropped_pct": round(100 * d["dropped"] / made, 2),
        "refresh_ms_mean": d["refresh_ms_mean"], "refresh_ms_max": d["refresh_ms_max"],
        "emu_ms_median": round(st["emu_ms_median"] or 0, 2), "emu_ms_p95": round(st["emu_ms_p95"] or 0, 2),
        "tick_ms_max": st.get("tick_ms_max"), "stalls_over_50ms": st.get("stalls_over_50ms"), "stall_ms": st.get("stall_ms"),
        "audio_underruns": st["under"], "audio_target_ms": round(st.get("target", 0) / 88.2, 1), "audio_path": st.get("audioPath"),
        "sync_reads": sum(x["sync_fetches"] for x in discs), "sync_ms": sum(x["sync_ms"] for x in discs),
        "sync_ms_max": max([x.get("sync_ms_max", 0) for x in discs] or [0]),
        "cached_pct": round(100 * sum(x["have"] for x in discs[:1]) / max(1, discs[0]["total"]), 1),
        "net_mb": round(sum(x["net"] for x in discs) / 1e6, 2), "opfs": all(x["opfs"] for x in discs[:1]),
        "drive_waits": sum(x.get("waits", 0) for x in discs), "drive_wait_ms_max": max([x.get("wait_ms_max", 0) for x in discs] or [0]),
        "drive_wait_ms": sum(x.get("wait_ms", 0) for x in discs), "mem_mb": sum(x.get("mem_mb", 0) for x in discs),
        "heap_mb": st.get("heap_mb"), "cd_waits_core": st.get("cd_waits"),
        "sync_log": discs[0].get("sync_log"),
    }


def _latency(page, tries: int = 4) -> dict:
    from .bench import latency
    return latency(page, "player", tries)


def _load_quick(page, qid: str) -> None:
    page.evaluate("""async (id) => { const q = window.fs7player.release().quick.find((q) => q.id === id);
                      await window.fs7player.quickStart(q); }""", qid)


def scenario(page, name: str, seconds: float) -> dict:
    out: dict = {}
    page.evaluate(JS)
    if name == "cold":
        # first visit: measured from the start (page load to ready is in the caller)
        t0 = time.time()
        page.evaluate("window.fs7player.resetStats()")
        title = None
        while time.time() - t0 < max(seconds, 40):
            page.wait_for_timeout(500)
            if title is None and page.evaluate("window.__b.bright()") > 20:
                title = round(time.time() - t0, 1)
                out["title_frames"] = page.evaluate("window.__b.emuFrames()")
            if title is not None and time.time() - t0 > seconds:
                break
        out["start_to_title_s"] = title
        out |= _stats_row(page)
        return out
    qid = "movie-openinge" if name == "movie" else "scenario-scenes-chapter-1-reactor-bridge"
    _load_quick(page, qid)
    page.wait_for_timeout(1500)
    page.evaluate("window.fs7player.resetStats(); window.fs7player.audio()")
    if name == "field":
        t0 = time.time()
        k = 0
        while time.time() - t0 < seconds:
            page.evaluate("(d) => window.fs7player.hold(d)", ["up", "right", "down", "left"][k % 4])
            page.wait_for_timeout(1200)
            k += 1
        page.evaluate("window.fs7player.hold(null)")
        out |= _stats_row(page)
        out["latency_ms"] = _latency(page)
    elif name == "battle":
        page.evaluate(f"""async () => {{ await window.fs7player.poke({REQUEST_ARG}, [300 & 255, 300 >> 8]);
                                         await window.fs7player.poke({REQUEST}, [2]); }}""")
        t0 = time.time()
        f0 = 0
        dark = False
        lit = None
        while time.time() - t0 < 60:
            b = page.evaluate("window.__b.bright()")
            loaded = page.evaluate(f"(async () => (await window.__b.u16({FIELD_SCRIPT})) !== {FIELD_MAGIC})()")
            if loaded and b < 1:
                dark = True
            if dark and b >= 10:
                lit = time.time() - t0
                break
            page.wait_for_timeout(50)
        out["battle_lit_s"] = round(lit, 2) if lit is not None else None
        out["battle_lit_frames"] = page.evaluate("window.__b.emuFrames()") - f0 if lit is not None else None
        # a few turns: Circle once a second (attack, pick the target, confirm)
        t1 = time.time()
        while time.time() - t1 < seconds:
            page.evaluate("window.fs7player.press('circle', 100)")
            page.wait_for_timeout(1000)
        out |= _stats_row(page)
        out["audio"] = page.evaluate("window.fs7player.audio()")
    elif name == "movie":
        page.evaluate("window.fs7player.press('circle', 100)")
        page.wait_for_timeout(int(seconds * 1000))
        out |= _stats_row(page)
        out["audio"] = page.evaluate("window.fs7player.audio()")
    elif name == "tour":
        out["steps"] = tour(page)
        out["tour_ok"] = all(st.get("s") is not None for st in out["steps"])
        out |= _stats_row(page)
    elif name == "world":
        page.evaluate(f"""async () => {{ const fp = window.fs7player;
            await fp.poke({REQUEST_ARG}, [1, 0, 0, 0, 0, 0]); await fp.poke({JUMP_TRIANGLE}, [0, 0]);
            await fp.poke({JUMP_DIRECTION}, [0]); await fp.poke({REQUEST}, [1]); }}""")
        t0 = time.time()
        on = None
        while time.time() - t0 < 60:
            ok = page.evaluate(f"""(async () => {{ const B = window.__b; const x = await B.s32({WORLD_POS}), z = await B.s32({WORLD_POS + 8});
                return (await B.u8({MODULE})) === 7 && (await B.u16({FIELD_SCRIPT})) !== {FIELD_MAGIC} && x > 0 && z > 0 && x < 294912 && z < 229376
                       && (await B.bright()) > 10; }})()""")
            if ok:
                on = time.time() - t0
                break
            page.wait_for_timeout(50)
        out["world_map_s"] = round(on, 2) if on is not None else None
        out["world_map_frames"] = page.evaluate("window.__b.emuFrames()") if on is not None else None
        for _ in range(3):
            page.evaluate("window.fs7player.press('circle', 100)")
            page.wait_for_timeout(500)
        page.evaluate("window.fs7player.hold('up')")
        page.wait_for_timeout(int(seconds * 1000))
        page.evaluate("window.fs7player.hold(null)")
        out |= _stats_row(page)
    return out


def _wait(page, cond_js: str, limit: float = 90, every_js: str | None = None, every_s: float = 0.15) -> float | None:
    t0 = time.time()
    while time.time() - t0 < limit:
        if page.evaluate(cond_js):
            return round(time.time() - t0, 2)
        if every_js:
            page.evaluate(every_js)
        page.wait_for_timeout(int(every_s * 1000))
    return None


FIELD_UP = (f"(async () => {{ const B = window.__b; return (await B.u8({MODULE})) === 7 && (await B.u16({FIELD_SCRIPT})) === {FIELD_MAGIC}"
            f" && (await B.u8({REQUEST})) === 0 && (await B.bright()) > 10; }})()")


def tour(page) -> list[dict]:
    steps = []
    page.evaluate(f"""async () => {{ await window.fs7player.poke({REQUEST_ARG}, [300 & 255, 300 >> 8]);
                                     await window.fs7player.poke({REQUEST}, [2]); }}""")
    dark = _wait(page, f"(async () => (await window.__b.u16({FIELD_SCRIPT})) !== {FIELD_MAGIC} && (await window.__b.bright()) < 1)()",
                 every_s=0.05)
    lit = _wait(page, "(async () => (await window.__b.bright()) >= 10)()", every_s=0.05) if dark is not None else None
    steps.append({"step": "battle 300 in", "s": None if lit is None else round(dark + lit, 2)})
    if lit is None:
        return steps
    page.evaluate(f"window.fs7player.poke({REQUEST}, [0])")     # as fs7.emu.battle: else the field restarts the battle
    page.wait_for_timeout(3000)
    page.evaluate(f"""async () => {{ const fp = window.fs7player;
        for (let k = 4; k < 10; k++) {{ const a = {ACTORS} + {ACTOR_SIZE} * k;
          const st = await fp.ram(a, 4); await fp.poke(a + 0x2C, [0, 0, 0, 0]); await fp.poke(a, [st[0] | 1, st[1], st[2], st[3]]); }} }}""")
    out = _wait(page, FIELD_UP, every_js="window.fs7player.press('circle', 80)", every_s=0.3)
    steps.append({"step": "battle 300 won -> field", "s": out})
    if out is None:
        return steps
    page.wait_for_timeout(1500)
    for name, (fid, x, y, tri, d) in TOUR_JUMPS:
        _load_quick(page, "scenario-scenes-chapter-1-reactor-bridge")      # from an idle field, as fs7.emu.loadbench
        page.wait_for_timeout(1000)
        page.evaluate(f"""async () => {{ const fp = window.fs7player;
            await fp.poke({REQUEST_ARG}, [{fid} & 255, {fid} >> 8, {x} & 255, ({x} >> 8) & 255, {y} & 255, ({y} >> 8) & 255]);
            await fp.poke({JUMP_TRIANGLE}, [{tri} & 255, {tri} >> 8]); await fp.poke({JUMP_DIRECTION}, [{d}]);
            await fp.poke({REQUEST}, [1]); }}""")
        page.wait_for_timeout(300)
        t = _wait(page, f"(async () => (await window.__b.u16({FIELD_ID})) === {fid} && await {FIELD_UP})()")
        steps.append({"step": f"jump {name}", "s": t})
        if t is None:
            steps[-1]["at"] = page.evaluate(f"""(async () => {{ const B = window.__b; return [await B.u16({FIELD_ID}), await B.u8({MODULE}),
                await B.u8({REQUEST}), await B.u16({FIELD_SCRIPT}), await B.bright()]; }})()""")
        if t is None:
            break
        page.wait_for_timeout(1500)
    return steps


@contextlib.contextmanager
def server(releases: str | None):
    from .check import serve
    with serve(releases) as url:
        yield url


def run_one(p, url: str, browser_name: str, device: str, net: str, scen: str, cpu: float, seconds: float,
            release: str | None, headed: bool, extra: str = "", profile: Path | None = None) -> dict:
    bt = getattr(p, browser_name)
    opts = dict(DEVICES[device], has_touch=True)
    if browser_name == "chromium":
        opts |= dict(is_mobile=True, user_agent=IPHONE_UA)
    args = CHROMIUM_ARGS if browser_name == "chromium" else []
    if profile:
        ctx = bt.launch_persistent_context(str(profile), args=args, headless=not headed, **opts)
        browser = None
    else:
        browser = bt.launch(args=args, headless=not headed)
        ctx = browser.new_context(**opts)
    page = ctx.pages[0] if profile and ctx.pages else ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    if browser_name == "chromium" and cpu > 1:
        ctx.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": cpu})
    q = [f"cpu={cpu:g}"] if cpu > 1 else []
    if release:
        q.append(f"release={release}")
    if extra:
        q.append(extra)
    t0 = time.time()
    page.goto(url + ("?" + "&".join(q) if q else ""))
    page.wait_for_function("window.fs7player && window.fs7player.ready()", timeout=600000)
    ready_s = time.time() - t0
    page.evaluate("window.fs7player.start()")
    res = {"browser": browser_name, "device": device, "net": net, "scenario": scen, "cpu": cpu, "headed": headed,
           "extra": extra, "ready_s": round(ready_s, 2), "load": page.evaluate("window.fs7player.loadInfo()")}
    try:
        res |= scenario(page, scen, seconds)
    except Exception as e:      # noqa: BLE001 - a scenario that fails is a result too
        res["error"] = str(e)[:300]
    res["page_errors"] = errors
    (browser or ctx).close()
    return res


SUMMARY = ["browser", "device", "net", "scenario", "fps", "dropped_pct", "audio_underruns", "emu_ms_median", "emu_ms_p95",
           "tick_ms_max", "stalls_over_50ms", "sync_reads", "sync_ms_max", "drive_waits", "drive_wait_ms_max",
           "battle_lit_s", "world_map_s", "start_to_title_s", "tour_ok", "ready_s", "latency_ms"]


def row(r: dict) -> str:
    vals = []
    for k in SUMMARY:
        v = r.get(k)
        if k == "latency_ms" and isinstance(v, dict):
            v = v.get("median")
        vals.append("" if v is None else str(v))
    return " | ".join(vals)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="a running player (else one is started)")
    ap.add_argument("--releases", help="releases folder for the started server")
    ap.add_argument("--release", help="?release=<folder>")
    ap.add_argument("--browser", default="webkit", help="chromium, webkit or both (comma list)")
    ap.add_argument("--device", default="phone", help=f"comma list of {', '.join(DEVICES)}")
    ap.add_argument("--net", default="local", help=f"comma list of {', '.join(NETS)}")
    ap.add_argument("--scenario", default=",".join(SCENARIOS))
    ap.add_argument("--cpu", type=float, default=4)
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--extra", default="", help="more query parameters, e.g. fastcd=off")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    if a.out is None:
        from ... import config
        a.out = config.OUT / "task-T507" / "mobilebench"
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with contextlib.ExitStack() as stack:
        base = a.url or stack.enter_context(server(a.releases))
        shapers = {}
        with sync_playwright() as p:
            for net in a.net.split(","):
                url = base
                if NETS[net]:
                    shapers[net] = Shaper(base, *NETS[net])
                    url = shapers[net].start()
                for browser_name in a.browser.split(","):
                    for device in a.device.split(","):
                        for scen in a.scenario.split(","):
                            r = run_one(p, url, browser_name, device, net, scen, a.cpu, a.seconds, a.release, a.headed, a.extra)
                            r["label"] = a.label
                            r["loadavg"] = [round(x, 1) for x in os.getloadavg()]     # the mini is shared: note how busy it was
                            r["when"] = time.strftime("%Y-%m-%d %H:%M")
                            name = f"{a.label + '-' if a.label else ''}{browser_name}-{device}-{net}-{scen}.json"
                            (a.out / name).write_text(json.dumps(r, indent=1))
                            rows.append(r)
                            print(row(r), flush=True)
    print(" | ".join(SUMMARY))
    for r in rows:
        print(row(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())

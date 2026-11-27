"""The release player's server (T300): static files only, no emulator here.

The browser runs the game itself (PCSX ReARMed compiled to WebAssembly, the
same core and commit as `fs7 play`), so this server just hands out:

    /                          the player page (player/static/)
    /core/<file>               fs7core.js + fs7core.wasm + core.json (build/cores/wasm/, `make wasm-core`)
    /release/<version>/<file>  a release's discs (CHD, read with Range requests), m3u, manifest
    /api/releases              every release in out/release/, newest first, and which is latest
    /api/sync...               memory cards and save states per device (work/player/sync/)
    /api/report                a playtest report (fs7.play.report: work/playtest/<date>/, the studio's Playtest tab)

Every response carries COOP/COEP/CORP so the page is cross-origin isolated
(SharedArrayBuffer for the audio ring and the pad). Serve it on the tailnet
only, over HTTPS (AudioWorklet and OPFS need a secure context):

    uv run fs7 player --port 8473          # http://127.0.0.1:8473
    deploy/install-player.sh               # tmux fs7-player + tailscale serve https :8473

Releases are made by `make release` (fs7.release, T301). A folder with a
manifest.json under out/release/ is a release; out/release/latest.json names
the default.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import time
import uuid
import zipfile
from pathlib import Path

from aiohttp import web

from ... import config
from ..storage import write_save

STATIC = Path(__file__).parent / "static"
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
DEVICE = re.compile(r"^[a-z0-9-]{4,40}$")
NAS_TIMEOUT = 15.0
CARD_BYTES = 128 * 1024
STATE_MAX = 16 << 20
ISOLATION = {"Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp",
             "Cross-Origin-Resource-Policy": "same-origin"}


def core_dir() -> Path:
    return config.LOCAL / "cores" / "wasm"


def release_root() -> Path:
    return config.OUT / "release"


def sync_root() -> Path:
    return config.WORK / "player" / "sync"


def releases(root: Path | None = None) -> dict:
    """Every release (newest first) and the latest one's version."""
    root = root or release_root()
    rows = []
    if root.exists():
        for m in root.glob("*/manifest.json"):
            if m.parent.name.startswith((".", "_")):
                continue
            try:
                d = json.loads(m.read_text())
            except (OSError, ValueError):
                continue
            d["folder"] = m.parent.name
            rows.append(d)
    rows.sort(key=lambda d: d.get("built") or "", reverse=True)
    latest = None
    lj = root / "latest.json"
    if lj.exists():
        try:
            latest = json.loads(lj.read_text()).get("folder")
        except (OSError, ValueError):
            latest = None
    if latest not in {r["folder"] for r in rows}:
        latest = rows[0]["folder"] if rows else None
    return {"releases": rows, "latest": latest}


@web.middleware
async def isolate(request, handler):
    try:
        resp = await handler(request)
    except web.HTTPException as e:
        e.headers.update(ISOLATION)
        raise
    resp.headers.update(ISOLATION)
    return resp


def make_app(rel_root: Path | None = None, cores: Path | None = None, sync: Path | None = None) -> web.Application:
    rel_root = rel_root or release_root()
    cores = cores or core_dir()
    sync = sync or sync_root()
    app = web.Application(middlewares=[isolate], client_max_size=STATE_MAX + (1 << 20))

    async def off_loop(fn, *args):
        try:
            return await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, fn, *args), NAS_TIMEOUT)
        except asyncio.TimeoutError:
            raise web.HTTPServiceUnavailable(text=json.dumps({"error": "NAS not responding (out/ and work/ live there)"}),
                                             content_type="application/json") from None

    async def index(request):
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    async def static(request):
        name = request.match_info["name"]
        if not SAFE.match(name):
            raise web.HTTPNotFound()
        path = STATIC / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def core(request):
        name = request.match_info["name"]
        if name not in ("fs7core.js", "fs7core.wasm", "core.json"):
            raise web.HTTPNotFound()
        path = cores / name
        if not path.is_file():
            raise web.HTTPNotFound(text="no wasm core: run `make wasm-core` (docs/PLAY.md)")
        # versioned by the page (?v=<core.json built>), so a long cache is safe
        cc = "no-cache" if name == "core.json" or not request.query.get("v") else "public, max-age=31536000, immutable"
        return web.FileResponse(path, headers={"Cache-Control": cc})

    async def api_releases(request):
        return web.json_response(await off_loop(releases, rel_root), headers={"Cache-Control": "no-cache"})

    async def release_file(request):
        folder, name = request.match_info["folder"], request.match_info["name"]
        sub = request.match_info.get("sub")
        if not SAFE.match(folder) or not SAFE.match(name) or (sub and sub not in ("core", "quick")):
            raise web.HTTPNotFound()
        path = rel_root / folder / sub / name if sub else rel_root / folder / name
        if not await off_loop(path.is_file):
            raise web.HTTPNotFound()
        # a release folder never changes once made (a rebuild is a new version)
        cc = "no-cache" if name.endswith(".json") else "public, max-age=31536000, immutable"
        return web.FileResponse(path, headers={"Cache-Control": cc, "Accept-Ranges": "bytes"})

    # ---------------------------------------------------------------- sync (cards, states)
    def device_dir(dev: str) -> Path:
        if not DEVICE.match(dev):
            raise web.HTTPBadRequest(text="bad device id")
        return sync / dev

    def listing() -> list[dict]:
        out = []
        if sync.exists():
            for d in sorted(sync.iterdir()):
                if not d.is_dir() or d.name.startswith((".", "_")):
                    continue
                try:
                    meta = json.loads((d / "device.json").read_text())
                except (OSError, ValueError):
                    meta = {}
                states = {}
                for path in sorted(d.glob("state-*")):
                    try:
                        if path.suffix == ".zip":
                            with zipfile.ZipFile(path) as slot:
                                states[path.stem] = json.loads(slot.read("meta.json"))
                        elif path.suffix == ".json" and path.stem not in states:
                            states[path.stem] = json.loads(path.read_text())
                    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                        continue
                card = d / "card.mcd"
                out.append({"device": d.name, "name": meta.get("name", d.name), "seen": meta.get("seen"),
                            "card": int(card.stat().st_mtime) if card.exists() else None,
                            "card_release": meta.get("card_release"), "states": list(states.values())})
        return sorted(out, key=lambda r: -(r["card"] or 0))

    async def api_sync(request):
        return web.json_response(await off_loop(listing), headers={"Cache-Control": "no-cache"})

    def touch_device(d: Path, name: str, **extra) -> None:
        d.mkdir(parents=True, exist_ok=True)
        meta_p = d / "device.json"
        try:
            meta = json.loads(meta_p.read_text())
        except (OSError, ValueError):
            meta = {}
        meta.update({"name": (name or meta.get("name") or d.name)[:60], "seen": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})
        write_save(meta_p, json.dumps(meta, indent=1).encode())

    async def card(request):
        d = device_dir(request.match_info["device"])
        path = d / "card.mcd"
        if request.method == "GET":
            if not await off_loop(path.is_file):
                raise web.HTTPNotFound()
            return web.FileResponse(path, headers={"Cache-Control": "no-cache"})
        body = await request.read()
        if len(body) != CARD_BYTES:
            raise web.HTTPBadRequest(text=f"a memory card is {CARD_BYTES} bytes")

        def write():
            touch_device(d, request.headers.get("X-FS7-Name", ""), card_release=request.headers.get("X-FS7-Release"))
            write_save(path, body)
            # keep a short history: one copy per hour, the last 24
            hist = d / "history"
            hist.mkdir(exist_ok=True)
            write_save(hist / time.strftime("card-%Y%m%d-%H.mcd"), body)
            for old in sorted(hist.glob("card-*.mcd"))[:-24]:
                old.unlink(missing_ok=True)
        await off_loop(write)
        return web.json_response({"ok": True, "bytes": len(body)})

    async def state(request):
        d = device_dir(request.match_info["device"])
        slot = request.match_info["slot"]
        if not re.fullmatch(r"[0-9]{1,2}", slot):
            raise web.HTTPBadRequest()
        bundle = d / f"state-{slot}.zip"
        if request.method == "GET":
            picture = bool(request.query.get("thumb"))

            def read():
                if bundle.exists():
                    with zipfile.ZipFile(bundle) as save:
                        try:
                            expected = request.query.get("revision")
                            if expected and expected != json.loads(save.read("meta.json")).get("revision"):
                                raise web.HTTPConflict(text="slot changed, reopen Saves")
                            return save.read("thumb.jpg" if picture else "state.bin")
                        except KeyError:
                            raise web.HTTPNotFound() from None
                legacy = d / ("state-" + slot + (".jpg" if picture else ".bin"))
                if not legacy.is_file():
                    raise web.HTTPNotFound()
                return legacy.read_bytes()

            return web.Response(body=await off_loop(read), content_type="image/jpeg" if picture else "application/octet-stream",
                                headers={"Cache-Control": "no-cache"})
        reader = await request.multipart()
        parts: dict[str, bytes] = {}
        async for part in reader:
            parts[part.name] = await part.read(decode=False)
        blob = parts.get("state")
        try:
            meta = json.loads(parts.get("meta", b"{}"))
            if not isinstance(meta, dict):
                raise ValueError()
        except ValueError:
            raise web.HTTPBadRequest(text="invalid save metadata") from None
        if not blob or len(blob) > STATE_MAX:
            raise web.HTTPBadRequest(text="state missing or too big")

        def write():
            touch_device(d, request.headers.get("X-FS7-Name", ""))
            info = {k: meta.get(k) for k in ("release", "label", "disc", "where", "gz")}
            info.update(slot=int(slot), bytes=len(blob), revision=uuid.uuid4().hex, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as save:
                save.writestr("state.bin", blob)
                save.writestr("meta.json", json.dumps(info))
                if parts.get("thumb"):
                    save.writestr("thumb.jpg", parts["thumb"][:200_000])
            write_save(bundle, data.getvalue())
        await off_loop(write)
        return web.json_response({"ok": True})

    # playtest reports: the same endpoint and folder as the play server's Report button (fs7.play.report, T291)
    from .. import report as RP
    RP.add_route(app)

    r = app.router
    r.add_get("/", index)
    r.add_get("/static/{name}", static)
    r.add_get("/core/{name}", core)
    r.add_get("/api/releases", api_releases)
    r.add_get("/release/{folder}/{name}", release_file)
    r.add_get("/release/{folder}/{sub}/{name}", release_file)
    r.add_get("/api/sync", api_sync)
    r.add_route("GET", "/api/sync/{device}/card", card)
    r.add_route("PUT", "/api/sync/{device}/card", card)
    r.add_route("GET", "/api/sync/{device}/state/{slot}", state)
    r.add_route("POST", "/api/sync/{device}/state/{slot}", state)
    return app


def main(host: str = "127.0.0.1", port: int = 8473, releases_dir: str | None = None) -> None:
    root = Path(releases_dir).expanduser() if releases_dir else release_root()
    print(f"fs7 player: http://{host}:{port}/ (releases: {root}, core: {core_dir()})")
    web.run_app(make_app(root), host=host, port=port, print=None)

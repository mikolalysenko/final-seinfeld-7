"""Playtest reports (T291): the play page's Report button.

A report is the moment someone saw something worth fixing: the emulator's
state, the picture (full size), their note, and where it was: the build (its
commit), the disc, the scene from the library, the map, the battle or menu,
who led, and, during a movie, which movie and frame. Kept on the NAS under

    $FS7_WORK/playtest/<YYYY-MM-DD>/<HHMMSS>-<slug>/
        report.json   what is listed below
        shot.png      the frame as the server had it (320x240 or so)
        thumb.jpg     160x120, for lists
        state.state   load it in the play page (scene ``report:<date>/<id>``) or with Machine.load_state

The studio's Playtest tab lists them (fs7.studio.playtest), newest first,
with a link that opens the moment in the play page. A report made during a
movie names the movie and its frame; when the movie has cine rework notes
(mod/movies/cine/<NAME>/notes.toml) the report points at them.

Any client can file one over HTTP (the play page uses its WebSocket; a player
that runs the game itself, such as a WebAssembly build, posts instead):

    POST /api/report        on the play server (:8470) and on the studio (:8472), JSON:
      {"note": "what you saw",                 required
       "who": "Mikola",                        optional
       "build": "main", "disc": 1,             the build (an out/ folder name) and disc; the commit is looked up
       "scene": "movie:EARITHDD",              the scene id it started from, if any
       "screenshot": "<base64 PNG or JPEG, or a data: URL>",   optional, <= 4 MB
       "state": "<base64 save state>",         optional, <= 16 MB (whatever the client's core saves)
       "core": "pcsx_rearmed r26 (wasm)",      optional: what made the state
       "movie": {"name": "EARITHDD", "frame": 120},            optional
       "field": 116, "map": "MD1STIN", "module": "field", "frame": 5321, "client": "wasm"}   optional
    -> 200 {"id": "2026-11-13/101500-what-you-saw", "path": "work/playtest/2026-11-13/101500-what-you-saw/"}
    -> 400 {"error": "..."}

CORS is open on that one endpoint (the servers are tailnet-only), so a page
served from elsewhere on the tailnet can post.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .. import config

ID = re.compile(r"^\d{4}-\d{2}-\d{2}/\d{6}-[a-z0-9-]{1,40}$")
FILES = ("report.json", "shot.png", "thumb.jpg", "state.state")
MAX_STATE = 16 << 20
MAX_SHOT = 4 << 20
UPLOAD_KEYS = ("field", "map", "module", "frame", "client", "core", "moment", "leader")


def root() -> Path:
    return config.WORK / "playtest"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")[:40] or "report"


def folder(rid: str) -> Path:
    if not ID.match(rid):
        raise ValueError(f"report id {rid!r}: use YYYY-MM-DD/HHMMSS-slug")
    return root() / rid


def build_facts(image: str | Path | None) -> dict:
    """The build a disc image came from: its out/ folder, commit and build time (the .json next to the cue)."""
    if not image:
        return {}
    p = Path(image)
    out = {"image": str(p)}
    meta = p.with_suffix(".json")
    try:
        m = json.loads(meta.read_text()) if meta.exists() else {}
        out |= {"commit": m.get("commit"), "built": m.get("built"), "variant": m.get("variant")}
    except (OSError, ValueError):
        pass
    return out


def movie_link(name: str | None, frame: int | None) -> dict | None:
    """Where a movie report belongs: the movie, the frame, and its cine notes when it has some."""
    if not name:
        return None
    out: dict = {"name": name, "frame": frame}
    cine = config.MOD / "movies" / "cine" / name
    if cine.is_dir():
        out["cine"] = f"mod/movies/cine/{name}/"
        out["status"] = f"uv run fs7 cine status {name}"
        notes = cine / "notes.toml"
        if notes.exists():
            out["notes"] = f"mod/movies/cine/{name}/notes.toml"
        if frame is not None:
            try:                       # the cut on screen: the frame counter runs 2-3 ahead of the picture
                from ..cine import cuts as CUTS
                shown = max(0, int(frame) - 2)
                cut = next((c for c in CUTS.find(name) if c.first <= shown <= c.last), None)
            except Exception:          # noqa: BLE001 (a nicety: the cine tools may be mid-change)
                cut = None
            if cut is not None:
                out["cut"] = cut.name
                out["note_cmd"] = f'uv run fs7 cine note {name} {cut.name} "<what is wrong>" --frames {shown}-{shown}'
    spec = config.MOD / "movies" / f"{name}.toml"
    if spec.exists():
        out["spec"] = f"mod/movies/{name}.toml"
    return out


def save(state: bytes, frame, note: str, facts: dict, who: str = "") -> dict:
    """Write one report; returns its report.json contents (with `id`)."""
    from PIL import Image
    now = time.localtime()
    day = time.strftime("%Y-%m-%d", now)
    base = time.strftime("%H%M%S", now) + "-" + slug(note.splitlines()[0] if note.strip() else facts.get("scene_id") or "report")
    d = root() / day / base
    n = 2
    while d.exists():
        d = root() / day / f"{base[:37]}-{n}"
        n += 1
    d.mkdir(parents=True)
    rid = f"{day}/{d.name}"
    if state:
        (d / "state.state").write_bytes(state)
    if frame is not None:
        img = Image.fromarray(frame)
        img.save(d / "shot.png")
        img.thumbnail((160, 120))
        img.convert("RGB").save(d / "thumb.jpg", quality=80)
    rec = {"id": rid, "created": time.strftime("%Y-%m-%d %H:%M:%S", now), "who": who, "note": note.strip(),
           **facts, "files": [f for f in FILES if (d / f).exists() or f == "report.json"]}
    rec = {k: v for k, v in rec.items() if v is not None}
    (d / "report.json").write_text(json.dumps(rec, indent=1))
    return rec


def listing(limit: int = 300) -> list[dict]:
    """Every report, newest first."""
    r = root()
    if not r.exists():
        return []
    out = []
    for day in sorted((p for p in r.iterdir() if p.is_dir() and not p.name.startswith(".")), reverse=True):
        for d in sorted((p for p in day.iterdir() if p.is_dir() and not p.name.startswith((".", "._"))), reverse=True):
            try:
                rec = json.loads((d / "report.json").read_text())
            except (OSError, ValueError):
                continue
            rec.setdefault("id", f"{day.name}/{d.name}")
            out.append(rec)
            if len(out) >= limit:
                return out
    return out


def _b64(value, what: str, cap: int) -> bytes | None:
    import base64
    import binascii
    if not value:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{what}: a base64 string")
    if value.startswith("data:"):
        value = value.split(",", 1)[-1]
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{what}: not base64") from None
    if len(raw) > cap:
        raise ValueError(f"{what}: over {cap >> 20} MB")
    return raw


def save_upload(body: dict) -> dict:
    """A report posted over HTTP (POST /api/report; the module docstring has the payload)."""
    import io
    import numpy as np
    if not isinstance(body, dict):
        raise ValueError("send a JSON object")
    note = str(body.get("note") or "").strip()[:4000]
    if not note:
        raise ValueError("note is required")
    state = _b64(body.get("state"), "state", MAX_STATE)
    shot = _b64(body.get("screenshot"), "screenshot", MAX_SHOT)
    frame = None
    if shot:
        from PIL import Image
        try:
            img = Image.open(io.BytesIO(shot))
            img.load()
        except Exception:      # noqa: BLE001 (any undecodable picture)
            raise ValueError("screenshot: not a PNG or JPEG") from None
        if img.width * img.height > 4096 * 4096:
            raise ValueError("screenshot: too large")
        frame = np.asarray(img.convert("RGB"))
    build = str(body.get("build") or "")[:80] or None
    disc = body.get("disc")
    disc = int(disc) if isinstance(disc, (int, str)) and str(disc).isdigit() and 1 <= int(disc) <= 3 else None
    facts: dict = {"build": build, "disc": disc, "scene_id": str(body["scene"])[:200] if body.get("scene") else None,
                   "via": "http"}
    if build:
        from . import library as LIB
        try:
            facts |= build_facts(LIB.resolve_build(build, disc or 1))
        except (LIB.SceneError, OSError):
            pass
    for k in UPLOAD_KEYS:
        v = body.get(k)
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            facts[k] = v if not isinstance(v, str) else v[:200]
    mv = body.get("movie")
    if isinstance(mv, dict) and mv.get("name"):
        name = re.sub(r"[^A-Z0-9_]", "", str(mv["name"]).upper())[:16]
        f = mv.get("frame")
        facts["movie"] = movie_link(name, int(f) if isinstance(f, int) else None)
    return save(state or b"", frame, note, facts, who=str(body.get("who") or "")[:80])


CORS = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type"}


def add_route(app, path: str = "/api/report") -> None:
    """POST `path`: save_upload, for the play server and the studio."""
    import asyncio
    import json as _json
    from aiohttp import web

    async def post(request):
        if request.method == "OPTIONS":
            return web.Response(status=204, headers=CORS)
        try:
            body = _json.loads(await request.read() or b"null")
        except ValueError:
            return web.json_response({"error": "send JSON"}, status=400, headers=CORS)
        try:
            rec = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, save_upload, body), 30)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400, headers=CORS)
        except asyncio.TimeoutError:
            return web.json_response({"error": "NAS not responding"}, status=503, headers=CORS)
        return web.json_response({"id": rec["id"], "path": f"work/playtest/{rec['id']}/"}, headers=CORS)

    app.router.add_route("POST", path, post)
    app.router.add_route("OPTIONS", path, post)

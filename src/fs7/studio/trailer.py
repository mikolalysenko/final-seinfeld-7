"""The studio's Trailer tab (T624): the release trailer's cuts, to watch from a phone.

tools/trailer/render.py publishes the cut to $FS7_OUT/trailer/final-seinfeld-7-trailer.mp4, with a .json
beside it (the edit list it was cut from, its shots and length), and each recut keeps the cut before it
as final-seinfeld-7-trailer-T<task>.mp4 (docs/TRAILER.md). This tab lists them, the published cut
first, then the earlier ones newest first, and plays them in the page; the files are served with range
requests, so a phone's player can seek.

A cut streams at about 5.4 Mbps (1080p), too much for a phone on mobile data (T627, Mikola: "its loading
super slow"), so the tab plays a phone copy by default: 720p at about 1 Mbps, in phone/ beside the cuts.
Listing the cuts makes the copies that are missing or older than their cut, one at a time in the
background (ffmpeg, ~4 s each); the full cut stays one tap away.

    GET /trailer                          the phone page (T629): one small page, its script inline, no-cache
    GET /api/trailers                     the cuts: file, task, published, seconds, shots, bytes, url,
                                          phone_url and phone_bytes once its copy is made
    GET /files/trailer/{name}             a cut's .mp4
    GET /files/trailer/phone/{name}       its phone copy
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path

from aiohttp import web

from .. import config

PAGE = Path(__file__).parent / "static" / "trailer.html"
CUT = re.compile(r"^final-seinfeld-7-trailer(?:-(T\d{3,}))?\.mp4$")
TASK = re.compile(r"/(T\d{3,})/")
TRAILER_WORKER_KEY = web.AppKey("trailer_worker", object)
PHONE = ["-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
         "-maxrate", "1500k", "-bufsize", "3000k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
         "-movflags", "+faststart"]


def folder() -> Path:
    return config.OUT / "trailer"


def phone_copy(cut: Path) -> Path:
    return cut.parent / "phone" / cut.name


def phone_ready(cut: Path) -> bool:
    """The cut's phone copy is made and no older than the cut (a recut replaces the published file)."""
    p = phone_copy(cut)
    return p.is_file() and p.stat().st_mtime >= cut.stat().st_mtime


def cuts() -> list[dict]:
    """Every cut in the trailer folder: the published one first, then the kept ones, newest first."""
    out = []
    d = folder()
    if not d.is_dir():
        return out
    for p in d.iterdir():
        m = CUT.match(p.name)
        if not m or not p.is_file():
            continue
        st = p.stat()
        meta: dict = {}
        j = p.with_suffix(".json")
        if j.is_file():
            try:
                meta = json.loads(j.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
        task = m.group(1)
        if task is None:                       # the published cut: its task is in the edit list's path
            t = TASK.search(str(meta.get("edl", "")))
            task = t.group(1) if t else None
        c = {"file": p.name, "task": task, "published": m.group(1) is None, "made": int(st.st_mtime),
             "seconds": meta.get("duration"), "shots": meta.get("shots"), "bytes": st.st_size,
             "url": f"/files/trailer/{p.name}?t={int(st.st_mtime)}", "phone_url": None, "phone_bytes": None}
        if phone_ready(p):
            q = phone_copy(p).stat()
            c["phone_url"] = f"/files/trailer/phone/{p.name}?t={int(q.st_mtime)}"
            c["phone_bytes"] = q.st_size
        out.append(c)
    out.sort(key=lambda c: (not c["published"], -c["made"]))
    return out


async def make_phone_copy(cut: Path) -> bool:
    """Encode the cut's phone copy (to a .part file, then into place); False if ffmpeg failed."""
    dst = phone_copy(cut)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.stem + ".part.mp4")
    proc = await asyncio.create_subprocess_exec(
        "nice", "-n", "10", shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-y", "-i", str(cut), *PHONE, str(part),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode != 0 or not part.is_file():
        part.unlink(missing_ok=True)
        print(f"trailer: no phone copy of {cut.name}: {(err or b'').decode(errors='replace')[-300:]}", flush=True)
        return False
    part.replace(dst)
    return True


def add_routes(app: web.Application, S) -> None:
    queue: list[str] = []                      # cuts waiting for a phone copy, made one at a time
    worker: dict = {}

    async def drain():
        while queue:
            cut = folder() / queue[0]
            try:
                if cut.is_file() and not phone_ready(cut):
                    await make_phone_copy(cut)
            except OSError as e:
                print(f"trailer: phone copy of {cut.name}: {e}", flush=True)
            queue.pop(0)

    def want_copies(data: list[dict]) -> None:
        for c in data:
            if c["phone_url"] is None and c["file"] not in queue:
                queue.append(c["file"])
        if queue and (worker.get("task") is None or worker["task"].done()):
            worker["task"] = asyncio.get_running_loop().create_task(drain())

    async def listing(request):
        try:
            data = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, cuts), 30)
        except asyncio.TimeoutError:
            return web.json_response({"error": "NAS not responding"}, status=503)
        want_copies(data)
        return web.json_response({"cuts": data, "folder": "$FS7_OUT/trailer/", "making": list(queue)})

    async def file(request):
        name = request.match_info["name"]
        if not CUT.match(name):
            raise web.HTTPBadRequest()
        path = folder() / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})   # aiohttp answers Range requests

    async def phone(request):
        name = request.match_info["name"]
        if not CUT.match(name):
            raise web.HTTPBadRequest()
        cut = folder() / name
        if not cut.is_file() or not phone_ready(cut):
            raise web.HTTPNotFound()
        return web.FileResponse(phone_copy(cut), headers={"Cache-Control": "no-cache"})

    async def page(request):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-cache", "Content-Type": "text/html; charset=utf-8"})

    app[TRAILER_WORKER_KEY] = worker           # keeps the background task referenced
    app.router.add_get("/trailer", page)
    app.router.add_get("/api/trailers", listing)
    app.router.add_get("/files/trailer/phone/{name}", phone)
    app.router.add_get("/files/trailer/{name}", file)

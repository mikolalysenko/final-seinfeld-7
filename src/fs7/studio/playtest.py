"""The studio's Playtest tab (T291): reports from the play page's Report button, and the tour's contact sheet.

A report (fs7.play.report) is a moment someone flagged while playing: the note, the picture, the state,
the build and commit, the scene, the map, and during a movie which movie and frame. They live on the NAS
under $FS7_WORK/playtest/<date>/<id>/; this tab lists them newest first, opens the moment in the play page
(``/play/?scene=report:<date>/<id>``) and writes out the `fs7 task new` line that turns one into work.
The Playtest tour's contact sheet (`python -m fs7.play.tour sheet`: out/<build>/shots/playtest/tour-sheet.png)
shows at the top: every tour entry's hand-over frame on that build.

    GET /api/playtest                                   reports, tour sheets
    POST /api/report                                    file a report (fs7.play.report: the payload)
    GET /files/playtest/{date}/{id}/{file}              report.json, shot.png, thumb.jpg, state.state
    GET /files/playtest-sheet/{build}                   the tour sheet of a build
    GET /files/release-walk/{version}                   a release's playthrough sheet (fs7.play.player.walk)
"""

from __future__ import annotations

import asyncio
import re

from aiohttp import web

from .. import config
from ..play import report as RP

SAFE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def sheets() -> list[dict]:
    out = []
    if config.OUT.exists():
        for p in config.OUT.glob("*/shots/playtest/tour-sheet.png"):
            build = p.parts[-4]
            out.append({"build": build, "url": f"/files/playtest-sheet/{build}?t={int(p.stat().st_mtime)}",
                        "made": int(p.stat().st_mtime)})
    out.sort(key=lambda s: (s["build"] != "main", -s["made"]))
    # the release player's playthrough of each release (fs7.play.player.walk, T302), newest first
    walks = []
    for p in (config.OUT / "release").glob("*/walk/walk-sheet.png") if (config.OUT / "release").exists() else []:
        v = p.parts[-3]
        walks.append({"build": f"release {v}", "url": f"/files/release-walk/{v}?t={int(p.stat().st_mtime)}",
                      "made": int(p.stat().st_mtime),
                      "title": f"Release {v} in the release player: boot, New Game, intro, first battle, Junior Mint, save, reload, Continue",
                      "hint": f"python -m fs7.play.player.walk --out out/release/{v}/walk (walk.json: what passed)"})
    return sorted(walks, key=lambda s: -s["made"]) + out


def catalog() -> dict:
    return {"reports": RP.listing(), "sheets": sheets(), "root": "work/playtest/"}


def add_routes(app: web.Application, S) -> None:
    async def listing(request):
        try:
            data = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, catalog), 30)
        except asyncio.TimeoutError:
            return web.json_response({"error": "NAS not responding"}, status=503)
        return web.json_response(data)

    async def file(request):
        day, rid, name = (request.match_info[k] for k in ("day", "rid", "file"))
        if name not in RP.FILES:
            raise web.HTTPBadRequest()
        try:
            path = RP.folder(f"{day}/{rid}") / name
        except ValueError:
            raise web.HTTPBadRequest() from None
        if not path.is_file():
            raise web.HTTPNotFound()
        headers = {"Content-Disposition": f'attachment; filename="fs7-report-{day}-{rid}.state"'} if name.endswith(".state") else {}
        return web.FileResponse(path, headers=headers)

    async def sheet(request):
        build = request.match_info["build"]
        if not SAFE.match(build) or build.startswith("."):
            raise web.HTTPBadRequest()
        path = config.OUT / build / "shots" / "playtest" / "tour-sheet.png"
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    from ..play.report import add_route as report_route
    report_route(app)                                    # POST /api/report, as on the play server
    async def walk(request):
        v = request.match_info["version"]
        if not SAFE.match(v) or v.startswith("."):
            raise web.HTTPBadRequest()
        path = config.OUT / "release" / v / "walk" / "walk-sheet.png"
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    r = app.router
    r.add_get("/files/release-walk/{version}", walk)
    r.add_get("/api/playtest", listing)
    r.add_get("/files/playtest/{day}/{rid}/{file}", file)
    r.add_get("/files/playtest-sheet/{build}", sheet)

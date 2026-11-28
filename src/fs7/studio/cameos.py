"""The studio's Cameos tab (T241): every summon cast in the engine, FF7's next to the mod's.

The recordings are `fs7 summons record`'s (fs7.cameos): out/<branch>/cameos/<key>/
compare.mp4, mod.mp4, ff7.mp4, pairs.png, sheet.png and report.json, from any
branch (a task worktree's work in progress shows next to main's). The tab lists
the sixteen Cameos with their newest recording, plays it, and records again on
request: one `fs7 summons record <key>` at a time in a subprocess of the
checkout the studio runs from (the emulator core starts once per process),
which casts that checkout's version of the Cameo on the newest build.

    GET  /api/cameos                      the sixteen, their recordings, the job queue
    POST /api/cameos/{key}/record         queue a recording
    GET  /files/cameos/{branch}/{key}/{file}

Recordings are game footage and stay in out/ (the NAS); nothing here writes to mod/.
"""

from __future__ import annotations

import asyncio
import re
import sys
import time

from aiohttp import web

from .. import cameos, config, summons

SAFE = re.compile(r"^[A-Za-z0-9._-]+$")
LIMIT = 15 * 60                  # seconds one recording may take (the Knights: two casts of 95 s)
CAMEOS_KEY = web.AppKey("cameos", dict)


def catalog(mod, jobs: list[dict]) -> dict:
    by_key: dict[str, list[dict]] = {}
    for r in cameos.recordings():
        by_key.setdefault(r.get("summon", ""), []).append(r)
    patches, _ = summons.load(mod)
    rows = []
    for s in summons.SUMMONS:
        mine = [p for p in patches if p.summon.key == s.key]
        recs = []
        for r in by_key.get(s.key, []):
            recs.append({"branch": r["branch"], "recorded": r.get("recorded"), "commit": r.get("commit"),
                         "build": r.get("build"), "files": r.get("files", []), "seconds": r.get("seconds"),
                         "enemy_hp": r.get("enemy_hp"), "moments": r.get("moments", []),
                         "frames": r.get("frames"), "frames_that_differ": r.get("frames_that_differ"),
                         "warnings": r.get("warnings", []), "wip_gltf": r.get("wip_gltf"),
                         "patched": r.get("patched"), "stale": cameos.stale(r, mod)})
        text = cameos.cameo_text(mod, s)
        rows.append({"key": s.key, "index": s.index, "ff7": s.ff7, "cameo": s.cameo,
                     "banner": text.get(26, (0, ""))[1], "name": text.get(18, (0, s.cameo))[1],
                     "creatures": [f.split(".")[0] for f in s.files if f in summons.MODEL_AT],
                     "model": sorted(f.split(".")[0] for p in mine for f in p.gltf), "hidden": any(p.hide for p in mine),
                     "recordings": recs})
    return {"cameos": rows, "jobs": jobs[-12:], "branch": _branch()}


def _branch() -> str:
    from ..tasks import channel
    return channel()


def add_routes(app: web.Application, S) -> None:
    state = {"jobs": [], "lock": asyncio.Lock(), "n": 0}
    app[CAMEOS_KEY] = state

    async def work(job: dict) -> None:
        async with state["lock"]:
            job |= {"state": "running", "started": time.strftime("%H:%M:%S")}
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "fs7.cli", "summons", "record", job["key"],
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, cwd=str(config.ROOT))
                try:
                    log, _ = await asyncio.wait_for(proc.communicate(), timeout=LIMIT)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    log = f"stopped after {LIMIT // 60} minutes".encode()
                job["log"] = log.decode(errors="replace")[-1500:]
                job["state"] = "done" if proc.returncode == 0 else "failed"
            except OSError as e:
                job |= {"state": "failed", "log": str(e)}
            job["finished"] = time.strftime("%H:%M:%S")

    async def listing(request):
        s = S(request)
        data = await asyncio.get_running_loop().run_in_executor(None, catalog, s.mod, state["jobs"])
        return web.json_response(data)

    async def record(request):
        key = request.match_info["key"]
        try:
            s = summons.find(int(key) if key.isdigit() else key)
        except KeyError:
            raise web.HTTPNotFound(text=f"no Cameo {key}") from None
        if any(j["key"] == s.key and j["state"] in ("queued", "running") for j in state["jobs"]):
            raise web.HTTPConflict(text=f"{s.cameo} is already being recorded")
        state["n"] += 1
        job = {"id": state["n"], "key": s.key, "cameo": s.cameo, "state": "queued", "queued": time.strftime("%H:%M:%S")}
        state["jobs"].append(job)
        task = asyncio.get_running_loop().create_task(work(job))
        state.setdefault("tasks", set()).add(task)
        task.add_done_callback(state["tasks"].discard)
        return web.json_response(job)

    async def file(request):
        branch, key, name = (request.match_info[k] for k in ("branch", "key", "file"))
        if not (SAFE.match(branch) and SAFE.match(key)) or name not in cameos.FILES or ".." in (branch, key):
            raise web.HTTPBadRequest()
        path = cameos.folder(key, branch) / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    r = app.router
    r.add_get("/api/cameos", listing)
    r.add_post("/api/cameos/{key}/record", record)
    r.add_get("/files/cameos/{branch}/{key}/{file}", file)

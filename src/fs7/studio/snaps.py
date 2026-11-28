"""The studio's Snaps tab (T315): every party member's Snap!s (limit breaks) used in the engine, FF7's next to the mod's.

The recordings are `fs7 limits --record`'s (fs7.snaprec): out/<branch>/snaps/<who>-<slot>/ compare.mp4, mod.mp4,
ff7.mp4, pairs.png, sheet.png and report.json, from any branch. The tab lists each party member's slots (this
checkout's mod/limits) with their newest recording, plays it, and records again on request: one
`fs7 limits --record <who> <slot>` at a time in a subprocess of the checkout the studio runs from.

    GET  /api/snaps                         the party, their slots and recordings, the job queue
    POST /api/snaps/{key}/record            queue a recording (key: jerry-1-1)
    GET  /files/snaps/{branch}/{key}/{file}

Recordings are game footage and stay in out/ (the NAS); nothing here writes to mod/.
"""

from __future__ import annotations

import asyncio
import re
import sys
import time

from aiohttp import web

from .. import config, limits, snaprec

SAFE = re.compile(r"^[A-Za-z0-9._-]+$")
LIMIT = 15 * 60
SNAPS_KEY = web.AppKey("snaps", dict)


def catalog(mod, jobs: list[dict]) -> dict:
    by_key: dict[str, list[dict]] = {}
    for r in snaprec.recordings():
        by_key.setdefault(r.get("key", ""), []).append(r)
    cast = snaprec._cast()
    party = []
    for key in limits.CHARACTERS:
        try:
            slots = snaprec.slots_of(key, mod)
        except (OSError, ValueError, KeyError):
            slots = []
        rows = []
        for slot in slots:
            k = snaprec.snap_key(key, slot, cast)
            recs = [{"branch": r["branch"], "recorded": r.get("recorded"), "commit": r.get("commit"),
                     "build": r.get("build"), "files": r.get("files", []), "seconds": r.get("seconds"),
                     "enemy_hp": r.get("enemy_hp"), "moments": r.get("moments", []), "name": r.get("name"),
                     "help": r.get("help"), "limit": r.get("limit"), "patched": r.get("patched"),
                     "warnings": r.get("warnings", []), "stale": snaprec.stale(r, mod)} for r in by_key.get(k, [])]
            rows.append({"key": k, "slot": slot, "recordings": recs,
                         "name": recs[0]["name"] if recs else None})
        name = (cast.get("party") or {}).get(key) or key
        party.append({"who": key, "name": name, "slots": rows})
    return {"party": party, "jobs": jobs[-12:], "branch": _branch()}


def _branch() -> str:
    from ..tasks import channel
    return channel()


def add_routes(app: web.Application, S) -> None:
    state = {"jobs": [], "lock": asyncio.Lock(), "n": 0}
    app[SNAPS_KEY] = state

    async def work(job: dict) -> None:
        async with state["lock"]:
            job |= {"state": "running", "started": time.strftime("%H:%M:%S")}
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "fs7.cli", "limits", "--record", job["who"], job["slot"],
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
        m = re.fullmatch(r"(.+)-(\d-\d)", key)
        if not m or m.group(2) not in limits.SLOTS:
            raise web.HTTPNotFound(text=f"no Snap! {key}")
        try:
            who = snaprec.who_key(m.group(1))
        except KeyError:
            raise web.HTTPNotFound(text=f"no party member {m.group(1)}") from None
        if any(j["key"] == key and j["state"] in ("queued", "running") for j in state["jobs"]):
            raise web.HTTPConflict(text=f"{key} is already being recorded")
        state["n"] += 1
        job = {"id": state["n"], "key": key, "who": who, "slot": m.group(2), "state": "queued",
               "queued": time.strftime("%H:%M:%S")}
        state["jobs"].append(job)
        task = asyncio.get_running_loop().create_task(work(job))
        state.setdefault("tasks", set()).add(task)
        task.add_done_callback(state["tasks"].discard)
        return web.json_response(job)

    async def file(request):
        branch, key, name = (request.match_info[k] for k in ("branch", "key", "file"))
        if not (SAFE.match(branch) and SAFE.match(key)) or name not in snaprec.FILES or ".." in (branch, key):
            raise web.HTTPBadRequest()
        path = snaprec.folder(key, branch) / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    r = app.router
    r.add_get("/api/snaps", listing)
    r.add_post("/api/snaps/{key}/record", record)
    r.add_get("/files/snaps/{branch}/{key}/{file}", file)

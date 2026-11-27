"""Spell catalogue, individual emulator takes and shared Studio review decisions."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import tomllib
from pathlib import Path

from aiohttp import web

from .. import config, review, spellfx, textfile
from .board import who_from_headers

BRANCH = re.compile(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*")
MEDIA = re.compile(r"\d{2}-(?:mod|original)-[0-9a-f]{16}\.(?:mp4|jpg)")


def recordings(out: Path) -> dict:
    """Newest published take for each (spell, side), across build branches."""
    found = {}
    for index in out.glob("*/spell-casts/*.json"):
        side = index.stem
        branch = index.parent.parent.name
        if side not in ("original", "mod") or not BRANCH.fullmatch(branch):
            continue
        try:
            records = json.loads(index.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(records, dict):
            continue
        for key, row in records.items():
            if not key.isascii() or not key.isdigit() or not isinstance(row, dict):
                continue
            spell = int(key)
            if side == "mod" and spell in spellfx.CASTS and row.get("presentation") != "native":
                continue  # superseded recordings show the retired sprite layer
            digest = row.get("sha256", "")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                continue
            if not isinstance(row.get("recorded"), str) or not isinstance(row.get("seconds"), (float, int)):
                continue
            stem = f"{spell:02d}-{side}-{digest[:16]}"
            if row.get("stem") != stem or not (index.parent / (stem + ".mp4")).is_file():
                continue
            old = found.get((spell, side))
            if old and old["recorded"] >= row["recorded"]:
                continue
            url = f"/files/spell-review/{branch}/{stem}"
            found[spell, side] = {**row, "video": url + ".mp4",
                                 "poster": url + ".jpg" if (index.parent / (stem + ".jpg")).is_file() else None}
    return found


def catalog(mod: Path, out: Path, store: review.Store) -> list[dict]:
    table = tomllib.loads((mod / "text/peeves.toml").read_text())
    coupons = textfile.load(mod / "text/kernel/23-materia-names.txt")
    coupon_help = textfile.load(mod / "text/kernel/15-materia-help.txt")
    owners = {i: int(k) for k, row in table["peeve"].items() for i in row.get("bits", [])}
    takes = recordings(out)
    events = store.events_under("spell")
    rows = []
    for key, bit in table["bit"].items():
        i = int(key)
        kind = "Magic" if i in spellfx.MAGIC else "Enemy Skill" if i in spellfx.SKILLS else "Cameo"
        coupon = 44 if i in spellfx.SKILLS else owners[i]
        media = {side: takes[i, side] for side in ("mod", "original") if (i, side) in takes}
        row = {"id": i, "name": bit["name"], "original": bit["ff7"], "kind": kind,
               "coupon": coupons.get(coupon, table["peeve"][str(coupon)]["name"]),
               "materia": table["peeve"][str(coupon)]["ff7"], "visual": bit["visual"], "help": bit.get("help", "")}
        version = hashlib.sha256(json.dumps([row, media.get("mod", {}).get("sha256")], sort_keys=True).encode()).hexdigest()
        history = events.get(f"spell/{i}", [])
        state = review.stage_state(history, version)
        status = "unreviewed" if state["reviewed"] is None or not state["matches"] else state["status"]
        rows.append({**row, "coupon_help": coupon_help.get(coupon, ""), "media": media, "version": version, "status": status, "stale": not state["matches"],
                     "history": [{"who": e.who, "time": e.time, "text": e.text, "status": e.status}
                                 for e in reversed(history)]})
    return sorted(rows, key=lambda row: row["id"])


def add_routes(app, board):
    async def listing(request):
        b = board(request)
        rows = await asyncio.to_thread(catalog, b.studio.mod, config.OUT, b.store)
        return web.json_response({"spells": rows, "who": who_from_headers(request)}, headers={"Cache-Control": "no-store"})

    async def save(request):
        b = board(request)
        data = await request.json()
        spell = int(request.match_info["id"])
        rows = await asyncio.to_thread(catalog, b.studio.mod, config.OUT, b.store)
        row = next((r for r in rows if r["id"] == spell), None)
        if row is None:
            raise web.HTTPNotFound(text="Unknown spell")
        if not isinstance(data, dict) or data.get("version") != row["version"]:
            raise web.HTTPConflict(text="This spell has changed. Reload it before saving your review.")
        who = who_from_headers(request) or data.get("who")
        note = data.get("text", "")
        action = data.get("action")
        if not isinstance(who, str) or not who.strip() or not isinstance(note, str):
            raise web.HTTPBadRequest(text="Enter your name and a valid note.")
        if action not in ("note", "approved", "changes") or (action in ("note", "changes") and not note.strip()):
            raise web.HTTPBadRequest(text="Add a note describing what to change or remember.")
        if action == "approved" and "mod" not in row["media"]:
            raise web.HTTPConflict(text="Record the mod cast before approving it.")
        try:
            ev = await asyncio.to_thread(b.store.add, f"spell/{spell}", who, "note" if action == "note" else "status",
                                         status=None if action == "note" else action, text=note.strip(),
                                         hash=row["version"], branch_name=b.studio.branch, stage="ingame")
        except review.ReviewError as e:
            raise web.HTTPBadRequest(text=str(e)) from e
        return web.json_response({"who": ev.who, "time": ev.time, "text": ev.text, "status": ev.status},
                                 status=201)

    async def media(request):
        branch, name = (request.match_info[k] for k in ("branch", "name"))
        if not BRANCH.fullmatch(branch) or not MEDIA.fullmatch(name):
            raise web.HTTPNotFound()
        path = config.OUT / branch / "spell-casts" / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    app.router.add_get("/api/review/spells", listing)
    app.router.add_post(r"/api/review/spells/{id:\d+}", save)
    app.router.add_get("/files/spell-review/{branch}/{name}", media)

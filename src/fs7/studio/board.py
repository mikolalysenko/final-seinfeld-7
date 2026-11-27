"""Studio routes for the model viewer and the art review board.

Review state is not mod/: the board writes it from any checkout, including
the read-only main one (fs7.review has the store layout). Who wrote an event
comes from tailscale serve's identity header when the studio is published on
the tailnet, else from the name the page sends.

Every card shows, for each pipeline stage (fs7.review.PIPES), FF7's original
next to the current version. The pictures are made on the server
(studio/thumbs.py: T079's renderer for models, the build's own encoders for
sprites, ffmpeg for movie frames) the first time someone asks, in a small
thread pool, and kept in the review store's thumbs/ by a hash of what they
show. The board JSON only carries their URLs (/api/review/thumb/<key>.png);
the specs behind the keys stay on the server. If a server render fails, the
page falls back to rendering a model in the browser (three.js) as T080 did.

Concept candidates (T116): the concept stage's sheet carries a gallery, one
section per brief (T114) with its rounds newest first; each candidate has a
small JPEG thumbnail (/api/review/candidate/<id>.jpg, made once per sha1)
and its full-size PNG (/files/art/..., loaded only when opened), next to
the FF7 templates (T094) and references (T060) to compare with. Picks,
rejects, resets and per-candidate notes are POSTed like any other event;
/api/review/concepts is the summary of every brief.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web

from .. import config, review
from . import thumbs as T
from .models import KINDS, ModelError, Models

SAFE = re.compile(r"^[A-Za-z0-9_.@ ()'·-]+(/[A-Za-z0-9_.@ ()'·-]+)*$")
THUMB_KEY = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
IMAGE_EXT = (".png", ".jpg", ".jpeg")
CHECK_VERSION = 1


def _safe_rel(rel: str) -> str:
    if not rel or ".." in rel.split("/") or rel.startswith("/") or not SAFE.match(rel):
        raise web.HTTPBadRequest(text="bad path")
    return rel


def gen_label(shotdir: Path) -> str:
    """How a generated shot was made, from the runner's out.json (tools/fmv_gen/run.py):
    "Wan2.2-Fun-A14B-Control GGUF Q6_K · full 20 steps · start: first · seed 123 · 529 s"."""
    try:
        m = json.loads((shotdir / "out.json").read_text())
    except (OSError, ValueError):
        return ""
    parts = [m.get("model", "").split(" (")[0], f"{m.get('mode', '')} {m.get('steps', '')} steps".strip(),
             f"control: {m['control'].split()[0]}" if m.get("control") else "",
             f"start: {m['start']}" if m.get("start") else "", f"seed {m['seed']}" if "seed" in m else "",
             f"{sum(m.get('seconds') or [0]):.0f} s" if m.get("seconds") else "", (m.get("generated") or "")[:16]]
    return " · ".join(x for x in parts if x and x != "steps")


class Board:
    def __init__(self, studio):
        self.studio = studio
        self.store = review.Store()
        self._models: Models | None = None
        self._thumbs: T.Thumbs | None = None
        self.specs: dict[str, dict] = {}            # thumbnail key -> render spec (filled by rows())
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="fs7-thumbs")
        self._recorder = None                       # musicboard.Recorder: in-game takes of the music cues (T103)

    @property
    def models(self) -> Models:
        if self._models is None:
            self._models = Models(self.studio.disc, self.studio.mod)
        return self._models

    @property
    def thumbs(self) -> T.Thumbs:
        if self._thumbs is None:
            # its own disc handle and model cache: it renders in the pool, the 3D viewer on the event loop
            self._thumbs = T.Thumbs(self.store.root / "thumbs", self.studio.mod, self.store)
        return self._thumbs

    @property
    def recorder(self):
        if self._recorder is None:
            from .musicboard import Recorder
            self._recorder = Recorder(self.store, self.studio.mod, self.studio.branch)
        return self._recorder

    def mod_root(self, snapshot: str | None) -> Path:
        if not snapshot:
            return self.studio.mod
        d = self.store.snapshot_dir(snapshot)
        if d is None:
            raise web.HTTPNotFound(text=f"no review snapshot {snapshot}")
        return d

    # -- pictures ------------------------------------------------------------------------
    def picture(self, spec: dict | None, fallback: dict | None = None) -> dict | None:
        """A spec -> what the page gets: {img} (server render, made on first
        request), {text}, or None; models also carry the browser fallback."""
        if spec is None or "text" in spec:
            return spec
        key = T.spec_key(spec)
        self.specs[key] = spec
        out = {"img": f"/api/review/thumb/{key}.png"}
        if spec.get("type") == "spectrogram":       # a music cue's audio (T103): the strip and what it shows
            akey = T.spec_key(spec["audio"])
            self.specs[akey] = spec["audio"]
            out["audio"] = f"/api/review/audio/{akey}.mp3"
        if spec.get("label"):
            out["label"] = spec["label"]
        if fallback:
            out.update(fallback)
        return out

    def _browser(self, spec: dict | None) -> dict | None:
        """T080's browser render of a model, used when the server can't render it."""
        if not spec or spec.get("type") != "model":
            return None
        side = spec["side"]
        params = {"kind": spec["kind"], "name": spec["name"], "side": "original" if side == "original" else "mod"}
        if spec.get("snapshot"):
            params["snapshot"] = spec["snapshot"]
        key = f"{'orig' if side == 'original' else spec.get('hash')}-{spec['kind']}-{spec['name']}"
        return {"model": params, "key": key}

    def stage_pictures(self, row: dict, st: dict) -> dict:
        pv = T.previews(row, st, self.studio.mod, self.store)
        if pv["original"] is None and st["stage"] in ("concept", "template", "wip", "ingame") and row["kind"] != "concept":
            main = next(x for x in row["stages"] if x["main"])      # work in progress next to FF7's original
            pv["original"] = T.previews(row, main, self.studio.mod, self.store)["original"]
        if row["kind"] == "summon" and row.get("hidden") and st["stage"] == "final" and pv["current"]:
            pv["current"] = {"text": "hidden: the creature is never drawn"}
        return {side: self.picture(pv[side], self._browser(pv[side])) for side in ("original", "current")}

    def ingame(self, st: dict, row: dict | None = None) -> list[dict]:
        out = []
        if row is not None and row.get("pipe") in review.MUSIC_PIPES:       # in-game takes: spectrogram and audio
            from .musicboard import best_takes, spectro, take_audio, _take_label
            ours, _ = best_takes(st["info"])
            if ours:
                pic = self.picture(spectro(take_audio(ours), _take_label(ours, "in game")))
                out.append({**pic, "who": "", "time": ours.get("time", ""), "current": bool(ours.get("current"))})
            return out
        for s in st["info"].get("shots", []):
            img = "/files/review/" + s["file"] if s.get("file") else "/files/out/" + s["out"]
            out.append({"img": img, "who": s.get("who", ""), "time": s.get("time", ""), "text": s.get("text", "")})
        return out

    # -- rows ----------------------------------------------------------------------------
    def rows(self, fresh: bool = False, detail_id: str | None = None) -> list[dict]:
        if not self.store.available():
            raise web.HTTPServiceUnavailable(text=f"review store {self.store.root} not reachable (NAS?)")
        rows = review.board(self.store, self.studio.mod, here=self.studio.branch, fresh=fresh)
        for r in rows:
            if r["kind"] == "summon":
                r["hidden"] = self._summon_hidden(r)
            for st in r["stages"]:
                pics = self.stage_pictures(r, st)
                st["thumbs"] = pics
                st["shows"] = ("snapshot" if st.get("snapshot") and st["snapshot"] != st["hash"] and pics["current"]
                               else "mod" if pics["current"] else None)
                if st["stage"] == "ingame":
                    r["ingame"] = self.ingame(st, r)
                if r["id"] != detail_id:            # keep the board small; the detail sheet has it all
                    st.pop("files", None)
                    st["info"] = {k: v for k, v in st["info"].items()
                                  if k in ("of", "ca", "video", "dir", "name", "previews", "ff7", "song", "cands")}
            # the card: FF7's original and the main stage's current version; before
            # there is one, the asset's own work in progress (a WIP export, a keyframe)
            main = next(x for x in r["stages"] if x["main"])
            later = next((x for x in reversed(r["stages"]) if x["has"] and x["stage"] in ("wip", "keyframe")
                          and (x["thumbs"]["current"] or {}).get("img")), None)
            if main["thumbs"]["current"] or later is None:
                r["thumbs"] = {**main["thumbs"], "shows": main["shows"], "stage": main["stage"]}
            else:
                r["thumbs"] = {"original": main["thumbs"]["original"], "current": later["thumbs"]["current"],
                               "shows": later["shows"], "stage": later["stage"]}
            r.setdefault("ingame", [])
            r["check"] = self.cached_check(r)
            if r.get("pipe") in review.MUSIC_PIPES:
                self._music_card(r)
        self._want_takes(rows)
        return rows

    def _music_card(self, r: dict) -> None:
        """A cue's card: FF7's song (its in-game take once there is one, else the sampler's), ours
        (the render), our in-game take; the background take's state."""
        from .musicboard import recording_state, spectro, take_audio, _take_label
        ig = next(x for x in r["stages"] if x["stage"] == "ingame")
        ff7 = (ig["info"].get("ff7") or [None])[0]
        if ff7:
            r["thumbs"]["original"] = self.picture(spectro(take_audio(ff7), _take_label(ff7, "FF7")))
        r["recording"] = recording_state(self._recorder, r)

    def _want_takes(self, rows: list[dict]) -> None:
        """Queue the in-game takes the music rows miss (background, one emulator at a time)."""
        if not any(r.get("pipe") in review.MUSIC_PIPES for r in rows):
            return
        from .musicboard import recording_state, want_takes
        try:
            want_takes(self.recorder, rows)
        except Exception:                      # noqa: BLE001 - takes are a bonus; the board must load
            return
        for r in rows:
            if r.get("pipe") in review.MUSIC_PIPES:
                r["recording"] = recording_state(self._recorder, r)

    def _summon_hidden(self, row: dict) -> bool:
        from ..summons import load
        if row["hash"] == review.ORIGINAL:
            return False
        patches, _ = load(self.studio.mod)
        return any(p.summon.key == row["id"].split("/", 1)[1] and p.hide for p in patches)

    def detail(self, aid: str) -> dict:
        rows = self.rows(fresh=True, detail_id=aid)
        row = next((r for r in rows if r["id"] == aid), None)
        if row is None:
            raise web.HTTPNotFound(text=f"no asset {aid}")
        ctx = review.Context(self.studio.mod, store=self.store, here=self.studio.branch)
        a = ctx.assets[aid]
        for st in row["stages"]:
            info = review.stage_content(a, st["stage"], ctx, detail=True).info
            if "cands" in st["info"]:                # the brief statuses row() worked out from the stage's state
                info.setdefault("cands", {})["status"] = st["info"]["cands"].get("status", {})
            st["info"] = info
            st["media"] = self.stage_media(row, st)
            gal = self.stage_briefs(info, st)
            if gal:
                st["gallery"] = self.gallery(gal, st["owner"], ctx)
        evs = list(self.store.events().get(aid, []))
        cid = row.get("concept")
        if cid and cid != aid:
            evs += [e for e in self.store.events().get(cid, []) if (e.stage or "concept") == "concept"]
            evs.sort(key=lambda e: (e.time, e.id))
        row["threads"] = review.threads(evs)
        for t in _walk(row["threads"]):
            t["stage"] = t.get("stage") or ("concept" if t["asset"] != aid else review.MAIN[row["pipe"]])
        return row

    # -- concept candidates (T116) ----------------------------------------------------------------
    @staticmethod
    def stage_briefs(info: dict, st: dict) -> list[dict]:
        """One gallery section per brief the stage shows: the briefs reviewed here, with their candidates
        (review's info["gallery"]), then T114's other briefs for this asset (info["briefs"]: those that
        list it but are reviewed on another stage), each saying where."""
        gal = list(info.get("gallery") or [])
        have = {g["brief"] for g in gal}
        subjects = review.concept_subjects()
        for b in info.get("briefs") or []:
            if b["id"] in have:
                continue
            owner, stage = review.brief_owner(b["id"], b.get("subject"), subjects)
            here = owner == st["owner"] and stage == st["stage"]
            gal.append({"brief": b["id"], "info": b, "n": 0, "n_rounds": 0, "rounds": [], "picked": [],
                        "unexported": [], "cost": None, "uncosted": 0,
                        "elsewhere": None if here else {"owner": owner, "stage": stage}})
        return gal

    def gallery(self, gal: list[dict], owner: str, ctx: review.Context) -> list[dict]:
        """review's gallery (briefs, rounds, candidates) with what the page loads: each candidate's
        thumbnail and full-size URLs, the FF7 templates and references to compare with."""
        for g in gal:
            info = g.get("info") or {}
            g["templates"] = self.brief_templates(info, owner, ctx)
            g["references"] = [self.reference(r) for r in info.get("references", [])]
            for rd in g["rounds"]:
                for c in rd["candidates"]:
                    c["thumb"] = f"/api/review/candidate/{c['id']}.jpg?h={c['sha1'][:12]}"
                    # a transparent candidate: its full size flattened on the sheet's light ground (T117)
                    c["full"] = f"/api/review/candidate/{c['id']}.png?h={c['sha1'][:12]}" if c.get("alpha") \
                        else "/files/art/" + c["path"].removeprefix(review.ART_DIR + "/")
                    c["refs"] = [self.reference(r) for r in c.get("references", [])]
                    c.pop("round_info", None)
        return gal

    def brief_templates(self, brief: dict, owner: str, ctx: review.Context) -> list[dict]:
        """The FF7 templates (T094) a brief names, else those of every asset its subject has: the
        turnaround (or portrait, or the shot's sheet), the first key poses and FF7's colours."""
        from .. import templates as TM
        keys = list(brief.get("templates") or [])
        if not keys:
            keys = [a.template for a in ctx.assets.values() if a.template and owner in (a.concept, a.id)]
            if owner.startswith("movie/") and "/shot" in owner:
                movie, shot = owner.split("/")[1], int(owner.rsplit("shot", 1)[1])
                keys = [f"shot-{movie}-{shot:02d}"]
        out = []
        for k in dict.fromkeys(keys):
            try:
                ck = TM.canonical(k)
            except KeyError:
                continue
            shot = TM.SHOT.fullmatch(ck)
            d = ctx.templates().get((f"movie-{shot.group(1)}" if shot else ck).lower())
            if d is None:
                out.append({"key": k, "label": f"{k}: not generated yet (fs7 template)"})
                continue
            try:
                index = json.loads((d / "index.json").read_text())
            except (OSError, ValueError):
                continue
            images = index.get("images") or [{"file": x["file"], "label": x.get("title", ""), "role": x.get("role")}
                                             for x in index.get("sheets", []) if x.get("file")]
            if shot:
                n = int(shot.group(2))
                files = [x["file"] for x in index.get("sheets", []) if x.get("shot") == n and x.get("file")][:1]
            else:
                roles = {}
                for im in images:
                    roles.setdefault(im.get("role"), im["file"])
                files = [index.get("preview")] + [roles.get(r) for r in ("portrait", "keyposes", "colours")]
            labels = {im["file"]: im.get("label") or im.get("role") or im["file"] for im in images}
            roles = {im["file"]: im.get("role") or Path(im["file"]).stem for im in images}
            for f in dict.fromkeys(x for x in files if x):
                rel = f"{review.TEMPLATES_DIR}/{d.name}/{f}"
                pic = self.picture({"type": "image", "root": "work", "path": rel, "hash": index.get("made")})
                out.append({"key": k, "role": roles.get(f, Path(f).stem), "label": f"FF7 {k} · {labels.get(f, f)}",
                            "thumb": pic["img"], "full": f"/files/templates/{d.name}/{f}"})
        return out

    def reference(self, path: str) -> dict:
        """A reference a brief or a candidate names: a repo file under references/ (T060), a template or
        another candidate on the NAS; pictures get a thumbnail and a full-size link."""
        rel = path.strip().removeprefix("$FS7_WORK/").removeprefix("work/")
        item = {"label": path}
        if ".." in rel.split("/") or rel.startswith("/") or Path(rel).suffix.lower() not in IMAGE_EXT:
            return item
        if rel.startswith("references/"):
            url = "/files/references/" + rel.removeprefix("references/")
            spec = {"type": "image", "root": "refs", "path": rel.removeprefix("references/")}
            p = self.studio.mod.parent / rel
        elif rel.startswith((review.TEMPLATES_DIR + "/", review.ART_DIR + "/")):
            url = f"/files/{rel}"
            spec = {"type": "image", "root": "work", "path": rel}
            p = config.WORK / rel
        else:
            return item
        spec["hash"] = T._file_hash(p)
        if spec["hash"] == "missing":
            return {**item, "label": f"{path} (missing)"}
        return {**item, "thumb": self.picture(spec)["img"], "full": url}

    def candidate_thumb(self, cid: str, full: bool = False) -> Path:
        """A candidate's gallery JPEG (made once per sha1, kept in the store's thumbs/); `full`: the
        full-size PNG flattened on the sheet's light ground."""
        c = next((c for c in review.candidates(config.WORK) if c.id == cid), None)
        if c is None:
            c = next((c for c in review.candidates(config.WORK, fresh=True) if c.id == cid), None)
        if c is None:
            raise web.HTTPNotFound(text=f"no candidate {cid}")
        return self.thumbs.get(T.candidate_spec({"path": c.path, "sha1": c.sha1}, full=full))

    def stage_media(self, row: dict, st: dict) -> list[dict]:
        """Extra pictures and files for a stage in the detail sheet: [{img|video|href, label}]."""
        info, s, out = st["info"], st["stage"], []
        view = row["view"]
        shot = view.get("shot") or {}
        movie = shot.get("movie") or view.get("movie", {}).get("name")
        if s == "concept":
            for f in info.get("sheets", []):
                out.append({"img": f"/files/modfile/{f}", "href": f"/files/modfile/{f}", "label": Path(f).name})
            for x in info.get("sources", []):
                out.append(self._art(x))
        elif s == "wip":
            for f in st.get("files", []):
                out.append({"img": f"/files/modfile/{f}", "href": f"/files/modfile/{f}", "label": Path(f).name})
            for x in info.get("sources", []):
                out.append(self._art(x))
        elif s == "template" and info.get("dir"):
            index = info.get("index", {})       # T094: sheets [{file, title, role}], files [{file, title, role}]
            base = f"/files/templates/{info['dir'].removeprefix(review.TEMPLATES_DIR + '/')}"
            sheets = [x for x in index.get("sheets", index.get("images", [])) if x.get("file")]
            if row["kind"] in ("shot", "movie"):
                sheets = [x for x in sheets if x.get("shot") in (None, shot.get("shot"))]
            for im in sheets:
                out.append({"img": f"{base}/{im['file']}", "href": f"{base}/{im['file']}",
                            "label": im.get("title") or im.get("label") or im["file"]})
            for f in index.get("files", []):
                if f.get("file"):
                    out.append({"href": f"{base}/{f['file']}", "download": True,
                                "label": f"{f.get('title') or f.get('label') or f['file']} ({f['file']})"})
        elif s == "storyboard" and movie:
            first, last = shot.get("first"), shot.get("last")
            if first is not None and last is not None:
                for label, fr in (("first", first), ("middle", (first + last) // 2), ("last", last)):
                    spec = {"type": "frame", "root": "work", "video": f"movies/{movie}/{movie}.mp4", "frame": fr}
                    out.append({**self.picture(spec), "label": f"FF7 frame {fr} ({label})"})
                out.append({"video": f"/files/movies/{movie}/{movie}.mp4#t={first / 15:.2f},{(last + 1) / 15:.2f}",
                            "label": f"FF7, frames {first}–{last}"})
            elif not shot:
                out.append({"img": f"/files/movies/{movie}/sheet.jpg", "href": f"/files/movies/{movie}/sheet.jpg",
                            "label": "FF7's shots"})
        elif s == "keyframe":
            for f in info.get("refs", []) + info.get("keys", []):
                out.append({"img": f"/files/{f}", "href": f"/files/{f}",
                            "label": ("FF7 " if "/first" in f or "/last" in f else "new ") + Path(f).name})
            for t in info.get("template", []):
                url = f"/files/templates/{t['file'].removeprefix(review.TEMPLATES_DIR + '/')}"
                out.append({"img": url, "href": url, "label": f"template: {t['title'] or Path(t['file']).name}"})
        elif s == "layout" and movie and shot:
            if info.get("layout"):
                out.append({"video": f"/files/{info['layout']}", "label": "layout (motion control)"})
            if st["hash"] not in (None, review.ORIGINAL):
                gen = config.WORK / "movies" / movie / "gen" / f"shot{shot['shot']:02d}"
                out.append({"video": f"/files/movies/{movie}/gen/shot{shot['shot']:02d}/out.mp4",
                            "label": "generated" + (f" ({gen_label(gen)})" if gen_label(gen) else "")})
        elif s == "encoded" and info.get("video"):
            out.append({"video": f"/files/encoded/{Path(info['video']).name}" +
                        (f"#t={shot['first'] / 15:.2f},{(shot['last'] + 1) / 15:.2f}" if shot.get("first") is not None
                         else ""), "label": "encoded replacement"})
        elif row.get("pipe") in review.MUSIC_PIPES:
            from .musicboard import stage_media
            out += stage_media(self, row, st)
        elif s == "final" and (view.get("model") or {}).get("name"):
            out += self.model_media(row, st)
        elif s == "ingame":
            from ..tasks import channel
            if movie and (config.OUT / channel() / "movies" / f"{movie}-scene.mp4").is_file():
                out.append({"video": f"/files/encoded/{movie}-scene.mp4",
                            "label": "in game: fs7 movie scene (picture + the game's sound)"})
            for x in self.ingame(st):
                out.append({"img": x["img"], "href": x["img"],
                            "label": "in game " + (f"· {x['who']} {x['time'][:16]}" if x["who"] else x["text"])})
        return out

    def model_media(self, row: dict, st: dict) -> list[dict]:
        """A model's turntable and its animations, FF7's next to ours (T090), rendered on request."""
        m = row["view"]["model"]
        pv = T.previews(row, st, self.studio.mod, self.store)
        sides = [("FF7", pv["original"])] + ([("ours" if not pv["current"].get("snapshot") else "submitted",
                                              pv["current"])] if pv["current"] and "type" in pv["current"] else [])
        if row.get("hidden"):
            sides = sides[:1]                   # a hidden creature: nothing of ours to draw
        out = [{**self.picture({**spec, "type": "turntable", "pose": None}), "label": f"{who}: turntable"}
               for who, spec in sides]
        try:
            info = self.models.info(m["kind"], m["name"])
        except ModelError:
            return out
        fps = info.get("fps", 15)
        clips = []
        for i, an in enumerate(info.get("animations", [])):
            urls = {who: self.picture({**spec, "type": "clip", "pose": None, "anim": i, "fps": fps})["img"]
                    for who, spec in sides}
            clips.append({"name": an["name"], "frames": an["frames"], **urls})
        if clips:
            out.append({"clips": clips, "fps": fps, "label": "animations"})
        return out

    def _art(self, x: dict) -> dict:
        p = x["path"]
        mb = f"{x['bytes'] / 1e6:.1f} MB" if x["bytes"] > 1e5 else f"{x['bytes'] // 1024} KB"
        item = {"label": f"$FS7_WORK/{p} ({mb}, {x['time'].replace('T', ' ')})", "source": True}
        if Path(p).suffix.lower() in IMAGE_EXT:
            item["img"] = item["href"] = f"/files/art/{p.removeprefix(review.ART_DIR + '/')}"
        return item

    # -- animation template check (T094) ---------------------------------------------------------
    def _check_target(self, row: dict) -> tuple[str, str, Path, str] | None:
        """(kind, name, the mod folder to check: this checkout's or the submitted snapshot, its hash)."""
        m = row["view"].get("model") or {}
        if not m.get("name"):
            return None
        final = next((x for x in row["stages"] if x["stage"] == "final"), None)
        if final is None or final["hash"] in (None, review.ORIGINAL):
            return None
        snap = final.get("snapshot") if final.get("snapshot") and final["snapshot"] != final["hash"] else None
        return m["kind"], m["name"], self.mod_root(snap), snap or final["hash"]

    def _check_paths(self, kind: str, name: str, digest: str) -> tuple[Path, Path]:
        stem = self.store.root / "checks" / f"v{CHECK_VERSION}-{digest}-{kind}-{name}"
        return stem.with_suffix(".json"), stem.with_suffix(".png")

    def cached_check(self, row: dict) -> dict | None:
        """The last animation check of this exact content (for the card's badge), or None."""
        t = self._check_target(row)
        if t is None:
            return None
        js, png = self._check_paths(t[0], t[1], t[3])
        try:
            res = json.loads(js.read_text())
        except (OSError, ValueError):
            return None
        if png.exists():
            res["overlay"] = f"/files/review/checks/{png.name}"
        return res

    def run_check(self, row: dict) -> dict | None:
        """T094's animation template check (fs7.templates.cached_check(kind, name, gltf)) on the
        model's glTF in this checkout or the submitted snapshot; the result and its ghost overlay
        are kept in the review store per content hash for the card's badge."""
        try:
            from ..templates import cached_check
        except ImportError:
            return None
        t = self._check_target(row)
        if t is None:
            return None
        kind, name, root, digest = t
        js, png = self._check_paths(kind, name, digest)
        if not js.exists():
            gltf = model_gltf(kind, name, root)
            if gltf is None:
                return None
            res = cached_check(kind, name, gltf) or {}
            level = res.get("level") or res.get("status")
            if not level:
                return None
            summary = str(res.get("summary") or "")
            items = [i if isinstance(i, str) else f"{i.get('level', '')}: {i.get('what', '')} {i.get('text', '')}".strip()
                     for i in res.get("issues", res.get("items", []))]
            clean = {"status": {"error": "fail"}.get(level, level), "level": level, "summary": summary.splitlines()[0]
                     if summary else "", "details": summary, "items": items}
            js.parent.mkdir(parents=True, exist_ok=True)
            ghost = res.get("ghost")
            if ghost and Path(ghost).is_file():
                shutil.copyfile(ghost, png)
            js.write_text(json.dumps(clean, indent=1, default=str))
        return self.cached_check(row)

    def meta(self, request) -> dict:
        return {"statuses": list(review.STATUSES), "labels": review.LABELS, "groups": list(review.GROUPS),
                "stages": {k: {"name": review.STAGE_LABELS[k], "short": review.STAGE_SHORT[k]}
                           for k in review.STAGES}, "pipes": review.PIPES, "help": review.STAGE_HELP,
                "who": who_from_headers(request), "store": str(self.store.root), "branch": self.studio.branch}

    # -- movie stills (T080; kept for links that still point here) --------------------------------
    def still(self, movie: str, shot: int | None, src: str) -> Path:
        """A JPEG still from a generated shot or the encoded replacement, cached in thumbs/."""
        from ..tasks import channel
        if src == "gen" and shot is not None:
            video = config.WORK / "movies" / movie / "gen" / f"shot{shot:02d}" / "out.mp4"
        elif src == "encoded":
            video = config.OUT / channel() / "movies" / f"{movie}.mp4"
        else:
            raise web.HTTPBadRequest(text="src must be gen (with shot) or encoded")
        if not video.is_file():
            raise web.HTTPNotFound(text=f"no {video.name}")
        digest = review.file_sha1(video)[:12]
        out = self.store.root / "thumbs" / f"still-{src}-{movie}-{shot or 0}-{digest}.jpg"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name("." + out.name)
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", "thumbnail=30,scale=320:-2",
                                "-frames:v", "1", "-q:v", "4", "-f", "image2", str(tmp)], capture_output=True)
            if r.returncode or not tmp.exists():
                raise web.HTTPInternalServerError(text=f"ffmpeg: {r.stderr.decode()[-300:]}")
            tmp.replace(out)
        return out


def model_gltf(kind: str, name: str, root: Path) -> Path | None:
    """The glTF a mod folder (mod/ or a review snapshot) gives a model, as the build finds it."""
    if kind == "battle" and name.upper() == "FROG":       # the Frog status's model: mod/models/frog/ (partyfrog.py)
        from ..partyfrog import mod_gltf
        return mod_gltf(root)[0]
    if kind == "battle":
        from ..battlemodel import mod_models
        return mod_models(root)[0].get(name.upper())
    if kind == "field":
        from ..fieldmodel.mod import SUFFIXES, folder
        return next((p for s in SUFFIXES if (p := folder(root) / f"{name.upper()}{s}").exists()), None)
    if kind == "summon":
        from ..summons import load
        for p in load(root)[0]:
            for f, g in p.gltf.items():
                if f.split(".")[0] == name.upper():
                    return Path(g)
    return None


def _walk(items: list[dict]):
    for it in items:
        yield it
        yield from _walk(it["replies"])


def who_from_headers(request) -> str | None:
    login = request.headers.get("Tailscale-User-Login", "")
    if login:
        return login.split("@", 1)[0]
    name = request.headers.get("Tailscale-User-Name", "")
    return name.split()[0].lower() if name else None


def add_routes(app: web.Application, S) -> None:
    def B(request) -> Board:
        s = S(request)
        if not hasattr(s, "board") or s.board is None:
            s.board = Board(s)
        return s.board

    async def blocking(request, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(B(request).pool, fn, *args)

    # -- models ------------------------------------------------------------------------
    def _model_args(request):
        kind = request.match_info["kind"]
        if kind not in KINDS:
            raise web.HTTPNotFound(text=f"kind must be one of {', '.join(KINDS)}")
        name = request.match_info["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
            raise web.HTTPBadRequest(text="bad model name")
        q = request.query
        mod = None
        if q.get("side", "original") == "mod":
            mod = B(request).mod_root(q.get("snapshot"))
        return kind, name, mod

    async def model_catalog(request):
        return web.json_response(B(request).models.catalog())

    async def model_glb(request):
        kind, name, mod = _model_args(request)
        q = request.query
        try:
            data = B(request).models.glb(kind, name, mod, weapon=int(q["weapon"]) if q.get("weapon") else None,
                                         animations=q.get("anims", "1") != "0")
        except ModelError as e:
            raise web.HTTPNotFound(text=str(e))
        return web.Response(body=data, content_type="model/gltf-binary", headers={"Cache-Control": "no-cache"})

    async def model_info(request):
        kind, name, mod = _model_args(request)
        try:
            return web.json_response(B(request).models.info(kind, name, mod))
        except ModelError as e:
            raise web.HTTPNotFound(text=str(e))

    # -- review --------------------------------------------------------------------------
    async def board(request):
        b = B(request)
        rows = b.rows(fresh=request.query.get("fresh") == "1")
        resp = web.json_response({"meta": b.meta(request), "assets": rows,
                                  "coverage": review.coverage(rows)})
        resp.enable_compression()
        return resp

    async def asset(request):
        b = B(request)
        row = b.detail(request.match_info["id"])
        row["meta"] = b.meta(request)
        return web.json_response(row)

    async def post_event(request):
        b = B(request)
        aid = request.match_info["id"]
        body = await request.json()
        who = who_from_headers(request) or body.get("who") or ""
        action = body.get("action", "note")
        try:
            ctx = review.Context(b.studio.mod, store=b.store, here=b.studio.branch)
            asset = ctx.assets.get(aid)
            if asset is None:
                raise review.ReviewError(f"no asset {aid!r}")
            stage = review.check_stage(asset, body.get("stage"))
            owner = asset.concept if stage == "concept" and asset.kind != "concept" and asset.concept else aid
            if action == "status":
                status = body.get("status")
                if status not in review.STATUSES or status == "original":
                    raise review.ReviewError("status must be wip, ready, approved or changes")
                if status == "changes" and not (body.get("text") or "").strip():
                    raise review.ReviewError("say what to change")
                digest = body.get("hash")
                current = review.stage_content(asset, stage, ctx).hash
                if digest and digest != current:
                    # reviewing a snapshot submitted from another checkout: the decision is for that content
                    if b.store.snapshot_dir(digest) is None:
                        raise review.ReviewError(f"no snapshot {digest}")
                    ev = b.store.add(owner, who, "status", status=status, hash=digest, text=body.get("text", ""),
                                     branch_name=b.studio.branch, snapshot=True, stage=stage)
                else:
                    ev = review.set_status(b.store, asset, status, who, body.get("text", ""), b.studio.mod,
                                           here=b.studio.branch, digest=current, stage=stage, ctx=ctx)
            elif action in review.DECISIONS or (action == "note" and body.get("candidate")):
                ev = review.decide(b.store, asset, str(body.get("candidate") or ""), action, who,
                                   body.get("text", ""), ctx=ctx, reply_to=body.get("reply_to"),
                                   here=b.studio.branch)
            elif action == "note":
                ev = b.store.add(owner, who, "note", text=body.get("text", ""), reply_to=body.get("reply_to"),
                                 branch_name=b.studio.branch, stage=stage)
            else:
                raise review.ReviewError("action must be status, note, pick, reject or reset")
        except review.ReviewError as e:
            raise web.HTTPBadRequest(text=str(e))
        return web.json_response({"event": review._event_json(ev)})

    async def bulk(request):
        """Bulk approve (T120): {items: [{id, stage, hash}], text, who} -> one approval per asset and stage."""
        b = B(request)
        body = await request.json()
        who = who_from_headers(request) or body.get("who") or ""

        def run():
            ctx = review.Context(b.studio.mod, store=b.store, here=b.studio.branch)
            return review.bulk_status(b.store, ctx, list(body.get("items") or []), who, body.get("text", ""),
                                      body.get("status", "approved"), here=b.studio.branch)
        try:
            evs, skipped = await blocking(request, run)
        except review.ReviewError as e:
            raise web.HTTPBadRequest(text=str(e))
        return web.json_response({"events": [review._event_json(e) for e in evs], "skipped": skipped})

    async def thumb(request):
        """A board picture by key: rendered on the server the first time (T079's renderer,
        the build's encoders, ffmpeg), then served from the store's thumbs/."""
        b = B(request)
        key = request.match_info["key"]
        if not THUMB_KEY.match(key):
            raise web.HTTPBadRequest(text="bad key")
        spec = b.specs.get(key)
        if spec is None:                       # e.g. the studio restarted since the page loaded the board
            await blocking(request, b.rows)
            spec = b.specs.get(key)
        if spec is None:
            raise web.HTTPNotFound(text="unknown picture; reload the board")
        try:
            path = await blocking(request, b.thumbs.get, spec)
        except T.Hidden:
            return web.Response(status=204)
        except Exception as e:                 # noqa: BLE001 - the page falls back (browser render, a note)
            raise web.HTTPInternalServerError(text=f"{type(e).__name__}: {e}")
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    async def check(request):
        b = B(request)
        aid = request.match_info["id"]
        row = next((r for r in b.rows() if r["id"] == aid), None)
        if row is None:
            raise web.HTTPNotFound(text=f"no asset {aid}")
        try:
            res = await blocking(request, b.run_check, row)
        except Exception as e:                 # noqa: BLE001
            return web.json_response({"status": "error", "summary": f"{type(e).__name__}: {e}"})
        return web.json_response(res or {"status": "none"})

    async def put_thumb(request):
        b = B(request)
        key = request.match_info["key"]
        if not THUMB_KEY.match(key):
            raise web.HTTPBadRequest(text="bad key")
        data = await request.read()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 2 << 20:
            raise web.HTTPBadRequest(text="PNG up to 2 MB")
        out = b.store.root / "thumbs" / f"{key}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{key}.tmp")
        tmp.write_bytes(data)
        tmp.replace(out)
        return web.json_response({"img": f"/files/review/thumbs/{key}.png"})

    async def candidate_thumb(request):
        cid = request.match_info["id"]
        if not review.CANDIDATE_ID.match(cid):
            raise web.HTTPBadRequest(text="bad candidate id")
        b = B(request)
        try:
            path = await blocking(request, b.candidate_thumb, cid, request.match_info.get("ext") == "png")
        except web.HTTPException:
            raise
        except Exception as e:                 # noqa: BLE001 - the page shows "no picture"
            raise web.HTTPInternalServerError(text=f"{type(e).__name__}: {e}")
        return web.FileResponse(path, headers={"Cache-Control": "max-age=604800, immutable"})

    async def concepts(request):
        """Every brief: status, candidates, rounds, spend (the board's concept summary)."""
        b = B(request)
        if not b.store.available():
            raise web.HTTPServiceUnavailable(text=f"review store {b.store.root} not reachable (NAS?)")

        def summary():
            ctx = review.Context(b.studio.mod, store=b.store, here=b.studio.branch)
            out = review.concept_summary(b.store, here=b.studio.branch, ctx=ctx)
            for r in out["briefs"]:
                if r.get("cover"):
                    c = r["cover"]
                    r["cover"]["thumb"] = f"/api/review/candidate/{c['id']}.jpg?h={c['sha1'][:12]}"
            out["meta"] = {"store": str(b.store.root), "branch": b.studio.branch}
            return out
        resp = web.json_response(await blocking(request, summary))
        resp.enable_compression()
        return resp

    async def reference_file(request):
        """Reference pictures (references/, T060) a brief or a candidate names."""
        rel = _safe_rel(request.match_info["path"])
        if Path(rel).suffix.lower() not in IMAGE_EXT:
            raise web.HTTPNotFound()
        path = S(request).mod.parent / "references" / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def still(request):
        q = request.query
        movie = q.get("movie", "")
        if not re.fullmatch(r"[A-Z0-9_]{1,16}", movie):
            raise web.HTTPBadRequest(text="bad movie")
        shot = int(q["shot"]) if q.get("shot") else None
        return web.FileResponse(B(request).still(movie, shot, q.get("src", "")))

    async def coverage(request):
        return web.json_response(review.coverage(B(request).rows()))

    async def review_file(request):
        rel = _safe_rel(request.match_info["path"])
        if not rel.split("/", 1)[0] in ("thumbs", "files", "snapshots", "checks"):
            raise web.HTTPNotFound()
        path = B(request).store.root / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=3600"})

    async def mod_file(request):
        rel = _safe_rel(request.match_info["path"])
        path = S(request).mod / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def out_file(request):
        """In-game pictures under out/: shots/, try/<kind>-<NAME>/ (fs7 model try) and scenarios/ (fs7 scenario)."""
        rel = _safe_rel(request.match_info["path"])
        if not any(f"/{d}/" in f"/{rel}" for d in ("shots", "try", "scenarios")) or \
                Path(rel).suffix.lower() not in IMAGE_EXT:
            raise web.HTTPNotFound()
        path = config.OUT / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    def _work_file(sub: str):
        async def handler(request):
            rel = _safe_rel(request.match_info["path"])
            path = config.WORK / sub / rel
            if not path.is_file():
                raise web.HTTPNotFound()
            if sub == review.ART_DIR and path.suffix.lower() not in IMAGE_EXT:
                raise web.HTTPNotFound()             # big sources are listed, not served
            return web.FileResponse(path, headers={"Cache-Control": "no-cache"})
        return handler

    r = app.router
    r.add_get("/api/models", model_catalog)
    r.add_get("/api/models/{kind}/{name}.glb", model_glb)
    r.add_get("/api/models/{kind}/{name}/info", model_info)
    r.add_get("/api/review/board", board)
    r.add_get("/api/review/coverage", coverage)
    r.add_get("/api/review/still", still)
    r.add_get("/api/review/thumb/{key}.png", thumb)
    r.add_get("/api/review/candidate/{id}.{ext:jpg|png}", candidate_thumb)
    r.add_get("/api/review/concepts", concepts)
    r.add_get("/files/references/{path:.+}", reference_file)
    r.add_get("/api/review/check/{id:.+}", check)
    r.add_get("/api/review/asset/{id:.+}", asset)
    r.add_post("/api/review/asset/{id:.+}", post_event)
    r.add_post("/api/review/bulk", bulk)
    r.add_put("/api/review/thumbs/{key}.png", put_thumb)
    r.add_get("/files/review/{path:.+}", review_file)
    r.add_get("/files/modfile/{path:.+}", mod_file)
    r.add_get("/files/out/{path:.+}", out_file)
    r.add_get("/files/templates/{path:.+}", _work_file(review.TEMPLATES_DIR))
    r.add_get("/files/art/{path:.+}", _work_file(review.ART_DIR))
    from .musicboard import add_routes as music_routes
    music_routes(app, B)
    from .spells import add_routes as spell_routes
    spell_routes(app, B)



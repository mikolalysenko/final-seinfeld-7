"""The studio's Music tab (T097): every cue in mod/music, an editor, instant
playback from the game's own sounds (fs7.sampler), the show's reference clips
for A/B (work/music-ref), the emulator for the real thing, save in a task worktree.

`python -m fs7.studio.music SCORE IMAGE.cue OUT.wav` records one score through
the game's sound driver; the server runs it in a subprocess (the emulator core
can be started only once per process).
"""

from __future__ import annotations

import asyncio
import re
import sys
import tempfile
from pathlib import Path

from aiohttp import web

from .. import config, music
from .. import soundtrack as st

REF_KINDS = (".mp3", ".m4a", ".wav", ".mid")
CLIP_KINDS = (".mp4", ".png", ".jpg")     # review clips a task left: $FS7_WORK/music/review/ (T317)
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
RIFF_MENTION = re.compile(r"riffs? (\d{2})((?:(?:, | and | = )\d{2})*)")


def _refs_named(text: str) -> list[str]:
    """Reference clips a score's comments name ("riff-16", "riffs 01 = 13 = 45")."""
    out = []
    for line in text.splitlines():
        if not line.lstrip().startswith("#"):
            continue
        for m in re.finditer(r"riff-(\d{2})", line):
            out.append(m.group(1))
        for m in RIFF_MENTION.finditer(line):
            out += [m.group(1)] + re.findall(r"\d{2}", m.group(2))
    refs = [f"myinstants/seinfeld-sitcom-transition-bass-riff-{n}.mp3" for n in dict.fromkeys(out)]
    for line in text.splitlines():               # explicit: "# reference: <path under work/music-ref>"
        m = re.match(r"\s*#\s*reference:\s*(\S+)", line)
        if m and not m.group(1).startswith("ff7:") and m.group(1) not in refs:
            refs.append(m.group(1))
    return refs


def _parse(text: str, name: str) -> music.Score:
    try:
        return music.parse(text, name, config.MOD / "music")
    except music.ScoreError as e:
        raise web.HTTPBadRequest(text=str(e)) from None


def add_routes(app: web.Application, S) -> None:
    state: dict = {}

    def sampler(request):
        s = S(request)
        if "sampler" not in state:
            from ..sampler import Sampler
            state["sampler"] = Sampler(s.disc)
        return state["sampler"]

    def mod(request) -> Path:
        return Path(S(request).mod)

    def ff7(request, sc: music.Score) -> music.Score:
        need = {tr.source[0] for tr in sc.tracks if tr.source}
        if not need:
            return sc
        songs = state.setdefault("songs", {})
        missing = need - set(songs)
        if missing:
            songs.update(st.ff7_songs(S(request).disc, missing, config.WORK / "cache"))
        return st.imported(sc, songs)

    def ref_root() -> Path:
        from ..showaudio import ref_dir
        return ref_dir(config.WORK)

    def clip_root() -> Path:
        return config.WORK / "music" / "review"

    def clips() -> list[str]:
        """Review clips a task left for Mikola (emulator recordings with sound, sheets), newest first."""
        d = clip_root()
        if not d.is_dir():
            return []
        found = [p for p in d.iterdir() if p.suffix.lower() in CLIP_KINDS and not p.name.startswith(".")]
        return [p.name for p in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)]

    def image() -> Path:
        from ..tasks import channel
        return config.OUT / channel() / "final-seinfeld-7-disc1.bin"

    async def cues(request):
        root = mod(request) / "music"
        out = []
        for path in music.score_paths(root):
            text = path.read_text(encoding="utf-8")
            try:
                sc = music.parse(text, path.stem, root)
                info = dict(title=sc.title, use=sc.use, bpm=sc.bpm_at_bar(0), swing=round(sc.swing * 100),
                            seconds=round(sc.duration, 1), loop=sc.loop, voices=sc.voices(),
                            imports=sorted({tr.source[0] for tr in sc.tracks if tr.source}))
            except music.ScoreError as e:
                info = dict(title=path.stem, error=str(e))
            out.append(dict(name=path.stem, refs=_refs_named(text), **info))
        refs = []
        r = ref_root()
        if r.is_dir():
            refs = sorted(str(p.relative_to(r)) for p in r.rglob("*") if p.suffix in REF_KINDS[:3] and not p.name.startswith("._"))
        voices = st.load_voices(mod(request))
        return web.json_response(dict(cues=out, refs=refs, clips=clips(), editable=S(request).editable, ingame=image().exists(),
                                      instruments=["slap", "mouth", "kit", *voices], kit=sorted(st.KIT)))

    async def cue(request):
        name = request.match_info["name"]
        path = mod(request) / "music" / f"{name}.score"
        if not SAFE_NAME.match(name) or not path.exists():
            raise web.HTTPNotFound(text=f"no cue {name}")
        return web.json_response(dict(name=name, text=path.read_text(encoding="utf-8")))

    async def render(request):
        body = await request.json()
        sc = _parse(body["text"], body.get("name") or "riff")
        sc = ff7(request, sc)
        smp = sampler(request)
        loop = asyncio.get_running_loop()
        from ..sampler import wav_bytes
        audio = await loop.run_in_executor(None, smp.render, sc, st.load_voices(mod(request)))
        return web.Response(body=wav_bytes(audio), content_type="audio/wav")

    async def ingame(request):
        body = await request.json()
        name = body.get("name") or "riff"
        _parse(body["text"], name)                        # report score errors before booting anything
        img = image()
        if not img.exists():
            raise web.HTTPConflict(text=f"no build at {img}: run make build1 in this checkout first")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"{name}.score"
            src.write_text(body["text"], encoding="utf-8")
            out = Path(tmp) / "out.wav"
            proc = await asyncio.create_subprocess_exec(sys.executable, "-m", "fs7.studio.music", str(src),
                                                        str(img.with_suffix(".cue")), str(out),
                                                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            log, _ = await asyncio.wait_for(proc.communicate(), timeout=180)
            if proc.returncode or not out.exists():
                raise web.HTTPInternalServerError(text=log.decode(errors="replace")[-800:])
            return web.Response(body=out.read_bytes(), content_type="audio/wav")

    async def save(request):
        s = S(request)
        if not s.editable:
            raise web.HTTPForbidden(text="read-only: start a task (fs7 task start) and run the studio in its worktree")
        name = request.match_info["name"]
        if not SAFE_NAME.match(name):
            raise web.HTTPBadRequest(text="cue names are lower-case letters, digits and dashes")
        body = await request.json()
        sc = _parse(body["text"], name)
        st.compile(ff7(request, sc), 100, st.default_slots(), st.load_voices(mod(request)))   # it must build too
        path = mod(request) / "music" / f"{name}.score"
        path.write_text(body["text"].rstrip() + "\n", encoding="utf-8")
        return web.json_response(dict(saved=str(path)))

    async def ref_file(request):
        rel = request.match_info["path"]
        if ".." in rel or rel.startswith("/") or Path(rel).suffix not in REF_KINDS:
            raise web.HTTPBadRequest()
        path = ref_root() / rel
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def clip_file(request):
        name = request.match_info["name"]
        if name not in clips():
            raise web.HTTPNotFound()
        return web.FileResponse(clip_root() / name)

    r = app.router
    r.add_get("/api/music", cues)
    r.add_get("/api/music/{name}", cue)
    r.add_post("/api/music/render", render)
    r.add_post("/api/music/ingame", ingame)
    r.add_put("/api/music/{name}", save)
    r.add_get("/files/musicref/{path:.+}", ref_file)
    r.add_get("/files/musicclip/{name}", clip_file)


def _record(score_path: str, cue: str, out: str) -> None:
    from ..disc import Disc
    sc = music.parse(Path(score_path).read_text(encoding="utf-8"), Path(score_path).stem, config.MOD / "music")
    need = {tr.source[0] for tr in sc.tracks if tr.source}
    if need:
        d = Disc.open(config.base_bin(1))
        try:
            sc = st.imported(sc, st.ff7_songs(d, need, config.WORK / "cache"))
        finally:
            d.close()
    raw = st.compile(sc, 100, st.default_slots(), st.load_voices(config.MOD))
    tmp = Path(out).parent
    st.record_in_game(Path(cue), {"take": raw}, tmp, log=lambda *a: None)
    (tmp / "take.wav").rename(out)


if __name__ == "__main__":
    _record(*sys.argv[1:4])

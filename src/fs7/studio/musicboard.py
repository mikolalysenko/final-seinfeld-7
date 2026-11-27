"""The review board's Music group (T103): what each stage of a cue sounds like.

Every cue in mod/music is an asset (fs7.review: music/<cue>, stages reference
-> score -> render -> in game). This module gives those stages their audio,
the way studio/thumbs.py gives the art its pictures:

* audio specs, made once and kept in the review store's thumbs/ as MP3 (keyed
  by a hash of the spec, which carries the content hash): `render` plays the
  score through fs7.sampler (the game's samples, FF7's voices; ~0.1-0.5 s),
  `ff7` plays FF7's own song through the same sampler (every channel imported
  from the disc; drum-mode notes are skipped, the first 60 s), `file` is a
  reference clip, an in-game take or a T101/audio-check WAV;
* spectrograms of any audio spec (PNG, log frequency, 40 Hz-11 kHz), piano
  rolls of a score or of FF7's song;
* in-game takes, recorded through the game's own sound driver in the emulator
  (`python -m fs7.studio.musicboard record ...`, ~7 s each, one at a time in
  the background, `Recorder`) into the store's recordings/: ours for each new
  version of a cue (render hash), FF7's original songs once (from the base
  disc; songs over the title slot's 5312 bytes can't be recorded this way).

Re-voiced FF7 songs (T106: music/revoice/<key>, mod/music/revoice.toml) get
the same treatment: `revoice` audio is FF7's song with the plan's swaps applied
exactly as the build applies them (`revoiced`: soundtrack.revoice, then the
intro parts, with the build's instrument slots) played by the sampler next to
FF7's own (`ff7`); their driver takes play those bytes on the build (kind
"revoice", recordings/revoice/<key>/), after checking that the build's
INSTR.DAT holds the plan's instruments. Bombing Mission (song 2) is over the
title slot, so it has live takes only.

The board never waits for the emulator: a missing take shows "recording…"
and the page polls /api/review/music/status.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config, review

SPEC_SR = 22050
SPEC_SIZE = (384, 128)          # spectrogram PNGs: 3:1 strips (cards stack FF7 / ours / in game)
SPEC_RANGE = (40.0, 11000.0)    # Hz, log scale
SPEC_DB = 60.0                  # dynamic range below the loudest bin
SPEC_VERSION = 1                # bump when the spectrogram changes (only these pictures are made again)
AUDIO_VERSION = 1               # bump when the sampler or the MP3 encoding changes (only rendered audio is made again)
FF7_SECONDS = 60.0              # FF7 songs are previewed for their first minute (record_in_game caps at 60 s too)
MP3_RATE = "128k"
ROLL_MAX = (1024, 640)
RECORD_VERSION = 1
NO_FF7 = {"text": "new cue: no FF7 song"}
# inferno-like, starting at the board's thumbnail background (thumbs.BACKGROUND)
_ANCHORS = np.array([(13, 11, 10), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66), (245, 125, 21),
                     (250, 193, 39), (252, 255, 164)], dtype=float)


# -- specs ----------------------------------------------------------------------------------------

def render_audio(cue: str, digest: str | None, snapshot: str | None = None) -> dict:
    return {"type": "audio", "how": "render", "v": AUDIO_VERSION, "cue": cue, "hash": digest,
            **({"snapshot": snapshot} if snapshot else {})}


def ff7_audio(song: int) -> dict:
    return {"type": "audio", "how": "ff7", "v": AUDIO_VERSION, "song": int(song), "seconds": FF7_SECONDS}


def revoice_audio(key: str, song: int, digest: str | None) -> dict:
    """FF7's song `song` re-voiced by mod/music/revoice.toml [key] (`digest`: the render stage's hash)."""
    return {"type": "audio", "how": "revoice", "v": AUDIO_VERSION, "key": key, "song": int(song), "hash": digest,
            "seconds": FF7_SECONDS}


def file_audio(root: str, path: str, stamp: str | None = None) -> dict:
    return {"type": "audio", "how": "file", "root": root, "path": path, **({"stamp": stamp} if stamp else {})}


def take_audio(t: dict) -> dict:
    """An in-game take: one of the studio's (store) or one another tool wrote (out/)."""
    if t.get("file"):
        return file_audio("store", t["file"])
    return file_audio("out", t["out"], t.get("stamp"))


def spectro(audio: dict, label: str) -> dict:
    return {"type": "spectrogram", "v": SPEC_VERSION, "audio": audio, "label": label}


def _who(t: dict) -> str:
    """Whose take this is on our side of the pair."""
    return "ours" if t.get("current") else "ours, version unknown" if t.get("unversioned") else "an older version"


def job_key(view: dict) -> str:
    """The Recorder's key for a music row's own take: "cue:<cue>" or "revoice:<key>"."""
    return f"revoice:{view['revoice']}" if view.get("revoice") else f"cue:{view['cue']}"


def _take_label(t: dict, who: str) -> str:
    """What a take is: "live" = recorded in its scene by a T101 scenario; "driver" = the sequence played
    through the game's own sound driver from the title song's slot (the studio, make audio-check)."""
    when = (t.get("time") or "")[5:16].replace("T", " ")
    if t.get("live"):
        how = f"live in {t.get('map') or 'game'} ({t.get('source')})"
    elif t.get("file"):
        how = "driver take, base disc" if t.get("build_branch") == "FF7" else \
            f"driver take, {t.get('build_branch') or '?'} build"
    else:
        how = f"driver take ({t.get('source')}, {t.get('branch')})"
    return f"{who} · {how} · {when}"


def best_takes(info: dict) -> tuple[dict | None, dict | None]:
    """(ours: a take of this version, live before driver, newest first; else the newest at all,
    FF7's: live before driver, newest first) from the in-game stage's info. A take that holds none of
    its song (review.take_usable: a lead-in stub, the wrong song) comes last."""
    def rank(t):
        return (t.get("usable", True), bool(t.get("current")), bool(t.get("live")), t.get("time", ""))
    ours = sorted(info.get("takes", []) + info.get("found", []), key=rank, reverse=True)
    ff7 = sorted(info.get("ff7", []), key=rank, reverse=True)
    return (ours or [None])[0], (ff7 or [None])[0]


def previews(row: dict, stage: dict) -> dict:
    """{"original": spec | {"text"} | None, "current": ...} for one stage of a music row (thumbs.previews)."""
    v = row["view"]["music"]
    s, cue, song = stage["stage"], v["cue"], v.get("song")
    info = stage.get("info", {})
    snap = stage["snapshot"] if stage.get("snapshot") and stage["snapshot"] != stage["hash"] else None
    digest = snap or stage["hash"]
    orig = cur = None
    if v.get("revoice") and s in ("reference", "render"):
        orig = spectro(ff7_audio(song), f"FF7 song {song} · sampler")
        if s == "reference":
            return {"original": orig, "current": {"text": "FF7's own song is the reference"}}
        kit = " (drum-kit swaps not heard here)" if v.get("kit") else ""
        cur = spectro(revoice_audio(v["revoice"], song, stage["hash"]), f"re-voiced · sampler{kit}") \
            if stage["hash"] else None
        return {"original": orig, "current": cur}
    if s == "reference":
        clips = [c for c in info.get("clips", []) if Path(c).suffix.lower() in review.AUDIO_EXT]
        if song is not None:
            orig = spectro(ff7_audio(song), f"FF7 song {song} · sampler")
        if clips:
            cur = spectro(file_audio("work", f"{review.MUSIC_REF}/{clips[0]}"), f"the show · {Path(clips[0]).name}")
        elif stage["hash"]:
            cur = {"text": "FF7's own song is the reference"}
        return {"original": orig, "current": cur}
    if s == "score":
        if song is not None:
            orig = {"type": "roll", "song": int(song), "seconds": FF7_SECONDS, "label": f"FF7 song {song}"}
        if digest:
            cur = {"type": "roll", "cue": cue, "hash": digest, **({"snapshot": snap} if snap else {}),
                   "label": "submitted" if snap else "score"}
        return {"original": orig, "current": cur}
    if s == "render":
        orig = spectro(ff7_audio(song), f"FF7 song {song} · sampler") if song is not None else NO_FF7
        if digest:
            cur = spectro(render_audio(cue, digest, snap), "submitted · sampler" if snap else "ours · sampler")
        return {"original": orig, "current": cur}
    if s == "ingame":
        ours, ff7 = best_takes(info)
        if song is not None:
            orig = spectro(take_audio(ff7), _take_label(ff7, f"FF7 song {song}")) if ff7 else \
                {"text": f"FF7 song {song}: not recorded in game yet"}
        else:
            orig = NO_FF7
        if ours:
            cur = spectro(take_audio(ours), _take_label(ours, _who(ours)))
        return {"original": orig, "current": cur}
    return {"original": None, "current": None}


# -- making audio and pictures (called from thumbs.Thumbs.render) -------------------------------------

def render(thumbs, spec: dict):
    """bytes (MP3) for an audio spec, a PIL image for a spectrogram or a roll."""
    from .thumbs import RenderError
    kind = spec["type"]
    if kind == "audio":
        how = spec["how"]
        if how == "file":
            p = thumbs._root(spec) / spec["path"]
            if not p.is_file():
                raise RenderError(f"missing {spec['root']}:{spec['path']}")
            return p.read_bytes() if p.suffix.lower() == ".mp3" else mp3(p.read_bytes())
        if how == "render":
            sc, root = _score(thumbs, spec)
            from .. import soundtrack as st
            from ..sampler import wav_bytes
            return mp3(wav_bytes(_sampler(thumbs).render(sc, st.load_voices(root))))
        if how == "revoice":
            from .. import soundtrack as st
            from ..sampler import wav_bytes
            song, slots, aliases = revoiced(thumbs.mod, spec["key"], _songs(thumbs, revoice_needs(thumbs.mod)))
            sc = ff7_score(song, spec["song"], spec.get("seconds", FF7_SECONDS))
            return mp3(wav_bytes(_revoice_sampler(thumbs, slots, aliases).render(sc, st.load_voices(thumbs.mod))))
        if how == "ff7":
            from .. import soundtrack as st
            from ..sampler import wav_bytes
            sc = ff7_score(_songs(thumbs, {spec["song"]})[spec["song"]], spec["song"], spec.get("seconds", FF7_SECONDS))
            return mp3(wav_bytes(_sampler(thumbs).render(sc, st.load_voices(thumbs.mod))))
        raise RenderError(f"unknown audio {how}")
    if kind == "spectrogram":
        path = thumbs.get(spec["audio"])
        return spectrogram(decode(path))
    if kind == "roll":
        from .. import music
        if spec.get("cue"):
            sc, _ = _score(thumbs, spec)
        else:
            sc = ff7_score(_songs(thumbs, {spec["song"]})[spec["song"]], spec["song"], spec.get("seconds", FF7_SECONDS))
        img = music.piano_roll(sc, px_per_beat=12).convert("RGB")
        img.thumbnail(ROLL_MAX, Image.LANCZOS)
        return img
    raise RenderError(f"nothing to render for {spec}")


def _sampler(thumbs):
    with thumbs._disc_lock:
        if getattr(thumbs, "_sampler", None) is None:
            from ..sampler import Sampler
            thumbs._sampler = Sampler(thumbs.disc)
        return thumbs._sampler


def _revoice_sampler(thumbs, slots: dict[str, int], aliases: list[tuple[str, int]]):
    """A sampler that also plays the build's alias instruments (a sample retuned, INSTR.DAT 93+ after the
    samples), so a swapped channel sounds instead of being skipped."""
    from .. import soundtrack as st
    from ..sampler import Sampler, Sound
    key = tuple(sorted((slots[st.alias_name(a, t)], a, t) for a, t in aliases))
    with thumbs._disc_lock:
        cache = thumbs.__dict__.setdefault("_revoice_samplers", {})
        if key not in cache:
            s = Sampler(thumbs.disc)
            by = {x.name: x for x in st.samples()}
            for slot, a, t in key:
                x = by[a]
                s.ours[slot] = Sound(x.pcm * 0.9 * x.gain, x.loop, x.adsr, st.pitch_table(x, t))
            cache[key] = s
        return cache[key]


def revoice_needs(mod: Path) -> set[int]:
    """FF7 songs a re-voiced render needs: every plan's song (the alias slots depend on all of them) and the
    songs the intro cues import."""
    from .. import music
    out = {int(p["akao"]) for p in review.revoice_plans(mod).values()}
    for p in review.revoice_plans(mod).values():
        for part in p.get("intro", []):
            path = mod / "music" / f"{part['cue']}.score"
            if path.is_file():
                sc = music.parse(path.read_text(encoding="utf-8"), part["cue"], path.parent)
                out |= {tr.source[0] for tr in sc.tracks if tr.source}
    return out


def revoice_slots(mod: Path, songs: dict) -> tuple[dict[str, int], list[tuple[str, int]]]:
    """(instrument name -> INSTR.DAT slot, the alias instruments) as soundtrack.apply builds the bank:
    the samples, then soundtrack.ALIASES and every plan's aliases in song order, each once."""
    from .. import soundtrack as st
    plans = {int(p["akao"]): p for p in review.revoice_plans(mod).values()}
    aliases: list[tuple[str, int]] = []
    for sid, plan in sorted(plans.items()):
        aliases += st.revoice_aliases(songs[sid], plan)
    extra = list(dict.fromkeys(list(st.ALIASES) + aliases))
    names = [x.name for x in st.samples()] + [st.alias_name(a, t) for a, t in extra]
    return {n: st.FIRST_SLOT + i for i, n in enumerate(names)}, extra


def revoiced(mod: Path, key: str, songs: dict):
    """(FF7's song re-voiced by revoice.toml [key] the way soundtrack.apply does it, the slots, the aliases).
    `songs` (FF7's own, revoice_needs) is not changed: the song is copied first."""
    from .. import akao
    from .. import soundtrack as st
    plans = review.revoice_plans(mod)
    if key not in plans:
        raise st.ImportError_(f"no [{key}] in mod/music/revoice.toml")
    plan = plans[key]
    sid = int(plan["akao"])
    if sid not in songs:
        raise st.ImportError_(f"FF7 song {sid} is not on disc 1")
    slots, aliases = revoice_slots(mod, songs)
    song = akao.Song.parse(songs[sid].encode())
    st.revoice(song, plan, slots)
    intro = plan.get("intro", [])
    if intro:
        scores, voices = st.scores(mod), st.load_voices(mod)
        cues = {name: st.compile(st.imported(scores[name], songs), st.song_id(mod, name), slots, voices)
                for name in {p["cue"] for p in intro}}
        st._intro_parts(song, intro, cues)
    return song, slots, aliases


def _songs(thumbs, ids: set[int]) -> dict:
    from .. import soundtrack as st
    from .thumbs import RenderError
    with thumbs._disc_lock:
        cache = thumbs.__dict__.setdefault("_ff7_songs", {})
        missing = set(ids) - set(cache)
        if missing:
            cache.update(st.ff7_songs(thumbs.disc, missing, config.WORK / "cache"))
        lost = set(ids) - set(cache)
    if lost:
        raise RenderError(f"FF7 song {', '.join(map(str, sorted(lost)))} is not on disc 1")
    return cache


def _score(thumbs, spec: dict):
    """(the cue's score with its import tracks filled from the disc, the mod folder it came from)."""
    from .. import music
    from .. import soundtrack as st
    from .thumbs import RenderError
    root = thumbs._root({"root": "snapshot" if spec.get("snapshot") else "mod", "snapshot": spec.get("snapshot")})
    path = root / "music" / f"{spec['cue']}.score"
    if not path.is_file():
        raise RenderError(f"missing music/{spec['cue']}.score")
    try:
        sc = music.parse(path.read_text(encoding="utf-8"), spec["cue"], path.parent)
        need = {tr.source[0] for tr in sc.tracks if tr.source}
        if need:
            sc = st.imported(sc, _songs(thumbs, need))
    except (music.ScoreError, st.ImportError_) as e:
        raise RenderError(str(e)) from None
    return sc, root


def ff7_score(song, sid: int, seconds: float = FF7_SECONDS):
    """FF7's song as a score of import tracks, one per channel (the sampler's view of it): its first
    tempo, its first `seconds`; channels on an instrument without a known reference octave are left
    out, drum-mode notes too (soundtrack.imported)."""
    from .. import akao, music
    from .. import soundtrack as st
    bpm = akao.bpm(song.tempo() or 0) or 120.0
    ticks = max((song.timeline(ch).ticks for ch in range(len(song.channels))), default=0)
    beats = max(4.0, min(ticks / akao.PPQN, seconds * bpm / 60))
    bars = max(1, math.ceil(beats / 4))
    good = []
    for ch in range(len(song.channels)):
        tr = music.Track(f"ch{ch}", "import", source=(sid, (ch,)))
        try:
            st.imported(music.Score(f"ff7-{sid}", "", "", [(0, bpm)], [4] * bars, None, [tr]), {sid: song})
        except st.ImportError_:
            continue
        good.append(tr)
    return music.Score(f"ff7-{sid}", f"FF7 song {sid}", "FF7's original (sampler)", [(0, bpm)], [4] * bars, None, good)


def mp3(wav: bytes) -> bytes:
    from .thumbs import RenderError
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", "-", "-codec:a", "libmp3lame", "-b:a", MP3_RATE,
                        "-f", "mp3", "-"], input=wav, capture_output=True, timeout=120)
    if r.returncode or not r.stdout:
        raise RenderError(f"ffmpeg mp3: {r.stderr.decode(errors='replace')[-200:]}")
    return r.stdout


def decode(path: Path, sr: int = SPEC_SR) -> np.ndarray:
    """Any audio file -> mono float32 at `sr`."""
    from .thumbs import RenderError
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True, timeout=120)
    if r.returncode:
        raise RenderError(f"ffmpeg decode {path.name}: {r.stderr.decode(errors='replace')[-200:]}")
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float64)


def spectrogram(x: np.ndarray, sr: int = SPEC_SR, size: tuple[int, int] = SPEC_SIZE) -> Image.Image:
    """A log-frequency spectrogram strip (time left to right, low notes at the bottom). Silence fails:
    a cue that renders nothing is broken."""
    from .thumbs import RenderError
    w, h = size
    if not len(x) or float(np.sqrt(np.mean(x ** 2))) < 10 ** (-60 / 20):
        raise RenderError("silent audio")
    nfft = 2048
    if len(x) < nfft + w:
        x = np.pad(x, (0, nfft + w - len(x)))
    hop = (len(x) - nfft) / (w - 1)
    starts = (np.arange(w) * hop).astype(int)
    frames = x[starts[:, None] + np.arange(nfft)[None, :]] * np.hanning(nfft)
    mag = np.abs(np.fft.rfft(frames, axis=1))                    # (w, nfft/2+1)
    df = sr / nfft
    edges = np.geomspace(SPEC_RANGE[0], min(SPEC_RANGE[1], sr / 2 - df), h + 1)
    rows = np.empty((h, w))
    for i in range(h):
        lo = int(edges[i] / df)
        hi = max(lo + 1, int(math.ceil(edges[i + 1] / df)))
        rows[i] = mag[:, lo:hi].max(axis=1)
    db = 20 * np.log10(rows + 1e-12)
    db -= db.max()
    v = np.clip(1 + db / SPEC_DB, 0, 1)[::-1]                    # low frequencies at the bottom
    pos = v * (len(_ANCHORS) - 1)
    i0 = np.minimum(pos.astype(int), len(_ANCHORS) - 2)
    t = (pos - i0)[..., None]
    rgb = _ANCHORS[i0] * (1 - t) + _ANCHORS[i0 + 1] * t
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


# -- in-game takes -------------------------------------------------------------------------------------

def build_image(branch: str | None = None) -> tuple[Path | None, str]:
    """(the .cue of the build to record with, the branch it belongs to): this checkout's build, else main's."""
    from ..tasks import channel
    names = [branch or channel()] + ["main"]
    for name in dict.fromkeys(names):
        cue = config.OUT / name / "final-seinfeld-7-disc1.cue"
        if cue.is_file() and cue.with_suffix(".bin").is_file():
            return cue, name
    return None, ""


def base_image() -> Path | None:
    cue = config.base_bin(1).with_suffix(".cue")
    return cue if cue.is_file() else None


class Recorder:
    """In-game takes in the background: one emulator at a time (each in its own process; the core
    starts once per process), results in the review store's recordings/ with a JSON sidecar."""

    def __init__(self, store: review.Store, mod: Path, branch: str, runner=None):
        self.store = store
        self.mod = mod
        self.branch = branch
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.cv = threading.Condition()
        self.runner = runner or self._subprocess
        self._thread: threading.Thread | None = None

    # -- queue ---------------------------------------------------------------------------------
    def want(self, key: str, job: dict, force: bool = False) -> dict:
        """Queue a take unless one for the same version is queued, running, done or failed (force: again)."""
        with self.cv:
            have = self.jobs.get(key)
            if have and (have["state"] in ("queued", "running") or have.get("hash") == job.get("hash") and not force):
                return have
            self.jobs[key] = {**job, "key": key, "state": "queued", "queued": time.time()}
            self.order.append(key)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True, name="fs7-music-takes")
                self._thread.start()
            self.cv.notify()
            return self.jobs[key]

    def status(self) -> dict[str, dict]:
        with self.cv:
            return {k: {x: v for x, v in j.items() if x != "score"} for k, j in self.jobs.items()}

    def active(self) -> int:
        with self.cv:
            return sum(j["state"] in ("queued", "running") for j in self.jobs.values())

    def _loop(self) -> None:
        while True:
            with self.cv:
                while not self.order:
                    if not self.cv.wait(timeout=300):
                        self._thread = None
                        return
                key = self.order.pop(0)
                job = self.jobs[key]
                job["state"], job["started"] = "running", time.time()
            try:
                meta = self._take(job)
                with self.cv:
                    job.update(state="done", took=round(time.time() - job["started"], 1), take=meta)
            except Exception as e:            # noqa: BLE001 - shown on the board
                with self.cv:
                    job.update(state="failed", error=str(e)[-400:], took=round(time.time() - job["started"], 1))

    # -- one take ------------------------------------------------------------------------------
    def _take(self, job: dict) -> dict:
        if job.get("cue") or job.get("revoice"):
            image, built = build_image(self.branch)
            if image is None:
                raise RuntimeError("no build to record with: make build1 (this checkout or main)")
            if job.get("revoice"):
                what, kind = job["revoice"], "revoice"
            else:
                what, kind = str(self.mod / "music" / f"{job['cue']}.score"), "cue"
        else:
            image, built = base_image(), "FF7"
            if image is None:
                raise RuntimeError(f"no {config.base_bin(1).with_suffix('.cue')} (make discs)")
            what, kind = str(job["song"]), "ff7"
        with tempfile.TemporaryDirectory(prefix="fs7-take-") as tmp:
            wav = Path(tmp) / "take.wav"
            self.runner(kind, what, image, wav, self.mod)
            data = wav.read_bytes()
            with wave.open(str(wav)) as w:
                seconds = round(w.getnframes() / w.getframerate(), 1)
        now = _dt.datetime.now().astimezone()
        stamp = now.strftime("%Y%m%dT%H%M%S")
        folder = {"ff7": "ff7", "revoice": f"revoice/{job.get('revoice')}"}.get(kind) or job["cue"]
        name = f"{job.get('hash') or 'ff7-' + str(job['song'])}-{stamp}"
        dest = self.store.root / review.RECORDINGS / folder
        dest.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = dest / f".{name}.mp3.tmp"
        tmp_mp3.write_bytes(mp3(data))
        tmp_mp3.replace(dest / f"{name}.mp3")
        bin_ = image.with_suffix(".bin")
        meta = {"version": RECORD_VERSION, "cue": job.get("cue"), "song": job.get("song"), "hash": job.get("hash"),
                **({"revoice": job["revoice"]} if job.get("revoice") else {}),
                "score_sha1": job.get("score_sha1"), "file": f"{review.RECORDINGS}/{folder}/{name}.mp3",
                "time": now.isoformat(timespec="seconds"), "seconds": seconds, "who": "studio",
                "branch": self.branch, "build": os.path.relpath(image, config.ROOT), "build_branch": built,
                "build_time": _dt.datetime.fromtimestamp(bin_.stat().st_mtime).isoformat(timespec="seconds")
                if bin_.exists() else None}
        side = dest / f"{name}.json"
        side.with_name(f".{name}.json.tmp").write_text(json.dumps(meta, indent=1))
        side.with_name(f".{name}.json.tmp").replace(side)
        return meta

    @staticmethod
    def _subprocess(kind: str, what: str, image: Path, wav: Path, mod: Path) -> None:
        def nice():
            try:
                os.nice(10)
            except OSError:
                pass
        r = subprocess.run([sys.executable, "-m", "fs7.studio.musicboard", "record", kind, what, str(image), str(wav),
                            str(mod)], capture_output=True, text=True, timeout=240, preexec_fn=nice)
        if r.returncode or not wav.is_file():
            tail = (r.stderr or r.stdout or "").strip().splitlines()
            raise RuntimeError(tail[-1] if tail else f"recorder exited {r.returncode}")


def want_takes(rec: Recorder, rows: list[dict]) -> None:
    """Queue what the music rows miss: a take of each cue's current version, FF7's song once."""
    if build_image(rec.branch)[0] is None and base_image() is None:
        return
    for r in rows:
        if r.get("pipe") not in review.MUSIC_PIPES:
            continue
        st = next(x for x in r["stages"] if x["stage"] == "ingame")
        render = next(x for x in r["stages"] if x["stage"] == "render")
        info, v = st["info"], r["view"]["music"]
        if render["hash"] and st["hash"] is None:          # the in-game stage has content only with a current take
            rec.want(job_key(v), take_job(rec.mod, v, render["hash"]))
        song = info.get("song")
        if song is not None and not info.get("ff7"):
            rec.want(f"ff7:{song}", {"song": int(song), "hash": f"ff7-{song}"})


def take_job(mod: Path, view: dict, digest: str) -> dict:
    """The Recorder job for a music row's own take of version `digest` (its render hash)."""
    if view.get("revoice"):
        return {"revoice": view["revoice"], "song": int(view["song"]), "hash": digest}
    return {"cue": view["cue"], "hash": digest, "score_sha1": review.score_sha1(mod, view["cue"])}


TOO_BIG = "too big for the title slot"     # _record's message: a song the driver recorder can't play


def recording_state(rec: Recorder | None, r: dict) -> dict | None:
    """The background take of this row's cue, if one is queued, running or failed for its version
    ("skipped": the song is over the title slot, so it can only be heard live)."""
    if rec is None or r.get("pipe") not in review.MUSIC_PIPES:
        return None
    v = r["view"]["music"]
    render = next(x for x in r["stages"] if x["stage"] == "render")
    jobs = rec.status()
    song = v.get("song")
    f = jobs.get(f"ff7:{song}") if song is not None else None
    ff7 = {"ff7_error": f["error"]} if f and f["state"] == "failed" else {}
    j = jobs.get(job_key(v))
    if not j or j.get("hash") != render["hash"] or j["state"] == "done":
        return ff7 or None
    state = "skipped" if j["state"] == "failed" and TOO_BIG in j.get("error", "") else j["state"]
    return {"state": state, "error": j.get("error", ""), **ff7}


# -- the detail sheet ----------------------------------------------------------------------------------

def stage_media(board, row: dict, st: dict) -> list[dict]:
    """Every clip, take and file of a music stage: [{img, audio, label} | {href, download, label} | {text}]."""
    info, s, out = st["info"], st["stage"], []
    v = row["view"]["music"]
    if s == "reference":
        for c in info.get("clips", []):
            if Path(c).suffix.lower() in review.AUDIO_EXT:
                out.append({**board.picture(spectro(file_audio("work", f"{review.MUSIC_REF}/{c}"), f"the show · {c}")),
                            "label": f"the show · {c}"})
            else:
                out.append({"href": f"/files/musicref/{c}", "download": True, "label": f"{c} (transcription)"})
        for x in info.get("listed", []):
            out.append({"href": f"/files/musicref/{x}", "download": True, "label": x})
        for sid in info.get("ff7", []):
            out.append({**board.picture(spectro(ff7_audio(sid), "")), "label": f"FF7 song {sid} · sampler"})
        for m in info.get("missing", []):
            out.append({"text": f"missing: $FS7_WORK/{review.MUSIC_REF}/{m} (fs7 music fetch)"})
    elif s == "score":
        if info.get("text"):
            out.append({"score": info["text"], "label": f"mod/{info.get('file')}"})
    elif s == "ingame":
        for t in info.get("takes", []) + info.get("found", []):
            label = _take_label(t, _who(t))
            out.append({**board.picture(spectro(take_audio(t), label)), "label": label,
                        **({"note": f"build {t.get('build')} ({(t.get('build_time') or '')[:16]})"} if t.get("build")
                           else {})})
        for t in sorted(info.get("ff7", []), key=lambda t: (bool(t.get("live")), t.get("time", "")),
                        reverse=True)[1:]:       # the best is the FF7 side of the pair above
            label = _take_label(t, f"FF7 song {t.get('song')}")
            out.append({**board.picture(spectro(take_audio(t), label)), "label": label})
    elif s == "render" and v.get("revoice"):
        for sw in v.get("swaps", []):
            out.append({"text": f"channel {sw['channel']}: FF7 instrument {sw['from']} -> {sw['to']}"
                        + (f" ({sw['semitones']:+d} semitones)" if sw.get("semitones") else "")})
        for k in v.get("kit", []):
            out.append({"text": f"drum-kit entry {k['entry']} -> {k['to']} (in game only: the sampler skips drum mode)"})
        for c in v.get("intro", []):
            out.append({"text": f"intro part: the {c} cue in the song's opening rests"})
    if s in ("render", "ingame") and v.get("imports"):
        out.append({"text": f"imports FF7 song {', '.join(map(str, v['imports']))} from the player's disc"})
    return out


# -- routes ------------------------------------------------------------------------------------------

def add_routes(app, B) -> None:
    from aiohttp import web

    from . import thumbs as T

    async def audio(request):
        b = B(request)
        key = request.match_info["key"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", key):
            raise web.HTTPBadRequest(text="bad key")
        spec = b.specs.get(key)
        if spec is None:
            await asyncio_run(request, b, b.rows)
            spec = b.specs.get(key)
        if spec is None or spec.get("type") != "audio":
            raise web.HTTPNotFound(text="unknown audio; reload the board")
        try:
            path = await asyncio_run(request, b, b.thumbs.get, spec)
        except T.RenderError as e:
            raise web.HTTPInternalServerError(text=str(e))
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400", "Content-Type": "audio/mpeg"})

    async def record(request):
        b = B(request)
        body = await request.json()
        cue, song, rv = body.get("cue"), body.get("song"), body.get("revoice")
        rows = [r for r in b.rows() if r.get("pipe") in review.MUSIC_PIPES]
        rec = b.recorder
        out = {}
        if cue or rv:
            r = next((x for x in rows if (x["view"]["music"].get("revoice") == rv if rv else
                                          x["view"]["music"]["cue"] == cue)), None)
            if r is None:
                raise web.HTTPNotFound(text=f"no {'re-voiced song' if rv else 'cue'} {rv or cue}")
            render = next(x for x in r["stages"] if x["stage"] == "render")
            v = r["view"]["music"]
            out["cue"] = rec.want(job_key(v), take_job(b.studio.mod, v, render["hash"]), force=True)
        if song is not None:
            out["ff7"] = rec.want(f"ff7:{int(song)}", {"song": int(song), "hash": f"ff7-{int(song)}"}, force=True)
        return web.json_response({k: {x: y for x, y in v.items() if x != "take"} for k, v in out.items()})

    async def status(request):
        rec = B(request).recorder
        return web.json_response({"active": rec.active(), "jobs": rec.status()})

    r = app.router
    r.add_get("/api/review/audio/{key}.mp3", audio)
    r.add_post("/api/review/music/record", record)
    r.add_get("/api/review/music/status", status)


async def asyncio_run(request, b, fn, *args):
    import asyncio
    return await asyncio.get_running_loop().run_in_executor(b.pool, fn, *args)


# -- python -m fs7.studio.musicboard record cue|ff7 SCORE|SONG IMAGE.cue OUT.wav [MOD] ---------------------

def _record(kind: str, what: str, image: str, out: str, mod: str | None = None) -> None:
    """One take through the game's sound driver (a build for our cues, the base disc for FF7's songs)."""
    from .. import music
    from .. import soundtrack as st
    from ..disc import Disc
    mod_dir = Path(mod) if mod else config.MOD
    d = Disc.open(config.base_bin(1))
    try:
        if kind == "ff7":
            sid = int(what)
            raw = st.ff7_songs(d, {sid}, config.WORK / "cache")[sid].encode()
        elif kind == "revoice":
            song, slots, aliases = revoiced(mod_dir, what, st.ff7_songs(d, revoice_needs(mod_dir), config.WORK / "cache"))
            raw = song.encode()
            if len(raw) > st.TITLE_ROOM:
                sys.exit(f"{len(raw)} bytes: {TOO_BIG} the recorder plays from ({st.TITLE_ROOM} bytes); "
                         "hear it live (T101 scenario)")
            check_build_bank(Path(image), slots, aliases, song)
        else:
            path = Path(what)
            sc = music.parse(path.read_text(encoding="utf-8"), path.stem, path.parent)
            need = {tr.source[0] for tr in sc.tracks if tr.source}
            if need:
                sc = st.imported(sc, st.ff7_songs(d, need, config.WORK / "cache"))
            raw = st.compile(sc, 100, st.default_slots(), st.load_voices(mod_dir))
    finally:
        d.close()
    if len(raw) > st.TITLE_ROOM:
        sys.exit(f"{len(raw)} bytes: {TOO_BIG} the recorder plays from ({st.TITLE_ROOM} bytes)")
    tmp = Path(out).parent
    st.record_in_game(Path(image), {"take": raw}, tmp, log=lambda *a: None)
    if Path(out).name != "take.wav":
        (tmp / "take.wav").rename(out)


def check_build_bank(image: Path, slots: dict[str, int], aliases: list[tuple[str, int]], song) -> None:
    """The build must hold the instruments the re-voiced song plays: an empty INSTR.DAT slot stops the driver
    (docs/FORMATS.md "Instrument bank and the sound driver"), a different alias plays the wrong pitch."""
    from .. import soundtrack as st
    from .. import spu
    from ..disc import Disc
    used = {e.instrument for ch in range(len(song.channels)) for e in song.timeline(ch).events
            if e.kind == "note" and e.instrument is not None and e.instrument >= st.FIRST_SLOT}
    used |= {blk.data[5 * k] for blk in song.blocks if blk.kind == "drums" for k in range(len(blk.data) // 5)
             if blk.data[5 * k] >= st.FIRST_SLOT}
    by = {x.name: x for x in st.samples()}
    want = {slots[x.name]: st.pitch_table(x) for x in st.samples()}
    want.update({slots[st.alias_name(a, t)]: st.pitch_table(by[a], t) for a, t in aliases})
    d = Disc.open(image.with_suffix(".bin"))
    try:
        dat = spu.instruments(d.read("SOUND/INSTR.DAT"))
    finally:
        d.close()
    for slot in sorted(used):
        ins = dat[slot] if slot < len(dat) else None
        if ins is None or list(ins.pitch) != list(want.get(slot, [])):
            sys.exit(f"the build {image.name} has another instrument in slot {slot}: it is older than "
                     "mod/music/revoice.toml or samples.toml (make build1)")


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "record":
        _record(*sys.argv[2:7])
    else:
        sys.exit("python -m fs7.studio.musicboard record cue|ff7 SCORE|SONG IMAGE.cue OUT.wav [MOD]")

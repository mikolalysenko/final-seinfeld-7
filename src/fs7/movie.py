"""FF7's movies (FMVs): demux, extract for previews, rebuild with new pictures
and sound.

Two kinds of file hold movies:

* `MOVIE/*.MOV`: video sectors (Form 1, submode 0x48) interleaved with XA
  audio sectors (Form 2, 37.8 kHz stereo, one in eight), streamed at 2x speed
  = 15 frames per second, often followed by zero padding sectors.
* `MOVIE/*.STR`: the same video sectors without audio (field loops such as
  smoke, elevators and Junon's cannon).

Each video sector's 2048 bytes are a 32-byte STR header (magic 0x80010160,
chunk, chunks in this frame, frame number, bytes used by the frame, width,
height, ...) and 2016 bytes of frame payload. FF7's payload starts with 40
bytes of camera data (zero, apart from a flag in the last two bytes, unless
the field draws 3D models over that frame), then a v1 MDEC frame
(`fs7.mdec`). The original encoder pads some blocks with zero-level escape
codes; they decode to nothing, so re-encoded frames leave them out.

The game gives each frame a fixed number of sectors and reads files through
its own tables, so a rebuilt movie keeps every sector where it was: new
frames are encoded at whatever quantisation fits the frame's sectors, the
camera bytes are kept, and new sound is encoded into the same audio sectors.
That keeps the frame count, timing and file size identical, so field scripts
that wait for a frame or read the camera stay in sync.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Iterator

import numpy as np

from . import mdec, xa
from .cdrom import RAW_SECTOR, finish_sector

if TYPE_CHECKING:
    from .subtitles import Subtitles

VIDEO_MAGIC = b"\x60\x01\x01\x80"
HEADER = 32
CHUNK = 2016
CAMERA = 40
FPS = 15
SUBMODE_AUDIO = 0x04
SUBMODE_FORM2 = 0x20
DATA = 24                     # user data offset in a raw sector


class MovieError(ValueError):
    pass


@dataclass
class Frame:
    index: int                 # position in the file (0-based)
    number: int                # frame number in the headers
    sectors: list[int]         # file-relative sector of each chunk
    size: int                  # bytes in use: camera + MDEC frame
    width: int
    height: int

    @property
    def capacity(self) -> int:
        return len(self.sectors) * CHUNK


@dataclass
class Movie:
    name: str                  # e.g. "OPENINGE.MOV"
    raw: bytes                 # the file's raw 2352-byte sectors
    frames: list[Frame] = field(default_factory=list)
    audio: list[int] = field(default_factory=list)     # audio sector indices
    coding: int | None = None
    padding: int = 0           # sectors that are neither video nor audio

    @classmethod
    def from_disc(cls, disc, path: str) -> "Movie":
        e = disc.iso.find(path)
        return cls.parse(path.rsplit("/", 1)[-1], disc.image.raw(e.lba, e.sectors))

    @classmethod
    def parse(cls, name: str, raw: bytes) -> "Movie":
        m = cls(name, raw)
        current: Frame | None = None
        for i in range(len(raw) // RAW_SECTOR):
            s = raw[i * RAW_SECTOR:(i + 1) * RAW_SECTOR]
            submode = s[18]
            if submode & SUBMODE_FORM2 and submode & SUBMODE_AUDIO:
                if m.coding is None:
                    m.coding = s[19]
                m.audio.append(i)
                continue
            if submode & SUBMODE_FORM2 or s[DATA:DATA + 4] != VIDEO_MAGIC:
                m.padding += 1
                continue
            chunk, nchunks, number, size, w, h = struct.unpack_from("<HHIIHH", s, DATA + 4)
            if chunk == 0:
                current = Frame(len(m.frames), number, [], size, w, h)
                m.frames.append(current)
            if current is None or chunk != len(current.sectors) or number != current.number:
                raise MovieError(f"{name}: sector {i} is chunk {chunk} of frame {number}, out of order")
            current.sectors.append(i)
        for f in m.frames:
            if len(f.sectors) * CHUNK < f.size:
                raise MovieError(f"{name}: frame {f.number} is missing chunks")
        if not m.frames:
            raise MovieError(f"{name}: no video sectors")
        return m

    # ---- reading ------------------------------------------------------------

    @property
    def width(self) -> int:
        return self.frames[0].width

    @property
    def height(self) -> int:
        return self.frames[0].height

    @property
    def seconds(self) -> float:
        return len(self.frames) / FPS

    def payload(self, f: Frame) -> bytes:
        return b"".join(self.raw[i * RAW_SECTOR + DATA + HEADER:i * RAW_SECTOR + DATA + HEADER + CHUNK]
                        for i in f.sectors)

    def camera(self, f: Frame) -> bytes:
        return self.payload(f)[:CAMERA]

    def frame_data(self, f: Frame) -> bytes:
        return self.payload(f)[CAMERA:f.size]

    def decode(self, f: Frame) -> np.ndarray:
        return mdec.decode(self.frame_data(f), f.width, f.height)

    def pictures(self) -> Iterator[np.ndarray]:
        for f in self.frames:
            yield self.decode(f)

    def pcm(self) -> np.ndarray | None:
        """All audio as int16 (samples, channels), or None for a silent movie."""
        if self.coding is None:
            return None
        dec = xa.Decoder(self.coding)
        return np.concatenate([dec.sector(self.raw[i * RAW_SECTOR + DATA:i * RAW_SECTOR + DATA + 2304])
                               for i in self.audio])

    def camera_ranges(self) -> list[list[int]]:
        """[first, last] frame ranges that carry camera data. The block is a
        rotation matrix, position and projection the field uses to draw 3D
        models over the movie; its last two bytes are a flag (1 on most
        frames without a camera), so only bytes 0-37 count."""
        ranges: list[list[int]] = []
        for f in self.frames:
            if any(self.camera(f)[:CAMERA - 2]):
                if ranges and ranges[-1][1] == f.index - 1:
                    ranges[-1][1] = f.index
                else:
                    ranges.append([f.index, f.index])
        return ranges

    def has_camera(self) -> bool:
        return bool(self.camera_ranges())

    def digest(self) -> str:
        """Hash of the sector contents without the sync/address bytes, so the
        same movie on two discs at different LBAs hashes the same."""
        h = hashlib.sha1()
        for i in range(len(self.raw) // RAW_SECTOR):
            h.update(self.raw[i * RAW_SECTOR + 16:i * RAW_SECTOR + 2352])
        return h.hexdigest()

    def info(self) -> dict:
        qscales = [mdec.header(self.frame_data(f))[2] for f in self.frames]
        out = {
            "name": self.name,
            "kind": "movie with sound" if self.coding is not None else "silent loop",
            "frames": len(self.frames),
            "fps": FPS,
            "seconds": round(self.seconds, 2),
            "width": self.width,
            "height": self.height,
            "sectors": len(self.raw) // RAW_SECTOR,
            "video_sectors": sum(len(f.sectors) for f in self.frames),
            "audio_sectors": len(self.audio),
            "padding_sectors": self.padding,
            "camera": self.has_camera(),
            "camera_ranges": self.camera_ranges(),
            "frame_budget_bytes": [min(f.capacity for f in self.frames) - CAMERA,
                                   max(f.capacity for f in self.frames) - CAMERA],
            "qscale": [min(qscales), max(qscales)],
        }
        if self.coding is not None:
            out["audio"] = {"rate": xa.rate(self.coding), "channels": xa.channels(self.coding),
                            "samples": len(self.audio) * xa.samples_per_sector(self.coding)}
        return out

    # ---- rebuilding ---------------------------------------------------------

    def rebuild(self, pictures: Iterable[np.ndarray] | None = None, pcm: np.ndarray | None = None,
                progress: Callable[[int, int], None] | None = None) -> tuple[bytes, dict]:
        """New raw sectors for this file, same length and layout.

        `pictures`: one RGB array per frame (exactly `len(self.frames)`, at the
        movie's size; None for a frame keeps its original bits), or None to
        keep the video. `pcm`: int16 (samples, channels) at the movie's rate,
        padded or cut to fit, or None to keep the sound. Returns (raw, stats).
        """
        out = bytearray(self.raw)
        stats: dict = {"frames": 0, "kept": 0, "qscale": [], "fill": []}
        if pictures is not None:
            count = 0
            for f, rgb in zip(self.frames, pictures):
                if rgb is None:
                    count += 1
                    stats["kept"] += 1
                    continue
                if rgb.shape[:2] != (f.height, f.width):
                    raise MovieError(f"frame {f.index} is {rgb.shape[1]}x{rgb.shape[0]}, "
                                     f"movie is {f.width}x{f.height}")
                budget = f.capacity - CAMERA
                data, q = mdec.encode_to_fit(rgb, budget)
                payload = self.camera(f) + data
                payload += bytes(f.capacity - len(payload))
                for c, i in enumerate(f.sectors):
                    s = i * RAW_SECTOR
                    out[s + DATA + 12:s + DATA + 16] = struct.pack("<I", CAMERA + len(data))
                    out[s + DATA + HEADER:s + DATA + HEADER + CHUNK] = payload[c * CHUNK:(c + 1) * CHUNK]
                    sector = bytearray(out[s:s + RAW_SECTOR])
                    finish_sector(sector)
                    out[s:s + RAW_SECTOR] = sector
                stats["qscale"].append(q)
                stats["fill"].append(len(data) / budget)
                count += 1
                if progress:
                    progress(count, len(self.frames))
            if count != len(self.frames):
                raise MovieError(f"{self.name}: got {count} pictures for {len(self.frames)} frames")
            stats["frames"] = count
        if pcm is not None:
            if self.coding is None:
                raise MovieError(f"{self.name} has no audio sectors to carry sound")
            per = xa.samples_per_sector(self.coding)
            nch = xa.channels(self.coding)
            pcm = fit_pcm(pcm, len(self.audio) * per, nch)
            enc = xa.Encoder(self.coding)
            for k, i in enumerate(self.audio):
                s = i * RAW_SECTOR
                out[s + DATA:s + DATA + 2304] = enc.sector(pcm[k * per:(k + 1) * per])
                sector = bytearray(out[s:s + RAW_SECTOR])
                finish_sector(sector)
                out[s:s + RAW_SECTOR] = sector
            stats["audio_sectors"] = len(self.audio)
        return bytes(out), stats


def fit_pcm(pcm: np.ndarray, samples: int, channels: int) -> np.ndarray:
    pcm = np.asarray(pcm, dtype=np.int16)
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    if pcm.shape[1] != channels:
        pcm = np.repeat(pcm.mean(axis=1, keepdims=True), channels, axis=1).astype(np.int16)
    if len(pcm) < samples:
        pcm = np.concatenate([pcm, np.zeros((samples - len(pcm), channels), np.int16)])
    return np.ascontiguousarray(pcm[:samples])


# ---- the catalogue ----------------------------------------------------------

def movie_paths(disc) -> list[str]:
    """MOVIE/*.MOV and *.STR files that hold video, in name order. A movie may
    start with an audio sector (HWINDJET), so the first 8 sectors are checked."""
    out = []
    for e in disc.iso.entries():
        if e.path.startswith("MOVIE/") and e.path.endswith((".MOV", ".STR")):
            head = disc.image.raw(e.lba, min(8, e.sectors))
            if any(head[i * RAW_SECTOR + DATA:i * RAW_SECTOR + DATA + 4] == VIDEO_MAGIC
                   for i in range(len(head) // RAW_SECTOR)):
                out.append(e.path)
    return sorted(out)


# ---- ffmpeg glue ------------------------------------------------------------

def ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def read_video(path: Path, width: int, height: int, frames: int, retime_to: float | None = None,
               ) -> Iterator[np.ndarray]:
    """Decode any video ffmpeg reads into exactly `frames` RGB pictures at
    15 fps, scaled to cover width × height and centre-cropped. With
    `retime_to` (seconds), the source is first stretched to that length;
    otherwise a short source repeats its last frame and a long one is cut."""
    vf = []
    if retime_to:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
        vf.append(f"setpts=PTS*{retime_to / float(probe.stdout.strip()):.6f}")
    vf += [f"fps={FPS}", f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos",
           f"crop={width}:{height}", "tpad=stop_mode=clone:stop=-1"]
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", ",".join(vf), "-frames:v", str(frames),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height * 3
    try:
        for _ in range(frames):
            buf = proc.stdout.read(size)
            if len(buf) < size:
                raise MovieError(f"{path}: ffmpeg gave fewer than {frames} frames")
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def read_audio(path: Path, rate: int, channels: int) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", str(channels), "-ar", str(rate),
           "-f", "s16le", "-"]
    data = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(data, np.int16).reshape(-1, channels)


def write_wav(path: Path, pcm: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.ascontiguousarray(pcm, dtype="<i2").tobytes())


def write_mp4(path: Path, pictures: Iterable[np.ndarray], width: int, height: int,
              wav: Path | None = None, crf: int = 16) -> None:
    """Browser-playable H.264 (+ AAC) preview."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-"]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "160k"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-shortest" if wav else "-an", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for rgb in pictures:
            proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise MovieError(f"ffmpeg failed writing {path}")


# ---- shots ------------------------------------------------------------------

def thumb(rgb: np.ndarray, w: int = 40, h: int = 28) -> np.ndarray:
    """A small grey image for cut detection."""
    grey = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    ys = rgb.shape[0] // h
    xs = rgb.shape[1] // w
    return grey[:ys * h, :xs * w].reshape(h, ys, w, xs).mean(axis=(1, 3))


def find_shots(thumbs: list[np.ndarray], min_len: int = 4) -> list[int]:
    """First frame of each shot: frames whose change from the previous one
    stands out (mean absolute difference well above the local median)."""
    if not thumbs:
        return []
    diffs = np.array([0.0] + [float(np.abs(a - b).mean()) for a, b in zip(thumbs, thumbs[1:])])
    starts = [0]
    for i in range(1, len(diffs)):
        window = diffs[max(1, i - 15):i + 16]
        local = float(np.median(window)) if len(window) else 0.0
        if diffs[i] > max(18.0, 4.0 * local) and i - starts[-1] >= min_len:
            starts.append(i)
    return starts


def shot_list(starts: list[int], frames: int) -> list[dict]:
    ends = starts[1:] + [frames]
    return [{"shot": n + 1, "first": a, "last": b - 1, "frames": b - a, "seconds": round((b - a) / FPS, 2)}
            for n, (a, b) in enumerate(zip(starts, ends))]


def contact_sheet(images: list[tuple[int, np.ndarray]], columns: int = 6, scale: float = 0.5):
    from PIL import Image, ImageDraw
    if not images:
        return None
    h, w = images[0][1].shape[:2]
    tw, th = int(w * scale), int(h * scale)
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (tw + 4) + 4, rows * (th + 18) + 4), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for n, (frame, rgb) in enumerate(images):
        x = 4 + (n % columns) * (tw + 4)
        y = 4 + (n // columns) * (th + 18)
        sheet.paste(Image.fromarray(rgb).resize((tw, th)), (x, y))
        draw.text((x + 2, y + th + 2), f"shot {n + 1}  frame {frame}", fill=(220, 220, 220))
    return sheet


def clean_appledouble(root: Path) -> None:
    """Remove the ._* files macOS leaves next to files it writes on the NAS."""
    for junk in root.rglob("._*"):
        junk.unlink(missing_ok=True)


def extract(movie: Movie, outdir: Path, discs: list[int] | None = None, mp4: bool = True) -> dict:
    """Write a movie's preview, sound, camera data, shot list and stills.

    Layout of `outdir`::

        info.json         frames, timing, budgets, shots, discs
        <NAME>.mp4        H.264 + AAC preview at 15 fps
        audio.wav         the XA sound, decoded exactly (movies with sound)
        camera.bin        40 bytes per frame, when the movie carries camera data
        shots/NNNN.png    first frame of each shot (NNNN = frame index)
        sheet.jpg         contact sheet of the shot stills
    """
    from PIL import Image
    outdir.mkdir(parents=True, exist_ok=True)
    info = movie.info()
    if discs:
        info["discs"] = discs
    wav = None
    pcm = movie.pcm()
    if pcm is not None:
        wav = outdir / "audio.wav"
        write_wav(wav, pcm, xa.rate(movie.coding))
    if info["camera"]:
        (outdir / "camera.bin").write_bytes(b"".join(movie.camera(f) for f in movie.frames))
    thumbs: list[np.ndarray] = []

    def pictures():
        for f in movie.frames:
            rgb = movie.decode(f)
            thumbs.append(thumb(rgb))
            yield rgb

    if mp4:
        write_mp4(outdir / f"{Path(movie.name).stem}.mp4", pictures(), movie.width, movie.height, wav)
    else:
        for _ in pictures():
            pass
    starts = find_shots(thumbs)
    info["shots"] = shot_list(starts, len(movie.frames))
    shots_dir = outdir / "shots"
    shots_dir.mkdir(exist_ok=True)
    for old in shots_dir.glob("*.png"):
        old.unlink()
    stills = [(s, movie.decode(movie.frames[s])) for s in starts]
    for s, rgb in stills:
        Image.fromarray(rgb).save(shots_dir / f"{s:04d}.png")
    sheet = contact_sheet(stills)
    if sheet:
        sheet.save(outdir / "sheet.jpg", quality=88)
    (outdir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    clean_appledouble(outdir)
    return info


# ---- mod/movies: replacement specs -------------------------------------------

CODEC_VERSION = 1           # bump when the encoders change, to invalidate caches
SPEC_KEYS = {"video", "audio", "retime", "note", "cue", "subtitles", "wait"}   # wait: fs7.fieldmovie
CUE_KEYS = {"score", "file", "at", "gain", "duck", "fade"}


@dataclass
class Cue:
    """One `[[cue]]`: a sound mixed into the movie's soundtrack at `at`
    seconds, with the soundtrack ducked to `duck` under it (ramps of `fade`
    seconds). `source` is a mod/music score (rendered at build time) or a
    sound file."""
    source: Path
    at: float
    gain: float = 1.0
    duck: float = 0.2
    fade: float = 0.25

    @property
    def is_score(self) -> bool:
        return self.source.suffix == ".score"

    def describe(self) -> str:
        return f"{self.source.stem}@{self.at:g}s"


@dataclass
class Spec:
    """`mod/movies/<NAME>.toml`::

        video = "ONTRAIN.mp4"     # relative to this file; "work:..." = under $FS7_WORK;
                                  # "~/..." or absolute also work. Omit to keep the picture.
        audio = "keep"            # "keep" (default), "silent", "video" (the video file's
                                  # own sound) or a sound file path
        retime = false            # stretch the video to the movie's exact length
                                  # (default: 15 fps, short videos hold the last frame)
        note = "what this is"     # free text

        [[cue]]                   # any number: a sound mixed into the soundtrack
        score = "sting-scene"     # mod/music/<score>.score, rendered at build time
        # file = "riff.wav"       # ...or a sound file (same path rules as audio)
        at = 22.13                # seconds into the movie
        gain = 1.0                # cue level (default 1.0)
        duck = 0.2                # soundtrack level under the cue (default 0.2)
        fade = 0.25               # seconds to duck and to come back (default 0.25)

        [subtitles]               # burnt-in subtitles (fs7.subtitles, docs/FMV.md)
        blank = "band"            # none | band (paint the band black) | text (erase the lettering)
        band = [152, 191]         # rows the old lettering is in
        baseline = 175            # row the new capitals stand on
        [[subtitles.line]]
        frames = [605, 674]       # first and last frame
        text = "……Lifestream?"

    Cues mix into whatever the audio setting produces, so with audio = "keep"
    the movie keeps FF7's own soundtrack, decoded from the disc at build time.
    """
    name: str
    toml: Path
    video: Path | None = None
    audio: str | Path = "keep"
    retime: bool = False
    note: str = ""
    cues: list[Cue] = field(default_factory=list)
    subtitles: Subtitles | None = None

    @property
    def mod(self) -> Path:
        return self.toml.parent.parent

    def names(self) -> dict[str, str]:
        """Party names for {CLOUD}-style tokens in subtitles."""
        from .font import party_names
        return party_names(self.mod)

    def _hash_file(self, path: Path, h) -> None:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)

    def key(self, movie: Movie) -> str:
        cues = ";".join(f"{c.source.name}|{c.at}|{c.gain}|{c.duck}|{c.fade}" for c in self.cues)
        subs = f"|{self.subtitles.key()}|{json.dumps(self.names(), sort_keys=True)}" if self.subtitles else ""
        h = hashlib.sha1(f"{CODEC_VERSION}|{movie.digest()}|{self.retime}|{self.audio!s}|{cues}{subs}".encode())
        for p in (self.video, self.audio if isinstance(self.audio, Path) else None, *(c.source for c in self.cues)):
            if p is not None:
                self._hash_file(p, h)
        if any(c.is_score for c in self.cues):   # the parser, the sampler and the samples' recipe
            for f in ("music.py", "sampler.py", "showaudio.py"):
                self._hash_file(Path(__file__).with_name(f), h)
            music_dir = self.mod / "music"
            if (music_dir / "samples.toml").exists():
                self._hash_file(music_dir / "samples.toml", h)
            for c in self.cues:                  # scores a cue includes (their phrases)
                if c.is_score:
                    for inc in re.findall(r"(?m)^include:\s*(\S+)", c.source.read_text(encoding="utf-8")):
                        if (music_dir / inc).exists():
                            self._hash_file(music_dir / inc, h)
        return h.hexdigest()[:16]


def _resolve(value: str, base: Path) -> Path:
    from . import config
    if value.startswith("work:"):
        return config.WORK / value[5:]
    p = Path(value).expanduser()
    return p if p.is_absolute() else base / p


def load_specs(mod: Path) -> tuple[list[Spec], list[str]]:
    """Specs in mod/movies and problems found reading them."""
    import tomllib
    specs, problems = [], []
    for toml in sorted((mod / "movies").glob("*.toml")):
        where = f"mod/movies/{toml.name}"
        try:
            data = tomllib.loads(toml.read_text())
        except tomllib.TOMLDecodeError as e:
            problems.append(f"{where}: {e}")
            continue
        unknown = set(data) - SPEC_KEYS
        if unknown:
            problems.append(f"{where}: unknown keys {', '.join(sorted(unknown))}")
        spec = Spec(toml.stem.upper(), toml, retime=bool(data.get("retime", False)), note=str(data.get("note", "")))
        if "video" in data:
            spec.video = _resolve(str(data["video"]), toml.parent)
        audio = str(data.get("audio", "keep"))
        if audio in ("keep", "silent", "video"):
            spec.audio = audio
        else:
            spec.audio = _resolve(audio, toml.parent)
        if spec.audio == "video" and spec.video is None:
            problems.append(f"{where}: audio = \"video\" needs a video")
        spec.cues = _load_cues(data.get("cue", []), toml, mod, where, problems)
        if "subtitles" in data:
            from . import subtitles
            spec.subtitles = subtitles.parse(data["subtitles"], where, problems)
        if (spec.video is None and spec.audio == "keep" and not spec.cues and "subtitles" not in data
                and not data.get("wait")):
            problems.append(f"{where}: changes nothing (no video, audio = keep, no cue, no subtitles, no wait)")
        specs.append(spec)
    return specs, problems


def _load_cues(raw, toml: Path, mod: Path, where: str, problems: list[str]) -> list[Cue]:
    if not isinstance(raw, list):
        problems.append(f"{where}: cue must be a list of tables ([[cue]])")
        return []
    cues = []
    for i, c in enumerate(raw, 1):
        at = f"{where} cue {i}"
        if not isinstance(c, dict):
            problems.append(f"{at}: not a table")
            continue
        unknown = set(c) - CUE_KEYS
        if unknown:
            problems.append(f"{at}: unknown keys {', '.join(sorted(unknown))}")
        if ("score" in c) == ("file" in c):
            problems.append(f"{at}: needs exactly one of score or file")
            continue
        source = (mod / "music" / f"{c['score']}.score") if "score" in c else _resolve(str(c["file"]), toml.parent)
        try:
            cue = Cue(source, float(c["at"]), float(c.get("gain", 1.0)), float(c.get("duck", 0.2)),
                      float(c.get("fade", 0.25)))
        except KeyError:
            problems.append(f"{at}: needs at (seconds)")
            continue
        except (TypeError, ValueError):
            problems.append(f"{at}: at, gain, duck and fade must be numbers")
            continue
        if cue.at < 0 or not 0 <= cue.duck <= 1 or not 0 < cue.gain <= 4 or cue.fade < 0:
            problems.append(f"{at}: needs at >= 0, 0 <= duck <= 1, 0 < gain <= 4, fade >= 0")
            continue
        cues.append(cue)
    return cues


def spec_files_missing(spec: Spec) -> list[Path]:
    files = [spec.video, spec.audio if isinstance(spec.audio, Path) else None, *(c.source for c in spec.cues)]
    return [p for p in files if p is not None and not p.exists()]


def score_audio(path: Path) -> tuple[np.ndarray, int]:
    """A score as the game plays it (T305): on the show's samples and the mod's own synth
    samples (`fs7.sampler`, the studio's riff tester, level-matched to the game), trailing
    silence trimmed. A score with FF7 voices or imported FF7 parts needs the disc's
    instruments, so it keeps the synth preview (`music.render`)."""
    from . import music
    sc = music.load(path)
    if any(tr.source is not None or tr.instrument not in music.INSTRUMENTS for tr in sc.tracks):
        return music.render(sc, passes=1), music.SR
    from . import sampler
    sig = sampler.Sampler(None).render(sc)
    nz = np.nonzero(np.abs(sig).max(axis=1) > 1e-4)[0]
    return sig[:(nz[-1] + 1) if len(nz) else 1], sampler.SR


def cue_audio(cue: Cue, rate: int, channels: int) -> np.ndarray:
    """The cue as float (samples, channels) at the movie's rate."""
    if cue.is_score:
        sig, src_rate = score_audio(cue.source)
    else:
        sig, src_rate = read_audio(cue.source, rate, 2).astype(np.float64) / 32768, rate
    if src_rate != rate:
        n = int(round(len(sig) * rate / src_rate))
        t = np.linspace(0, len(sig) - 1, n)
        sig = np.stack([np.interp(t, np.arange(len(sig)), sig[:, k]) for k in range(sig.shape[1])], axis=1)
    if channels == 1:
        sig = sig.mean(axis=1, keepdims=True)
    return sig[:, :channels]


def mix_cues(pcm: np.ndarray, cues: list[Cue], rate: int, channels: int, seconds: float) -> np.ndarray:
    """Mix `cues` into int16 `pcm` (samples, channels): the soundtrack ducks
    under each cue and comes back after it."""
    total = max(len(pcm), int(round(seconds * rate)))
    base = np.zeros((total, channels))
    if len(pcm):
        base[:len(pcm)] = fit_pcm(pcm, len(pcm), channels).astype(np.float64) / 32768
    level = np.ones(total)
    add = np.zeros((total, channels))
    for cue in cues:
        if cue.at >= seconds:
            raise MovieError(f"cue {cue.describe()} starts after the movie ends ({seconds:.2f} s)")
        sig = cue_audio(cue, rate, channels) * cue.gain
        start = int(round(cue.at * rate))
        end = min(total, start + len(sig))
        add[start:end] += sig[:end - start]
        ramp = max(1, int(cue.fade * rate))
        env = np.ones(total)
        a, b = max(0, start - ramp), min(total, end + ramp)
        env[start:end] = cue.duck
        env[a:start] = np.linspace(1, cue.duck, start - a) if start > a else env[a:start]
        env[end:b] = np.linspace(cue.duck, 1, b - end) if b > end else env[end:b]
        level = np.minimum(level, env)
    out = base * level[:, None] + add
    return (np.clip(out, -1, 1) * 32767).astype(np.int16)


def find_path(disc, name: str) -> str | None:
    """MOVIE/<name>.MOV or .STR on this disc."""
    for ext in (".MOV", ".STR"):
        try:
            disc.iso.find(f"MOVIE/{name}{ext}")
            return f"MOVIE/{name}{ext}"
        except KeyError:
            pass
    return None


def apply_spec(movie: Movie, spec: Spec, cache: Path | None = None, log=print, fnt=None) -> tuple[bytes, dict]:
    """Rebuilt raw sectors for `movie` per `spec`, from the cache when the
    inputs are unchanged. The cache stores bytes 16.. of each sector, which do
    not depend on where the file sits on the disc. `fnt`: FF7's font for
    subtitles (default: from base disc 1)."""
    missing = spec_files_missing(spec)
    if missing:
        raise MovieError(f"{spec.toml.name}: missing {', '.join(map(str, missing))}")
    lettering = None
    if spec.subtitles is not None:
        from . import subtitles
        try:
            fnt = fnt or subtitles.base_font()
        except subtitles.SubtitleError as e:
            raise MovieError(f"{spec.toml.name}: {e}") from None
        lettering = subtitles.Lettering(spec.subtitles, fnt, movie.width, movie.height, spec.names())
        found = lettering.check(len(movie.frames))
        if found:
            raise MovieError(f"{spec.toml.name} subtitles: " + "; ".join(found))
    key = spec.key(movie)
    hit = cache / f"{spec.name}-{key}.bin" if cache else None
    n = len(movie.raw) // RAW_SECTOR
    if hit and hit.exists():
        body = hit.read_bytes()
        out = bytearray(movie.raw)
        for i in range(n):
            out[i * RAW_SECTOR + 16:(i + 1) * RAW_SECTOR] = body[i * (RAW_SECTOR - 16):(i + 1) * (RAW_SECTOR - 16)]
        stats = json.loads(hit.with_suffix(".json").read_text())
        stats["cached"] = True
        return bytes(out), stats
    pictures = None
    if spec.video is not None:
        pictures = read_video(spec.video, movie.width, movie.height, len(movie.frames),
                              retime_to=movie.seconds if spec.retime else None)
    if lettering is not None:
        # over the original footage, frames the subtitles leave alone keep their bits
        source = pictures if pictures is not None else movie.pictures()
        pictures = lettering.apply(source, keep_unchanged=spec.video is None)
    pcm = None
    if spec.cues and movie.coding is None:
        raise MovieError(f"{spec.toml.name}: {spec.name} has no soundtrack to put cues in")
    if movie.coding is not None and (spec.audio != "keep" or spec.cues):
        rate, nch = xa.rate(movie.coding), xa.channels(movie.coding)
        if spec.audio == "keep":
            pcm = movie.pcm()
        elif spec.audio == "silent":
            pcm = np.zeros((0, nch), np.int16)
        else:
            pcm = read_audio(spec.video if spec.audio == "video" else spec.audio, rate, nch)
        if spec.cues:
            pcm = mix_cues(pcm, spec.cues, rate, nch, movie.seconds)

    def progress(done, total):
        if done % 300 == 0:
            log(f"  {spec.name}: {done}/{total} frames")

    raw, stats = movie.rebuild(pictures, pcm, progress)
    summary = {"frames": stats["frames"], "audio_sectors": stats.get("audio_sectors", 0)}
    if stats["kept"]:
        summary["kept"] = stats["kept"]
    if stats["qscale"]:
        q = np.array(stats["qscale"])
        summary.update(qscale_median=int(np.median(q)), qscale_max=int(q.max()),
                       fill_mean=round(float(np.mean(stats["fill"])), 3))
    if hit:
        hit.parent.mkdir(parents=True, exist_ok=True)
        body = b"".join(raw[i * RAW_SECTOR + 16:(i + 1) * RAW_SECTOR] for i in range(n))
        tmp = hit.with_suffix(".tmp")
        tmp.write_bytes(body)
        hit.with_suffix(".json").write_text(json.dumps(summary))
        tmp.replace(hit)
    summary["cached"] = False
    return raw, summary


# ---- generation round trip: shots out, generated shots back in ---------------

def shots_for(movie: Movie, outdir: Path | None = None) -> list[dict]:
    """The shot list from an extraction's info.json, or computed now."""
    if outdir and (outdir / "info.json").exists():
        info = json.loads((outdir / "info.json").read_text())
        if info.get("frames") == len(movie.frames) and info.get("shots"):
            return info["shots"]
    thumbs = [thumb(rgb) for rgb in movie.pictures()]
    return shot_list(find_shots(thumbs), len(movie.frames))


def storyboard(mod: Path, name: str) -> dict[int, str]:
    """mod/movies/storyboard/<NAME>.md: `## shot N` sections, each the
    description/prompt for that shot. Text before the first section is the
    movie-wide brief (key 0)."""
    path = mod / "movies" / "storyboard" / f"{name}.md"
    if not path.exists():
        return {}
    out: dict[int, list[str]] = {0: []}
    current = 0
    for line in path.read_text().splitlines():
        head = line.strip().lower()
        if head.startswith("## shot "):
            try:
                current = int(head[8:].split()[0].rstrip(":"))
            except ValueError:
                continue
            out[current] = []
        else:
            out[current].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items() if "\n".join(v).strip()}


def _numbers(ns: list[int]) -> str:
    """[1, 2, 3, 7] -> "1-3, 7"."""
    runs: list[list[int]] = []
    for n in sorted(ns):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def storyboard_check(path: Path, shots: list[dict]) -> tuple[list[str], list[str]]:
    """A storyboard against its movie's shot list (info.json "shots"):
    (problems, warnings). Problems: a `## shot` heading without a number, a
    shot given twice, shots without a section, sections for shots the movie
    doesn't have. Warning: a section whose first line gives a frame range
    (`f19–314`) other than the shot's."""
    import re
    where = f"mod/movies/storyboard/{path.name}"
    problems: list[str] = []
    warnings: list[str] = []
    first_line: dict[int, str] = {}
    current = None
    for line in path.read_text().splitlines():
        head = line.strip().lower()
        if head.startswith("## shot ") or head == "## shot":
            try:
                current = int(head[8:].split()[0].rstrip(":."))
            except (ValueError, IndexError):
                problems.append(f"{where}: heading {line.strip()!r} has no shot number")
                current = None
                continue
            if current in first_line:
                problems.append(f"{where}: shot {current} has two sections")
            first_line[current] = ""
        elif current is not None and not first_line[current] and line.strip():
            first_line[current] = line.strip()
    have, want = set(first_line), {s["shot"] for s in shots}
    if want - have:
        problems.append(f"{where}: no section for shot {_numbers(list(want - have))} "
                        f"(the extraction has {len(shots)} shots)")
    if have - want:
        problems.append(f"{where}: shot {_numbers(list(have - want))} is not in the movie "
                        f"(the extraction has {len(shots)} shots)")
    for s in shots:
        m = re.search(r"\bf(\d+)\s*[–-]\s*f?(\d+)", first_line.get(s["shot"], ""))
        if m and (int(m[1]), int(m[2])) != (s["first"], s["last"]):
            warnings.append(f"{where} shot {s['shot']}: says f{m[1]}–{m[2]}, "
                            f"the extraction's shot is f{s['first']}–{s['last']}")
    return problems, warnings


def prep(movie: Movie, gendir: Path, shots: list[dict], scale: int = 2,
         prompts: dict[int, str] | None = None) -> list[dict]:
    """One folder per shot for a video model (docs/FMV.md)::

        gen/shot01/layout.mp4   the original shot, `scale`× (lanczos), 15 fps, 1:1 frames
        gen/shot01/first.png    its first and last frames at the same size: style
        gen/shot01/last.png     these into the new look to condition the model
        gen/shot01/shot.json    frame range, length, camera frames, prompt, references
        gen/shot01/out.mp4      <- the generated shot goes here (any size and fps)

    `prompts` (from `storyboard`) fill each shot's prompt; otherwise an
    existing shot.json keeps its prompt. References and notes are kept. A
    shot whose layout is a Blender previs (shot.json "layout": "previs",
    `fs7 previs render --as-layout`) keeps it: FF7's footage is written as
    layout-ff7.mp4, first-ff7.png and last-ff7.png instead."""
    from PIL import Image
    gendir.mkdir(parents=True, exist_ok=True)
    camera = movie.camera_ranges()
    w, h = movie.width * scale, movie.height * scale
    rows = []
    for shot in shots:
        d = gendir / f"shot{shot['shot']:02d}"
        d.mkdir(exist_ok=True)
        old = d / "shot.json"
        kept = json.loads(old.read_text()) if old.exists() else {}
        previs = kept.get("layout") == "previs" and (d / "previs" / "layout.mp4").exists()
        suffix = "-ff7" if previs else ""
        frames = [movie.decode(movie.frames[i]) for i in range(shot["first"], shot["last"] + 1)]
        big = [np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS)) for f in frames]
        write_mp4(d / f"layout{suffix}.mp4", big, w, h, crf=12)
        Image.fromarray(big[0]).save(d / f"first{suffix}.png")
        Image.fromarray(big[-1]).save(d / f"last{suffix}.png")
        cam = sum(max(0, min(b, shot["last"]) - max(a, shot["first"]) + 1) for a, b in camera)
        meta = {"movie": movie.name, **shot, "fps": FPS, "layout_size": [w, h],
                "target_size": [movie.width, movie.height], "camera_frames": cam,
                "prompt": "", "references": [], "notes": ""}
        if kept:
            for k in ("prompt", "references", "notes"):
                meta[k] = kept.get(k, meta[k])
            if previs:
                meta.update(layout="previs", previs=kept.get("previs", {}))
        if prompts:
            brief = prompts.get(0, "")
            meta["prompt"] = prompts.get(shot["shot"], meta["prompt"])
            meta["brief"] = brief
        old.write_text(json.dumps(meta, indent=2) + "\n")
        rows.append(meta)
    clean_appledouble(gendir)
    return rows


def read_frames(path: Path, width: int, height: int) -> list[np.ndarray]:
    """Every frame of a video at its own rate, scaled to cover and cropped."""
    vf = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return list(np.frombuffer(data, np.uint8).reshape(-1, height, width, 3))


def resample(frames: list[np.ndarray], count: int) -> list[np.ndarray]:
    """Exactly `count` frames spread evenly over `frames` (1:1 when equal,
    every other frame from a 2× clip, held or skipped frames otherwise)."""
    if not frames:
        raise MovieError("no frames to resample")
    if count == 1 or len(frames) == 1:
        return [frames[0]] * count
    return [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]


def assemble(movie: Movie, gendir: Path, out: Path, shots: list[dict]) -> dict:
    """Join gen/shotNN/out.mp4 (original frames where a shot has none yet)
    into one 15 fps video with exactly the movie's frame count, ready for a
    mod/movies/<NAME>.toml. Returns {"generated": [...], "original": [...]}."""
    done, kept = [], []

    def pictures():
        for shot in shots:
            d = gendir / f"shot{shot['shot']:02d}"
            gen = d / "out.mp4"
            if gen.exists():
                done.append(shot["shot"])
                yield from resample(read_frames(gen, movie.width, movie.height), shot["frames"])
            else:
                kept.append(shot["shot"])
                for i in range(shot["first"], shot["last"] + 1):
                    yield movie.decode(movie.frames[i])

    out.parent.mkdir(parents=True, exist_ok=True)
    write_mp4(out, pictures(), movie.width, movie.height, crf=14)
    return {"generated": done, "original": kept}

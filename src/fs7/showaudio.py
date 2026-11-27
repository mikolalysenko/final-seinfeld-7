"""Samples cut from the show's own recordings (T083; docs/MUSIC.md "Samples").

The slap bass, the dead-note click and the mouth pops are cut from the
show's transition riffs, listed in `mod/music/reference.toml` and fetched
into `work/music-ref/` by `fs7 music fetch`. They are the show's audio, so
they are treated like game data: never committed, always rebuilt from the
recipe in `mod/music/samples.toml`.

A pitched cut keeps the attack and the first part of the decay as recorded,
then loops a whole number of periods. The sample rate is nudged so that the
loop is a whole number of 28-sample ADPCM blocks, and the loop is crossfaded
with the period before it so the wrap is seamless. The measured pitch must
match the recipe's `note` to within 50 cents.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SRC_RATE = 44100
BLOCK = 28                          # samples per PS-ADPCM block


class RefError(RuntimeError):
    pass


@dataclass(frozen=True)
class Cut:
    name: str
    source: str
    at: float
    keep: float
    note: str | None = None         # pitched cuts: the note it plays (checked)
    loop: int = 0                   # periods in the loop; 0 = one-shot
    rate: float = 22050.0
    gain: float = 1.0
    isolate: bool = False           # pull a mouth pop out from under the bass
    limit: float = 1.0              # peak limiter threshold (share of the peak): the slap's click is
                                    # far above its body, so limiting lets the note itself be louder
    group: str = ""                 # slap tracks pick a sample per note within a group
    lowest: str | None = None       # lowest note this sample plays in its group
    adsr: tuple[int, ...] = (0x00, 0x0F, 0x0F, 0x7F, 0x10, 1, 3, 3)


@dataclass
class Recorded:
    name: str
    pcm: np.ndarray                 # float, peak 1.0, at `rate`
    rate: float
    base: float                     # Hz of the fundamental at `rate` (C6 for unpitched)
    loop: int | None                # first loop sample (multiple of 28) or None
    cut: Cut
    measured: float | None = None   # f0 measured in the recording


NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi(note: str) -> int:
    """'A1' -> 33, 'C#4' -> 61, 'Bb2' -> 46 (C4 = 60)."""
    n = note.strip()
    k = NAMES.index(n[0].upper())
    rest = n[1:]
    if rest[:1] in ("#", "b"):
        k += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + k


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


# -- files -------------------------------------------------------------------
def ref_dir(work: Path) -> Path:
    return work / "music-ref"


def load_reference(mod: Path) -> dict[str, str]:
    return tomllib.loads((mod / "music" / "reference.toml").read_text())["clips"]


def load_cuts(mod: Path) -> list[Cut]:
    raw = tomllib.loads((mod / "music" / "samples.toml").read_text())
    out = []
    for name, d in raw.items():
        d = dict(d)
        if "adsr" in d:
            d["adsr"] = tuple(d["adsr"])
        out.append(Cut(name=name, **d))
    return out


def fetch(mod: Path, work: Path, log=print, only: set[str] | None = None) -> int:
    """Download the reference clips that are missing. Returns how many were fetched."""
    root = ref_dir(work)
    n = 0
    for rel, url in load_reference(mod).items():
        if only is not None and rel not in only:
            continue
        dst = root / rel
        if dst.exists() and dst.stat().st_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "fs7-music-fetch/1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        dst.write_bytes(data)
        log(f"  fetched {rel} ({len(data)} bytes)")
        n += 1
    return n


def decode(path: Path, rate: int = SRC_RATE) -> np.ndarray:
    """Mono float PCM of any audio file (ffmpeg)."""
    if shutil.which("ffmpeg") is None:
        raise RefError("ffmpeg is needed to read the reference clips")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


# -- signal helpers ----------------------------------------------------------
def resample(x: np.ndarray, src: float, dst: float) -> np.ndarray:
    """Band-limited resampling (FFT, zero-padded against wrap-around)."""
    n = int(round(len(x) * dst / src))
    pad = np.concatenate([x, np.zeros(len(x))])
    X = np.fft.rfft(pad)
    m = int(round(len(pad) * dst / src))
    Y = np.zeros(m // 2 + 1, dtype=complex)
    k = min(len(X), len(Y))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, m)[:n] * (m / len(pad))


def f0(x: np.ndarray, rate: float, lo: float, hi: float) -> float:
    """Fundamental by harmonic summation on a long, zero-padded spectrum, with a
    penalty for energy between partials (which is what makes octave-low guesses win)."""
    n = 1 << max(16, int(math.ceil(math.log2(len(x)))) + 2)
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    df = rate / n
    cands = np.exp(np.arange(math.log(lo), math.log(hi), math.log(2) / 1200))    # 1-cent steps
    spm = np.maximum.reduce([np.roll(sp, s) for s in (-2, -1, 0, 1, 2)])
    score = np.zeros(len(cands))
    for h in range(1, 10):
        w = 0.85 ** (h - 1)
        score += w * spm[np.minimum(np.round(cands * h / df).astype(int), len(sp) - 1)]
        score -= 0.5 * w * spm[np.minimum(np.round(cands * (h - 0.5) / df).astype(int), len(sp) - 1)]
    return float(cands[int(np.argmax(score))])


def attack(x: np.ndarray, rate: float, at: float) -> int:
    """Index of the attack near `at`. Finds the steepest 3 ms rise of the 1 ms envelope
    (in dB) within -30..+60 ms, then the first point where the envelope clears the level
    of what was sounding just before (the previous note's tail), so the cut starts on
    the slap itself, ~1 ms early."""
    a, b = max(0, int((at - 0.03) * rate)), min(len(x), int((at + 0.06) * rate))
    if b - a < 64:
        raise RefError(f"cut at {at}s is past the end of the clip")
    w = int(0.001 * rate)
    pre = int(0.012 * rate)
    lo = max(0, a - pre - w)
    seg = np.abs(x[lo:b])
    env = np.maximum.reduce([np.roll(seg, -k) for k in range(w)])[:len(seg) - w + 1]
    db = 20 * np.log10(env + 1e-6)
    lag = int(0.003 * rate)
    rise = db[lag:] - db[:-lag]
    rise[env[lag:] < 0.1 * env.max()] = -np.inf      # a rise out of near-silence is noise, not the slap
    rise[:max(0, a - lo - lag)] = -np.inf             # only rises inside the search window
    k = int(np.argmax(rise))                          # start of the steepest 3 ms rise
    before = env[max(0, k - pre):max(1, k - w)]
    level = max(1.2 * (before.max() if len(before) else 0.0), 0.05 * env.max())
    j = max(0, k - 2 * w)
    while j < k + lag and env[j] <= level:
        j += 1
    return lo + j


def isolate(x: np.ndarray, rate: float, lo: float = 250.0, hi: float = 3000.0) -> np.ndarray:
    """What isn't steady in the band lo..hi: a short-time spectrum minus its running
    median over ~90 ms (the sustained bass under a mouth pop), resynthesised."""
    n_fft, hop = 2048, 64
    win = np.hanning(n_fft)
    pad = np.concatenate([np.zeros(n_fft), x, np.zeros(n_fft)])
    frames = np.lib.stride_tricks.sliding_window_view(pad, n_fft)[::hop] * win
    S = np.fft.rfft(frames, axis=1)
    M = np.abs(S)
    k = 61
    Mp = np.pad(M, ((k // 2, k // 2), (0, 0)), mode="edge")
    H = np.median(np.lib.stride_tricks.sliding_window_view(Mp, k, axis=0), axis=-1)
    mask = np.clip((M - 1.3 * H) / (M + 1e-12), 0, 1)
    f = np.fft.rfftfreq(n_fft, 1 / rate)
    mask[:, (f < lo) | (f > hi)] = 0
    y = np.fft.irfft(S * mask, n_fft, axis=1) * win
    out = np.zeros(len(pad) + n_fft)
    norm = np.zeros(len(pad) + n_fft)
    for i, fr in enumerate(y):
        out[i * hop:i * hop + n_fft] += fr
        norm[i * hop:i * hop + n_fft] += win ** 2
    out = out / np.maximum(norm, 1e-6)
    return out[n_fft:n_fft + len(x)]


def limit(x: np.ndarray, rate: float, threshold: float) -> np.ndarray:
    """Peak limiter: gain = threshold / envelope wherever the 1.5 ms look-ahead peak
    envelope is over `threshold` of the peak, smoothed over ~3 ms (release ~40 ms)."""
    if threshold >= 1.0:
        return x
    a = np.abs(x)
    w = max(1, int(0.0015 * rate))
    env = np.maximum.reduce([np.roll(a, -k) for k in range(w)])
    thr = threshold * a.max()
    g = np.minimum(1.0, thr / np.maximum(env, 1e-9))
    out = np.empty_like(g)
    cur = 1.0
    rel = math.exp(-1 / (0.04 * rate))
    for i, v in enumerate(g):                     # instant attack, slow release
        cur = v if v < cur else v + (cur - v) * rel
        out[i] = cur
    k = max(1, int(0.003 * rate))
    out = np.convolve(out, np.ones(k) / k, mode="same")
    return x * np.minimum(out, g + 0.02)


def _fade(x: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    x = x.copy()
    if n_in:
        x[:n_in] *= np.linspace(0, 1, n_in)
    if n_out:
        x[-n_out:] *= np.linspace(1, 0, n_out)
    return x


# -- cutting -----------------------------------------------------------------
def cut(c: Cut, clip: np.ndarray) -> Recorded:
    x = clip
    if c.isolate:
        a = max(0, int((c.at - 0.4) * SRC_RATE))
        b = min(len(x), int((c.at + c.keep + 0.4) * SRC_RATE))
        x = np.zeros_like(clip)
        x[a:b] = isolate(clip[a:b], SRC_RATE)
    start = attack(x, SRC_RATE, c.at)
    if c.note is None:
        seg = x[start:start + int(c.keep * SRC_RATE)]
        y = limit(resample(seg, SRC_RATE, c.rate), c.rate, c.limit)
        n = (len(y) // BLOCK) * BLOCK
        y = _fade(y[:n], 8, int(0.006 * c.rate))
        return Recorded(c.name, y / max(np.abs(y).max(), 1e-9), c.rate, hz(84), None, c)

    want = hz(midi(c.note))
    skip, span = (0.03, max(0.25, c.keep + 0.2)) if c.loop else (0.0, c.keep)
    body = x[start + int(skip * SRC_RATE):start + int(span * SRC_RATE)]
    got = f0(body, SRC_RATE, want / 1.5, want * 1.5)
    cents = 1200 * math.log2(got / want)
    if abs(cents) > 50:
        raise RefError(f"{c.name}: measured {got:.2f} Hz, {cents:+.0f} cents from {c.note}")
    if c.loop:
        period = c.rate / got
        blocks = max(1, round(period * c.loop / BLOCK))
        rate = blocks * BLOCK * got / c.loop          # loop = whole blocks exactly
        m = blocks * BLOCK
    else:
        rate, m = c.rate, 0
    total = c.keep + 2 * (m / rate if m else 0) + 0.01
    seg = x[start:start + int(total * SRC_RATE) + 64]
    y = limit(resample(seg, SRC_RATE, rate), rate, c.limit)
    n_keep = max(m, int(round(c.keep * rate / BLOCK)) * BLOCK)
    if m:
        a = y[n_keep:n_keep + m]
        b = y[n_keep - m:n_keep]
        w = np.linspace(0, 1, m, endpoint=False)
        # the loop starts as recorded (continuous with the attack) and ends as the period
        # before it, which flows into the loop's first sample
        loop = a * (1 - w) + b * w
        y = np.concatenate([y[:n_keep], loop])
        y[:8] *= np.linspace(0, 1, 8)
        lp = n_keep
    else:
        y = _fade(y[:(n_keep // BLOCK) * BLOCK], 8, int(0.006 * rate))
        lp = None
    return Recorded(c.name, y / max(np.abs(y).max(), 1e-9), rate, got, lp, c, got)


def _key(cuts: list[Cut], root: Path) -> str:
    h = hashlib.sha256()
    for c in cuts:
        p = root / c.source
        h.update(json.dumps(c.__dict__, sort_keys=True).encode())
        h.update(str(p.stat().st_size if p.exists() else -1).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def recorded(mod: Path, work: Path, cache_dir: Path | None = None) -> list[Recorded]:
    """Every cut in samples.toml, cached under work/cache (the cutting needs ffmpeg)."""
    cuts = load_cuts(mod)
    root = ref_dir(work)
    missing = [c.source for c in cuts if not (root / c.source).exists()]
    if missing:
        raise RefError(f"reference clips missing under {root} ({', '.join(sorted(set(missing))[:3])}…): "
                       "run `uv run fs7 music fetch`")
    cache_dir = cache_dir or work / "cache"
    path = cache_dir / f"music-samples-{_key(cuts, root)}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        by = {c.name: c for c in cuts}
        return [Recorded(m["name"], z[m["name"]], m["rate"], m["base"], m["loop"], by[m["name"]], m["measured"])
                for m in meta]
    clips: dict[str, np.ndarray] = {}
    out = []
    for c in cuts:
        if c.source not in clips:
            clips[c.source] = decode(root / c.source)
        out.append(cut(c, clips[c.source]))
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = [dict(name=r.name, rate=r.rate, base=r.base, loop=r.loop, measured=r.measured) for r in out]
    np.savez(path, meta=json.dumps(meta), **{r.name: r.pcm for r in out})
    return out


def write_wav(path: Path, pcm: np.ndarray, rate: float) -> None:
    import wave

    data = np.clip(pcm * 32767, -32768, 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(rate)))
        w.writeframes(data)

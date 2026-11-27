"""Render a trailer from an edit list (docs/TRAILER.md).

    uv run python tools/trailer/render.py [mod/trailer/release.toml] [--only N] [--sheet]

The edit list is a sequence of shots (a clip, a card in FF7's window, the
title, black) and a list of sounds (music cues, stings, any clip's audio)
anchored to shots. Every shot is encoded once to its own segment (cached by
its spec and source), the segments are joined, the sounds mixed under them,
and the result is normalised to a fixed loudness: H.264 + AAC, +faststart,
under out/<branch>/trailer/.

Picture: every source is scaled into a 4:3 box of 1440x1080 (PS1 frames by
an integer nearest-neighbour step, then an area filter down), centred on a
1920x1080 frame. Text: FF7's own font from the base disc (INIT/WINDOW.BIN),
drawn at an integer scale in a window with FF7's default four-corner colours.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tomllib
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fs7 import config, font, text  # noqa: E402
from fs7.disc import Disc  # noqa: E402
from fs7.tasks import channel  # noqa: E402

W, H = 1920, 1080
BOX_W, BOX_H = 1440, 1080
RATE = 48000
# FF7's default window colours (savemap): top-left, top-right, bottom-left, bottom-right.
WINDOW = ((0, 88, 176), (0, 0, 80), (0, 0, 128), (0, 0, 32))


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))[:600]}\n{r.stderr[-3000:]}")
    return r


def probe(path: Path) -> dict:
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,width,height,r_frame_rate:format=duration", "-of", "json", str(path)])
    info = json.loads(r.stdout)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    return {"w": v and int(v["width"]), "h": v and int(v["height"]), "audio": a is not None,
            "duration": float(info["format"].get("duration", 0.0))}


# ---------------------------------------------------------------- text

_FONT: font.Font | None = None


def ff7_font() -> font.Font:
    global _FONT
    if _FONT is None:
        _FONT = font.Font.from_disc(Disc.open(config.base_bin(1)))
    return _FONT


def window(size: tuple[int, int], scale: int) -> Image.Image:
    """An FF7 window: the four-corner gradient, a light bevelled frame."""
    w, h = size
    tl, tr, bl, br = WINDOW
    small = Image.new("RGB", (2, 2))
    for xy, colour in (((0, 0), tl), ((1, 0), tr), ((0, 1), bl), ((1, 1), br)):
        small.putpixel(xy, colour)
    grad = small.resize((w, h), Image.BILINEAR).convert("RGBA")
    d = ImageDraw.Draw(grad)
    s = scale
    # frame: dark outer line, light body, dark inner line (FF7's window border reads as grey-white)
    d.rectangle((0, 0, w - 1, h - 1), outline=(56, 56, 72, 255), width=max(1, s // 2))
    d.rectangle((s // 2, s // 2, w - 1 - s // 2, h - 1 - s // 2), outline=(214, 214, 222, 255), width=s)
    d.rectangle((s // 2 + s, s // 2 + s, w - 1 - s // 2 - s, h - 1 - s // 2 - s),
                outline=(120, 120, 140, 255), width=max(1, s // 2))
    # rounded corners: clear the outermost corner pixels
    for cx, cy in ((0, 0), (w - s, 0), (0, h - s), (w - s, h - s)):
        d.rectangle((cx, cy, cx + s // 2, cy + s // 2), fill=(0, 0, 0, 0))
    return grad


def text_block(s: str, scale: int, align: str = "left") -> Image.Image:
    """Lines of FF7 text (tokens like {YELLOW} allowed; \\n breaks), transparent."""
    f = ff7_font()
    names = font.party_names(config.MOD)
    rows: list[list[tuple[str, int]]] = []
    for page in font.layout(s, names):
        rows.extend(page)
    widths = [sum(f.advance(_code(ch)) for ch, _ in row) for row in rows]
    lw = max(widths + [1])
    line_h = 16
    img = Image.new("RGBA", (lw, len(rows) * line_h), (0, 0, 0, 0))
    for li, row in enumerate(rows):
        x = 0 if align == "left" else (lw - widths[li]) // 2
        for ch, colour in row:
            b = _code(ch)
            img.alpha_composite(f.glyph(b, colour), (x + f.pad(b), li * line_h + 2))
            x += f.advance(b)
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def _code(ch: str) -> int:
    try:
        return text.encode(ch, terminate=False)[0]
    except text.EncodeError:
        return 0


def text_window(s: str, scale: int, align: str = "left", min_w: int = 0) -> Image.Image:
    body = text_block(s, scale, align)
    pad_x, pad_y = 8 * scale, 6 * scale
    w = max(body.width + 2 * pad_x, min_w)
    h = body.height + 2 * pad_y - 2 * scale
    win = window((w, h), scale)
    win.alpha_composite(body, ((w - body.width) // 2 if align == "center" else pad_x, pad_y - scale))
    return win


def place(img: Image.Image, pos: str) -> tuple[int, int]:
    """Where an overlay goes on the 1920x1080 frame (inside the 4:3 box)."""
    x0 = (W - BOX_W) // 2
    cx = x0 + (BOX_W - img.width) // 2
    margin = 48
    if pos == "top":
        return cx, margin
    if pos == "bottom":
        return cx, H - margin - img.height
    if pos == "lower":       # a lower third
        return cx, int(H * 0.70) - img.height // 2
    if pos == "upper":
        return cx, int(H * 0.22) - img.height // 2
    if pos.startswith("xy:"):
        x, y = (int(v) for v in pos[3:].split(","))
        return x, y
    return cx, (H - img.height) // 2


def overlay_png(spec: dict, path: Path) -> None:
    style = spec.get("style", "window")
    scale = int(spec.get("size", 5))
    if style == "window":
        img = text_window(spec["text"], scale, spec.get("align", "center"), int(spec.get("min_w", 0)))
    elif style == "plain":
        img = text_block(spec["text"], scale, spec.get("align", "center"))
    elif style == "image":
        src = Image.open(resolve(spec["image"])).convert("RGBA")
        k = float(spec.get("scale", 1))
        img = src.resize((round(src.width * k), round(src.height * k)), Image.NEAREST)
    else:
        sys.exit(f"unknown overlay style {style!r}")
    frame = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    frame.alpha_composite(img, place(img, spec.get("pos", "center")))
    frame.save(path)


# ---------------------------------------------------------------- sources

SOURCES: dict[str, str] = {}
FRAME_DEFAULTS: dict = {}     # [output] frame = "fill" | "fit", battle_crop = [x, y, w, h]


def resolve(name: str) -> Path:
    raw = SOURCES.get(name, name)
    out_branch = config.OUT / channel()
    p = raw.format(out=out_branch, OUT=config.OUT, work=config.WORK, mod=config.MOD, root=ROOT)
    path = Path(p)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        sys.exit(f"trailer: source {name!r} not found at {path}")
    return path


# ---------------------------------------------------------------- shots

@dataclass
class Shot:
    index: int
    spec: dict
    start: float = 0.0
    dur: float = 0.0
    label: str | None = None
    texts: list[dict] = field(default_factory=list)


def load(path: Path) -> tuple[dict, list[Shot], list[dict]]:
    data = tomllib.loads(path.read_text())
    SOURCES.update(data.get("sources", {}))
    fps = int(data.get("output", {}).get("fps", 30))
    shots, t, frame = [], 0.0, 0
    for i, s in enumerate(data.get("shot", [])):
        t += float(s["dur"])
        end = round(t * fps)          # cuts on the nearest frame of the nominal timeline: no drift
        shots.append(Shot(i, s, frame / fps, (end - frame) / fps, s.get("label"), s.get("text", [])))
        frame = end
    return data, shots, data.get("sound", [])


def anchor(at, shots: list[Shot]) -> float:
    if isinstance(at, (int, float)):
        return float(at)
    m = re.fullmatch(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:([+-])\s*([0-9.]+))?\s*", str(at))
    if not m:
        sys.exit(f"trailer: bad anchor {at!r}")
    lab, sign, off = m.groups()
    for s in shots:
        if s.label == lab:
            d = float(off or 0)
            return s.start + (d if sign != "-" else -d)
    sys.exit(f"trailer: no shot labelled {lab!r}")


def scale_filter(w: int, h: int, frame: str = "fill", crop: list | None = None) -> str:
    """fill: a 16:9 window of the source fills the frame (`crop` = [x, y, w, h] in
    source pixels, else the full width, centred); fit: the whole picture, pillarboxed."""
    if frame == "fill":
        if crop:
            x, y, cw, ch = (int(v) for v in crop)
        else:
            cw, ch = w, round(w * 9 / 16)
            if ch > h:
                ch, cw = h, round(h * 16 / 9)
            x, y = (w - cw) // 2, (h - ch) // 2
        up = max(1, math.ceil(W / cw))
        return f"crop={cw}:{ch}:{x}:{y},scale={cw * up}:{ch * up}:flags=neighbor,scale={W}:{H}:flags=area"
    k = min(BOX_W / w, BOX_H / h)
    tw, th = round(w * k / 2) * 2, round(h * k / 2) * 2
    up = max(1, math.ceil(k))
    return (f"scale={w * up}:{h * up}:flags=neighbor,scale={tw}:{th}:flags=area,"
            f"pad={W}:{H}:{(W - tw) // 2}:{(H - th) // 2}:black")


def segment(shot: Shot, seg_dir: Path, fps: int) -> Path:
    s = shot.spec
    key_src = {"spec": s}
    kind = "clip" if "src" in s else "card" if "card" in s else "black"
    src_path = None
    if kind == "clip":
        src_path = resolve(s["src"])
        key_src["mtime"] = src_path.stat().st_mtime
        key_src["size"] = src_path.stat().st_size
    for t in shot.texts:
        if t.get("style") == "image":
            p = resolve(t["image"])
            key_src.setdefault("images", []).append([str(p), p.stat().st_mtime])
    key_src["frame"] = FRAME_DEFAULTS
    key_src["v"] = 8
    key = hashlib.sha1(json.dumps(key_src, sort_keys=True, default=str).encode()).hexdigest()[:12]
    out = seg_dir / f"{shot.index:03d}-{key}.mp4"
    if out.exists():
        return out
    for old in seg_dir.glob(f"{shot.index:03d}-*.mp4"):
        old.unlink()
    dur = shot.dur
    n_frames = round(dur * fps)
    inputs: list[str] = []
    chains: list[str] = []
    bg = s.get("bg", "black")
    if kind == "clip":
        info = probe(src_path)
        start = float(s.get("from", 0.0))
        speed = float(s.get("speed", 1.0))
        hold = float(s.get("hold", 0.0))       # freeze the last frame this long (inside dur)
        run_t = dur - hold
        inputs += ["-ss", f"{start:.3f}", "-t", f"{run_t * speed + 0.5:.3f}", "-i", str(src_path)]
        crop = s.get("crop")
        if crop is None and (info["w"], info["h"]) == (640, 480):   # battle recordings: keep the banner, drop the menu
            crop = FRAME_DEFAULTS.get("battle_crop")
        vf = [scale_filter(info["w"], info["h"], s.get("frame", FRAME_DEFAULTS.get("frame", "fill")), crop)]
        if speed != 1.0:
            vf.append(f"setpts=PTS/{speed}")
        n_run = n_frames - round(hold * fps)
        vf += [f"fps={fps}", "setsar=1", f"trim=end_frame={n_run}", "setpts=PTS-STARTPTS",
               f"tpad=stop_mode=clone:stop_duration={hold + 1:.3f}"]     # the hold, and never a frame short
        chains.append(f"[0:v]{','.join(vf)},trim=end_frame={n_frames},setpts=PTS-STARTPTS[base]")
    else:
        colour = {"black": "black", "white": "white"}.get(bg, bg)
        inputs += ["-f", "lavfi", "-t", f"{dur + 1:.3f}", "-i", f"color=c={colour}:s={W}x{H}:r={fps}"]
        chains.append(f"[0:v]setsar=1,trim=end_frame={n_frames}[base]")
    texts = list(shot.texts)
    if kind == "card":
        card = s["card"]
        texts.insert(0, card if isinstance(card, dict) else {"text": card})
    last = "base"
    tmp = seg_dir / f"{shot.index:03d}-overlays"
    if texts:
        tmp.mkdir(exist_ok=True)
    for j, t in enumerate(texts):
        png = tmp / f"{j}.png"
        overlay_png(t, png)
        a = float(t.get("at", 0.0))
        b = min(dur, a + float(t.get("dur", dur - a)))
        fi = float(t.get("fade", 0.12))
        n = sum(1 for x in inputs if x == "-i")
        inputs += ["-loop", "1", "-t", f"{dur + 1:.3f}", "-framerate", str(fps), "-i", str(png)]
        fades = []
        if fi > 0 and a > 0:
            fades.append(f"fade=t=in:st={a:.3f}:d={fi:.3f}:alpha=1")
        if fi > 0 and b < dur - 1e-3:
            fades.append(f"fade=t=out:st={max(a, b - fi):.3f}:d={fi:.3f}:alpha=1")
        chain = ",".join(["format=rgba"] + fades)
        chains.append(f"[{n}:v]{chain}[t{j}]")
        chains.append(f"[{last}][t{j}]overlay=0:0:enable='between(t,{a:.3f},{b:.3f})'[o{j}]")
        last = f"o{j}"
    post = []
    if float(s.get("fade_in", 0)) > 0:
        post.append(f"fade=t=in:st=0:d={float(s['fade_in']):.3f}")
    if float(s.get("fade_out", 0)) > 0:
        fo = float(s["fade_out"])
        post.append(f"fade=t=out:st={dur - fo:.3f}:d={fo:.3f}")
    post += ["format=yuv420p"]
    chains.append(f"[{last}]{','.join(post)}[v]")
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(chains), "-map", "[v]",
           "-frames:v", str(n_frames), "-r", str(fps), "-c:v", "libx264", "-preset", "medium", "-crf", "14",
           "-pix_fmt", "yuv420p", "-an", str(out)]
    run(cmd)
    if tmp.exists():
        shutil.rmtree(tmp)
    return out


# ---------------------------------------------------------------- sound

def sound_events(shots: list[Shot], sounds: list[dict]) -> list[dict]:
    ev = []
    for sh in shots:
        g = float(sh.spec.get("audio", 0.0))
        if g > 0 and "src" in sh.spec:
            # the shot's sound: its clip's own, or another take of the same moment (`audio_src`, from
            # `audio_from`): the game's sound effects alone, filmed with the music silent (T622)
            p = resolve(sh.spec.get("audio_src", sh.spec["src"]))
            if probe(p)["audio"]:
                ev.append({"path": p, "at": sh.start, "from": float(sh.spec.get("audio_from", sh.spec.get("from", 0.0))),
                           "dur": sh.dur - float(sh.spec.get("hold", 0.0)), "gain": g, "fade_in": float(sh.spec.get("audio_fade_in", 0.03)),
                           "fade_out": float(sh.spec.get("audio_fade_out", 0.05)), "duck": None, "name": f"shot{sh.index}"})
    for i, s in enumerate(sounds):
        p = resolve(s["src"])
        at = anchor(s["at"], shots)
        dur = s.get("dur")
        if dur is None and "until" in s:
            dur = anchor(s["until"], shots) - at
        if dur is None:
            dur = probe(p)["duration"] - float(s.get("from", 0.0))
        ev.append({"path": p, "at": at, "from": float(s.get("from", 0.0)), "dur": float(dur),
                   "gain": float(s.get("gain", 1.0)), "fade_in": float(s.get("fade_in", 0.01)),
                   "fade_out": float(s.get("fade_out", 0.05)), "duck": s.get("duck"),
                   "name": s.get("name", f"sound{i}"), "loop": s.get("loop")})
    return ev


def decode(path: Path, start: float, dur: float) -> np.ndarray:
    """`dur` seconds of `path` from `start`, as float32 stereo at RATE (zero-padded)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
                        "-vn", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
    if r.returncode:
        sys.exit(f"trailer: cannot decode {path}: {r.stderr.decode()[-500:]}")
    a = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)
    n = int(round(dur * RATE))
    return np.pad(a, ((0, max(0, n - len(a))), (0, 0)))[:n].copy()


def decode_looped(path: Path, start: float, dur: float, loop) -> np.ndarray:
    """Like decode, but a looping cue goes on past its take: `loop` = [a, b] in source
    seconds (b - a = one loop period, both on bar lines) plays up to b, then a..b again
    and again, with a 10 ms crossfade at each jump; a single number is the period, ending
    at the take's end."""
    end = probe(path)["duration"]
    a, b = (float(loop[0]), float(loop[1])) if isinstance(loop, (list, tuple)) else (end - float(loop), end)
    if start + dur <= b:
        return decode(path, start, dur)
    n, x = int(round(dur * RATE)), int(0.01 * RATE)
    head = decode(path, start, b - start + 0.01) if start < b else np.zeros((x, 2), np.float32)
    period = decode(path, a, b - a + 0.01)            # each piece carries 10 ms past its jump for the fade
    ramp = np.linspace(0, 1, x, dtype=np.float32)[:, None]
    out = head
    while len(out) - x < n:
        tail, nxt = out[-x:], period
        mixed = tail * (1 - ramp) + nxt[:x] * ramp
        out = np.concatenate([out[:-x], mixed, nxt[x:]])
    return out[:n].copy()


def mix(events: list[dict], total: float, out_wav: Path) -> None:
    """Every event decoded on its own, gained, faded, ducked and summed (numpy:
    ffmpeg 9's adelay+amix dropped the delayed mp4 inputs)."""
    n_total = int(round(total * RATE))
    bus = np.zeros((n_total, 2), np.float32)
    t = np.arange(n_total, dtype=np.float32) / RATE
    ducks = [(e["at"], e["at"] + e["dur"], float(e["duck"]), e["name"]) for e in events if e["duck"] is not None]
    for e in events:
        a = (decode_looped(e["path"], e["from"], e["dur"], e["loop"]) if e.get("loop")
             else decode(e["path"], e["from"], e["dur"])) * e["gain"]
        n = len(a)
        if e["fade_in"] > 0:
            k = min(n, int(e["fade_in"] * RATE))
            a[:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
        if e["fade_out"] > 0:
            k = min(n, int(e["fade_out"] * RATE))
            a[n - k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
        i0 = int(round(e["at"] * RATE))
        i1 = min(n_total, i0 + n)
        if i1 <= i0:
            continue
        seg = a[: i1 - i0]
        tt = t[i0:i1]
        for a0, b0, g, name in ducks:
            if name == e["name"]:
                continue
            r = 0.12
            env = np.clip(np.minimum((tt - (a0 - r)) / r, ((b0 + r) - tt) / r), 0, 1)
            seg = seg * (1 - (1 - g) * env)[:, None]
        bus[i0:i1] += seg
    peak = float(np.abs(bus).max()) if len(bus) else 0.0
    if peak > 0.9:                       # headroom before 16-bit: the final gain stage puts the level back
        bus *= 0.9 / peak
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(bus, -1, 1) * 32767).astype("<i2").tobytes())


def loudness(path: Path) -> dict:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
                        "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    return json.loads(m.group(0)) if m else {}


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("edl", nargs="?", default=str(ROOT / "mod/trailer/release.toml"))
    ap.add_argument("--out", help="output folder (default out/<branch>/trailer)")
    ap.add_argument("--only", type=int, nargs="*", help="render just these shot segments (no mix)")
    ap.add_argument("--list", action="store_true", help="print the timeline and stop")
    a = ap.parse_args()
    edl = Path(a.edl)
    data, shots, sounds = load(edl)
    opts = data.get("output", {})
    FRAME_DEFAULTS.update({k: opts[k] for k in ("frame", "battle_crop") if k in opts})
    fps = int(opts.get("fps", 30))
    name = opts.get("name", edl.stem)
    out_dir = Path(a.out) if a.out else config.OUT / channel() / "trailer"
    seg_dir = out_dir / "segments" / name
    seg_dir.mkdir(parents=True, exist_ok=True)
    total = sum(s.dur for s in shots)
    if a.list:
        for s in shots:
            what = s.spec.get("src") or ("card: " + str(s.spec.get("card", ""))[:40]) or "black"
            print(f"{s.start:7.2f} {s.dur:5.2f} {s.label or '':14} {what}")
        print(f"total {total:.2f} s")
        return
    todo = [s for s in shots if not a.only or s.index in a.only]
    segs = []
    for s in todo:
        p = segment(s, seg_dir, fps)
        segs.append(p)
        print(f"  shot {s.index:3d} {s.start:6.2f}+{s.dur:4.2f} -> {p.name}", flush=True)
    if a.only:
        return
    listing = seg_dir / "concat.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in segs))
    video = out_dir / f"{name}.video.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(video)])
    wav = out_dir / f"{name}.mix.wav"
    mix(sound_events(shots, sounds), total, wav)
    target = float(opts.get("lufs", -14.0))
    meas = loudness(wav)
    gain = target - float(meas.get("input_i", target)) if meas else 0.0
    final = out_dir / f"{name}.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(wav), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(opts.get("crf", 19)), "-pix_fmt", "yuv420p",
         "-af", f"volume={gain:.2f}dB,alimiter=limit=0.70:level=false",
         "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-movflags", "+faststart", "-shortest", str(final)])
    after = loudness(final)
    report = {"edl": str(edl), "shots": len(shots), "duration": round(total, 3), "video": str(final),
              "loudness_before": meas.get("input_i"), "gain_db": round(gain, 2),
              "loudness": after.get("input_i"), "true_peak": after.get("input_tp")}
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=1))
    if opts.get("publish") and not a.out:
        pub = Path(opts["publish"].format(OUT=config.OUT, out=config.OUT / channel(), work=config.WORK))
        pub.mkdir(parents=True, exist_ok=True)
        for f in (final, out_dir / f"{name}.json"):
            shutil.copy2(f, pub / f.name)
        report["published"] = str(pub / final.name)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

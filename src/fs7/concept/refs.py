"""Reference images for a brief: structure guides made from T094's templates,
FF7 movie frames for keyframes and style frames, T060 references, approved
sheets.

FF7's models go in as **grey maquettes**: the template's model layer
(turnaround-model.png), desaturated and laid out the way the sheet should be,
at one scale. The image model then copies layout, pose, proportions and
camera from them and invents everything else from the brief, so FF7's hair,
faces, costumes and colours stay out of our designs. The prepared images are
kept next to the candidates (`refs/`), named by content, so every record
points at exactly what was sent.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .. import config

PAPER = (232, 232, 228)
FRAME = (200, 200, 196)


def rel(path: Path) -> str:
    """A path as records keep it: relative to $FS7_WORK (templates/…, art/…) or the repo (references/…)."""
    for root in (config.WORK, config.ROOT):
        try:
            return Path(path).relative_to(root).as_posix()
        except ValueError:
            pass
        try:
            return Path(path).resolve().relative_to(root.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    return str(path)


@dataclass(frozen=True)
class Ref:
    path: Path
    role: str                   # what the image model is told to take from it
    sources: tuple[str, ...] = ()   # what a prepared guide was made from (template files, a movie)

    def record(self) -> dict:
        return {"path": rel(self.path), "role": self.role, "from": list(self.sources)}


class RefError(RuntimeError):
    pass


def _template_folder(key: str) -> Path:
    from .. import templates
    return templates.folder(key)


def template_facts(key: str) -> dict:
    try:
        return json.loads((_template_folder(key) / "index.json").read_text()).get("facts", {})
    except (OSError, ValueError, KeyError):
        return {}


def rig_views(key: str) -> list[Image.Image]:
    """The template's four rest-pose views (front, three-quarter, side, back) as
    RGBA crops from turnaround-model.png, all at the template's one scale."""
    path = _template_folder(key) / "turnaround-model.png"
    if not path.exists():
        raise RefError(f"template {key}: no turnaround-model.png (run `uv run fs7 template {key}`)")
    im = Image.open(path).convert("RGBA")
    w = im.width // 4
    out = []
    for i in range(4):
        panel = im.crop((i * w, 0, (i + 1) * w, im.height))
        box = panel.getbbox()
        out.append(panel.crop(box) if box else panel)
    return out


def maquette(im: Image.Image) -> Image.Image:
    """Grey clay: shading kept, FF7's colours gone."""
    a = im.getchannel("A")
    g = ImageOps.autocontrast(im.convert("L"), cutoff=1)
    g = g.point(lambda v: int(70 + v * 0.62))              # mid greys: form reads, nothing is black
    out = Image.merge("RGBA", (g, g, g, a))
    return out


def blank_head(fig: Image.Image, heads: float | None) -> Image.Image:
    """Replace the head (the top 1/heads of a humanoid figure) by a plain grey
    oval: the maquette keeps its height and head size but loses the template's
    hairstyle (spikes, a braid and bow), which models otherwise copy."""
    if not heads or heads < 1.5:
        return fig
    fig = fig.copy()
    hp = fig.height / heads
    a = fig.getchannel("A")
    face = a.crop((0, int(hp * 0.45), fig.width, int(hp * 0.95))).getbbox()
    if not face:
        return fig
    cx = (face[0] + face[2]) / 2
    half = max(4.0, min((face[2] - face[0]) / 2, hp * 0.42))
    d = ImageDraw.Draw(fig)
    x0, x1 = int(cx - 2.2 * half), int(cx + 2.2 * half)
    d.rectangle((x0, 0, x1, int(hp * 0.98)), fill=(0, 0, 0, 0))        # hair and head out (the held prop may lose a tip)
    d.ellipse((cx - half, hp * 0.08, cx + half, hp * 1.02), fill=(150, 150, 150, 255), outline=(110, 110, 110, 255),
              width=max(1, int(hp / 40)))
    return fig


def _fit(im: Image.Image, scale: float) -> Image.Image:
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)


def _row(canvas: Image.Image, figures: list[Image.Image], box: tuple[int, int, int, int]) -> None:
    """Place figures side by side in box, feet on the box's floor, evenly spaced."""
    x0, y0, x1, y1 = box
    slot = (x1 - x0) / max(1, len(figures))
    for i, f in enumerate(figures):
        cx = x0 + slot * (i + 0.5)
        canvas.alpha_composite(f, (int(cx - f.width / 2), int(y1 - f.height)))


def _common_scale(figs: list[Image.Image], box_w: int, box_h: int, gap: float = 0.9) -> float:
    tallest = max(f.height for f in figs)
    widest = max(f.width for f in figs)
    return min(box_h * gap / tallest, (box_w / len(figs)) * gap / widest)


def character_layout(battle: str | None, field: str | None, size: tuple[int, int]) -> Image.Image:
    """Model-sheet guide: the battle model's four views across the top half;
    the field model's four views bottom left; six empty frames bottom right
    (a three-by-two grid) for expression heads. With no battle model (an NPC
    who never fights) the field model takes the top half and the bottom left
    stays empty."""
    W, H = size
    c = Image.new("RGBA", size, PAPER + (255,))
    top = (24, 12, W - 24, int(H * 0.54))
    if battle is None:
        battle, field = field, None
    views = [blank_head(maquette(v), template_facts(battle).get("heads")) for v in rig_views(battle)]
    s = _common_scale(views, top[2] - top[0], top[3] - top[1])
    _row(c, [_fit(v, s) for v in views], top)
    y0, y1 = int(H * 0.58), H - 12
    split = int(W * 0.60)
    if field:
        fv = [blank_head(maquette(v), template_facts(field).get("heads")) for v in rig_views(field)]
        fs = _common_scale(fv, split - 24, y1 - y0)
        _row(c, [_fit(v, fs) for v in fv], (24, y0, split, y1))
    d = ImageDraw.Draw(c)
    gap = 12
    side = min((W - 24 - split - 2 * gap) // 3, (y1 - y0 - gap) // 2)
    for r in range(2):
        for k in range(3):
            x = split + k * (side + gap)
            y = y0 + r * (side + gap)
            d.rounded_rectangle((x, y, x + side, y + side), radius=10, outline=FRAME, width=3)
    return c


def creature_layout(key: str, size: tuple[int, int], bottom: bool = True) -> Image.Image:
    """Boss / summon guide: four views across the top (all of it when not
    `bottom`), the rest left free for the poses the prompt asks for."""
    W, H = size
    c = Image.new("RGBA", size, PAPER + (255,))
    top = (24, 16, W - 24, int(H * (0.66 if bottom else 0.96)))
    views = [maquette(v) for v in rig_views(key)]
    s = _common_scale(views, top[2] - top[0], top[3] - top[1])
    _row(c, [_fit(v, s) for v in views], top)
    if bottom:
        d = ImageDraw.Draw(c)
        y0, y1 = int(H * 0.70), H - 16
        third = (W - 48) // 3
        for i in range(3):
            d.rounded_rectangle((24 + i * third + 8, y0, 24 + (i + 1) * third - 8, y1), radius=12, outline=FRAME,
                                width=3)
    return c


def lineup_layout(battle: list[str], field: list[str | None], size: tuple[int, int]) -> Image.Image:
    """Style line-up guide: each character's battle model (three-quarter view)
    side by side at one scale across the top, the field models below."""
    W, H = size
    c = Image.new("RGBA", size, PAPER + (255,))
    top = (24, 16, W - 24, int(H * 0.66))
    figs = []
    for k in battle:
        v = rig_views(k)[1]
        hu = template_facts(k).get("height_units") or v.height
        figs.append((blank_head(maquette(v), template_facts(k).get("heads")), v.height / hu))
    figs = [_fit(f, 1.0 / per) for f, per in figs]         # every figure in game units (1 px = 1 unit)
    s = _common_scale(figs, top[2] - top[0], top[3] - top[1])
    _row(c, [_fit(f, s) for f in figs], top)
    fl = [blank_head(maquette(rig_views(k)[0]), template_facts(k).get("heads")) for k in field if k]
    if fl:
        fs = _common_scale(fl, W - 48, int(H * 0.30) - 24)
        _row(c, [_fit(f, fs) for f in fl], (24, int(H * 0.70), W - 24, H - 16))
    return c


def shot_info(name: str, shot: int | None) -> dict | None:
    """The extraction's entry for a shot ($FS7_WORK/movies/<NAME>/info.json `shots`: first, last, frames,
    seconds) with the movie's fps and kind added, or None when the extraction isn't there."""
    try:
        info = json.loads((config.WORK / "movies" / name / "info.json").read_text())
    except (OSError, ValueError):
        return None
    for s in info.get("shots") or []:
        if s.get("shot") == (shot or 1):
            return {**s, "fps": info.get("fps") or 15, "kind": info.get("kind", "")}
    return None


def _grab(name: str, seconds: float) -> Image.Image:
    """The movie's frame at `seconds` (the first frame whose time is at or after it), from the mp4."""
    mp4 = config.WORK / "movies" / name / f"{name}.mp4"
    if not mp4.exists():
        raise RefError(f"movie {name}: {mp4} missing (uv run fs7 movie extract {name})")
    png = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0.0, seconds):.4f}", "-i", str(mp4),
                          "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, check=True).stdout
    if not png:
        raise RefError(f"movie {name}: no frame at {seconds:.2f} s")
    return Image.open(io.BytesIO(png)).convert("RGB")


def frame_number(spec: float | str | None, fps: float = 15) -> int | None:
    """A brief's frame = value as a frame number: "f693" -> 693, 46.2 (seconds) -> 693."""
    if spec is None:
        return None
    if isinstance(spec, str):
        return int(spec.strip().lstrip("f"))
    return int(round(float(spec) * fps))


def movie_frame(name: str, second: float | str | None, shot: int | None = None, last: bool = False) -> Image.Image:
    """A frame of FF7's movie: the one a brief's `frame =` names (seconds into the movie, or "f693"), else the
    shot's first frame (`last`: its last frame) from the extraction ($FS7_WORK/movies/<NAME>/)."""
    root = config.WORK / "movies" / name
    info = shot_info(name, shot)
    fps = (info or {}).get("fps") or 15
    if second is not None:
        n = frame_number(second, fps)
        if info and not info["first"] <= n <= info["last"]:
            raise RefError(f"movie {name}: frame {second!r} (f{n}) is outside shot {shot or 1} "
                           f"(f{info['first']}-{info['last']})")
        return _grab(name, (n - 0.5) / fps)            # seeking half a frame early lands exactly on frame n
    if info is not None:
        n = info["last"] if last else info["first"]
        png = root / "shots" / f"{n:04d}.png"
        if png.exists() and not last:
            return Image.open(png).convert("RGB")
        return _grab(name, (n - 0.5) / fps)
    if last:
        raise RefError(f"movie {name}: no info.json, so no last frame for shot {shot or 1}")
    shots = sorted((root / "shots").glob("*.png"))
    if not shots:
        raise RefError(f"movie {name}: no extracted shots")
    i = max(0, (shot or 1) - 1)
    return Image.open(shots[min(i, len(shots) - 1)]).convert("RGB")


# A frame with nothing to restyle: FF7 fades up from black and opens on a star field (KF-1, T128). Measured on
# the extraction: FUNERAL 1 and four more first frames are black (no pixel over 40); OPENINGE 1's stars have a
# mean luma of 1.2 with 0.24 % of the pixels over 40; the darkest real first frames (BIKEGET 9 and 13, ENDING01 2,
# RCKTHIT2 2's planet rim) have a mean of 8.5 to 22 with 2.2 % or more of their pixels over 40.
STARS_MEAN = 16.0
STARS_LIT = 0.015          # share of pixels brighter than 40 under which a dark frame is a star field


def empty_frame(im: Image.Image) -> str | None:
    """'black' or 'a star field' when a frame shows nothing to restyle, else None."""
    hist = im.convert("L").histogram()
    total = sum(hist) or 1
    lit = sum(hist[41:]) / total
    if lit == 0:
        return "black"
    mean = sum(i * c for i, c in enumerate(hist)) / total
    if mean <= STARS_MEAN and lit < STARS_LIT:
        return "a star field"
    return None


def save(im: Image.Image, folder: Path, stem: str) -> Path:
    """Save a prepared reference under folder/refs/, named by content."""
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG", optimize=True)
    data = buf.getvalue()
    folder = folder / "refs"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{stem}-{hashlib.sha1(data).hexdigest()[:10]}.png"
    if not p.exists():
        p.write_bytes(data)
    return p

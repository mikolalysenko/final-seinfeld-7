"""Putting renders on paper: labelled grids, side-by-side pairs, GIF and MP4
clips, the stats card."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = (225, 228, 235)
DIM = (140, 146, 160)
OK, WARN, BAD = (120, 210, 120), (240, 190, 70), (255, 90, 90)
PAPER = (18, 20, 26)


def font(size: int = 12):
    try:
        return ImageFont.load_default(size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


def label(img: Image.Image, text: str, size: int = 11, color=INK) -> Image.Image:
    """`img` with a caption strip on top."""
    f = font(size)
    h = size + 6
    out = Image.new("RGB", (img.width, img.height + h), PAPER)
    out.paste(img, (0, h))
    ImageDraw.Draw(out).text((4, 2), text, fill=color, font=f)
    return out


def grid(images: list[Image.Image], cols: int, labels: list[str] | None = None, pad: int = 2) -> Image.Image:
    if labels:
        images = [label(im, t) for im, t in zip(images, labels)]
    if not images:
        return Image.new("RGB", (1, 1), PAPER)
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (cols * (w + pad) - pad, rows * (h + pad) - pad), PAPER)
    for k, im in enumerate(images):
        out.paste(im, ((k % cols) * (w + pad), (k // cols) * (h + pad)))
    return out


def beside(*images: Image.Image, pad: int = 4) -> Image.Image:
    w = sum(i.width for i in images) + pad * (len(images) - 1)
    h = max(i.height for i in images)
    out = Image.new("RGB", (w, h), PAPER)
    x = 0
    for im in images:
        out.paste(im, (x, 0))
        x += im.width + pad
    return out


def stack(*images: Image.Image, pad: int = 4) -> Image.Image:
    w = max(i.width for i in images)
    h = sum(i.height for i in images) + pad * (len(images) - 1)
    out = Image.new("RGB", (w, h), PAPER)
    y = 0
    for im in images:
        out.paste(im, (0, y))
        y += im.height + pad
    return out


def scaled(img: Image.Image, k: int) -> Image.Image:
    return img if k == 1 else img.resize((img.width * k, img.height * k), Image.NEAREST)


def write_gif(frames: list[Image.Image], path: Path, fps: float) -> Path:
    """Looping GIF; one shared palette (PS1 renders have few colours)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        return path
    pal = frames[len(frames) // 2].quantize(255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=max(20, round(1000 / fps)), loop=0,
              optimize=False, disposal=1)
    return path


def write_mp4(frames: list[Image.Image], path: Path, fps: float) -> Path | None:
    """H.264 through ffmpeg (None when ffmpeg is missing)."""
    exe = shutil.which("ffmpeg")
    if exe is None or not frames:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    w2, h2 = w - w % 2, h - h % 2
    p = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", f"{fps:g}", "-i", "-", "-vf", f"crop={w2}:{h2}:0:0", "-pix_fmt", "yuv420p",
                          "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.convert("RGB").tobytes())
    p.stdin.close()
    if p.wait():
        return None
    return path


def card(lines: list[tuple[str, tuple]], width: int = 520, title: str = "", picture: Image.Image | None = None
         ) -> Image.Image:
    """A text card: (text, colour) lines, optional picture on the left."""
    f = font(12)
    ft = font(15)
    lh = 16
    h = 12 + (22 if title else 0) + lh * len(lines) + 8
    left = picture.width + 8 if picture is not None else 0
    out = Image.new("RGB", (left + width, max(h, picture.height if picture is not None else 0)), PAPER)
    if picture is not None:
        out.paste(picture, (0, 0))
    d = ImageDraw.Draw(out)
    y = 8
    if title:
        d.text((left + 8, y), title, fill=INK, font=ft)
        y += 22
    for text, color in lines:
        d.text((left + 8, y), text, fill=color, font=f)
        y += lh
    return out


def union_box(images: list[Image.Image], margin: int = 6, aspect: float = 4 / 3) -> tuple[int, int, int, int] | None:
    """The box (with `margin` and the given aspect) around every image's
    info["bbox"], inside the image."""
    boxes = [im.info["bbox"] for im in images if "bbox" in im.info]
    if not boxes:
        return None
    w, h = images[0].size
    x0 = min(b[0] for b in boxes) - margin
    y0 = min(b[1] for b in boxes) - margin
    x1 = max(b[2] for b in boxes) + margin
    y1 = max(b[3] for b in boxes) + margin
    bw, bh = x1 - x0, y1 - y0
    if bw / bh < aspect:
        grow = bh * aspect - bw
        x0, x1 = x0 - grow / 2, x1 + grow / 2
    else:
        grow = bw / aspect - bh
        y0, y1 = y0 - grow / 2, y1 + grow / 2
    bw, bh = min(x1 - x0, w), min(y1 - y0, h)
    x0 = min(max(0, x0), w - bw)
    y0 = min(max(0, y0), h - bh)
    return int(x0), int(y0), int(x0 + bw), int(y0 + bh)


def thumbs(images: list[Image.Image], size=(160, 120)) -> list[Image.Image]:
    """The same crop (around the model in all of them) of every image, resized."""
    box = union_box(images, aspect=size[0] / size[1])
    return [(im.crop(box) if box else im).resize(size, Image.NEAREST) for im in images]

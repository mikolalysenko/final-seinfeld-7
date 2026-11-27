"""A clean plate for a previs shot (T197): FF7's frames with its people removed, as a video
the spec's [plate] source can name.

    uv run python tools/cast3d/clean_plate.py MOVIE SHOT KEYDIR OUT.mp4

KEYDIR holds clean keyframes cNNN.png: FF7 frames NNN with the people edited out (edit.py on
the Steam PC). Each frame of the shot keeps FF7's pixels outside the spec's erase boxes; inside,
it takes the two nearest keyframes, each aligned to the frame by phase correlation on the
untouched background (the camera moves), crossfaded by distance, with feathered edges.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from fs7 import config, movie as mv
from fs7.previs import spec as sp
from fs7.previs.cli import load_movie
from fs7.previs.render import erase_mask
from fs7.previs.spec import shot_frames

name, shot, keydir, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
spec = sp.load(sp.spec_path(config.MOD, name, shot))
movie, _ = load_movie(name)
W, H = movie.width, movie.height
keys = {int(p.stem[1:]): np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)).astype(np.float32)
        for p in sorted(keydir.glob("c*.png"))}
kf = sorted(keys)


def gray(a):
    return a.mean(-1)


def shift(frame, key, mask):
    """(dy, dx) that moves `key` onto `frame`, from phase correlation outside the mask."""
    if mask.all():
        return 0, 0               # nothing of FF7 left to align on: the key stands as it is
    f = gray(frame).copy()
    k = gray(key).copy()
    f[mask] = f[~mask].mean()
    k[mask] = k[~mask].mean()
    win = np.outer(np.hanning(H), np.hanning(W))
    F = np.fft.fft2(f * win)
    K = np.fft.fft2(k * win)
    r = F * np.conj(K)
    r /= np.maximum(np.abs(r), 1e-9)
    c = np.fft.ifft2(r).real
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    dy = dy - H if dy > H // 2 else dy
    dx = dx - W if dx > W // 2 else dx
    return int(dy), int(dx)


def moved(key, dy, dx):
    out = np.roll(key, (dy, dx), (0, 1))
    if dy > 0: out[:dy] = key[:1]
    if dy < 0: out[dy:] = key[-1:]
    if dx > 0: out[:, :dx] = key[:, :1]
    if dx < 0: out[:, dx:] = key[:, -1:]
    return out


frames = []
for n in shot_frames(spec):
    fr = movie.decode(movie.frames[n]).astype(np.float32)
    m = erase_mask(spec, n, (H, W))
    lo = max([k for k in kf if k <= n], default=kf[0])
    hi = min([k for k in kf if k >= n], default=kf[-1])
    t = 0.0 if hi == lo else (n - lo) / (hi - lo)
    fill = sum(w * moved(keys[k], *shift(fr, keys[k], m)) for k, w in ((lo, 1 - t), (hi, t)) if w > 0)
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))).astype(np.float32)[..., None] / 255
    frames.append((fr * (1 - soft) + fill * soft).clip(0, 255).astype(np.uint8))
out.parent.mkdir(parents=True, exist_ok=True)
mv.write_mp4(out, frames, W, H, crf=14)
print("plate", out, len(frames), "frames;", "keys", kf)

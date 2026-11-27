"""Measure how FF7's sky moves in PARASHOT shot 1 and write track.py (not a cut: `_` files are not).

    uv run python mod/movies/cine/PARASHOT/_track.py

Each frame is registered directly to the clean sky (sky.clean: the median of f0-96 with the
airship left out) as a similarity, x_f = (1 + a, -b; b, 1 + a) (x - c) + c + t about the
picture's centre c = (160, 112): Gauss-Newton on the square root of the red channel (the Meteor
and the moon carry the picture; the bright fire is tamed), blurred 6, 4 then 3 pixels so that
FF7's swirling fire does not count, on pixels the clean sky saw and that are not airship-coloured
in the frame, with Huber weights. Each frame starts from the last one's answer. No chaining, so
no drift: the moon drawn through the track stays on FF7's moon wherever it shows (f0-135).
The four numbers are then smoothed over 7 frames (the raw fits wander by a few tenths of a pixel).
"""
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sky  # noqa: E402

FIRST, LAST = 0, 164
C = np.array([160.0, 112.0])


def feature(a, blur):
    v = np.sqrt(np.maximum(a[..., 0], 0)) * 16
    return np.asarray(Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))).astype(np.float32)


def not_sky(a):
    """Airship-coloured, grown: left out of the fit."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = a.mean(-1)
    m = ((g > 0.66 * r) & (lum > 45) & ~((r > 80) & (g < 0.75 * r) & (b < 0.6 * g))) | ((b > 0.75 * g) & (lum > 35)) | (lum > 150)
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 127


def warp(p, x, y):
    a, b, tx, ty = p
    X, Y = x - C[0], y - C[1]
    return (1 + a) * X - b * Y + C[0] + tx, b * X + (1 + a) * Y + C[1] + ty


def register(i0, m0, i1, m1, p, iters=60):
    H, W = i0.shape
    yy, xx = np.mgrid[8:H - 8:2, 8:W - 8:2].astype(np.float32)
    keep = ~m0[yy.astype(int), xx.astype(int)]
    xx, yy = xx[keep], yy[keep]
    g1y, g1x = np.gradient(i1)
    ref = i0[yy.astype(int), xx.astype(int)]
    p = np.array(p, float)
    for _ in range(iters):
        x1, y1 = warp(p, xx, yy)
        ok = (x1 > 2) & (x1 < W - 3) & (y1 > 2) & (y1 < H - 3)
        ok &= ~m1[np.clip(y1, 0, H - 1).astype(int), np.clip(x1, 0, W - 1).astype(int)]
        e = sky.sample(i1, x1, y1) - ref
        gx, gy = sky.sample(g1x, x1, y1), sky.sample(g1y, x1, y1)
        X, Y = xx - C[0], yy - C[1]
        J = np.stack([gx * X + gy * Y, -gx * Y + gy * X, gx, gy], 1)
        s = np.median(np.abs(e[ok])) * 1.5 + 1e-3
        w = ok / np.maximum(1, np.abs(e) / s)
        dp = np.linalg.solve((J * w[:, None]).T @ J + np.diag([1e3, 1e3, 1e-2, 1e-2]), -(J * w[:, None]).T @ e)
        p += dp
        if np.abs(dp[2:]).max() < 0.005 and np.abs(dp[:2]).max() < 1e-5:
            break
    return p, float(np.median(np.abs(e[ok])))


def main():
    pic, seen = sky.clean()
    m0 = np.asarray(Image.fromarray((~seen * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 127
    raw, p = {}, np.zeros(4)
    for f in range(FIRST, LAST + 1):
        a = sky.ff7(f)
        m1 = not_sky(a)
        for blur in (6, 4, 3):
            p, err = register(feature(pic, blur), m0, feature(a, blur), m1, p)
        raw[f] = p.copy()
        print(f, np.round(p, 4), round(err, 2), flush=True)
    arr = np.array([raw[f] for f in range(FIRST, LAST + 1)])
    k = 3
    pad = np.concatenate([np.repeat(arr[:1], k, 0), arr, np.repeat(arr[-1:], k, 0)])
    sm = np.stack([pad[i:i + 2 * k + 1].mean(0) for i in range(len(arr))])
    rows = ",\n".join(f"    ({a:.5f}, {b:.5f}, {tx:.2f}, {ty:.2f})" for a, b, tx, ty in sm)
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.py")).read()
    head = src[:src.index("TRACK = [")]
    tail = src[src.index("]  # end TRACK"):]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.py"), "w") as fh:
        fh.write(head + "TRACK = [\n" + rows + ",\n" + tail)


if __name__ == "__main__":
    main()

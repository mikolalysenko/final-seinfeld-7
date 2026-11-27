"""Measure FF7's 2D camera move on the tank (JENOVA_E shot 9): for each frame f the similarity
x_f = s (x_ref - c) + c + t that carries reference-frame (f590) pixels onto frame f.
Pairwise Gauss-Newton registration (scale + shift) on high-passed luminance, chained."""
import json, subprocess, sys
import numpy as np
from PIL import Image, ImageFilter

src, out = sys.argv[1], sys.argv[2]
FIRST, LAST, REF = 500, 641, 590
W, H = 320, 224
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
vid = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)

def prep(a):
    im = Image.fromarray(a.astype(np.uint8))
    lo = np.asarray(im.filter(ImageFilter.GaussianBlur(8))).astype(np.float32)
    hi = np.asarray(im.filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)
    d = hi - lo
    return d / (np.sqrt(np.asarray(Image.fromarray(np.clip(d * d, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10))).astype(np.float32)) + 2.0)

def sample(img, x, y):
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0 = x.astype(int); y0 = y.astype(int); fx = x - x0; fy = y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy = W / 2, H / 2
wt = np.exp(-(((xx - 160) / 90) ** 2 + ((yy - 105) / 75) ** 2))          # the tank, in the middle

def register(a, b, p0=(0.0, 0.0, 0.0)):
    """(ds, tx, ty): a(x) ~ b((1+ds)(x-c)+c+t)."""
    ds, tx, ty = p0
    gy, gx = np.gradient(b)
    for _ in range(40):
        X = (1 + ds) * (xx - cx) + cx + tx; Y = (1 + ds) * (yy - cy) + cy + ty
        inside = (X > 1) & (X < W - 2) & (Y > 1) & (Y < H - 2)
        r = (sample(b, X, Y) - a) * inside
        bx, by = sample(gx, X, Y), sample(gy, X, Y)
        J = np.stack([bx * (xx - cx) + by * (yy - cy), bx, by], -1)
        w = (wt * inside)[..., None]
        A = (J * w).reshape(-1, 3).T @ J.reshape(-1, 3)
        g = (J * w).reshape(-1, 3).T @ r.reshape(-1)
        d = np.linalg.solve(A + np.eye(3) * 1e-6, g)
        ds -= d[0]; tx -= d[1]; ty -= d[2]
        if abs(d[0]) < 1e-5 and abs(d[1]) < 1e-3 and abs(d[2]) < 1e-3:
            break
    X = (1 + ds) * (xx - cx) + cx + tx; Y = (1 + ds) * (yy - cy) + cy + ty
    err = float(np.sqrt((((sample(b, X, Y) - a) ** 2) * wt).sum() / wt.sum()))
    return ds, tx, ty, err

P = {f: prep(vid[f]) for f in range(FIRST, LAST + 1)}
T = {REF: (1.0, 0.0, 0.0)}
errs = {}
# forward: ref -> later frames; backward: ref -> earlier frames. Chain: x_{f+1} = S_pair(x_f)
for step in (1, -1):
    f = REF
    while FIRST <= f + step <= LAST:
        ds, tx, ty, err = register(P[f], P[f + step])
        s0, t0x, t0y = T[f]
        s1 = (1 + ds) * s0
        T[f + step] = (s1, (1 + ds) * t0x + tx, (1 + ds) * t0y + ty)
        errs[f + step] = err
        f += step
json.dump({str(f): [round(float(v), 5) for v in T[f]] for f in sorted(T)}, open(out, "w"))
for f in sorted(T):
    if f % 6 == 0 or f in (FIRST, LAST):
        s, tx, ty = T[f]
        # where the reference plaque centre (160, 78) lands
        print(f, "s %.3f" % s, "t (%.1f, %.1f)" % (tx, ty), "plaque at (%.1f, %.1f)" % (s * (160 - cx) + cx + tx, s * (78 - cy) + cy + ty), "err %.3f" % errs.get(f, 0))

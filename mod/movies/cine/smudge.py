"""Smudging FF7's figures out of its frames, shared by the movies' plate functions (numpy only:
they run in fs7, not in Blender; `import smudge` from a cut folder's plate module). First
written for WH2E2 (its mist.py keeps its own copies); docs/FMV.md "What WH2E2 taught".

    mask = rounded(box, shape)                 a rounded box; a side on the picture's edge goes past it
    mask = polygon_mask(points, shape)
    fill = smudged(frame, mask)                inpaint + the frame's own grain from outside the mask
    img  = toned(src, ref, where)              src's mean and spread over `where` set to ref's
"""
import numpy as np


def rounded(box, shape, power=4.0):
    """A rounded box (a superellipse through its sides) as a bool mask; a side on the picture's
    edge goes well past it, so no rounded corner leaves a sliver of the figure there."""
    x0, y0, x1, y1 = box
    if x0 <= 1: x0 = -0.6 * (x1 - x0) - 40
    if y0 <= 1: y0 = -0.6 * (y1 - y0) - 40
    if x1 >= shape[1] - 2: x1 = shape[1] + 0.6 * (x1 - x0) + 40
    if y1 >= shape[0] - 2: y1 = shape[0] + 0.6 * (y1 - y0) + 40
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 1), max((y1 - y0) / 2, 1)
    return (np.abs((xx - cx) / rx) ** power + np.abs((yy - cy) / ry) ** power) <= 1.0


def polygon_mask(pts, shape):
    from PIL import Image, ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.asarray(im) > 0


def _shifted(a, dx, fill=0.0):
    """`a` with pixel x taking the value of x + dx (no wrap: what comes from outside is `fill`)."""
    out = np.full_like(a, fill)
    w = a.shape[1]
    if abs(dx) >= w:
        return out
    if dx >= 0:
        out[:, :w - dx] = a[:, dx:]
    else:
        out[:, -dx:] = a[:, :w + dx]
    return out


def textured_fill(fr, m, fill, blur=5.0, amount=0.9):
    """`fill` (a smooth inpaint of mask `m`) with the frame's grain put back: the fine detail of
    FF7's frame beside the mask (left of it, then right, then further), moved over it. Only
    detail from outside the mask (grown, so the figure's edge is not copied) is used."""
    from PIL import Image, ImageFilter
    ys, xs = np.nonzero(m)
    if not len(xs):
        return fill
    w = int(xs.max() - xs.min() + 12)
    lowp = np.stack([np.asarray(Image.fromarray(np.clip(fr[..., i], 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(blur))).astype(np.float32) for i in range(3)], -1)
    hp = fr - lowp
    grown = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(13))) > 0
    ok = (~grown).astype(np.float32)
    detail = np.zeros_like(hp)
    have = np.zeros(m.shape, np.float32)
    for dx in (-w, w, -2 * w, 2 * w):
        d = _shifted(hp * ok[..., None], dx)
        v = _shifted(ok, dx)
        take = v * (1 - have)
        detail += d * take[..., None]
        have = np.maximum(have, v)
    return np.where(m[..., None], fill + detail * amount, fill)


def smudged(fr, m, feather=5.0, grain=0.9):
    """FF7's frame (float) with mask `m` filled from around it (push-pull inpaint) and the
    frame's own grain, feathered in."""
    from PIL import Image, ImageFilter
    from fs7.previs.render import inpaint
    if not m.any():
        return fr
    fill = textured_fill(fr, m, inpaint(np.clip(fr, 0, 255).astype(np.uint8), m).astype(np.float32), amount=grain)
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(7)).filter(
        ImageFilter.GaussianBlur(feather))).astype(np.float32)[..., None] / 255
    return fr * (1 - soft) + fill * soft


def toned(src, ref, where):
    """`src` with its mean and spread over `where` set to `ref`'s there (one gain, each channel
    its own mean)."""
    if where.sum() < 200:
        return src
    lum = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)
    gain = float(np.clip(lum(ref[where]).std() / max(lum(src[where]).std(), 1e-3), 0.6, 1.6))
    return np.clip((src - src[where].mean(0)) * gain + ref[where].mean(0), 0, 255)

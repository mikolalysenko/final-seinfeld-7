"""METEOFIX's plate and foreground (fs7's side).

The plate is FF7's frame with FF7's solid things (the rocks, the dark hull, the lightning) taken
out: what is left is FF7's space (black, stars) and its red glow and fire, and the holes are
filled from it (each channel blurred with the solid pixels left out, divided by the blurred
mask: a normalized convolution). The Package's hull and its debris are rendered over that, so
what shows of the fill is only red glow between the debris.

The foreground is FF7's blue lightning and the brightest of its fire, laid back over the render:
the lightning is blue over green by 40 and up, or near white with blue at least green (FF7's
rocks are lit cyan, green about as high as blue; its pale rocks are pinkish); the fire's streaks are bright orange to
yellow (red over 190, green over 90, blue under 0.6 green; FF7's red surface and the red-lit
hull have green under 60).
"""
import numpy as np


def _blur(a, r):
    """Gaussian blur of a float picture (separable, edges extended)."""
    n = max(1, int(3 * r))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / r) ** 2)
    k /= k.sum()
    a = np.pad(np.asarray(a, np.float32), n, mode="edge")
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, a).astype(np.float32)


def solid(a):
    """True where FF7's frame shows something solid or lightning (not space, glow or fire)."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = a.mean(-1)
    space = (lum < 26) | (g < 0.36 * r)
    return ~space


def fill(a, hole, r=14.0):
    keep = (~hole).astype(np.float32)
    w = _blur(keep, r)
    out = np.stack([_blur(a[..., k] * keep, r) for k in range(3)], -1) / np.maximum(w, 1e-3)[..., None]
    wide = np.stack([_blur(a[..., k] * keep, 4 * r) for k in range(3)], -1) / np.maximum(_blur(keep, 4 * r), 1e-3)[..., None]
    out = np.where((w < 0.05)[..., None], wide, out)          # big holes: from further off
    return np.where(hole[..., None], out, a)


def plate(f, ff7, cut):
    a = ff7(f)
    from PIL import Image, ImageFilter
    hole = solid(a)
    hole = np.asarray(Image.fromarray((hole * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 127
    return fill(a, hole)


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def lightning(a):
    """0-1: FF7's lightning. Blue over green, not over red: FF7's rocks are lit cyan (green
    about as high as blue) and keyed as whole rocks on blue over red; the bolts are blue
    against both. Near white with blue at least green: the bolts' cores and the column's foot.
    Pale (140 up) with blue over green by 10-22 and over red: the energy column's inside."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = a.mean(-1)
    blue = _smooth(b - g, 40, 70) * _smooth(b, 110, 160)
    white = _smooth(lum, 205, 240) * (b >= g)
    pale = _smooth(lum, 140, 190) * _smooth(b - g, 10, 22) * (b > r + 8)       # inside the column: pale, a little blue
    mask = np.maximum(np.maximum(blue, white), pale)
    return _bolts(mask, blue)


def _bolts(mask, blue):
    """Keep coherent energy strokes, not isolated pale fragments of FF7's old rocks.

    A component must reach a saturated blue core and occupy enough pixels to read as a
    bolt. White cores remain connected to their blue rim; white rock chips do not.
    """
    from PIL import Image, ImageFilter
    # One pixel joins antialiased gaps without connecting distant pieces of debris.
    active = np.asarray(Image.fromarray((mask > 0.15).astype(np.uint8) * 255)
                        .filter(ImageFilter.MaxFilter(3))) > 0
    seen = np.zeros(active.shape, bool)
    keep = np.zeros(active.shape, bool)
    h, w = active.shape
    for y, x in zip(*np.nonzero(active)):
        if seen[y, x]:
            continue
        todo, component = [(int(y), int(x))], []
        seen[y, x] = True
        strong, area = 0, 0
        while todo:
            yy, xx = todo.pop()
            component.append((yy, xx))
            strong += blue[yy, xx] > 0.5
            area += mask[yy, xx] > 0.15
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = yy + dy, xx + dx
                if 0 <= ny < h and 0 <= nx < w and active[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    todo.append((ny, nx))
        if strong >= 8 and area >= 60:
            yy, xx = zip(*component)
            keep[yy, xx] = True
    return mask * keep


def fire(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return _smooth(r, 175, 215) * _smooth(g, 80, 130) * (b < 0.62 * g)


def front(frame, f):
    """0-1 per pixel: FF7's lightning and bright fire, over the render."""
    a = np.asarray(frame, np.float32)
    m = np.maximum(lightning(a), fire(a))
    m = np.clip((_blur(m, 1.0) - 0.15) * 1.4, 0, 1)          # loose specks out, the bolts soft at their edges
    return m


# The pull-back (f272-371): FF7's Meteor in its fire, read off gridded frames: (frame, centre x,
# centre y, how far its fire reaches) in pixels. Plain numbers, so the cut (Blender's side) reads
# them too.
PULL = [(272, 175, 110, 200), (288, 185, 100, 150), (300, 206, 92, 120), (316, 228, 82, 100), (340, 228, 84, 88),
        (356, 230, 88, 74), (371, 229, 90, 62)]


def pull(f):
    """(x, y, reach) of FF7's Meteor in the pull-back at frame f."""
    for (a, *va), (b, *vb) in zip(PULL, PULL[1:]):
        if f <= b:
            t = max(0.0, (f - a) / (b - a))
            return [x + (y - x) * t for x, y in zip(va, vb)]
    return list(PULL[-1][1:])


def front_core(frame, f):
    """The pull-back's foreground: FF7's lightning over the Package's middle only (inside half
    its fire's reach), so FF7's blue Planet, which the fire passes over, is not laid over it."""
    a = np.asarray(frame, np.float32)
    x, y, reach = pull(f)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    core = np.clip((0.55 * reach - np.hypot(xx - x, yy - y)) / 6.0, 0, 1)
    m = np.clip((_blur(lightning(a), 1.0) - 0.15) * 1.4, 0, 1)
    return m * core


def discharge(frame, f):
    """Light from the broken surface and the debris against its red corona."""
    a = np.asarray(frame, np.float32)
    r, g, b = a.transpose(2, 0, 1)
    lum = a.mean(2)
    space = _smooth(r - 1.52*g, 12, 58) * _smooth(r-b, 12, 68)
    shadows = (1 - _smooth(lum, 9, 108)) * .71
    rim = _smooth(b - .79*r, 19, 92) * _smooth(g, 30, 135) * .63
    return np.maximum.reduce([front(a, f), space*.91, shadows, rim])


def orbit(frame, f):
    """The flaming arcs cross both the near rim and the receding fragments."""
    a = np.asarray(frame, np.float32)
    x, y, reach = pull(f)
    yy, xx = np.indices(a.shape[:2])
    outside = np.clip((np.hypot(xx-x, yy-y)/reach-.58)/.18, 0, 1)
    return np.maximum(discharge(a, f), outside)

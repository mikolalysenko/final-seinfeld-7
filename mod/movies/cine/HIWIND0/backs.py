"""HIWIND0's plate: FF7's frames with Cloud smudged out of a box built from his tracked hair
(common.HAIR): his spikes and arms reach about a hair's width either side of its middle, the
top of his head two-thirds of one above it, his body and legs two and a half below."""
import numpy as np


def box(f):
    import gang
    from common import HAIR
    x = gang.at_keys([(r[0], r[1]) for r in HAIR], f, smooth=False)
    y = gang.at_keys([(r[0], r[2]) for r in HAIR], f, smooth=False)
    w = gang.at_keys([(r[0], r[3]) for r in HAIR], f, smooth=False)
    return (x - 1.3 * w - 4, y - 1.0 * w - 4, x + 1.3 * w + 4, y + 2.6 * w + 4)


def cloud_mask(img, f):
    """Cloud inside his box, by colour: the purple of his clothes and the orange of his hair, and
    skin, boots and belt only where they touch those (his arms and legs), grown a few pixels."""
    from PIL import Image, ImageFilter
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    purple = (b > g + 14) & (r > g + 4) & (b > 45)
    hair = (r > 110) & (b < 90) & (r > 1.3 * g) & (g > 45)
    core = purple | hair
    grow = lambda k: np.asarray(Image.fromarray((core * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(k))) > 0
    skin = (r > 150) & (r > g + 25) & (g > b + 5) & grow(19)
    dark = (r + g + b < 200) & grow(27)
    m = core | skin | dark
    x0, y0, x1, y1 = (int(round(v)) for v in box(f))
    inside = np.zeros(m.shape, bool)
    inside[max(0, y0):min(224, y1 + 1), max(0, x0):min(320, x1 + 1)] = True
    m = m & inside
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(5))) > 0
    return m


def columns(img, m):
    """Each masked run of each column filled straight between the pixels just above and below it
    (one side only at the picture's edge): the tower's girders run up and down the picture, so
    they carry on through the hole instead of blurring into it."""
    out = img.copy()
    h = m.shape[0]
    for x in np.nonzero(m.any(0))[0]:
        col = m[:, x]
        y = 0
        while y < h:
            if not col[y]:
                y += 1
                continue
            y0 = y
            while y < h and col[y]:
                y += 1
            a = img[y0 - 1, x] if y0 > 0 else None
            b = img[y, x] if y < h else None
            a = b if a is None else a
            b = a if b is None else b
            t = ((np.arange(y0, y) - y0 + 1) / (y - y0 + 1))[:, None]
            out[y0:y, x] = a * (1 - t) + b * t
    return out


def smudged(f, ff7, cut):
    from PIL import Image, ImageFilter
    from fs7.previs.render import inpaint
    img = ff7(f)
    m = cloud_mask(img, f)
    if not m.any():
        return img
    fill = 0.6 * columns(img, m) + 0.4 * inpaint(img.astype(np.uint8), m).astype(np.float32)
    fill = np.asarray(Image.fromarray(np.clip(fill, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))).astype(np.float32)
    a = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32)[..., None] / 255
    return img * (1 - a) + fill * a

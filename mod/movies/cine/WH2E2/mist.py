"""Plate functions for WH2E2 (numpy only: they run in fs7, not in Blender).

`prayer`: FF7's frames of the prayer with its figure smudged out of the Lifestream mist: a box
keyed per frame over her (read off gridded frames), filled from the mist around it
(`previs.render.inpaint`), except the white glow at her hands, which is the light rising out of
her and stays. The shell and what is below its top edge are never touched.

`shell`: the white shell in front of her (and everything under its top edge, the branches
included), as a foreground matte: FF7's shell stays in front of Susan.
"""
import numpy as np

from gang import box_at

# FF7's figure in the prayer: (frame, x0, y0, x1, y1), 320x224 pixels, generous (her hair's
# spikes and ribbon reach out of the mist further than they seem)
PRAYER_BOX = [
    [124, 214, 0, 320, 30],
    [132, 190, 0, 320, 40],
    [140, 165, 0, 320, 70],
    [146, 150, 0, 300, 88],
    [152, 142, 0, 290, 98],
    [158, 134, 10, 284, 110],
    [170, 128, 20, 280, 120],
    [200, 122, 26, 278, 122],
    [224, 122, 26, 280, 136],
    [236, 108, 20, 284, 158],
    [244, 104, 24, 288, 200],
    [254, 108, 28, 290, 224],
    [266, 114, 32, 290, 224],
]


def _lum(img):
    return img[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def shell_matte(img, low=92):
    """1 where FF7's shell, or anything under its top edge, is: per column, from the first row
    of cream-white shell (bright, red at least as strong as blue) down to the bottom. The shell is
    only looked for under row `low` and in columns with a real run of it, so her face lit
    cream by the glow above it is not taken for shell."""
    from PIL import Image, ImageFilter
    f = img.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cream = (r > 195) & (g > 185) & (r - b > 6)
    cream[:low] = False
    m = Image.fromarray((cream * 255).astype(np.uint8))
    m = np.asarray(m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))) > 0   # closed: the shell's swirls filled
    out = np.zeros(m.shape, np.float32)
    run = np.zeros(m.shape, np.int32)           # cream rows from here down, unbroken
    for y in range(m.shape[0] - 1, -1, -1):
        run[y] = m[y] * ((run[y + 1] if y + 1 < m.shape[0] else 0) + 1)
    solid = run >= 16                           # the shell is a solid body; her lit hands are not
    cols = solid.any(0)
    top = np.where(cols, np.argmax(solid, 0), m.shape[0]).astype(np.float32)
    k = 4                                       # the top edge smoothed across columns (no spikes)
    pad = np.pad(top, k, mode="edge")
    top = np.array([np.median(pad[x:x + 2 * k + 1]) for x in range(len(top))])
    for x in range(m.shape[1]):
        if top[x] < m.shape[0]:
            out[int(top[x]):, x] = 1.0
    sm = Image.fromarray((out * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    return np.asarray(sm).astype(np.float32) / 255


SHELL_GONE = 232                 # from here FF7's camera has left the shell behind


def shell_low(f):
    """The highest row the shell's top edge can be at in frame f (it sinks as the camera tilts)."""
    return 92 if f < 200 else 120


def shell(frame, f):
    if f >= SHELL_GONE:
        return np.zeros(frame.shape[:2], np.float32)
    return shell_matte(frame, shell_low(f))


def rounded(box, shape, power=4.0):
    """A rounded box (a superellipse through the box's corners' insides) as a bool mask."""
    x0, y0, x1, y1 = box
    # a side on the picture's edge goes well past it, so no rounded corner leaves a sliver there
    if x0 <= 1: x0 = -0.6 * (x1 - x0) - 40
    if y0 <= 1: y0 = -0.6 * (y1 - y0) - 40
    if x1 >= shape[1] - 2: x1 = shape[1] + 0.6 * (x1 - x0) + 40
    if y1 >= shape[0] - 2: y1 = shape[0] + 0.6 * (y1 - y0) + 40
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 1), max((y1 - y0) / 2, 1)
    return (np.abs((xx - cx) / rx) ** power + np.abs((yy - cy) / ry) ** power) <= 1.0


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


def textured_fill(fr, m, fill, blur=5.0):
    """`fill` (a smooth inpaint of mask `m`) with the mist's grain put back: the fine detail of
    FF7's frame beside the box (to its left, or its right), moved over it. Only detail from
    outside the box (grown, so the figure's edge is not copied) is used."""
    from PIL import Image, ImageFilter
    ys, xs = np.nonzero(m)
    if not len(xs):
        return fill
    x0, x1 = xs.min(), xs.max()
    w = int(x1 - x0 + 12)
    lowp = np.stack([np.asarray(Image.fromarray(np.clip(fr[..., i], 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(blur))).astype(np.float32) for i in range(3)], -1)
    hp = fr - lowp
    grown = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(13))) > 0
    ok = (~grown).astype(np.float32)
    detail = np.zeros_like(hp)
    have = np.zeros(m.shape, np.float32)
    for dx in (-w, w, -2 * w, 2 * w):           # left of the box first, then right, then further
        d = _shifted(hp * ok[..., None], dx)
        v = _shifted(ok, dx)
        take = v * (1 - have)
        detail += d * take[..., None]
        have = np.maximum(have, v)
    return np.where(m[..., None], fill + detail * 0.9, fill)


# FF7's figure is gone into the mist from f268 (T354): from there the plate is FF7's own frame, so
# no smudged box is left standing in the mist after Susan has faded (she is gone at f268 too)
PRAYER_CLEAR = 268


def prayer(f, ff7, cut):
    from fs7.previs.render import inpaint
    from PIL import Image, ImageFilter
    fr = ff7(f)
    if f >= PRAYER_CLEAR:
        return fr.astype(np.float32)
    box = [int(round(v)) for v in box_at(PRAYER_BOX, f)]
    m = rounded(box, fr.shape[:2])
    front = (shell(fr, f) > 0.5)
    glow = (_lum(fr) > 235) & (fr[..., 2] - fr[..., 0] > 12)     # blue-white: the light, not her white ribbon
    glow = np.asarray(Image.fromarray((glow * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
    m &= ~front
    fill = inpaint(fr.astype(np.uint8), m | (glow & ~front)).astype(np.float32)
    fill = textured_fill(fr, m, fill)
    keep = (glow & ~front).astype(np.float32)
    keep = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32)[..., None] / 255
    fill = fill * (1 - keep) + fr * keep                    # the glow at her hands comes back
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(7)).filter(
        ImageFilter.GaussianBlur(5))).astype(np.float32)[..., None] / 255
    return fr * (1 - soft) + fill * soft


# FF7's figure in profile (f276-358): she crosses from the right to the left of the picture, and
# from f326 the camera rises behind her shoulders and hair
PROFILE_BOX = [
    [276, 230, 30, 320, 224],
    [288, 205, 20, 320, 224],
    [296, 180, 20, 320, 224],
    [304, 150, 16, 320, 224],
    [312, 110, 10, 320, 224],
    [316, 70, 4, 316, 224],
    [320, 44, 0, 312, 224],
    [328, 4, 0, 312, 224],
    [336, 0, 0, 310, 224],
    [346, 0, 0, 304, 224],
    [362, 0, 0, 304, 224],
]


def smudged(fr, box, keep_glow=False):
    """FF7's frame with a rounded box filled from the mist around it, grain put back."""
    from fs7.previs.render import inpaint
    from PIL import Image, ImageFilter
    m = rounded(box, fr.shape[:2], power=6.0)
    fill = textured_fill(fr, m, inpaint(fr.astype(np.uint8), m).astype(np.float32))
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(7)).filter(
        ImageFilter.GaussianBlur(5))).astype(np.float32)[..., None] / 255
    return fr * (1 - soft) + fill * soft


CLEAN_MIST = (268, 280)          # FF7's mist between the prayer and the profile, no figure in it
DISSOLVE = (352, 362)            # FF7 dissolves from her to the seal; she is gone by its f362


def clean_mist(f, ff7, start):
    """FF7's figure-free mist (CLEAN_MIST) played forward and back from frame `start` on."""
    a, b = CLEAN_MIST
    n = b - a
    k = (f - start) % (2 * n)
    return ff7(a + (k if k <= n else 2 * n - k))


def toned(src, ref, where):
    """`src` with its mean and spread over `where` set to `ref`'s there (one gain, each channel
    its own mean)."""
    if where.sum() < 200:
        return src
    lum = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)
    gain = float(np.clip(lum(ref[where]).std() / max(lum(src[where]).std(), 1e-3), 0.6, 1.6))
    return np.clip((src - src[where].mean(0)) * gain + ref[where].mean(0), 0, 255)


# Native head, shoulders and braid. Each row describes the leftmost hair,
# crown height, back of the head, ribbon height and outer tip of the braid.
PROFILE_EDGE = [
    (276, 252, 45, 336, 89, 366), (288, 211, 37, 307, 96, 338),
    (300, 169, 22, 281, 89, 310), (314, 109, 24, 222, 86, 267),
    (321, 57, 29, 174, 65, 243), (327, 43, 43, 148, 65, 224),
    (334, 19, 48, 124, 65, 206), (340, -19, 42, 98, 55, 218),
    (347, -65, 36, 70, 45, 214), (355, -91, 29, 43, 28, 208),
    (362, -122, 16, 23, 18, 198),
]


def profile(f, ff7, cut):
    """Reveal the moving masonry through the departing figure and then dissolve to the seal."""
    import cv2

    fr = ff7(f).astype(np.float32)
    y, x = np.indices(fr.shape[:2], dtype=np.float32)
    rows = np.array(PROFILE_EDGE)
    left, top, back, ribbon, tip = [np.interp(f, rows[:, 0], v) for v in rows.T[1:]]
    # The braid swings up in the last half of the pan. Its farthest point
    # moves above the ribbon; its lower plait continues below the picture.
    rise = np.interp(f, [315, 334, 346, 357], [0, 12, 75, 104])
    contour = [(left-8, top+4), (left+28, top-13), (back-18, top-7),
               (back+4, ribbon-8), (tip-8, ribbon-rise-12), (tip+12, ribbon-rise-12),
               (tip+14, ribbon+14), (tip-11, ribbon+61), (tip+13, 223),
               (left-9, 223), (left-9, top+77)]
    matte = polygon_mask(contour, y.shape).astype(np.float32)
    matte = cv2.GaussianBlur(cv2.dilate(matte, np.ones((9, 9), np.uint8)), (0, 0), 4)
    t = float(np.interp(f, [286, 321, 344], [0, .71, 1]))
    mist = toned(clean_mist(f, ff7, cut.first), fr, matte < .05)
    # Two unobstructed halves of the same wall. Before the pan she is on
    # the right; after it only the left side of the set is behind her braid.
    early = ff7(289 + (f % 6)).astype(np.float32)
    late = ff7(343 + (f % 7)).astype(np.float32)
    u = np.clip(40 + (x-70)*.72 + .46*(f-320), 6, 177)
    v = np.clip(y + np.interp(f, [284, 353], [2, -11]), 0, 223)
    left_wall = cv2.remap(early, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    u = np.clip(223 + (x-154)*.56 - .36*(f-334), 215, 314)
    right_wall = cv2.remap(late, u.astype(np.float32), y, cv2.INTER_LINEAR)
    join = np.clip((x-105)/60, 0, 1)[..., None]
    wall = left_wall*(1-join) + right_wall*join
    fill = mist*(1-t) + wall*t
    # The full-size seal appears only in the last dissolve. It meets its
    # native plate without freezing the blue current running across it.
    dissolve = np.clip((f-350)/12, 0, 1)
    if dissolve:
        seal = ff7(362+round(3*(1-dissolve))).astype(np.float32)
        weight = dissolve*dissolve*(3-2*dissolve)
        fill = fill*(1-weight) + seal*weight
    return fr + (fill-fr)*matte[..., None]


def veil(frame, f):
    """The blue fan and thin light bands that pass in front of Susan."""
    import cv2

    src = frame.astype(np.float32)
    blue = np.clip((src[..., 2]-src[..., 0]-12)/85, 0, 1)
    value = src[..., 1]*.55 + src[..., 2]*.45
    # Long bands survive this filter. The native face, ribbon and pink
    # jacket cannot contribute their shapes or colours to the foreground.
    along = cv2.GaussianBlur(value, (0, 0), sigmaX=13, sigmaY=1.2)
    broad = cv2.GaussianBlur(along, (0, 0), sigmaX=4, sigmaY=7)
    strength = np.clip((along-broad-1)/44, 0, .70)
    out = np.empty((*blue.shape, 4), np.float32)
    out[..., :3] = (174, 201, 255)
    out[..., 3] = strength*(.20+.57*cv2.GaussianBlur(blue, (0, 0), 6))
    return out


def polygon_mask(pts, shape):
    from PIL import Image, ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.asarray(im) > 0


def sword(f, ff7, cut):
    """f0-50: FF7's Masamune smudged out of the mist from far above the opener's guard down to
    the glass shell's rim (blade.band_polygon); inside the shell it stays (the opener goes over
    it there, half seen through the glass)."""
    import blade
    from fs7.previs.render import inpaint
    from PIL import Image, ImageFilter
    fr = ff7(f)
    rim = blade.line()[3]
    m = polygon_mask(blade.band_polygon(f, -900.0, rim - 6.0, extra_px=5.0), fr.shape[:2])
    if not m.any():
        return fr
    fill = textured_fill(fr, m, inpaint(fr.astype(np.uint8), m).astype(np.float32))
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(
        ImageFilter.GaussianBlur(2.5))).astype(np.float32)[..., None] / 255
    return fr * (1 - soft) + fill * soft


def scallop(frame, f):
    """The white scallop shell under the glass (f0-30), in front of the sword: everything blown
    to near white in big shapes in the lower part of the picture, closed over its rainbow streaks."""
    from PIL import Image, ImageFilter
    lum = _lum(frame)
    m = (lum > 222).astype(np.uint8) * 255
    m[:70] = 0
    im = Image.fromarray(m).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))   # streaks closed
    im = im.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))                   # specks gone
    return np.asarray(im.filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32) / 255

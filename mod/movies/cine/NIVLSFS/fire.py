"""NIVLSFS's plates and its foreground: all of it FF7's own fire.

FF7's figure is in the picture from f0 to about f250; after it the fire burns alone for
nineteen frames (f252-270) before the fade to black. Those frames are the clean source.

`wide`  the wide view's plate (f96-251): FF7's frame, with the column its figure stands in and
        the corner its sword trails across replaced by the clean fire (played forward and back),
        feathered. During FF7's dissolve from the close view (f96-109, and a few frames after
        while the last of it clears) the whole plate is the clean fire.
`flames` the wide view's foreground (the cut's "over"): the same clean fire laid back over the
        cast from his knees down, where it is bright, so he stands in the flames as FF7's
        figure does. Higher on him as he goes in.
`close` the close view's plate (f0-109): FF7's frame with its figure, which fills the right and
        the bottom of the picture, darkened to the night behind it and the fire kept.
"""
import numpy as np

import layout as L

_ff7 = {}                     # the plate function's FF7 accessor, for the foreground (same module instance)


def _lum(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _box(x0, y0, x1, y1, feather=12.0):
    """0-1 inside a box, soft over `feather` pixels inside its edges (not at the picture's own)."""
    y, x = np.mgrid[0:224, 0:320].astype(np.float32)
    big = 1e6
    d = np.minimum.reduce([x - x0 if x0 > 0 else x * 0 + big, x1 - x if x1 < 319 else x * 0 + big,
                           y - y0 if y0 > 0 else y * 0 + big, y1 - y if y1 < 223 else y * 0 + big])
    return _smooth(d / feather)


def clean_frame(f):
    """Which clean frame plays under frame f: forward and back through f252-270, phased so that
    f251 shows f253 on its way back down and FF7's own f252 follows it (no jump at the hand-back)."""
    n = L.CLEAN[1] - L.CLEAN[0]
    k = (L.CLEAN[0] - f) % (2 * n)
    return L.CLEAN[0] + (k if k <= n else 2 * n - k)


def _lerp(a, b, t):
    t = min(1.0, max(0.0, t))
    return a + (b - a) * t


# FF7's figure, read off gridded frames: (frame, left, right, top) of the box that holds it with its
# pauldrons, its hair as it swings round in the turn, and its arms; its sword trails to the bottom
# left from the turn on (SWORD: frame, left, top, right, bottom)
EXTENT = [(110, 100, 285, 10), (140, 100, 280, 10), (146, 78, 280, 8), (152, 82, 270, 10), (160, 98, 242, 18),
          (180, 108, 236, 28), (210, 110, 218, 38), (240, 118, 212, 42), (251, 118, 212, 42)]
SWORD = [(142, 0, 128, 180, 175), (165, 0, 128, 175, 223), (190, 20, 128, 170, 223), (251, 60, 128, 165, 223)]


def _keyed(keys, f):
    if f <= keys[0][0]:
        return keys[0][1:]
    for (fa, *a), (fb, *b) in zip(keys, keys[1:]):
        if f <= fb:
            t = (f - fa) / float(fb - fa)
            return tuple(_lerp(x, y, t) for x, y in zip(a, b))
    return keys[-1][1:]


def extent(f):
    return _keyed(EXTENT, f)


def box(f):
    """0-1: FF7's figure's box (`EXTENT`) at frame f, and its sword's corner from the turn on."""
    x0, x1, y0 = extent(f)
    m = _box(x0, y0, x1, 223, 14.0)
    if f >= L.TURN[0] + 2:
        m = np.maximum(m, _box(*_keyed(SWORD, f), 14.0) * min(1.0, (f - L.TURN[0] - 1) / 3.0))
    return m


def region(f):
    """0-1: where the wide plate is the clean fire at frame f: the figure's `box`, and all of the
    picture through FF7's dissolve."""
    m = box(f)
    if f < 124:                                     # FF7's dissolve, and its frames brightening after it (to f118)
        m = np.maximum(m, 1.0 - _smooth(np.float32((f - 117) / 7.0)))
    return m


def clean(f):
    """The clean fire that plays under frame f, toned to FF7's frame f outside the box (the
    clean frames are a little brighter than FF7's frames of the standing figure)."""
    ff7 = _ff7["get"]
    g = clean_frame(f)
    src = unspeck(g)
    ash = _smooth(np.float32((f - L.VANISH[0] - 2) / 13.0))    # FF7's ash comes back as the fire takes him
    if ash > 0:
        src = src * (1 - ash) + ff7(g) * ash
    if f < 110:                                     # FF7's frame is still the close view
        return src
    out = box(f) < 0.05
    g = float(np.clip(_lum(ff7(f))[out].mean() / max(_lum(src)[out].mean(), 1.0), 0.8, 1.1))
    return np.clip(src * g, 0, 255)


_unspecked = {}


def unspeck(g):
    """Clean frame g without the specks of ash FF7's figure leaves where it burned away: dark
    spots a few pixels across in bright fire are filled from round them (a closing); the big
    shapes of smoke are too big for it and stay."""
    if g not in _unspecked:
        from PIL import Image, ImageFilter
        a = _ff7["get"](g)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        shut = im.filter(ImageFilter.MaxFilter(17)).filter(ImageFilter.MinFilter(17)).filter(ImageFilter.GaussianBlur(3))
        b = np.asarray(shut).astype(np.float32)
        k = _smooth((_lum(b) - _lum(a) - 25.0) / 40.0) * _box(60, 64, 300, 223, 16.0)     # not the smoke up top
        k = np.asarray(Image.fromarray((k * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(
            ImageFilter.GaussianBlur(1.5))).astype(np.float32)[..., None] / 255
        _unspecked[g] = a * (1 - k) + b * k
    return _unspecked[g]


def wide(f, ff7, cut):
    _ff7["get"] = ff7
    m = region(f)[..., None]
    return ff7(f) * (1 - m) + clean(f) * m


def flame_line(f):
    """The picture row where the flames in front of him start: his knees while he stands, his
    waist by the time the fire takes him."""
    top, feet = L.rows(f)
    k = _lerp(0.30, 0.52, (f - L.WALK[0]) / float(L.VANISH[1] - L.WALK[0]))
    return feet - k * (feet - top)


def column(f):
    """0-1: the picture columns his body (coat, mailbag) takes at frame f, a little wider. The
    letter opener he drags reaches out of it toward us and stays in front of the flames."""
    half = 0.58 * L.ZOOM / L.depth(f)
    x = np.mgrid[0:224, 0:320][1].astype(np.float32)
    mid = 160.0 + L.SIDE * L.ZOOM
    return _smooth((half - np.abs(x - mid)) / 10.0)


def flames(frame, f):
    """The flames in front of him: the clean fire under him (the same frame the plate shows
    there), where it is bright, from the flame line down, across his own columns."""
    out = np.zeros((224, 320, 4), np.float32)
    if "get" not in _ff7:
        raise RuntimeError("fire:flames needs the wide plate (fire:wide) made first, in the same cut")
    from PIL import Image, ImageFilter
    src = clean(f)
    y = np.mgrid[0:224, 0:320][0].astype(np.float32)
    lum = _lum(src)
    soft = np.asarray(Image.fromarray(lum.astype(np.uint8)).filter(ImageFilter.GaussianBlur(5))).astype(np.float32)
    # Use the actual tongues that pass in front of the original hem, where
    # they are bright enough to be clean fire. Their rise and fall gives a
    # moving, irregular boundary across the coat and the letter-opener arm.
    raw = np.asarray(frame, np.float32)
    red, green, blue = raw.transpose(2,0,1)
    warm = _smooth((red-158)/69) * _smooth((green-65)/102) * _smooth((red-blue-18)/46)
    warm *= _smooth((f-110)/10)
    hot = np.maximum(lum, _lum(raw)*warm)
    # Hot ridges reach above the knee. The duller layer below gives the coat
    # a gradual smoke veil before the yellow cores obscure it completely.
    line = flame_line(f)
    ridge = _smooth((hot - 115 + 1.2*(lum-soft))/105)
    reach = _smooth((y-line+30+21*ridge)/56)
    veil = .24*_smooth((y-line+27)/62)
    a = (veil+(1-veil)*ridge*reach) * column(f)
    mix = (warm*reach)[:,:,None]
    out[..., :3] = src*(1-mix) + raw*mix
    out[..., 3] = a
    return out


# ---- the close view ---------------------------------------------------------------------------

def close(f, ff7, cut):
    from PIL import Image, ImageFilter
    g = f if f <= 95 else 190 - f                   # past f95 FF7 is dissolving: its last clean frames, backwards
    a = ff7(g)
    night = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(16))).astype(np.float32) * 0.22
    night[..., 2] *= 0.6
    m = figure(a)[..., None]
    return a * (1 - m) + night * m


def figure(a):
    """0-1: where FF7's figure is in a close frame. It fills the picture right of column 100 and
    under row 60, and nothing of it is as bright and yellow as the fire: its lit face is orange
    (green under 150), the flames beside its hair are yellow-white (green over 175)."""
    y, x = np.mgrid[0:224, 0:320].astype(np.float32)
    box = _box(100, 52, 319, 223, 14.0)
    fire = _smooth((a[..., 1] - 150.0) / 30.0) * (1 - _smooth((y - 150.0) / 20.0))     # nothing under row 160 is fire: his pauldron's studs are
    from PIL import Image, ImageFilter
    fire = np.asarray(Image.fromarray((fire * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(
        ImageFilter.GaussianBlur(1.5))).astype(np.float32) / 255
    return box * (1 - fire)

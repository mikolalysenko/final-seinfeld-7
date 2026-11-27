"""SOUTHMK's plate functions (`{"fn": "backs:..."}`; numpy only, these run in fs7, not Blender).

FF7's camera holds still in every shot of this movie, so the clean picture behind a figure is
FF7's own frame from just after the figure has gone, toned to the frame it is laid into."""
import numpy as np


def _soft(mask, blur=3.0):
    from PIL import Image, ImageFilter
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(m).astype(np.float32)[..., None] / 255


def _box(box, h=224, w=320):
    m = np.zeros((h, w), np.float32)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = 1.0
    return m


def _toned(clean, frame, outside):
    """`clean` with each channel's mean over `outside` (a mask) set to `frame`'s there."""
    sel = outside > 0.5
    if sel.sum() < 64:
        return clean
    return np.clip(clean + (frame[sel].mean(0) - clean[sel].mean(0)), 0, 255)


def smudge(img, box, feather=2.0):
    """The stock smudge (fs7's inpaint) over `box`, with a soft edge."""
    from fs7.previs.render import inpaint
    m = _box(box) > 0
    fill = inpaint(img.astype(np.uint8), m).astype(np.float32)
    a = _soft(m, feather)
    return img * (1 - a) + fill * a


# ---- shot 1: Cloud's box from FF7's f48 (he has fallen out of the picture), Tifa smudged ---------

CLOUD = [[0, 128, 66, 222, 224], [39, 128, 66, 222, 224], [41, 98, 66, 222, 224]]   # all of him and his fall, f0-46
TIFA = (34, 8, 104, 78)         # her head and arms over the walkway's edge, f0-49


def keyed(rows, f):
    """A box keyed over frames, [[frame, x0, y0, x1, y1], ...], at frame f."""
    import gang
    return gang.box_at(rows, f)


def hang(f, ff7, cut):
    img = ff7(f)
    clean = ff7(48)
    box = keyed(CLOUD, f)
    m = _box(box)
    clean = _toned(clean, img, 1 - _box((box[0] - 30, box[1] - 20, box[2] + 30, box[3])))
    a = _soft(m, 3.0)
    out = img * (1 - a) + clean * a
    return smudge(out, TIFA, feather=3.0)


# ---- shot 2: Tifa at the railing smudged out of the dark structure; FF7's fire kept ---------------

TIFA_RAIL = [[50, 64, 76, 166, 196], [64, 62, 74, 168, 198]]


def rail(f, ff7, cut):
    """The smudge with only the dark around her as its source, then FF7's own fire put back
    wherever it already shows inside her box (it is never Tifa: she is dark against it)."""
    from fs7.previs.render import inpaint
    img = ff7(f)
    box = keyed(TIFA_RAIL, f)
    m = _box(box) > 0
    lum = img @ np.array([0.299, 0.587, 0.114], np.float32)
    bright = lum > 185
    fill = inpaint(img.astype(np.uint8), m | bright).astype(np.float32)
    keep = _soft(m & ~bright, 2.0)
    return img * (1 - keep) + fill * keep


# ---- shot 3: FF7's figures replaced from the shot's own percentile composite --------------------

# where FF7's figures can be, per frame: Tifa down on the catwalk throughout, Barret coming in from
# the left (f65-77) and then over her (the fire beyond x 268 is clean once he is crouched)
TIFA_DOWN = (8, 110, 318, 206)
BARRET = [[65, 0, 0, 110, 224], [71, 0, 0, 130, 224], [74, 0, 0, 190, 224], [77, 0, 0, 268, 214]]
# what no frame shows clear in the composite: Tifa's legs, her body, Barret's arm; inpainted
HOLES = [(10, 148, 172, 197), (118, 116, 206, 194), (56, 70, 132, 114), (206, 128, 292, 190)]
_COMPOSITE = {}


def composite(ff7, first=65, last=119, q=90):
    """Each pixel's q-th percentile over the shot: FF7's figures are dark against the fire and the
    lit steel, so most pixels show the set in some frames; what is never clear (HOLES) is
    inpainted from around it."""
    from fs7.previs.render import inpaint
    key = (first, last, q)
    if key not in _COMPOSITE:
        comp = np.percentile(np.stack([ff7(g) for g in range(first, last + 1)]), q, axis=0)
        holes = np.zeros(comp.shape[:2], bool)
        for b in HOLES:
            holes |= _box(b) > 0
        comp = inpaint(np.clip(comp, 0, 255).astype(np.uint8), holes).astype(np.float32)
        _COMPOSITE[key] = comp
    return _COMPOSITE[key]


def blast(f, ff7, cut):
    from PIL import Image, ImageFilter
    img = ff7(f)
    comp = composite(ff7)
    w = np.array([0.299, 0.587, 0.114], np.float32)
    where = np.maximum(_box(TIFA_DOWN), _box(keyed(BARRET, f))) > 0
    darker = (comp @ w) - (img @ w) > 26                          # FF7's figure in front of the set here
    m = Image.fromarray(((darker & where) * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
    a = np.asarray(m).astype(np.float32)[..., None] / 255
    return img * (1 - a) + comp * a


# ---- shots 4-5: Cloud's box filled from FF7's own frames after he has passed ---------------------

CLOUD_FALL = [[120, 88, 78, 212, 142], [124, 58, 82, 212, 152], [128, 66, 82, 244, 164], [131, 66, 72, 298, 216],
              [134, 0, 52, 304, 224], [138, 0, 52, 312, 224], [139, 0, 52, 320, 224], [140, 0, 82, 176, 224],
              [141, 0, 96, 50, 224], [142, 0, 120, 6, 224]]
CLEAN_FALL = [142, 143, 144, 143]   # played back and forth: the fire below flickers


def lens(f, ff7, cut):
    img = ff7(f)
    if f >= 142:
        return img
    clean = ff7(CLEAN_FALL[f % len(CLEAN_FALL)])
    box = keyed(CLOUD_FALL, f)
    m = _box(box)
    clean = _toned(clean, img, 1 - _box((box[0] - 20, box[1] - 20, box[2] + 20, box[3] + 20)))
    a = _soft(m, 3.0)
    return img * (1 - a) + clean * a


# ---- shot 6: Cloud falling away into the fog -----------------------------------------------------

CLOUD_FOG = [[145, 0, 0, 320, 224], [146, 0, 0, 320, 224], [147, 72, 116, 224, 192], [149, 104, 140, 192, 180],
             [151, 122, 150, 178, 176], [155, 128, 152, 168, 174], [161, 138, 154, 162, 173], [171, 136, 155, 154, 169],
             [183, 132, 155, 148, 166], [186, 132, 155, 148, 166]]
CLEAN_FOG = 188                 # he is gone; FF7's camera has not moved


def fog(f, ff7, cut):
    img = ff7(f)
    if f > 186:
        return img
    box = keyed(CLOUD_FOG, f)
    if f <= 150:                # big: the clean fog of f188, toned to this frame outside the box
        clean = ff7(CLEAN_FOG)
        out_m = 1 - _box((box[0] - 10, box[1] - 10, box[2] + 10, box[3] + 10))
        clean = _toned(clean, img, out_m) if out_m.sum() > 64 else clean
        a = _soft(_box(box), 3.0)
        return img * (1 - a) + clean * a
    return smudge(img, box, feather=2.0)

"""BIKEGET's plate functions (numpy and PIL only: these run in fs7, not in Blender)."""
import numpy as np


def _grow(mask, px):
    from PIL import Image, ImageFilter
    im = Image.fromarray((mask * 255).astype(np.uint8))
    for _ in range(max(1, px // 4)):
        im = im.filter(ImageFilter.MaxFilter(2 * min(px, 4) + 1))
    return np.asarray(im) > 127


def _soft(mask, feather):
    from PIL import Image, ImageFilter
    a = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(feather))
    return np.asarray(a).astype(np.float32)[..., None] / 255.0


def still(img, clean, thr=26.0, grow=6, feather=2.0, keep=None):
    """A still camera's frame with whatever differs from its `clean` frame (FF7's own frame with
    nobody in it) taken back to the clean frame: FF7's people, their shadows and the light they
    carry go; the rest of the frame stays live. The clean frame is toned to the frame by one gain
    from what did not change. `keep`: a mask where the frame stays as it is whatever it differs by."""
    img, clean = np.asarray(img, np.float32), np.asarray(clean, np.float32)
    d = np.abs(img - clean).max(2)
    m = d > thr
    if keep is not None:
        m &= ~keep
    m = _grow(m, grow)
    calm = ~m
    g = float(np.median(img[calm].mean(1)) / max(np.median(clean[calm].mean(1)), 1.0)) if calm.sum() > 500 else 1.0
    a = _soft(m, feather)
    return img * (1 - a) + clean * g * a


_CLEAN = {}


def _clean(ff7, f):
    if f not in _CLEAN:
        _CLEAN[f] = np.asarray(ff7(f), np.float32)
    return _CLEAN[f]


def floor(f, ff7, cut):
    """Shot 1: the showroom floor, FF7's camera still; f77 is the floor with everyone gone."""
    return still(ff7(f), _clean(ff7, 77))


def _box(box, h=224, w=320):
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = True
    return m


def smudge(img, m, feather=2.5):
    from fs7.previs.render import inpaint
    img = np.asarray(img, np.float32)
    if not m.any():
        return img
    fill = inpaint(np.clip(img, 0, 255).astype(np.uint8), m).astype(np.float32)
    a = _soft(m, feather)
    return img * (1 - a) + fill * a


def figure_box(rows, f, wide=0.3, pad=5):
    """A box round FF7's figure from rows [(frame, x, top, feet), ...] (its middle, the top of its
    head and its feet in the picture): `wide` of its height either side."""
    import gang
    x, top, feet = gang.at_keys([(r[0], tuple(r[1:4])) for r in rows], f, smooth=False)
    h = feet - top
    return (x - wide * h - pad, top - pad, x + wide * h + pad, feet + pad)


def banner(f, ff7, cut):
    """Shot 3: Tifa smudged out of a box that follows her (s03_banner.TIFA)."""
    from common import TIFA
    if f > TIFA[-1][0] + 2:
        return np.asarray(ff7(f), np.float32)
    return smudge(ff7(f), _box(figure_box(TIFA, f, wide=0.2)), feather=3)


def cyan(frame, f):
    """FF7's pale blue truck, by its colour: what stays in front of a figure that goes behind it."""
    a = np.asarray(frame, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (b > r + 28) & (g > r + 22) & (g > 55)
    m = _grow(m, 1)
    return _soft(m, 0.8)[..., 0]


def truck3(frame, f):
    return cyan(frame, f) if f >= 184 else np.zeros(frame.shape[:2], np.float32)


# ---- shot 5 ------------------------------------------------------------------------------------------
# FF7's people round the truck, read off gridded frames: (frame, middle, top, feet) in the picture.
TIFA5 = [(258, 330, 72, 172), (266, 211, 74, 162), (272, 187, 74, 165), (278, 178, 74, 172), (301, 178, 72, 172)]
AERITH5 = [(262, 330, 86, 115), (272, 288, 86, 114), (282, 255, 86, 114), (292, 225, 86, 114), (301, 205, 86, 114)]
BARRET5 = [(298, 335, 50, 150), (300, 292, 52, 145), (306, 215, 58, 142), (312, 245, 56, 125), (318, 218, 52, 142),
           (324, 218, 56, 128), (330, 192, 56, 118), (333, 188, 54, 118)]


def patch(img, clean, m, ring=6, feather=2.0):
    """Fill mask `m` of `img` from the still camera's `clean` frame, toned by one gain measured on
    a ring round the mask (the headlight's glare changes the light from frame to frame)."""
    img = np.asarray(img, np.float32)
    if not m.any():
        return img
    r = _grow(m, ring) & ~m
    g = float(img[r].mean() / max(clean[r].mean(), 1.0)) if r.sum() > 20 else 1.0
    a = _soft(m, feather)
    return img * (1 - a) + clean * min(max(g, 0.5), 2.0) * a


def board(f, ff7, cut):
    """Shot 5 to f333: Tifa at the door, Aerith behind the bed and Barret coming over its side,
    each smudged out of a box that follows them; below row 132 Tifa's box stops once the bike's
    handlebars are in front of her legs (f290)."""
    m = np.zeros((224, 320), bool)
    if f <= TIFA5[-1][0]:
        x0, y0, x1, y1 = figure_box(TIFA5, f, wide=0.15)
        m |= _box((x0, y0, x1, y1 if f < 290 else min(y1, 132)))
    img = smudge(ff7(f), m, feather=2.5)
    m = np.zeros((224, 320), bool)                 # behind these two is the wall, still as it was at f256
    if AERITH5[0][0] <= f <= AERITH5[-1][0]:
        m |= _box(figure_box(AERITH5, f, wide=0.6, pad=4))
    if BARRET5[0][0] <= f:
        m |= _box(figure_box(BARRET5, f, wide=0.62))
    return patch(img, _clean(ff7, 256), m)


def headlight(frame, f):
    """The bike's headlight glare in front of whoever stands at the truck's door (f288-302)."""
    out = np.zeros((224, 320), np.float32)
    if 288 <= f <= 302:
        a = np.asarray(frame, np.float32).mean(2)
        box = _box((150, 112, 212, 186))
        out = np.clip((a - 150) / 60.0, 0, 1) * box
    return out


def _wall(ff7):
    """The showroom wall behind the truck with nobody and no truck in front of it: f256 wherever
    the truck was not then, f359 (the truck gone left) where it was."""
    if "wall" not in _CLEAN:
        a, b = _clean(ff7, 256), _clean(ff7, 359)
        t = _grow(cyan(a, 256) > 0.3, 3)[..., None]
        _CLEAN["wall"] = np.where(t, b, a)
    return _CLEAN["wall"]


def away(f, ff7, cut):
    """Shot 5 from f334: the truck pulls away left. Barret (over the bed, a box riding the truck's
    tail, common.REAR) and Red XIII (his red and his tail's flame, grown) are filled from the wall
    as it is with nobody in front of it; the truck's own pixels are left alone."""
    import gang
    from common import REAR
    img = np.asarray(ff7(f), np.float32)
    rear = gang.at_keys(REAR, f, smooth=False)
    m = _box((rear - 150, 26, rear - 28, 114))
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    red = ((r > 90) & (r > 1.8 * g) & (r > 1.8 * b)) | ((r > 150) & (g > 70) & (b < 0.6 * g)) | ((r > 170) & (r - b > 55) & (r >= g))
    yy, xx = np.mgrid[0:224, 0:320]
    red &= (xx > rear - 100) | (yy < 105)          # not the red emblem on the truck's door
    if red.sum() > 30 and f >= 338:
        ys, xs = np.where(red)
        m |= _grow(red, 6) & _box((xs.min() - 12, ys.min() - 12, xs.max() + 12, ys.max() + 10))
    m &= ~(cyan(img, f) > 0.5)
    return patch(img, _wall(ff7), m)


# ---- shot 10: close on the cab ------------------------------------------------------------------------
AERITH10 = (74, 12, 152, 142)            # her head and shoulders in the side window
TIFA10 = (170, 28, 224, 114)             # behind the windscreen
BARRET10 = (0, 0, 74, 168)               # his arm over the side, his shoulder at the top


def cab(f, ff7, cut):
    m = _box(AERITH10) | _box(TIFA10) | _box(BARRET10)
    return smudge(ff7(f), m, feather=3)


SIDE10 = [(64, 9), (159, 9), (156, 109), (68, 96)]        # the side window's pane (picture corners)
SCREEN10 = [(169, 6), (300, 12), (303, 100), (169, 96)]   # the windscreen's


def _poly(pts, h=224, w=320):
    from PIL import Image, ImageDraw
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(im) > 127


def cab_front(frame, f):
    """Everything of FF7's frame outside the two window panes stays in front of the two inside
    (the cab, its pillars and door), and the chrome mirror inside the side window; not over
    George's arm, which hangs outside the truck (x < 74)."""
    a = np.asarray(frame, np.float32)
    glass = _poly(SIDE10) | _poly(SCREEN10)
    mx, mn = a.max(2), a.min(2)
    chrome = (mx - mn < 30) & (mx > 75) & _box((76, 66, 150, 160))
    out = _soft(~glass | _grow(chrome, 1), 0.7)[..., 0]
    out[:, :74] = 0
    return out


# ---- the bike: Cloud's hair and head round Jerry ----------------------------------------------------

def hair_mask(img, box, grow=6):
    """Cloud's hair inside `box` by its colour (orange-yellow, and the dark brown of its shadowed
    tips next to it), grown."""
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (r > 95) & (r > 1.2 * g) & (g > 1.35 * b) & (g > 45)
    return _grow(m & _box(box), grow) & _box(box)


def keyed_box(rows, f):
    import gang
    return gang.box_at(rows, f)


# shot 9: Cloud's head and hair, f486-516 (box rows from the tracked hair, grown)
HEAD9 = [[470, 74, 80, 100, 110], [476, 94, 82, 120, 112], [480, 98, 76, 128, 110], [483, 98, 66, 136, 106], [484, 104, 60, 140, 104], [491, 96, 20, 156, 92], [496, 120, 14, 182, 92], [501, 120, 10, 184, 88], [516, 122, 10, 184, 88]]


def corridor(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return smudge(img, _box(keyed_box(HEAD9, f)), feather=3)


def below(rows, f, box=(0, 0, 320, 224), soft=1.5):
    """FF7's frame in front below a line keyed over frames, [[frame, y_left, y_right], ...], inside
    `box`: the bike's tank and Cloud's dark legs stay FF7's, Jerry shows from the waist up."""
    import gang
    yl, yr = gang.at_keys([(r[0], (r[1], r[2])) for r in rows], f, smooth=False)
    yy, xx = np.mgrid[0:224, 0:320]
    line = yl + (yr - yl) * xx / 319.0
    m = (yy > line) & _box(box)
    return _soft(m, soft)[..., 0]


TANK9 = [[470, 114, 114], [476, 112, 112], [480, 110, 110], [483, 109, 109], [484, 112, 112], [486, 108, 108], [491, 118, 128], [496, 124, 134], [516, 124, 134]]


def tank9(frame, f):
    return below(TANK9, f, box=(30, 0, 250, 224))


# shot 9's truck beside the bike (f491-516): Aerith and Tifa in the windscreen, Barret's arm over the front wing
def _cab9(f):
    """Shot 9: (the left pane, the right pane, Aerith's box, Tifa's box, Barret's arm box) as masks; empty before
    the truck comes up (f491) and the arm before f496."""
    import gang
    from common import ARM9, E9, PANE9L, PANE9R, S9
    z = np.zeros((224, 320), bool)
    if f < E9[0][0]:
        return z, z, z, z, z
    pl, pr = _poly(_poly_at(PANE9L, f)), _poly(_poly_at(PANE9R, f))
    boxes = []
    for rows, pane in ((S9, pl), (E9, pr)):
        x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in rows], f, smooth=False)
        boxes.append(_clip_box((x - 0.75 * s, y - 0.75 * s, x + 0.75 * s, y + 1.4 * s)) & _grow(pane, 1))
    arm = _clip_box(gang.at_keys([(r[0], tuple(r[1:5])) for r in ARM9], f, smooth=False)) if f >= ARM9[0][0] else z
    return pl, pr, boxes[0], boxes[1], arm


def corridor9(f, ff7, cut):
    """Shot 9 with the truck: Cloud's head (`corridor`), and Aerith's and Tifa's heads and Barret's arm smudged."""
    img = corridor(f, ff7, cut)
    pl, pr, a, t, arm = _cab9(f)
    return smudge(img, a | t | arm, feather=1.5)


def _armpoly9(f, w=7.0):
    """Shot 9: a band round Barret's arm, from his shoulder at the cab's corner to his hand on the wing."""
    import gang
    from common import ARMPTS9
    sx, sy, hx, hy = gang.at_keys([(r[0], tuple(r[1:5])) for r in ARMPTS9], f, smooth=False)
    dx, dy = sx - hx, sy - hy
    n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    nx, ny = -dy / n * w, dx / n * w
    ex, ey = dx / n * 4, dy / n * 4
    return _poly([(hx - ex + nx, hy - ey + ny), (sx + ex + nx, sy + ey + ny), (sx + ex - nx, sy + ey - ny), (hx - ex - nx, hy - ey - ny)])


def tank9_cab(frame, f):
    """Shot 9's front with the truck: the tank and Cloud's legs (`tank9`), and the cab (FF7's frame inside its
    outline, common.CAB9) but for the windscreen's two panes and George's arm draped over the wing."""
    m = tank9(frame, f)
    pl, pr, a, t, arm = _cab9(f)
    if not (pl.any() or pr.any()):
        return m
    from common import ARMPTS9, CAB9
    cab = _poly(_poly_at(CAB9, f)) & ~pl & ~pr
    if f >= ARMPTS9[0][0]:
        cab &= ~_armpoly9(f)
    return np.maximum(m, _soft(cab, 0.7)[..., 0])


# ---- shot 2: up the display bike --------------------------------------------------------------------

def _clip_box(box, h=224, w=320):
    """`_box` that stays empty for a box wholly outside the picture (above it, say)."""
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
    if x1 >= x0 and y1 >= y0:
        m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def skin_mask(img, box, grow=3):
    """Cloud's bare arms and face inside `box` by colour (pale and warm, lit nearly white), grown."""
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = ((r > 100) & (g > 70) & (b > 45) & (r > g + 6) & (g > b + 4)) | ((r > 165) & (r >= b + 8))
    return _grow(m & _clip_box(box), grow) & _clip_box(box)


def poly_below(rows, f, soft=1.2):
    """FF7's frame in front below a polyline keyed over frames, [(frame, [(x, y), ...]), ...] (the
    same number of points in every row, straight lines between rows, held outside them): the bike
    seen from below hides the rider's legs and waist."""
    from PIL import Image, ImageDraw
    rows = sorted(rows, key=lambda r: r[0])
    if f <= rows[0][0]:
        pts = rows[0][1]
    elif f >= rows[-1][0]:
        pts = rows[-1][1]
    else:
        for (fa, pa), (fb, pb) in zip(rows, rows[1:]):
            if fa <= f <= fb:
                t = (f - fa) / (fb - fa)
                pts = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in zip(pa, pb)]
                break
    im = Image.new("L", (320, 224), 0)
    ImageDraw.Draw(im).polygon([(-2, 230)] + [tuple(p) for p in pts] + [(322, 230)], fill=255)
    return _soft(np.asarray(im) > 127, soft)[..., 0]


def _eyes2(f):
    import gang
    from common import EYES2
    return gang.at_keys([(r[0], (r[1], r[2])) for r in EYES2], f, smooth=False)


def bike2(f, ff7, cut):
    """Shot 2: Cloud's hair and his bare skin (face, arms) smudged out of a box round his head."""
    img = np.asarray(ff7(f), np.float32)
    x, y = _eyes2(f)
    box = (x - 62, y - 62, x + 46, y + 40)
    m = (hair_mask(img, box, grow=5) if box[3] >= 0 else np.zeros((224, 320), bool)) | skin_mask(img, (x - 66, y - 24, x + 12, y + 44), grow=4)
    m |= _clip_box((x - 26, y - 66, x + 30, y - 24))           # the spikes' pale tips, over the dark and the wall
    return smudge(img, m, feather=2.0)


# the bike's top edge as FF7's camera rises up it: what is below it is in front of Jerry
TANK2 = [(104, [(0, -4), (40, -4), (50, -4), (110, -4), (118, -4), (160, -4), (320, -4)]),
         (110, [(0, -2), (45, 2), (58, 4), (125, 4), (133, 0), (178, 0), (320, 0)]),
         (116, [(0, 22), (45, 26), (58, 40), (125, 40), (133, 20), (178, 26), (320, 26)]),
         (122, [(0, 48), (50, 52), (66, 64), (140, 64), (150, 41), (200, 50), (320, 50)]),
         (130, [(0, 62), (55, 68), (74, 91), (155, 90), (162, 68), (219, 73), (320, 73)]),
         (138, [(0, 95), (60, 100), (85, 120), (160, 118), (168, 93), (227, 98), (320, 98)])]


def tank2(frame, f):
    return poly_below(TANK2, f)


# ---- shot 4: down the stairs and the skid --------------------------------------------------------------

def _head4(f):
    import gang
    from common import HEAD4
    return gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in HEAD4], f, smooth=False)


def stairs4(f, ff7, cut):
    """Shot 4: Cloud's head and hair smudged out of a box keyed on it (common.HEAD4), his hair by
    colour in a wider one (not the red tail light: hair is never more than 2.2 times as red as green)."""
    img = np.asarray(ff7(f), np.float32)
    x, y, s = _head4(f)
    box = (x - 0.24 * s - 2, y - 0.3 * s - 2, x + 0.24 * s + 2, y + 0.16 * s + 1)
    wide = (x - 0.5 * s - 4, y - 0.5 * s - 4, x + 0.5 * s + 4, y + 0.22 * s)
    a = img
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hair = (r > 80) & (r > 1.2 * g) & (g > 1.3 * b) & (g > 34) & (r < 2.2 * g) & _clip_box(wide)
    m = _clip_box(box) | (_grow(hair, 3) & _clip_box(wide))
    m |= _arms4(img, f)
    return smudge(img, m, feather=1.5)


def _arms4(img, f):
    """Cloud's bare arms where Jerry's do not cover them: reaching to the bars as he lands (f219-226)
    and past Jerry's to the grip seen from behind (f235-248)."""
    x, y, s = _head4(f)
    if 219 <= f <= 226:
        arm = (x - 0.6 * s, y, x + 0.95 * s, y + 0.95 * s)
    elif 235 <= f <= 248:
        arm = (x - 0.1 * s, y, x + 0.75 * s, y + 0.8 * s)
    else:
        return np.zeros((224, 320), bool)
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    skin = (r > 95) & (g > 60) & (r > g + 10) & (g > b + 4) & (r < 1.7 * g) & _clip_box(arm)
    return _grow(skin, 3) & _clip_box(arm)


def _red(frame, box):
    a = np.asarray(frame, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 140) & (r > 1.9 * g) & (r > 1.6 * b) & _clip_box(box)


def stairs4_front(frame, f):
    """What of FF7's bike is in front of Jerry: in front of him on the stairs (to f225) everything below
    his chin round the bike, as FF7's Cloud is a head over the headlight there; seen from behind in
    the skid (from f244) the tail light and everything below its top across its width."""
    x, y, s = _head4(f)
    out = np.zeros((224, 320), np.float32)
    yy, xx = np.mgrid[0:224, 0:320]
    if f <= 225:
        drop = 0.16 * s + (0 if f <= 222 else (f - 222) * 0.12 * s)
        m = (yy > y + drop) & (np.abs(xx - x) < 0.9 * s) & ~_arms4(frame, f)
        out = _soft(m, 1.0)[..., 0]
    elif f >= 244:
        red = _red(frame, (x - 0.5 * s, y, x + 0.5 * s, y + 0.9 * s))
        if red.sum() > 6:
            ys, xs = np.where(red)
            m = (yy >= ys.min() - 1) & (xx >= xs.min() - 3) & (xx <= xs.max() + 3)
            out = _soft(m, 1.0)[..., 0]
    return out


# ---- shot 5: Jerry rolls in on the bike in front of the truck (f286-329) -------------------------------
# FF7's camera holds still, but the bike's headlight relights the frame from f290: Cloud is taken out of a
# keyed polygon round his head, torso and bare arms (CLOUD5), filled from f256 (no one in front of the
# truck) toned on a ring round it (`patch`), with his hair by colour round it; FF7's bike and Cloud's dark
# legs below a keyed line (BIKE5) are laid back in front of Jerry, who shows from the waist up.
CLOUD5 = [(288, [(-2, 55), (28, 55), (32, 90), (50, 118), (50, 130), (-2, 130), (-2, 130), (-2, 130)]),
          (289, [(-2, 60), (55, 60), (58, 100), (65, 120), (62, 132), (-2, 132), (-2, 132), (-2, 132)]),
          (290, [(10, 65), (100, 62), (104, 100), (112, 125), (110, 138), (40, 135), (10, 128), (10, 100)]),
          (292, [(50, 78), (128, 78), (132, 110), (140, 130), (138, 145), (70, 140), (45, 130), (45, 105)]),
          (296, [(60, 68), (130, 66), (134, 105), (144, 128), (142, 144), (90, 140), (55, 132), (55, 108)]),
          (302, [(60, 58), (130, 56), (134, 100), (144, 126), (142, 142), (90, 140), (55, 132), (55, 105)]),
          (308, [(62, 56), (132, 54), (136, 100), (146, 126), (144, 142), (92, 140), (57, 132), (57, 105)]),
          (310, [(85, 58), (150, 56), (160, 95), (182, 135), (180, 160), (120, 158), (85, 145), (80, 100)]),
          (312, [(125, 45), (195, 45), (205, 100), (218, 150), (210, 180), (150, 178), (130, 150), (120, 100)]),
          (314, [(175, 32), (255, 30), (268, 95), (275, 150), (262, 165), (195, 165), (180, 140), (172, 90)]),
          (316, [(228, 25), (312, 22), (322, 60), (322, 190), (250, 190), (212, 160), (215, 120), (225, 90)]),
          (318, [(292, 15), (322, 15), (322, 40), (322, 200), (290, 200), (285, 150), (288, 100), (290, 60)]),
          (320, [(300, 60), (322, 60), (322, 80), (322, 180), (300, 180), (298, 150), (298, 100), (299, 80)]),
          (321, [(300, 60), (322, 60), (322, 80), (322, 180), (300, 180), (298, 150), (298, 100), (299, 80)]),
          (324, [(290, -2), (322, -2), (322, 10), (322, 40), (300, 40), (292, 30), (290, 15), (290, 5)]),
          (325, [(258, -2), (322, -2), (322, 60), (322, 224), (290, 224), (282, 120), (265, 80), (258, 40)]),
          (326, [(190, -2), (290, -2), (322, 30), (322, 140), (265, 165), (205, 160), (200, 100), (190, 50)]),
          (327, [(98, -2), (192, -2), (240, 40), (245, 135), (195, 172), (65, 172), (60, 112), (98, 70)]),
          (328, [(-2, -2), (48, -2), (50, 30), (45, 60), (20, 65), (-2, 65), (-2, 40), (-2, 20)])]
CLOUD5_ON = [(288, 321), (324, 328)]

BIKE5 = [(287, [(-2, 124), (20, 126), (45, 130), (70, 150), (90, 232), (150, 232), (250, 232), (322, 232)]),
         (288, [(-2, 124), (20, 126), (45, 130), (70, 150), (90, 232), (150, 232), (250, 232), (322, 232)]),
         (289, [(-2, 124), (30, 126), (55, 128), (80, 142), (100, 232), (150, 232), (250, 232), (322, 232)]),
         (290, [(-2, 120), (30, 122), (70, 128), (100, 134), (125, 150), (140, 232), (250, 232), (322, 232)]),
         (292, [(-2, 120), (40, 122), (80, 130), (110, 136), (135, 145), (150, 232), (250, 232), (322, 232)]),
         (308, [(-2, 120), (40, 124), (80, 130), (110, 136), (135, 142), (150, 232), (250, 232), (322, 232)]),
         (310, [(-2, 125), (60, 128), (100, 135), (130, 140), (160, 150), (185, 232), (250, 232), (322, 232)]),
         (312, [(-2, 135), (80, 135), (130, 140), (170, 148), (200, 150), (230, 232), (270, 232), (322, 232)]),
         (314, [(-2, 232), (120, 232), (170, 150), (200, 150), (240, 152), (270, 150), (300, 150), (322, 150)]),
         (316, [(-2, 232), (150, 232), (190, 160), (230, 160), (260, 165), (290, 165), (310, 165), (322, 165)]),
         (318, [(-2, 232), (200, 232), (230, 175), (280, 160), (300, 160), (310, 160), (316, 160), (322, 160)]),
         (320, [(-2, 232), (250, 232), (290, 232), (300, 170), (305, 170), (310, 170), (316, 170), (322, 170)]),
         (322, [(-2, 232), (250, 232), (290, 232), (300, 232), (305, 232), (310, 232), (316, 232), (322, 232)]),
         (324, [(-2, 232), (100, 232), (140, 215), (200, 160), (260, 115), (300, 85), (315, 75), (322, 72)]),
         (325, [(-2, 232), (100, 232), (124, 211), (200, 140), (260, 100), (285, 85), (300, 120), (322, 130)]),
         (326, [(-2, 150), (60, 130), (120, 105), (180, 95), (215, 150), (260, 160), (290, 165), (322, 165)]),
         (327, [(-2, 175), (60, 172), (110, 172), (160, 172), (200, 165), (250, 150), (290, 140), (322, 140)]),
         (328, [(-2, 60), (40, 55), (95, 80), (110, 150), (130, 200), (200, 182), (260, 166), (322, 150)]),
         (329, [(-2, 232), (40, 232), (95, 232), (110, 232), (130, 232), (200, 232), (260, 232), (322, 232)])]
BIKE5_ON = (287, 329)


def _poly_at(rows, f):
    """A polygon keyed over frames (the same number of points in every row, straight lines between
    rows, held outside them)."""
    rows = sorted(rows, key=lambda r: r[0])
    if f <= rows[0][0]:
        return rows[0][1]
    if f >= rows[-1][0]:
        return rows[-1][1]
    for (fa, pa), (fb, pb) in zip(rows, rows[1:]):
        if fa <= f <= fb:
            t = (f - fa) / (fb - fa)
            return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in zip(pa, pb)]


def cloud5(img, f):
    """Cloud's mask in shot 5: the keyed polygon and his hair by colour just round it."""
    if not any(a <= f <= b for a, b in CLOUD5_ON):
        return np.zeros((224, 320), bool)
    pts = _poly_at(CLOUD5, f)
    m = _poly(pts)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    m |= hair_mask(img, (min(xs) - 8, min(ys) - 8, max(xs) + 8, max(ys) + 4), grow=3)
    return m


def board5(f, ff7, cut):
    """Shot 5 to f333 with Jerry on the bike: the party's plate (`board`), and from f288 Cloud taken out
    of it, filled from f256 toned on a ring round him."""
    img = board(f, ff7, cut)
    m = cloud5(np.asarray(ff7(f), np.float32), f)
    return patch(img, _clean(ff7, 256), m, ring=5, feather=1.5)


def bike5(frame, f):
    """What of FF7's frame stays in front in shot 5: the bike and Cloud's legs below BIKE5 (f287-329)."""
    if not BIKE5_ON[0] <= f <= BIKE5_ON[1]:
        return np.zeros((224, 320), np.float32)
    return poly_below(BIKE5, f)


def board5_front(frame, f):
    """Shot 5's front: the headlight's glare in front of Susan (`headlight`) and the bike in front of Jerry."""
    return np.maximum(headlight(frame, f), bike5(frame, f))


# ---- shot 6: past the lettering, the bike comes at the lens (f383-400) ------------------------------------

def _head6(f):
    import gang
    from common import HEAD6
    return gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in HEAD6], f, smooth=False)


def _skin6(img, box):
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 95) & (g > 60) & (r > g + 10) & (g > b + 4) & (r < 1.7 * g) & _clip_box(box)


def wall6(f, ff7, cut):
    """Shot 6: Cloud's head and shoulders smudged out of a box keyed on his head (common.HEAD6), his hair
    by colour in a wider one and his bare arms out to the bars by colour."""
    img = np.asarray(ff7(f), np.float32)
    x, y, s = _head6(f)
    m = _clip_box((x - 0.3 * s - 1, y - 0.32 * s - 1, x + 0.3 * s + 1, y + 0.3 * s))
    m |= hair_mask(img, (x - 0.5 * s - 3, y - 0.5 * s - 3, x + 0.5 * s + 3, y + 0.2 * s), grow=2)
    m |= _grow(_skin6(img, (x - 0.6 * s, y + 0.05 * s, x + 0.6 * s, y + 0.8 * s)), 2)
    return smudge(img, m, feather=1.5)


def wall6_front(frame, f):
    """Shot 6: the bike's front and Cloud's dark chest below his shoulders stay in front (his bare arms
    do not)."""
    x, y, s = _head6(f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > y + 0.3 * s) & (np.abs(xx - x) < 0.75 * s)
    m &= ~_grow(_skin6(frame, (x - 0.6 * s, y + 0.05 * s, x + 0.6 * s, y + 0.8 * s)), 2)
    return _soft(m, 1.0)[..., 0]


# shot 6's truck (f380-392): Aerith and Tifa behind the windscreen, Barret behind the cab, Red XIII in the bed
def _cab6(f):
    """Shot 6: (both panes, what of FF7's passengers is smudged) as masks."""
    import gang
    from common import E6, G6, PANE6L, PANE6R, R6, S6
    z = np.zeros((224, 320), bool)
    panes, m = z.copy(), z.copy()
    for rows, panes_rows in ((S6, PANE6L), (E6, PANE6R)):
        if rows[0][0] <= f <= rows[-1][0]:
            pane = _poly(_poly_at(panes_rows, f))
            panes |= pane
            x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in rows], f, smooth=False)
            m |= _clip_box((x - 0.8 * s, y - 0.75 * s, x + 0.8 * s, y + 1.6 * s)) & _grow(pane, 1)
    if G6[0][0] <= f <= G6[-1][0]:
        x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in G6], f, smooth=False)
        m |= _clip_box((x - 0.8 * s, y - 0.8 * s, x + 0.9 * s, y + 1.0 * s))
    if R6[0][0] <= f <= R6[-1][0] + 1:
        x, y, h = gang.at_keys([(r[0], tuple(r[1:4])) for r in R6], f, smooth=False)
        m |= _clip_box((x - 0.6 * h, y - 0.6 * h, x + 0.6 * h, y + 0.65 * h))
    return panes, m


def _cab6_front(frame, f):
    """Shot 6: the cab round the windscreen (outside its two panes, down past the bonnet), the truck below
    George's shoulders, the spare wheel beside him, the bed's pale blue side in front of Lil Jerry."""
    import gang
    from common import G6, R6
    panes, m = _cab6(f)
    out = np.zeros((224, 320), bool)
    if panes.any():
        ys, xs = np.where(panes)
        out |= _clip_box((xs.min() - 6, ys.min() - 8, xs.max() + 6, ys.max() + 45)) & ~panes
    a = np.asarray(frame, np.float32)
    if G6[0][0] <= f <= G6[-1][0]:
        x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in G6], f, smooth=False)
        out |= _clip_box((x - 1.6 * s, y + 0.55 * s, x + 1.6 * s, 224))
        white = (a.min(2) > 150) & (a.max(2) - a.min(2) < 40)
        out |= _grow(white & _clip_box((x - 3.0 * s, y - 1.0 * s, x - 0.3 * s, y + 1.5 * s)), 1)
    if R6[0][0] <= f <= R6[-1][0]:
        x, y, h = gang.at_keys([(r[0], tuple(r[1:4])) for r in R6], f, smooth=False)
        out |= (cyan(a, f) > 0.4) & _clip_box((x - 1.2 * h, y - 1.0 * h, x + 1.5 * h, 224))
    return _soft(out, 0.7)[..., 0]


def wall6_truck(f, ff7, cut):
    """Shot 6 with the truck's passengers: Cloud (`wall6`), and Aerith, Tifa, Barret and Red XIII smudged."""
    img = wall6(f, ff7, cut)
    return smudge(img, _cab6(f)[1], feather=1.5)


def wall6_truck_front(frame, f):
    return np.maximum(wall6_front(frame, f), _cab6_front(frame, f))


def truck6a(f, ff7, cut):
    """Shot 6 before Jerry (f380-382): Aerith and Tifa smudged."""
    return smudge(np.asarray(ff7(f), np.float32), _cab6(f)[1], feather=1.5)


def truck6a_front(frame, f):
    return _cab6_front(frame, f)


# ---- shot 7: down the flight of stairs (f401-424) ---------------------------------------------------------

def _head7(f):
    import gang
    from common import HEAD7
    return gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in HEAD7], f, smooth=False)


# the truck's right edge as it comes over the lens after the bike: (frame, [(x, y), ...]); FF7's truck to
# the left of it stays in front of Jerry
TRUCK7 = [(405, [(-4, 40), (-4, 80), (-4, 120), (-4, 160), (-4, 226)]),
          (406, [(76, 40), (76, 80), (76, 120), (76, 160), (76, 226)]),
          (407, [(105, 40), (110, 80), (118, 120), (122, 160), (122, 226)]),
          (408, [(118, 40), (135, 80), (148, 120), (147, 160), (147, 226)]),
          (409, [(140, 40), (150, 80), (160, 120), (167, 160), (167, 226)]),
          (410, [(140, 40), (150, 80), (165, 120), (175, 160), (175, 226)]),
          (411, [(150, 40), (160, 80), (175, 120), (180, 160), (180, 226)]),
          (412, [(160, 40), (170, 80), (190, 120), (197, 160), (197, 226)]),
          (413, [(170, 40), (185, 80), (200, 120), (205, 160), (205, 226)]),
          (414, [(180, 40), (195, 80), (205, 120), (210, 160), (210, 226)]),
          (417, [(200, 40), (215, 80), (220, 120), (225, 160), (225, 226)]),
          (420, [(250, 40), (270, 80), (275, 120), (280, 160), (280, 226)])]


def flight7(f, ff7, cut):
    """Shot 7: Cloud's head and back smudged out of a box keyed on his head (common.HEAD7), his hair by
    colour round it."""
    img = np.asarray(ff7(f), np.float32)
    x, y, s = _head7(f)
    m = _clip_box((x - 0.32 * s - 1, y - 0.34 * s - 1, x + 0.3 * s + 1, y + 0.75 * s))
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    hair = (r > 70) & (r > 1.15 * g) & (g > 1.2 * b) & (g > 35) & _clip_box((x - 0.5 * s - 2, y - 0.5 * s - 2, x + 0.5 * s + 2, y + 0.2 * s))
    m |= _grow(hair, 1) & _clip_box((x - 0.5 * s - 2, y - 0.5 * s - 2, x + 0.5 * s + 2, y + 0.2 * s))
    img = smudge(img, m, feather=1.2)
    if RIDERS7[0] <= f <= RIDERS7[1]:
        img = riders7(img, f, ff7)
    return img


# ---- shot 7's truck: Barret and Red XIII in its open back (f409-430) ---------------------------------------
RIDERS7 = (408, 430)
ARM7 = {408: (56, 84, 117, 123)}         # Barret's forearm hanging over the bed's side at f408 (smudged, not kept in front)


def _above(rows, f, box):
    """`box` above the keyed polyline `rows` (the bed's top edge)."""
    from common import rim_y
    m = _clip_box(box)
    ys = np.array([rim_y(rows, f, x) for x in range(320)])
    yy = np.mgrid[0:224, 0:320][0]
    return m & (yy < ys[None, :])


def _boxes7(f):
    """Shot 7: the boxes round Barret and Red XIII above the bed's top edge (common.G7, R7, RIM7)."""
    import gang
    from common import G7, R7
    gx, gy, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in G7], f, smooth=False)
    if f <= 412:                       # from the side, leaning to the cab: his back and shoulders out to the right
        g = (gx - 3.0 * s, gy - 1.2 * s, gx + 4.0 * s, 224)
    else:                              # facing the lens, his arms out to the sides from f418
        w = gang.at_keys([(413, 1.8), (417, 2.0), (419, 2.8)], f, smooth=False)
        g = (gx - w * s, gy - 0.8 * s, gx + (w + 0.6) * s, 224)
    rx, ry, h = gang.at_keys([(r[0], tuple(r[1:4])) for r in R7], f, smooth=False) if f >= R7[0][0] else (-99, 0, 0)
    r = (rx - 0.85 * h - 2, ry - 0.62 * h - 2, rx + 0.85 * h + 2, 224)
    return g, r


def _clean7(ff7):
    """The stairwell with nobody in it (FF7's camera holds still): f430, the truck gone down to the right,
    and f403 (the bike at the left) where the truck is at f430."""
    if "flight7" not in _CLEAN:
        a, b = _clean(ff7, 430), _clean(ff7, 403)
        out = a.copy()
        out[40:122, 186:252] = b[40:122, 186:252]
        _CLEAN["flight7"] = out
    return _CLEAN["flight7"]


def riders7_mask(img, f, ff7=None, clean=None):
    """Shot 7: (Barret and Red XIII where the stairwell's wall is behind them, where the cab is) above the
    bed's top edge: what differs from the empty stairwell and is not the cab's pale glass or the lamp on its
    roof (f409-412, Barret against the wall), Red XIII's fur by colour and what differs round it; Barret's
    box from f413 (the cab behind him: smudged)."""
    import gang
    from common import DOME7, G7, RIM7
    img = np.asarray(img, np.float32)
    if clean is None:
        clean = _clean7(ff7)
    g, r = _boxes7(f)
    d = np.abs(img - clean).max(2)
    lum = img.mean(2)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    teal = (B > R + 12) & (G > R + 8) & (lum > 40)
    dome = _clip_box(gang.at_keys([(q[0], tuple(q[1:5])) for q in DOME7], f, smooth=False))
    gx, gy, s = gang.at_keys([(q[0], tuple(q[1:4])) for q in G7], f, smooth=False)
    head = _clip_box((gx - 0.7 * s, gy - 0.7 * s, gx + 0.7 * s, gy + 0.7 * s))
    wall = np.zeros((224, 320), bool)
    cab = np.zeros((224, 320), bool)
    skin = (R > 95) & (R > G + 12) & (G > B) & ~teal          # his bare arms where the lamps catch them (f418-)
    barret = _grow(((d > 30) & (lum < 90) & ~teal) | ((d > 30) & head) | skin, 2 if f <= 412 else 1) & _above(RIM7, f, g) & ~(dome & ~head)
    if f <= 412:
        wall |= barret
    else:
        cab |= barret
    fur = _fur(img)
    rm = _above(RIM7, f, r)
    wall |= _grow(((d > 30) & ~teal) | fur, 2) & rm & ~dome & ~cab
    clean_ok = np.ones((224, 320), bool)
    clean_ok[40:122, 186:252] = f < 413          # f403's bike lamp lights the stairs there: no source late on
    cab |= (wall & ~clean_ok) | _fur_below(img, f)
    if f in ARM7:
        cab |= _clip_box(ARM7[f]) & ~wall
    wall &= clean_ok
    return wall, cab


def _fur(img):
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    return (R > 70) & (R > 1.45 * G) & (B < 0.75 * R)


def _fur_below(img, f):
    """Red XIII's fur and dark legs just under the keyed bed edge (he is a few pixels lower here and there), by
    colour from FF7's frame alone (not the truck's pale blue, not the stair rail's yellow)."""
    import gang
    from common import R7, RIM7
    if f < R7[0][0]:
        return np.zeros((224, 320), bool)
    from common import rim_y
    rx, ry, h = gang.at_keys([(r[0], tuple(r[1:4])) for r in R7], f, smooth=False)
    ys = np.array([rim_y(RIM7, f, x) for x in range(320)])
    yy = np.mgrid[0:224, 0:320][0]
    near = (yy >= ys[None, :]) & (yy < ys[None, :] + 8)
    a = np.asarray(img, np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    brown = (R > B + 6) & (R >= G) & (a.mean(2) < 110) & ~((G > 0.8 * R) & (R > 110))
    return _grow((_fur(a) | brown) & near & _clip_box((rx - 0.85 * h - 2, 0, rx + 0.85 * h + 2, 224)), 1)


def riders7(img, f, ff7):
    wall, cab = riders7_mask(img, f, ff7)
    img = patch(img, _clean7(ff7), wall, ring=4, feather=1.2)
    return smudge(img, cab, feather=1.2)


def riders7_box(f):
    """Shot 7: where George and Lil Jerry may show over FF7's truck (above the bed's top edge)."""
    from common import RIM7
    g, r = _boxes7(f)
    return _above(RIM7, f, (g[0] - 4, g[1] - 6, g[2] + 4, 224)) | _above(RIM7, f, (r[0] - 12, r[1] - 26, r[2] + 4, 224))


def flight7_front(frame, f):
    """Shot 7: the bike below Cloud's waist, and the truck coming over the lens left of its edge, but not
    over George and Lil Jerry above the bed's top edge (f409-424)."""
    m = _flight7_front(frame, f)
    if RIDERS7[0] <= f <= RIDERS7[1]:
        out = riders7_box(f) | _fur_below(frame, f)
        if f in ARM7:
            out |= _clip_box(ARM7[f])
        m = m * (1 - _soft(out, 0.8)[..., 0])
    return m


def truck7b(f, ff7, cut):
    """Shot 7's end (f425-430): Barret and Red XIII filled from round them (`riders7`)."""
    return riders7(np.asarray(ff7(f), np.float32), f, ff7)


def truck7b_front(frame, f):
    """Shot 7's end: FF7's frame in front of George and Lil Jerry everywhere but above the bed's top edge round them."""
    return 1 - _soft(riders7_box(f) | _fur_below(frame, f), 0.8)[..., 0]


def _flight7_front(frame, f):
    """Shot 7: the bike below Cloud's waist, and the truck coming over the lens left of its edge."""
    from PIL import Image, ImageDraw
    x, y, s = _head7(f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > y + 0.62 * s) & (np.abs(xx - x) < 1.3 * s)
    pts = _poly_at(TRUCK7, f)
    im = Image.new("L", (320, 224), 0)
    ImageDraw.Draw(im).polygon([(-4, -4)] + [(-4, 40)] + [tuple(p) for p in pts] + [(-4, 226)], fill=255)
    top = pts[0][0]
    ImageDraw.Draw(im).polygon([(-4, -4), (top, -4), (top, 40), (-4, 40)], fill=255)
    m |= np.asarray(im) > 127
    return _soft(m, 1.0)[..., 0]


# ---- shot 8: head-on down the long escalator (f431-453) -------------------------------------------------

def _head8(f):
    """Cloud's head in shot 8: (x, y, its width in px) from common.HEAD8 (px a metre / 4)."""
    import gang
    from common import HEAD8
    x, y, s = gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in HEAD8], f, smooth=False)
    return x, y, s / 4.0


def _hair8(img, box):
    """Cloud's hair by colour (not the wood floor beside the escalator: it is darker and browner)."""
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 120) & (r > 1.15 * g) & (g > 1.4 * b) & (g > 70) & _clip_box(box)


def _cloud8(img, f):
    """What of Cloud is smudged in shot 8: his head and shoulders in a box keyed on his head, his hair by
    colour round it and his bare arms out to the bars by colour."""
    x, y, w = _head8(f)
    m = _clip_box((x - 0.75 * w - 1, y - 0.65 * w - 1, x + 0.75 * w + 1, y + 0.75 * w))
    m |= _grow(_hair8(img, (x - 1.0 * w - 3, y - 1.0 * w - 3, x + 1.0 * w + 3, y + 0.6 * w)), 2)
    m |= _grow(_skin6(img, (x - 2.0 * w, y + 0.1 * w, x + 2.0 * w, y + 1.6 * w)), 2)
    return m


def escalator8(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return smudge(img, _cloud8(img, f), feather=1.5)


def escalator8_front(frame, f):
    """Shot 8: the bike's headlight, cowl and bars and Cloud's dark legs below a line just under the grips
    stay in front (not what was smudged)."""
    x, y, w = _head8(f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > y + 1.0 * w) & (np.abs(xx - x) < 2.4 * w + 2)
    m &= ~_grow(_cloud8(frame, f), 1)
    return _soft(m, 1.0)[..., 0]


# ---- shot 11: close on his face in the wind (f549-563) ----------------------------------------------------

def dark_smudge(img, m, level=70.0, feather=2.0):
    """`smudge` that takes only the dark round the mask as its source: the bright chrome of the exhaust
    beside the head is kept out of the fill (it is in the mask for the inpaint, not in the result)."""
    from fs7.previs.render import inpaint
    img = np.asarray(img, np.float32)
    if not m.any():
        return img
    bright = (img.max(2) > level) & ~m
    hole = m | _grow(bright, 2)
    fill = inpaint(np.clip(img, 0, 255).astype(np.uint8), hole).astype(np.float32)
    a = _soft(m, feather)
    return img * (1 - a) + fill * a


def _spans(m):
    """Each row of a mask filled between its first and last pixel: the dark gaps between spikes go too."""
    out = np.zeros_like(m)
    for y in np.where(m.any(1))[0]:
        xs = np.where(m[y])[0]
        out[y, xs[0]:xs[-1] + 1] = True
    return out


def _cloud11(img, f):
    """Cloud in the face close-up: his hair by colour (lit and shadowed, row spans filled), its reflection in
    the tank under his chin (a box), his face and bare arm by colour, all grown."""
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hair = (r > 60) & (r > 1.15 * g) & (g > 1.15 * b) & (g > 28) & _clip_box((90, 0, 320, 117))
    m = _grow(_spans(_grow(hair, 2)), 5)
    low = (r > 40) & (r > 1.1 * g) & (g > 1.05 * b) & _clip_box((90, 112, 260, 205))
    m |= _grow(low, 6)
    skin = (r > 70) & (r > g + 8) & (g >= b) & (r < 2.2 * g)
    m |= _grow(skin & _clip_box((120, 0, 320, 224)), 4)
    return m


def face11(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return dark_smudge(img, _cloud11(img, f), level=60.0)


# ---- shot 11: the bike from behind past the display screen (f564-586) -------------------------------------

def _head11b(f):
    import gang
    from common import HEAD11B
    x, y, s = gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in HEAD11B], f, smooth=False)
    return x, y, s / 4.0


def _cloud11b(img, f):
    """Cloud from behind: the back of his head and his shoulders in a box keyed on his head, his hair by colour
    round it (not the tail lamp: hair is never twice as red as green), his bare arms by colour."""
    x, y, w = _head11b(f)
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = _clip_box((x - 0.75 * w - 1, y - 0.6 * w - 1, x + 0.75 * w + 1, y + 0.9 * w))
    hair = (r > 70) & (r > 1.15 * g) & (g > 1.2 * b) & (g > 35) & (r < 2.0 * g)
    wide = (x - 1.2 * w - 3, y - 1.0 * w - 3, x + 1.2 * w + 3, y + 0.5 * w)
    m |= _grow(hair & _clip_box(wide), 2) & _clip_box(wide)
    m |= _grow(_skin6(img, (x - 2.2 * w, y + 0.1 * w, x + 2.2 * w, y + 1.8 * w)) & ~(r > 1.9 * g), 2)
    return m


def screen11(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return smudge(img, _cloud11b(img, f), feather=1.5)


def screen11_front(frame, f):
    """The bike's tail, its lamp and the rear wheel below Cloud's waist stay in front (not what was smudged)."""
    x, y, w = _head11b(f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > y + 1.3 * w) & (np.abs(xx - x) < 2.2 * w + 2)
    m &= ~_grow(_cloud11b(frame, f), 1)
    return _soft(m, 1.0)[..., 0]


def _riders11(img, f):
    """Shot 11's end: Barret's face (a box) and Red XIII (a box and his orange by colour), not the lamp on the roof."""
    import gang
    from common import DOME11, G11, R11
    z = np.zeros((224, 320), bool)
    if not G11[0][0] <= f <= G11[-1][0]:
        return z
    x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in G11], f, smooth=False)
    m = _clip_box((x - 0.7 * s, y - 0.7 * s, x + 0.7 * s, y + 0.9 * s))
    x, y, h = gang.at_keys([(r[0], tuple(r[1:4])) for r in R11], f, smooth=False)
    box = _clip_box((x - 0.75 * h, y - 0.7 * h, x + 0.75 * h, y + 0.6 * h))
    m |= box & ~(cyan(img, f) > 0.4)
    m |= _grow(_orange(img), 2) & _clip_box((x - 1.0 * h, 0, 320, y + 0.7 * h))
    dome = _clip_box(gang.at_keys([(r[0], tuple(r[1:5])) for r in DOME11], f, smooth=False))
    return m & ~dome


def screen11_truck(f, ff7, cut):
    """Shot 11 with the truck going over the lens (f585-586): Cloud (`screen11`), and Barret and Red XIII smudged
    from the dark round them."""
    img = screen11(f, ff7, cut)
    m = _riders11(np.asarray(ff7(f), np.float32), f)
    return dark_smudge(img, m, level=90.0, feather=1.5) if m.any() else img


def screen11_truck_front(frame, f):
    """Shot 11's front with the truck: the bike's tail (`screen11_front`), and the truck's pale blue body and the
    lamp on its roof in front of George and Lil Jerry."""
    import gang
    from common import DOME11, G11
    m = screen11_front(frame, f)
    if not G11[0][0] <= f <= G11[-1][0]:
        return m
    a = np.asarray(frame, np.float32)
    dome = _clip_box(gang.at_keys([(r[0], tuple(r[1:5])) for r in DOME11], f, smooth=False))
    out = (cyan(a, f) > 0.4) | (dome & (a.max(2) > 20))
    return np.maximum(m, _soft(out & ~_riders11(a, f), 0.7)[..., 0])


# ---- shot 12: through the showroom's giant window (f587-609) ----------------------------------------------

def _head12(rows, f):
    """Cloud's head in shot 12 from rows (common.HEAD12A / HEAD12B): (x, y, his hair's width in px)."""
    import gang
    x, y, s = gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in rows], f, smooth=False)
    return x, y, s / 2.3


def _blond(img, box):
    """Cloud's hair by colour, not the bike's red tail lamp (hair is never twice as red as green)."""
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 70) & (r > 1.12 * g) & (g > 1.2 * b) & (g > 40) & (r < 2.0 * g) & _clip_box(box)


def _cloud12b(img, f):
    """Cloud bursting out of the window seen from his right: his head in a box keyed on it, his hair and his
    bare arm out to the bars by colour."""
    from common import HEAD12B
    x, y, w = _head12(HEAD12B, f)
    m = _clip_box((x - 0.55 * w - 1, y - 0.5 * w - 1, x + 0.5 * w + 1, y + 0.45 * w))
    m |= _grow(_blond(img, (x - 0.9 * w - 3, y - 0.9 * w - 3, x + 0.9 * w + 3, y + 0.6 * w)), 2)
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    skin = (r > 100) & (g > 65) & (r > g + 12) & (g > b + 2) & (r < 1.8 * g)
    m |= _grow(skin & _clip_box((x - 1.5 * w, y - 0.4 * w, x + 1.7 * w, y + 1.2 * w)), 2)
    return m


def glass12b(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return smudge(img, _cloud12b(img, f), feather=1.5)


def glass12b_front(frame, f):
    """The bike and Cloud's dark legs below a line under his body (seat, tank, bars) stay in front: Jerry shows
    from the waist up, flat on the bike."""
    from PIL import Image, ImageDraw
    from common import HEAD12B
    x, y, w = _head12(HEAD12B, f)
    pts = [(x - 1.6 * w, y + 1.05 * w), (x - 0.3 * w, y + 0.7 * w), (x + 0.6 * w, y + 0.62 * w), (x + 2.0 * w, y + 0.55 * w)]
    im = Image.new("L", (320, 224), 0)
    ImageDraw.Draw(im).polygon([(pts[0][0], 230)] + pts + [(pts[-1][0], 230)], fill=255)
    m = (np.asarray(im) > 127) & ~_grow(_cloud12b(frame, f), 1)
    return _soft(m, 1.0)[..., 0]


def _cloud12a(img, f):
    """Cloud head-on behind the bike's front as it comes at the window: his head in a box keyed on it and his
    hair by colour round it (the big screen at the right is far outside it)."""
    from common import HEAD12A
    x, y, w = _head12(HEAD12A, f)
    m = _clip_box((x - 0.8 * w - 1, y - 0.7 * w - 1, x + 0.8 * w + 1, y + 0.9 * w))
    m |= _grow(_blond(img, (x - 1.2 * w - 3, y - 1.2 * w - 3, x + 1.2 * w + 3, y + 0.6 * w)), 1)
    return m


def glass12a(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return smudge(img, _cloud12a(img, f), feather=1.0)


def glass12a_front(frame, f):
    """The bike's front (bars, headlight, fenders) below his chin stays in front."""
    from common import HEAD12A
    x, y, w = _head12(HEAD12A, f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > y + 0.75 * w) & (np.abs(xx - x) < 3.0 * w + 2) & ~_grow(_cloud12a(frame, f), 1)
    return _soft(m, 0.8)[..., 0]


# ---- shot 14: the bike away down the highway (f662-679) ---------------------------------------------------

def _head14(f):
    """Cloud's head in shot 14: (x, y, his hair's width in px) from common.HEAD14 (a quarter of px a metre)."""
    import gang
    from common import HEAD14
    x, y, s = gang.at_keys([(r[0], (r[1], r[2], r[3])) for r in HEAD14], f, smooth=False)
    return x, y, s / 4.0


def _cloud14(img, f):
    """Cloud from behind: the back of his head and his shoulders in a box keyed on his head, his hair by colour
    round it (not the tail lamp, not the green-yellow signs: his hair is redder than green), his bare arms by
    colour."""
    x, y, w = _head14(f)
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = _clip_box((x - 0.9 * w - 1, y - 0.65 * w - 1, x + 0.9 * w + 1, y + 1.0 * w))
    if w > 7:                                                                   # big: his back, hunched over to the
        m |= _clip_box((x - 2.5 * w, y - 0.5 * w, x - 0.3 * w, y + 0.9 * w))   # left (not the tail lamp); small, Jerry
        m |= _clip_box((x - 2.5 * w, y + 0.9 * w, x - 0.9 * w, y + 1.6 * w))   # covers it and the sign behind stays
    hair = (r > 70) & (r > 1.02 * g) & (g > 1.2 * b) & (g > 35) & (r < 2.0 * g)
    wide = (x - 1.2 * w - 2, y - 1.0 * w - 2, x + 1.2 * w + 2, y + 0.5 * w)
    m |= _grow(hair & _clip_box(wide), 1) & _clip_box(wide)
    m |= _grow(_skin6(img, (x - 2.2 * w, y + 0.1 * w, x + 2.2 * w, y + 1.8 * w)) & ~(r > 1.9 * g), 1)
    return m


def road14(f, ff7, cut):
    img = np.asarray(ff7(f), np.float32)
    return smudge(img, _cloud14(img, f), feather=2.0 if f <= 664 else 1.2)


def road14_front(frame, f):
    """The bike's tail, its lamp and the rear wheel below Cloud's waist stay in front (not what was smudged)."""
    x, y, w = _head14(f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > y + 1.35 * w) & (np.abs(xx - x) < 2.4 * w + 2)
    m &= ~_grow(_cloud14(frame, f), 1)
    return _soft(m, 0.8)[..., 0]


# ---- shot 15: the truck away along the highway (f684-730) --------------------------------------------------

def _truck15(f):
    """The truck in shot 15: (its middle column, the top row of its tailgate, half its width), common.TRUCK15."""
    import gang
    from common import TRUCK15
    return gang.at_keys([(r[0], tuple(r[1:4])) for r in TRUCK15], f, smooth=False)


def _riders15(f):
    """Barret and Red XIII above the tailgate: a box round each (common.G15, R15; px a metre from the truck)."""
    import gang
    from common import G15, R15
    cx, rim, hw = _truck15(f)
    s = 1.05 * hw
    gx, gy, _ = gang.at_keys([(r[0], tuple(r[1:4])) for r in G15], f, smooth=False)
    rx, ry, _ = gang.at_keys([(r[0], tuple(r[1:4])) for r in R15], f, smooth=False)
    m = _clip_box((gx - 0.7 * s - 1, gy - 0.3 * s - 1, gx + 0.75 * s + 1, rim + 1))
    m |= _clip_box((gx, gy + 0.1 * s, gx + (1.3 if f < 696 else 1.1) * s + 1, rim + 1))   # his gun-arm out over the tailgate
    m |= _clip_box((rx - 0.5 * s - 1, ry - 0.45 * s - 1, rx + 0.45 * s + 1, rim + 1))
    return m


def _orange(img):
    a = np.asarray(img, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 80) & (r > 1.45 * g) & (b < 0.6 * r)


def away15(f, ff7, cut):
    """Shot 15: Barret and Red XIII (his fur by colour too) smudged from round them (the truck's pale blue tailgate
    and its lamps are no source; the signs' yellow-green is neither smudged nor a source)."""
    from fs7.previs.render import inpaint
    img = np.asarray(ff7(f), np.float32)
    import gang
    from common import R15
    m = _riders15(f)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    sign = (g > 1.05 * r) & (g > 1.3 * b) & (g > 80)                    # the overhead signs' yellow-green: kept
    m &= ~_grow(sign, 1)
    cx, rim, hw = _truck15(f)
    s = 1.05 * hw
    rx, ry, _ = gang.at_keys([(q[0], tuple(q[1:4])) for q in R15], f, smooth=False)
    m |= _grow(_orange(img) & _clip_box((rx - 0.8 * s, ry - 0.7 * s, rx + 0.8 * s, rim - 0.06 * s)), 2)   # Red XIII's fur and flame
    truck = (((b > r + 28) & (g > r + 22) & (g > 55)) | ((g > 150) & (b > 120) & (r < 0.8 * g)) | _orange(img) | sign) & ~m
    fill = inpaint(np.clip(img, 0, 255).astype(np.uint8), m | _grow(truck, 2)).astype(np.float32)
    a = _soft(m, 1.5)
    return img * (1 - a) + fill * a


def away15_front(frame, f):
    """The truck below the top of its tailgate stays in front of whoever rides in the back."""
    cx, rim, hw = _truck15(f)
    yy, xx = np.mgrid[0:224, 0:320]
    m = (yy > rim) & (np.abs(xx - cx) < hw + 1)
    return _soft(m, 0.8)[..., 0]


# ---- shot 13: the bike drops onto the highway past the low lens (f636-648) ---------------------------------
# Of the rider only his legs on the pegs show (the dark legs every bike cut keeps) and, at the top of the
# picture, Cloud's bare left forearm going down to the bars: a keyed box round it, read off enlarged frames.
ARM13 = [[636, 160, 0, 160, 0], [637, 157, 0, 178, 13], [639, 132, 0, 148, 8], [641, 146, 4, 168, 22],
         [643, 140, 0, 162, 19], [645, 126, 0, 148, 12], [647, 104, 0, 133, 7], [648, 100, 0, 125, 4], [649, 110, 0, 110, 0]]


def highway13(f, ff7, cut):
    """Shot 13: Cloud's bare forearm smudged from the dark round it (the overhead sign's yellow-green beside it is
    neither smudged nor a source)."""
    from fs7.previs.render import inpaint
    img = np.asarray(ff7(f), np.float32)
    x0, y0, x1, y1 = keyed_box(ARM13, f)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return img
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    sign = _grow((g > 1.05 * r) & (g > 1.3 * b) & (g > 80), 1)
    m = _clip_box((x0 - 1, y0 - 1, x1 + 1, y1 + 1)) & ~sign
    fill = inpaint(np.clip(img, 0, 255).astype(np.uint8), m | sign).astype(np.float32)
    a = _soft(m, 1.2)
    return img * (1 - a) + fill * a


# ---- clean plates (T290): the holes above as masks for fs7.cine.clean, the fronts on FF7's own frame ----------
# A clean plate fills these holes with FF7's own pixels from other frames instead of the smudge. The fronts
# here read Cloud's skin and hair by colour, which a clean plate no longer has, so on a clean plate they
# are worked out on FF7's frame (`on_ff7`) and only the pixels laid back come from the plate.

_MOVIE = {}


def ff7_frame(f):
    """FF7's frame f of BIKEGET (uint8), for a front function handed a clean plate."""
    if "m" not in _MOVIE:
        from fs7.previs.cli import load_movie
        _MOVIE["m"], _ = load_movie("BIKEGET")
    m = _MOVIE["m"]
    return np.asarray(m.decode(m.frames[f]))


def on_ff7(fn):
    def front(frame, f):
        return fn(ff7_frame(f), f)
    front.__doc__ = f"{fn.__name__}, worked out on FF7's own frame (for a clean plate)"
    return front


def hole8(frame, f):
    """Shot 8's hole: Cloud's head, hair and bare arms (`_cloud8`)."""
    return _cloud8(np.asarray(frame, np.float32), f)


def hole9(frame, f):
    """Shot 9's hole: Cloud's head (HEAD9) and the passengers' heads and Barret's arm (`_cab9`)."""
    m = _box(keyed_box(HEAD9, f))
    pl, pr, a, t, arm = _cab9(f)
    return m | a | t | arm


def hole6(frame, f):
    """Shot 6's hole: Cloud's head, hair and bare arms (as `wall6`) and the truck's passengers (`_cab6`)."""
    img = np.asarray(frame, np.float32)
    x, y, s = _head6(f)
    m = _clip_box((x - 0.3 * s - 1, y - 0.32 * s - 1, x + 0.3 * s + 1, y + 0.3 * s))
    m |= hair_mask(img, (x - 0.5 * s - 3, y - 0.5 * s - 3, x + 0.5 * s + 3, y + 0.2 * s), grow=2)
    m |= _grow(_skin6(img, (x - 0.6 * s, y + 0.05 * s, x + 0.6 * s, y + 0.8 * s)), 2)
    return m | _cab6(f)[1]


def hole6a(frame, f):
    return _cab6(f)[1]


escalator8_front_ff7 = on_ff7(escalator8_front)
tank9_cab_ff7 = on_ff7(tank9_cab)
wall6_truck_front_ff7 = on_ff7(wall6_truck_front)
truck6a_front_ff7 = on_ff7(truck6a_front)


def hole14(frame, f):
    """Shot 14's hole: Cloud from behind (`_cloud14`)."""
    return _cloud14(np.asarray(frame, np.float32), f)


def hole11b(frame, f):
    """Shot 11b's hole: Cloud from behind (`_cloud11b`) and, as the truck goes over the lens, its riders."""
    a = np.asarray(frame, np.float32)
    return _cloud11b(a, f) | _riders11(a, f)


road14_front_ff7 = on_ff7(road14_front)
screen11_truck_front_ff7 = on_ff7(screen11_truck_front)

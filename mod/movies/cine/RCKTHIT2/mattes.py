"""RCKTHIT2's plate and foreground (fs7's side).

The plate is FF7's frame with FF7's Meteor taken out: wherever the picture is red (the rock,
its fire, the dim red round it; red minus blue over 16, spread nine pixels to take the
white-hot flecks with it) it shows stars instead, from the run of frames that hold nothing
but stars (f152-164). Not inside the rocket's own ellipse, though: the rocket's hull is rust
red, and a first version of this erased half of it; in there only bright fire goes. FF7's
stars twinkle, a new field every frame, so the patch takes a different clean frame each time.

The foreground is FF7's rocket, which flies at the Final Package and so is always in front of
its middle. Its place and size on every frame are keyed from FF7's frames (`TRACK`: it shrinks
toward (159, 42)). Until FF7's fire reaches it (f266) anything lit inside its ellipse and
joined to something solid is rocket; after that FF7's fire is as bright and as pale as its
booster lights, so only what is bright and pale counts, closed up into one shape.
"""
import numpy as np

import final_package as fp

FIRST = 240
AIM = (159.0, 42.0)                       # where the rocket is going
TRACK = [(240, 132, 170), (244, 125, 150), (252, 112, 105), (262, 88, 60), (275, 58, 40), (290, 43, 25), (305, 43, 18),
         (320, 42, 12), (335, 40, 8), (345, 40, 6)]          # frame, the rocket's centre row, its width in pixels
GONE = 346
CLEAN = (152, 164)


def track(f):
    """(centre row, width) of FF7's rocket at frame f."""
    for (a, ya, wa), (b, yb, wb) in zip(TRACK, TRACK[1:]):
        if f <= b:
            t = max(0.0, (f - a) / (b - a))
            return ya + (yb - ya) * t, wa + (wb - wa) * t
    return TRACK[-1][1:]


def _ellipse(f, shape, grow=1.0):
    cy, w = track(f)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    d = np.hypot((xx - AIM[0]) / (0.62 * w * grow + 4), (yy - cy) / (0.72 * w * grow + 4))
    return np.clip((1.0 - d) * 4.0, 0, 1)                    # 1 inside, soft at the rim


def _grown(mask, size):
    from PIL import Image, ImageFilter
    return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(size))) > 127


def plate(f, ff7, cut):
    a = ff7(f)
    if f < FIRST:
        return a
    red = (a[..., 0] > 26) & (a[..., 0] - a[..., 2] > 16)
    gone = _grown(red, 9)
    if f < GONE:
        # FF7's rocket is red too (its hull is rust), so inside its ellipse only FF7's fire goes (bright
        # and strongly red, where the hull is dark), and only above the booster lights, whose glow is
        # as warm. What else is left of the Meteor in there is under the Package.
        cy, w = track(f)
        rows = np.mgrid[0:a.shape[0], 0:a.shape[1]][0]
        fire = _grown((a[..., 0] > 140) & (a[..., 0] - a[..., 2] > 70), 5) & (rows < cy - 0.3 * w)
        gone &= ~(_ellipse(f, a.shape[:2], 1.15) > 0.01) | fire
    clean = ff7(CLEAN[0] + (f * 7) % (CLEAN[1] - CLEAN[0] + 1))
    return np.where(gone[..., None], clean, a)


def rocket(frame, f):
    """0-1 per pixel: FF7's rocket, in front of the Final Package."""
    from PIL import Image, ImageFilter
    if not FIRST <= f < GONE:
        return np.zeros(frame.shape[:2], np.float32)
    a = frame.astype(np.float32)
    lum = a.mean(-1)
    inside = _ellipse(f, lum.shape)
    if f < 266:
        m = fp.attached((lum > 12).astype(np.float32) * (inside > 0), solid=5)       # FF7's Meteor is not inside the ellipse yet
    else:
        cy, w = track(f)
        k = max(3, int(w / 5) | 1)
        pale = (lum > 70) & (a[..., 1] > 0.72 * a[..., 0])          # its lights dim as it goes, but stay pale; fire is red
        im = Image.fromarray((pale * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
        m = np.asarray(im).astype(np.float32) / 255
    m = m * inside
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))).astype(np.float32) / 255


def atmosphere(frame, f):
    a = frame.astype(np.float32)
    r, g, b = a.transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    # The outer flame moves across the silhouette, washing out the paper on
    # the approaching side. The near edge of the disc cuts off the parcel.
    yedge = np.interp(f, [240,258,276,294,312,330,348,366,383],
                      [9,31,60,91,120,145,170,196,218])
    radius = np.interp(f, [240,383], [126,266])
    edge = yedge - radius + np.sqrt(np.maximum(0, radius**2 - (x-159)**2))
    outside = np.clip((y-edge+9)/10, 0, 1)
    outline = np.clip((abs(x-159)-radius+3)/5, 0, 1)
    fire = np.clip((r-74)/76,0,1)*np.clip((r-b-24)/63,0,1)*np.clip((g-25)/63,0,1)
    burst = np.zeros_like(r)
    if f >= 363:
        # The lens flare precedes the white core. Recover its blue outer ring
        # and the radiating violet fringes directly from this movie frame.
        burst = np.maximum(np.clip((b-r*.69-14)/74,0,1),np.clip((a.min(2)-90)/98,0,1))
    foreground = np.maximum.reduce([outside, outline, fire, burst, rocket(a, f)])
    # The original illuminated core supplies the pitted shadow pattern under
    # the cancellation and address. Keep a legible face as it comes round.
    shade = np.clip((96-a.mean(2))/135,0,.64)
    weight = shade + foreground*(1-shade)
    dst = np.empty((*r.shape,4),np.float32)
    dst[:,:,:3] = a
    dst[:,:,3] = np.maximum(weight, np.clip((f-373)/5, 0, 1))
    return dst

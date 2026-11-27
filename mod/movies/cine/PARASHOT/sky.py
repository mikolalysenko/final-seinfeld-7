"""PARASHOT's sky and airship (fs7's side): FF7's sky clean, and the matte that keeps FF7's
airship (and the party dropping from it) in front of the Final Package.

FF7's sky in shot 1 (the Meteor, the moon, the clouds) is one far picture that drifts, rolls a
little and grows a little as FF7's camera turns; the movie's camera blocks do not follow it
(they are the field's camera, for the party's models). `track.py` (measured by `_track.py`)
carries a point of the reference picture onto each frame. The reference picture is FF7's own
sky with the airship taken out: over f0-96 the sky barely moves and the airship crosses it, so
the median of those frames (iterated, leaving out the frames that stand off it) is the sky
wherever the airship ever moved off it.

The matte: a pixel is FF7's sky if it matches that clean sky carried onto the frame, or if it is
the Meteor's own red (green under 0.38 x red: the rock, the red haze), or its warm, saturated
fire (red minus green over 28 and green under 0.66 x red). The swirl animates, so its streaks do
not match the clean sky; measured over every sixth frame, 95% of those pixels have red minus
green of 30 or more and green under 0.69 red, while 95% of the hull's have 28 or less and 0.65
or more (the hull is yellow, white and grey). Before the party drops (f115) the swirl's pale
streaks count as sky too (red minus green over 32, green under 0.82 red); after it, that would
take pixels of the falling figures (one is orange), so it is left out, and a warm pixel counts
as sky only if it holds still against the sky (`moved`): FF7's swirl changes by about 5 over
three frames once the camera's turn is taken out, the orange figure falling past it by 30 and
more. Everything else is
airship (or a figure falling from it) and goes back over the render.
"""
import numpy as np

import final_package as fp
import track

MOVIE = "PARASHOT"
STILL = (0, 96)                 # the frames whose sky makes the clean picture
DROP = 115                      # from here the party drops past the parcel: warm figures, so only the narrow fire test
FALL = 158                      # the orange figure is over the Package's fire until here; after it, it is clear of it
_cache = {}


def frames():
    if "movie" not in _cache:
        from fs7.previs.cli import load_movie
        _cache["movie"], _ = load_movie(MOVIE)
    return _cache["movie"]


def ff7(f):
    m = frames()
    return m.decode(m.frames[f]).astype(np.float32)


def _grow(mask, size):
    from PIL import Image, ImageFilter
    return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(size))) > 127


def clean():
    """(picture, seen): FF7's sky with the airship taken out, and where it was seen clear."""
    if "clean" not in _cache:
        fr = np.stack([ff7(f) for f in range(STILL[0], STILL[1] + 1)])
        med = np.median(fr, axis=0)
        for _ in range(3):
            bad = np.stack([_grow(b, 5) for b in np.abs(fr - med).max(-1) > 22])
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m2 = np.nanmedian(np.where(bad[..., None], np.nan, fr), axis=0)
            med = np.where(np.isnan(m2), med, m2)
        _cache["clean"] = (med, (~bad).sum(0) >= 8)
    return _cache["clean"]


def sample(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def carried(f):
    """(picture, ok): the clean sky as FF7's camera shows it at frame f, and where that is known."""
    pic, seen = clean()
    yy, xx = np.mgrid[0:224, 0:320].astype(np.float64)
    sx, sy = track.back(f, xx, yy)
    inside = (sx >= 0) & (sx <= 319) & (sy >= 0) & (sy <= 223)
    return sample(pic, sx, sy), inside & (sample(seen.astype(np.float32), sx, sy) > 0.99)


def _soft(a, r):
    from PIL import Image, ImageFilter
    return np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))).astype(np.float32)


def steady(f, g):
    """FF7's frame g resampled into frame f's picture through the sky's track: FF7's sky lands
    where it is in frame f; what moves against the sky (the airship, the party) does not."""
    yy, xx = np.mgrid[0:224, 0:320].astype(np.float64)
    sx, sy = track.back(f, xx, yy)
    gx, gy = track.to_frame(g, sx, sy)
    return sample(ff7(g), gx, gy)


def moved(a, f, k=3):
    """Per pixel, how far FF7's frame f stands off the sky-steadied frames k before and after
    (the smaller of the two; at the shot's end, k and 2k before): about 5 on FF7's slowly
    swirling fire, 30 and more on a figure falling past it."""
    near = (f - k, f + k) if f + k <= track.LAST else (f - k, f - 2 * k)       # at the shot's end, two looks back
    near = [g for g in near if track.FIRST <= g <= track.LAST]
    return np.min([np.abs(a - steady(f, g)).max(-1) for g in near], axis=0)


def is_sky(frame, f):
    """True per pixel where FF7's frame f shows its sky (Meteor, moon, clouds)."""
    a = np.asarray(frame, np.float32)
    sky, ok = carried(f)
    diff = np.abs(_soft(a, 0.8) - _soft(sky, 0.8)).max(-1)
    r, g = a[..., 0], a[..., 1]
    red = (r > 6) & (g < 0.38 * r)
    warm = (r - g > 28) & (g < 0.66 * r)            # FF7's swirling fire: red minus green 30 and up, green under 0.69 red
    if f < DROP:
        warm |= (r - g > 32) & (g < 0.82 * r)       # and its pale streaks (red minus green 40-50, green 0.72 red)
    else:
        warm &= moved(a, f) < 28                    # a falling figure as warm as the swirl moves against the sky; the swirl does not
    return (ok & (diff < 16)) | red | warm


def falling(a, f):
    """0-1: the orange figure falling past the Package, as warm as FF7's swirl. Its pixels are
    warm and move against the sky, and they are dense: a 9-pixel box over it is 65-95% such
    pixels, where the swirl's scattered changes reach 24-40% (99th percentile, f141-156)."""
    from PIL import Image, ImageFilter
    r, g = a[..., 0], a[..., 1]
    mw = (r - g > 28) & (g < 0.66 * r) & (moved(a, f) >= 20)
    dens = np.asarray(Image.fromarray((mw * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(4))).astype(np.float32) / 255
    blob = _grow(dens > 0.55, 3) & (((r - g > 20) & (r > 90)) | (a.mean(-1) > 100))     # the figure's own bright colours, never FF7's dark rock
    return blob.astype(np.float32)


def ship(frame, f, include_falling=True):
    """0-1 per pixel: FF7's airship (and optionally what falls from it), in front of the Final Package."""
    from PIL import Image, ImageFilter
    if f > track.LAST:
        return np.zeros(np.asarray(frame).shape[:2], np.float32)
    m = Image.fromarray((~is_sky(frame, f)).astype(np.uint8) * 255)
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))          # loose specks out
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))          # pinholes in the hull shut
    m = fp.attached(np.asarray(m).astype(np.float32) / 255, solid=5)                  # dark flecks of FF7's sky out; the hull is thicker
    if include_falling and DROP <= f <= FALL:
        m = np.maximum(m, falling(np.asarray(frame, np.float32), f))
    m = Image.fromarray((m * 255).astype(np.uint8))
    return np.asarray(m.filter(ImageFilter.GaussianBlur(0.6))).astype(np.float32) / 255


def _erase_pre140_drop(img: np.ndarray, f: int):
    """SAM 2's clean plate span for Cloud & Tifa started at f140; for f127..139, tiny Cloud/party
    figures float in the open sky gap between the Highwind's left pontoon and central boom.
    Inpaint those floating specks cleanly from surrounding sky and return a boolean erased mask."""
    erased = np.zeros(img.shape[:2], bool)
    if not (127 <= f <= 139):
        return img, erased
    import cv2
    u = (f - 128.0) / 11.0
    yy, xx = np.mgrid[0:224, 0:320].astype(np.float32)
    # Keep strictly right of the left pontoon edge and left of the central boom
    pontoon_right = (111.0 - 11.0 * u) + (104.0 - yy) * 0.25
    boom_left = 147.0 - 3.0 * u
    gap = (xx >= pontoon_right) & (xx <= boom_left)
    # 1. Cloud (yellow hair/torso) emerging beside the left pontoon
    cx, cy = 120.0 - 12.0 * u, 104.5 - 3.5 * u
    erased |= ((xx - cx) / 9.5) ** 2 + ((yy - cy) / 8.5) ** 2 <= 1.0
    if f >= 131:
        # 2. Middle speck (Tifa/Red XIII) + 3. Lower pale speck drifting in the sky gap
        mx, my = 126.0 - 8.5 * u, 111.5
        bx, by = 136.0 - 3.0 * u, 113.0 + 11.0 * u
        erased |= ((xx - mx) / 9.0) ** 2 + ((yy - my) / 5.5) ** 2 <= 1.0
        erased |= ((xx - bx) / 10.5) ** 2 + ((yy - by) / 6.5) ** 2 <= 1.0
    erased &= gap
    if not erased.any():
        return img, erased
    src_u8 = np.clip(img, 0, 255).astype(np.uint8)
    mask_u8 = (erased.astype(np.uint8) * 255)
    out = cv2.inpaint(src_u8, mask_u8, 5, cv2.INPAINT_TELEA).astype(np.float32)
    return out, erased


def clean_plate(f, ff7_fn, cut):
    """Clean FF7 plate with Cloud and FF7's dropping party erased (work/movies/PARASHOT/clean/s01_package/plate/),
    also caching the matching Highwind-only holdout mask for Blender."""
    from PIL import Image
    from fs7.cine import clean as cine_clean
    cache = cine_clean.cache_dir(cut)
    plate_path = cache / "plate" / f"{f:04d}.png"
    if plate_path.exists():
        img = np.asarray(Image.open(plate_path).convert("RGB"), np.float32)
    else:
        img = ff7_fn(f)
    img, erased = _erase_pre140_drop(img, f)
    mask_dir = cache / "ship_mask"
    mask_path = mask_dir / f"{f:04d}.png"
    if not mask_path.exists() or (126 <= f <= 139):
        mask_dir.mkdir(parents=True, exist_ok=True)
        # Clean plate has no falling FF7 characters, so compute Highwind hull + propellers only
        m = ship(img, f, include_falling=False)
        if erased.any():
            m = np.where(erased, 0.0, m)
        Image.fromarray(np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8)).save(mask_path)
    return img

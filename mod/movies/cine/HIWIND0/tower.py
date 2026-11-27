"""Reproject the hull and tower independently behind the climber."""

from functools import lru_cache
import cv2
import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def original_plate(ff7, path):
    from fs7.cine import clean
    from fs7.cine.cuts import load

    cut = load(path)
    result = clean.frames(cut, ff7)
    folder = clean.cache_dir(cut) / "mask"
    masks = {}
    for f in range(cut.first, cut.last + 1):
        with Image.open(folder / f"{f:04d}.png") as image:
            masks[f] = cv2.dilate(
                np.asarray(image.convert("L")), np.ones((5, 5), np.uint8)
            )
    return result, masks


@lru_cache(maxsize=180)
def features(ff7, path, f):
    _, masks = original_plate(ff7, path)
    pixels = ff7(f).astype(np.uint8)
    mask = masks.get(f, np.zeros(pixels.shape[:2], np.uint8))
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    points, desc = cv2.SIFT_create(
        nfeatures=700, contrastThreshold=0.018
    ).detectAndCompute(gray, 255 - mask)
    return np.asarray([p.pt for p in points], np.float32), desc, pixels, mask


def backdrop(f, ff7, cut):
    base, masks = original_plate(ff7, cut.path)
    target = base[f - cut.first]
    mask = masks[f]
    if f < 14 or f > 116 or not mask.any():
        return target
    dst, desc, original, _ = features(ff7, cut.path, f)
    cost = np.full(mask.shape, np.inf)
    best = target.copy()
    ring = cv2.dilate(mask, np.ones((19, 19), np.uint8)) - mask
    matcher = cv2.BFMatcher()
    for delta in (10, -10, 18, -18, 29, -29, 42, -42, 60):
        at = f + delta
        if not 0 <= at <= 158:
            continue
        src, other, donor, hidden = features(ff7, cut.path, at)
        if other is None or desc is None or len(other) < 2:
            continue
        pairs = [
            (a.trainIdx, a.queryIdx)
            for a, b in matcher.knnMatch(desc, other, k=2)
            if a.distance < 0.73 * b.distance
        ]
        if len(pairs) < 9:
            continue
        i, j = np.array(pairs).T
        # The ship and the service tower have different vanishing points.
        # Fit each locally, and score its reprojection against the visible
        # original surfaces bordering the figure. Keep the sharpest donor.
        for region in (dst[j, 1] < 112, dst[j, 1] > 68):
            if region.sum() < 8:
                continue
            M, ok = cv2.findHomography(src[i[region]], dst[j[region]], cv2.RANSAC, 1.8)
            if M is None or ok.sum() < 7:
                continue
            warp = cv2.warpPerspective(donor, M, (320, 224))
            clear = cv2.warpPerspective(255 - hidden, M, (320, 224)) > 249
            eligible = clear & (ring != 0)
            if eligible.sum() < 65:
                continue
            err = np.abs(warp.astype(np.float32) - original).mean(axis=-1)
            valid = eligible.astype(np.float32)
            support = cv2.GaussianBlur(valid, (0, 0), 18)
            score = cv2.GaussianBlur(err * valid, (0, 0), 18) / np.maximum(
                support, 1e-5
            )
            score += abs(delta) * 0.015
            take = (
                (mask != 0) & clear & (score < np.minimum(cost, 15)) & (support > 0.027)
            )
            cost[take] = score[take]
            best[take] = warp[take]
    return best

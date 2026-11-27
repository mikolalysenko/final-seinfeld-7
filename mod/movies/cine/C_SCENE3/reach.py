"""Plate functions for C_SCENE3 (numpy only: they run in fs7, not in Blender).

`press` (shot 1): FF7's frames with its sleeper, the gloved arm and the orb smudged out of the
crystal (boxes keyed off gridded frames, filled from the crystal around them with its own grain:
`smudge.smudged`), except the cyan ripples where the arm breaks the crystal's skin, which stay.
`wide` (shot 2): the sleeper smudged out of the wide view; `front` keeps FF7's roots and its
blue lightning in front of Newman.
"""

import numpy as np

import smudge
from gang import box_at

# (frame, x0, y0, x1, y1) in FF7's 320x224 picture
SLEEPER = [
    [0, 0, 0, 236, 224],
    [56, 0, 0, 240, 224],
    [64, 0, 0, 286, 224],
    [104, 0, 0, 292, 224],
    [112, 26, 0, 320, 224],
    [145, 26, 0, 320, 224],
]  # never the whole picture: the fill needs crystal to come from
ARM = [
    [0, 212, 56, 320, 224],
    [8, 212, 56, 320, 224],
    [16, 140, 76, 320, 196],
    [24, 56, 74, 320, 186],
    [56, 56, 64, 320, 200],
    [64, 232, 96, 320, 224],
    [72, 262, 130, 320, 210],
    [76, 300, 150, 320, 160],
]
ORB = [
    (0, 275, 105),
    (8, 275, 100),
    (16, 180, 105),
    (24, 125, 110),
    (32, 105, 108),
    (40, 100, 108),
    (48, 100, 111),
    (56, 92, 90),
    (64, 100, 83),
    (72, 115, 81),
    (80, 135, 111),
    (88, 140, 131),
    (96, 155, 167),
    (104, 180, 212),
    (110, 190, 236),
]


def _lum(img):
    return img[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def ripples(img):
    """The bright cyan strokes where the arm goes through the crystal's skin."""
    r, g, b = (
        img[..., 0].astype(np.float32),
        img[..., 1].astype(np.float32),
        img[..., 2].astype(np.float32),
    )
    return (_lum(img) > 170) & (b > r + 40) & (g > r + 30)


def _box(rows, f, shape):
    box = [int(round(v)) for v in box_at(rows, f)]
    if f > rows[-1][0] or box[2] - box[0] < 4:
        return np.zeros(shape, bool)
    return smudge.rounded(box, shape, power=6.0)


def press(f, ff7, cut):
    from crystal_surface import interior

    frame = ff7(f)
    yy, xx = np.indices(frame.shape[:2])
    # The old forearm and hair reach the boundary of the picture. Remove
    # them all the way to the edge; the exposed blue wall supplies the grain.
    body = _box(SLEEPER, f, frame.shape[:2])
    arm = (yy > 57) & (xx > 48) if f <= 78 else False
    mask = body | arm
    if f < 79:
        mask |= (xx < 86) | (yy > 99)
    elif f < 112:
        mask |= xx < 294
    return interior(
        frame, ff7(1)[2:77, 88:198].astype(np.float32), mask, f * 0.41, 1 + 0.003 * f
    )


def glass(frame, f):
    from crystal_surface import facet

    out = facet(
        frame,
        35 - (f - 85) * 0.6,
        133 - (f - 85) * 0.6,
        0.10 * min(1, max(0, (f - 73) / 24)),
    )
    if 7 <= f <= 94:
        r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
        _, xx = np.indices(r.shape)
        # The luminous water line stays to the right of the orb. The
        # sleeper's highlighted forearm and hair have a warmer blue-green.
        stroke = ripples(frame) & (b > g - 6) & (xx > 145)
        weight = stroke.astype(np.float32) * 0.84
        out[..., :3] = np.where(weight[..., None] > 0, frame, out[..., :3])
        out[..., 3] = np.maximum(out[..., 3], weight)
    return out


# shot 2: the sleeper seen wide, between the roots
WIDE = [[146, 88, 0, 264, 224], [200, 88, 0, 264, 224]]


def roots(img):
    r, g, b = img.astype(np.float32).transpose(2, 0, 1)
    return ((r > g + 6) & (r > b + 12)) | (_lum(img) < 40)


def wide(f, ff7, cut):
    from crystal_surface import interior

    fr = ff7(f)
    yy, xx = np.indices(fr.shape[:2])
    mask = (xx > 79) & (xx < 266)
    return interior(fr, ff7(1)[2:77, 88:198].astype(np.float32), mask, 1, 1.28)


def discharge(frame, f):
    import cv2

    r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
    yy, xx = np.indices(r.shape)
    foreground = roots(frame) & ((xx < 95) | (xx > 258))
    root = cv2.GaussianBlur(foreground.astype(np.float32), (0, 0), 0.65)
    # Extract the blue discharge, including its soft corona. An unlit
    # sleeper is teal. His face and clothing carry no blue excess.
    bolt = np.clip((b - np.maximum(r, g) - 13) / 154, 0, 0.92)
    out = np.empty((*r.shape, 4), np.float32)
    out[..., :3] = np.where(foreground[..., None], frame, [95, 155, 252])
    out[..., 3] = np.maximum(root, bolt)
    return out

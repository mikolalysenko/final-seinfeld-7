"""Original mineral foreground and the inner faces revealed by the push."""

import cv2
import numpy as np

from crystal_surface import facet, interior
from gang import at_keys


def growth(frame, f):
    """Continuous roots and broken stone in front of the figure."""
    img = frame.astype(np.float32)
    r, g, b = img.transpose(2, 0, 1)
    lum = r * 0.299 + g * 0.587 + b * 0.114
    grain = cv2.GaussianBlur(
        np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 2)), (0, 0), 1.8
    )
    yy, xx = np.indices(lum.shape)
    # The left and right broken columns separate during the push. Exclude the
    # sleeper's smooth shaded body, hair and mouth when he comes into view.
    inner = at_keys(
        [
            (114, 151),
            (126, 117),
            (138, 120),
            (150, 107),
            (160, 84),
            (168, 48),
            (177, 30),
        ],
        f,
        smooth=False,
    )
    outer = at_keys(
        [
            (114, 162),
            (126, 198),
            (138, 214),
            (150, 247),
            (160, 286),
            (168, 325),
            (177, 360),
        ],
        f,
        smooth=False,
    )
    toe = at_keys(
        [
            (114, -36),
            (126, -8),
            (138, 85),
            (150, 141),
            (160, 191),
            (168, 225),
            (177, 245),
        ],
        f,
        smooth=False,
    )
    support = ((xx < inner) | (xx > outer)) & (yy > toe + 0.025 * (xx - 160))
    roots = (r > g + 4) & (r > b + 6)
    rock = support & ((lum < 43) | ((grain > 3.25) & (lum < 101)))
    mask = (rock | roots).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.75)


def push(f, ff7, cut):
    fr = ff7(f)
    yy, xx = np.indices(fr.shape[:2])
    # At first the camera is under his torso. The sloping end of the hair
    # enters at the top between the two rocks before his head follows.
    base = at_keys(
        [(114, -1), (120, 30), (126, 125), (130, 201), (134, 250), (177, 310)], f
    )
    spread = at_keys(
        [(114, 52), (126, 69), (138, 98), (152, 124), (168, 145), (177, 146)], f
    )
    centre = 161 + 0.14 * yy
    shape = (abs(xx - centre) < spread) & (yy <= base)
    preserve = growth(fr, f)
    donor = ff7(160)[16:130, 2:65].astype(np.float32)
    return interior(
        fr, donor, shape * (1 - preserve), (f - 114) * 0.63, 0.96 + (f - 114) * 0.006
    )


def glass(frame, f):
    strength = at_keys([(114, 0), (132, 0.055), (152, 0.14), (177, 0.17)], f)
    surface = facet(frame, 34 - (f - 145) * 0.4, 130 - (f - 145) * 0.7, strength)
    # Original foreground is the last optical layer, in front of the cast and glass.
    mask = growth(frame, f)
    alpha = surface[..., 3]
    combined = mask + alpha * (1 - mask)
    surface[..., :3] = (
        frame * mask[..., None] + surface[..., :3] * (alpha * (1 - mask))[..., None]
    ) / np.maximum(combined[..., None], 1e-6)
    surface[..., 3] = combined
    return surface


def flash(f, ff7, cut):
    fr = ff7(f)
    _, xx = np.indices(fr.shape[:2])
    donor = ff7(30)[1:172, 2:71].astype(np.float32)
    mask = xx > 72 - (f - 30) * 1.8
    return interior(fr, donor, mask, (f - 30) * 1.1)

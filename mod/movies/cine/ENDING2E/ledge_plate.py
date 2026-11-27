"""Exposed crater stone and the green current behind the ledge conversation."""

import cv2
import numpy as np


def envelope(rows, frame):
    marks = np.asarray(rows)
    return [np.interp(frame, marks[:, 0], column) for column in marks.T[1:]]


def wall(f, ff7, cut):
    native = ff7(f).astype(np.float32)
    yy, xx = np.indices(native.shape[:2], dtype=np.float32)
    shot = cut.shot
    if shot == 18:
        left, right = envelope([(1192, 57, 159), (1240, 61, 190), (1290, 68, 216)], f)
        shape = (xx > left - 10) & (xx < right + (yy - 60) * 0.14)
        sample = ff7(1749)[93:162, 6:122]
    elif shot == 19:
        shape = (xx > 77 - (yy - 37) * 0.12) & (xx < 205 + (yy - 20) * 0.63)
        sample = ff7(1749)[21:104, 242:317]
    elif shot == 20:
        # The current travels behind the two figures until the camera passes
        # Elaine's shoulders. Keep every clean visible part of this moving light.
        sample = ff7(1749)[26:136, 247:318]
        right = envelope([(1393, 194), (1437, 266), (1466, 288), (1531, 260)], f)[0]
        shape = xx < right + (yy - 50) * 0.32
        r, g, b = native.transpose(2, 0, 1)
        current = (g > 1.42 * r + 15) & (g > b * 0.9)
        shape |= (yy < 61) & (xx < 252)
        shape &= ~current
    else:
        shape = (xx > 92 - (yy - 70) * 0.09) & (xx < 234 + (yy - 36) * 0.12)
        sample = ff7(1749)[96:162, 7:127]

    a = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 2)[..., None]
    if shot == 20 and f < 1469:
        # Reuse the unobstructed water at the right of the moving view.
        water = ff7(min(f, 1430)).astype(np.float32)[16:168, 285:319]
        green = cv2.remap(
            water,
            xx * 0.55 + yy * 0.33 + (f - 1393) * 0.45,
            yy - 16,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    else:
        green = None
    stone = cv2.remap(
        sample,
        xx * 0.7 + yy * 0.21,
        yy * 0.79 - xx * 0.17,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # Fit the underlying large dark or ochre strata to the visible rock on
    # either side. Only the fine relief from the measured cliff crosses the gap.
    small = cv2.resize(native[16:168], (64, 31), interpolation=cv2.INTER_AREA).astype(
        np.uint8
    )
    hole = cv2.resize(
        shape[16:168].astype(np.uint8), (64, 31), interpolation=cv2.INTER_AREA
    )
    repaired = cv2.inpaint(small, hole, 3, cv2.INPAINT_TELEA)
    low = cv2.resize(repaired, (320, 152), interpolation=cv2.INTER_CUBIC)
    texture = np.clip(stone - cv2.GaussianBlur(stone, (0, 0), 4), -14, 14)
    stone[16:168] = low + texture[16:168] * 0.75
    if green is not None:
        fade = np.clip((f - 1435) / 34, 0, 1)
        stone = green * (1 - fade) + stone * fade
    return np.clip(native * (1 - a) + stone * a, 0, 255)

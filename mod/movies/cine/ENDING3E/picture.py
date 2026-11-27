"""Native letterboxing and the Final Seinfeld VII title over the reclaimed city."""

import numpy as np


def bars(frame, f):
    out = np.zeros((224, 320, 4), np.float32)
    # Top rows are working padding, removed on export; preserve their edge
    # extension so resampling does not darken the first native picture row.
    out[168:, :, 3] = 1
    return out


def title_plate(f, ff7, cut):
    from sandstone import canyon

    if f >= 992:
        return np.zeros((224, 320, 3), np.float32)
    return canyon(977, ff7, cut).astype(np.float32) * max(0, (992 - f) / 14)


# Brightness measured on the original title's ink, preserving its fade cadence.
TITLE_FADE = (
    1.0,
    1.0,
    0.994353703,
    0.983805076,
    0.965863976,
    0.942394493,
    0.913280769,
    0.880853241,
    0.844772137,
    0.805462877,
    0.763383902,
    0.719129651,
    0.673586477,
    0.626316832,
    0.577057931,
    0.52784364,
    0.47896663,
    0.429992172,
    0.380003703,
    0.332265005,
    0.28566386,
    0.240701264,
    0.198503185,
    0.15839885,
    0.120863376,
    0.087171178,
    0.057601501,
    0.033299804,
    0.010538124,
    0.0,
    0.0,
)


def title_fade(f):
    return 1.0 if f < 1088 else (TITLE_FADE[f - 1088] if f <= 1118 else 0.0)

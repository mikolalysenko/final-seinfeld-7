"""Plate functions for FUNERAL (numpy only: they run in fs7, not in Blender).

`hold` (shot 1): FF7's frames with its two figures smudged out of the lake: a box keyed over the
girl and one over the man holding her (read off gridded frames), filled from the water, the shore
and the trees around them with their own grain (`smudge.smudged`). Our two cover most of it.
"""
import numpy as np

import smudge
from gang import box_at

# (frame, x0, y0, x1, y1) in FF7's 320x224 picture
GIRL = [
    [2, 0, 6, 304, 224], [64, 0, 10, 300, 224], [76, 56, 36, 284, 224], [88, 76, 46, 292, 224],
    [100, 86, 56, 294, 224], [112, 96, 74, 302, 224], [136, 90, 104, 312, 224], [148, 76, 122, 320, 224],
    [184, 76, 134, 320, 224], [220, 40, 122, 320, 224], [269, 40, 122, 320, 224],
]
MAN = [
    [2, 0, 0, 1, 1], [60, 0, 0, 1, 1], [64, 0, 0, 34, 66], [76, 0, 0, 74, 224], [88, 0, 0, 124, 186],
    [100, 0, 0, 140, 224], [124, 0, 0, 140, 224], [148, 0, 0, 132, 224], [184, 0, 0, 152, 200],
    [220, 30, 0, 178, 190], [256, 50, 0, 196, 190], [269, 54, 0, 198, 190],
]


def _mask(rows, f, shape):
    box = [int(round(v)) for v in box_at(rows, f)]
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        return np.zeros(shape, bool)
    return smudge.rounded(box, shape, power=6.0)


def hold(f, ff7, cut):
    fr = ff7(f)
    m = _mask(GIRL, f, fr.shape[:2]) | _mask(MAN, f, fr.shape[:2])
    return smudge.smudged(fr, m, feather=5.0)


# shot 2: her sinking silhouette against the bright surface, hair streaming out to the left
SINK = [
    [270, 52, 26, 146, 128], [288, 52, 26, 160, 130], [306, 56, 20, 170, 136], [315, 64, 20, 180, 140],
    [324, 80, 16, 196, 148], [333, 90, 16, 224, 158], [342, 104, 24, 262, 178], [351, 114, 22, 290, 200],
    [359, 124, 20, 320, 216],
]


def sink(f, ff7, cut):
    fr = ff7(f)
    return smudge.smudged(fr, _mask(SINK, f, fr.shape[:2]), feather=6.0, grain=0.6)


# shot 3: close on her face, then straight down on her as she sinks into the deep
DOWN = [
    [360, 0, 0, 320, 224], [363, 0, 0, 320, 224], [364, 0, 0, 320, 224], [368, 0, 8, 320, 224],
    [372, 20, 14, 300, 224], [376, 40, 24, 280, 224], [380, 60, 34, 262, 224], [390, 84, 50, 236, 224],
    [406, 110, 64, 210, 224], [422, 124, 76, 196, 196], [438, 132, 84, 188, 170], [454, 138, 92, 182, 154],
    [470, 142, 96, 178, 144], [486, 146, 100, 174, 136], [502, 148, 104, 172, 130], [541, 150, 106, 170, 126],
]


CLEAR = 404          # a frame of shot 3 where she is small: its water, her box smudged, is the close-up's
CLOSE = 368          # until here FF7's figure fills the picture


def _zoom(img, z):
    from PIL import Image
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    w, h = im.size
    a = 1.0 / z
    return np.asarray(im.transform((w, h), Image.AFFINE, (a, 0, w / 2 * (1 - a), 0, a, h / 2 * (1 - a)),
                                   Image.BICUBIC)).astype(np.float32)


def down(f, ff7, cut):
    fr = ff7(f)
    m = _mask(DOWN, f, fr.shape[:2])
    if f < CLOSE:
        # she fills FF7's picture: nothing to smudge from. The water of a later frame, pushed in
        # on the middle of the ring of light, toned to what FF7 shows at the corners
        g = ff7(CLEAR)
        clear = smudge.smudged(g, _mask(DOWN, CLEAR, g.shape[:2]), feather=6.0, grain=0.7)
        clear = _zoom(clear, 2.6 - 1.2 * (f - 360) / (CLOSE - 360))
        return smudge.toned(clear, fr, ~m) if (~m).sum() > 200 else clear
    return smudge.smudged(fr, m, feather=6.0, grain=0.7)

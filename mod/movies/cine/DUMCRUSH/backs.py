"""DUMCRUSH's plate functions (numpy only: these run in fs7, not Blender)."""
import numpy as np


def _box(box, h=224, w=320):
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = True
    return m


def smudge(img, m, feather=2.5):
    from PIL import Image, ImageFilter
    from fs7.previs.render import inpaint
    if not m.any():
        return img
    fill = inpaint(img.astype(np.uint8), m).astype(np.float32)
    a = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(feather))).astype(np.float32)[..., None] / 255
    return img * (1 - a) + fill * a


def path_box(f):
    """Cloud, the chair and Tifa together, from common.PATH (where Jerry's head is and how big
    a metre is): a metre either side, half a metre above the head, a metre and a half below."""
    import gang
    from common import PATH
    x, y = gang.at_keys([(r[0], r[4]) for r in PATH], f, smooth=False)
    s = gang.at_keys([(r[0], r[3]) for r in PATH], f, smooth=False)
    return (x - 1.05 * s - 3, y - 0.55 * s - 3, x + 1.05 * s + 3, y + 1.45 * s + 3)


def path(f, ff7, cut):
    return smudge(ff7(f), _box(path_box(f)))


def keyed(rows, f):
    import gang
    return gang.box_at(rows, f)


CLOSE = [[150, 0, 18, 306, 224], [179, 0, 18, 306, 224]]
TIPBOX = [[180, 138, 72, 202, 122], [188, 133, 82, 192, 132], [196, 118, 98, 192, 162], [202, 48, 92, 212, 202],
          [208, 28, 78, 306, 216], [214, 0, 88, 306, 224], [219, 0, 118, 252, 224], [220, 0, 120, 110, 224], [224, 0, 130, 80, 224]]
TIFA4 = [[225, 88, 0, 162, 28], [230, 88, 0, 162, 28], [238, 12, 0, 128, 62], [246, 92, 2, 148, 68], [254, 112, 48, 162, 92],
         [262, 122, 62, 166, 98], [270, 132, 72, 166, 102], [280, 132, 82, 158, 108], [290, 132, 86, 150, 104], [300, 132, 86, 150, 104]]
CLOUD4 = [[225, 196, 118, 320, 224], [230, 196, 122, 320, 224], [238, 182, 122, 302, 224], [246, 168, 136, 244, 186],
          [254, 166, 100, 226, 154], [262, 156, 100, 208, 140], [270, 150, 100, 190, 140], [280, 136, 106, 164, 134],
          [290, 134, 106, 156, 130], [300, 134, 106, 156, 130]]


def close(f, ff7, cut):
    return smudge(ff7(f), _box(keyed(CLOSE, f)), feather=4)


def tip(f, ff7, cut):
    return smudge(ff7(f), _box(keyed(TIPBOX, f)))


def sink(f, ff7, cut):
    return smudge(ff7(f), _box(keyed(TIFA4, f)) | _box(keyed(CLOUD4, f)))

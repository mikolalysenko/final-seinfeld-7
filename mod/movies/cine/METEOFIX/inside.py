"""c5_hull's plate (T354): inside FF7's fire there is no space to keep.

`mattes.plate` keeps FF7's black (space, stars) and fills only its solid things. Over the hull
(f190-280) FF7's big dark rocks drift through the top of the picture, and their shadowed faces and
the gaps between them are as dark as space, so they stayed as dark blobs in the red glow (f204-212)
and FF7's opening onto space at the dissolve (f270-280) as a black disc beside the Package. Here
the dark goes into the hole too, filled from the glow and fire round it like the rocks.
"""
import numpy as np

from mattes import _blur, solid

DARK = 40           # mean level under which FF7's pixel is a rock's shadow or space, not glow


def plate(f, ff7, cut):
    from PIL import Image, ImageFilter
    a = ff7(f)
    hole = solid(a) | (a.mean(-1) < DARK)
    hole = np.asarray(Image.fromarray((hole * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 127
    keep = (~hole).astype(np.float32)
    glow = a[~hole].mean(0) if (~hole).any() else np.array([150.0, 30.0, 20.0], np.float32)
    # a normalized convolution at three reaches, the nearer weighing far more, so a big hole fills
    # from further off with no edge where one reach hands over to the next; the frame's own glow
    # where nothing is near at all
    num = np.zeros_like(a)
    den = np.full(a.shape[:2], 1e-4, np.float32)
    for r, c in ((14.0, 1.0), (56.0, 0.03), (160.0, 0.001)):
        num += np.stack([_blur(a[..., k] * keep, r) for k in range(3)], -1) * c
        den += _blur(keep, r) * c
    out = (num + glow * 1e-4) / den[..., None]
    return np.where(hole[..., None], out, a)

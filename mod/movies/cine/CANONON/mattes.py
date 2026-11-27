"""CANONON's foreground: FF7's helicopter, which crosses in front of the Final Package
(f38-100), picked out of FF7's frame by colour so it stays in front of the parcel.

Everything of FF7's Meteor is red (red minus blue is over 65 in its core and ring, 45-125 in
its glow on the clouds); the helicopter's hull is neutral (0-20). So the helicopter is where
the picture is normally red (in the clean frames before it arrives) and is not red now, and
only what is joined to something solid counts (`final_package.attached`): the white-hot flecks
of FF7's own fire are not red either, but they are loose.
"""
import numpy as np

import final_package as fp

ARRIVES, GONE = 38, 101
_usual = {}


def _red(a):
    a = a.astype(np.float32)
    return a[..., 0] - a[..., 2]


def helicopter(frame, f, usual=None):
    """0-1 per pixel: FF7's helicopter over what the cut renders. `usual`: how red each pixel is
    with no helicopter (the cut's plate function records it from f0-36)."""
    from PIL import Image, ImageFilter
    if not ARRIVES <= f < GONE:
        return np.zeros(frame.shape[:2], np.float32)
    usual = _usual.get("red") if usual is None else usual
    now = np.clip((55.0 - _red(frame)) / 25.0, 0, 1)
    if usual is not None:
        now = now * np.clip((usual - 40.0) / 20.0, 0, 1)
    m = Image.fromarray((fp.attached(now) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    return np.asarray(m).astype(np.float32) / 255


def plate(f, ff7, cut):
    """FF7's frame as it is; on the way, note how red the picture is before the helicopter
    arrives (the most of f0-36, spread four pixels for the slow push-in)."""
    from PIL import Image, ImageFilter
    if "red" not in _usual:
        most = np.max([_red(ff7(g)) for g in range(0, 37, 6)], axis=0)
        im = Image.fromarray(np.clip(most, 0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
        _usual["red"] = np.asarray(im).astype(np.float32)
    return ff7(f)

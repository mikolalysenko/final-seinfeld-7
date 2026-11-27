"""METEOSKY's foreground (fs7's side): the cell window's frame, which FF7's Meteor rises from
behind and never quite clears (shot 1, f88-198), kept in front of the Final Package.

The whole sky is red here, so colour cannot tell the wall from what is behind it near the
Package; shape can. The window's top edge is a straight line in every frame. Per frame: the
wall is where green stands over 0.62 x red (wall about 15, sky and Meteor under 5) in one big
piece; down each column near the Package the edge is where the wall stops; a line is fitted
through those points with the outliers dropped (FF7's white-hot flecks touching the lip), and
the lines of all the frames are smoothed over time (a polynomial each for slope and height),
which also mends a frame whose own fit went wrong. Everything above the line is wall.

Where the Package is comes from FF7's own camera blocks: it is far away, so one direction in
the world (`SKY`, fitted to the Meteor's flame ring on the frames where it is clear of the
frame, f166-198) puts it on FF7's Meteor on every frame of the shot.
"""
import struct

import numpy as np

import final_package as fp

FIRST, LAST = 88, 198
SKY = (0.69235, 0.46337, 0.55312)        # shot 1: the line of sight to FF7's Meteor, in the field's axes
SKY2 = (-0.6130, -0.6041, 0.5092)        # shot 2 (another place, another camera)
_cache = {}


def camera(f):
    """FF7's camera at movie frame f: (rotation rows, zoom)."""
    if "raw" not in _cache:
        from fs7 import config
        _cache["raw"] = (config.WORK / "movies" / "METEOSKY" / "camera.bin").read_bytes()
    b = _cache["raw"][f * 40:f * 40 + 40]
    return np.array(struct.unpack_from("<9h", b, 0), np.float64).reshape(3, 3) / 4096.0, struct.unpack_from("<H", b, 36)[0]


def centre(f, sky=SKY):
    """Where the Package's centre is in the 320 x 224 picture at frame f."""
    r, zoom = camera(f)
    c = r @ np.array(sky)
    return 160 + zoom * c[0] / c[2], 112 + zoom * c[1] / c[2]


def edge(frame, cx, reach=80):
    """The window's top edge near column cx as (slope, height at x = 0), or None."""
    a = frame.astype(np.float32)
    wall = fp.attached(((a[..., 1] - 0.62 * a[..., 0]) > 9).astype(np.float32), solid=9) > 0.5
    xs, ys = [], []
    for x in range(max(4, int(cx - reach)), min(316, int(cx + reach))):
        col = wall[:, x]
        if not col[:3].all():
            continue
        gone = np.nonzero(~(col[:-2] | col[1:-1] | col[2:]))[0]
        if len(gone):
            xs.append(x)
            ys.append(gone[0])
    xs, ys = np.array(xs, float), np.array(ys, float)
    if len(xs) < 20:
        return None
    keep = np.ones(len(xs), bool)
    for _ in range(6):
        (m, b), *_ = np.linalg.lstsq(np.c_[xs[keep], np.ones(keep.sum())], ys[keep], rcond=None)
        res = ys - (m * xs + b)
        keep = np.abs(res - np.median(res[keep])) < 2.0
        if keep.sum() < 15:
            return None
    return float(m), float(b)


def _smooth(fs, vs, degree=5):
    """A polynomial through (frame, value), refitted without the points that stand off it."""
    fs, vs = np.asarray(fs, float), np.asarray(vs, float)
    t = (fs - FIRST) / (LAST - FIRST)
    keep = np.ones(len(fs), bool)
    for _ in range(4):
        co = np.polyfit(t[keep], vs[keep], degree)
        res = np.abs(np.polyval(co, t) - vs)
        keep = res < max(3 * np.median(res[keep]), 1e-6)
    return lambda f: float(np.polyval(co, (f - FIRST) / (LAST - FIRST)))


def lines(ff7):
    """{frame: (slope, height)} of the window's top edge for the whole shot, smoothed."""
    if "lines" not in _cache:
        got = {}
        for f in range(FIRST, LAST + 1):
            e = edge(ff7(f), centre(f)[0])
            if e:
                got[f] = e
        fs = sorted(got)
        slope, height = _smooth(fs, [got[f][0] for f in fs]), _smooth(fs, [got[f][1] + got[f][0] * 160 for f in fs])
        _cache["lines"] = {f: (slope(f), height(f) - slope(f) * 160) for f in range(FIRST, LAST + 1)}   # heights smoothed at x = 160
        _cache["raw_lines"] = got
    return _cache["lines"]


def plate(f, ff7, cut):
    """FF7's frame as it is; on the way, find the window's edge for every frame of the shot."""
    if cut is not None and cut.first <= LAST:
        lines(ff7)
    return ff7(f)


def wall(frame, f):
    """0-1 per pixel: the window's frame above its top edge, in front of the Package."""
    ln = _cache.get("lines", {}).get(f)
    if ln is None:
        return np.zeros(frame.shape[:2], np.float32)
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    return np.clip(ln[0] * xx + ln[1] - yy + 0.5, 0, 1).astype(np.float32)

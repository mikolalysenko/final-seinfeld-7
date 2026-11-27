"""Scene-local faint eyelids: monotone vertical mapping with fixed mouth and upper brows."""

import numpy as np


def warp(p):
    x, y, z = p.T
    out = np.zeros_like(p)

    def smooth(v):
        v = np.clip(v, 0, 1)
        return v * v * (3 - 2 * v)

    for cx in [-0.0447, 0.0491]:
        dx = x - cx
        u = np.minimum(1, (dx / 0.030) ** 2)
        inside = dx * (-1 if cx > 0 else 1)
        low = 0.025 + 0.010 * u
        high = (
            0.068
            - 0.014 * np.minimum(1, (np.maximum(inside, 0) / 0.030) ** 2)
            - 0.003 * np.minimum(1, (np.minimum(inside, 0) / 0.030) ** 2)
        )
        line = 0.033 + 0.010 * u
        knots = [low - 0.011, low, high, high + 0.008]
        values = [knots[0], line - 0.0015, line + 0.0015, knots[3]]
        inner = 0.003 / (high - low)
        slopes = [np.ones_like(x), inner, inner, np.ones_like(x)]
        mapped = z.copy()
        for i in range(3):
            a, b = knots[i], knots[i + 1]
            h = b - a
            t = np.clip((z - a) / h, 0, 1)
            v = (
                (2 * t**3 - 3 * t**2 + 1) * values[i]
                + (t**3 - 2 * t**2 + t) * h * slopes[i]
                + (-2 * t**3 + 3 * t**2) * values[i + 1]
                + (t**3 - t**2) * h * slopes[i + 1]
            )
            mapped = np.where((z >= a) & (z <= b), v, mapped)
        w = smooth((0.034 - np.abs(dx)) / 0.009) * (1 - smooth((y - 0.065) / 0.025))
        out[:, 2] += (mapped - z) * w
    return out


def add(a):
    a.morph("faint eyelids", warp)
    for f, w in [(661, 0), (680, 0.35), (690, 0.65), (698, 0.35), (708, 1), (796, 1)]:
        a.morph_key(f, "faint eyelids", w, ease="smooth")

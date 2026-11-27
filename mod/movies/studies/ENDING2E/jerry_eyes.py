"""Scene-local light squints; the mouth, nose and upper brows stay fixed."""

import numpy as np


def warp(p):
    x, y, z = p.T
    out = np.zeros_like(p)

    def smooth(v):
        v = np.clip(v, 0, 1)
        return v * v * (3 - 2 * v)

    for cx in [-0.051, 0.048]:
        dx = x - cx
        u = np.minimum(1, (dx / 0.029) ** 2)
        low = np.full_like(x, 0.052)
        high = np.full_like(x, 0.122)
        line = 0.078 + 0.003 * u
        knots = [low - 0.010, low, high, high + 0.008]
        values = [knots[0], line - 0.0002, line + 0.0002, knots[3]]
        inner = 0.0004 / (high - low)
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
        w = smooth((0.044 - np.abs(dx)) / 0.008) * (1 - smooth((y - 0.085) / 0.025))
        w *= smooth((np.abs(x) - 0.012) / 0.006)
        out[:, 2] += (mapped - z) * w
    return out * 0.30


def add(a):
    a.morph("Lifestream light squint", warp)
    for f, w in [
        (151, 1),
        (160, 1),
        (166, 0.65),
        (172, 0),
        (201, 0),
        (204, 1),
        (207, 0),
        (289, 0),
        (292, 1),
        (295, 0),
        (552, 0),
        (563, 0.55),
        (568, 0.55),
        (575, 0),
        (692, 0),
        (695, 1),
        (698, 0),
        (730, 0),
        (741, 0.25),
        (745, 1),
        (749, 0.25),
        (754, 0),
        (794, 0),
    ]:
        a.morph_key(f, "Lifestream light squint", w, ease="smooth")

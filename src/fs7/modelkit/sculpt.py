"""Sculpting by numbers: smooth unions of ellipsoids, capsules and rounded boxes as signed
distances, turned into a surface (naive surface nets) and decimated in Blender to a
triangle target. This is how the kit makes heads, hair and props with FF7's soft, chunky
low-poly forms instead of hand-placed rings.

Coordinates: x right, y up, z forward, metres (glTF's frame, the starter's scale).

    from fs7.modelkit import sculpt as S
    skull = [S.ellipsoid((0, .165, 0), (.092, .125, .104)),
             S.capsule((0, .15, .1), (0, .12, .13), .013, .021, k=.012)]   # a nose, blended in
    tris = S.mesh(skull, target=200)                                       # (T, 3, 3), outward

An element's `k` is how far it blends into what came before (0 = a hard union);
`cut=True` carves it out instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _rot(deg) -> np.ndarray:
    x, y, z = np.radians(deg)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


@dataclass
class Element:
    kind: str
    args: dict
    k: float = 0.02
    cut: bool = False
    extent: tuple = field(default=())      # (lo, hi) corners for the sampling grid

    def distance(self, p: np.ndarray) -> np.ndarray:
        a = self.args
        if self.kind == "ellipsoid":
            q = (p - a["c"]) @ a["rot"]
            r = a["r"]
            k0 = np.linalg.norm(q / r, axis=-1)
            k1 = np.linalg.norm(q / (r * r), axis=-1)
            return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
        if self.kind == "capsule":
            pa = p - a["a"]
            ba = a["b"] - a["a"]
            h = np.clip((pa @ ba) / max(float(ba @ ba), 1e-12), 0, 1)
            return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - (a["r0"] + (a["r1"] - a["r0"]) * h)
        if self.kind == "box":
            q = np.abs((p - a["c"]) @ a["rot"]) - (a["half"] - a["round"])
            return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - a["round"]
        raise ValueError(self.kind)


def ellipsoid(c, r, rot=(0, 0, 0), k: float = 0.02, cut: bool = False) -> Element:
    c = np.asarray(c, float)
    r = np.broadcast_to(np.asarray(r, float), (3,)).copy()
    m = float(r.max())
    return Element("ellipsoid", {"c": c, "r": r, "rot": _rot(rot)}, k, cut, (c - m, c + m))


def ball(c, r: float, k: float = 0.02, cut: bool = False) -> Element:
    return ellipsoid(c, (r, r, r), k=k, cut=cut)


def capsule(a, b, r0: float, r1: float | None = None, k: float = 0.02, cut: bool = False) -> Element:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    r1 = r0 if r1 is None else r1
    m = max(r0, r1)
    return Element("capsule", {"a": a, "b": b, "r0": float(r0), "r1": float(r1)}, k, cut,
                   (np.minimum(a, b) - m, np.maximum(a, b) + m))


def box(c, half, rot=(0, 0, 0), round_: float = 0.0, k: float = 0.02, cut: bool = False) -> Element:
    c = np.asarray(c, float)
    half = np.asarray(half, float)
    m = float(np.linalg.norm(half))
    return Element("box", {"c": c, "half": half, "rot": _rot(rot), "round": float(round_)}, k, cut, (c - m, c + m))


def _smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def distance(elements: list[Element], p: np.ndarray) -> np.ndarray:
    d = None
    for e in elements:
        v = e.distance(p)
        if d is None:
            d = v
        elif e.cut:
            d = -_smin(-d, v, e.k)
        else:
            d = _smin(d, v, e.k)
    return d


def surface(elements: list[Element], step: float) -> tuple[np.ndarray, np.ndarray]:
    """Naive surface nets on a grid of `step`: (V, 3) vertices and (F, 3) triangles, wound
    consistently (made outward by `mesh`)."""
    solid = [e for e in elements if not e.cut]
    lo = np.min([e.extent[0] for e in solid], 0) - 2 * step
    hi = np.max([e.extent[1] for e in solid], 0) + 2 * step
    n = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[i] + np.arange(n[i]) * step for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    d = distance(elements, g.reshape(-1, 3)).reshape(tuple(n))
    inside = d < 0
    # one vertex per cell the surface crosses: the mean of its edge crossings
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
             if sum(abs(x - y) for x, y in zip(corners[a], corners[b])) == 1]
    cs = tuple(n - 1)
    dv = [d[c[0]:c[0] + cs[0], c[1]:c[1] + cs[1], c[2]:c[2] + cs[2]] for c in corners]
    acc = np.zeros(cs + (3,))
    cnt = np.zeros(cs)
    for a, b in edges:
        da, db = dv[a], dv[b]
        x = (da < 0) != (db < 0)
        t = np.where(x, da / np.where(x, da - db, 1), 0)
        off = np.array(corners[a], float) + t[..., None] * (np.array(corners[b], float) - np.array(corners[a], float))
        acc += np.where(x[..., None], off, 0)
        cnt += x
    has = cnt > 0
    idx = -np.ones(cs, np.int64)
    idx[has] = np.arange(int(has.sum()))
    cell = np.argwhere(has)
    verts = lo + (cell + acc[has] / cnt[has][:, None]) * step
    faces = []
    # each grid edge with a sign change: a quad of the four cells around it
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3          # cyclic: the same handedness on every axis
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, n[axis] - 1)
        sl1[axis] = slice(1, n[axis])
        change = inside[tuple(sl0)] != inside[tuple(sl1)]
        flip = inside[tuple(sl0)]
        # the edge must have cells on both sides in u and v
        m = np.zeros_like(change)
        inner = [slice(None)] * 3
        inner[u] = slice(1, n[u] - 1)
        inner[v] = slice(1, n[v] - 1)
        m[tuple(inner)] = True
        e = np.argwhere(change & m)
        if not len(e):
            continue
        f = flip[tuple(e.T)]

        def c(du, dv_):
            q = e.copy()
            q[:, u] -= du
            q[:, v] -= dv_
            return idx[tuple(q.T)]
        q = np.stack([c(1, 1), c(0, 1), c(0, 0), c(1, 0)], 1)
        q[f] = q[f][:, ::-1]
        ok = (q >= 0).all(1)
        q = q[ok]
        faces.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
    faces = np.concatenate(faces) if faces else np.zeros((0, 3), np.int64)
    return verts, faces


def mesh(elements: list[Element], target: int | None = None, step: float | None = None,
         work=None, log=print) -> np.ndarray:
    """The shape as (T, 3, 3) triangles, outward, decimated in Blender to `target` if given."""
    if step is None:
        solid = [e for e in elements if not e.cut]
        smallest = min(float(np.min(e.extent[1] - e.extent[0])) for e in solid)
        span = float(np.max(np.max([e.extent[1] for e in solid], 0) - np.min([e.extent[0] for e in solid], 0)))
        # head-sized parts: 4 mm; big parts (a creature's): about 80 cells across, so the surface stays
        # small enough for the decimator to reach its target
        step = min(max(0.004, span / 80), smallest / 5)
    verts, faces = surface(elements, step)
    if not len(faces):
        return np.zeros((0, 3, 3))
    if target and len(faces) > target:
        from pathlib import Path
        import tempfile
        from .. import intake
        import shutil
        tmp = Path(work) if work else Path(tempfile.mkdtemp(prefix="fs7-sculpt-"))
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            done = intake.decimate([{"id": 0, "verts": verts.tolist(), "faces": faces.tolist(),
                                     "col": np.ones((len(faces), 3, 3)).tolist(), "uv": None,
                                     "target": int(target)}], tmp, log)
        finally:
            if not work:                 # the job files are read back above; never leave them in $TMPDIR
                shutil.rmtree(tmp, ignore_errors=True)
        tri = np.array(done[0]["tris"], float).reshape(-1, 3, 3)
    else:
        tri = verts[faces]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    return tri if vol > 0 else tri[:, [0, 2, 1]]


def curl_cap(centre, radii, r: float, n: int = 110, seed: int = 7, lift: float = 0.0, face: float = 58.0,
             low: float = -40.0, temples: float = 20.0, jitter: float = 0.012, k: float = 0.008,
             high: float = 90.0) -> list[Element]:
    """A cap of curls (balls of about `r`) over an ellipsoid shell around a skull: on top and
    at the back down to `low` degrees, clear of the face (`face` degrees down from the top at
    the front), the ears and temples. `lift` raises the front top (a pompadour); `high` (degrees
    above the equator) leaves a bald crown."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    phi = np.arccos(1 - 2 * (i + .5) / n)
    th = np.pi * (1 + 5 ** .5) * i
    out = []
    c0 = np.asarray(centre, float)
    rad = np.asarray(radii, float)
    for p, t in zip(phi, th):
        d = np.array([np.sin(p) * np.cos(t), np.cos(p), np.sin(p) * np.sin(t)])
        elev = 90 - np.degrees(p)
        if d[2] > 0 and elev < 90 - face:
            continue
        if elev < low or elev > high:
            continue
        if abs(d[0]) > .7 and elev < temples and d[2] > -.45:
            continue
        if d[2] > -.3 and elev < 5:
            continue
        c = c0 + d * rad + rng.normal(0, jitter, 3) + np.array([0, lift * max(0, d[2]) * max(0, d[1]), 0])
        out.append(ball(c, r * rng.uniform(.85, 1.15), k=k))
    return out


def rim(c, rx: float, ry: float, width: float, n: int = 10, depth: float = 0.004) -> np.ndarray:
    """A flat elliptical rim (a spectacle frame) facing +z: (T, 3, 3) triangles, front and back,
    exact (no surface, no decimation: thin parts don't survive either)."""
    c = np.asarray(c, float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    outer = np.stack([c[0] + rx * np.cos(a), c[1] + ry * np.sin(a), np.full(n, c[2])], 1)
    inner = np.stack([c[0] + (rx - width) * np.cos(a), c[1] + (ry - width) * np.sin(a), np.full(n, c[2])], 1)
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[outer[i], outer[j], inner[j]], [outer[i], inner[j], inner[i]]]
    t = np.array(t)
    back = t[:, [0, 2, 1]] - np.array([0, 0, depth])
    return np.concatenate([t, back])


def strip(points, width: float, up=(0, 1, 0)) -> np.ndarray:
    """A thin flat band along a polyline (a spectacle arm), visible from both sides."""
    p = np.asarray(points, float)
    up = np.asarray(up, float)
    t = []
    for a, b in zip(p[:-1], p[1:]):
        o = up / np.linalg.norm(up) * width / 2
        q = [a - o, b - o, b + o, a + o]
        t += [[q[0], q[1], q[2]], [q[0], q[2], q[3]], [q[0], q[2], q[1]], [q[0], q[3], q[2]]]
    return np.array(t)


def disc(c, rx: float, ry: float, n: int = 6) -> np.ndarray:
    """A small flat filled ellipse facing +z (a pupil, a button): n triangles."""
    c = np.asarray(c, float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([c[0] + rx * np.cos(a), c[1] + ry * np.sin(a), np.full(n, c[2])], 1)
    return np.array([[c, ring[i], ring[(i + 1) % n]] for i in range(n)])

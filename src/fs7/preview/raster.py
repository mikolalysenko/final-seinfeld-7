"""A small PS1-style software rasteriser (numpy only).

What makes it look like the console rather than a modern renderer:

* integer screen coordinates (vertices snap to pixels, so models wobble);
* painter's algorithm, no depth buffer: polygons sorted back to front by the
  average depth of their corners, like an ordering table fed by AVSZ3/AVSZ4
  (a quad's two triangles share one depth);
* affine texture mapping (no perspective correction), nearest texel, texel
  0x0000 transparent, texels modulated by the corner colour (/128);
* gouraud colours, the GPU's 4x4 ordered dither and 15-bit colour;
* back faces culled (FF7 winds front faces clockwise in its y-down frame);
* semi-transparent polygons blended 50/50 over what is behind them.

All triangles of a frame are rasterised at once: every triangle's bounding
box is expanded into candidate pixels, barycentrics are computed in bulk,
and the frontmost fragment per pixel is the last one in painter order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DITHER = np.array([[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]])
CHECKER = np.array([[255, 0, 255, 255], [40, 40, 40, 255]], np.uint8)    # unknown texture
HIGHLIGHT = np.array([255, 0, 255], np.uint8)


@dataclass
class Camera:
    """Orbit camera in the model's PS1 frame (y down). yaw 0 looks at the
    model from its front; pitch > 0 looks down on it."""
    target: np.ndarray
    distance: float
    yaw: float = 0.0
    pitch: float = 10.0
    fov: float = 40.0              # vertical field of view, degrees
    size: tuple[int, int] = (320, 240)
    focal_px: float | None = None  # overrides fov (pixels per unit at distance 1)
    centre: tuple[float, float] | None = None   # screen position of the target (default: the middle)

    @property
    def focal(self) -> float:
        if self.focal_px is not None:
            return self.focal_px
        return (self.size[1] / 2) / math.tan(math.radians(self.fov) / 2)

    def basis(self) -> tuple[np.ndarray, np.ndarray]:
        """(eye position, 3x3 rows right/down/forward)."""
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        # FF7 models face -z: the camera sits on that side at yaw 0
        back = np.array([math.sin(y) * math.cos(p), -math.sin(p), -math.cos(y) * math.cos(p)])
        eye = np.asarray(self.target, float) + self.distance * back
        fwd = -back
        down = np.array([0.0, 1.0, 0.0]) - fwd[1] * fwd
        down /= np.linalg.norm(down)
        right = np.cross(down, fwd)
        return eye, np.stack([right, down, fwd])

    def project(self, pts: np.ndarray) -> np.ndarray:
        """(..., 3) model-space points -> (..., 3) screen x, y and depth."""
        eye, rows = self.basis()
        c = (pts - eye) @ rows.T
        z = np.maximum(c[..., 2], 1e-6)
        w, h = self.size
        cx, cy = self.centre if self.centre is not None else (w / 2, h / 2)
        x = cx + self.focal * c[..., 0] / z
        yy = cy + self.focal * c[..., 1] / z
        return np.stack([x, yy, c[..., 2]], -1)


@dataclass
class OrthoCamera(Camera):
    """Orthographic view for templates (turnarounds, UV-free proportions):
    `scale` pixels per model unit, `target` drawn at `centre` (default the
    middle). The eye sits far away along the view so culling and painter
    order work as with the perspective camera."""
    scale: float = 1.0

    def project(self, pts: np.ndarray) -> np.ndarray:
        eye, rows = self.basis()
        c = (pts - eye) @ rows.T
        w, h = self.size
        cx, cy = self.centre if self.centre is not None else (w / 2, h / 2)
        t = (np.asarray(self.target, float) - eye) @ rows.T
        return np.stack([cx + self.scale * (c[..., 0] - t[0]), cy + self.scale * (c[..., 1] - t[1]), c[..., 2]], -1)


class MatrixCamera(Camera):
    """A pinhole camera given as a 3x4 projection matrix (model space ->
    homogeneous screen), e.g. fitted to the game's own GPU packets
    (`fs7.preview.match`). Scaled so the third row gives the depth in model
    units, positive in front."""

    def __init__(self, p: np.ndarray, size=(320, 240)):
        p = np.asarray(p, float)
        p = p / np.linalg.norm(p[2, :3])
        eye = -np.linalg.solve(p[:, :3], p[:, 3])
        if p[2, :3] @ (np.zeros(3) - eye) < 0:      # the model origin is in front
            p = -p
        self.p = p
        self.eye = eye
        super().__init__(np.zeros(3), float(np.linalg.norm(eye)), size=tuple(size))

    def basis(self) -> tuple[np.ndarray, np.ndarray]:
        fwd = self.p[2, :3]
        down = self.p[1, :3] - (self.p[1, :3] @ fwd) * fwd
        down /= np.linalg.norm(down)
        return self.eye, np.stack([np.cross(down, fwd), down, fwd])

    def project(self, pts: np.ndarray) -> np.ndarray:
        h = np.asarray(pts, float) @ self.p[:, :3].T + self.p[:, 3]
        z = np.maximum(h[..., 2], 1e-6)
        return np.stack([h[..., 0] / z, h[..., 1] / z, h[..., 2]], -1)


def ortho(target, yaw: float, scale: float, size, centre=None, pitch: float = 0.0) -> OrthoCamera:
    return OrthoCamera(np.asarray(target, float), 1e6, yaw, pitch, 40.0, tuple(size), None, centre, scale)


def fit_camera(points: np.ndarray, yaw: float = 0.0, pitch: float = 10.0, size=(320, 240),
               fov: float = 40.0, margin: float = 1.12) -> Camera:
    """A camera that keeps every point (model space) in view, from any yaw."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if not len(pts):
        pts = np.zeros((1, 3))
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    # a vertical cylinder around the points, seen from any yaw at this pitch
    r = max(float(np.hypot(pts[:, 0] - centre[0], pts[:, 2] - centre[2]).max()), 1.0)
    hh = max(float(hi[1] - lo[1]) / 2, 1.0)
    p = math.radians(abs(pitch))
    half_v = math.radians(fov) / 2
    half_h = math.atan(math.tan(half_v) * size[0] / size[1])
    tall = hh * math.cos(p) + r * math.sin(p)          # screen half-height of the cylinder
    dist = max(r / math.tan(half_h), tall / math.tan(half_v)) * margin + r
    return Camera(centre, dist, yaw, pitch, fov, size)


def light_factors(normals: np.ndarray, lights: dict | None) -> np.ndarray:
    """(..., 3) unit normals (model space, y down) -> (..., 3) RGB light
    factors (1.0 = the colour as stored): the field engine's ambient colour
    plus three directional lights, 255 = 1.0 (approximation of the GTE's NCCS)."""
    if not lights:
        lights = DEFAULT_LIGHTS
    out = np.zeros(normals.shape[:-1] + (3,)) + np.array(lights["global"], float) / 255
    for i in range(3):
        d = np.array(lights[f"dir{i}"], float)
        n = np.linalg.norm(d)
        if not n:
            continue
        # the stored direction points from the light towards the model
        k = np.clip(-(normals @ (d / n)), 0, None)
        out += k[..., None] * (np.array(lights[f"color{i}"], float) / 255)
    return out


# MD1STIN's NPC lights, a typical field setup; used when a model has none
DEFAULT_LIGHTS = {"global": (87, 84, 85), "dir0": (-83, -2098, 3533), "color0": (147, 144, 145),
                  "dir1": (1536, -2443, -2910), "color1": (108, 103, 103),
                  "dir2": (-2954, -1463, -2457), "color2": (77, 77, 77)}


def rasterise(canvas: np.ndarray, scr: np.ndarray, rgb: np.ndarray, uv: np.ndarray, tex: np.ndarray,
              semi: np.ndarray, textures: list[np.ndarray], textured_scale: float = 1 / 128,
              dither: bool = True, flat: np.ndarray | None = None,
              texture_wrap: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Draw triangles (already in painter order, back first) into `canvas`
    (H, W, 3 uint8, modified and returned). scr (T, 3, 2) integer screen
    coordinates, rgb (T, 3, 3) corner colours 0-255 (may exceed 255 after
    lighting), uv (T, 3, 2) texel coordinates, tex (T,) texture index (-1
    none, -2 unknown), semi (T,) bool, flat (T,) bool: ignore the texture and
    the dither (highlighted triangles)."""
    h, w = canvas.shape[:2]
    t = len(scr)
    if not t:
        return canvas
    x = scr[..., 0].astype(np.int64)
    y = scr[..., 1].astype(np.int64)
    x0 = np.clip(x.min(1), 0, w - 1)
    x1 = np.clip(x.max(1), 0, w - 1)
    y0 = np.clip(y.min(1), 0, h - 1)
    y1 = np.clip(y.max(1), 0, h - 1)
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    onscreen = (x.max(1) >= 0) & (x.min(1) < w) & (y.max(1) >= 0) & (y.min(1) < h)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    keep = onscreen & (area != 0)
    counts = np.where(keep, bw * bh, 0)
    total = int(counts.sum())
    if not total:
        return canvas
    tri = np.repeat(np.arange(t), counts)
    start = np.cumsum(counts) - counts
    local = np.arange(total) - np.repeat(start, counts)
    px = x0[tri] + local % bw[tri]
    py = y0[tri] + local // bw[tri]
    # barycentrics at the pixel centre, vertices on integer coordinates (top-left fill rule)
    fx = px + 0.5
    fy = py + 0.5
    ax, ay = x[tri, 0], y[tri, 0]
    bx, by = x[tri, 1], y[tri, 1]
    cx, cy = x[tri, 2], y[tri, 2]
    ar = area[tri].astype(float)
    w0 = ((bx - fx) * (cy - fy) - (cx - fx) * (by - fy)) / ar
    w1 = ((cx - fx) * (ay - fy) - (ax - fx) * (cy - fy)) / ar
    w2 = 1.0 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    tri, px, py, w0, w1, w2 = tri[inside], px[inside], py[inside], w0[inside], w1[inside], w2[inside]
    if not len(tri):
        return canvas
    wts = np.stack([w0, w1, w2], -1)
    col = np.einsum("nk,nkc->nc", wts, rgb[tri].astype(float))
    tid = tex[tri]
    if flat is not None:
        f = flat[tri]
        tid = np.where(f, -1, tid)
    opaque = np.ones(len(tri), bool)
    textured = tid != -1
    if textured.any():
        idx = np.nonzero(textured)[0]
        uvi = np.einsum("nk,nkc->nc", wts[idx], uv[tri[idx]])
        texel = np.zeros((len(idx), 4), np.uint8)
        ti = tid[idx]
        for k in np.unique(ti):
            sel = ti == k
            u = np.floor(uvi[sel, 0]).astype(int)
            v = np.floor(uvi[sel, 1]).astype(int)
            if k < 0:
                texel[sel] = CHECKER[((u >> 2) + (v >> 2)) & 1]
            else:
                img = textures[k]
                def coordinate(value, size, mode):
                    if mode == 10497:  # REPEAT: wrap after interpolation, including negative coordinates
                        return value % size
                    if mode == 33648:  # MIRRORED_REPEAT
                        q = value % (2 * size)
                        return np.where(q < size, q, 2 * size - 1 - q)
                    return np.clip(value, 0, size - 1)  # CLAMP_TO_EDGE / native image
                ws, wt = texture_wrap[k] if texture_wrap is not None else (33071, 33071)
                texel[sel] = img[coordinate(v, img.shape[0], wt), coordinate(u, img.shape[1], ws)]
        opaque[idx] = texel[:, 3] > 0
        col[idx] = texel[:, :3].astype(float) * col[idx] * textured_scale
    if dither:
        d = DITHER[py & 3, px & 3].astype(float)
        if flat is not None:
            d = np.where(flat[tri], 0.0, d)
        col = col + d[:, None]
    col = (np.clip(np.rint(col), 0, 255).astype(np.uint8) >> 3) << 3
    col |= col >> 5
    tri, px, py, col, sm = tri[opaque], px[opaque], py[opaque], col[opaque], semi[tri[opaque]]
    pix = py * w + px
    flat_canvas = canvas.reshape(-1, 3)
    # opaque fragments: the last one per pixel in painter order wins
    o = ~sm
    if o.any():
        frag = np.nonzero(o)[0]
        best = np.full(h * w, -1, np.int64)
        np.maximum.at(best, pix[frag], frag)
        hit = best >= 0
        flat_canvas[hit] = col[best[hit]]
        front = best
    else:
        front = np.full(h * w, -1, np.int64)
    # semi-transparent fragments, one triangle at a time in painter order (a
    # triangle covers a pixel once), over whatever opaque fragment they cover
    if sm.any():
        frag = np.nonzero(sm)[0]
        for k in np.unique(tri[frag]):
            f = frag[tri[frag] == k]
            f = f[f > front[pix[f]]]
            p = pix[f]
            flat_canvas[p] = ((flat_canvas[p].astype(np.int16) + col[f]) // 2).astype(np.uint8)
    return canvas

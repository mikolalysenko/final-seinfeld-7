"""Posing and drawing a PreviewModel: frames, turntables, animation clips.

    from fs7.preview import load_model, render_frame, render_turntable, render_animation
    m = load_model("battle", "CLOUD")
    render_frame(m, anim=0, frame=5, yaw=30).save("cloud.png")
    render_turntable(m).save("turntable.png")          # 8 views, one row
    frames = render_animation(m, 3)                     # list of PIL images, camera fixed for the clip

Everything is 320x240 by default (the PS1's field resolution); pass
`scale` to blow the result up with nearest-neighbour pixels.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .model import PreviewModel
from .raster import HIGHLIGHT, Camera, fit_camera, light_factors, rasterise

BACKGROUND = (28, 32, 40)
OT_STEP = 4.0          # ordering-table resolution in model units (the usual otz = sz >> 2)
FLOOR = (52, 58, 70)


def posed(model: PreviewModel, mats: np.ndarray) -> np.ndarray:
    """(T, 3, 3) model-space corners for one frame's (B, 4, 4) bone matrices."""
    m = mats[model.tris.bone]                     # (T, 4, 4)
    return np.einsum("tij,tkj->tki", m[:, :3, :3], model.tris.pos) + m[:, None, :3, 3]


def corner_normals(model: PreviewModel, mats: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(T, 3, 3) model-space unit normals: the field's normal table where the
    model has them, else the triangle's own outward normal."""
    if model.tris.normal is not None:
        m = mats[model.tris.bone][:, :3, :3]
        n = np.einsum("tij,tkj->tki", m, model.tris.normal)
    else:
        a, b, c = pts[:, 0], pts[:, 1], pts[:, 2]
        n = -np.cross(b - a, c - a)
        n = np.repeat(n[:, None], 3, 1)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(ln > 0, n / np.maximum(ln, 1e-9), 0.0)


def all_points(model: PreviewModel, anim: int | None, step: int = 1) -> np.ndarray:
    """Every posed corner over an animation (or the rest pose), for framing."""
    poses = model.poses(anim)[::step]
    if not len(model.tris):
        return np.zeros((1, 3))
    return np.concatenate([posed(model, p).reshape(-1, 3) for p in poses])


def floor_grid(img: Image.Image, cam: Camera, extent: float, step: float = 256.0, y: float = 0.0) -> None:
    """Lines on the floor (y = 0, where FF7 puts a model's feet) behind the model."""
    d = ImageDraw.Draw(img)
    n = max(1, int(extent // step) + 1)
    cx, cz = float(cam.target[0]), float(cam.target[2])
    cx, cz = round(cx / step) * step, round(cz / step) * step
    for i in range(-n, n + 1):
        for a, b in (((cx + i * step, y, cz - n * step), (cx + i * step, y, cz + n * step)),
                     ((cx - n * step, y, cz + i * step), (cx + n * step, y, cz + i * step))):
            p = cam.project(np.array([a, b], float))
            if (p[:, 2] > 1).all():
                d.line([tuple(p[0, :2]), tuple(p[1, :2])], fill=FLOOR)


def draw(model: PreviewModel, mats: np.ndarray, cam: Camera, *, lighting: bool | None = None, cull: bool = True,
         dither: bool = True, highlight: np.ndarray | None = None, background=BACKGROUND,
         floor: bool = True, extent: float | None = None) -> Image.Image:
    """One frame: (B, 4, 4) bone matrices seen through `cam`. The image's
    info["bbox"] is the screen box the model covers (x0, y0, x1, y1)."""
    w, h = cam.size
    img = Image.new("RGB", (w, h), background)
    t = model.tris
    if floor:
        floor_grid(img, cam, extent if extent is not None else cam.distance)
    if not len(t):
        return img
    pts = posed(model, mats)
    rgb = t.rgb.astype(float)
    if lighting is None:
        lighting = model.lit
    if lighting:
        rgb = rgb * light_factors(corner_normals(model, mats, pts), model.lights)
    keep = np.ones(len(t), bool)
    eye, _ = cam.basis()
    if cull:
        a, b, c = pts[:, 0], pts[:, 1], pts[:, 2]
        out = -np.cross(b - a, c - a)
        keep &= (out * (eye - a)).sum(-1) > 0
    scr = cam.project(pts)
    keep &= (scr[..., 2] > 1).all(-1)
    depth = scr[..., 2].mean(-1)
    # a quad's two triangles share one ordering-table depth (AVSZ4), in OT
    # steps of OT_STEP units; within a step the polygon added last is drawn
    # first (addPrim prepends), so decals stored before the faces they sit
    # on (FF7's eyes and mouths) end up on top
    n = int(t.poly.max()) + 1
    pd = np.bincount(t.poly, depth, n) / np.maximum(np.bincount(t.poly, None, n), 1)
    ot = np.floor(pd[t.poly] / OT_STEP)
    order = np.nonzero(keep)[0]
    order = order[np.lexsort((-t.poly[order], -ot[order]))]
    flat = None
    if highlight is not None:
        hl = np.asarray(highlight, bool)
        rgb = np.where(hl[:, None, None], HIGHLIGHT.astype(float), rgb)
        flat = hl[order]
    canvas = np.array(img)
    xy = np.rint(scr[order, :, :2])
    rasterise(canvas, xy, rgb[order], t.uv[order], t.tex[order], t.semi[order],
              model.textures, model.textured_scale, dither, flat, model.texture_wrap)
    out = Image.fromarray(canvas)
    if len(xy):
        lo = np.clip(xy.reshape(-1, 2).min(0), 0, [w - 1, h - 1]).astype(int)
        hi = np.clip(xy.reshape(-1, 2).max(0), 0, [w - 1, h - 1]).astype(int)
        out.info["bbox"] = (int(lo[0]), int(lo[1]), int(hi[0]) + 1, int(hi[1]) + 1)
    return out


def _scaled(img: Image.Image, scale: int) -> Image.Image:
    return img if scale == 1 else img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def camera_for(model: PreviewModel, anim: int | None = None, yaw: float = 0.0, pitch: float = 10.0,
               size=(320, 240)) -> Camera:
    """A camera framing the rest pose (anim None) or every frame of an animation."""
    return fit_camera(all_points(model, anim), model.front + yaw, pitch, size)


def render_frame(model: PreviewModel, anim: int | str | None = None, frame: int = 0, yaw: float = 0.0,
                 pitch: float = 10.0, size=(320, 240), camera: Camera | None = None, scale: int = 1,
                 **kw) -> Image.Image:
    a = None if anim is None else model.anim_index(anim)
    poses = model.poses(a)
    cam = camera or camera_for(model, a, yaw, pitch, size)
    return _scaled(draw(model, poses[min(frame, len(poses) - 1)], cam, **kw), scale)


def turntable(model: PreviewModel, views: int = 8, anim: int | None = None, frame: int = 0, pitch: float = 10.0,
              size=(320, 240), camera: Camera | None = None, **kw) -> list[Image.Image]:
    """`views` images around the model (yaw 0 = its front), one framing for all."""
    a = None if anim is None else model.anim_index(anim)
    mats = model.poses(a)[frame]
    base = camera or fit_camera(all_points(model, a), 0.0, pitch, size)
    out = []
    for i in range(views):
        cam = Camera(base.target, base.distance, model.front + 360.0 * i / views, pitch, base.fov, size)
        out.append(draw(model, mats, cam, **kw))
    return out


def render_turntable(model: PreviewModel, views: int = 8, scale: int = 1, **kw) -> Image.Image:
    """The turntable as one row."""
    imgs = turntable(model, views, **kw)
    w, h = imgs[0].size
    sheet = Image.new("RGB", (w * len(imgs), h))
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * w, 0))
    return _scaled(sheet, scale)


def render_animation(model: PreviewModel, anim: int | str, yaw: float = 30.0, pitch: float = 10.0,
                     size=(320, 240), camera: Camera | None = None, every: int = 1, scale: int = 1,
                     **kw) -> list[Image.Image]:
    """Every `every`-th frame of an animation, the camera fixed for the clip
    (framed on all its frames, so root motion shows)."""
    a = model.anim_index(anim)
    poses = model.poses(a)
    cam = camera or camera_for(model, a, yaw, pitch, size)
    return [_scaled(draw(model, p, cam, **kw), scale) for p in poses[::every]]

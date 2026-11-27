"""Look-development sheets for kit models: the body from four sides and the head close up,
beside FF7's own model, as the PS1 draws them (fs7.preview, no Blender)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..preview import gltfmodel
from ..preview.raster import Camera, fit_camera
from ..preview.render import draw, posed


def _row(model, mats, sel, size, views, pitch=8.0) -> Image.Image:
    pts = posed(model, mats)[sel].reshape(-1, 3)
    base = fit_camera(pts, 0.0, pitch, size)
    row = Image.new("RGB", (size[0] * views, size[1]))
    for i in range(views):
        cam = Camera(base.target, base.distance, model.front + 360.0 * i / views, pitch, base.fov, size)
        row.paste(draw(model, mats, cam), (i * size[0], 0))
    return row


def sheet(glb: Path, kind: str, out: Path, head: int | None = None, title: str = "", views: int = 4,
          scale: int = 2) -> Path:
    """Body (no weapon) from `views` sides, plus the head bone's close-up."""
    g = gltfmodel.load(glb, kind)
    m = g.model
    mats = m.poses(None)[0]
    body = m.tris.bone < len(g.bones)
    rows = [_row(m, mats, body, (240, 300), views)]
    if head is not None:
        hb = g.bones.index(head) if head in g.bones else head
        rows.append(_row(m, mats, m.tris.bone == hb, (240, 200), views, 4.0))
    w = max(r.width for r in rows)
    img = Image.new("RGB", (w, sum(r.height for r in rows) + 16), (20, 22, 28))
    y = 16
    for r in rows:
        img.paste(r, (0, y))
        y += r.height
    ImageDraw.Draw(img).text((4, 2), title or Path(glb).name, fill=(220, 220, 220))
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def stack(images: list[Path], out: Path) -> Path:
    ims = [Image.open(p).convert("RGB") for p in images]
    w = max(i.width for i in ims)
    img = Image.new("RGB", (w, sum(i.height for i in ims)), (20, 22, 28))
    y = 0
    for i in ims:
        img.paste(i, (0, y))
        y += i.height
    img.save(out)
    return out

"""The cast's eyes, brows and mouths as the field engine draws them (T217).

    uv run python mod/graphics/source/models/face_sheets.py            # every sheet + faces.toml
    uv run python mod/graphics/source/models/face_sheets.py --preview out.png

Each character is a short description (LOOKS): eye shape, iris, brow, lids,
mouth, moustache. `paint` draws the 8 frames FIELD.TDB holds for a party face
(fs7.fieldmodel.faces: open, closed, closed-smiling, wide, half, mouth, mouth
open, blank) at 8x and reduces them to 32x32 and 15 colours, in FF7's layout:

* eye frames: one eye, the nose to the right (the engine mirrors it for the
  other eye); the eye sits in the rectangle x 4-27, y 16-29 that the cast's
  eye panels sample (models/native_face_panels.py), the brow above it in y
  3-14 for panels that take the whole image as FF7's heads do;
* mouth frames: across the face, centred on x 16 in the top rows (y 1-14),
  where FF7's mouth polygons look for it.

Looks follow the concept sheets (mod/graphics/concept/CA-1x): what makes each
face read at 13 pixels is the brow, the lid line and the mouth, so those are
exaggerated; irises stay small and dark as on the sheets.

Air Bud samples the full 32-pixel tile on each side of his muzzle. His
expression frames follow that eye contour. Peterman uses separate human eye
and mouth panels above the stuffed tiger.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from fs7.fieldmodel import faces as F  # noqa: E402

SS = 8                      # supersampling
BOLD = 1.3                  # brows and mouths, thicker than drawn: a field head is 20 pixels wide
N = 32
OUT = ROOT / "mod" / "models" / "field" / "faces"


def rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def shade(c, k: float) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, round(v * k)))) for v in c)


def mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


@dataclass(frozen=True)
class Brow:
    colour: tuple[int, int, int]
    outer: tuple[float, float] = (4.0, 11.5)        # x, y of the outer end (left)
    peak: tuple[float, float] = (13.0, 7.0)         # control point
    inner: tuple[float, float] = (25.5, 10.0)       # the end by the nose
    thick: tuple[float, float, float] = (1.4, 2.8, 2.6)   # outer, middle, inner
    light: float = 1.35                             # highlight on its upper edge (1 = none)


@dataclass(frozen=True)
class Eye:
    iris: tuple[int, int, int]
    half_width: float = 9.0
    up: float = 5.0             # how far the upper lid rises above the corners
    down: float = 3.6           # how far the lower lid drops
    tilt: float = 0.0           # outer corner above (+) or below (-) the inner
    peak: float = 0.45          # where the upper lid peaks, 0 outer .. 1 inner
    iris_r: float = 3.3
    pupil_r: float = 1.5
    look: tuple[float, float] = (0.6, 0.2)       # iris offset from the eye's centre
    lash: tuple[int, int, int] = (28, 16, 12)
    lash_w: float = 1.5
    flick: float = 0.0          # an outer lash flick (lashes), in pixels
    lower: tuple[int, int, int] | None = None    # lower lid line (skin shadow)
    crease: tuple[int, int, int] | None = None   # the fold above the upper lid
    bag: tuple[int, int, int] | None = None      # a pouch under the eye
    white: tuple[int, int, int] = (238, 232, 220)


@dataclass(frozen=True)
class Mouth:
    line: tuple[int, int, int]
    width: float = 9.0
    y: float = 7.5
    curve: float = 1.2          # corners above (+: a smile) or below (-) the middle
    skew: float = 0.0           # right corner higher than the left: a smirk
    upper: tuple[int, int, int] | None = None    # lip colours (None: a line mouth)
    lower_lip: tuple[int, int, int] | None = None
    lip: float = 1.3            # lip thickness
    weight: float = 1.2         # line thickness
    under: tuple[int, int, int] | None = None    # shadow under the lower lip
    tash: tuple[int, int, int] | None = None     # moustache colour
    tash_w: float = 11.0
    tash_h: float = 3.4
    tash_droop: float = 1.6
    open_h: float = 5.5
    open_w: float = 0.8         # of width
    teeth: bool = True


@dataclass(frozen=True)
class Look:
    face: int
    eye: Eye
    brow: Brow
    mouth: Mouth
    show_mouth: bool = True
    shift: tuple[int, int] = (0, 0)             # move the eye frames: a face whose models sample another part of the image
    note: str = ""
    frames: dict = field(default_factory=dict)   # per-frame overrides: {"wide": {"brow_lift": 2}}


# -- drawing ----------------------------------------------------------------------------

class Canvas:
    """A frame drawn in the sheet's own units (32 x 32). `size`, `zoom` and `origin` draw part of
    it at another size, for a battle texture: unit (x, y) lands on pixel ((x - ox) * zx, (y - oy) * zy)."""

    def __init__(self, size: tuple[int, int] = (N, N), zoom: tuple[float, float] = (1.0, 1.0),
                 origin: tuple[float, float] = (0.0, 0.0)):
        self.size, self.zoom, self.origin = size, zoom, origin
        self.img = Image.new("RGBA", (size[0] * SS, size[1] * SS), (0, 0, 0, 0))

    def _pt(self, x, y) -> tuple[float, float]:
        return (x - self.origin[0]) * self.zoom[0] * SS, (y - self.origin[1]) * self.zoom[1] * SS

    def poly(self, pts, colour, clip: Image.Image | None = None) -> None:
        layer = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon([self._pt(x, y) for x, y in pts], fill=tuple(colour) + (255,))
        self._put(layer, clip)

    def disc(self, c, r, colour, clip=None, ry: float | None = None) -> None:
        layer = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        ry = r if ry is None else ry
        a, b = self._pt(c[0] - r, c[1] - ry), self._pt(c[0] + r, c[1] + ry)
        ImageDraw.Draw(layer).ellipse([a[0], a[1], b[0], b[1]], fill=tuple(colour) + (255,))
        self._put(layer, clip)

    def stroke(self, pts, widths, colour, clip=None) -> None:
        """A band along `pts` whose thickness follows `widths` (one per point, or one number)."""
        pts = np.asarray(pts, float)
        w = np.full(len(pts), widths, float) if np.isscalar(widths) else np.asarray(widths, float)
        d = np.gradient(pts, axis=0)
        n = np.column_stack([-d[:, 1], d[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        up, dn = pts + n * w[:, None] / 2, pts - n * w[:, None] / 2
        self.poly(list(map(tuple, up)) + list(map(tuple, dn[::-1])), colour, clip)

    def mask(self, pts) -> Image.Image:
        m = Image.new("L", self.img.size, 0)
        ImageDraw.Draw(m).polygon([self._pt(x, y) for x, y in pts], fill=255)
        return m

    def _put(self, layer, clip) -> None:
        if clip is not None:
            a = np.minimum(np.asarray(layer.getchannel("A")), np.asarray(clip))
            layer.putalpha(Image.fromarray(a))
        self.img.alpha_composite(layer)

    def small(self) -> Image.Image:
        """The frame at its size: a pixel is drawn where at least 45% of it is covered."""
        w, h = self.size
        a = np.asarray(self.img, dtype=np.float64).reshape(h, SS, w, SS, 4)
        alpha = a[..., 3:4] / 255
        cover = alpha.mean((1, 3))
        colour = (a[..., :3] * alpha).sum((1, 3)) / np.maximum(alpha.sum((1, 3)), 1e-9)
        out = np.zeros((h, w, 4), np.uint8)
        on = cover[..., 0] >= .45
        out[on, :3] = np.clip(colour[on].round(), 0, 255)
        out[on, 3] = 255
        return Image.fromarray(out, "RGBA")


def bezier(a, c, b, n: int = 40) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(a, float) + 2 * t * (1 - t) * np.asarray(c, float) + t ** 2 * np.asarray(b, float)


EYE_C = (15.5, 23.0)


def eye_frame(look: Look, openness: float = 1.0, brow_lift: float = 0.0, closed: str | None = None,
              up_scale: float = 1.0, brow_tilt: float = 0.0, canvas: Canvas | None = None, brow: bool = True) -> Image.Image:
    e, b = look.eye, look.brow
    c = canvas or Canvas()
    cx, cy = EYE_C
    outer = (cx - e.half_width, cy - e.tilt / 2)
    inner = (cx + e.half_width, cy + e.tilt / 2)
    px = outer[0] + (inner[0] - outer[0]) * e.peak
    up = e.up * up_scale
    top = bezier(outer, (px, cy - 2 * up), inner)                 # the fully open upper lid
    low = bezier(outer, (cx, cy + 2 * e.down), inner)
    lid = bezier(outer, (px, cy - 2 * up * openness + 2 * e.down * (1 - openness) * .55), inner)
    if closed is None:
        almond = list(map(tuple, lid)) + list(map(tuple, low[::-1]))
        clip = c.mask(almond)
        c.poly(almond, e.white)
        # the lid's shadow on the white
        c.stroke(lid + [0, .9], 1.6, mix(e.white, e.lash, .28), clip)
        ic = (cx + e.look[0], cy + e.look[1] - (up - e.down) * .35)
        c.disc(ic, e.iris_r, shade(e.iris, .55), clip)
        c.disc(ic, e.iris_r - .8, e.iris, clip)
        c.disc((ic[0], ic[1] + .9), e.iris_r - 1.5, shade(e.iris, 1.3), clip)
        c.disc(ic, e.pupil_r, (12, 8, 8), clip)
        c.disc((ic[0] - 1.1, ic[1] - 1.2), .75, (255, 255, 255), clip)
        if e.lower is not None:
            c.stroke(low[6:-4] + [0, .35], .95, e.lower)
        widths = e.lash_w * (.75 + .5 * np.sin(np.linspace(0, np.pi, len(lid))))
        c.stroke(lid, widths, e.lash)
        if e.flick:
            c.stroke(bezier(outer, (outer[0] - e.flick * .6, outer[1] - e.flick * .3),
                            (outer[0] - e.flick, outer[1] - e.flick), 12), np.linspace(1.3, .7, 12), e.lash)
        if e.crease is not None and openness > .7:
            c.stroke(bezier((outer[0] + 1.5, outer[1] - 2.2), (px, cy - 2 * up - 3.0), (inner[0] - 1.5, inner[1] - 2.0)),
                     .95, e.crease)
    else:
        sag = 2 * e.down * .75
        mid = (cx, cy + sag) if closed == "closed" else (cx, cy - 2 * up * .55)
        line = bezier((outer[0], outer[1] + (.6 if closed == "closed" else 1.2)), mid,
                      (inner[0], inner[1] + (.6 if closed == "closed" else 1.2)))
        widths = e.lash_w * (.7 + .45 * np.sin(np.linspace(0, np.pi, len(line))))
        c.stroke(line, widths, e.lash)
        if e.flick:
            c.stroke(bezier(line[0], (outer[0] - e.flick * .6, outer[1] + .4), (outer[0] - e.flick, outer[1] - e.flick * .5), 12),
                     np.linspace(1.2, .7, 12), e.lash)
    if e.bag is not None:
        c.stroke(bezier((outer[0] + 2.5, cy + e.down + 1.6), (cx, cy + 2 * e.down + 2.6), (inner[0] - 1.5, cy + e.down + 1.2)),
                 .95, e.bag)
    if not brow:
        return c.small()
    # the brow
    lift = np.array([0, -brow_lift])
    o, p, i = np.asarray(b.outer) + lift + [0, brow_tilt], np.asarray(b.peak) + lift, np.asarray(b.inner) + lift - [0, brow_tilt]
    line = bezier(o, p, i)
    t = np.linspace(0, 1, len(line))
    widths = np.interp(t, [0, .5, 1], b.thick) * BOLD
    c.stroke(line, widths, b.colour)
    if b.light != 1:
        c.stroke(line - np.column_stack([np.zeros(len(line)), widths * .28]), widths * .38, shade(b.colour, b.light))
    return c.small()


MOUTH_X = 15.5


def mouth_frame(look: Look, open_: bool = False, canvas: Canvas | None = None, bold: float = BOLD) -> Image.Image:
    m = look.mouth
    c = canvas or Canvas()
    y = m.y
    if m.tash is not None:
        # a moustache: two drooping halves under the nose, covering the upper lip
        ty = y - m.tash_h * .55 - (1.0 if not open_ else 1.4)
        for s in (-1, 1):
            top = bezier((MOUTH_X, ty - m.tash_h * .5), (MOUTH_X + s * m.tash_w * .3, ty - m.tash_h * .75),
                         (MOUTH_X + s * m.tash_w * .5, ty + m.tash_droop))
            bot = bezier((MOUTH_X, ty + m.tash_h * .45), (MOUTH_X + s * m.tash_w * .28, ty + m.tash_h * .75),
                         (MOUTH_X + s * m.tash_w * .5, ty + m.tash_droop))
            c.poly(list(map(tuple, top)) + list(map(tuple, bot[::-1])), m.tash)
            c.stroke(top[2:-6] + [0, .55], .8, shade(m.tash, 1.3))
            c.stroke(bot[2:-3] - [0, .3], .8, shade(m.tash, .7))
    width = m.width * BOLD
    # `bold`: line weight; BOLD suits a field head 20 pixels wide, a battle texture takes a finer line
    left = (MOUTH_X - width / 2, y - m.curve + m.skew / 2)
    right = (MOUTH_X + width / 2, y - m.curve - m.skew / 2)
    if not open_:
        line = bezier(left, (MOUTH_X, y + m.curve), right)
        if m.skew and m.upper is None:
            # a smirk: level from the left, the right end hooks up; one even stroke, not a slanted bar
            line = bezier((left[0], y), (MOUTH_X + width * .22, y + .45), (right[0], y - abs(m.skew)))
            if m.skew < 0:
                line = line[::-1] * [-1, 1] + [2 * MOUTH_X, 0]
        if m.upper is not None:
            widths = m.lip * np.sin(np.linspace(0, np.pi, len(line))) ** .6
            c.stroke(line - np.column_stack([np.zeros(len(line)), widths * .45]), widths, m.upper)
            c.stroke(line + np.column_stack([np.zeros(len(line)), widths * .6]), widths * 1.25, m.lower_lip or m.upper)
        even = m.skew and m.upper is None
        c.stroke(line, m.weight * bold * (.82 if even else .75 + .35 * np.sin(np.linspace(0, np.pi, len(line)))), m.line)
        if m.under is not None:
            c.stroke(bezier((MOUTH_X - width * .22, y + m.curve + 2.3), (MOUTH_X, y + m.curve + 2.9),
                            (MOUTH_X + width * .22, y + m.curve + 2.3), 12), .95, m.under)
    else:
        w = width * m.open_w
        top = bezier((MOUTH_X - w / 2, y - .4), (MOUTH_X, y - 1.6), (MOUTH_X + w / 2, y - .4))
        bot = bezier((MOUTH_X - w / 2, y - .4), (MOUTH_X, y + 2 * m.open_h - 1.0), (MOUTH_X + w / 2, y - .4))
        hole = list(map(tuple, top)) + list(map(tuple, bot[::-1]))
        clip = c.mask(hole)
        c.poly(hole, (52, 16, 18))
        if m.teeth:
            c.poly([(MOUTH_X - w / 2, y - 2), (MOUTH_X + w / 2, y - 2), (MOUTH_X + w / 2, y + .9), (MOUTH_X - w / 2, y + .9)],
                   (240, 236, 226), clip)
        c.disc((MOUTH_X, y + m.open_h + .6), w * .3, (176, 70, 70), clip, ry=1.6)
        lipc = m.upper or m.line
        c.stroke(top, m.weight * .9, lipc)
        c.stroke(bot, m.weight * (1.0 if m.upper is None else 1.4), m.lower_lip or lipc)
    return c.small()


@dataclass(frozen=True)
class Retriever:
    face: int = 4
    show_mouth: bool = False  # The dog's tongue and muzzle are modelled.


def retriever_sheet() -> Image.Image:
    from air_bud_field import eye_image
    sheet = Image.new("RGBA", (N * len(F.FRAMES), N))
    eye = eye_image()
    for i, state in enumerate(F.FRAMES[:F.EYE_FRAMES]):
        frame = Image.new("RGBA", (N, N))
        pen = ImageDraw.Draw(frame)
        if state == "open":
            frame = eye
        elif state == "wide":
            frame.paste(eye.resize((34, 36), Image.Resampling.NEAREST), (-1, -2))
        elif state == "half":
            # The upper lid moves down over the iris; the lower lid stays put.
            frame.paste(eye.crop((0, 16, 32, 32)), (0, 16))
            pen.line([(5, 17), (13, 15), (20, 15), (26, 17)], fill=(67, 39, 17, 255), width=3)
        else:
            mid = 16 if state == "smile" else 20
            pen.line([(5, 18), (11, mid), (19, mid), (26, 18)], fill=(67, 39, 17, 255), width=3)
        sheet.paste(frame, (i * N, 0))
    return sheet


def paint(look: Look | Retriever) -> Image.Image:
    """The face's sheet: 8 frames (2 for a face past 9) side by side, reduced to 15 colours."""
    if isinstance(look, Retriever):
        return retriever_sheet()
    fr = look.frames
    frames = {
        "open": eye_frame(look, **fr.get("open", {})),
        "closed": eye_frame(look, closed="closed", **fr.get("closed", {"brow_lift": -.6})),
        "smile": eye_frame(look, closed="smile", **fr.get("smile", {"brow_lift": .6})),
        "wide": eye_frame(look, **fr.get("wide", {"up_scale": 1.3, "brow_lift": 1.8})),
        "half": eye_frame(look, **fr.get("half", {"openness": .5, "brow_lift": -1.0})),
        "mouth": mouth_frame(look),
        "mouth-open": mouth_frame(look, True),
        "blank": Image.new("RGBA", (N, N), (0, 0, 0, 0)),
    }
    names = F.FRAMES if look.face < F.BLINKING else F.SHORT
    sheet = Image.new("RGBA", (N * len(names), N), (0, 0, 0, 0))
    for k, name in enumerate(names):
        frame = frames[name]
        if look.shift != (0, 0) and not name.startswith(("mouth", "blank")):
            moved = Image.new("RGBA", (N, N), (0, 0, 0, 0))
            moved.paste(frame, look.shift)
            frame = moved
        sheet.paste(frame, (k * N, 0))
    words, idx = F.reduce(sheet)
    from fs7.tim import to_rgba
    pal = np.array([to_rgba(w) for w in words], np.uint8)
    return Image.fromarray(pal[idx], "RGBA")


# -- the cast ---------------------------------------------------------------------------

SKIN = rgb("e2b08c")
LINE = shade(SKIN, .55)             # a fold in the skin
SOFT = shade(SKIN, .74)

DARK = rgb("2a1810")
LOOKS: dict[str, Look | Retriever] = {
    # Jerry: heavy dark brows, round dark eyes, a closed smirk, one corner up (Mikola: "its ok to
    # have a smirk but wide teeth grin is too much")
    "jerry": Look(0,
                  Eye(rgb("4a2c18"), half_width=9.0, up=5.4, down=3.4, iris_r=3.3, lash_w=1.5, lower=SOFT, crease=SOFT),
                  Brow(rgb("2e1a10"), (3.5, 12.0), (12.0, 6.0), (26.5, 10.5), (1.6, 3.3, 3.0)),
                  Mouth(rgb("6e3426"), width=10.5, y=7.6, curve=.9, skew=1.9, weight=1.3)),
    # Susan: soft light-brown brows, friendly hazel eyes, lashes, a warm smile
    "susan": Look(1,
                  Eye(rgb("5f7a3c"), half_width=8.6, up=5.6, down=3.6, tilt=.8, iris_r=3.5, lash=rgb("3a2416"),
                      lash_w=1.5, flick=1.6, crease=SOFT),
                  Brow(rgb("8a5f38"), (4.5, 11.5), (12.0, 7.5), (25.0, 10.8), (1.0, 1.9, 1.7)),
                  Mouth(rgb("8a3c34"), width=9.5, y=7.0, curve=1.8, upper=rgb("c4665c"), lower_lip=rgb("d27a6e"),
                        lip=1.2, weight=1.0)),
    # George: small worried eyes (the glasses are on the model), brows climbing to the middle, a frown
    "george": Look(2,
                   Eye(rgb("4a3020"), half_width=6.6, up=4.2, down=3.0, iris_r=2.6, pupil_r=1.3, lash_w=1.3,
                       lower=SOFT, bag=LINE),
                   Brow(rgb("3a2416"), (5.5, 13.0), (14.0, 10.0), (24.5, 7.0), (1.2, 2.0, 2.2)),
                   Mouth(rgb("6e3426"), width=8.5, y=8.5, curve=-1.5, weight=1.3, open_h=4.5)),
    # Elaine: strong dark arched brows, big brown eyes with lashes, red lips
    "elaine": Look(3,
                   Eye(rgb("5a3418"), half_width=9.4, up=6.0, down=3.6, tilt=1.0, iris_r=3.8, pupil_r=1.6,
                       lash=rgb("1c0e0a"), lash_w=1.9, flick=2.2, crease=SOFT),
                   Brow(rgb("2a160e"), (3.5, 11.0), (11.0, 5.5), (25.5, 9.8), (1.2, 2.6, 2.2)),
                   Mouth(rgb("7a1e22"), width=9.5, y=7.0, curve=1.0, skew=.8, upper=rgb("b0282e"),
                         lower_lip=rgb("c83c3c"), lip=1.5, weight=1.0)),
    "air_bud": Retriever(),
    # Frank: bulging furious eyes, pouches, sandy-grey brows pulled down, a scowl under a thin moustache
    "frank": Look(5,
                  Eye(rgb("5a4630"), half_width=8.4, up=5.8, down=4.0, iris_r=2.7, pupil_r=1.4, look=(.4, 0), lash_w=1.3,
                      lower=LINE, bag=LINE, crease=LINE),
                  Brow(rgb("8f7a5c"), (4.0, 8.0), (14.0, 8.0), (26.0, 13.0), (1.4, 2.4, 2.6)),
                  Mouth(rgb("5e2c22"), width=10.0, y=9.5, curve=-1.8, weight=1.4,
                        tash=rgb("9a8468"), tash_w=10.0, tash_h=2.0, tash_droop=1.0, open_h=5.0)),
    # Kramer: tall wide-open eyes, long dark brows high on the forehead, a straight thin mouth
    "kramer": Look(6,
                   Eye(rgb("4e3018"), half_width=8.4, up=6.4, down=3.6, iris_r=3.0, pupil_r=1.4, look=(.3, 0), lash_w=1.4,
                       lower=SOFT),
                   Brow(rgb("3a2010"), (3.5, 8.5), (13.0, 3.5), (26.0, 7.5), (1.4, 2.8, 2.4)),
                   Mouth(rgb("6e3426"), width=11.5, y=7.5, curve=.3, weight=1.3, open_h=6.5, open_w=.7)),
    # Peterman: a low straight brow, a blue-grey iris and firm, level lips.
    "peterman": Look(7, Eye(rgb("465d68"), half_width=9.6, up=4.4, down=3.1, iris_r=3.3, lower=SOFT),
                     Brow(rgb("493c36"), (3, 10), (13, 7.5), (26, 11), (2.0, 3.0, 2.8)),
                     Mouth(rgb("713e32"), width=16, y=7.8, curve=.5, weight=1.5, teeth=False)),
    # Uncle Leo: bushy grey brows, crinkled delighted eyes, the big grey moustache ("Hello!")
    "uncle_leo": Look(8,
                      Eye(rgb("4a3828"), half_width=7.6, up=4.6, down=3.0, iris_r=2.8, pupil_r=1.4, lash_w=1.3, lower=LINE,
                          bag=LINE, crease=LINE),
                      Brow(rgb("8a8680"), (3.5, 11.5), (12.0, 5.5), (26.0, 9.5), (2.2, 3.6, 3.2)),
                      Mouth(rgb("6e3426"), width=8.0, y=10.0, curve=1.2, weight=1.2,
                            tash=rgb("8a8680"), tash_w=15.0, tash_h=4.2, tash_droop=2.2, open_h=4.0)),
    # Newman (face 21: an eye and a mouth, no blink): small smug eyes behind the model's glasses.
    "newman": Look(21,
                   Eye(rgb("3a2a1e"), half_width=7.0, up=3.6, down=2.8, iris_r=2.6, pupil_r=1.3, lash_w=1.4, lower=LINE),
                   Brow(rgb("2a1a12"), (4.5, 10.0), (14.0, 8.0), (25.5, 12.0), (1.4, 2.6, 2.6)),
                   Mouth(rgb("6e3426"), width=15.0, y=12.0, curve=1.9, skew=2.5, weight=1.5, teeth=True), shift=(0, -6)),
}


def toml(looks: dict[str, Look | Retriever]) -> str:
    out = ["# The eyes and mouths the field engine draws (fs7.fieldmodel.faces; docs/MODELS.md \"Faces\").",
           "# Written by mod/graphics/source/models/face_sheets.py: edit the looks there and run it again.", ""]
    for name, look in looks.items():
        out += [f"[{name}]", f"face = {look.face}", f'sheet = "{name}.png"', f"mouth = {str(look.show_mouth).lower()}", ""]
    return "\n".join(out)


def mock(look: Look | Retriever, sheet: Image.Image, scale: int = 5) -> Image.Image:
    """Every eye frame as a face: both eyes (the second mirrored), the mouth under them."""
    tiles = []
    for k in range(5 if look.face < F.BLINKING else 1):
        eye = sheet.crop((k * N, 0, (k + 1) * N, N))
        mouth = sheet.crop(((6 if k == 3 else 5) * N, 0, (7 if k == 3 else 6) * N, N)) if look.face < F.BLINKING else \
            sheet.crop((N, 0, 2 * N, N))
        face = Image.new("RGBA", (60, 50), SKIN + (255,))
        face.alpha_composite(eye.crop((0, 0, 29, N)), (1, 0))
        face.alpha_composite(eye.crop((0, 0, 29, N)).transpose(Image.FLIP_LEFT_RIGHT), (30, 0))
        if look.show_mouth:
            face.alpha_composite(mouth.crop((0, 0, N, 16)), (14, 33))
        tiles.append(face.resize((face.width * scale, face.height * scale), Image.NEAREST))
    out = Image.new("RGBA", (sum(t.width + 4 for t in tiles), tiles[0].height), (30, 30, 40, 255))
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width + 4
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--preview", type=Path, help="also write a sheet of mock faces here")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, look in LOOKS.items():
        if args.names and name not in args.names:
            continue
        sheet = paint(look)
        sheet.save(args.out / f"{name}.png")
        rows.append(mock(look, sheet))
        print(f"{name}: face {look.face}, {len(set(sheet.getdata())) - 1} colours")
    if not args.names:
        (args.out / F.CONFIG).write_text(toml(LOOKS))
    if args.preview and rows:
        out = Image.new("RGBA", (max(r.width for r in rows), sum(r.height + 4 for r in rows)), (30, 30, 40, 255))
        y = 0
        for r in rows:
            out.paste(r, (0, y))
            y += r.height + 4
        out.save(args.preview)


if __name__ == "__main__":
    main()

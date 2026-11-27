"""Plates: what is behind the cast in a cut, as 320x224 frames (one per movie frame).

A cut's `plate` says which:

    {"ff7": True}                      FF7's own frames, untouched
    {"ff7": True, "erase": [[frame, x0, y0, x1, y1], ...]}
                                       FF7's frames with the keyed box smudged over from the
                                       pixels around it: enough where the background is light,
                                       dark or out of focus and the cast covers most of the box
                                       ("feather": pixels: just inside the box's edge the
                                       frame shows through, so the smudge has no hard border)
    {"ff7": True, "clean": True}       FF7's frames with FF7's figures taken out as silhouettes and
                                       filled with FF7's own pixels from other frames (fs7.cine.clean;
                                       the spec in <cut>.clean.json beside the cut, or inline)
    {"ff7": True, "hold": 238}         one FF7 frame held for the whole cut (a clean frame just
                                       before a figure comes into it)
    {"ff7": True, "retime": [[frame, source frame], ...], "pan": [[frame, zoom, dx, dy], ...]}
                                       FF7's frames from elsewhere in the movie (keyed, linear
                                       between rows), under a keyed zoom and shift: clean footage
                                       from just after something leaves the picture, played under
                                       the frames it covers (OPENINGE's title: the city after FF7's
                                       logo has faded, run backwards under the logo's frames and
                                       pulled back as FF7's camera pulls back). With "erase"
                                       (a box in the source frame, keyed like the smudge's) the
                                       box is smudged over before the zoom: one cleaned FF7
                                       frame held under a push-in (JENOVA_E's close-ups)
    {"video": "work:…/plate.mp4"}      a ready-made plate clip, one frame per cut frame
    {"color": [r, g, b]}               flat colour
    {"keys": "work:movie-cast/plates/EARITHDD",      clean keyframes cNNN.png: FF7 frames NNN
     "erase": [[frame, x0, y0, x1, y1], ...],        with the people edited out (tools/cast3d/edit.py)
     "use": [155, 175]}                              (default: the keys inside the cut's frames)
        FF7's frame outside the erase box (the box is keyed, linear between rows; 320x224
        pixels), and inside it the two nearest clean keys, each slid onto the frame by phase
        correlation on the untouched background, crossfaded by distance, feathered at the edge.
        Without "erase" the whole frame is the keys (crossfaded): for cuts where FF7's figure
        fills the picture.
    {"keys": …, "still": 215, "pan": [[frame, zoom, dx, dy], ...]}
        one clean key as a still under a keyed 2D move (zoom about the centre, then a shift in
        pixels), for a camera move the key can't follow by itself.

`"front": level` (with "ff7" + "erase") keeps FF7's own foreground in front of the cast:
whatever is darker than `level` (0-255) in big shapes (passers-by and vehicles crossing close
to the camera as silhouettes) is left out of the smudge's sources, so it does not smear into
the box, and `front_matte` gives its mask, which `fs7 cine render` lays back over the cast.

    {"fn": "module:function"}          the plate from a function beside the cuts: `module.py` in the
                                       cut's folder (or in mod/movies/cine/, shared by several
                                       movies), `function(f, ff7, cut)` -> the (224, 320, 3) plate of
                                       movie frame f; `ff7(g)` is FF7's frame g (float32), any frame
                                       of the movie. For what the keyed plates can't say: a patch of
                                       clean sky copied over something, a tracked box, a blend.

`"front": "module:function"` is a foreground matte from such a function: `function(frame, f)` ->
0-1 (224, 320), 1 where FF7's own frame (uint8) must stay in front of everything rendered (a
helicopter crossing in front of what a cut replaces, picked out by its colour). It works with
any plate that has the movie's frames.

`"over": "module:function"` is a foreground *picture* from such a function: `function(frame, f)`
-> (224, 320, 4), colour (0-255) and how solid it is (0-1) per pixel, laid over everything
rendered after `"front"`. For FF7 pixels that belong in front of the cast but are not in frame
f as they should be seen (NIVLSFS: the flames in front of his legs, taken from the clean fire
after FF7's figure has gone, where frame f still has that figure's legs).

`"source_max": level` (with a smudge): pixels brighter than `level` are no source for the smudge,
so chrome or a lamp beside the box does not smear into a dark box.

`"unletter": True` (any plate made from FF7's frames): FF7's burnt-in lettering is taken out of
them first (`unlettered`: the movie spec's [subtitles] says where and when it shows), so a line
of FF7's dialog is not smudged into the plate or left standing beside the cast (JENOVA_E).

Any of them takes "blur": pixels and "gain": brightness. The edit model sometimes returns a
key lighter or bluer than the footage it came from, so keys are **matched** to FF7 before use:
in the erase mode each key takes the mean and spread of FF7's frame outside the box (per
colour channel), and a still takes those of `"match": [frame, x0, y0, x1, y1]`, a patch of
background in an FF7 frame, when given.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import config
from .cuts import CineError, Cut, resolve

W, H = 320, 224


def to_canvas(frame: np.ndarray) -> np.ndarray:
    """Native picture -> Cine's square-pixel 320x224 working canvas.

    The ending movies encode 640x192 half-width pixels. Their display picture
    is 320x192; extend sixteen edge rows above and below without stretching it.
    Edge extension prevents resampling a dark seam into the native boundary. The
    padding is a working border only, removed before encoding, not a change
    to the ending module's native y=40 placement.
    """
    if frame.shape == (H, W, 3):
        return frame
    if frame.shape != (192, 640, 3):
        raise CineError(f"unsupported native movie picture {frame.shape}")
    from PIL import Image
    picture = np.asarray(Image.fromarray(frame).resize((W, 192), Image.LANCZOS))
    return np.pad(picture, ((16, 16), (0, 0), (0, 0)), mode="edge")


def source_frame(movie, f: int) -> np.ndarray:
    """Read a movie frame in the coordinates used by cameras and masks."""
    return to_canvas(movie.decode(movie.frames[f]))


def from_canvas(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Working canvas, optionally supersampled, -> native encoded pixels."""
    from PIL import Image
    scale = frame.shape[1] // W
    if scale < 1 or frame.shape != (H * scale, W * scale, 3):
        raise CineError(f"invalid Cine canvas {frame.shape}")
    if (width, height) == (W, H):
        return np.asarray(Image.fromarray(frame).resize((W, H), Image.LANCZOS))
    if (width, height) != (640, 192):
        raise CineError(f"unsupported movie dimensions {width}x{height}")
    picture = frame[16 * scale:208 * scale]
    return np.asarray(Image.fromarray(picture).resize((width, height), Image.LANCZOS))


def _keys(folder: Path) -> dict[int, np.ndarray]:
    from PIL import Image
    out = {}
    for p in sorted(folder.glob("c*.png")):
        if p.stem[1:].isdigit():
            out[int(p.stem[1:])] = np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)).astype(np.float32)
    return out


def _interp(rows: list, frame: int) -> list[float]:
    rows = sorted(rows, key=lambda r: r[0])
    if frame <= rows[0][0]:
        return list(rows[0][1:])
    for a, b in zip(rows, rows[1:]):
        if frame <= b[0]:
            t = (frame - a[0]) / (b[0] - a[0])
            return [x + (y - x) * t for x, y in zip(a[1:], b[1:])]
    return list(rows[-1][1:])


def _shift(frame: np.ndarray, key: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    """(dy, dx) that slides `key` onto `frame`, from phase correlation outside the mask."""
    if mask.mean() > 0.85:
        return 0, 0
    f, k = frame.mean(-1).copy(), key.mean(-1).copy()
    f[mask] = f[~mask].mean()
    k[mask] = k[~mask].mean()
    win = np.outer(np.hanning(H), np.hanning(W))
    r = np.fft.fft2(f * win) * np.conj(np.fft.fft2(k * win))
    r /= np.maximum(np.abs(r), 1e-9)
    c = np.fft.ifft2(r).real
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    dy = dy - H if dy > H // 2 else dy
    dx = dx - W if dx > W // 2 else dx
    if abs(dy) > 24 or abs(dx) > 24:            # a wild match: trust the key where it is
        return 0, 0
    return int(dy), int(dx)


def _moved(key: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.roll(key, (dy, dx), (0, 1))
    if dy > 0: out[:dy] = out[dy:dy + 1]
    if dy < 0: out[dy:] = out[dy - 1:dy]
    if dx > 0: out[:, :dx] = out[:, dx:dx + 1]
    if dx < 0: out[:, dx:] = out[:, dx - 1:dx]
    return out


def _tone(key_px: np.ndarray, ref_px: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(gain, key mean, reference mean) that carry the key's pixels onto the reference's tone:
    one contrast gain for all three channels (per-channel gains twist the hues), each
    channel's own mean."""
    lum = lambda a: a @ np.array([0.299, 0.587, 0.114], np.float32)
    gain = min(max(float(lum(ref_px).std()) / max(float(lum(key_px).std()), 1e-3), 0.5), 2.0)
    return gain, key_px.mean(0), ref_px.mean(0)


def _matched(key: np.ndarray, ref: np.ndarray, where: np.ndarray) -> np.ndarray:
    """`key` with its mean and spread over `where` (a mask) set to `ref`'s there."""
    if where.sum() < 64:
        return key
    gain, k_mean, r_mean = _tone(key[where], ref[where])
    return np.clip((key - k_mean) * gain + r_mean, 0, 255)


def _zoomed(img: np.ndarray, zoom: float, dx: float, dy: float) -> np.ndarray:
    from PIL import Image
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    # output pixel (x, y) samples the source at centre + ((x, y) - centre - shift) / zoom
    a = 1.0 / zoom
    coeffs = (a, 0, W / 2 - (W / 2 + dx) * a, 0, a, H / 2 - (H / 2 + dy) * a)
    return np.asarray(im.transform((W, H), Image.AFFINE, coeffs, Image.BICUBIC)).astype(np.float32)


_HOOKS: dict = {}


def hook(spec: str, base: Path):
    """`module:function` -> the function, from `module.py` in the cut's folder or, failing
    that, in mod/movies/cine/ (what several movies share). The module is loaded once per file
    and change, with its own folder and the shared one importable."""
    import importlib.util
    import sys
    from .cuts import root
    module, _, name = spec.partition(":")
    path = next((d / f"{module}.py" for d in (base, root()) if (d / f"{module}.py").exists()), None)
    if path is None or not name:
        raise CineError(f"no plate function {spec!r}: want module:function, module.py in {base} or {root()}")
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _HOOKS:
        for d in (str(root()), str(path.parent)):
            if d not in sys.path:
                sys.path.insert(0, d)
        mod_spec = importlib.util.spec_from_file_location(f"cine_hook_{abs(hash(key))}", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        _HOOKS[key] = mod
    fn = getattr(_HOOKS[key], name, None)
    if not callable(fn):
        raise CineError(f"{path} has no function {name}")
    return fn


def front(cut: Cut, frame: np.ndarray, f: int) -> np.ndarray | None:
    """The cut's foreground matte for FF7's `frame` (movie frame f), 0-1 (224, 320); None when
    the cut keeps nothing of FF7's in front. `"front"` is a brightness level (`front_matte`) or
    `module:function` (`hook`)."""
    spec = cut.plate.get("front")
    if spec is None:
        return None
    if isinstance(spec, str):
        return np.clip(np.asarray(hook(spec, cut.path.parent)(frame, f), np.float32), 0, 1)
    return front_matte(frame, float(spec))


def over(cut: Cut, frame: np.ndarray, f: int) -> np.ndarray | None:
    """The cut's foreground picture for movie frame f (`"over": "module:function"`): (224, 320, 4)
    float32, colour 0-255 and solidity 0-1; None when the cut has none. `frame` is FF7's frame f."""
    spec = cut.plate.get("over")
    if spec is None:
        return None
    a = np.asarray(hook(spec, cut.path.parent)(frame, f), np.float32)
    if a.shape != (H, W, 4):
        raise CineError(f"{cut.name}: foreground function {spec} returned {a.shape}, want ({H}, {W}, 4)")
    a[..., :3] = np.clip(a[..., :3], 0, 255)
    a[..., 3] = np.clip(a[..., 3], 0, 1)
    return a


def front_matte(frame: np.ndarray, level: float, grain: int = 4) -> np.ndarray:
    """0-1 mask (224 x 320) of FF7's foreground silhouettes in `frame`: darker than `level`,
    in shapes at least `grain` pixels thick (a boot or a shadow in the background is not
    one), with a soft edge."""
    from PIL import Image, ImageFilter
    lum = frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    dark = Image.fromarray(((lum < level) * 255).astype(np.uint8))
    k = 2 * int(grain) + 1
    opened = dark.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k + 2))
    return np.asarray(opened.filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32) / 255


def unlettered(movie, table: dict) -> dict[int, np.ndarray]:
    """FF7's frames with its burnt-in lettering erased, {frame: picture}, for the frames that
    carry any. `table` is a movie spec's [subtitles] (docs/FMV.md "Subtitles"): its `band` and
    the frames of its lines and `erase` ranges, which are the old lettering's own. The eraser
    is the encoder's (`blank = "text"`: thin bright strokes that hold still inside the band,
    filled from the pixels around them)."""
    import dataclasses
    from .. import subtitles
    problems: list[str] = []
    subs = subtitles.parse({**table, "blank": "text"}, "plate", problems)
    if subs is None or problems:
        raise CineError("unletter: " + "; ".join(problems or ["no [subtitles] table"]))
    out: dict[int, np.ndarray] = {}
    last = len(movie.frames) - 1
    for a, b in subs.erase_ranges():
        run = list(range(max(a, 0), min(b, last) + 1))
        held = [movie.decode(movie.frames[f]) for f in run]
        if not held:
            continue
        h, w = held[0].shape[:2]
        eraser = subtitles.Lettering(dataclasses.replace(subs, lines=[]), None, w, h)
        mask = eraser.lettering_mask(held)
        for f, img in zip(run, held):
            out[f] = subtitles.inpaint(img, mask)
    return out


_UNLETTERED: dict[str, dict[int, np.ndarray]] = {}


def _spec_unlettered(name: str, movie) -> dict[int, np.ndarray]:
    """`unlettered` by the movie's own spec, mod/movies/<NAME>.toml (once per run)."""
    if name not in _UNLETTERED:
        import tomllib
        spec = config.MOD / "movies" / f"{name}.toml"
        table = tomllib.loads(spec.read_text()).get("subtitles") if spec.exists() else None
        if not table:
            raise CineError(f"{name}: \"unletter\" needs a [subtitles] table in {spec}")
        _UNLETTERED[name] = unlettered(movie, table)
    return _UNLETTERED[name]


def _too_bright(frame: np.ndarray, plate: dict) -> np.ndarray:
    """`"source_max": level`: pixels brighter than this (0-255, grown a little) are no source for
    the smudge, so a bright thing beside the box (chrome, a lamp) does not smear into a dark box."""
    if plate.get("source_max") is None:
        return np.zeros(frame.shape[:2], bool)
    from PIL import Image, ImageFilter
    lum = frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    bright = Image.fromarray(((lum > float(plate["source_max"])) * 255).astype(np.uint8))
    return np.asarray(bright.filter(ImageFilter.MaxFilter(5))) > 0


def frames(cut: Cut, movie) -> list[np.ndarray]:
    """The cut's plate, one uint8 (224, 320, 3) picture per frame."""
    from PIL import Image, ImageFilter
    p = cut.plate
    n = cut.frames
    rng = range(cut.first, cut.last + 1)

    def ff7(f):
        if movie is None:
            raise CineError(f"{cut.name}: the plate needs FF7's frames (base disc not readable?)")
        if p.get("unletter"):
            clean = _spec_unlettered(cut.movie, movie)
            if f in clean:
                return to_canvas(clean[f]).astype(np.float32)
        return source_frame(movie, f).astype(np.float32)

    if p.get("clean") and p.get("ff7"):
        from . import clean
        if movie is None:
            raise CineError(f"{cut.name}: the clean plate needs FF7's frames (base disc not readable?)")
        out = clean.frames(cut, ff7)
    elif p.get("fn"):
        fn = hook(p["fn"], cut.path.parent)
        out = [np.asarray(fn(f, ff7, cut), np.float32) for f in rng]
        bad = [a.shape for a in out if a.shape != (H, W, 3)]
        if bad:
            raise CineError(f"{cut.name}: plate function {p['fn']} returned {bad[0]}, want ({H}, {W}, 3)")
    elif p.get("color") is not None:
        out = [np.full((H, W, 3), p["color"], np.float32)] * n
    elif p.get("video"):
        from .. import movie as mv
        path = resolve(p["video"], cut.path.parent)
        if not path.exists():
            raise CineError(f"{cut.name}: plate video {path} not found")
        out = [f.astype(np.float32) for f in mv.read_video(path, W, H, n)]
    elif p.get("keys"):
        folder = resolve(p["keys"], cut.path.parent)
        keys = _keys(folder)
        if p.get("still") is not None:
            if p["still"] not in keys:
                raise CineError(f"{cut.name}: no clean key c{p['still']}.png in {folder}")
            pan = p.get("pan") or [[cut.first, 1.0, 0, 0]]
            still = keys[p["still"]]
            if p.get("match"):
                # the tone of FF7's frame in the patch, against the key as that frame shows it
                mf, x0, y0, x1, y1 = (int(v) for v in p["match"])
                where = np.zeros((H, W), bool)
                where[y0:y1 + 1, x0:x1 + 1] = True
                shown, ref = _zoomed(still, *_interp(pan, mf)), ff7(mf)
                gain, k_mean, r_mean = _tone(shown[where], ref[where])
                still = np.clip((still - k_mean) * gain + r_mean, 0, 255)
            out = [_zoomed(still, *_interp(pan, f)) for f in rng]
        else:
            use = sorted(p.get("use") or [k for k in keys if cut.first <= k <= cut.last])
            missing = [k for k in use if k not in keys]
            if missing or not use:
                raise CineError(f"{cut.name}: clean keys missing in {folder}: {missing or 'none in the cut'}")
            out = []
            for f in rng:
                fr = ff7(f)
                if p.get("erase"):
                    x0, y0, x1, y1 = (int(round(v)) for v in _interp(p["erase"], f))
                    m = np.zeros((H, W), bool)
                    m[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True
                else:
                    m = np.ones((H, W), bool)
                lo = max([k for k in use if k <= f], default=use[0])
                hi = min([k for k in use if k >= f], default=use[-1])
                t = 0.0 if hi == lo else (f - lo) / (hi - lo)
                fill = sum(w * _matched(_moved(keys[k], *_shift(fr, keys[k], m)), fr, ~m)
                           for k, w in ((lo, 1 - t), (hi, t)) if w > 0)
                if m.all():
                    out.append(fill)
                else:
                    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(
                        ImageFilter.GaussianBlur(4))).astype(np.float32)[..., None] / 255
                    out.append(fr * (1 - soft) + fill * soft)
    elif p.get("hold") is not None:
        out = [ff7(int(p["hold"]))] * n
    elif p.get("retime"):
        from ..previs.render import inpaint
        last = len(movie.frames) - 1 if movie is not None else 10 ** 9
        pan = p.get("pan")
        out = []
        for f in rng:
            fr = ff7(min(max(int(round(_interp(p["retime"], f)[0])), 0), last))
            if p.get("erase"):                   # a box of the source frame smudged over, before the zoom
                x0, y0, x1, y1 = (int(round(v)) for v in _interp(p["erase"], f))
                m = np.zeros((H, W), bool)
                m[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True
                fill = inpaint(fr.astype(np.uint8), m | _too_bright(fr, p)).astype(np.float32)
                fr = np.where(m[..., None], fill, fr)
            out.append(_zoomed(fr, *_interp(pan, f)) if pan else fr)
    elif p.get("erase"):
        from ..previs.render import inpaint
        out = []
        for f in rng:
            x0, y0, x1, y1 = (int(round(v)) for v in _interp(p["erase"], f))
            m = np.zeros((H, W), bool)
            m[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True
            fr = ff7(f)
            if p.get("front") is not None:       # FF7's foreground is no source for the smudge
                m = m | (front(cut, fr, f) > 0.02)
            fill = inpaint(fr.astype(np.uint8), m | _too_bright(fr, p)).astype(np.float32)
            fill[~m] = fr[~m]
            if p.get("feather"):                 # a soft edge: just inside the box FF7's frame shows through
                soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(float(p["feather"])))).astype(np.float32)[..., None] / 255
                fill = fr * (1 - soft) + fill * soft
            out.append(fill)
    else:
        out = [ff7(f) for f in rng]
    gain, blur = float(p.get("gain", 1.0)), float(p.get("blur", 0.0))
    done = []
    for a in out:
        a = np.clip(a * gain, 0, 255).astype(np.uint8)
        if blur > 0:
            a = np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(blur)))
        done.append(a)
    return done

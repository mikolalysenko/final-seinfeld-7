"""The kerb's plate (shot 2; T305): FF7's street with its girl smudged out inside her own
silhouette instead of a whole box.

The box smudge (`"erase"`) softened a column twice her width from her hair to the pavement, and
it showed round Elaine as a pale, blurred band where FF7's street is sharp. The clean plate made
from other frames did worse here (T292: the camera barely moves while she stands, so 7-13% of
the hole is FF7's own pixels and the carried fill left a pale blob of her legs). This keeps the
smudge's fill (`previs.render.inpaint`, filled afresh from the hole's edge on each frame, as the
box was) but makes the hole her SAM 2 silhouette, cached by T292's trials in
`$FS7_WORK/movies/OPENINGE/clean/<cut>/mask/`, grown a little and, inside the cut's keyed box, a
little more (her basket, which SAM half loses). Everything outside it is FF7's frame untouched.

A cut uses it as `"plate": {"fn": "kerb:silhouette", "box": [[frame, x0, y0, x1, y1], ...],
"grow": 3, "near": 8, "feather": 2, "front": 4.5}`.
"""
import numpy as np

MASKS = {"s02a_kerb": "s02a_kerb", "s02b_kerb": "s02b_kerb", "s02c_kerb": "s02c_kerb"}


def _interp(rows, f):
    rows = sorted(rows)
    if f <= rows[0][0]:
        return rows[0][1:]
    for a, b in zip(rows, rows[1:]):
        if f <= b[0]:
            t = (f - a[0]) / (b[0] - a[0])
            return [x + (y - x) * t for x, y in zip(a[1:], b[1:])]
    return rows[-1][1:]


def _grow(m, px):
    from PIL import Image, ImageFilter
    if px <= 0:
        return m
    im = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * int(px) + 1))
    return np.asarray(im) > 127


def hole(cut, f):
    """FF7's girl in movie frame f, as the plate takes her out (224 x 320 bool)."""
    from PIL import Image
    from fs7 import config
    p = cut.plate
    path = config.WORK / "movies" / cut.movie / "clean" / MASKS[cut.name] / "mask" / f"{f:04d}.png"
    sam = np.asarray(Image.open(path).convert("L").resize((320, 224), Image.NEAREST)) > 127
    x0, y0, x1, y1 = (int(round(v)) for v in _interp(p["box"], f))
    box = np.zeros_like(sam)
    box[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
    return _grow(sam, p.get("grow", 3)) | (_grow(sam, p.get("near", 8)) & box)


def silhouette(f, ff7, cut):
    from PIL import Image, ImageFilter
    from fs7.cine import plates
    from fs7.previs.render import inpaint
    fr = ff7(f)
    m = hole(cut, f)
    src = m.copy()
    if cut.plate.get("front") is not None:          # FF7's passers-by are no source for the fill
        src |= plates.front(cut, fr, f) > 0.02
    fill = inpaint(fr.astype(np.uint8), src).astype(np.float32)
    fill[~src] = fr[~src]
    feather = float(cut.plate.get("feather", 2))
    soft = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(feather))).astype(np.float32)[..., None] / 255
    soft = np.maximum(soft, m[..., None].astype(np.float32))   # the figure itself fully out; only the outside edge blends
    return fr * (1 - soft) + fill * soft

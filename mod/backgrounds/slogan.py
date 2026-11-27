"""Vandelay's slogan on the Muffin Reactors' signs (T194, docs/ART.md §7, GAME_DESIGN §9.12).

Every Muffin Reactor (FF7's Mako reactors; Vandelay Industries is Shinra) is
labelled TOP OF THE MUFFIN TO YOU!  Only signs FF7 already painted change:
a logo plate, a lettered plate, the lettering on a tank. Each recipe paints
over the old lettering in the sign's own plate colour and writes the slogan in
its own ink colour, flat (the big slanted plate adds one in-between tone so
its letters keep a smooth edge), in pixel fonts drawn here.

    uv run python -I -B mod/backgrounds/slogan.py [MAP ...]     # every map, or the ones named

needs FF7's export (`uv run fs7 background export MAP`, $FS7_WORK/extract/backgrounds),
read only for where the sign's pixels are and which colours it already uses; the
decals hold our colours alone, transparent everywhere else. Writes
mod/backgrounds/<MAP>/slogan.png and edits.toml (this folder's own files are not maps).
Run it with -B: every subfolder of mod/backgrounds is read as a map, so a __pycache__
here (or next to the Vandelay kit it imports) must not be written.
Helpers come from T122's Vandelay kit (mod/graphics/source/vandelay: decals.Canvas,
poly_mask, the 5x7 font and text_labels).

Spots were picked where the camera can reach them in play (checked by warping
to the far corners of each walkmesh): the cores' "Shinra 1999"/"1997" tank
labels (NMKIN_5, SMKIN_5) and NRTHMK's "N-8th" wall plate never come on screen.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "graphics" / "source" / "vandelay"))
from decals import Canvas, poly_mask  # noqa: E402
from vandelay import FONT5x7, INK, text_labels  # noqa: E402

OUT = HERE

# -- fonts: the glyphs the slogan needs ---------------------------------------------------------
SMALL = {   # 5 rows, proportional; M and N kept apart (FONT3x5's M and N are near twins)
    "T": ["111", "010", "010", "010", "010"],
    "O": ["111", "101", "101", "101", "111"],
    "P": ["111", "101", "111", "100", "100"],
    "F": ["111", "100", "110", "100", "100"],
    "H": ["101", "101", "111", "101", "101"],
    "E": ["111", "100", "110", "100", "111"],
    "M": ["10001", "11011", "10101", "10001", "10001"],
    "U": ["101", "101", "101", "101", "111"],
    "I": ["1", "1", "1", "1", "1"],
    "N": ["1001", "1101", "1011", "1001", "1001"],
    "Y": ["101", "101", "010", "010", "010"],
    "!": ["1", "1", "1", "0", "1"],
    " ": ["0", "0", "0", "0", "0"],
}
BOLD = dict(FONT5x7)    # T122's blocky 5x7 caps plus the four it lacks, in the same doubled-stem style
BOLD.update({
    "P": ["11110", "11011", "11011", "11110", "11000", "11000", "11000"],
    "F": ["11111", "11000", "11000", "11110", "11000", "11000", "11000"],
    "H": ["11011", "11011", "11011", "11111", "11011", "11011", "11011"],
    "!": ["11", "11", "11", "11", "11", "00", "11"],
})


def block(lines: list[str], font: dict, lead: int = 1) -> np.ndarray:
    """Lines of text as one label map (INK on CLEAR), each line centred."""
    labs = [text_labels(t, font) for t in lines]
    w = max(lab.shape[1] for lab in labs)
    out = np.zeros((sum(lab.shape[0] for lab in labs) + lead * (len(labs) - 1), w), np.uint8)
    y = 0
    for lab in labs:
        x = (w - lab.shape[1]) // 2
        out[y:y + lab.shape[0], x:x + lab.shape[1]] = lab
        y += lab.shape[0] + lead
    return out


def place(lab: np.ndarray, origin, u, v, shape, ss: int = 6) -> np.ndarray:
    """How much of each plane pixel (0-1) the INK of `lab` covers when laid on the plane with
    its top-left corner at `origin` and one label pixel stepping `u` across and `v` down
    (plane pixels; any affine: rotated, sheared, scaled). Supersampled ss x ss."""
    h, w = lab.shape
    o, u, v = (np.asarray(a, float) for a in (origin, u, v))
    corners = np.array([o, o + w * u, o + h * v, o + w * u + h * v])
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    inv = np.linalg.inv(np.array([u, v]).T)
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
    cov = np.zeros(gx.shape)
    for k in (np.arange(ss * ss)):
        px, py = gx + (k % ss + 0.5) / ss - o[0], gy + (k // ss + 0.5) / ss - o[1]
        i = np.floor(inv[0, 0] * px + inv[0, 1] * py).astype(int)
        j = np.floor(inv[1, 0] * px + inv[1, 1] * py).astype(int)
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        hit = np.zeros(gx.shape, bool)
        hit[ok] = lab[j[ok], i[ok]] == INK
        cov += hit
    out = np.zeros(shape[:2])
    ys, xs = slice(max(y0, 0), min(y1, shape[0])), slice(max(x0, 0), min(x1, shape[1]))
    out[ys, xs] = (cov / ss ** 2)[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return out


def paint_out(c: Canvas, mask: np.ndarray, ground: np.ndarray, r: int = 5) -> None:
    """Paint the pixels in `mask` (old lettering) with the ground's own colour around them: the
    commonest colour of the `ground` pixels within r (a plate's few flat tones, no texture)."""
    for y, x in zip(*np.nonzero(mask & c.opaque)):
        for rr in (r, 2 * r, 4 * r):
            win = (slice(max(0, y - rr), y + rr + 1), slice(max(0, x - rr), x + rr + 1))
            px = c.src[win][ground[win]][:, :3]
            if len(px):
                cols, n = np.unique(px, axis=0, return_counts=True)
                c.rgba[y, x] = (*cols[n.argmax()], 255)
                break


def unit(a, b) -> np.ndarray:
    d = np.subtract(b, a).astype(float)
    return d / np.hypot(*d)


# -- recipes -----------------------------------------------------------------------------------
def nrthmk_plate(map_: str = "NRTHMK") -> list[dict]:
    """Sector 1 reactor, the bridge to the door: the framed emblem plate on the reactor wall
    beside the door (FF7: a stylised Shinra mark, pale strokes on a dark plate) reads
    TOP / OF THE / MUFFIN / TO YOU! in the 5-row font, the plate's own pale ink on its dark."""
    c = Canvas(map_, "layer0")
    inner = [(389, 194), (411, 192), (410, 224), (373, 225), (372, 208)]   # inside the frame; top-left chamfered
    c.fill(poly_mask(c.src.shape, inner), (8, 16, 16))
    lab = block(["TOP", "OF THE", "MUFFIN", "TO YOU!"], SMALL)
    x = 395 - lab.shape[1] // 2
    c.fill(place(lab, (x, 198), (1, 0), (0, 1), c.src.shape) >= 0.5, (176, 200, 152))
    return [c.save(OUT / map_, "slogan")]


def southmk1_plate(map_: str = "SOUTHMK1") -> list[dict]:
    """Sector 5 reactor, the bridges outside: the big lettered plate at the top left (FF7's
    "S-5th", dim blue-grey letters on a navy plate, seen steeply from below) reads
    TOP OF THE / MUFFIN / TO YOU! in the bold 5x7 font, laid in the plate's perspective
    (lines along its underline, stems leaning like FF7's letters). The old letters are
    painted out in the plate's own dark tones around them; the underline stays. The palette
    row has no free entries, so edge and ink are colours FF7's letters already use."""
    c = Canvas(map_, "layer0")
    rgb = c.src[..., :3].astype(int)
    # the old letters: blue-grey pixels on the plate, above the underline (kept) and below the pipe
    plate = poly_mask(c.src.shape, [(0, 37), (40, 0), (79, 0), (78, 46), (21, 103), (8, 103), (0, 92)])
    # the plate itself is dark grey-navy (b <= r + 8, r + g + b < 120); its letters bluer or lighter
    letters = plate & ((rgb[..., 2] > rgb[..., 0] + 8) | ((rgb.sum(-1) >= 120) & (rgb[..., 2] >= rgb[..., 0])))
    grown = letters.copy()                                  # and their soft edge
    grown[1:] |= letters[:-1]; grown[:-1] |= letters[1:]
    grown[:, 1:] |= letters[:, :-1]; grown[:, :-1] |= letters[:, 1:]
    paint_out(c, grown & plate & (rgb[..., 2] >= rgb[..., 0]), plate & ~grown)
    u = unit((22, 107), (78, 50))                           # along the underline
    v = unit((0, 0), (0.25, 0.97))                          # down FF7's letter stems
    lab = block(["TOP OF THE", "MUFFIN", "TO YOU!"], BOLD, lead=2)
    su, sv = 1.4, 2.0                                       # plane pixels per font pixel
    h, w = lab.shape
    foot = np.array((22, 107)) + 32 * u - 4 * v             # the block's bottom centre, 4 px over the underline
    cov = place(lab, foot - h * sv * v - w * su / 2 * u, su * u, sv * v, c.src.shape)
    c.fill((cov >= 0.25) & (cov < 0.6), BLUE_EDGE)
    c.fill(cov >= 0.6, BLUE_INK)
    return [c.save(OUT / map_, "slogan")]


BLUE_EDGE, BLUE_INK = (40, 56, 64), (64, 80, 80)        # SOUTHMK1's old letters' own colours


def old_letters(c: Canvas, region: np.ndarray, rise: int, grow: int = 1) -> np.ndarray:
    """Painted letters inside `region`: pixels at least `rise` brighter than the median of
    the 9 x 9 around them (the letters are lighter than the tank they are painted on), grown
    by `grow` pixels to take their soft edge."""
    from PIL import Image, ImageFilter
    lum = (c.src[..., :3].astype(int).sum(-1) // 3).astype(np.uint8)
    med = np.asarray(Image.fromarray(lum).filter(ImageFilter.MedianFilter(9))).astype(int)
    m = region & c.opaque & (lum.astype(int) - med >= rise)
    for _ in range(grow):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        m = g & region
    return m


def nmkin3_tank(map_: str = "NMKIN_3") -> list[dict]:
    """Sector 1 reactor, the long shaft down: the red tank at the top, whose side carries
    "Shinra" (the stylised name of the core's label, running top to bottom), reads
    TOP OF THE / MUFFIN / TO YOU! the same way: three lines in the 5-row font turned a
    quarter clockwise, leaning with FF7's column, in the old lettering's gold on the
    tank's own red (the palette row has no free entries; both colours are FF7's)."""
    c = Canvas(map_, "layer1-z0016")
    column = poly_mask(c.src.shape, [(129, 97), (146, 97), (147, 143), (135, 143)])
    old = old_letters(c, column, 7)
    paint_out(c, old, poly_mask(c.src.shape, [(120, 94), (147, 94), (147, 146), (120, 146)]) & c.opaque & ~old)
    lab = block(["TOP OF THE", "MUFFIN", "TO YOU!"], SMALL)
    u, v = np.array((0.26, 1.0)), np.array((-1.0, 0.0))    # reading down the tank, letter tops to the right
    h, w = lab.shape
    centre = np.array((134.0, 120.0))
    origin = np.round(centre - w / 2 * u - h / 2 * v)      # whole pixels: 1:1 glyphs stay crisp
    c.fill(place(lab, origin, u, v, c.src.shape) >= 0.5, (144, 104, 24))
    return [c.save(OUT / map_, "slogan")]


def smkin3_tank(map_: str = "SMKIN_3") -> list[dict]:
    """Sector 5 reactor, the long shaft down: the tank at the top, painted 246 on its side,
    reads TOP OF THE / MUFFIN / TO YOU! in the 5-row font, a lighter step of the number's
    lilac grey on the tank's navy (the old figures painted out in the tank's colour around them)."""
    c = Canvas(map_, "layer1-z0016")
    face = poly_mask(c.src.shape, [(97, 113), (139, 113), (139, 139), (97, 139)])
    old = old_letters(c, poly_mask(c.src.shape, [(98, 114), (131, 114), (131, 133), (98, 133)]), 6)
    paint_out(c, old, face & c.opaque & ~old)
    lab = block(["TOP OF THE", "MUFFIN", "TO YOU!"], SMALL, lead=2)
    h, w = lab.shape
    # the figures' lilac grey (80, 64, 88), a step lighter: one-pixel strokes need more
    # contrast than FF7's broad ones (one of the row's free palette entries)
    c.fill(place(lab, (118 - w // 2, 117), (1, 0), (0, 1), c.src.shape) >= 0.5, (120, 104, 136))
    return [c.save(OUT / map_, "slogan")]


NOTES = {
    "NRTHMK": "Sector 1 reactor, the bridge to the door: the emblem plate on the reactor wall beside the\n"
              "# door (FF7's Shinra mark) reads TOP / OF THE / MUFFIN / TO YOU!",
    "SOUTHMK1": "Sector 5 reactor, the bridges outside: the big lettered plate at the top left (FF7's \"S-5th\")\n"
                "# reads TOP OF THE / MUFFIN / TO YOU!, slanted with the plate.",
    "NMKIN_3": "Sector 1 reactor, the long shaft down: the red tank's \"Shinra\" lettering reads\n"
               "# TOP OF THE / MUFFIN / TO YOU!, running down the tank as FF7's did.",
    "SMKIN_3": "Sector 5 reactor, the long shaft down: the tank painted 246 reads TOP OF THE / MUFFIN / TO YOU!",
}
RECIPES = {"NRTHMK": nrthmk_plate, "NMKIN_3": nmkin3_tank, "SOUTHMK1": southmk1_plate, "SMKIN_3": smkin3_tank}


def write_toml(map_: str, edits: list[dict]) -> None:
    lines = [f"# {NOTES[map_]}",
             "# Generated by mod/backgrounds/slogan.py (T194, Vandelay's slogan on every Muffin Reactor):",
             "# flat colours in pixel fonts; edit the recipe there and run it again rather than these PNGs.", ""]
    for e in edits:
        lines += ["[[edit]]", f'image = "{e["image"]}"', f'plane = "{e["plane"]}"',
                  f'at = [{e["at"][0]}, {e["at"][1]}]', ""]
    (OUT / map_ / "edits.toml").write_text("\n".join(lines))


def main(only: list[str] | None = None) -> None:
    for m, fn in RECIPES.items():
        if only and m not in only:
            continue
        edits = fn(m)
        write_toml(m, edits)
        print(m, edits)


if __name__ == "__main__":
    main(sys.argv[1:] or None)

"""Per-map Vandelay decals for mod/backgrounds/<MAP>/ (T122, docs/ART.md §7).

Each recipe paints flat colours (vandelay.py's marks and pixel fonts) into a
plane of FF7's background. FF7's export ($FS7_WORK/extract/backgrounds,
`fs7 background export MAP`) is read only for where the plane has pixels and
which pixels belong to the old sign, never copied: the decal PNGs hold our
colours alone, transparent everywhere else.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vandelay import (ACCENT, CLEAR, CREAM, FONT4x7, FONT5x7, FONT3x5, GOLD, INK, NAVY, PAPER, WHITE,
                      downsample, mark_labels, shear, text_labels, warp)

EXPORT = Path(__file__).resolve().parents[4] / "work" / "extract" / "backgrounds"
NONE = 255


def plane(map_: str, name: str) -> np.ndarray:
    p = EXPORT / map_ / f"{name}.png"
    if not p.exists():
        raise SystemExit(f"{p} missing: uv run fs7 background export {map_}")
    return np.asarray(Image.open(p).convert("RGBA"))


def poly_mask(shape, pts) -> np.ndarray:
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
    return np.asarray(im).astype(bool)


class Canvas:
    """A plane-sized label canvas; save() crops to what is painted and writes the decal."""

    def __init__(self, map_: str, plane_name: str):
        self.map, self.plane = map_, plane_name
        self.src = plane(map_, plane_name)
        self.opaque = self.src[..., 3] >= 128
        self.rgba = np.zeros(self.src.shape, np.uint8)

    def fill(self, mask: np.ndarray, rgb) -> None:
        m = mask & self.opaque
        self.rgba[m, :3] = rgb
        self.rgba[m, 3] = 255

    def labels(self, lab: np.ndarray, at: tuple[int, int], colours: dict) -> None:
        """Paint a label map with its top-left at `at` (NONE = leave)."""
        x, y = at
        h, w = lab.shape
        for k, rgb in colours.items():
            m = np.zeros(self.opaque.shape, bool)
            m[y:y + h, x:x + w] = lab == k
            self.fill(m, rgb)

    def save(self, folder: Path, name: str) -> dict:
        ys, xs = np.nonzero(self.rgba[..., 3])
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.rgba[y0:y1, x0:x1], "RGBA").save(folder / f"{name}.png")
        return {"image": f"{name}.png", "plane": self.plane, "at": [int(x0), int(y0)]}


def mark_in_quad(quad, pad: int = 0) -> tuple[np.ndarray, tuple[int, int]]:
    """The mark warped into quad (TL, TR, BR, BL in plane pixels): (labels, top-left)."""
    q = np.array(quad, float)
    x0, y0 = np.floor(q.min(0)).astype(int) - pad
    x1, y1 = np.ceil(q.max(0)).astype(int) + pad
    local = [(x - x0, y - y0) for x, y in q]
    return warp(mark_labels(400), local, x1 - x0, y1 - y0), (int(x0), int(y0))


def inset(quad, f: float) -> list[tuple[float, float]]:
    """The quad shrunk by fraction f on every side (bilinear, so it follows the perspective)."""
    q = np.array(quad, float)

    def at(u, v):
        return tuple((1 - u) * (1 - v) * q[0] + u * (1 - v) * q[1] + u * v * q[2] + (1 - u) * v * q[3])
    return [at(f, f), at(1 - f, f), at(1 - f, 1 - f), at(f, 1 - f)]


# -- recipes -----------------------------------------------------------------------------------
def blin1_sign(map_: str = "BLIN1") -> list[dict]:
    """Vandelay HQ lobby (Shinra HQ 1F): the reception sign. Its white panel shows our mark
    instead of Shinra's, and the cyan bar reads VANDELAY instead of Shin-Ra. Both are in
    an additive plane; the logo's glow (a second additive plane) is switched off over it."""
    c = Canvas(map_, "layer1-z0048-add")
    face = [(198, 217), (243, 191), (245, 231), (207, 246)]          # the panel's white face
    c.fill(poly_mask(c.src.shape, face), WHITE)
    inner = [(203, 216), (240, 195), (241, 229), (209, 242)]         # inside the white border
    lab, at = mark_in_quad(inner)
    c.labels(lab, at, {INK: NAVY, ACCENT: GOLD})
    # the bar: a flat band over the old lettering, then VANDELAY rising with it
    band = [(247, 222), (290, 196), (290, 183), (247, 209)]
    c.fill(poly_mask(c.src.shape, band), BAR)
    word = shear(text_labels("VANDELAY", FONT4x7), 0.6)
    c.labels(word, (249, 220 - word.shape[0]), {INK: WHITE})
    return [c.save(OUT / map_, "vandelay-sign")]


def blin2_sign(map_: str = "BLIN2") -> list[dict]:
    """Vandelay HQ 2F reception: the same sign seen from the side. The white panel gets our
    mark (sheared with the panel, upright stems); the bar's small lettering becomes
    VANDELAY in the small font."""
    c = Canvas(map_, "layer0")
    rgb = c.src[..., :3].astype(int)
    light = (rgb.sum(-1) > 330) | ((rgb[..., 0] > 120) & (rgb[..., 0] > rgb[..., 1] + 30))   # panel and logo
    face = [(204, 251), (243, 224), (241, 247), (210, 265)]
    c.fill(poly_mask(c.src.shape, face) & light, WHITE)
    mark = shear(downsample(mark_labels(400), 22, 19), 0.35, fill=NONE)   # less than the panel: at full shear the V reads as a tick
    c.labels(mark, (213, 260 - mark.shape[0] + 3), {INK: NAVY, ACCENT: GOLD})
    cyan = (rgb[..., 2] > 150) & (rgb[..., 0] < 150)
    band = [(245, 241), (278, 220), (278, 211), (245, 232)]
    c.fill(poly_mask(c.src.shape, band) & cyan, BAR)
    word = shear(text_labels("VANDELAY", FONT3x5), 0.6)
    c.labels(word, (247, 239 - word.shape[0]), {INK: WHITE})
    return [c.save(OUT / map_, "vandelay-sign")]


def md1stin_train(map_: str = "MD1STIN") -> list[dict]:
    """Sector 1 station: the train car's painted Shinra kanji becomes Vandelay's mark, in the
    station's dim light (flat tones a step apart, top to bottom, like the panel's shading)."""
    c = Canvas(map_, "layer1-z0001")
    panel = poly_mask(c.src.shape, [(467, 207), (498, 207), (505, 283), (480, 283)])
    # the panel's shading as flat bands: each band takes the median of the panel's lighter
    # pixels in those rows (the brush strokes are the dark ones), rounded to 5 bits
    rgb = c.src[..., :3].astype(int)
    last = None
    for y0 in range(207, 284, 5):
        rows = panel.copy()
        rows[:y0] = False
        rows[y0 + 5:] = False
        px = rgb[rows & (rgb.sum(-1) >= 60)]
        if y0 >= 277:          # below the panel's lit part: only the brush's tail, in the band above
            c.fill(rows & (rgb.sum(-1) < 60), last)
        elif len(px):
            last = tuple(int(v) & 0xF8 for v in np.median(px, 0))
            c.fill(rows, last)
    mark = downsample(mark_labels(400), 26, 28)
    c.labels(mark, (474, 222), {INK: (10, 22, 48), ACCENT: (88, 64, 10)})
    return [c.save(OUT / map_, "vandelay-train")]


def md8_1_banner(map_: str = "MD8_1") -> list[dict]:
    """Sector 8, under the plate: the hanging banner (T019's text plaque) becomes the full
    logo, reversed out of navy as on CA-04-vandelay-r01-01's dark tile: a cream V with the
    gold muffin, VANDELAY in gold, INDUSTRIES in cream, a gold rule."""
    w, h = 53, 33
    lab = np.full((h, w), 9, np.uint8)                 # 9 = the navy field
    lab[0, :] = lab[-1, :] = lab[:, 0] = lab[:, -1] = 8    # 8 = gold border
    mark = downsample(mark_labels(400), 15, 15)
    mx = (w - 15) // 2
    sub = lab[2:17, mx:mx + 15]
    sub[mark == INK] = 7                                # 7 = cream V
    sub[mark == ACCENT] = 8
    word = text_labels("VANDELAY", FONT5x7)
    wx = (w - word.shape[1]) // 2
    lab[18:25, wx:wx + word.shape[1]][word == INK] = 8
    small = text_labels("INDUSTRIES", FONT3x5)
    sx = (w - small.shape[1]) // 2
    lab[26:31, sx:sx + small.shape[1]][small == INK] = 7
    rgba = np.zeros((h, w, 4), np.uint8)
    for k, rgb in ((7, (200, 188, 152)), (8, (192, 136, 24)), (9, (16, 40, 96))):   # the banner hangs in shade
        rgba[lab == k, :3] = rgb
        rgba[lab == k, 3] = 255
    folder = OUT / map_
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(folder / "vandelay.png")
    return [{"image": "vandelay.png", "plane": "layer0", "at": [203, 59]}]


def mds7_monks(map_: str = "MDS7") -> list[dict]:
    """Sector 7 slums: the neon sign over the bar's door (7th Heaven) reads MONK'S, Elaine's
    café (CA-04-monks: lettering only). Cream letters on the sign's brown board, as FF7's
    were, so the green neon glow (a runtime palette, untouched) lights them the same way.
    The board crosses two planes; each gets its part."""
    out = []
    word = text_labels("MONK'S", FONT5x7)
    word = np.repeat(word, [1, 2, 1, 2, 1, 2, 1], axis=0)          # 10 rows: as tall as FF7's letters
    word = shear(word, 0.43)
    board = [(150, 150), (193, 127), (207, 124), (207, 144), (157, 166)]
    for name, part in (("layer1-z0007", "monks"), ("layer1-z1264", "monks-r")):
        c = Canvas(map_, name)
        rgb = c.src[..., :3].astype(int)
        sign = poly_mask(c.src.shape, board) & ((rgb.sum(-1) > 300) | (rgb[..., 0] > rgb[..., 2] + 25))
        c.fill(sign, BOARD)
        c.labels(word, (161, 158 - word.shape[0]), {INK: CREAM})
        if c.rgba[..., 3].any():
            out.append(c.save(OUT / map_, part))
    return out


BOARD = (64, 44, 24)
BAR = (40, 150, 200)
OUT = Path(__file__).resolve().parents[3] / "backgrounds"
# md1stin_train is kept for reference but not used: the station's camera never shows that part
# of the train (x > 416 of 512 in every view checked, T122), so the edit would never be seen.
RECIPES = {"BLIN1": blin1_sign, "BLIN2": blin2_sign, "MD8_1": md8_1_banner, "MDS7": mds7_monks}
NOTES = {
    "BLIN1": "Vandelay HQ lobby (Shinra HQ 1F): the reception sign shows Vandelay's mark and VANDELAY.",
    "MD8_1": "Sector 8 under the plate, where Jerry's crew lands after Reactor 1: the Shinra diamond on the\n"
             "# hanging banner becomes the Vandelay Industries logo (first done as a text plaque, T019).",
    "MDS7": "Sector 7 slums: the neon sign over the bar's door (7th Heaven) reads MONK'S (CA-04-monks).",
    "BLIN2": "Vandelay HQ 2F reception (Shinra HQ 2F): the same sign, Vandelay's mark and VANDELAY.",
}


def write_toml(map_: str, edits: list[dict]) -> None:
    lines = [f"# {NOTES[map_]}",
             "# Generated by mod/graphics/source/vandelay/vandelay.py (decals.py): flat colours after",
             "# CA-04-vandelay-r01-01; edit the recipe there and run it again rather than these PNGs.", ""]
    for e in edits:
        lines += ["[[edit]]", f'image = "{e["image"]}"', f'plane = "{e["plane"]}"', f'at = [{e["at"][0]}, {e["at"][1]}]', ""]
    (OUT / map_ / "edits.toml").write_text("\n".join(lines))


def main(out: Path | None = None, only: list[str] | None = None) -> None:
    for m, fn in RECIPES.items():
        if only and m not in only:
            continue
        edits = fn(m)
        write_toml(m, edits)
        print(m, edits)


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)

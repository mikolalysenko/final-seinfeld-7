"""Check a generated model sheet's proportions against the head counts T094
measured on FF7's models (T117).

The first pass came out 5-7 heads tall where the templates measure 3.7-5.4,
and the prompt alone doesn't hold the model to it, so the runner checks every
character sheet and flags the ones whose heads are clearly too small.

A sheet follows the layout guide (refs.character_layout): four battle views
across the top half, four field views bottom left, six head close-ups bottom
right, on a plain light ground. Finding a chin by machine is unreliable (hair
wider than the face, a parka collar round the head, a mic stand beside it all
fool a silhouette, and brown hair is skin-coloured), so the check asks a
simpler question: at the height where the lower face should be if the figure
had the template's head count (66-82 % of one head below the crown), is
there face? The face's colour comes from the sheet's own close-ups. If that
band is mostly clothes in at least two of the front, three-quarter and side
views, the head is too small: the row is flagged. Back views don't vote.

Every checked candidate also gets an overlay (`concept/checks/<id>.png`):
each figure's box with a tick per head at the template's count, so a reviewer
sees at a glance where the chin should be. The check is a flag for a
reviewer, not a verdict: the band only leaves the face once a figure is
about half again too many heads tall (the first pass's 5-7 heads against
3.7), so a figure 20-40 % too tall passes (T117's Susan at about 5.7 against
4.1 did). Read the overlay.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Where the layout guide puts each row, as fractions of the sheet (refs.character_layout)
ROWS = {"battle": (0.0, 0.0, 1.0, 0.565), "field": (0.0, 0.565, 0.60, 1.0)}
FIELD_ONLY = {"field": (0.0, 0.0, 1.0, 0.565)}
CELLS = (0.61, 0.58)              # the head close-ups' grid starts here (x, y fractions), 3 x 2 cells
BAND = (0.66, 0.82)               # the lower face, in heads below the crown at the template's count
SKIN_DIST = 48                    # RGB distance to the close-ups' skin colour that still counts as face
FACE_MIN = 0.20                   # below this share of face in the band, the view votes "head too small"


@dataclass
class Figure:
    x0: int
    x1: int
    y0: int
    y1: int


def foreground(im: Image.Image, threshold: int = 16) -> np.ndarray:
    """Pixels that differ from the sheet's ground (the median of its border) by more than `threshold`,
    with enclosed holes filled (a white shirt inside a jacket is still the figure)."""
    a = np.asarray(im.convert("RGB"), dtype=np.int16)
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3),
                             a[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    return fill_holes(np.abs(a - bg).max(axis=2) > threshold)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Ground pixels not connected to the sheet's edge become foreground."""
    h, w = mask.shape
    im = Image.new("L", (w + 2, h + 2), 0)
    im.paste(Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)), (1, 1))
    ImageDraw.floodfill(im, (0, 0), 128)
    return np.asarray(im)[1:-1, 1:-1] != 128


def _open(mask: np.ndarray, k: int) -> np.ndarray:
    """Morphological opening (erode then dilate) with a k x k square: removes poles, canes and outlines."""
    if k < 3:
        return mask
    im = Image.fromarray((mask * 255).astype(np.uint8))
    im = im.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    return np.asarray(im) > 127


def _runs(flags: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """[start, end) runs of True, merging runs separated by at most `gap` False."""
    out: list[list[int]] = []
    for i in np.flatnonzero(flags):
        if out and i - out[-1][1] <= gap:
            out[-1][1] = int(i) + 1
        else:
            out.append([int(i), int(i) + 1])
    return [(a, b) for a, b in out]


def figures(mask: np.ndarray) -> list[Figure]:
    """The figures standing in one row of a sheet, left to right: split at the empty columns between
    them (after opening away thin props), each one's height its longest run of rows."""
    h, w = mask.shape
    m = _open(mask, max(3, (h // 40) | 1))
    out = []
    for x0, x1 in _runs(m.sum(axis=0) > 0, max(2, w // 120)):
        if x1 - x0 < w * 0.025:
            continue
        runs = _runs(m[:, x0:x1].any(axis=1), 3)
        y0, y1 = max(runs, key=lambda r: r[1] - r[0])
        if y1 - y0 >= h * 0.3:
            out.append(Figure(int(x0), int(x1), int(y0), int(y1)))
    return out


def skin_colour(a: np.ndarray) -> np.ndarray:
    """The face colour of the sheet's six head close-ups (the middle of each cell, the dominant colour)."""
    H, W, _ = a.shape
    x0, y0 = int(CELLS[0] * W), int(CELLS[1] * H)
    cw, ch = (W - x0) // 3, (H - y0) // 2
    px = []
    for r in range(2):
        for c in range(3):
            cx, cy = x0 + c * cw + cw // 2, y0 + r * ch + int(ch * 0.42)
            px.append(a[cy - ch // 12:cy + ch // 12, cx - cw // 10:cx + cw // 10].reshape(-1, 3))
    p = np.concatenate(px).astype(float)
    med = np.median(p, axis=0)
    near = p[np.sqrt(((p - med) ** 2).sum(1)) < 40]
    return np.median(near, axis=0) if len(near) else med


def face_share(fig: Figure, mask: np.ndarray, skin: np.ndarray, heads: float) -> float:
    """Share of face-coloured pixels in the band where the lower face is at `heads` heads tall."""
    hb = (fig.y1 - fig.y0) / heads
    top = mask[fig.y0:fig.y0 + max(3, int(0.3 * hb)), fig.x0:fig.x1]
    xs = np.nonzero(top)[1]
    xc = fig.x0 + (int(np.median(xs)) if len(xs) else (fig.x1 - fig.x0) // 2)
    half = max(3, int(0.35 * hb))
    ya = fig.y0 + int(BAND[0] * hb)
    yb = max(ya + 1, fig.y0 + int(BAND[1] * hb))
    xa, xb = max(0, xc - half), xc + half
    fg = mask[ya:yb, xa:xb]
    return float(skin[ya:yb, xa:xb][fg].sum() / max(1, fg.sum()))


def check(src, targets: dict[str, float], overlay: Path | str | None = None) -> dict:
    """Check a sheet against its targets ({"battle": 3.7, "field": 2.6}). Returns the record's
    `proportions` entry: {"target", "face_share": {row: [per view]}, "ok": bool | None, "flags": [...]};
    ok is None when no row could be checked. `overlay`: also save the head-tick overlay there."""
    im = (src if isinstance(src, Image.Image) else Image.open(src)).convert("RGB")
    a = np.asarray(im).astype(float)
    skin = np.sqrt(((a - skin_colour(a)) ** 2).sum(axis=2)) < SKIN_DIST
    mask = foreground(im)
    H, W = mask.shape
    rows = ROWS if "battle" in targets else FIELD_ONLY
    draw = ImageDraw.Draw(im) if overlay else None
    shares: dict[str, list[float]] = {}
    flags, verdicts = [], []
    for row, (fx0, fy0, fx1, fy1) in rows.items():
        heads = targets.get(row)
        if not heads:
            continue
        ox, oy = int(fx0 * W), int(fy0 * H)
        part, sk = mask[oy:int(fy1 * H), ox:int(fx1 * W)], skin[oy:int(fy1 * H), ox:int(fx1 * W)]
        figs = figures(part)
        vals = [round(face_share(f, part, sk, heads), 2) for f in figs]
        shares[row] = vals
        voting = vals[:3] if len(vals) >= 4 else vals[:-1] if len(vals) == 3 else vals   # backs don't vote
        if draw:
            for f in figs:
                hb = (f.y1 - f.y0) / heads
                draw.rectangle((ox + f.x0, oy + f.y0, ox + f.x1, oy + f.y1), outline=(220, 40, 40), width=2)
                for k in range(1, int(heads) + 1):
                    y = oy + f.y0 + k * hb
                    draw.line((ox + f.x0, y, ox + f.x1, y), fill=(40, 80, 230), width=3 if k == 1 else 1)
        if len(voting) < 2:
            continue
        small = sum(v < FACE_MIN for v in voting)
        ok = small < 2
        verdicts.append(ok)
        if not ok:
            flags.append(f"{row} views: the heads look smaller than the template's {heads:.1f} heads tall "
                         f"({small} of {len(voting)} views show no face where the chin should be)")
    if overlay:
        Path(overlay).parent.mkdir(parents=True, exist_ok=True)
        im.thumbnail((1200, 1200))
        im.save(overlay)
    return {"target": dict(targets), "face_share": shares, "ok": all(verdicts) if verdicts else None,
            "flags": flags}

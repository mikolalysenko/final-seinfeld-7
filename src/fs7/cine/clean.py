"""Clean plates: FF7's figures taken out of its frames with FF7's own pixels from other frames
(docs/FMV.md "Plates", the `"clean"` kind).

A cut asks for it with `"clean"` beside `"ff7"`:

    "plate": {"ff7": True, "clean": {
        "mask": "sam",                          # the hole: FF7's figures, frame by frame (below)
        "prompts": [{"frame": 950, "box": [140, 30, 230, 223]}, ...],
        "boxes": [[frame, x0, y0, x1, y1], ...],  # keyed boxes (as "erase"): the hole, or with "sam" a limit on it
        "grow": 3,                              # pixels added round the hole (halo, the MDEC fringe)
        "from": [first, last],                  # the frames whose pixels may be used (default: the shot)
        "motion": "flow",                       # or "homography": a camera turning or zooming on a far view
        "reach": 60,                            # how many frames a pixel may be carried
    }}

The hole is FF7's figures as silhouettes. `"mask": "sam"` takes them from SAM 2's video
predictor (`fs7 cine clean NAME CUT` runs it once: tools/cine/sam_masks.py in its own env on the
NAS, from a box or points on one frame per figure; the masks are cached under
`$FS7_WORK/movies/NAME/clean/CUT/mask/`). `"mask": "boxes"` uses the keyed boxes alone, as the
smudge does; `"mask": "module:function"` a function beside the cuts, `function(frame, f)` -> bool
or 0-1 (224, 320).

How the hole is filled, best first:

1. **Real pixels from other frames.** The optical flow between neighbouring frames (OpenCV's
   DIS, a classical method) is measured, and inside the hole, where it is the figure's motion
   and not the set's, it is replaced: a homography fitted to the set's flow plus the rest of the
   set's flow carried in smoothly from the hole's edge. Each hole pixel then follows that flow
   back and forth through the frames until it lands on a frame where the set is seen there;
   the picture is sampled once from that frame (positions are carried, not colours, so
   nothing is blurred on the way). The nearer of the two sources in time weighs most. A seam
   correction carries the difference between the frame and the fill round the hole's edge into
   the hole (the light changes over a shot).
2. **What no frame shows** is filled once, on a key frame, from around it (the push-pull smudge),
   and that fill is carried to the other frames the same way, so it holds still with the set
   instead of being smudged afresh (and flickering) frame by frame.

Nothing here generates a picture: SAM 2 only draws the mask; the pixels are FF7's.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import config
from .cuts import CineError, Cut

W, H = 320, 224
ENV = config.NAS / "cache" / "fs7-clean"            # the torch env and weights (SAM 2): never the local disk
SAM_SCRIPT = config.ROOT / "tools" / "cine" / "sam_masks.py"
VERSION = 1            # bump when a change to this file changes the plates it makes (the plate cache's key)
NOT_KEYED = ("note", "before", "each", "retrack")       # spec entries that change no pixel of the plate
DEFAULTS = {"mask": "boxes", "grow": 3, "motion": "flow", "reach": 60, "ring": 3, "smooth": 2, "tone": 3, "steady": 3}


def _cv2():
    try:
        import cv2
    except ImportError as e:                       # pragma: no cover
        raise CineError("the clean plate needs OpenCV: uv sync --extra clean") from e
    return cv2


def cache_dir(cut: Cut) -> Path:
    return config.WORK / "movies" / cut.movie / "clean" / cut.name


def sidecar(cut: Cut) -> Path:
    """`<cut>.clean.json` beside the cut: its clean plate's spec. The cut uses it when its plate
    says `"clean": True`; otherwise it is a trial, made and shown beside the cut's own plate."""
    return cut.path.with_suffix(".clean.json")


def spec_of(cut: Cut) -> dict | None:
    """The cut's clean spec (inline in its plate, or the sidecar), defaults filled; None if it has none."""
    c = cut.plate.get("clean")
    if isinstance(c, dict):
        return {**DEFAULTS, **c}
    side = sidecar(cut)
    if side.exists():
        try:
            return {**DEFAULTS, **json.loads(side.read_text())}
        except ValueError as e:
            raise CineError(f"{side}: {e}") from None
    if c:
        raise CineError(f"{cut.name}: the plate says \"clean\" but there is no {side.name}")
    return None


def uses_clean(cut: Cut) -> bool:
    return bool(cut.plate.get("clean"))


# ---- small tools ---------------------------------------------------------------------------------

def _grow(m: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return m
    cv2 = _cv2()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def pushpull(a: np.ndarray, known: np.ndarray) -> np.ndarray:
    """`a` (H, W[, C], float) with the pixels where `known` is False filled smoothly from the
    known ones: a pyramid of mask-weighted means, blurred on the way up (a fast stand-in for
    a membrane: harmonic interpolation)."""
    squeeze = a.ndim == 2
    if squeeze:
        a = a[..., None]
    if known.all():
        return a[..., 0] if squeeze else a
    if not known.any():
        out = np.zeros_like(a)
        return out[..., 0] if squeeze else out
    k = known.astype(np.float32)
    levels = []
    c, w = a.astype(np.float32) * k[..., None], k
    while min(c.shape[:2]) > 1:
        levels.append((c, w))
        h, ww = c.shape[:2]
        c = np.pad(c, ((0, h % 2), (0, ww % 2), (0, 0)))
        w = np.pad(w, ((0, h % 2), (0, ww % 2)))
        c = c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2, -1).sum((1, 3))
        w = w.reshape(w.shape[0] // 2, 2, w.shape[1] // 2, 2).sum((1, 3))
    est = c / np.maximum(w, 1e-6)[..., None]
    for c_l, w_l in reversed(levels):
        up = np.repeat(np.repeat(est, 2, 0), 2, 1)[:c_l.shape[0], :c_l.shape[1]]
        p = np.pad(up, ((1, 1), (1, 1), (0, 0)), mode="edge")
        up = sum(p[y:y + up.shape[0], x:x + up.shape[1]] for y in range(3) for x in range(3)) / 9.0
        al = np.clip(w_l, 0, 1)[..., None]
        est = al * (c_l / np.maximum(w_l, 1e-6)[..., None]) + (1 - al) * up
    out = np.where(known[..., None], a, est)
    return out[..., 0] if squeeze else out


def _shifted(a: np.ndarray, dx: int) -> np.ndarray:
    """`a` with pixel x taking the value at x + dx (zero from outside the picture)."""
    out = np.zeros_like(a)
    if abs(dx) >= a.shape[1]:
        return out
    if dx >= 0:
        out[:, :a.shape[1] - dx] = a[:, dx:]
    else:
        out[:, -dx:] = a[:, :a.shape[1] + dx]
    return out


def grained(fr: np.ndarray, m: np.ndarray, fill: np.ndarray, blur: float = 2.0, amount: float = 0.8) -> np.ndarray:
    """`fill` (smooth in mask `m`) with FF7's fine grain and compression texture put back: the
    frame's detail (minus a blur) from beside the mask, moved over it (left, right, further),
    from outside the mask grown, so no edge of the figure comes along. Made once on a key frame
    and carried, so the grain moves with the set and does not boil."""
    cv2 = _cv2()
    ys, xs = np.nonzero(m)
    if not len(xs):
        return fill
    w = int(xs.max() - xs.min() + 12)
    hp = fr - cv2.GaussianBlur(np.ascontiguousarray(fr, dtype=np.float32), (0, 0), blur)
    ok = (~_grow(m, 6)).astype(np.float32)
    detail = np.zeros_like(hp)
    have = np.zeros(m.shape, np.float32)
    for dx in (-w, w, -2 * w, 2 * w):
        v = _shifted(ok, dx)
        take = v * (1 - have)
        detail += _shifted(hp * ok[..., None], dx) * take[..., None]
        have = np.maximum(have, v)
    return np.where(m[..., None], fill + detail * amount, fill)


# ---- the hole ------------------------------------------------------------------------------------

def _box(rows: list, f: int) -> np.ndarray:
    from .plates import _interp
    x0, y0, x1, y1 = (int(round(v)) for v in _interp(rows, f))
    m = np.zeros((H, W), bool)
    m[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True
    return m


def sam_dir(cut: Cut) -> Path:
    return cache_dir(cut) / "mask"


def frames_key(srcs: range, ff7) -> str:
    """A fingerprint of FF7's frames a plate is made from (the first, middle and last, and how
    many): a different extraction or disc makes the cache stale."""
    h = hashlib.sha256(f"{srcs.start}-{srcs.stop}".encode())
    for f in sorted({srcs.start, (srcs.start + srcs.stop - 1) // 2, srcs.stop - 1}):
        h.update(np.ascontiguousarray(np.asarray(ff7(f), np.float32)).astype(np.uint8).tobytes())
    return h.hexdigest()[:16]


def sam_current(cut: Cut, spec: dict, ff7) -> bool:
    """Whether the cached SAM masks were made from these prompts and these frames."""
    stamp = sam_dir(cut) / "prompts.json"
    if not stamp.exists():
        return False
    st = json.loads(stamp.read_text())
    if st.get("digest") != sam_prompt_digest(cut, spec):
        return False
    return st.get("frames") in (None, frames_key(source_range(cut, spec), ff7))


def sam_prompt_digest(cut: Cut, spec: dict) -> str:
    key = {"prompts": spec.get("prompts"), "from": list(source_range(cut, spec)), "sam": spec.get("sam", "small")}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def masks(cut: Cut, spec: dict, rng: range, ff7) -> dict[int, np.ndarray]:
    """{frame: FF7's figures there (bool, 224 x 320)} over `rng`, grown by `grow`."""
    kind = spec["mask"]
    out: dict[int, np.ndarray] = {}
    if kind == "sam":
        d = sam_dir(cut)
        if not sam_current(cut, spec, ff7):
            raise CineError(f"{cut.name}: the SAM masks are missing or stale: fs7 cine plate {cut.movie} {cut.name}")
        from PIL import Image
        for f in rng:
            p = d / f"{f:04d}.png"
            out[f] = (np.asarray(Image.open(p)) > 127) if p.exists() else np.zeros((H, W), bool)
        if spec.get("boxes"):
            for f in rng:
                out[f] &= _grow(_box(spec["boxes"], f), 6)
    elif kind == "boxes":
        if not spec.get("boxes"):
            raise CineError(f"{cut.name}: a \"boxes\" clean plate needs \"boxes\"")
        for f in rng:
            out[f] = _box(spec["boxes"], f)
    elif isinstance(kind, str) and ":" in kind:
        from .plates import hook
        fn = hook(kind, cut.path.parent)
        for f in rng:
            out[f] = np.asarray(fn(ff7(f).astype(np.uint8), f)) > 0.5
    else:
        raise CineError(f"{cut.name}: unknown clean mask {kind!r} (sam, boxes or module:function)")
    for f in rng:
        for rows in spec.get("add") or []:        # keyed boxes added to any mask (a figure SAM lost), inside their frames
            if rows[0][0] <= f <= rows[-1][0]:
                out[f] |= _box(rows, f)
    # steady edges: a pixel the masks have on most of the frames round it (±smooth) is in the hole
    # even where this frame's mask drops it, so a figure's edge or fragment does not blink in and
    # out; only near the frame's own mask (4 px), or a truck crossing in front of where the figure
    # was would be painted over; nothing the frame's own mask has is taken away (that would leave
    # a sliver of the figure). Then one growth for the whole shot.
    k = int(spec.get("smooth", 0))
    fs = list(rng)
    if k > 0 and len(fs) > 2:
        stack = np.stack([out[f] for f in fs]).astype(np.uint8)
        csum = np.concatenate([np.zeros((1, H, W), np.int32), np.cumsum(stack, 0, dtype=np.int32)])
        for i, f in enumerate(fs):
            a, b = max(0, i - k), min(len(fs), i + k + 1)
            votes = csum[b] - csum[a]
            out[f] = out[f] | ((2 * votes > (b - a)) & _grow(stack[i] > 0, 4))
    for f in rng:
        out[f] = _grow(out[f], int(spec["grow"]))
    return out


def cast_alpha(cut: Cut, f: int, folder: Path | None = None) -> np.ndarray | None:
    """How solid our render is at movie frame f (0-1, 224 x 320), from the cut's color/NNNN.png;
    None if it has not been rendered."""
    from PIL import Image
    from .render import cut_dir
    p = (folder or cut_dir(cut) / "color") / f"{f:04d}.png"
    if not p.exists():
        return None
    a = Image.open(p).getchannel("A").resize((W, H), Image.BILINEAR)
    return np.asarray(a).astype(np.float32) / 255


# ---- motion --------------------------------------------------------------------------------------

def _gray(img: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(img, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32), 0, 255).astype(np.uint8)


_DIS = None


def flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(H, W, 2): where each pixel of picture a is in picture b (DIS optical flow, at twice the
    size: FF7's frames are small)."""
    global _DIS
    cv2 = _cv2()
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    up = lambda g: cv2.resize(g, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC)
    fl = _DIS.calc(up(_gray(a)), up(_gray(b)), None)
    return cv2.resize(fl, (W, H), interpolation=cv2.INTER_AREA) / 2.0


_GRID = np.mgrid[0:H, 0:W].astype(np.float32)
YY, XX = _GRID[0], _GRID[1]


def complete(fl: np.ndarray, bad: np.ndarray, motion: str) -> np.ndarray:
    """The set's flow inside `bad` (where the flow is a figure's): a homography fitted to the
    rest, plus the rest's departure from it carried in smoothly from the edge. With
    `motion="homography"` the homography alone, everywhere."""
    cv2 = _cv2()
    good = ~_grow(bad, 3)
    ys, xs = np.nonzero(good[::4, ::4])
    ys, xs = ys * 4, xs * 4
    hflow = None
    if len(xs) >= 40:
        src = np.stack([xs, ys], -1).astype(np.float32)
        dst = src + fl[ys, xs]
        hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.0)
        if hm is not None and inl is not None and inl.sum() >= 20:
            p = np.stack([XX, YY, np.ones_like(XX)], -1) @ hm.T.astype(np.float32)
            hflow = np.stack([p[..., 0] / p[..., 2] - XX, p[..., 1] / p[..., 2] - YY], -1)
    if motion == "homography":
        if hflow is None:
            hflow = np.zeros_like(fl) + (fl[good].mean(0) if good.any() else 0)
        return hflow.astype(np.float32)
    base = hflow if hflow is not None else np.zeros_like(fl)
    res = pushpull(fl - base, good)
    return np.where(good[..., None], fl, base + res).astype(np.float32)


# ---- carrying pixels through the frames ---------------------------------------------------------

class _State:
    """For every pixel of a frame: the frame its picture comes from (k, -1: none yet), where
    in that frame (x, y), how many frames it was carried (age), and whether that source is a
    filled key rather than FF7's own pixel (syn)."""
    __slots__ = ("k", "x", "y", "age", "syn")

    def __init__(self, t: int, known: np.ndarray, syn: np.ndarray | None = None):
        self.k = np.where(known, t, -1).astype(np.float32)
        self.x = XX.copy()
        self.y = YY.copy()
        self.age = np.where(known, 0, 10 ** 6).astype(np.float32)
        self.syn = np.zeros((H, W), bool) if syn is None else (syn & known)


def _carry(prev: _State, fl: np.ndarray, back: np.ndarray, into: _State, need: np.ndarray, reach: int,
           tol: float = 1.5) -> None:
    """Fill `into`'s pixels in `need` from `prev`, the neighbouring frame's state, through `fl`
    (where each pixel of this frame is in that one). `back` is the flow the other way: where it
    does not bring a pixel back to where it started (within `tol` pixels), something else
    moves there in that frame (a truck crossing in front) and the pixel is not taken."""
    cv2 = _cv2()
    mx, my = XX + fl[..., 0], YY + fl[..., 1]
    near = lambda a, v: cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=v)
    lin = lambda a, v: cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=v)
    kn = near(prev.k, -1.0)
    bx, by = lin(np.ascontiguousarray(back[..., 0]), 1e3), lin(np.ascontiguousarray(back[..., 1]), 1e3)
    agree = np.hypot(mx + bx - XX, my + by - YY) <= tol
    # only a pixel FF7's frame shows there can be something else crossing; one carried through the
    # hole (or a key's fill) rides two estimates of the set's motion, which need not agree that well
    fresh = (near(prev.age, 1e6) == 0) & ~(near(prev.syn.astype(np.uint8), 0) > 0)
    ok = need & (kn >= 0) & (agree | ~fresh)
    if not ok.any():
        return
    valid = (prev.k >= 0).astype(np.float32)
    kl, vl = lin(prev.k, -1.0), lin(valid, 0.0)
    smooth = (vl > 0.999) & (np.abs(kl - kn) < 1e-3)          # all four neighbours from one frame: interpolate
    xs = np.where(smooth, lin(prev.x, 0.0), near(prev.x, 0.0) + (mx - np.round(mx)))
    ys = np.where(smooth, lin(prev.y, 0.0), near(prev.y, 0.0) + (my - np.round(my)))
    age = near(prev.age, 1e6) + 1
    syn = near(prev.syn.astype(np.uint8), 0) > 0
    ok &= age <= reach
    into.k[ok], into.x[ok], into.y[ok], into.age[ok], into.syn[ok] = kn[ok], xs[ok], ys[ok], age[ok], syn[ok]


def _sweep(order: list[int], flows: dict, holes: dict, reach: int, targets: set, keys: dict | None = None,
           keysyn: dict | None = None) -> dict:
    """Carry pixels along `order` (forward or backward in time): returns {frame: _State} for the
    frames in `targets`. `flows[(t, s)]` is where frame t's pixels are in frame s; `keys`
    ({frame: filled key picture}) makes a key frame's hole a source too, `keysyn` saying which of
    its pixels were filled from around (the rest came from other frames)."""
    out, prev, prev_t = {}, None, None
    for t in order:
        known = ~holes[t]
        syn = None
        if keys and t in keys:
            syn, known = keysyn[t], np.ones((H, W), bool)
        st = _State(t, known, syn)
        if prev is not None:
            _carry(prev, flows[(t, prev_t)], flows[(prev_t, t)], st, ~known, reach)
        if t in targets:
            out[t] = st
        prev, prev_t = st, t
    return out


def _sample(st: _State, pics: dict) -> tuple[np.ndarray, np.ndarray]:
    """(colours, filled) of a state: each pixel sampled once from its source frame."""
    cv2 = _cv2()
    col = np.zeros((H, W, 3), np.float32)
    have = st.k >= 0
    for k in np.unique(st.k[have]).astype(int):
        sel = st.k == k
        src = pics[k]
        s = cv2.remap(src, st.x, st.y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        col[sel] = s[sel]
    return col, have


def _merge(a: _State, b: _State, pics: dict, akeys: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two sweeps' fills of one frame -> (colour, filled, from a key). A source of FF7's own
    pixels beats a filled key; between two of the same kind the nearer in time weighs more."""
    src = {**pics, **(akeys or {})}
    ca, ha = _sample(a, src)
    cb, hb = _sample(b, src)
    wa = np.where(ha, 1.0 / (a.age + 1.0) ** 2, 0.0) * np.where(a.syn & hb & ~b.syn, 0.0, 1.0)
    wb = np.where(hb, 1.0 / (b.age + 1.0) ** 2, 0.0) * np.where(b.syn & ha & ~a.syn, 0.0, 1.0)
    tot = wa + wb
    col = (ca * wa[..., None] + cb * wb[..., None]) / np.maximum(tot, 1e-9)[..., None]
    syn = np.where(wa >= wb, a.syn, b.syn) & (tot > 0)
    return col, tot > 0, syn


# ---- the plate -----------------------------------------------------------------------------------

def source_range(cut: Cut, spec: dict) -> range:
    """The frames whose pixels may fill the hole: `"from"`, or the cut's own frames and up to
    `reach` more either side, inside its shot. Always covers the cut."""
    if spec.get("from"):
        a, b = spec["from"]
    else:
        a, b = cut.first - int(spec["reach"]), cut.last + int(spec["reach"])
        info = config.WORK / "movies" / cut.movie / "info.json"
        if info.exists():
            for s in json.loads(info.read_text()).get("shots", []):
                if s["shot"] == cut.shot:
                    a, b = max(a, s["first"]), min(b, s["last"])
    return range(min(int(a), cut.first), max(int(b), cut.last) + 1)


def digest(cut: Cut, spec: dict, ff7=None) -> str:
    """The plate cache's key: what changes its pixels and nothing else: the spec (less its notes),
    the masks it was made with, FF7's frames and this code's VERSION. Restaging the cast, the
    camera or the cut's file does not change it, so a re-render reuses the plate."""
    key = {"spec": {k: v for k, v in spec.items() if k not in NOT_KEYED}, "version": VERSION}
    if spec["mask"] == "sam":
        p = sam_dir(cut) / "prompts.json"
        key["sam"] = json.loads(p.read_text()).get("made") if p.exists() else None
    if ff7 is not None:
        key["frames"] = frames_key(source_range(cut, spec), ff7)
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]


def clean(cut: Cut, ff7, log=None) -> dict:
    """Make the cut's clean plate: {"frames": {f: uint8 picture}, "stats": ...}. `ff7(g)` is FF7's
    frame g (float32)."""
    t0 = time.time()
    spec = spec_of(cut)
    srcs = source_range(cut, spec)
    targets = set(range(cut.first, cut.last + 1))
    pics = {f: np.ascontiguousarray(ff7(f), dtype=np.float32) for f in srcs}
    holes = masks(cut, spec, srcs, ff7)
    ring = int(spec["ring"])
    phole = {f: _grow(m, ring) for f, m in holes.items()}        # the edge is filled too, for the seam correction
    order = list(srcs)
    flows = {}
    for t, s in zip(order, order[1:]):
        flows[(t, s)] = complete(flow(pics[t], pics[s]), phole[t], spec["motion"])
        flows[(s, t)] = complete(flow(pics[s], pics[t]), phole[s], spec["motion"])
    t_flow = time.time() - t0
    reach = int(spec["reach"])
    fwd = _sweep(order, flows, phole, reach, targets)
    bwd = _sweep(order[::-1], flows, phole, reach, targets)
    fill, have, syn = {}, {}, {}
    for t in targets:
        fill[t], have[t], syn[t] = _merge(fwd[t], bwd[t], pics)
    # what no frame shows: fill it once on key frames and carry that like FF7's own pixels
    left = {t: holes[t] & ~have[t] for t in targets}
    keys: dict[int, np.ndarray] = {}
    keysyn: dict[int, np.ndarray] = {}
    passes = 0
    while any(m.any() for m in left.values()) and passes < 8:
        passes += 1
        t = max(left, key=lambda f: int(left[f].sum()))
        base = np.where(have[t][..., None], fill[t], pics[t])
        keys[t] = grained(pics[t], phole[t] & ~have[t], pushpull(base, ~(phole[t] & ~have[t]))).astype(np.float32)
        keysyn[t] = phole[t] & ~have[t]
        kf = _sweep(order, flows, phole, reach, targets, keys, keysyn)
        kb = _sweep(order[::-1], flows, phole, reach, targets, keys, keysyn)
        for f in targets:
            need = phole[f] & ~have[f]
            if not need.any():
                continue
            c, h, s = _merge(kf[f], kb[f], pics, keys)
            take = need & h
            fill[f][take], have[f][take] = c[take], True
            syn[f][take] = s[take]
            left[f] = holes[f] & ~have[f]
    frames, stats, sources = {}, {}, {}
    order_t = sorted(targets)
    offs, done = {}, {}
    for t in order_t:
        img = pics[t]
        f_ = fill[t]
        miss = phole[t] & ~have[t]
        if miss.any():                              # a last resort: the smudge, frame by frame
            f_ = np.where(miss[..., None], pushpull(np.where(phole[t][..., None] & ~miss[..., None], f_, img), ~miss), f_)
        done[t] = f_
        # seam: the frame-minus-fill difference on the ring round the hole, carried into it
        edge = phole[t] & ~holes[t] & have[t]
        offs[t] = (np.clip(pushpull(np.where(edge[..., None], img - f_, 0.0), edge | ~phole[t]), -40, 40)
                   if edge.sum() > 20 else np.zeros((H, W, 3), np.float32))
    k = int(spec.get("tone", 0))                     # and averaged over ±tone frames, so the fill does not pump
    for i, t in enumerate(order_t):
        near = order_t[max(0, i - k):i + k + 1]
        wsum = sum(phole[s].astype(np.float32) for s in near)
        osum = sum(offs[s] * phole[s][..., None] for s in near)
        off = np.where(wsum[..., None] > 0, osum / np.maximum(wsum, 1e-6)[..., None], offs[t])
        img, f_ = pics[t], done[t] + off * phole[t][..., None]
        miss = phole[t] & ~have[t]
        a = _feather(holes[t], ring)
        frames[t] = img * (1 - a[..., None]) + f_ * a[..., None]
    # steady: inside the hole, the median of the plate over ±steady frames, each warped onto this
    # one along the set's motion, so what shimmers frame to frame (a source switching, the
    # smudge) settles while what moves with the set stays put
    k = int(spec.get("steady", 0))
    if k > 0:
        cv2 = _cv2()
        plain = {t: frames[t] for t in order_t}
        for i, t in enumerate(order_t):
            samples = [plain[t]]
            for step in (1, -1):
                mx, my, s_ = XX.copy(), YY.copy(), t
                for _ in range(k):
                    n_ = s_ + step
                    if n_ not in plain or (s_, n_) not in flows:
                        break
                    fl = flows[(s_, n_)]
                    dx = cv2.remap(np.ascontiguousarray(fl[..., 0]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    dy = cv2.remap(np.ascontiguousarray(fl[..., 1]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    mx, my, s_ = mx + dx, my + dy, n_
                    samples.append(cv2.remap(np.ascontiguousarray(plain[n_], dtype=np.float32), mx, my, cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE))
            med = np.median(np.stack(samples), 0)
            a = _feather(holes[t], ring)[..., None]
            frames[t] = plain[t] * (1 - a) + med * a
    for t in order_t:
        miss = phole[t] & ~have[t]
        frames[t] = np.clip(frames[t] + 0.5, 0, 255).astype(np.uint8)
        src = np.zeros((H, W), np.uint8)              # 1: FF7's pixels from another frame, 2: a carried key fill, 3: smudged here
        src[holes[t] & have[t] & ~syn[t]] = 1
        src[holes[t] & have[t] & syn[t]] = 2
        src[holes[t] & miss] = 3
        sources[t] = src
        stats[t] = {"hole": int(holes[t].sum()), "real": int((holes[t] & have[t] & ~syn[t]).sum()),
                    "key": int((holes[t] & syn[t] & have[t]).sum()), "smudge": int((holes[t] & miss).sum())}
    return {"frames": frames, "stats": stats, "keys": sorted(keys), "seconds": round(time.time() - t0, 1),
            "flow_seconds": round(t_flow, 1), "holes": {t: holes[t] for t in targets}, "sources": sources}


def _feather(hole: np.ndarray, ring: int) -> np.ndarray:
    """1 inside the hole, falling to 0 across the ring outside it."""
    cv2 = _cv2()
    if ring <= 0:
        return hole.astype(np.float32)
    d = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(1.0 - d / (ring + 1.0), 0, 1).astype(np.float32)


# ---- cache ---------------------------------------------------------------------------------------

def frames(cut: Cut, ff7, log=None) -> list[np.ndarray]:
    """The clean plate of every frame of the cut (float32), from the cache when it is current."""
    from PIL import Image
    spec = spec_of(cut)
    d = cache_dir(cut) / "plate"
    meta_p = cache_dir(cut) / "clean.json"
    dg = digest(cut, spec, ff7)
    rng = range(cut.first, cut.last + 1)
    if meta_p.exists() and json.loads(meta_p.read_text()).get("digest") == dg \
            and all((d / f"{f:04d}.png").exists() for f in rng):
        return [np.asarray(Image.open(d / f"{f:04d}.png").convert("RGB")).astype(np.float32) for f in rng]
    r = clean(cut, ff7, log)
    d.mkdir(parents=True, exist_ok=True)
    hd = cache_dir(cut) / "hole"
    hd.mkdir(exist_ok=True)
    for f, img in r["frames"].items():
        Image.fromarray(img).save(d / f"{f:04d}.png")
        Image.fromarray(r["sources"][f] * 85).save(hd / f"{f:04d}.png")      # 0 set, 85 real, 170 key, 255 smudge
    tot = {k: sum(s[k] for s in r["stats"].values()) for k in ("hole", "real", "key", "smudge")}
    meta = {"digest": dg, "spec": spec, "seconds": r["seconds"], "flow_seconds": r["flow_seconds"],
            "keys": r["keys"], "totals": tot, "per_frame": {str(k): v for k, v in r["stats"].items()},
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    from .. import movie as mv
    mv.clean_appledouble(cache_dir(cut))
    return [r["frames"][f].astype(np.float32) for f in rng]


# ---- SAM 2 masks ---------------------------------------------------------------------------------

def sam_python() -> Path:
    return ENV / "env" / "bin" / "python"


def _retrack_window(cut: Cut, spec: dict, srcs: range) -> tuple[int, int] | None:
    """When the only change since the cached masks is prompts added (a fix: a box or a click on a
    bad frame), the frames to track again: the new keys ± `retrack` (default 24), inside the
    source frames. None when everything must be tracked (other changes, no per-figure masks)."""
    d = sam_dir(cut)
    p = d / "prompts.json"
    if not p.exists() or not (d / "each").is_dir():
        return None
    old = json.loads(p.read_text())
    if old.get("frames_range", [srcs.start, srcs.stop - 1]) != [srcs.start, srcs.stop - 1] \
            or old.get("model", "small") != spec.get("sam", "small"):
        return None
    new = spec["prompts"]
    olds = [json.dumps(x, sort_keys=True) for x in old.get("prompts", [])]
    news = [json.dumps(x, sort_keys=True) for x in new]
    if not all(o in news for o in olds) or len(news) == len(olds):
        return None
    added = [x for x, k in zip(new, news) if k not in olds]
    pad = int(spec.get("retrack", 24))
    a = max(srcs.start, min(int(x["frame"]) for x in added) - pad)
    b = min(srcs.stop - 1, max(int(x["frame"]) for x in added) + pad)
    return a, b


def make_sam_masks(cut: Cut, ff7, log=print, full: bool = False) -> Path:
    """Run SAM 2's video predictor over the cut's source frames from the spec's prompts and
    cache one mask per frame (`sam_dir`; per figure in `each/<id>/`). Runs
    tools/cine/sam_masks.py in the NAS env. When prompts were only added since the last run,
    only the frames round the new ones are tracked again (`_retrack_window`), seeded at the
    window's ends with the cached masks, and spliced in."""
    from PIL import Image
    spec = spec_of(cut)
    if not spec.get("prompts"):
        raise CineError(f"{cut.name}: \"mask\": \"sam\" needs \"prompts\" ([{{\"frame\": f, \"box\": [x0, y0, x1, y1]}}, ...])")
    py = sam_python()
    if not py.exists():
        raise CineError(f"no SAM 2 env at {ENV}/env (docs/FMV.md \"Clean plates\": setup)")
    srcs = source_range(cut, spec)
    d = sam_dir(cut)
    d.mkdir(parents=True, exist_ok=True)
    win = None if full else _retrack_window(cut, spec, srcs)
    a, b = win or (srcs.start, srcs.stop - 1)
    prompts = [x for x in spec["prompts"] if a <= int(x["frame"]) <= b]
    seeds = []
    if win:                                       # the cached figures at the window's ends hold the tracking there
        for edge in sorted({a, b} - {srcs.start, srcs.stop - 1}):
            for idd in sorted((d / "each").iterdir()) if (d / "each").is_dir() else []:
                m = idd / f"{edge:04d}.png"
                if idd.name.isdigit() and m.exists() and (np.asarray(Image.open(m)) > 127).any():
                    seeds.append({"id": int(idd.name), "frame": edge, "mask": str(m)})
    import tempfile
    config.SCRATCH.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="sam-", dir=config.SCRATCH))   # local: the NAS adds ._ files SAM 2 would read as frames
    out = Path(tempfile.mkdtemp(prefix="sam-out-", dir=config.SCRATCH)) if win else d
    for i, f in enumerate(range(a, b + 1)):
        Image.fromarray(np.clip(ff7(f), 0, 255).astype(np.uint8)).save(work / f"{i:05d}.jpg", quality=95)
    spans = {str(int(x.get("id", i + 1))): x["span"] for i, x in enumerate(spec["prompts"]) if x.get("span")}
    job = {"frames": str(work), "first": a, "out": str(out), "prompts": prompts, "seeds": seeds, "spans": spans,
           "model": spec.get("sam", "small"), "weights": str(ENV / "weights"), "each": True}
    (d / "job.json").write_text(json.dumps(job))
    t = time.time()
    r = subprocess.run([str(py), str(SAM_SCRIPT), str(d / "job.json")], capture_output=True, text=True)
    if r.returncode:                              # Metal asserts on some multi-figure runs: the CPU is slower but sure
        log(f"{cut.name}: SAM 2 failed on Metal, again on the CPU")
        (d / "job.json").write_text(json.dumps({**job, "device": "cpu"}))
        r = subprocess.run([str(py), str(SAM_SCRIPT), str(d / "job.json")], capture_output=True, text=True)
    (d / "sam.log").write_text(r.stdout + r.stderr)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    if r.returncode:
        if win:
            shutil.rmtree(out, ignore_errors=True)
        raise CineError(f"{cut.name}: SAM 2 failed (log {d / 'sam.log'}):\n" + "\n".join((r.stdout + r.stderr).splitlines()[-15:]))
    if win:                                       # splice: the window's figures replace the cached ones there
        for idd in (out / "each").iterdir() if (out / "each").is_dir() else []:
            (d / "each" / idd.name).mkdir(parents=True, exist_ok=True)
            for f in range(a, b + 1):
                (d / "each" / idd.name / f"{f:04d}.png").unlink(missing_ok=True)
            for m in idd.glob("[0-9]*.png"):
                shutil.copyfile(m, d / "each" / idd.name / m.name)
        for f in range(a, b + 1):
            u = np.zeros((H, W), bool)
            for idd in (d / "each").iterdir():
                m = idd / f"{f:04d}.png"
                if idd.name.isdigit() and m.exists():
                    u |= np.asarray(Image.open(m)) > 127
            Image.fromarray((u * 255).astype(np.uint8)).save(d / f"{f:04d}.png")
        shutil.rmtree(out, ignore_errors=True)
    (d / "prompts.json").write_text(json.dumps({"digest": sam_prompt_digest(cut, spec), "prompts": spec["prompts"],
                                                "frames": frames_key(srcs, ff7), "frames_range": [srcs.start, srcs.stop - 1],
                                                "model": spec.get("sam", "small"), "tracked": [a, b],
                                                "seconds": round(time.time() - t, 1),
                                                "made": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")
    from .. import movie as mv
    mv.clean_appledouble(d)
    log(f"{cut.name}: SAM 2 masks for f{a}-{b}" + (" (re-tracked round the new keys)" if win else "")
        + f" in {time.time() - t:.0f}s -> {d}")
    return d


# ---- the bake-off: the plate the cut had, the clean one, and both under the cast ---------------

KEEP = ("front", "over", "gain", "blur", "unletter")        # plate settings a clean plate keeps from the one it replaces


def pair(cut: Cut) -> tuple[Cut, Cut]:
    """(the cut with the plate it had, the cut with the clean plate). A trial (the sidecar, the
    cut's plate not clean) compares against the cut's own plate; a cut that uses the clean
    plate compares against the sidecar's `"before"`."""
    import dataclasses
    spec = spec_of(cut)
    if spec is None:
        raise CineError(f"{cut.name}: no clean plate ({sidecar(cut).name} or \"clean\" in the plate)")
    if uses_clean(cut):
        before = spec.get("before") or {k: v for k, v in cut.plate.items() if k != "clean"}
        return dataclasses.replace(cut, plate=dict(before)), cut
    keep = {k: v for k, v in cut.plate.items() if k in KEEP}
    return cut, dataclasses.replace(cut, plate={"ff7": True, "clean": True, **keep})


def _label(img: np.ndarray, text: str) -> np.ndarray:
    from .render import label
    return label(np.ascontiguousarray(img), text)


def _sources_overlay(fr: np.ndarray, src: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """FF7's frame with the hole coloured by where its pixels came from (green: FF7's own from
    another frame, yellow: a key's fill carried, red: smudged on the frame); dimmed where our
    cast covers the plate, so what stays bright is the part of the hole that is seen."""
    out = fr.astype(np.float32).copy()
    tint = {1: (40, 220, 60), 2: (240, 210, 40), 3: (240, 40, 40)}
    for v, c in tint.items():
        m = src == v
        out[m] = out[m] * 0.35 + np.array(c, np.float32) * 0.65
    if alpha is not None:
        cover = (alpha > 0.5) & (src > 0)
        out[cover] *= 0.35
    return np.clip(out, 0, 255).astype(np.uint8)


def temporal(fr: list, now: list, new: list, holes: list, alphas: list | None) -> dict:
    """Flicker: per pixel, how much a plate changes from one frame to the next once the camera's
    motion is taken out (the next frame warped back by the set's flow, measured on FF7's frames
    with both plates' repainted areas filled from round them), as a mean absolute difference
    (0-255). Measured where either plate repaints FF7's frame (`inside`), there where our cast
    does not cover it (`seen`), on FF7's untouched pixels well away from both (`outside`: what
    FF7's own footage does, compression noise and all, the level to compare with), and on a ring
    6-16 px round the repainted area (`near`: the footage where the set moves as it does behind
    the figure; far-off still sky or a dark wall makes `outside` low when the hole is over
    something that moves, PARASHOT's airship, the altar's light). Returns the numbers, per-frame
    curves and the difference pictures."""
    cv2 = _cv2()
    acc = {k: {"now": [0.0, 0], "clean": [0.0, 0]} for k in ("inside", "seen", "outside", "near")}
    curve = {"now": [], "clean": []}
    pics = []
    for i in range(len(fr) - 1):
        changed = (np.abs(now[i] - fr[i]).max(-1) > 3) | holes[i]
        nxt = (np.abs(now[i + 1] - fr[i + 1]).max(-1) > 3) | holes[i + 1]
        fl = complete(flow(fr[i], fr[i + 1]), _grow(changed | nxt, 3), "flow")
        mx, my = XX + fl[..., 0], YY + fl[..., 1]
        inb = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
        inside = changed & inb
        outside = ~_grow(changed | nxt, 6) & inb
        near = outside & _grow(changed, 16)
        seen = inside & (alphas[i] < 0.98) if alphas is not None else None
        diffs = []
        for name, pl in (("now", now), ("clean", new)):
            back = cv2.remap(np.ascontiguousarray(pl[i + 1], dtype=np.float32), mx, my, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
            dd = np.abs(np.asarray(pl[i], np.float32) - back).mean(-1)
            diffs.append(dd)
            for k, m in (("inside", inside), ("seen", seen), ("outside", outside), ("near", near)):
                if m is not None and m.any():
                    acc[k][name][0] += float(dd[m].sum())
                    acc[k][name][1] += int(m.sum())
            curve[name].append(round(float(dd[inside].mean()), 2) if inside.any() else 0.0)
        pics.append(diffs)
    out = {k: {n: round(v[0] / v[1], 2) if v[1] else None for n, v in d.items()} for k, d in acc.items()}
    return {"flicker": out, "curve": curve, "pics": pics}


def _curve_png(curve: dict, first: int, path: Path) -> None:
    """The per-frame flicker inside the repainted area, the plate now (orange) and the clean one
    (blue), on one scale."""
    from PIL import Image, ImageDraw
    n = len(curve["now"])
    if not n:
        return
    w, h, pad = max(320, 3 * n), 200, 24
    top = max(max(curve["now"]), max(curve["clean"]), 1.0)
    im = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (24, 24, 28))
    d = ImageDraw.Draw(im)
    for v in range(0, int(top) + 1, max(1, int(top) // 5)):
        y = pad + h - h * v / top
        d.line([(pad, y), (pad + w, y)], fill=(60, 60, 66))
        d.text((2, y - 6), str(v), fill=(160, 160, 160))
    for name, col in (("now", (240, 150, 40)), ("clean", (80, 160, 255))):
        pts = [(pad + w * i / max(n - 1, 1), pad + h - h * v / top) for i, v in enumerate(curve[name])]
        d.line(pts, fill=col, width=2)
    d.text((pad, 4), f"flicker inside the repainted area per frame, f{first}-{first + n}: plate now (orange), clean (blue)",
           fill=(220, 220, 220))
    im.save(path)


def bakeoff(cut: Cut, movie, log=print) -> dict:
    """Make the clean plate (and SAM 2's masks first, when stale) and write, in `cache_dir(cut)`:
    `compare.mp4` (FF7, the plate it had, the hole by source, the clean plate), `final.mp4` (the
    finished cut over each plate, when the cut's renders are there: `fs7 cine render`),
    `temporal.mp4` (each plate's change from frame to frame with the camera's motion taken out),
    `flicker.png` (that per frame), `compare.png` (a sheet of both) and `bakeoff.json`."""
    from PIL import Image
    from .. import movie as mv
    from . import plates, render
    before, after = pair(cut)
    spec = spec_of(cut)
    ff7 = lambda f: plates.source_frame(movie, f).astype(np.float32)
    if spec["mask"] == "sam":
        if not sam_current(cut, spec, ff7):
            make_sam_masks(cut, ff7, log)
    t = time.time()
    new = plates.frames(after, movie)
    t_clean = time.time() - t
    now = plates.frames(before, movie)
    rng = list(range(cut.first, cut.last + 1))
    d = cache_dir(cut)
    color_dir = render.cut_dir(cut) / "color"
    stage_p = render.cut_dir(cut) / "stage.json"
    have_color = stage_p.exists() and all((color_dir / f"{f:04d}.png").exists() for f in rng)
    per = json.loads(stage_p.read_text())["per_frame"] if have_color else {}
    grid, finals, rows, seen = [], [], [], {"hole": 0, "seen": 0, "seen_real": 0, "seen_key": 0, "seen_smudge": 0}
    pick = set(rng[round(i * (len(rng) - 1) / 5)] for i in range(6))
    for i, f in enumerate(rng):
        fr = plates.source_frame(movie, f)
        src = np.asarray(Image.open(d / "hole" / f"{f:04d}.png")) // 85
        alpha = cast_alpha(cut, f, color_dir) if have_color else None
        panes = [_label(fr, f"FF7 f{f}"), _label(now[i], "plate now"),
                 _label(_sources_overlay(fr, src, alpha), "hole: green FF7 / yellow key / red smudge"),
                 _label(new[i], "clean plate")]
        grid.append(np.concatenate([np.concatenate(panes[:2], 1), np.concatenate(panes[2:], 1)], 0))
        if alpha is not None:
            vis = (src > 0) & (alpha < 0.98)
            seen["hole"] += int((src > 0).sum())
            seen["seen"] += int(vis.sum())
            for k, v in (("seen_real", 1), ("seen_key", 2), ("seen_smudge", 3)):
                seen[k] += int((vis & (src == v)).sum())
            col = np.asarray(Image.open(color_dir / f"{f:04d}.png"))
            a = render.finish(before, movie, f, col, now[i], per[str(f)])
            b = render.finish(cut, movie, f, col, new[i], per[str(f)], plate_cut=after)
            finals.append(np.concatenate([_label(a, f"f{f} plate now"), _label(b, "clean plate")], 1))
        if f in pick:
            rows.append((f, panes, finals[-1] if finals else None))
    # temporal consistency: flicker numbers, a curve and the frame-to-frame difference clip
    fr_all = [ff7(f) for f in rng]
    holes_all = [np.asarray(Image.open(d / "hole" / f"{f:04d}.png")) > 0 for f in rng]
    alphas = [cast_alpha(cut, f, color_dir) for f in rng] if have_color else None
    tmp = temporal(fr_all, now, new, holes_all, alphas)
    _curve_png(tmp["curve"], cut.first, d / "flicker.png")
    amp = lambda a: np.repeat(np.clip(a * 6, 0, 255).astype(np.uint8)[..., None], 3, -1)
    mv.write_mp4(d / "temporal.mp4", (np.concatenate([_label(amp(a), f"f{rng[i]}: change to the next frame, x6: plate now"),
                                                     _label(amp(b), "clean plate")], 1)
                                      for i, (a, b) in enumerate(tmp["pics"])), W * 2, H, crf=16)
    mv.write_mp4(d / "compare.mp4", grid, W * 2, H * 2, crf=14)
    if finals:
        mv.write_mp4(d / "final.mp4", finals, W * 4, H * 2, crf=14)
    elif (d / "final.mp4").exists():
        (d / "final.mp4").unlink()
    # the sheet: per picked frame a column of FF7 / now / hole / clean (/ finished now / finished clean)
    n_rows = 6 if finals else 4
    sheet = np.zeros((n_rows * H, len(rows) * W, 3), np.uint8)
    for c, (f, panes, fin) in enumerate(rows):
        col = list(panes)
        if fin is not None:
            col += [render._down(fin[:, :W * 2]), render._down(fin[:, W * 2:])]
        for r_, img in enumerate(col):
            sheet[r_ * H:(r_ + 1) * H, c * W:(c + 1) * W] = img
    Image.fromarray(sheet).save(d / "compare.png")
    meta = json.loads((d / "clean.json").read_text())
    rep = {"cut": cut.name, "movie": cut.movie, "uses_clean": uses_clean(cut), "frames": [cut.first, cut.last],
           "note": spec.get("note", ""), "mask": spec["mask"], "motion": spec["motion"],
           "clean_seconds": meta["seconds"], "plate_seconds": round(t_clean, 1), "totals": meta["totals"],
           "sam_seconds": (json.loads((sam_dir(cut) / "prompts.json").read_text()).get("seconds")
                           if spec["mask"] == "sam" else None),
           "seen": seen if have_color else None, "final": bool(finals),
           "flicker": tmp["flicker"], "curve": tmp["curve"],
           "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    (d / "bakeoff.json").write_text(json.dumps(rep, indent=1) + "\n")
    mv.clean_appledouble(d)
    return rep


# ---- a quick look: seconds, not a bake-off ---------------------------------------------------------

def preview(cut: Cut, movie, log=print) -> dict:
    """`fs7 cine plate NAME CUT --preview`: bring the masks up to date (only the frames round a new
    key are tracked again) and write `preview.png`: eight frames (spread over the re-tracked
    stretch after a fix, else over the cut) as FF7 with the mask over it, the cached clean plate
    (or "stale" when the masks or settings changed since it was made) and the finished cut over
    it when the cut's renders are there. No plate is made: `fs7 cine plate NAME CUT` does that."""
    from PIL import Image
    from . import plates, render
    t0 = time.time()
    spec = spec_of(cut)
    if spec is None:
        raise CineError(f"{cut.name}: no clean plate ({sidecar(cut).name})")
    ff7 = lambda f: plates.source_frame(movie, f).astype(np.float32)
    sam_s = 0.0
    if spec["mask"] == "sam" and not sam_current(cut, spec, ff7):
        t = time.time()
        make_sam_masks(cut, ff7, log)
        sam_s = time.time() - t
    d = cache_dir(cut)
    lo, hi = cut.first, cut.last
    st = sam_dir(cut) / "prompts.json"
    if spec["mask"] == "sam" and st.exists():
        tr = json.loads(st.read_text()).get("tracked")
        if tr and tr != [source_range(cut, spec).start, source_range(cut, spec).stop - 1]:
            lo, hi = max(lo, tr[0]), min(hi, tr[1])
            if lo > hi:
                lo, hi = cut.first, cut.last
    pick = sorted({lo + round(i * (hi - lo) / 7) for i in range(8)})
    raw = masks(cut, {**spec, "smooth": 0, "grow": 0}, range(min(pick), max(pick) + 1), ff7)
    meta_p = d / "clean.json"
    current = meta_p.exists() and json.loads(meta_p.read_text()).get("digest") == digest(cut, spec, ff7)
    color_dir = render.cut_dir(cut) / "color"
    stage_p = render.cut_dir(cut) / "stage.json"
    per = json.loads(stage_p.read_text())["per_frame"] if stage_p.exists() else {}
    _, after = pair(cut)
    rows = 3 if per else 2
    sheet = np.zeros((rows * H, len(pick) * W, 3), np.uint8)
    for c, f in enumerate(pick):
        fr = ff7(f)
        over = fr.copy()
        m = raw[f]
        over[m] = over[m] * 0.45 + np.array([255, 0, 255], np.float32) * 0.55
        sheet[:H, c * W:(c + 1) * W] = _label(np.clip(over, 0, 255).astype(np.uint8), f"f{f} mask")
        pp = d / "plate" / f"{f:04d}.png"
        pl = np.asarray(Image.open(pp).convert("RGB")) if current and pp.exists() else fr.astype(np.uint8)
        sheet[H:2 * H, c * W:(c + 1) * W] = _label(pl, "clean plate" if current else "plate stale: fs7 cine plate")
        if per and (color_dir / f"{f:04d}.png").exists() and str(f) in per:
            fin = render.finish(cut, movie, f, np.asarray(Image.open(color_dir / f"{f:04d}.png")), pl,
                                per[str(f)], plate_cut=after)
            sheet[2 * H:, c * W:(c + 1) * W] = _label(render._down(fin), "finished")
    Image.fromarray(sheet).save(d / "preview.png")
    from .. import movie as mv
    mv.clean_appledouble(d)
    return {"path": str(d / "preview.png"), "frames": pick, "plate_current": current,
            "sam_seconds": round(sam_s, 1), "seconds": round(time.time() - t0, 1)}

"""Consistency checks for the movies (docs/FMV.md "Consistency and rework"), part of `fs7 cine check`:

* **cast**: every movie shows a character as its canonical definition says
  (`mod/movies/cast/<name>.cine.json`, its `movie` section: height, look) unless the cut declares
  an override (`c.actor("susan", height=1.70, why="…")`, `actor.override("material", "…")`).
  Static (the cuts' source: a height or a HEIGHT table that differs from the canonical one) and
  recorded (what the renders actually used: heights, heads asked for and missing, materials a cut
  changed).
* **shots**: adjacent cuts of one shot (one camera move or set) share their plate kind, light rig
  and grade, and show no brightness or colour step at the cut beyond FF7's own. Reported, not fixed.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from .. import config
from .cuts import Cut, root


# ---- the canonical cast ---------------------------------------------------------------------------

def canon(mod: Path | None = None) -> dict[str, dict]:
    """name -> the recipe's `movie` section plus its heads: {"height": m, "heads": [...], "look": {...}}."""
    out = {}
    for p in sorted(((mod or config.MOD) / "movies" / "cast").glob("*.cine.json")):
        if p.name.startswith("."):                 # the NAS's ._name AppleDouble files
            continue
        r = json.loads(p.read_text())
        m = dict(r.get("movie") or {})
        m["heads"] = sorted(r.get("heads", {}))
        out[p.name[:-len(".cine.json")]] = m
    return out


def _num(node) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def static_cast(mod: Path | None = None) -> list[str]:
    """Heights in the cuts' source that differ from the canonical ones without a `why`."""
    cast = canon(mod)
    problems = []
    for p in sorted(root(mod).rglob("*.py")):
        if p.name.startswith((".", "_")):
            continue
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        rel = p.relative_to(root(mod))
        for node in ast.walk(tree):
            # HEIGHT = {"susan": 1.70, ...}: a table of the cast's heights
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and k.value in cast and _num(v) is not None:
                        h = cast[k.value].get("height")
                        if h is not None and abs(_num(v) - h) > 1e-6:
                            problems.append(f"{rel}:{node.lineno}: {k.value} at {_num(v)} m, canonical {h} m "
                                            "(mod/movies/cast/" + k.value + ".cine.json; an override needs why=)")
            # c.actor("susan", height=1.70) / gang.cast(c, "susan", height=1.70) without why=
            if isinstance(node, ast.Call):
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                name = next((a.value for a in node.args if isinstance(a, ast.Constant) and a.value in cast), None)
                if name and "height" in kw and _num(kw["height"]) is not None and "why" not in kw:
                    h = cast[name].get("height")
                    if h is not None and abs(_num(kw["height"]) - h) > 1e-6:
                        problems.append(f"{rel}:{node.lineno}: {name} at {_num(kw['height'])} m, canonical {h} m, no why=")
    return problems


def recorded_cast(records: list[tuple[Cut, dict]], mod: Path | None = None) -> list[str]:
    """What the renders used against the canonical cast."""
    cast = canon(mod)
    problems = []
    for cut, deps in records:
        for actor, e in (deps or {}).get("cast", {}).items():
            c = cast.get(e.get("cast", actor))
            if c is None:
                continue
            over = e.get("overrides", {})
            h = c.get("height")
            if h is not None and abs(float(e.get("height", h)) - h) > 1e-6 and "height" not in over:
                problems.append(f"{cut.movie}/{cut.name}: {actor} rendered at {e['height']} m, canonical {h} m, no override")
            for m in e.get("missing_heads", []):
                problems.append(f"{cut.movie}/{cut.name}: {actor} asked for head {m!r}, the model has "
                                f"{', '.join(c['heads'])}: it showed its default")
            if e.get("materials_changed") and "material" not in over:
                problems.append(f"{cut.movie}/{cut.name}: {actor}'s materials changed by the cut "
                                f"({', '.join(e['materials_changed'][:4])}) with no declared override")
    return problems


# ---- shots ------------------------------------------------------------------------------------------

def pairs(cut_list: list[Cut]) -> list[tuple[Cut, Cut]]:
    """Adjacent cuts of one shot that meet (one continuous move or set)."""
    out = []
    by = sorted(cut_list, key=lambda c: (c.movie, c.first))
    for a, b in zip(by, by[1:]):
        if a.movie == b.movie and a.shot == b.shot and b.first <= a.last + 1 + max(a.fade_out, b.fade_in):
            out.append((a, b))
    return out


def _grade(cut: Cut) -> dict:
    p = cut.plate
    return {"bloom": cut.bloom, "gain": p.get("gain", 1.0), "blur": p.get("blur", 0.0), "engine": cut.engine}


def _kind(cut: Cut, deps: dict | None) -> str:
    if deps and deps.get("plate", {}).get("kind"):
        return deps["plate"]["kind"]
    p = cut.plate
    for k in ("clean", "fn", "video", "keys", "hold", "retime", "erase", "color"):
        if p.get(k) not in (None, False):
            return {"erase": "smudge"}.get(k, k)
    return "ff7"


def _frame(cut: Cut, f: int) -> np.ndarray | None:
    """A finished frame of the cut (640x448 RGB) from frames/ or cut.mp4."""
    from PIL import Image
    from .render import cut_dir
    d = cut_dir(cut)
    p = d / "frames" / f"{f:04d}.png"
    if p.exists():
        return np.asarray(Image.open(p).convert("RGB"))
    if (d / "cut.mp4").exists():
        from .. import movie as mv
        from .render import H, SCALE, W
        frames = list(mv.read_video(d / "cut.mp4", W * SCALE, H * SCALE, f - cut.first + 1))
        return frames[-1] if frames else None
    return None


def _alpha(cut: Cut, f: int) -> np.ndarray | None:
    from PIL import Image
    from .render import cut_dir
    p = cut_dir(cut) / "color" / f"{f:04d}.png"
    if not p.exists():
        return None
    return np.asarray(Image.open(p))[..., 3].astype(np.float32) / 255


def _mean(img: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    f = img.astype(np.float32)
    if w is None:
        return f.reshape(-1, 3).mean(0)
    s = w.sum()
    return (f * w[..., None]).reshape(-1, 3).sum(0) / s if s > 50 else None


def shots(cut_list: list[Cut], records: dict[str, dict | None], movie=None, step: float = 8.0) -> list[str]:
    """Jumps between adjacent cuts of one shot: plate kind, light rig, grade; and the measured step in
    mean brightness and colour (whole frame, and the cast where Blender's alpha is on disk) at the
    cut, beyond FF7's own step between the same two frames."""
    out = []
    for a, b in pairs(cut_list):
        da, db = records.get(a.name), records.get(b.name)
        tag = f"{a.movie} shot {a.shot}: {a.name} -> {b.name}"
        ka, kb = _kind(a, da), _kind(b, db)
        if ka != kb:
            out.append(f"{tag}: plate {ka} -> {kb} on one shot (the set changes look at the cut)")
        ga, gb = _grade(a), _grade(b)
        diff = [f"{k} {ga[k]} -> {gb[k]}" for k in ga if ga[k] != gb[k]]
        if diff:
            out.append(f"{tag}: grade differs: {', '.join(diff)}")
        la, lb = (da or {}).get("lights"), (db or {}).get("lights")
        if la is not None and lb is not None and la != lb:
            out.append(f"{tag}: light rig differs ({len(la)} lights -> {len(lb)}: {_light_diff(la, lb)})")
        if b.first <= a.last:                # they dissolve: both cuts on the same frame, mid-dissolve
            fa = fb = (b.first + a.last) // 2
            where = f"across the dissolve (both at f{fa})"
        else:
            fa, fb = a.last, b.first
            where = "at the cut"
        ia, ib = _frame(a, fa), _frame(b, fb)
        if ia is None or ib is None:
            continue
        ours = _mean(ib) - _mean(ia)
        theirs = np.zeros(3, np.float32)
        if movie is not None and fa != fb:
            from . import plates
            theirs = _mean(plates.source_frame(movie, fb)) - _mean(plates.source_frame(movie, fa))
        excess = ours - theirs
        if np.abs(excess).max() > step:
            out.append(f"{tag}: picture steps {_rgb(ours)} {where}" + (f" (FF7's own {_rgb(theirs)})" if fa != fb else ""))
        wa, wb = _alpha(a, fa), _alpha(b, fb)
        if wa is not None and wb is not None:
            ca, cb = _mean(ia, _fit(wa, ia)), _mean(ib, _fit(wb, ib))
            if ca is not None and cb is not None and np.abs(cb - ca).max() > step * 2:
                out.append(f"{tag}: the cast steps {_rgb(cb - ca)} in mean colour {where} (light or grade?)")
    return out


def _fit(w: np.ndarray, img: np.ndarray) -> np.ndarray:
    if w.shape == img.shape[:2]:
        return w
    from PIL import Image
    return np.asarray(Image.fromarray((w * 255).astype(np.uint8)).resize(img.shape[1::-1])).astype(np.float32) / 255


def _rgb(v) -> str:
    return "(" + ", ".join(f"{x:+.0f}" for x in v) + ")"


def _light_diff(la: list, lb: list) -> str:
    sa, sb = {json.dumps(x, sort_keys=True) for x in la}, {json.dumps(x, sort_keys=True) for x in lb}
    only_a, only_b = len(sa - sb), len(sb - sa)
    return f"{only_a} only before, {only_b} only after"

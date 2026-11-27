"""`fs7 preview field|battle|summon NAME`: the offline preview.

Writes to out/<branch>/preview/<kind>-<NAME>/ (or --out):

    turntable.png        8 views at rest: original, and the mod below it
    stats.png/json       counts and budget vs the game's limits
    anims.png            every animation, 8 frames each (flagged triangles magenta)
    clips/<anim>.gif     one clip per animation, original | mod side by side (--mp4: also MP4)
    skin.txt/json/png    the skin check (when there is a mod version)
    animcheck.txt/json/png  the animation template check of a mod glTF: its own skeleton and
                         animations against FF7's (fs7.preview.animcheck), ghost overlay of the worst frames
    index.html           all of it on one page

The "mod version" is --gltf, else mod/models/<kind>/<NAME>, else the model
in --image (a built disc). Without one, only the original is shown.
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config
from . import sheets
from .model import PreviewModel
from .render import Camera, all_points, draw, turntable
from .raster import fit_camera
from .skin import check, write as write_skin
from .sources import Loaded, load, mod_gltf


def out_dir(kind: str, name: str, out: str | None) -> Path:
    if out:
        return Path(out)
    from ..tasks import channel
    return config.OUT / channel() / "preview" / f"{kind}-{name.upper()}"


def pick_anims(model: PreviewModel, spec: str) -> list[int]:
    """Which animations get clips and sheet rows."""
    if spec in ("", "own"):
        return list(range(model.stats.get("own_anims", len(model.anims))))
    if spec == "all" or spec.startswith("map:"):
        return list(range(len(model.anims)))
    if spec == "none":
        return []
    out = []
    for part in spec.split(","):
        if "-" in part and part.replace("-", "").isdigit():
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(model.anim_index(part.strip()))
    return [i for i in out if 0 <= i < len(model.anims)]


def shared_camera(models: list[PreviewModel], anim: int | None, yaw: float, pitch: float, size) -> Camera:
    pts = [all_points(m, anim if anim is None or anim < len(m.anims) else None) for m in models]
    return fit_camera(np.concatenate(pts), models[0].front + yaw, pitch, size)


def stats_lines(m: PreviewModel, loaded: Loaded | None, orig: PreviewModel | None) -> list[tuple[str, tuple]]:
    s = m.stats
    lines = [(f"source  {m.source}", sheets.DIM)]
    o = orig.stats if orig is not None else {}

    def cmp(k):
        if k in o and o[k] != s.get(k):
            return f"  (original {o[k]})"
        return ""
    for k in ("polygons", "weapon_polygons", "triangles", "vertices", "bones", "parts", "textures", "animations"):
        if k in s:
            lines.append((f"{k:16} {s[k]}{cmp(k)}", sheets.INK))
    frames = sum(a.frames for a in m.anims)
    if m.anims:
        lines.append((f"{'frames':16} {frames} at {m.anims[0].fps:g} fps ({frames / m.anims[0].fps:.0f} s)", sheets.INK))
    if s.get("unknown_texture_polygons"):
        lines.append((f"{s['unknown_texture_polygons']} textured polygons use a texture outside the model "
                      f"(drawn as a checker)", sheets.WARN))
    if loaded is not None:
        x = loaded.extra
        if "bytes" in x:
            what = "creature container vs its room" if m.kind == "summon" else "decompressed, original -> mod"
            lines.append((f"{'bytes':16} {x['bytes'][0]:,} -> {x['bytes'][1]:,} ({what})", sheets.DIM))
        if "packed" in x:
            lines.append((f"{'on disc':16} {x['packed'][0]:,} -> {x['packed'][1]:,} bytes; sectors "
                          f"{x['sectors'][0]} -> {x['sectors'][1]}", sheets.DIM))
        if x.get("packets"):
            lines.append((f"{'GPU packets':16} {x['packets']:+d} bytes per frame buffer", sheets.DIM))
        for n in loaded.notes[:8]:
            lines.append((f"import: {n}"[:110], sheets.DIM))
        for e in loaded.errors:
            lines.append((f"ERROR {e}"[:110], sheets.BAD))
    return lines


def run(args) -> int:
    kind = args.kind
    name = args.name
    t0 = time.time()
    out = out_dir(kind, name, args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {}
    if kind == "field":
        kw["anims"] = args.anims if args.anims.startswith("map:") or args.anims == "all" else "all"
    if kind == "battle":
        kw["weapon"] = None if args.weapon < 0 else args.weapon
    if kind == "summon" and args.file:
        kw["file"] = args.file
    try:
        base = load(kind, name, None, None, args.disc, **kw)
    except (KeyError, FileNotFoundError) as e:
        sys.exit(f"fs7 preview: {e.args[0] if isinstance(e, KeyError) else e}")
    orig = base.model
    gltf = Path(args.gltf) if args.gltf else (None if args.no_mod else mod_gltf(kind, name))
    current: Loaded | None = None
    if gltf is not None:
        current = load(kind, name, gltf, args.image, args.disc, **kw)
    elif args.image:
        current = load(kind, name, None, args.image, args.disc, **kw)
    if kind == "field":
        own = len(load("field", name, None, None, args.disc, anims="own").model.anims)
        for m in (orig, current.model if current else None):
            if m is not None:
                m.stats["own_anims"] = own
                m.stats["animations"] = own
    mod = current.model if current is not None and len(current.model.tris) else None
    models = [orig] + ([mod] if mod is not None else [])
    titles = ["original (base disc)"] + ([f"mod: {current.model.source}"] if mod is not None else [])
    size = (320, 240)
    sc = args.scale
    t_load = time.time() - t0

    # skin check
    rep = None
    flag = None
    if current is not None:
        from .rigs import by_design
        rep = check(current.model, orig, current, gltf, kind, by_design(kind, name, getattr(args, "rig", None)))
        write_skin(rep, out, mod)
        if mod is not None:
            flag = rep.flagged(len(mod.tris))
            if not flag.any():
                flag = None
    t_skin = time.time() - t0 - t_load

    # animation template check: the glTF's own skeleton and animations against FF7's
    arep = None
    if gltf is not None:
        from .animcheck import run as anim_check
        arep = anim_check(kind, name, gltf, out, args.disc, args.file if kind == "summon" else None,
                          orig_model=None if kind == "field" else orig, ghost=not args.check_only)

    if args.check_only:
        print(rep.text(mod) if rep else f"{name}: nothing to check (no --gltf, no mod/ file, no --image)")
        if arep is not None:
            print(arep.text())
        return 0 if (rep is None or rep.ok) and (arep is None or arep.ok) else 1

    # turntable
    cam = shared_camera(models, None, 0.0, 10.0, size)
    rows = []
    for m, title in zip(models, titles):
        views = turntable(m, args.views, size=size, camera=cam,
                          highlight=flag if m is mod else None)
        rows.append(sheets.label(sheets.scaled(sheets.grid(views, len(views)), 1), title, 13))
    tt = sheets.stack(*rows)
    tt.save(out / "turntable.png")

    # stats card
    front = draw(models[-1], models[-1].poses(None)[0], Camera(cam.target, cam.distance, models[-1].front + 30,
                                                               10.0, cam.fov, size))
    lines = stats_lines(models[-1], current, orig if mod is not None else None)
    if rep is not None:
        for i in rep.issues:
            color = {"error": sheets.BAD, "warn": sheets.WARN}.get(i.level, sheets.OK)
            lines.append((f"{i.level.upper():5} {i.what}: {i.text}"[:118], color))
    if arep is not None:
        color = {"error": sheets.BAD, "warn": sheets.WARN}.get(arep.level, sheets.OK)
        lines.append((f"animation template: {arep.summary()}"[:118], color))
    sheets.card(lines, 760, f"{kind} model {name.upper()}", front).save(out / "stats.png")
    (out / "stats.json").write_text(json.dumps({"original": orig.stats, "mod": mod.stats if mod else None,
                                                "loaded": current.extra if current else None,
                                                "notes": current.notes if current else []}, indent=1,
                                               default=str))

    # skin highlight: the worst frame, original next to mod
    if rep is not None and mod is not None:
        w = rep.worst()
        pics = []
        if w is not None:
            ai, fi = w.where
            c = shared_camera(models, ai, 30.0, 10.0, size)
            shots = []
            for m in models:
                p = m.poses(ai)
                shots.append(draw(m, p[min(fi, len(p) - 1)], c, highlight=flag if m is mod else None))
            box = sheets.union_box(shots, 10)
            pics.append(sheets.beside(*[sheets.label(sheets.scaled(im.crop(box) if box else im, sc)
                                                     .resize((320 * sc, 240 * sc), Image.NEAREST),
                                                     f"{title}: {m.anims[ai].name} frame {fi}", 12)
                                        for im, m, title in zip(shots, models, titles)]))
        views = turntable(mod, 4, size=size, camera=cam, highlight=flag)
        pics.append(sheets.label(sheets.grid(views, 4), "mod at rest, flagged triangles in magenta", 12))
        sheets.stack(*pics).save(out / "skin.png")

    # animations
    chosen = pick_anims(models[-1], args.anims)
    rows = []
    clips = []
    t_r = time.time()
    nframes = 0
    for ai in chosen:
        c = shared_camera(models, ai, args.yaw, 10.0, size)
        per = []
        for m in models:
            if ai >= len(m.anims):
                continue
            hl = flag if m is mod else None
            per.append([draw(m, p, c, highlight=hl) for p in m.poses(ai)])
        nframes += sum(len(x) for x in per)
        last = per[-1]
        pick = np.unique(np.linspace(0, len(last) - 1, min(8, len(last))).round().astype(int))
        thumbs = sheets.thumbs([last[k] for k in pick])
        a = models[-1].anims[ai]
        rows.append(sheets.label(sheets.grid(thumbs, 8), f"{ai}: {a.name}, {a.frames} frames", 11))
        if not args.no_clips:
            n = max(len(x) for x in per)
            frames = [sheets.scaled(sheets.beside(*[x[min(k, len(x) - 1)] for x in per]), sc) for k in range(n)]
            clip = sheets.write_gif(frames, out / "clips" / f"{_safe(a.name)}.gif", a.fps)
            clips.append((a, clip))
            if args.mp4:
                sheets.write_mp4(frames, out / "clips" / f"{_safe(a.name)}.mp4", a.fps)
    page = 40
    for k in range(0, len(rows), page):
        sheet = sheets.stack(*rows[k:k + page], pad=2)
        sheet.save(out / ("anims.png" if k == 0 else f"anims-{k // page + 1}.png"))
    t_anim = time.time() - t_r

    _index(out, name, kind, models, titles, rep, clips, len(rows), page, arep)
    total = time.time() - t0
    print(f"{kind} {name.upper()}: {orig.stats.get('polygons')} polygons original"
          + (f", {mod.stats.get('polygons')} mod" if mod is not None else "")
          + f"; {len(chosen)} clips, {nframes} frames rendered")
    if current is not None:
        for e in current.errors:
            print(f"  ERROR {e}")
    if rep is not None:
        print("\n".join("  " + line for line in rep.text(mod).splitlines()))
    if arep is not None:
        print("\n".join("  " + line for line in arep.text().splitlines()[:14]))
    print(f"  {out}/index.html  (load {t_load:.1f}s, skin check {t_skin:.1f}s, animations {t_anim:.1f}s, "
          f"total {total:.1f}s)")
    return 0 if (rep is None or rep.ok) and (arep is None or arep.ok) else 1


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def _index(out: Path, name: str, kind: str, models, titles, rep, clips, nrows: int, page: int, arep=None) -> None:
    e = html.escape
    parts = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
             f"<title>{e(kind)} {e(name.upper())}</title><style>body{{background:#12141a;color:#e1e4eb;"
             f"font:14px system-ui;margin:16px}}img{{max-width:100%;image-rendering:pixelated}}"
             f"a{{color:#9cf}} .clip{{display:inline-block;margin:4px;vertical-align:top}}</style>",
             f"<h1>{e(kind)} model {e(name.upper())}</h1><p>{' | '.join(e(t) for t in titles)}</p>",
             "<h2>Stats</h2><img src='stats.png'>", "<h2>Turntable</h2><img src='turntable.png'>"]
    if rep is not None:
        parts.append(f"<h2>Skin check</h2><pre>{e(rep.text(models[-1]))}</pre>")
        if (out / "skin.png").exists():
            parts.append("<img src='skin.png'>")
    if arep is not None:
        parts.append(f"<h2>Animation template check</h2><pre>{e(arep.text())}</pre>")
        if arep.ghost:
            parts.append("<img src='animcheck.png'>")
    if nrows:
        parts.append("<h2>Animations</h2>")
        for k in range(0, nrows, page):
            parts.append(f"<img src='{'anims.png' if k == 0 else f'anims-{k // page + 1}.png'}'>")
    if clips:
        parts.append("<h2>Clips</h2>")
        for a, p in clips:
            rel = p.relative_to(out).as_posix()
            parts.append(f"<div class=clip><img src='{e(rel)}' loading=lazy><br>{e(a.name)} "
                         f"({a.frames} frames)</div>")
    (out / "index.html").write_text("\n".join(parts))


def run_try(kind: str, args) -> None:
    """`fs7 model try` / `fs7 battlemodel try`."""
    from .ingame import try_model
    if len(args.names) != 1:
        sys.exit(f"fs7 {'model' if kind == 'field' else 'battlemodel'} try: name one model")
    name = args.names[0]
    gltf = Path(args.gltf) if args.gltf else mod_gltf(kind, name)
    if gltf is None:
        print(f"no --gltf and no mod/models/{kind}/ file for {name}: trying the model as it is in the build")
    try:
        rep = try_model(kind, name, gltf, getattr(args, "image", None), getattr(args, "map", None),
                        getattr(args, "battle", None), Path(args.out) if args.out else None,
                        not args.no_compare)
    except (KeyError, FileNotFoundError, ValueError) as e:
        sys.exit(f"fs7 try: {e.args[0] if isinstance(e, KeyError) else e}")
    out = Path(args.out) if args.out else None
    where = rep.get("map") or f"battle {rep.get('battle')}"
    print(f"{kind} {rep['name']} on {where}: {rep['frames']} frames captured; "
          + (f"{rep['frames_that_differ']} differ from the original run" if rep["frames_that_differ"] is not None
             else "no comparison run"))
    if rep.get("warning"):
        print(f"WARNING: {rep['warning']}")
    print("  " + ", ".join(f"{k} {v}s" for k, v in rep["timings"].items()))
    from ..tasks import channel
    folder = out or config.OUT / channel() / "try" / f"{kind}-{rep['name']}"
    print(f"  {folder}/sheet.png, try.mp4" + (", compare.mp4" if rep["frames_that_differ"] is not None else ""))

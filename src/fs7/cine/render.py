"""`fs7 cine render` and `fs7 cine assemble` (docs/FMV.md "Cine").

Per cut, in `$FS7_WORK/movies/<NAME>/cine/<cut>/`:

    color/NNNN.png   Blender's frames (the cast over a transparent film), by movie frame
    frames/NNNN.png  the finished frames: cast over the plate, flash and bloom applied (640x448)
    plate.mp4        the plate, 320x224
    cut.mp4          the finished cut (when every frame is rendered)
    sheet.png        FF7's frame over ours, for a spread of frames: the quick check
    scene.blend      the staged scene
    cut.json         what was rendered: digest, frames, engine, timings, tracked points, and `deps`:
                     everything it used (fs7.cine.deps), which `fs7 cine status` checks

`assemble` lays the cuts over FF7's frames shot by shot (dissolves per `fade_in`/`fade_out`)
and writes each touched shot's `gen/shotNN/out.mp4` + `out.json` (what the review board
plays as the shot's generated clip), `<NAME>-cine.mp4` (320x224, the movie's exact frame
count: the `video` of mod/movies/<NAME>.toml) and `<NAME>-cine-review.mp4` (with FF7's sound).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import config
from . import plates
from .cuts import CineError, Cut, find, root

STAGE = config.ROOT / "tools" / "cine" / "stage.py"
SCALE = 2                       # rendered at twice the movie's size, like the shots' layouts
W, H = plates.W, plates.H


def cut_dir(cut: Cut) -> Path:
    return config.WORK / "movies" / cut.movie / "cine" / cut.name


def cast_dir() -> Path:
    return config.WORK / "movie-cast" / "cine"


def _png(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path))


def _up(rgb: np.ndarray) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(rgb).resize((W * SCALE, H * SCALE), Image.BICUBIC))


def _down(rgb: np.ndarray) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(rgb).resize((W, H), Image.LANCZOS))


def _bloom(img: np.ndarray, amount: float) -> np.ndarray:
    """Soft glow off the brightest parts (the seal, the light on the blade)."""
    from PIL import Image, ImageFilter
    f = img.astype(np.float32)
    bright = np.clip((f - 190.0) * (255.0 / 65.0), 0, 255).astype(np.uint8)
    glow = np.asarray(Image.fromarray(bright).filter(ImageFilter.GaussianBlur(9))).astype(np.float32)
    return np.clip(f + glow * amount, 0, 255).astype(np.uint8)


def composite(color: np.ndarray, plate: np.ndarray, flash: float = 0.0, exposure: float = 1.0,
              bloom: float = 0.0, plate_gain: float = 1.0, opacity: float = 1.0) -> np.ndarray:
    """One finished frame: Blender's RGBA over the (2x) plate (`opacity`: how solid the render
    is), then the flash."""
    a = color[..., 3:4].astype(np.float32) / 255 * min(max(opacity, 0.0), 1.0)
    rgb = np.clip(color[..., :3].astype(np.float32) * exposure, 0, 255)
    out = rgb * a + np.clip(plate.astype(np.float32) * plate_gain, 0, 255) * (1 - a)
    if flash > 0:
        out = out + (255.0 - out) * min(flash, 1.0)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return _bloom(out, bloom) if bloom > 0 else out


def label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 6 + 6 * len(text), 13], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 0))
    return np.asarray(im)


def sheet(pairs: list[tuple[int, np.ndarray, np.ndarray]], columns: int = 6) -> np.ndarray:
    """(frame, FF7 320x224, ours 320x224) -> rows of FF7 over ours."""
    columns = min(columns, len(pairs))
    rows = -(-len(pairs) // columns)
    out = np.zeros((rows * 2 * H, columns * W, 3), np.uint8)
    for i, (f, a, b) in enumerate(pairs):
        r, c = divmod(i, columns)
        out[r * 2 * H:r * 2 * H + H, c * W:(c + 1) * W] = label(a, f"FF7 f{f}")
        out[r * 2 * H + H:(r + 1) * 2 * H, c * W:(c + 1) * W] = label(b, f"cine f{f}")
    return out


def finish(cut: Cut, movie, f: int, color: np.ndarray, plate: np.ndarray, pf: dict, plate_cut: Cut | None = None) -> np.ndarray:
    """One finished frame (2x): Blender's RGBA `color` over `plate` (320x224), then FF7's
    foreground back over the cast (`"front"`, `"over"`). `pf` is the frame's stage.json entry.
    With a clean plate the foreground comes from the plate, which is FF7's frame with FF7's
    figures taken out (`plate_cut`: the cut whose plate settings apply, default `cut`)."""
    from PIL import Image
    pc = plate_cut or cut
    img = composite(color, _up(plate), pf["flash"], pf["exposure"], cut.bloom, pf.get("plate", 1.0), pf.get("opacity", 1.0))
    if movie is None:
        return img
    fr = plate.astype(np.uint8) if pc.plate.get("clean") else plates.source_frame(movie, f)
    if pc.plate.get("front") is not None:          # FF7's foreground back over the cast
        matte = np.asarray(Image.fromarray((plates.front(pc, fr, f) * 255).astype(np.uint8)).resize(
            (W * SCALE, H * SCALE), Image.BILINEAR)).astype(np.float32)[..., None] / 255
        img = np.clip(img * (1 - matte) + _up(fr) * matte + 0.5, 0, 255).astype(np.uint8)
    if pc.plate.get("over") is not None:           # a foreground picture from a function
        ov = plates.over(pc, fr, f)
        matte = np.asarray(Image.fromarray((ov[..., 3] * 255).astype(np.uint8)).resize(
            (W * SCALE, H * SCALE), Image.BILINEAR)).astype(np.float32)[..., None] / 255
        img = np.clip(img * (1 - matte) + _up(ov[..., :3].astype(np.uint8)) * matte + 0.5, 0, 255).astype(np.uint8)
    return img


def job_for(cut: Cut, out: Path, **kw) -> dict:
    """What stage.py is told: the cut, its frames, where the cast is, where to write; `roots` and
    `skip` say which files it reports having read (fs7.cine.deps)."""
    from . import clean
    poses = cut.path.parent / "poses.py"
    job = {"script": str(cut.path), "path": [str(cut.path.parent), str(root())], "frames": [cut.first, cut.last],
           "size": [W * SCALE, H * SCALE], "step": 1, "only": None, "engine": cut.engine,
           "samples": cut.samples, "cast": str(cast_dir()), "out": str(out),
           "poses_file": str(poses) if poses.exists() else None,
           "roots": [str(config.ROOT), str(config.WORK)], "recipes": str(config.MOD / "movies" / "cast"),
           "skip": [str(out), str(cut_dir(cut)), str(cast_dir()), str(config.WORK / "disc"), str(clean.cache_dir(cut)),
                    str(config.MOD / "movies" / "cast")]}
    job.update(kw)
    return job


def run_stage(exe: Path, job: dict, d: Path, what: str) -> dict:
    (d / "job.json").write_text(json.dumps(job))
    r = subprocess.run([str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(STAGE), "--",
                        str(d / "job.json")], capture_output=True, text=True)
    (d / "blender.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
        raise CineError(f"{what}: Blender failed (log: {d / 'blender.log'}):\n" + "\n".join(lines[-25:]))
    return json.loads((d / "stage.json").read_text())


def render(cut: Cut, movie, exe: Path, step: int = 1, only: list[int] | None = None, engine: str | None = None,
           samples: int | None = None, log=print, patch: bool = False) -> dict:
    """Render a cut (every `step`th frame, or `only` these frames) and finish its frames.
    `patch`: `only` are the frames whose inputs changed (`fs7 cine rebuild --frames`) and the rest
    are current, so the record is renewed as for a full render."""
    from PIL import Image
    from .. import movie as mv
    from . import clean, deps
    t0 = time.time()
    d = cut_dir(cut)
    full = step == 1 and not only
    (d / "frames").mkdir(parents=True, exist_ok=True)
    if full:                                    # a full render replaces everything
        for sub in ("color", "frames"):
            shutil.rmtree(d / sub, ignore_errors=True)
            (d / sub).mkdir()
    reads = deps.Reads([d, cast_dir(), config.WORK / "disc", clean.cache_dir(cut), config.MOD / "movies" / "cast"])
    with reads:
        plate = plates.frames(cut, movie)
    mv.write_mp4(d / "plate.mp4", plate, W, H, crf=14)
    t_plate = time.time() - t0
    job = job_for(cut, d, step=step, only=only, engine=engine or cut.engine, samples=samples or cut.samples,
                  blend=str(d / "scene.blend"))
    t = time.time()
    stage = run_stage(exe, job, d, cut.name)
    t_blender = time.time() - t
    done = stage["frames"]
    pairs = []
    with reads:                                 # FF7's foreground back over the cast may read files too
        for f in done:
            img = finish(cut, movie, f, _png(d / "color" / f"{f:04d}.png"), plate[f - cut.first], stage["per_frame"][str(f)])
            Image.fromarray(img).save(d / "frames" / f"{f:04d}.png")
            pairs.append((f, img))
    pick = pairs if len(pairs) <= 12 else [pairs[round(i * (len(pairs) - 1) / 11)] for i in range(12)]
    ff7 = (lambda f: plates.source_frame(movie, f)) if movie is not None else (lambda f: np.zeros((H, W, 3), np.uint8))
    Image.fromarray(sheet([(f, ff7(f), _down(img)) for f, img in pick])).save(d / "sheet.png")
    have = sorted(int(p.stem) for p in (d / "frames").glob("[0-9]*.png"))
    complete = have == list(range(cut.first, cut.last + 1))
    if complete:
        mv.write_mp4(d / "cut.mp4", (_png(d / "frames" / f"{f:04d}.png") for f in have), W * SCALE, H * SCALE, crf=12)
    renew = full or (patch and complete)
    meta = {"movie": cut.movie, "cut": cut.name, "shot": cut.shot, "frames": [cut.first, cut.last],
            "digest": cut.digest() if renew else None, "complete": complete, "rendered_frames": len(done),
            "engine": stage["engine"], "blender": stage["blender"], "actors": stage["actors"], "props": stage["props"],
            "notes": stage.get("notes", {}),
            "timings": {"plate": round(t_plate, 1), "blender": round(t_blender, 1), **stage["timings"],
                        "total": round(time.time() - t0, 1)},
            "rendered": time.strftime("%Y-%m-%d %H:%M:%S")}
    if renew:
        meta["deps"] = deps.record(cut, stage.get("inputs") or {}, stage.get("blender"), "render",
                                   extra_files=sorted(reads.paths))
        if patch:
            meta["patched"] = done
    elif (d / "cut.json").exists():             # a partial render keeps the full render's record
        old = json.loads((d / "cut.json").read_text())
        meta["digest"] = None if old.get("digest") != cut.digest() else old.get("digest")
        for k in ("deps", "rendered"):
            if k in old:
                meta[k] = old[k]
        meta["preview"] = {"frames": len(done), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (d / "cut.json").write_text(json.dumps(meta, indent=1) + "\n")
    mv.clean_appledouble(d)
    return meta


def adopt(cut: Cut, exe: Path, commit: str | None = None, stale: str | None = None) -> dict:
    """Record what an existing render used without rendering again (`fs7 cine adopt`): Blender
    stages the cut and reports its inputs (no bake, no render); the cut's record gets `deps`.
    For renders from before dependency records, whose cut still matches its digest; or, with
    `commit` (`--git`), the git commit whose files gave the render's digest: the repo files are
    recorded as they were then, so status names what changed since."""
    from . import deps
    d = cut_dir(cut)
    meta = json.loads((d / "cut.json").read_text())
    tmp = d.parent / f"_adopt_{cut.name}"           # beside the cut (stage.py finds the movie's camera from it)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        stage = run_stage(exe, job_for(cut, tmp, dry=True), tmp, cut.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec = deps.record(cut, stage.get("inputs") or {}, meta.get("blender") or stage.get("blender"), "adopt")
    if commit:
        rec["files"] = deps.files_at(rec, commit)
        rec["how"], rec["commit"] = "adopt-git", commit
    if stale:                                       # what the cut uses now, for `uses`; the render stays stale
        rec["how"], rec["stale"] = "adopt-stale", stale
    meta["deps"] = rec
    (d / "cut.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def state(cut: Cut, checker=None) -> str:
    """One line on whether the cut's render is current (fs7.cine.deps), for `ls` and the studio."""
    from . import deps
    return (checker or deps.Checker(fingerprint=False)).check(cut).line()


# ---- the movie -----------------------------------------------------------------------------------

def assemble(name: str, movie, shots: list[dict], log=print) -> dict:
    """Cuts over FF7's frames -> each touched shot's out.mp4 and the whole movie."""
    from PIL import Image
    from .. import movie as mv
    cut_list = find(name)
    if not cut_list:
        raise CineError(f"no cuts for {name} in {root() / name}")
    base = config.WORK / "movies" / name
    total = len(movie.frames)
    native_size = (getattr(movie, "width", W), getattr(movie, "height", H))
    cover: dict[int, list[tuple[Cut, float]]] = {}
    missing = []
    from_mp4: dict[str, list] = {}               # cuts whose frames were pruned: read back from cut.mp4
    for c in cut_list:
        d = cut_dir(c)
        if not all((d / "frames" / f"{f:04d}.png").exists() for f in range(c.first, c.last + 1)):
            try:
                ok = json.loads((d / "cut.json").read_text()).get("complete") and (d / "cut.mp4").exists()
            except (OSError, ValueError):
                ok = False
            if not ok:
                missing.append(c.name)
                continue
            from_mp4[c.name] = list(mv.read_video(d / "cut.mp4", W * SCALE, H * SCALE, c.frames))
        for f in range(c.first, c.last + 1):
            a = 1.0
            if c.fade_in and f - c.first < c.fade_in:
                a = min(a, (f - c.first + 1) / (c.fade_in + 1))
            if c.fade_out and c.last - f < c.fade_out:
                a = min(a, (c.last - f + 1) / (c.fade_out + 1))
            cover.setdefault(f, []).append((c, a))

    def frame(f: int) -> np.ndarray:
        """Movie frame f at 2x: FF7's, with every cut that covers it laid on in order."""
        out = _up(plates.source_frame(movie, f)).astype(np.float32)
        for c, a in cover.get(f, []):
            if c.name in from_mp4:
                img = from_mp4[c.name][f - c.first].astype(np.float32)
            else:
                img = _png(cut_dir(c) / "frames" / f"{f:04d}.png")[..., :3].astype(np.float32)
            out = out * (1 - a) + img * a
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    renders = {}
    for c in cut_list:
        if c.name not in missing:
            try:
                renders[c.name] = json.loads((cut_dir(c) / "cut.json").read_text()).get("rendered")
            except (OSError, ValueError):
                renders[c.name] = None
    report = {"movie": name, "cuts": [c.name for c in cut_list if c.name not in missing], "missing": missing,
              "shots": {}, "frames": total, "cine_frames": len(cover), "renders": renders,
              "assembled": time.strftime("%Y-%m-%d %H:%M:%S"), "from_mp4": sorted(from_mp4)}
    small = []
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for s in shots:
        rng = range(s["first"], s["last"] + 1)
        pics = [frame(f) for f in rng]
        native = [plates.from_canvas(p, *native_size) for p in pics]
        small += native
        touched = [f for f in rng if f in cover]
        d = base / "gen" / f"shot{s['shot']:02d}"
        if not touched:
            report["shots"][s["shot"]] = "FF7"
            continue
        d.mkdir(parents=True, exist_ok=True)
        if native_size == (W, H):
            mv.write_mp4(d / "out.mp4", pics, W * SCALE, H * SCALE, crf=12)
        else:
            # The generic movie assembler reads this file as native pixels.
            mv.write_mp4(d / "out.mp4", native, *native_size, crf=12)
        mv.write_mp4(d / "out-cine.mp4", pics, W * SCALE, H * SCALE, crf=12)
        ff7 = [_up(plates.source_frame(movie, f)) for f in rng]
        mv.write_mp4(d / "compare-cine.mp4",
                     (np.concatenate([label(a, f"FF7 f{f}"), label(b, "cine")], axis=1) for f, a, b in zip(rng, ff7, pics)),
                     W * SCALE * 2, H * SCALE, crf=16)
        names = [c.name for c in cut_list if c.shot == s["shot"] and c.name not in missing]
        secs = []
        for c in cut_list:
            p = cut_dir(c) / "cut.json"
            if c.shot == s["shot"] and p.exists():
                secs.append(json.loads(p.read_text())["timings"]["total"])
        meta = {"model": "Blender cine render: the rigged movie cast over FF7's clean plate",
                "mode": "", "cuts": names, "frames": len(pics), "cine_frames": len(touched),
                "ff7_frames": len(pics) - len(touched), "seconds": secs, "generated": stamp,
                "pipeline": "cine (docs/FMV.md)"}
        for out in ("out.json", "out-cine.json"):
            (d / out).write_text(json.dumps(meta, indent=1) + "\n")
        Image.fromarray(pics[0]).save(d / "cine-first.png")
        report["shots"][s["shot"]] = f"{len(touched)}/{len(pics)} frames from {', '.join(names)}"
        mv.clean_appledouble(d)
    if len(small) != total:
        raise CineError(f"{name}: the shots cover {len(small)} frames, the movie has {total}")
    out = base / f"{name}-cine.mp4"
    mv.write_mp4(out, small, *native_size, crf=10)
    wav = base / "audio.wav"
    if wav.exists():
        mv.write_mp4(base / f"{name}-cine-review.mp4", (_up(plates.to_canvas(p)) for p in small), W * SCALE, H * SCALE, wav=wav, crf=14)
    report["video"] = str(out)
    report["encoded_size"] = list(native_size)
    report["working_canvas"] = [W, H]
    (base / "cine" / "assemble.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def assembly_state(name: str, cut_list: list[Cut] | None = None) -> tuple[bool, str]:
    """(current, why not): whether NAME-cine.mp4 has every cut's latest full render in it."""
    cut_list = find(name) if cut_list is None else cut_list
    p = config.WORK / "movies" / name / "cine" / "assemble.json"
    try:
        rep = json.loads(p.read_text())
    except (OSError, ValueError):
        return False, "not assembled"
    have = rep.get("renders")
    changed = []
    for c in cut_list:
        try:
            m = json.loads((cut_dir(c) / "cut.json").read_text())
        except (OSError, ValueError):
            continue
        if not m.get("complete"):
            continue
        if have is None:                        # assembled before renders were recorded: by the clock
            t = m.get("rendered", "")
            if t and t > time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)):
                changed.append(c.name)
        elif have.get(c.name) != m.get("rendered"):
            changed.append(c.name)
    if changed:
        return False, "re-rendered since the movie was assembled: " + ", ".join(changed)
    return True, ""


# ---- pose sheets ---------------------------------------------------------------------------------

POSE_SCRIPT = '''CUT = {{"shot": 0, "frames": [0, {last}]}}
NAMES = {names!r}


def build(c):
    a = c.actor({cast!r}, height={height})
    for i, n in enumerate(NAMES):
        f, side = divmod(i, 1)[0] * 2, 0
        for k, yaw in enumerate((20, 100)):
            a.place(f + k, pos=(0, 0, 0), yaw=yaw, ease="hold")
            a.pose(f + k, n, ease="hold")
    for f in range({last} + 1):
        c.camera.key(f, pos=(0, -{dist}, {height} * 0.6), target=(0, 0, {height} * 0.46), zoom=300, ease="hold")
    c.ground()
    c.sun(az=20, el=50, strength=3.0)
    c.sun(az=200, el=30, strength=1.0, color=(0.7, 0.85, 1.0))
    c.ambient(0.45, (0.8, 0.85, 1.0))
'''


def pose_names(poses: Path) -> list[str]:
    """The names in a movie's pose library (`POSES` of its poses.py). The library may build on a
    module its cuts share (`from gang import POSES`): as in Blender, the movie's folder and
    mod/movies/cine/ are importable while it is read."""
    import sys
    ns: dict = {}
    added = [p for p in (str(poses.parent), str(poses.parent.parent)) if p not in sys.path]
    sys.path[:0] = added
    try:
        exec(compile(poses.read_text(), str(poses), "exec"), ns)
    finally:
        for p in added:
            sys.path.remove(p)
    return list(ns["POSES"])


def pose_sheet(movie: str, cast: str, names: list[str], exe: Path, height: float | None = None) -> Path:
    """Every named pose of a movie's library on one cast model, front three-quarter and side:
    `$FS7_WORK/movies/<NAME>/cine/_poses/<cast>.png`."""
    from PIL import Image
    folder = root() / movie
    poses = folder / "poses.py"
    if not names:
        names = pose_names(poses)
    d = config.WORK / "movies" / movie / "cine" / "_poses"
    (d / "color").mkdir(parents=True, exist_ok=True)
    last = len(names) * 2 - 1
    script = d / f"{cast}_poses.py"
    from .deps import canon_of
    height = height or float(canon_of(cast).get("height") or 1.7)      # the cast member's canonical height
    script.write_text(POSE_SCRIPT.format(last=last, names=names, cast=cast, height=height, dist=round(height * 1.35, 2)))
    job = {"script": str(script), "path": [str(folder), str(root())], "frames": [0, last], "size": [360, 448],
           "step": 1, "only": None, "engine": "eevee", "samples": 16, "cast": str(cast_dir()), "out": str(d),
           "poses_file": str(poses), "recipes": str(config.MOD / "movies" / "cast")}
    (d / "job.json").write_text(json.dumps(job))
    r = subprocess.run([str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(STAGE), "--",
                        str(d / "job.json")], capture_output=True, text=True)
    if r.returncode:
        raise CineError("pose sheet: Blender failed:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-25:]))
    cols = min(len(names), 5)
    rows = -(-len(names) // cols)
    sheet_img = np.full((rows * 448, cols * 720, 3), 70, np.uint8)
    for i, n in enumerate(names):
        pair = []
        for k in range(2):
            c = _png(d / "color" / f"{i * 2 + k:04d}.png").astype(np.float32)
            a = c[..., 3:4] / 255
            pair.append((c[..., :3] * a + 70 * (1 - a)).astype(np.uint8))
        r_, c_ = divmod(i, cols)
        sheet_img[r_ * 448:(r_ + 1) * 448, c_ * 720:(c_ + 1) * 720] = label(np.concatenate(pair, axis=1), n)
    out = d / f"{cast}.png"
    Image.fromarray(sheet_img).save(out)
    shutil.rmtree(d / "color", ignore_errors=True)
    return out


def cast_sheet(prefix: Path, heads: list[str], name: str) -> Path:
    """rig.py's check pictures on one sheet, `<prefix>.png`: the T-pose, the skeleton inside it,
    a stress pose from two sides, and every head's face (what the studio's Movies tab shows)."""
    from PIL import Image
    body = [(f"{name}: T-pose", "t"), ("skeleton", "skeleton"), ("stress pose", "pose"), ("stress pose, side", "pose-side")]
    row1 = [label(_png(Path(f"{prefix}-{k}.png"))[..., :3], text) for text, k in body if Path(f"{prefix}-{k}.png").exists()]
    faces = []
    for h in heads:
        for k, text in ((f"head-{h}", f"head: {h}"), (f"head-{h}-34", f"{h}, three-quarter")):
            if Path(f"{prefix}-{k}.png").exists():
                faces.append(label(_png(Path(f"{prefix}-{k}.png"))[..., :3], text))
    rows = [np.concatenate(row1, axis=1)] if row1 else []
    if faces:
        rows.append(np.concatenate(faces, axis=1))
    w = max(r.shape[1] for r in rows)
    sheet_img = np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=70) for r in rows])
    out = Path(f"{prefix}.png")
    Image.fromarray(sheet_img).save(out)
    for p in prefix.parent.glob(f"{prefix.name}-*.png"):
        p.unlink()
    return out


# ---- the cast as every movie shows it ------------------------------------------------------------

TURN_SCRIPT = '''CUT = {{"shot": 0, "frames": [0, {last}]}}
HEADS = {heads!r}
TURNS = {turns}
DOWN = {{"upper_arm": [("y", 76), ("x", 6)], "forearm": [("x", -10)], "fingers": [("y", 12)]}}


def build(c):
    a = c.actor({cast!r}, head=HEADS[0] if HEADS else None)
    h = a.height
    for i in range(TURNS):
        a.place(i, pos=(0, 0, 0), yaw=360.0 * i / TURNS, ease="hold")
        a.pose(i, DOWN, ease="hold")
        c.camera.key(i, pos=(0, -h * 1.05, h * 0.52), target=(0, 0, h * 0.5), zoom=300, ease="hold")
    for j, name in enumerate(HEADS):
        f = TURNS + j
        a.place(f, pos=(0, 0, 0), yaw=18, ease="hold")
        a.pose(f, DOWN, ease="hold")
        a.head(f, name)
        p = a.where(f, "head", 0.45)
        c.camera.key(f, pos=(p[0], p[1] - 0.6, p[2] + 0.01), target=tuple(p), zoom=300, ease="hold")
    c.sun(az=25, el=45, strength=3.0)
    c.sun(az=200, el=30, strength=1.0, color=(0.75, 0.85, 1.0))
    c.ambient(0.5, (0.85, 0.88, 1.0))
'''


def cast_turntable(cast: str, exe: Path, turns: int = 6) -> Path:
    """The cast member as every movie shows it (canonical height and look, through stage.py): a turn
    round the whole body and each head close: `$FS7_WORK/movie-cast/cine/<cast>-turn.png` (the
    studio's Cast view)."""
    from PIL import Image
    recipe = json.loads((config.MOD / "movies" / "cast" / f"{cast}.cine.json").read_text())
    heads = sorted(recipe.get("heads", {}))
    d = config.WORK / "movie-cast" / "cine" / "_turn" / cast
    (d / "color").mkdir(parents=True, exist_ok=True)
    last = turns + len(heads) - 1
    script = d / f"{cast}_turn.py"
    script.write_text(TURN_SCRIPT.format(last=last, heads=heads, turns=turns, cast=cast))
    job = {"script": str(script), "path": [str(root())], "frames": [0, last], "size": [300, 448], "step": 1,
           "only": None, "engine": "eevee", "samples": 16, "cast": str(cast_dir()), "out": str(d),
           "poses_file": None, "recipes": str(config.MOD / "movies" / "cast")}
    run_stage(exe, job, d, f"{cast} turntable")
    bg = np.array([70, 72, 78], np.float32)
    tiles = []
    for f in range(last + 1):
        c = _png(d / "color" / f"{f:04d}.png").astype(np.float32)
        a = c[..., 3:4] / 255
        img = (c[..., :3] * a + bg * (1 - a)).astype(np.uint8)
        tiles.append(label(img, f"{360 * f // turns} deg" if f < turns else f"head {heads[f - turns]}"))
    rows = [np.concatenate(tiles[:turns], axis=1)]
    if heads:
        hrow = np.concatenate(tiles[turns:], axis=1)
        rows.append(np.pad(hrow, ((0, 0), (0, max(0, rows[0].shape[1] - hrow.shape[1])), (0, 0)), constant_values=70))
    w = max(r.shape[1] for r in rows)
    sheet_img = np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=70) for r in rows])
    out = cast_dir() / f"{cast}-turn.png"
    Image.fromarray(sheet_img).save(out)
    shutil.rmtree(d, ignore_errors=True)
    return out

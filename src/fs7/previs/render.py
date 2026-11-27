"""`fs7 previs render`: a spec -> a Blender job -> layout, depth, pose and
mask clips at the shot's exact frame count (docs/FMV.md "Previs").

Outputs go next to the shot's other files, `$FS7_WORK/movies/<NAME>/gen/shotNN/previs/`:

    layout.mp4    the stand-ins over FF7's plate, layout size (2× the movie), 15 fps
    depth.mp4     the stand-ins' depth, near = white (the plate has none: black)
    pose.mp4      OpenPose (COCO-18) skeletons on black, for pose control adapters
    mask.mp4      where the stand-ins are (white)
    compare.mp4   FF7's shot | the previs, side by side
    check.mp4     guides (walkmesh outlines) over the plate, when the spec has any
    pose.json     the keypoints in pixels, per frame and actor
    scene.blend   the staged Blender scene (plate in the camera background)
    previs.json   what was rendered: spec, frames, Blender, timings, depth range

`promote` makes the previs the shot's layout for the video model (FF7's own
layout is kept as layout-ff7.mp4, first-ff7.png, last-ff7.png).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config
from . import camera as cam
from . import pose
from .spec import FPS, Spec, anim_frame, clip_at, interpolate, shot_frames

SCRIPT = config.ROOT / "tools" / "blender" / "previs_scene.py"
BLENDER_PATHS = (Path("~/Applications/Blender.app/Contents/MacOS/Blender").expanduser(),
                 Path("/Applications/Blender.app/Contents/MacOS/Blender"))
IMPORT_FPS = 30          # the Blender scene's frame rate while glTF actions are imported and sampled


class PrevisError(RuntimeError):
    pass


# ---- Blender -----------------------------------------------------------------

def find_blender() -> Path | None:
    """$FS7_BLENDER, else `blender` on PATH, else ~/Applications or /Applications/Blender.app."""
    env = os.environ.get("FS7_BLENDER")
    if env:
        p = Path(env).expanduser()
        if p.is_dir():
            p = p / "Contents" / "MacOS" / "Blender"
        return p if p.exists() else None
    which = shutil.which("blender")
    if which:
        return Path(which)
    for p in BLENDER_PATHS:
        if p.exists():
            return p
    return None


def blender_version(exe: Path) -> str:
    r = subprocess.run([str(exe), "-b", "--factory-startup", "--version"], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("Blender "):
            return line.strip()
    return "Blender (unknown version)"


# ---- models ------------------------------------------------------------------

@dataclass(frozen=True)
class Anim:
    name: str
    frames: int
    fps: float


def gltf_info(path: Path) -> tuple[list[Anim], int, str]:
    """A glTF's animations (name, frame count, frame rate from its key times),
    its skin's joint count and its generator (fs7's exports say "fs7 …")."""
    from ..fieldmodel.gltf import Gltf
    g = Gltf(path)
    out = []
    for i, a in enumerate(g.doc.get("animations", [])):
        times = g.accessor(a["samplers"][0]["input"]).reshape(-1) if a.get("samplers") else np.zeros(1)
        step = float(times[1] - times[0]) if len(times) > 1 else 1 / 30
        out.append(Anim(a.get("name", f"anim{i}"), len(times), round(1.0 / step, 3) if step > 0 else 30.0))
    skins = g.doc.get("skins", [])
    return out, len(skins[0]["joints"]) if skins else 0, g.doc.get("asset", {}).get("generator", "")


def pick_anim(anims: list[Anim], anim: int | str, who: str) -> Anim:
    if isinstance(anim, int):
        if not 0 <= anim < len(anims):
            raise PrevisError(f"{who}: animation {anim} out of range (0-{len(anims) - 1})")
        return anims[anim]
    for a in anims:
        if a.name == anim:
            return a
    raise PrevisError(f"{who}: no animation {anim!r} (have {', '.join(a.name for a in anims)})")


def _glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise PrevisError(f"{path}: only .glb files can lend or take animations")
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    m = struct.unpack_from("<I", raw, 20 + n)[0]
    return doc, raw[28 + n:28 + n + m]


def with_anims(mesh: Path, source: Path, cache: Path) -> Path:
    """`mesh`'s model (meshes, skin) with `source`'s animations instead of its own: the two
    share FF7's skeleton (the same joint count); channels move to the joint in the same skin
    slot (or the node of the same name). Cached by both files' content."""
    key = hashlib.sha1(mesh.read_bytes() + source.read_bytes()).hexdigest()[:16]
    out = cache / "merged" / f"{mesh.stem}+{source.stem}-{key}.glb"
    if out.exists():
        return out
    dst, dbin = _glb(mesh)
    src, sbin = _glb(source)
    dj, sj = dst["skins"][0]["joints"], src["skins"][0]["joints"]
    if len(dj) != len(sj):
        raise PrevisError(f"{mesh.name} ({len(dj)} joints) can't take {source.name}'s animations ({len(sj)} joints)")
    by_name = {n.get("name"): i for i, n in enumerate(dst["nodes"])}
    node = {s_: d for s_, d in zip(sj, dj)}
    for i, n in enumerate(src["nodes"]):
        if i not in node and n.get("name") in by_name:
            node[i] = by_name[n["name"]]
    pad = (-len(dbin)) % 4
    base = len(dbin) + pad
    dbin = dbin + b"\0" * pad + sbin
    views, accs = {}, {}
    def view(i):
        if i not in views:
            v = dict(src["bufferViews"][i], buffer=0)
            v["byteOffset"] = v.get("byteOffset", 0) + base
            dst["bufferViews"].append(v)
            views[i] = len(dst["bufferViews"]) - 1
        return views[i]
    def acc(i):
        if i not in accs:
            a = dict(src["accessors"][i])
            a["bufferView"] = view(a["bufferView"])
            dst["accessors"].append(a)
            accs[i] = len(dst["accessors"]) - 1
        return accs[i]
    anims = []
    for a in src.get("animations", []):
        samplers = [dict(sm, input=acc(sm["input"]), output=acc(sm["output"])) for sm in a["samplers"]]
        chans = [dict(c, target=dict(c["target"], node=node[c["target"]["node"]]))
                 for c in a["channels"] if c["target"]["node"] in node]
        anims.append(dict(a, samplers=samplers, channels=chans))
    dst["animations"] = anims
    dst["buffers"] = [{"byteLength": len(dbin)}]
    js = json.dumps(dst, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    dbin += b"\0" * ((-len(dbin)) % 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + 8 + len(dbin)) +
                    struct.pack("<I", len(js)) + b"JSON" + js + struct.pack("<I", len(dbin)) + b"BIN\0" + dbin)
    return out


def model_file(model: str, disc: int, cache: Path, base: Path) -> Path:
    """field:NAME / battle:NAME (exported from the base disc into `cache`
    once), or a .glb/.gltf path relative to the spec's folder or the repo."""
    kind, _, name = model.partition(":")
    if kind in ("field", "battle") and name:
        name, _, d = name.partition("@")
        disc = int(d) if d else disc
        name = name.upper()
        out = cache / f"disc{disc}" / kind
        path = out / (f"{name}.glb" if kind == "field" else f"{name}/{name}.glb")
        if path.exists():
            return path
        from ..disc import Disc
        image = config.base_bin(disc)
        if not config.readable(image):
            raise PrevisError(f"{model}: base disc {disc} not readable (make discs, or the NAS is not responding)")
        d_ = Disc.open(image)
        try:
            if kind == "field":
                from ..fieldmodel import Library, export
                export(Library(d_), name, out, "glb")
            else:
                from .. import battlemodel
                battlemodel.export(battlemodel.load(d_, name), out / name, weapon=None, glb=True)
        finally:
            d_.close()
        if not path.exists():
            raise PrevisError(f"{model}: export did not write {path}")
        return path
    for root in (base, config.ROOT):
        p = (root / model).expanduser()
        if p.exists():
            return p.resolve()
    raise PrevisError(f"model {model!r}: not field:NAME, battle:NAME or an existing .glb/.gltf")


def walkmesh(disc, name: str) -> np.ndarray:
    """A field's walkmesh triangles, (n, 3, 3) in field units (x, y, z up)."""
    from ..field import FieldDat
    f = FieldDat.from_file(disc.read(f"FIELD/{name}.DAT"))
    w = f.sections[1]
    n = struct.unpack_from("<I", w, 0)[0]
    pts = np.array([struct.unpack_from("<3h", w, 4 + 8 * i) for i in range(3 * n)], float)
    return pts.reshape(n, 3, 3)


# ---- the job -----------------------------------------------------------------

def plan(spec: Spec, actors: dict[str, dict], cameras: list[dict], size: tuple[int, int],
         guides: dict[str, np.ndarray] | None = None) -> dict:
    """Everything Blender needs, per shot frame. `actors`: name -> {"gltf",
    "anims" (list of Anim), "bones"}; `cameras`: fs7.previs.camera.frames;
    `guides`: walkmesh name -> triangles in field units."""
    frames = list(shot_frames(spec))
    if len(cameras) != len(frames):
        raise PrevisError(f"{len(cameras)} camera frames for a {len(frames)}-frame shot")
    job = {"version": 1, "fps": FPS, "import_fps": IMPORT_FPS, "frames": len(frames),
           "movie_frames": [spec.first, spec.last], "size": list(size), "engine": spec.engine,
           "samples": spec.samples, "camera": [{"matrix": c["matrix"], "zoom": c["zoom"]} for c in cameras],
           "light": {"sun": list(spec.light.sun), "strength": spec.light.strength, "ambient": spec.light.ambient,
                     "color": list(spec.light.color), "ambient_color": list(spec.light.ambient_color)},
           "actors": [], "props": [], "guides": []}
    for a in spec.actors:
        info = actors[a.name]
        times = []
        for f in frames:
            clip = clip_at(a.clips, f)
            an = pick_anim(info["anims"], clip.anim, f"{spec.path} actor {a.name}")
            times.append([an.name, round(anim_frame(clip, f, an.frames, an.fps) / an.fps, 6)])
        transform = []
        for f in frames:
            v = interpolate(a.keys, f, a.ease)
            transform.append([*spec.metres(v[:3]), v[3]])
        _, table = pose.table_for(a.skeleton, info.get("bones", 0))
        job["actors"].append({
            "name": a.name, "cast": a.cast, "gltf": str(info["gltf"]), "anim_times": times,
            "transform": transform, "scale": [v * spec.model_scale for v in a.scale],
            "ik": [{"bone": ik.bone, "chain": ik.chain,
                    "positions": [list(spec.metres(interpolate(ik.keys, f, ik.ease))) for f in frames]}
                   for ik in a.ik],
            "keypoints": pose.keypoint_spec(table) if table else None,
            "ps1_textures": bool(info.get("ps1")), "cg": a.cg})
    for p in spec.props:
        job["props"].append({
            "name": p.name, "shape": p.shape, "size": list(p.size), "color": list(p.color),
            "attach": list(p.attach) if p.attach else None, "offset": list(p.offset),
            "positions": [list(spec.metres(interpolate(p.keys, f, p.ease))) for f in frames] if p.keys else None,
            "aim": [list(spec.metres(interpolate(p.aim, f, p.ease))) for f in frames] if p.aim else None})
    for g in spec.guides:
        tris = (guides or {}).get(g.walkmesh)
        if tris is None:
            raise PrevisError(f"{spec.path}: no walkmesh for guide {g.walkmesh}")
        k = 1.0 / spec.field_scale
        job["guides"].append({"name": f"walkmesh {g.walkmesh}", "color": list(g.color),
                              "triangles": (tris * k).round(5).tolist(), "thickness": 0.01})
    return job


# ---- plates ------------------------------------------------------------------

def _blur(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return sum(p[y:y + a.shape[0], x:x + a.shape[1]] for y in range(3) for x in range(3)) / 9.0


def inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill `mask` (True = paint over) from the pixels around it: a push-pull
    pyramid of mask-weighted means, smoothed on the way up. A soft smudge,
    which is all a layout plate needs."""
    if not mask.any():
        return img
    src = img.astype(np.float32)
    known = (~mask).astype(np.float32)
    levels = []
    c, w = src * known[..., None], known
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
        up = _blur(up)
        a = np.clip(w_l, 0, 1)[..., None]
        est = a * (c_l / np.maximum(w_l, 1e-6)[..., None]) + (1 - a) * up
    out = np.where(mask[..., None], est, src)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def erase_mask(spec: Spec, frame: int, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for e in spec.plate.erase:
        if e.frames[0] <= frame <= e.frames[1]:
            x0, y0, x1, y1 = e.box
            m[max(0, y0):min(shape[0], y1 + 1), max(0, x0):min(shape[1], x1 + 1)] = True
    return m


def plate_frames(spec: Spec, movie, size: tuple[int, int]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(plate, FF7's own frames), both at `size`. The plate is FF7's shot with
    the erase boxes filled in, a still or video file, or flat grey."""
    from PIL import Image
    from .. import movie as mv

    def big(rgb):
        return np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS))

    native = [movie.decode(movie.frames[f]) for f in shot_frames(spec)] if movie is not None else []
    ff7 = [big(f) for f in native]
    src = spec.plate.source
    if src == "ff7":
        if movie is None:
            raise PrevisError("plate = ff7 needs the movie (base disc not readable?)")
        plate = [big(inpaint(f, erase_mask(spec, n, f.shape[:2]))) if spec.plate.erase else b
                 for n, f, b in zip(shot_frames(spec), native, ff7)]
    elif src == "none":
        plate = [np.full((size[1], size[0], 3), 48, np.uint8)] * spec.frames
    else:
        path = Path(src) if Path(src).is_absolute() else spec.path.parent / src
        if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            plate = [np.asarray(Image.open(path).convert("RGB").resize(size, Image.LANCZOS))] * spec.frames
        else:
            plate = list(mv.read_video(path, size[0], size[1], spec.frames))
    return plate, ff7


# ---- post-processing ---------------------------------------------------------

def _read_png(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path))


def over(rgba: np.ndarray, plate: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + plate * (1 - a) + 0.5).astype(np.uint8)


def depth_rgb(raw: np.ndarray) -> np.ndarray:
    d = raw.astype(np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    d = d / (65535.0 if raw.dtype == np.uint16 or d.max() > 255 else 255.0)
    g = (np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 6 * len(text), 14], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 0))
    return np.asarray(im)


def count_frames(path: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_frames", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split(",")[0])
    except ValueError:
        return -1


def spec_digest(spec: Spec) -> str:
    return hashlib.sha256(spec.path.read_bytes()).hexdigest()[:16]


# ---- the whole render --------------------------------------------------------

def shot_dir(movie: str, shot: int) -> Path:
    return config.WORK / "movies" / movie / "gen" / f"shot{shot:02d}"


def render(spec: Spec, movie, blocks: list | None, disc_for_models: int, exe: Path, outdir: Path,
           scale: int = 2, keep_frames: bool = False, log=print) -> dict:
    """Render `spec` into `outdir` (normally shot_dir(...)/"previs")."""
    from ..disc import Disc
    from .. import movie as mv
    t0 = time.time()
    w, h = (movie.width, movie.height) if movie is not None else (cam.WIDTH, cam.HEIGHT)
    size = (w * scale, h * scale)
    outdir.mkdir(parents=True, exist_ok=True)
    cache = config.WORK / "cache" / "previs" / "models"
    actors = {}
    for a in spec.actors:
        path = model_file(a.model, disc_for_models, cache, spec.path.parent)
        if a.anims:
            path = with_anims(path, model_file(a.anims, disc_for_models, cache, spec.path.parent), cache)
        anims, bones, generator = gltf_info(path)
        if not anims:
            raise PrevisError(f"{spec.path} actor {a.name}: {path.name} has no animations")
        actors[a.name] = {"gltf": path, "anims": anims, "bones": bones, "ps1": generator.startswith("fs7 ")}
    cameras = cam.frames(spec.camera, shot_frames(spec), spec.field_scale, blocks)
    guides = {}
    if spec.guides:
        d = Disc.open(config.base_bin(disc_for_models))
        try:
            guides = {g.walkmesh: walkmesh(d, g.walkmesh) for g in spec.guides}
        finally:
            d.close()
    job = plan(spec, actors, cameras, size, guides)
    t_plan = time.time() - t0

    t = time.time()
    plate, ff7 = plate_frames(spec, movie, size)
    t_plate = time.time() - t
    raw = outdir / "render"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir()
    mv.write_mp4(raw / "plate.mp4", plate, *size, crf=18)
    job.update(out=str(raw), blend=str(outdir / "scene.blend"), plate_video=str(raw / "plate.mp4"),
               passes=["color", "depth", "pose"] + (["guides"] if spec.guides else []))
    (raw / "job.json").write_text(json.dumps(job))

    t = time.time()
    cmd = [str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPT), "--",
           str(raw / "job.json")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    (raw / "blender.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        tail = "\n".join((r.stdout + r.stderr).splitlines()[-25:])
        raise PrevisError(f"Blender failed (log: {raw / 'blender.log'}):\n{tail}")
    t_blender = time.time() - t
    binfo = json.loads((raw / "blender.json").read_text())

    t = time.time()
    n = spec.frames
    colour = [_read_png(raw / "color" / f"{i:04d}.png") for i in range(n)]
    layout = [over(c, p) for c, p in zip(colour, plate)]
    depth = [depth_rgb(_read_png(raw / "depth" / f"{i:04d}.png")) for i in range(n)]
    mask = [np.repeat(c[..., 3:4], 3, axis=2) for c in colour]
    poses = json.loads((raw / "pose.json").read_text())
    pose_imgs = [np.asarray(pose.draw(size, people)) for people in poses["frames"]]
    outs = {"layout": layout, "depth": depth, "pose": pose_imgs, "mask": mask}
    for name, pics in outs.items():
        mv.write_mp4(outdir / f"{name}.mp4", pics, *size, crf=12)
    if ff7:
        mv.write_mp4(outdir / "compare.mp4",
                     (np.concatenate([label(a, f"FF7 {spec.movie} f{f}"), label(b, "previs")], axis=1)
                      for f, a, b in zip(shot_frames(spec), ff7, layout)), size[0] * 2, size[1], crf=16)
    if spec.guides:
        gl = [_read_png(raw / "guides" / f"{i:04d}.png") for i in range(n)]
        half = [np.concatenate([c[..., :3], (c[..., 3:4] // 2)], axis=2) for c in colour]
        mv.write_mp4(outdir / "check.mp4", (over(g, over(c, p)) for g, c, p in zip(gl, half, plate)),
                     *size, crf=16)
    shutil.copy(raw / "pose.json", outdir / "pose.json")
    from PIL import Image
    Image.fromarray(layout[0]).save(outdir / "first.png")
    Image.fromarray(layout[-1]).save(outdir / "last.png")
    written = count_frames(outdir / "layout.mp4")
    t_post = time.time() - t
    if written != n:
        raise PrevisError(f"layout.mp4 has {written} frames, the shot has {n}")
    if not keep_frames:
        shutil.rmtree(raw)
    meta = {
        "movie": spec.movie, "shot": spec.shot, "first": spec.first, "last": spec.last, "frames": n,
        "frames_written": written, "fps": FPS, "size": list(size),
        "spec": str(spec.path.relative_to(config.ROOT)) if spec.path.is_relative_to(config.ROOT) else str(spec.path),
        "spec_sha256": spec_digest(spec), "note": spec.note,
        "camera": {"source": spec.camera.source,
                   "held_frames": sum(c["source"] == "held" for c in cameras)},
        "plate": spec.plate.source, "erase": len(spec.plate.erase),
        "actors": [{"name": a.name, "cast": a.cast, "model": a.model} for a in spec.actors],
        "blender": binfo.get("blender"), "engine": binfo.get("engine"), "depth_range": binfo.get("depth_range"),
        "depth_view_transform": binfo.get("depth_view_transform"),
        "timings": {"plan": round(t_plan, 2), "plate": round(t_plate, 2), "blender": round(t_blender, 2),
                    "blender_passes": binfo.get("timings"), "post": round(t_post, 2),
                    "total": round(time.time() - t0, 2)},
        "outputs": sorted(p.name for p in outdir.iterdir() if p.is_file() and not p.name.startswith("._")),
        "rendered": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (outdir / "previs.json").write_text(json.dumps(meta, indent=1) + "\n")
    mv.clean_appledouble(outdir)
    return meta


# ---- the shot's layout -------------------------------------------------------

KEEP = (("layout.mp4", "layout-ff7.mp4"), ("first.png", "first-ff7.png"), ("last.png", "last-ff7.png"))


def promote(d: Path, spec_rel: str) -> dict:
    """Make previs/ the layout of shot folder `d`: FF7's layout.mp4,
    first.png and last.png move to *-ff7.*, the previs takes their names,
    shot.json says "layout": "previs" and where the control passes are."""
    pv = d / "previs"
    if not (pv / "layout.mp4").exists():
        raise PrevisError(f"{pv}: render the previs first (fs7 previs render)")
    meta = json.loads((d / "shot.json").read_text())
    if meta.get("layout") != "previs":
        for cur, keep in KEEP:
            if (d / cur).exists():
                shutil.copy2(d / cur, d / keep)
    for cur, _ in KEEP:
        shutil.copy2(pv / cur, d / cur)
    meta["layout"] = "previs"
    meta["previs"] = {"spec": spec_rel, "layout": "previs/layout.mp4", "depth": "previs/depth.mp4",
                      "pose": "previs/pose.mp4", "mask": "previs/mask.mp4", "ff7_layout": "layout-ff7.mp4"}
    (d / "shot.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def restore(d: Path) -> dict:
    """Undo `promote`: FF7's footage is the layout again (previs/ stays)."""
    meta = json.loads((d / "shot.json").read_text())
    if meta.get("layout") == "previs":
        for cur, keep in KEEP:
            if (d / keep).exists():
                shutil.move(d / keep, d / cur)
    meta.pop("layout", None)
    meta.pop("previs", None)
    (d / "shot.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta

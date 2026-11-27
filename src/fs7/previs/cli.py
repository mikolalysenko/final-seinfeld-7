"""`fs7 previs …`: stage key shots in Blender as layout clips (docs/FMV.md "Previs")."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .. import config

HELP = "Blender previs: stage a shot from a spec, render layout/depth/pose clips for the video model (docs/FMV.md)"


def add_parser(sub) -> None:
    s = sub.add_parser("previs", help=HELP)
    s.add_argument("action", choices=["ls", "init", "check", "camera", "render", "layout"],
                   help="ls: specs and what is rendered; init NAME SHOT: a starter spec; check: specs against "
                        "the extraction; camera NAME SHOT: the shot's camera (--walkmesh MAP: overlay sheet); "
                        "render NAME SHOT; layout NAME SHOT: make the previs the shot's layout (--restore: FF7's)")
    s.add_argument("args", nargs="*", help="NAME SHOT (e.g. EARITHDD 7)")
    s.add_argument("--as-layout", action="store_true", help="render: also make it the shot's layout.mp4")
    s.add_argument("--restore", action="store_true", help="layout: put FF7's footage back as the layout")
    s.add_argument("--engine", choices=["eevee", "workbench", "cycles"], help="render: override the spec's engine")
    s.add_argument("--scale", type=int, default=2, help="render: layout size as a multiple of the movie (2 = prep's)")
    s.add_argument("--keep-frames", action="store_true", help="render: keep the PNG passes and Blender job")
    s.add_argument("--out", help="render: folder (default $FS7_WORK/movies/NAME/gen/shotNN/previs)")
    s.add_argument("--walkmesh", help="camera: project this field's walkmesh over the plate (numpy, no Blender)")
    s.set_defaults(fn=run)


def _name_shot(args) -> tuple[str, int]:
    if len(args.args) != 2 or not args.args[1].isdigit():
        sys.exit(f"fs7 previs {args.action}: give NAME SHOT (e.g. EARITHDD 7)")
    return args.args[0].upper(), int(args.args[1])


def _info(name: str) -> dict:
    path = config.WORK / "movies" / name / "info.json"
    if not config.readable(path, 8.0) and not path.exists():
        sys.exit(f"fs7 previs: no extraction for {name} ({path}; fs7 movie extract {name})")
    return json.loads(path.read_text())


def load_movie(name: str):
    """(Movie, disc) from the first base disc that has it, or (None, 0)."""
    from .. import movie as mv
    from ..disc import Disc
    for n in (1, 2, 3):
        image = config.base_bin(n)
        if not config.readable(image):
            continue
        d = Disc.open(image)
        try:
            path = mv.find_path(d, name)
            if path:
                return mv.Movie.from_disc(d, path), n
        finally:
            d.close()
    return None, 0


def _blocks(movie):
    from .. import moviecam
    return moviecam.track(movie) if movie is not None and movie.has_camera else None


def cmd_ls() -> None:
    from . import spec as sp
    from .render import shot_dir, spec_digest
    paths = sp.find(config.MOD)
    if not paths:
        print("no previs specs (mod/movies/previs/<NAME>/shotNN.toml; fs7 previs init NAME SHOT)")
    for p in paths:
        try:
            s = sp.load(p)
        except sp.SpecError as e:
            print(f"{p.relative_to(config.ROOT)}: {e}")
            continue
        d = shot_dir(s.movie, s.shot)
        state = "not rendered"
        if (d / "previs" / "previs.json").exists():
            meta = json.loads((d / "previs" / "previs.json").read_text())
            stale = "" if meta.get("spec_sha256") == spec_digest(s) else ", spec changed since"
            state = f"rendered {meta.get('rendered')}{stale}"
        if (d / "shot.json").exists() and json.loads((d / "shot.json").read_text()).get("layout") == "previs":
            state += "; the shot's layout"
        print(f"{s.movie:9} shot {s.shot:2} f{s.first}-{s.last} ({s.frames} frames)  camera {s.camera.source:5} "
              f"{len(s.actors)} actors  {state}")


def cmd_check(names: list[str]) -> int:
    from . import spec as sp
    problems = []
    for p in sp.find(config.MOD):
        try:
            s = sp.load(p)
        except sp.SpecError as e:
            problems.append(str(e))
            continue
        if names and s.movie not in names:
            continue
        info = config.WORK / "movies" / s.movie / "info.json"
        if info.exists():
            problems += sp.check_shot(s, json.loads(info.read_text())["shots"])
        print(f"{p.relative_to(config.ROOT)}: {s.movie} shot {s.shot}, {s.frames} frames, "
              f"{len(s.actors)} actors, {len(s.props)} props")
    for line in problems:
        print(f"problem: {line}")
    return 1 if problems else 0


INIT = '''# {name} shot {shot} (f{first}–{last}, {frames} frames): previs spec (docs/FMV.md "Previs").
# Every frame number is a movie frame. Positions: {units_note}.
movie = "{name}"
shot = {shot}
frames = [{first}, {last}]
note = ""
units = "{units}"
engine = "eevee"

[plate]
source = "ff7"        # the shot's own frames behind the stand-ins
# erase = [{{ box = [x0, y0, x1, y1], frames = [{first}, {last}] }}]   # 320x224 pixels to paint over

[camera]
{camera}

[[actor]]
name = "jerry"
cast = "Jerry"
model = "field:CLOUD"   # field:MAP-NN, battle:NAME, or a mod .glb
anim = 0
loop = true
position = [0, 0, 0]
yaw = 0                 # 0 faces -y
# [[actor.key]]  frame = {first}, position = [x, y, z], yaw = 0
# [[actor.ik]]   bone = "bone15", chain = 3 (+ [[actor.ik.key]] frame, position)
'''


def cmd_init(name: str, shot: int) -> None:
    from . import spec as sp
    info = _info(name)
    s = next((x for x in info["shots"] if x["shot"] == shot), None)
    if s is None:
        sys.exit(f"fs7 previs: {name} has no shot {shot} (it has {len(info['shots'])})")
    path = sp.spec_path(config.MOD, name, shot)
    if path.exists():
        sys.exit(f"fs7 previs: {path.relative_to(config.ROOT)} exists")
    cam_frames = sum(max(0, min(b, s["last"]) - max(a, s["first"]) + 1) for a, b in info.get("camera_ranges", []))
    if cam_frames:
        camera = (f'source = "movie"     # FF7\'s camera blocks ({cam_frames} of {s["frames"]} frames)')
        units, note = "field", ("FF7 field units, like the movie camera and the field's walkmesh\n"
                                "# (a field model stands about 100 tall: model_scale 0.125)")
    else:
        camera = (f'source = "keys"\nzoom = 300          # projection distance in pixels of the 320-wide picture\n'
                  f'[[camera.key]]\nframe = {s["first"]}\nposition = [0, -4, 1.5]\ntarget = [0, 0, 1]')
        units, note = "metre", "metres, z up"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(INIT.format(name=name, shot=shot, first=s["first"], last=s["last"], frames=s["frames"],
                                units=units, units_note=note, camera=camera))
    print(f"wrote {path.relative_to(config.ROOT)}")


def cmd_camera(name: str, shot: int, walkmesh_map: str | None) -> None:
    import numpy as np
    from .. import moviecam
    from . import camera as cam
    from . import spec as sp
    path = sp.spec_path(config.MOD, name, shot)
    movie, disc = load_movie(name)
    if movie is None:
        sys.exit(f"fs7 previs: {name} not on a readable base disc")
    if path.exists():
        s = sp.load(path)
    else:
        info = _info(name)
        row = next(x for x in info["shots"] if x["shot"] == shot)
        s = sp.Spec(path, name, shot, row["first"], row["last"], units="field")
        s.camera = sp.Camera("movie")
    blocks = _blocks(movie)
    frames = cam.frames(s.camera, sp.shot_frames(s), s.field_scale, blocks)
    if blocks:
        print(f"{name} shot {shot}: {moviecam.shot_motion(blocks, s.first, s.last)}")
    for c in frames[:: max(1, len(frames) // 8)] + [frames[-1]]:
        m = np.array(c["matrix"])
        print(f"  f{c['frame']:4} {c['source']:5} camera at {np.round(m[:3, 3], 3).tolist()} m, "
              f"looking {np.round(-m[:3, 2], 3).tolist()}, zoom {c['zoom']:.0f}")
    if walkmesh_map:
        from PIL import Image, ImageDraw
        from ..disc import Disc
        from .render import walkmesh
        d = Disc.open(config.base_bin(disc))
        try:
            tris = walkmesh(d, walkmesh_map.upper()) / s.field_scale
        finally:
            d.close()
        picks = [frames[round(i * (len(frames) - 1) / 3)] for i in range(4)]
        sheet = Image.new("RGB", (640 * 2, 448 * 2))
        for k, c in enumerate(picks):
            im = Image.fromarray(movie.decode(movie.frames[c["frame"]])).resize((640, 448))
            dr = ImageDraw.Draw(im)
            m = np.array(c["matrix"])
            for t in tris:
                p = cam.project(m, c["zoom"], t, (640, 448))
                if (p[:, 2] > 0.01).all():
                    dr.polygon([tuple(q[:2]) for q in p], outline=(255, 0, 255))
            dr.text((4, 4), f"{name} f{c['frame']} {walkmesh_map.upper()} walkmesh", fill=(255, 255, 0))
            sheet.paste(im, ((k % 2) * 640, (k // 2) * 448))
        out = config.WORK / "movies" / name / "gen" / f"shot{shot:02d}" / "previs" / f"camera-{walkmesh_map.upper()}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
        print(f"walkmesh overlay -> {out}")


def cmd_render(args, name: str, shot: int) -> None:
    import dataclasses
    from .. import movie as mv
    from . import render as rd
    from . import spec as sp
    if not mv.ffmpeg_available():
        sys.exit("fs7 previs: needs ffmpeg on PATH")
    exe = rd.find_blender()
    if exe is None:
        sys.exit("fs7 previs: no Blender. Set FS7_BLENDER, put `blender` on PATH, or install the official "
                 "macOS build as ~/Applications/Blender.app or /Applications/Blender.app (docs/FMV.md)")
    path = sp.spec_path(config.MOD, name, shot)
    if not path.exists():
        sys.exit(f"fs7 previs: no {path.relative_to(config.ROOT)} (fs7 previs init {name} {shot})")
    try:
        s = sp.load(path)
    except sp.SpecError as e:
        sys.exit(f"fs7 previs: {e}")
    if args.engine:
        s = dataclasses.replace(s, engine=args.engine)
    info = _info(name)
    problems = sp.check_shot(s, info["shots"])
    if problems:
        sys.exit("fs7 previs: " + "; ".join(problems))
    movie, disc = load_movie(name)
    if movie is None:
        sys.exit(f"fs7 previs: {name} not on a readable base disc (make discs, or the NAS is not responding)")
    out = Path(args.out) if args.out else rd.shot_dir(name, shot) / "previs"
    print(f"{name} shot {shot}: f{s.first}-{s.last} ({s.frames} frames), {exe} ({rd.blender_version(exe)})")
    try:
        meta = rd.render(s, movie, _blocks(movie), (info.get("discs") or [disc])[0], exe, out, scale=args.scale,
                         keep_frames=args.keep_frames)
    except rd.PrevisError as e:
        sys.exit(f"fs7 previs: {e}")
    t = meta["timings"]
    print(f"  {meta['frames_written']} frames at {meta['size'][0]}x{meta['size'][1]}, camera {meta['camera']['source']}"
          f"; {t['total']} s (Blender {t['blender']} s: {t['blender_passes']})")
    print(f"  -> {out}  ({', '.join(meta['outputs'])})")
    if args.as_layout:
        cmd_layout(name, shot, restore=False, s=s)


def cmd_layout(name: str, shot: int, restore: bool, s=None) -> None:
    from .. import movie as mv
    from . import render as rd
    from . import spec as sp
    d = rd.shot_dir(name, shot)
    if not (d / "shot.json").exists():
        movie, _ = load_movie(name)
        if movie is None:
            sys.exit(f"fs7 previs: {name} not on a readable base disc")
        row = next(x for x in _info(name)["shots"] if x["shot"] == shot)
        mv.prep(movie, d.parent, [row], prompts=mv.storyboard(config.MOD, name))
        print(f"  prepped {d} (FF7's layout)")
    if restore:
        rd.restore(d)
        print(f"  {d}: FF7's footage is the layout again")
        return
    s = s or sp.load(sp.spec_path(config.MOD, name, shot))
    rd.promote(d, str(s.path.relative_to(config.ROOT)))
    print(f"  {d}/layout.mp4 is the previs now (FF7's: layout-ff7.mp4)")


def run(args) -> None:
    if args.action == "ls":
        return cmd_ls()
    if args.action == "check":
        sys.exit(cmd_check([a.upper() for a in args.args]))
    name, shot = _name_shot(args)
    if args.action == "init":
        return cmd_init(name, shot)
    if args.action == "camera":
        return cmd_camera(name, shot, args.walkmesh)
    if args.action == "render":
        return cmd_render(args, name, shot)
    if args.action == "layout":
        return cmd_layout(name, shot, args.restore)

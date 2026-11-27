"""`fs7 cine …`: the movies re-made in Blender with the rigged movie cast (docs/FMV.md "Cine")."""
from __future__ import annotations

import json
import subprocess
import sys
import time

from .. import config
from . import notes

HELP = "cine: movies re-made in Blender with the rigged movie cast: rig, render cuts, assemble (docs/FMV.md)"


def add_parser(sub) -> None:
    s = sub.add_parser("cine", help=HELP)
    s.add_argument("action", choices=["ls", "status", "uses", "rebuild", "note", "notes", "reviewed", "adopt", "compat",
                                      "fingerprint", "castsheet", "check", "rig", "poses", "render", "assemble", "game",
                                      "clean", "plate"],
                   help="ls [NAME]: cuts and what is rendered; status [NAME…]: every cut current or stale, and why "
                        "(with its rework notes); rebuild [NAME…|--all] --stale [--frames]: re-render only what is stale "
                        "(--frames: only the frames whose inputs changed) and re-assemble the movies touched; "
                        "note NAME CUT TEXT [--frames a-b]: a rework note on a cut; notes [NAME…]: the open notes; "
                        "reviewed NAME CUT: the cut's re-rendered notes are done; "
                        "(docs/FMV.md \"Consistency and rework\"); uses CAST|CAST:HEAD|POSE|PROP|FILE: the cuts that used it; "
                        "adopt [NAME…]: record what existing renders used, without rendering; compat FILE --note WHY: a code "
                        "change that changes no pixel; fingerprint [CAST…]: cast models' part fingerprints; "
                        "castsheet [CAST…]: each cast member as every movie shows it (turntable and heads, for the "
                        "studio's Cast view); check [NAME…]: cuts against the extraction, the cast against its canonical "
                        "definitions, adjacent cuts of a shot for jumps; rig [CAST…]: build "
                        "rigged cast models from mod/movies/cast/CAST.cine.json; render NAME [CUT…]: render cuts; "
                        "poses NAME CAST [POSE…]: a sheet of the movie's poses on a cast model; "
                        "assemble NAME: cuts -> each shot's out.mp4 and NAME-cine.mp4; clean NAME [CUT…]: the clean "
                        "plate (FF7's figures out, FF7's pixels from other frames) next to the plate the cut had; plate NAME CUT "
                        "[--preview]: the same for one cut, or a quick look at its masks and cached plate; game CAST --as ASSET: the cast member "
                        "as an in-game model (reduced, fitted by fs7 model intake; docs/MODELS.md)")
    s.add_argument("args", nargs="*")
    s.add_argument("--step", type=int, default=1, help="render: every Nth frame (a quick check sheet)")
    s.add_argument("--frames", nargs="?", const="changed", help="render: only these movie frames (e.g. 155,180,229 or "
                   "155-170); rebuild: only the frames whose inputs changed; note: the frames it is about (230-260)")
    s.add_argument("--engine", choices=["eevee", "cycles"], help="render: override the cut's engine")
    s.add_argument("--samples", type=int, help="render: override the cut's samples")
    s.add_argument("--preview", action="store_true", help="plate: masks up to date and a quick sheet, no plate made (seconds)")
    s.add_argument("--full", action="store_true", help="clean/plate: track every frame again, not just round new keys")
    s.add_argument("--stale", action="store_true", help="render: only cuts whose inputs changed since their last full "
                                                          "render (fs7 cine status)")
    s.add_argument("--note", help="compat: why the change makes no pixel different")
    s.add_argument("--rev", default="HEAD", help="compat: the git revision the file is the same as (default HEAD)")
    s.add_argument("--current", action="store_true", help="status: list current cuts too (default: only what needs work)")
    s.add_argument("--all", action="store_true", help="rebuild: every movie")
    s.add_argument("--git", action="store_true", help="adopt: renders that changed since too, recorded as the git commit "
                                                      "that gave their digest had them (status names what changed)")
    s.add_argument("--cut", action="append", default=[], help="rebuild: only these cuts (repeatable)")
    s.add_argument("--uses", help="rebuild: only cuts that used this cast member (susan, susan:serene), pose, prop "
                                  "or file (fs7 cine uses)")
    s.add_argument("--dry-run", action="store_true", help="rebuild: say what would be done")
    s.add_argument("--force", action="store_true", help="reviewed: also notes whose cut was not re-rendered since")
    s.add_argument("--inbox", action="store_true", help="note: into the NAS inbox, not the repo (the studio's way)")
    s.add_argument("--as", dest="as_", help="game: the asset (jerry/battle/CLOUD, jerry/field/CLOUD)")
    s.add_argument("--no-install", action="store_true", help="game: checks and preview only")
    s.add_argument("--no-try", action="store_true", help="game: don't run it in the emulator")
    s.add_argument("--no-submit", action="store_true", help="game: don't post it to the review board")
    s.add_argument("--set", action="append", default=[], help="game: override a setting (head_tris=300, head_pitch=20)")
    s.add_argument("--no-lint", action="store_true", help="game: skip the art lint over the whole mod (minutes); run "
                                                           "fs7 check once after a batch")
    s.add_argument("--who", default="cine", help="game: who is submitting")
    s.set_defaults(fn=run)


def _blender():
    from ..previs.render import find_blender
    exe = find_blender()
    if exe is None:
        sys.exit("fs7 cine: Blender not found (set FS7_BLENDER; docs/FMV.md)")
    return exe


def _frames(text: str | None) -> list[int] | None:
    if not text:
        return None
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _info(name: str) -> dict:
    path = config.WORK / "movies" / name / "info.json"
    if not path.exists():
        sys.exit(f"fs7 cine: no extraction for {name} ({path}; fs7 movie extract {name})")
    return json.loads(path.read_text())


def cmd_ls(names: list[str]) -> None:
    from . import cuts, deps, render
    found = [c for c in cuts.find() if not names or c.movie in names]
    if not found:
        print("no cuts (mod/movies/cine/<NAME>/<cut>.py; docs/FMV.md)")
    ck = deps.Checker(fingerprint=False)
    for c in found:
        print(f"{c.movie:9} {c.name:18} shot {c.shot:2} f{c.first}-{c.last} ({c.frames:3} frames)  "
              f"{render.state(c, ck)}" + (f"  # {c.note}" if c.note else ""))


def _blender_or_none():
    from ..previs.render import find_blender
    return find_blender()


def cmd_status(names: list[str], show_current: bool = False) -> int:
    """Every cut of every movie (or of NAMEs): current or stale, with the reasons and its rework
    notes; and whether each movie's assembled video has its cuts' latest renders."""
    from . import cuts, deps, notes, render
    ck = deps.Checker(blender=_blender_or_none())
    counts: dict[str, int] = {}
    for name in (names or cuts.movies()):
        found = cuts.find(name)
        states = [ck.check(c) for c in found]
        ok, why = render.assembly_state(name, found)
        bad = [s for s in states if s.status not in ("current", "untracked")]
        print(f"{name}: {len(found)} cuts, {len(bad)} to redo; movie "
              + ("assembled from the latest renders" if ok else why))
        rework = notes.read(name)
        for st in states:
            counts[st.status] = counts.get(st.status, 0) + 1
            mine = [n for n in rework if n.cut == st.cut.name]
            if show_current or st.status not in ("current",) or mine:
                print(f"  {st.cut.name:18} {st.line()}")
            for n in mine:
                print(f"      note {n.id}{' (inbox)' if n.inbox else ''}, {notes.state(n, st.rendered)}:{n.where()} "
                      f"{n.text}" + (f" ({n.who}, {n.date[:10]})" if n.who else ""))
        counts["notes"] = counts.get("notes", 0) + len(rework)
    print("; ".join(f"{n} {k}" for k, n in sorted(counts.items()) if n) or "no cuts")
    return 0


def cmd_rebuild(args) -> int:
    """Re-render what is stale, re-assemble the movies touched; print a summary. Resumable."""
    from . import cuts, deps, rebuild
    if not (args.args or args.all):
        sys.exit("fs7 cine rebuild: give movie NAMEs or --all")
    if not args.stale and not args.args:
        sys.exit("fs7 cine rebuild --all needs --stale (a full re-render of every movie is never what you want)")
    names = [a.upper() for a in args.args] or cuts.movies()
    exe = _blender()
    plans = rebuild.plan(names, deps.Checker(blender=exe), stale_only=args.stale, frames=args.frames == "changed",
                         cut_names=set(args.cut) or None, uses=args.uses)
    if not plans:
        print("nothing to do: every cut is current and every movie assembled from its latest renders")
        return 0
    for p in plans:
        print(f"{p.movie}: " + (", ".join(f"{c.name}" + (f" (frames {deps.spans(only)})" if only else "")
                                         for c, _, only in p.cuts) or "no cuts") + (f"; assemble ({p.why or 'cuts re-rendered'})"
                                                                                     if p.assemble else ""))
        for c, st, _ in p.cuts:
            print(f"    {c.name}: {st.line()}")
    if args.dry_run:
        return 0

    def load(name):
        from ..previs.cli import load_movie
        movie, _ = load_movie(name)
        if movie is None:
            raise cuts.CineError(f"{name} is on no readable base disc")
        return movie, _info(name)["shots"]

    s = rebuild.run(plans, load, exe)
    print(f"rebuilt {s['cuts']} cuts ({s['frames']} frames) and assembled "
          f"{sum(1 for m in s['movies'] if m['assembled'])} movies in {s['seconds']} s"
          + (f"; FAILED: {'; '.join(s['failed'])}" if s["failed"] else ""))
    for m in s["movies"]:
        cut_part = ", ".join(f"{r['cut']} {r['frames']}f {r['seconds']}s" for r in m["cuts"]) or "no cuts"
        print(f"  {m['movie']}: {cut_part}" + (f"; assembled in {m['assembled']['seconds']} s" if m["assembled"] else ""))
    return 1 if s["failed"] else 0


def cmd_note(args) -> int:
    from . import cuts
    if len(args.args) < 3:
        sys.exit("fs7 cine note: give NAME CUT TEXT (and --frames a-b)")
    name, cut_name, text = args.args[0].upper(), args.args[1], " ".join(args.args[2:])
    c = next((c for c in cuts.find(name) if c.name == cut_name), None)
    if c is None:
        sys.exit(f"fs7 cine note: no cut {cut_name} in {name}")
    fr = None
    if args.frames and args.frames != "changed":
        got = _frames(args.frames)
        fr = [min(got), max(got)]
    n = notes.add(c, text, args.who if args.who != "cine" else "", fr, inbox=args.inbox)
    print(f"{name} {c.name}: note {n.id} -> {notes.inbox_file(name) if args.inbox else notes.repo_file(name)}")
    return 0


def cmd_notes(names: list[str]) -> int:
    from . import cuts, render
    total = 0
    for name in (names or cuts.movies()):
        rework = notes.read(name)
        if not rework:
            continue
        stamps = {}
        for c in cuts.find(name):
            try:
                stamps[c.name] = json.loads((render.cut_dir(c) / "cut.json").read_text()).get("rendered")
            except (OSError, ValueError):
                stamps[c.name] = None
        print(f"{name}:")
        for n in rework:
            print(f"  {n.id:3} {n.cut:18} {notes.state(n, stamps.get(n.cut)):9}{n.where()} {n.text}"
                  + (f" ({n.who}, {n.date[:16]})" if n.who else f" ({n.date[:16]})") + (" [inbox]" if n.inbox else ""))
            total += 1
    print(f"{total} notes")
    return 0


def cmd_reviewed(args) -> int:
    from . import cuts, render
    if len(args.args) < 2:
        sys.exit("fs7 cine reviewed: give NAME CUT [ID…]")
    name, cut_name = args.args[0].upper(), args.args[1]
    ids = {int(x) for x in args.args[2:]}
    c = next((c for c in cuts.find(name) if c.name == cut_name), None)
    if c is None:
        sys.exit(f"fs7 cine reviewed: no cut {cut_name} in {name}")
    try:
        stamp = json.loads((render.cut_dir(c) / "cut.json").read_text()).get("rendered")
    except (OSError, ValueError):
        stamp = None
    mine = [n for n in notes.read(name) if n.cut == cut_name and (not ids or n.id in ids)]
    done = [n for n in mine if args.force or notes.state(n, stamp) == "to review"]
    left = [n for n in mine if n not in done]
    notes.remove(name, {n.id for n in done})
    for n in done:
        print(f"note {n.id} done: {n.text}")
    for n in left:
        print(f"note {n.id} still open: {c.name} not re-rendered since {n.date} (--force to clear anyway)")
    return 0


def cmd_uses(query: str) -> int:
    from . import cuts, deps, render
    records = []
    for c in cuts.find():
        try:
            m = json.loads((render.cut_dir(c) / "cut.json").read_text())
        except (OSError, ValueError):
            continue
        records.append((c, m.get("deps")))
    hits, unknown = deps.uses(query, records)
    by_movie: dict[str, list] = {}
    for c, what in hits:
        by_movie.setdefault(c.movie, []).append((c, what))
    for movie, rows in by_movie.items():
        print(f"{movie}: {len(rows)} cuts")
        for c, what in rows:
            print(f"  {c.name:18} f{c.first}-{c.last}  " + "; ".join(what))
    print(f"{len(hits)} cuts in {len(by_movie)} movies use {query}"
          + (f"; {len(unknown)} rendered cuts have no record (fs7 cine adopt): " + ", ".join(f"{c.movie}/{c.name}" for c in unknown)
             if unknown else ""))
    return 0


def cmd_adopt(names: list[str], git: bool = False) -> int:
    """Record what the existing renders used, without rendering: the baseline for `status`. Only
    cuts whose render is complete, has no record yet and still matches the cut's digest; with
    `git`, also those that changed since, recorded as the git commit that gave their digest had
    them (status then names the files changed since; none is marked current)."""
    from . import cuts, deps, render
    exe = _blender()
    done = skipped = from_git = 0
    for name in (names or cuts.movies()):
        for c in cuts.find(name):
            try:
                m = json.loads((render.cut_dir(c) / "cut.json").read_text())
            except (OSError, ValueError):
                continue
            if m.get("deps") or not m.get("complete"):
                continue
            commit = None
            if m.get("digest") != c.digest():
                commit = deps.find_commit(c, m.get("digest") or "") if git and m.get("digest") else None
                if commit is None:
                    print(f"{c.movie} {c.name}: changed since its render" + (" (no commit gives its digest)" if git else "")
                          + ": left stale (re-render it)" + ("; recorded what it uses now, for fs7 cine uses" if git else ""))
                    skipped += 1
                    if git:
                        try:
                            render.adopt(c, exe, stale="changed since its render, made from files no commit has (before "
                                                       "dependency tracking): re-render")
                        except cuts.CineError as e:
                            print(f"{c.movie} {c.name}: {e}")
                    continue
            t = time.time()
            try:
                rec = render.adopt(c, exe, commit)["deps"]
            except cuts.CineError as e:
                print(f"{c.movie} {c.name}: {e}")
                skipped += 1
                continue
            cast = ", ".join(f"{a} ({', '.join(e['heads'])})" for a, e in rec["cast"].items()) or "no cast"
            print(f"{c.movie} {c.name}: {len(rec['files'])} files, {cast}, plate {rec['plate']['kind']} "
                  f"({time.time() - t:.0f} s)" + (f"; as at {commit[:10]}" if commit else ""))
            done += 1
            from_git += bool(commit)
    print(f"recorded {done} renders ({done - from_git} current, {from_git} as at the commit that gave their digest: "
          f"see fs7 cine status); {skipped} left stale")
    return 0


def cmd_check(names: list[str], shots: bool = True) -> int:
    """Cuts against the extraction; the cast against its canonical definitions (heights, heads,
    looks: the cuts' source and what their renders recorded); and adjacent cuts of one shot for
    jumps in plate, light, grade and measured brightness (reported, not problems)."""
    from . import consistency, cuts, render
    problems = []
    report = []
    for name in (names or cuts.movies()):
        try:
            found = cuts.find(name)
        except cuts.CineError as e:
            problems.append(str(e))
            continue
        info = config.WORK / "movies" / name / "info.json"
        if info.exists():
            problems += cuts.check(found, json.loads(info.read_text())["shots"])
        records = {}
        for c in found:
            try:
                records[c.name] = json.loads((render.cut_dir(c) / "cut.json").read_text()).get("deps")
            except (OSError, ValueError):
                records[c.name] = None
        problems += consistency.recorded_cast([(c, records[c.name]) for c in found])
        if shots:
            movie = None
            try:
                from ..previs.cli import load_movie
                movie, _ = load_movie(name)
            except Exception:
                pass
            report += consistency.shots(found, records, movie)
        print(f"{name}: {len(found)} cuts, {sum(c.frames for c in found)} frames")
    if not names:
        problems += [f"mod/movies/cine/{x}" for x in consistency.static_cast()]
    for line in report:
        print(f"shot: {line}")
    for line in problems:
        print(f"problem: {line}")
    return 1 if problems else 0


def _skin(head_png) -> list[float]:
    """The face's skin tone from a head reference: the median of its middle (0-1, sRGB)."""
    import numpy as np
    from PIL import Image
    im = np.asarray(Image.open(head_png).convert("RGBA")).astype(np.float32)
    h, w = im.shape[:2]
    mid = im[int(h * 0.4):int(h * 0.62), int(w * 0.36):int(w * 0.64)]
    px = mid[mid[..., 3] > 128][:, :3]
    return [round(float(v) / 255, 4) for v in np.median(px, axis=0)]


def cmd_rig(names: list[str]) -> int:
    """Build rigged cast models from their recipes, mod/movies/cast/<name>.cine.json:

        {"movie": {"height": 1.6, "look": {...}},         # the canonical definition for the movies
                                                          # (stage.py; docs/FMV.md "Consistency and rework")
         "body": "work:movie-cast/newman-t",              # image-to-3D output folders (tools/cast3d):
         "heads": {"calm": "work:movie-cast/newman-head-calm2", ...},   # textured.glb + input-front.png
         "primary": "calm",
         "swap": {"ref": [1024, 1024], "crop": [x0, y0, x1, y1], "neck": row,     # head_swap.py's numbers,
                  "hair": row, "wings": [row, centre, half],                      # in reference pixels
                  "neck_down": 0.11,         # how far below the row the head's own neck runs (model units)
                  "hair_width": 1.04,        # how far out the head's hair below the neck row is kept
                  "hair_body": true,         # the body keeps its shoulders under the head's hair (no gaps)
                  "body_cut": row},          # the body cut at this row, not the neck row (its chin hung below)
         "head_swap": {"savor": {"hair": 308}},   # one head's own swap numbers (a head whose picture brought its shoulders)
         "landmarks": {"knee.L": [x, y, z]}, "smooth": 14, "voxel": 0.014,        # rig.py overrides
         "hip_height": 0.49, "hands": "skin" | "gloves", "skin": [r, g, b],       # bare hands take the face's tone
         "neck_plug": 0.032}       # a slim plug of skin inside a neck whose join gapes from below

    Each head is joined to the body (tools/cast3d/head_swap.py), then the body and every head are
    skinned to one armature (tools/cine/rig.py) -> $FS7_WORK/movie-cast/cine/<name>.blend, with
    check pictures next to it."""
    from . import cuts, render
    exe = _blender()
    cast = config.MOD / "movies" / "cast"
    names = names or sorted(p.name[:-len(".cine.json")] for p in cast.glob("*.cine.json"))
    tools = config.ROOT / "tools"

    def blender(script, *args):
        p = subprocess.run([str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--",
                            *map(str, args)], capture_output=True, text=True)
        if p.returncode:
            print("\n".join((p.stdout + p.stderr).splitlines()[-20:]))
            sys.exit(f"fs7 cine rig: {script.name} failed")
        return p.stdout

    for name in names:
        recipe = cast / f"{name}.cine.json"
        if not recipe.exists():
            sys.exit(f"fs7 cine rig: no recipe {recipe}")
        r = json.loads(recipe.read_text())
        out = render.cast_dir() / f"{name}.blend"
        build = render.cast_dir() / "build"
        build.mkdir(parents=True, exist_ok=True)
        body = cuts.resolve(r["body"], cast)
        sw = r["swap"]
        blends = {}
        for head, folder in r["heads"].items():
            h = cuts.resolve(folder, cast)
            for f in (body / "textured.glb", body / "input-front.png"):
                if not f.exists():
                    sys.exit(f"fs7 cine rig {name}: {f} is missing (tools/cast3d/README.md)")
            if not ((h / "textured.glb").exists() and (h / "input-front.png").exists()):
                print(f"{name}: head {head!r} is not generated yet ({h}): left out")
                continue
            blends[head] = build / f"{name}-{head}.blend"
            sw_h = {**sw, **r.get("head_swap", {}).get(head, {})}        # one head's own numbers
            extra = []
            if "hair" in sw_h:
                extra += ["--hair", sw_h["hair"]]
            if "wings" in sw_h:
                extra += ["--wings", *sw_h["wings"]]
            if "neck_down" in sw_h:
                extra += ["--neck-down", sw_h["neck_down"]]
            if "hair_width" in sw_h:
                extra += ["--hair-width", sw_h["hair_width"]]
            if sw_h.get("hair_body"):
                extra += ["--hair-body"]
            if sw_h.get("uncut_head"):
                extra += ["--uncut-head"]
            if "body_cut" in sw_h:
                extra += ["--body-cut", sw_h["body_cut"]]
            blender(tools / "cast3d" / "head_swap.py", body / "textured.glb", body / "input-front.png",
                    h / "textured.glb", h / "input-front.png", *sw_h["crop"], *sw_h["ref"], sw_h["neck"], blends[head], *extra)
        if not blends:
            sys.exit(f"fs7 cine rig {name}: none of its heads is generated yet")
        primary = r.get("primary") if r.get("primary") in blends else next(iter(blends))
        conf = dict(r)
        if "skin" not in conf:
            conf["skin"] = _skin(cuts.resolve(r["heads"][primary], cast) / "input-front.png")
        conf["tint_hands"] = r.get("hands", "skin") == "skin"            # "hands": "gloves" leaves them as painted
        config_file = build / f"{name}.rig.json"
        config_file.write_text(json.dumps(conf))
        cmd = [blends[primary], out, "--primary", primary, "--config", config_file, "--debug", out.with_suffix("")]
        for head, path in blends.items():
            if head != primary:
                cmd += ["--head", f"{head}={path}"]
        text = blender(tools / "cine" / "rig.py", *cmd)
        line = next((x for x in text.splitlines() if x.startswith("RIG ")), None)
        if not line:
            sys.exit(f"fs7 cine rig {name}: no result")
        info = json.loads(line[4:])
        render.cast_sheet(out.with_suffix(""), info["heads"], name)
        print(f"{name}: {out}  heads {', '.join(info['heads'])}  proxy {info['proxy_vertices']} vertices"
              f"{'' if info['crotch_found'] else '  (legs hidden: adult proportions used)'}; check {out.with_suffix('.png')}")
    return 0


def run(args) -> int:
    from . import cuts, render
    act = args.action
    if act == "ls":
        try:
            cmd_ls([a.upper() for a in args.args])
        except cuts.CineError as e:
            sys.exit(f"fs7 cine: {e}")
        return 0
    if act == "check":
        return cmd_check([a.upper() for a in args.args])
    if act == "castsheet":
        cast = config.MOD / "movies" / "cast"
        for n in args.args or sorted(p.name[:-len(".cine.json")] for p in cast.glob("*.cine.json")):
            try:
                print(render.cast_turntable(n, _blender()))
            except cuts.CineError as e:
                print(f"{n}: {e}")
        return 0
    if act == "status":
        return cmd_status([a.upper() for a in args.args], args.current)
    if act == "rebuild":
        try:
            return cmd_rebuild(args)
        except cuts.CineError as e:
            sys.exit(f"fs7 cine: {e}")
    if act == "note":
        return cmd_note(args)
    if act == "notes":
        return cmd_notes([a.upper() for a in args.args])
    if act == "reviewed":
        return cmd_reviewed(args)
    if act == "uses":
        if len(args.args) != 1:
            sys.exit("fs7 cine uses: give one CAST, CAST:HEAD, POSE, PROP or FILE")
        return cmd_uses(args.args[0])
    if act == "adopt":
        return cmd_adopt([a.upper() for a in args.args], args.git)
    if act == "compat":
        from . import deps
        if len(args.args) != 1 or not args.note:
            sys.exit("fs7 cine compat: give FILE (repo path, or path#function) and --note why no pixel changes")
        try:
            old, new = deps.compat(args.args[0], args.note, args.rev, who=args.who if args.who != "cine" else "")
        except ValueError as e:
            sys.exit(f"fs7 cine compat: {e}")
        print(f"{args.args[0]}: {new} counts as {old} ({args.rev}) in {deps.compat_path()}")
        return 0
    if act == "fingerprint":
        from . import deps
        cast = config.MOD / "movies" / "cast"
        names = args.args or sorted(p.name[:-len(".cine.json")] for p in cast.glob("*.cine.json"))
        blends = [render.cast_dir() / f"{n}.blend" for n in names if (render.cast_dir() / f"{n}.blend").exists()]
        for model, parts in deps.fingerprint(blends, _blender()).items():
            print(f"{model}: " + ", ".join(f"{k} {v}" for k, v in sorted(parts.items())))
        return 0
    if act == "rig":
        return cmd_rig(args.args)
    if act == "game":
        if len(args.args) != 1 or not args.as_:
            sys.exit("fs7 cine game: give CAST --as ASSET (jerry --as jerry/battle/CLOUD)")
        from . import game
        over = {}
        for item in args.set:
            k, _, v = item.partition("=")
            over[k] = float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v
            if isinstance(over[k], float) and over[k].is_integer() and k.endswith("tris"):
                over[k] = int(over[k])
        try:
            rep = game.to_game(args.args[0], args.as_, _blender(), install=not args.no_install, try_=not args.no_try,
                               submit=not args.no_submit, who=args.who, overrides=over, lint=not args.no_lint)
        except cuts.CineError as e:
            sys.exit(f"fs7 cine: {e}")
        print(rep.text())
        return 1 if rep.refused else 0
    if act == "poses":
        if len(args.args) < 2:
            sys.exit("fs7 cine poses: give NAME CAST [POSE…]")
        try:
            print(render.pose_sheet(args.args[0].upper(), args.args[1], args.args[2:], _blender()))
        except cuts.CineError as e:
            sys.exit(f"fs7 cine: {e}")
        return 0
    if not args.args:
        sys.exit(f"fs7 cine {act}: give the movie's NAME")
    name = args.args[0].upper()
    info = _info(name)
    from ..previs.cli import load_movie
    movie, _ = load_movie(name)
    if movie is None:
        sys.exit(f"fs7 cine: {name} is on no readable base disc (make discs, or the NAS is not responding)")
    try:
        if act == "render":
            if args.frames == "changed":
                sys.exit("fs7 cine render --frames: give the frames (155,180 or 155-170); fs7 cine rebuild --frames "
                         "renders only the frames whose inputs changed")
            found = cuts.find(name)
            want = set(args.args[1:])
            unknown = want - {c.name for c in found}
            if unknown:
                sys.exit(f"fs7 cine render: no cut {', '.join(sorted(unknown))} (have {', '.join(c.name for c in found)})")
            problems = cuts.check(found, info["shots"])
            for line in problems:
                print(f"problem: {line}")
            exe = _blender()
            from . import deps
            ck = deps.Checker(blender=exe)
            for c in found:
                if want and c.name not in want:
                    continue
                if args.stale and not ck.check(c).stale:
                    continue
                m = render.render(c, movie, exe, step=args.step, only=_frames(args.frames), engine=args.engine,
                                  samples=args.samples)
                t = m["timings"]
                print(f"{c.name}: {m['rendered_frames']} frames in {t['total']} s ({t['per_frame']} s/frame, "
                      f"{m['engine']}) -> {render.cut_dir(c)}/sheet.png" + (", cut.mp4" if m["complete"] else ""))
            return 1 if problems else 0
        if act == "plate" and len(args.args) != 2:
            sys.exit("fs7 cine plate: give NAME CUT (and --preview for a quick look)")
        if act == "plate" and args.preview:
            from . import clean, plates
            c = next((c for c in cuts.find(name) if c.name == args.args[1]), None)
            if c is None:
                sys.exit(f"fs7 cine plate: no cut {args.args[1]} in {name}")
            if args.full and clean.spec_of(c) and clean.spec_of(c)["mask"] == "sam":
                clean.make_sam_masks(c, lambda f: plates.source_frame(movie, f).astype("float32"), full=True)
            r = clean.preview(c, movie)
            print(f"{c.name}: preview of f{r['frames'][0]}-{r['frames'][-1]} in {r['seconds']} s"
                  + (f" (SAM 2 {r['sam_seconds']} s)" if r["sam_seconds"] else "")
                  + ("" if r["plate_current"] else "; the plate is stale: fs7 cine plate " + name + " " + c.name)
                  + f" -> {r['path']}")
            return 0
        if act in ("clean", "plate"):
            from . import clean, plates
            found = [c for c in cuts.find(name) if clean.spec_of(c) is not None]
            want = set(args.args[1:])
            if want - {c.name for c in found}:
                sys.exit(f"fs7 cine clean: no clean plate for {', '.join(sorted(want - {c.name for c in found}))} "
                         f"(have {', '.join(c.name for c in found) or 'none'}: <cut>.clean.json beside the cut)")
            for c in found:
                if want and c.name not in want:
                    continue
                if args.full and clean.spec_of(c)["mask"] == "sam":
                    clean.make_sam_masks(c, lambda f: plates.source_frame(movie, f).astype("float32"), full=True)
                r = clean.bakeoff(c, movie)
                tot = r["totals"]
                print(f"{c.name}: hole {tot['hole']} px: {tot['real']} FF7's from other frames, {tot['key']} a carried "
                      f"fill, {tot['smudge']} smudged; {r['clean_seconds']} s"
                      + (f"; seen past the cast {r['seen']['seen']} px" if r["seen"] else "; not rendered: no final.mp4")
                      + f" -> {clean.cache_dir(c)}/compare.png")
            return 0
        if act == "assemble":
            r = render.assemble(name, movie, info["shots"])
            for shot, what in r["shots"].items():
                print(f"shot {shot:2}: {what}")
            if r["missing"]:
                print("not fully rendered, left as FF7: " + ", ".join(r["missing"]))
            print(f"{r['cine_frames']} of {r['frames']} frames re-made -> {r['video']}")
            return 0
    except cuts.CineError as e:
        sys.exit(f"fs7 cine: {e}")
    return 0

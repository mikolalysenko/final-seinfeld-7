"""fs7 command line. Run `uv run fs7 --help`."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import config


def cmd_discs(args) -> None:
    """Extract the CHDs from the ROM library into $FS7_WORK/disc and verify them."""
    dest = config.WORK / "disc"
    dest.mkdir(parents=True, exist_ok=True)
    for n, info in config.discs().items():
        if args.disc and n != args.disc:
            continue
        bin_path = config.base_bin(n)
        if not bin_path.exists():
            chd = config.ROMS / info["chd"]
            print(f"disc {n}: extracting {chd}")
            subprocess.run(["chdman", "extractcd", "-i", str(chd), "-o", str(bin_path.with_suffix(".cue")),
                            "-ob", str(bin_path), "-f"], check=True, stdout=subprocess.DEVNULL)
        digest = config.sha1(bin_path)
        status = "ok" if digest == info["sha1"] else f"MISMATCH (got {digest})"
        print(f"disc {n}: {bin_path} {status}")
        if digest != info["sha1"]:
            sys.exit(1)


def cmd_ls(args) -> None:
    from .disc import Disc
    d = Disc.open(config.base_bin(args.disc))
    pat = re.compile(args.pattern or ".", re.I)
    for e in d.iso.entries():
        if pat.search(e.path):
            kind = "xa " if e.is_form2 else "   "
            print(f"{e.lba:7d} {e.size:10d} {kind}{e.path}")


def cmd_unpack(args) -> None:
    """Unpack every asset into $FS7_WORK/assets (see unpack.py for the layout)."""
    from .unpack import STEPS, unpack
    discs = [int(x) for x in args.discs.split(",")]
    steps = args.only.split(",") if args.only else STEPS
    unknown = set(steps) - set(STEPS)
    if unknown:
        sys.exit(f"unknown steps {unknown}; choose from {STEPS}")
    unpack(discs=discs, steps=steps, force=args.force)


def cmd_census(args) -> None:
    """Count where words appear in field dialog (e.g. hard-coded names)."""
    from collections import Counter
    from . import text
    from .disc import Disc
    from .field import FieldDat
    d = Disc.open(config.base_bin(args.disc))
    counts = {w: Counter() for w in args.words}
    for e in d.iso.entries():
        if not (e.path.startswith("FIELD/") and e.path.endswith(".DAT")):
            continue
        try:
            f = FieldDat.from_file(d.iso.read(e))
        except ValueError:
            continue
        for s in f.strings():
            t = text.decode(s, stop_at_end=False)
            for w in args.words:
                n = len(re.findall(r"\b" + re.escape(w) + r"\b", t))
                if n:
                    counts[w][e.path[6:-4]] += n
    for w, c in counts.items():
        print(f"{w}: {sum(c.values())} uses in {len(c)} maps; top: {c.most_common(5)}")


def cmd_scenes(args) -> None:
    """Write field ids, names, warp entry points (MAPJUMPs, section 5
    gateways, walkmesh fallback) and the characters that can lead on each map
    to $FS7_WORK/scenes-discN.json."""
    from collections import Counter
    from tempfile import NamedTemporaryFile

    from . import scenes
    from .disc import Disc
    d = Disc.open(config.base_bin(args.disc))
    try:
        table = scenes.field_table(d.iso)
        fields = scenes.load_fields(d.iso, table)
        entries = scenes.harvest_entries(d.iso, table, fields)
    finally:
        d.close()
    data = {"disc": args.disc, "entry_sources": True, "fields": [
        {"id": fid, "name": info["name"], "entries": [e.as_dict() for e in entries.get(fid, [])],
         "leaders": sorted(scenes.pc_characters(fields[fid])) if fid in fields else []}
        for fid, info in sorted(table.items())]}
    path = config.WORK / f"scenes-disc{args.disc}.json"
    output = NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", delete=False)
    tmp = Path(output.name)
    try:
        with output:
            json.dump(data, output, indent=1)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    first = Counter(f["entries"][0]["kind"] for f in data["fields"] if f["entries"])
    print(f"{len(table)} fields ({len(fields)} with a script), {sum(first.values())} with entry points "
          f"(first entry from {dict(first)}) -> {path}")


def cmd_tim(args) -> None:
    from PIL import Image
    from .disc import Disc
    from .tim import Tim, scan
    d = Disc.open(config.base_bin(args.disc))
    blob = d.read(args.path)
    out = config.WORK / "extract" / "tim" / args.path.replace("/", "_")
    out.parent.mkdir(parents=True, exist_ok=True)
    found = scan(blob)
    for n, (off, t) in enumerate(found):
        rows = range(max(1, t.clut_h)) if args.all_palettes and t.clut_off is not None else [0]
        for p in rows:
            name = f"{out}-{n:03d}" + (f"-p{p}" if len(rows) > 1 else "") + ".png"
            t.to_image(p).save(name)
        print(f"{off:#08x} {t.bpp}bpp {t.width}x{t.height} clut {t.clut_w}x{t.clut_h} -> {out}-{n:03d}*.png")
    if not found:
        print("no TIM images found")


def cmd_battlemodel(args) -> None:
    """Battle models (ENEMY*/ *.LZS): list, info, export to glTF, import a glTF."""
    from .battlemodel import cli
    cli(args)


def cmd_summons(args) -> None:
    """Summons (Cameos): list, info (record + file layout), export the creature to glTF, cast headless."""
    from .summons import cli
    cli(args)


def cmd_frog(args) -> None:
    """The party's frog (the Frog status's model, Potato): info, export FF7's, record it in a battle."""
    from .partyfrog import cli
    cli(args)


def cmd_build(args) -> None:
    from .build import build_all, build_demo, check_built, image_name
    if args.demo:       # Demo: Reactor's disc 1 variant over this branch's built disc 1 (fs7.demo, docs/DEMO.md)
        from .tasks import channel
        build_demo(config.OUT / channel() / image_name(1))
        return
    discs = [args.disc] if args.disc else sorted(config.discs())
    if getattr(args, "keep_missing_movies", False):
        os.environ["FS7_MISSING_MOVIES"] = "keep"     # read by Builder.movies, here and in per-disc workers
    if args.check:      # the discs already built in out/<branch>/, taken together (T147)
        from .tasks import channel
        images = {n: config.OUT / channel() / image_name(n, args.variant) for n in sorted(config.discs())}
        missing = [str(p) for p in images.values() if not p.exists()]
        if missing:
            raise SystemExit("not built: " + ", ".join(missing))
        problems = check_built(images)
        for line in problems:
            print(line)
        if problems:
            raise SystemExit(1)
        print(f"discs {', '.join(map(str, images))}: every file they share sits at the same sector on each")
        return
    build_all(discs, variant=args.variant)


def cmd_dialog(args) -> None:
    """Find dialog and preview it in FF7's font."""
    from . import dialog, font, text
    from .disc import Disc
    d = Disc.open(config.base_bin(1))
    maps = dialog.load_maps(d)
    group_of = dialog.groups(maps)
    if args.action == "where":
        pat = re.compile(args.query, re.I)
        seen = set()
        for name, m in sorted(maps.items()):
            for i, raw in enumerate(m.strings):
                t = text.decode(raw, stop_at_end=False)
                key = (tuple(group_of[name]), i)
                if key in seen or not pat.search(t):
                    continue
                seen.add(key)
                where = dialog.shown_in(maps, group_of[name], i)
                print(f"{name} ## {i}  shown in {' '.join(where) or '?'}  (table shared by {len(group_of[name])})")
                print("   " + t.replace("\n", "\n   ")[:300])
        return
    # preview
    name = args.map.upper()
    m = maps[name]
    original = text.decode(m.strings[args.index], stop_at_end=False)
    line = args.text
    if line is None:   # the map's own file, else the file in its table group that holds the line
        line = dialog.mod_line(config.MOD / "text" / "field", group_of, name, args.index)
        line = original if line is None else line
    line = line.replace("\\n", "\n")
    from .build import replace_words
    from .check import cast_swaps
    line = replace_words(line, cast_swaps(config.MOD))   # the cast sheet's name swaps, as the build applies them
    fnt = font.Font.from_disc(d)
    names = font.party_names(config.MOD)
    pages = font.measure(fnt, line, names)
    max_w, max_lines, why = dialog.limits(maps, group_of[name], args.index,
                                          font.measure(fnt, original, font.ORIGINAL_NAMES), new_widths=pages)
    out = config.OUT / "previews"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}-{args.index}.png"
    font.render(fnt, line, names, width=max_w + dialog.WRAP if max_w else None).save(path)
    print(f"{path}\nwidest line {max(w for p in pages for w in p)}px / limit {max_w or '-'}px ({why}); "
          f"lines per page {max(len(p) for p in pages)} / {max_lines or '-'}")


def cmd_check(args) -> None:
    from .check import run
    problems, warnings = run()
    try:
        from . import disk
        warnings += disk.warnings()           # the local disk is small (T203, docs/DISK.md)
    except Exception as e:                    # never fail the gate over the report itself
        warnings.append(f"disk: could not measure the local footprint ({e})")
    for w in warnings:
        print(f"warning: {w}")
    for p in problems:
        print(f"PROBLEM: {p}")
    print(f"fs7 check: {len(problems)} problems, {len(warnings)} warnings")
    sys.exit(1 if problems else 0)


def cmd_task(args) -> None:
    from . import tasks as T
    try:
        if args.action == "list":
            board = T.board()
            for t in board.values():
                if args.all or t.status != "done":
                    mark = "ready" if T.ready(t, board) else ""
                    deps = f" (after {' '.join(t.depends)})" if t.depends and t.status == "open" else ""
                    print(f"{t.id}  {t.status:8} {mark:5} {t.meta.get('stream', ''):8} "
                          f"{t.meta.get('owner') or '-':14} {t.meta['title']}{deps}")
        elif args.action == "show":
            print(next(t for t in T.board().values() if t.id == args.id).path.read_text())
        elif args.action == "start":
            wt = T.start(args.id, args.owner)
            print(f"{args.id} claimed by {args.owner}; worktree: {wt}")
            print(f"  (.venv -> {config.scratch_for(args.id)}/venv on the local disk; docs/DISK.md)")
            print(f"next: cd {wt} && uv sync && read AGENTS.md and tasks/{args.id}-*.md")
        elif args.action == "finish":
            T.finish(args.id, args.who, args.note or "", "done", run_check=not args.no_check)
            print(f"{args.id} done and on main (its local try/play scratch is gone); remove the worktree and "
                  f"its venv with: uv run fs7 task cleanup {args.id}")
        elif args.action == "note":
            T.update(args.id, args.who, args.note, args.status)
            print(f"{args.id}: noted")
        elif args.action == "new":
            t = T.new(args.title, args.stream, args.paths, args.body or "## Goal\n\n## Done when\n- [ ] \n",
                      args.depends or "")
            print(f"created tasks/{t.path.name} ({t.id}) on main")
        elif args.action == "cleanup":
            print("removed worktrees:", ", ".join(T.cleanup(args.id)) or "none")
    except T.TaskError as e:
        sys.exit(f"fs7 task: {e}")


def cmd_disk(args) -> None:
    """What the ROM hack keeps on the local disk; --clean removes what is safe to remove."""
    from . import disk
    if args.clean or args.dry_run:
        freed = disk.clean(temp_hours=args.temp_hours, dry_run=args.dry_run)
        print(f"{'would free' if args.dry_run else 'freed'} {freed / disk.GB:.2f} GB")
    print(disk.report())
    for w in disk.warnings():
        print(f"warning: {w}")


def cmd_hwcheck(args) -> None:
    """Static PS1 hardware hazard checks (R3000A/SPU) plus optional built-disc CD-ROM/MDEC audit (T658)."""
    from . import hwcheck

    problems = hwcheck.check_code_patches(config.MOD)
    spu_p, warnings = hwcheck.check_spu_budget(config.MOD)
    problems += spu_p
    disc_report = None
    if args.image:
        base = Path(args.base) if args.base else None
        if base is None:
            m = re.search(r"disc([123])", Path(args.image).stem)
            if m and config.base_bin(int(m.group(1))).exists():
                base = config.base_bin(int(m.group(1)))
        disc_report = hwcheck.check_disc(
            Path(args.image), base=base, check_mdec=not args.no_mdec,
            log=None if args.json else print,
        )
        problems += disc_report["problems"]
        warnings += disc_report["warnings"]
    if args.json:
        print(json.dumps({"ok": not problems, "problems": problems, "warnings": warnings, "disc": disc_report}, indent=2))
    else:
        for w in warnings:
            print(f"warning: {w}")
        for p in problems:
            print(f"PROBLEM: {p}")
        print(f"hwcheck: {'ok' if not problems else f'{len(problems)} problem(s)'} ({len(warnings)} warning(s))")
    if problems:
        sys.exit(1)


def cmd_music(args) -> None:
    """List the soundtrack cues in mod/music, or render WAV/MIDI previews."""
    from . import music
    if args.action == "loudness":
        from . import audiocheck
        from .tasks import channel
        image = Path(args.image) if args.image else config.OUT / channel() / "final-seinfeld-7-disc1.bin"
        if not image.exists():
            sys.exit(f"fs7 music: no build at {image} (make build1, or --image)")
        out = Path(args.out) if args.out else config.OUT / channel() / "audio-check"
        report = audiocheck.loudness(image, out)
        print((out / "report.md").read_text())
        bad = [r["cue"] for r in report["rows"] if r["warn"]]
        if bad:
            print(f"more than 6 dB off their FF7 neighbour: {', '.join(bad)}")
        return
    if args.action in ("fetch", "samples"):
        from . import showaudio
        if args.action == "fetch":
            n = showaudio.fetch(config.MOD, config.WORK)
            print(f"{n} reference clips fetched into {showaudio.ref_dir(config.WORK)}")
            return
        from .tasks import channel
        out = Path(args.out) if args.out else config.OUT / channel() / "music-samples"
        out.mkdir(parents=True, exist_ok=True)
        for r in showaudio.recorded(config.MOD, config.WORK):
            showaudio.write_wav(out / f"{r.name}.wav", r.pcm * 0.9, r.rate)
            pitch = f"{r.measured:.2f} Hz" if r.measured else "unpitched"
            print(f"{r.name:8} {len(r.pcm) / r.rate * 1000:4.0f} ms  {pitch:>10}  loop {r.loop}  -> {out / (r.name + '.wav')}")
        return
    from .tasks import channel
    try:
        scores = music.load_all(config.MOD / "music")
    except music.ScoreError as e:
        sys.exit(f"fs7 music: {e}")
    if args.names:
        unknown = set(args.names) - {s.name for s in scores}
        if unknown:
            sys.exit(f"fs7 music: no cue {', '.join(sorted(unknown))}")
        scores = [s for s in scores if s.name in args.names]
    if args.action == "ingame":
        from . import soundtrack
        from .tasks import channel
        image = Path(args.image) if args.image else config.OUT / channel() / "final-seinfeld-7-disc1.bin"
        if not image.exists():
            sys.exit(f"fs7 music: no build at {image} (make build1, or --image)")
        from .disc import Disc
        need = soundtrack.imports_needed(config.MOD)
        songs = {}
        if need:                                     # FF7's own parts of the blended cues, from the base disc
            d = Disc.open(config.base_bin(1))
            try:
                songs = soundtrack.ff7_songs(d, need, config.WORK / "cache")
            finally:
                d.close()
        compiled = soundtrack.compiled(config.MOD, soundtrack.default_slots(), songs)
        names = [s.name for s in scores]
        out = Path(args.out) if args.out else config.OUT / channel() / "music-ingame"
        soundtrack.record_in_game(image.with_suffix(".cue"), {n: compiled[n] for n in names}, out)
        return
    if args.action == "list":
        for s in scores:
            loop = f"loop@{s.loop + 1}" if s.loop is not None else "one-shot"
            print(f"{s.name:18} {s.duration:5.1f}s {s.bars:3} bars {s.tempo[0][1]:4.0f} bpm {loop:9} "
                  f"{s.voices():2} voices  {s.use}")
        return
    out = Path(args.out) if args.out else config.OUT / channel() / "music"
    out.mkdir(parents=True, exist_ok=True)
    slot_voices: dict[int, str] = {}
    need = {tr.source[0] for s in scores for tr in s.tracks if tr.source}
    if need:                                         # FF7's own parts (import tracks) from the base disc (T588)
        from . import soundtrack
        from .disc import Disc
        if config.readable(config.base_bin(1)):
            d = Disc.open(config.base_bin(1))
            try:
                songs = soundtrack.ff7_songs(d, need, config.WORK / "cache")
            finally:
                d.close()
            scores = [soundtrack.imported(s, songs) for s in scores]
            slot_voices = {v.slot: k for k, v in soundtrack.load_voices(config.MOD).items()}
        else:
            print("fs7 music: base disc 1 not readable: the parts cues import from FF7 stay silent")
    for s in scores:
        wav = out / f"{s.name}.wav"
        music.write_wav(wav, music.render(s, passes=args.passes, slot_voices=slot_voices))
        (out / f"{s.name}.mid").write_bytes(music.to_midi(s))
        made = [wav.name, f"{s.name}.mid"]
        if args.mp3:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-codec:a", "libmp3lame",
                            "-q:a", "4", str(out / f"{s.name}.mp3")], check=True)
            made.append(f"{s.name}.mp3")
        if args.roll:
            music.piano_roll(s).save(out / f"{s.name}.png")
            made.append(f"{s.name}.png")
        print(f"{s.name}: {', '.join(made)}")
    print(f"-> {out}")


def cmd_akao(args) -> None:
    """FF7's own music sequences on the disc: list them, show where they are stored, dump one."""
    from collections import defaultdict

    from . import akao
    from .disc import Disc
    path = config.base_bin(args.disc)
    if not config.readable(path):
        sys.exit(f"fs7 akao: base disc {args.disc} not readable (make discs, or the NAS is not responding)")
    d = Disc.open(path)
    try:
        found = list(akao.find(d))
    finally:
        d.close()
    groups: dict[bytes, list] = defaultdict(list)
    for place, song in found:
        groups[song.encode()].append((place, song))
    entries = sorted(groups.values(), key=lambda g: (g[0][1].id, -len(g)))
    if args.ids:
        entries = [g for g in entries if g[0][1].id in args.ids]
        if not entries:
            sys.exit(f"fs7 akao: no song {', '.join(map(str, args.ids))} on disc {args.disc}")

    def where(p) -> str:
        return f"{p.path}{f' [{p.packing}]' if p.packing else ''} @{p.offset:#x}"

    if args.action == "list":
        print(f"{len(found)} sequences on disc {args.disc}: {len(entries)} distinct, "
              f"{len({g[0][1].id for g in entries})} song ids")
        for g in entries:
            song = g[0][1]
            lines = [song.timeline(i) for i in range(len(song.channels))]
            tempo = song.tempo()
            secs = f"{song.seconds():5.0f}s" if tempo else "    -"
            loop = "loop" if any(t.loop is not None for t in lines) else "once"
            maps = sorted({p.path.rsplit("/", 1)[-1].split(".")[0] for p, _ in g})
            more = f" +{len(maps) - 6}" if len(maps) > 6 else ""
            print(f"{song.id:3} {akao.KNOWN.get(song.id, ''):28.28} {len(song.encode()):6}B {len(song.channels):2}ch "
                  f"{(akao.bpm(tempo) if tempo else 0):4.0f}bpm {secs} {loop}  x{len(g):<3} {' '.join(maps[:6])}{more}")
    elif args.action == "where":
        for g in entries:
            print(f"song {g[0][1].id} ({len(g[0][1].encode())} bytes, {len(g)} copies)")
            for p, _ in g:
                print(f"  {where(p)}")
    else:
        for g in entries:
            print(f"; stored at {', '.join(where(p) for p, _ in g[:4])}{' ...' if len(g) > 4 else ''}")
            print(akao.dump(g[0][1]))


def cmd_movie(args) -> None:
    """FMVs: list, extract previews, prep shots for a video model, assemble, encode."""
    import json as _json
    from . import movie as mv
    from .disc import Disc
    from .tasks import channel
    if args.action == "hooks":       # where each movie plays (fs7.fieldmovie, docs/FMV.md)
        from . import fieldmovie
        data = fieldmovie.load()
        for name in [n.upper() for n in args.names] or sorted(data["movies"]):
            print(fieldmovie.summary(data, name))
        return
    if args.action == "scene":       # drive the emulator to the movie and record it (fs7.moviescene)
        from . import moviescene
        if not args.names:
            sys.exit("fs7 movie scene: name the movies to record, e.g. fs7 movie scene OPENINGE EARITHDD")
        if moviescene.main(args.names):     # one emulator for all of them (one per process: T588)
            sys.exit(1)
        return
    if args.action != "ls" and not mv.ffmpeg_available():
        sys.exit("fs7 movie: needs ffmpeg on PATH (brew install ffmpeg)")
    root = config.WORK / "movies"
    discs = [args.disc] if args.disc else [n for n in (1, 2, 3) if config.base_bin(n).exists()]
    found: dict[str, tuple[int, str]] = {}
    on: dict[str, list[int]] = {}
    for n in discs:
        d = Disc.open(config.base_bin(n))
        for path in mv.movie_paths(d):
            stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            found.setdefault(stem, (n, path))
            on.setdefault(stem, []).append(n)
        d.close()
    names = [a.upper().rsplit(".", 1)[0] for a in args.names] or sorted(found)
    unknown = [n for n in names if n not in found]
    if unknown:
        sys.exit(f"fs7 movie: no movie {', '.join(unknown)} (see fs7 movie ls)")

    def load(stem):
        n, path = found[stem]
        d = Disc.open(config.base_bin(n))
        try:
            return mv.Movie.from_disc(d, path)
        finally:
            d.close()

    if args.action == "ls":
        print(f"{'movie':10} {'discs':6} {'length':>7} {'frames':>6}  sound camera")
        total = 0.0
        for stem in names:
            m = load(stem)
            cam = sum(b - a + 1 for a, b in m.camera_ranges())
            total += m.seconds
            print(f"{stem:10} {','.join(map(str, on[stem])):6} {m.seconds:6.1f}s {len(m.frames):6}  "
                  f"{'yes  ' if m.coding is not None else 'no   '} {cam or '-'}")
        print(f"{len(names)} movies, {total / 60:.1f} minutes")
    elif args.action == "extract":
        index = {}
        for stem in names:
            out = root / stem
            if (out / "info.json").exists() and not args.force:
                index[stem] = _json.loads((out / "info.json").read_text())
                continue
            info = mv.extract(load(stem), out, on[stem])
            index[stem] = info
            print(f"{stem}: {info['frames']} frames, {len(info['shots'])} shots -> {out}")
        if not args.names:
            (root / "index.json").write_text(_json.dumps(index, indent=1) + "\n")
            mv.clean_appledouble(root)
            print(f"{len(index)} movies -> {root}/index.json")
    elif args.action == "prep":
        for stem in names:
            m = load(stem)
            rows = mv.prep(m, root / stem / "gen", mv.shots_for(m, root / stem), scale=args.scale,
                           prompts=mv.storyboard(config.MOD, stem))
            print(f"{stem}: {len(rows)} shots -> {root / stem / 'gen'}")
    elif args.action == "assemble":
        for stem in names:
            m = load(stem)
            out = Path(args.out) if args.out else root / stem / f"{stem}-new.mp4"
            res = mv.assemble(m, root / stem / "gen", out, mv.shots_for(m, root / stem))
            print(f"{stem}: generated shots {res['generated'] or 'none'}, original {res['original'] or 'none'} -> {out}")
    elif args.action == "encode":
        specs, problems = mv.load_specs(config.MOD)
        if problems:
            sys.exit("fs7 movie: " + "; ".join(problems))
        by_name = {s.name: s for s in specs}
        outdir = config.OUT / channel() / "movies"
        outdir.mkdir(parents=True, exist_ok=True)
        for stem in (names if args.names else sorted(by_name)):
            if stem not in by_name:
                sys.exit(f"fs7 movie: no mod/movies/{stem}.toml")
            m = load(stem)
            raw, stats = mv.apply_spec(m, by_name[stem], config.WORK / "cache" / "movies")
            again = mv.Movie.parse(m.name, raw)
            wav = None
            if again.coding is not None:
                wav = outdir / f"{stem}.wav"
                mv.write_wav(wav, again.pcm(), mv.xa.rate(again.coding))
            mv.write_mp4(outdir / f"{stem}.mp4", again.pictures(), m.width, m.height, wav)
            if wav:
                wav.unlink()
            print(f"{stem}: {stats} -> {outdir / (stem + '.mp4')} (as the game will show it)")


def cmd_model(args) -> None:
    if args.action == "intake":
        from .intake import cli
        sys.exit(cli(args))
    if args.action == "brief":
        from .intake import cli_brief
        sys.exit(cli_brief(args))
    from .fieldmodel.cli import run
    run(args)


def cmd_preview(args) -> None:
    """PS1-style renders, animation clips and a skin check of one model (docs/ART.md)."""
    from .preview.cli import run
    sys.exit(run(args))


def cmd_template(args) -> None:
    """Templates from FF7's originals for concept art and modelling (docs/ART.md, Templates)."""
    from .templates import cli
    sys.exit(cli(args))


def cmd_background(args) -> None:
    """Field backgrounds: list, export layered PNGs, small edits (docs/ART.md "Small background edits")."""
    from .background import run_cli
    run_cli(args)


def cmd_limits(args) -> None:
    """Every character's Snap! slots and every limit record (docs/LIMITS.md)."""
    from . import limits, text
    from .disc import Disc
    from .kernel import Kernel, decoded_texts
    from .tasks import channel
    if args.record or args.prune:
        from .snaprec import cli as record
        record(args)
        return
    path = config.base_bin(args.disc)
    if args.built or args.try_slot:
        path = config.OUT / channel() / f"final-seinfeld-7-disc{args.disc}.bin"
    if args.try_slot:
        if not path.exists():
            sys.exit(f"{path} missing: run `uv run fs7 build --disc 1` first")
        out = config.OUT / channel() / "shots" / f"snap-{args.try_slot}"
        limits.try_snap(path, args.try_slot, out, battle=args.battle or limits.FIRST_BATTLE)
        return
    d = Disc.open(path)
    try:
        k = Kernel(d.read("INIT/KERNEL.BIN"))
        names = [text.decode(s, stop_at_end=False) for s in decoded_texts(k.sections[limits.NAMES_SECTION].raw)]
        helps = [text.decode(s, stop_at_end=False) for s in decoded_texts(k.sections[limits.HELP_SECTION].raw)]
        effects = limits.effect_files(d.read("BATTLE/BATTLE.X"), d)
        print(limits.dump(limits.Base.from_disc(d, k), names, helps, effects))
    finally:
        d.close()


def cmd_scenario(args) -> None:
    """Game-logic test scenarios (tests/scenarios/*.toml, docs/TESTING.md)."""
    from .scenario import cli
    sys.exit(cli(args))


def cmd_studio(args) -> None:
    from .studio.server import main as serve
    serve(host=args.host, port=args.port, edit=True if args.edit else None, tailnet=args.tailnet)


def cmd_review(args) -> None:
    """Art review: list, show, todo, ready/wip/note/shot, coverage, export/import (docs/STUDIO.md)."""
    from .review import cli
    cli(args)


def cmd_play(args) -> None:
    from .play.server import main as serve
    serve(host=args.host, port=args.port, core=args.core)


def cmd_release(args) -> None:
    from .release import main as release
    argv = (["--list"] if args.list else []) + (["--keep-src"] if args.keep_src else []) + \
        (["--no-quick"] if args.no_quick else []) + (["--force"] if args.force else []) + \
        (["--gh-pages"] if args.gh_pages else []) + \
        (["--gh-pages-remote", args.gh_pages_remote] if args.gh_pages_remote else []) + \
        (["--version", args.version] if args.version else []) + \
        (["--commit", args.commit] if args.commit else [])
    raise SystemExit(release(argv))


def cmd_ghpages(args) -> None:
    from .play.ghpages.publish import main as ghpages
    argv = (["--release", args.release] if args.release else []) + \
        (["--remote", args.remote] if args.remote else []) + \
        (["--branch", args.branch] if args.branch else []) + \
        (["--stage", args.stage] if args.stage else []) + \
        (["--no-verify"] if args.no_verify else []) + \
        (["--no-push"] if args.no_push else [])
    raise SystemExit(ghpages(argv))


def cmd_patches(args) -> None:
    from .patches import main as patches
    argv = (["--build", args.build] if args.build else []) + (["--release", args.release] if args.release else []) + \
        (["--out", args.out] if args.out else []) + (["--no-verify"] if args.no_verify else [])
    raise SystemExit(patches(argv))


def cmd_player(args) -> None:
    from .play.player.server import main as serve
    serve(host=args.host, port=args.port, releases_dir=args.releases)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="fs7", description="Final Seinfeld 7 tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, disc_default=1):
        s = sub.add_parser(name, help=help)
        s.add_argument("--disc", type=int, default=disc_default)
        s.set_defaults(fn=fn)
        return s

    add("discs", cmd_discs, "extract and verify base disc images", disc_default=0)
    s = add("ls", cmd_ls, "list files on a base disc")
    s.add_argument("pattern", nargs="?")
    s = sub.add_parser("unpack", help="unpack all assets into $FS7_WORK/assets")
    s.add_argument("--discs", default="1,2,3")
    s.add_argument("--only", help="comma list of steps: raw,decoded,images,fields,text")
    s.add_argument("--force", action="store_true", help="rewrite existing outputs")
    s.set_defaults(fn=cmd_unpack)
    s = add("census", cmd_census, "count words across all dialog")
    s.add_argument("words", nargs="+")
    add("scenes", cmd_scenes, "list fields and warp entry points")
    s = add("tim", cmd_tim, "export TIM images found in a file")
    s.add_argument("path")
    s.add_argument("--all-palettes", action="store_true")
    s = add("battlemodel", cmd_battlemodel, "battle models: list, info, export/import glTF (docs/FORMATS.md)")
    s.add_argument("action", choices=["list", "info", "export", "import", "try"])
    s.add_argument("names", nargs="*", help="models: CLOUD, ENEMY016 or 16")
    s.add_argument("--out", help="export: folder (default work/extract/battle/<NAME>); import: write the .LZS; "
                                 "try: folder (default out/<branch>/try/battle-<NAME>)")
    s.add_argument("--weapon", type=int, default=0, help="export: which weapon model to include")
    s.add_argument("--glb", action="store_true", help="export: one .glb instead of .gltf + .bin + PNGs")
    s.add_argument("--gltf", help="import/try: glTF to read (default mod/models/battle/<NAME>/)")
    s.add_argument("--image", help="try: the build to patch into (default: the newest build in out/)")
    s.add_argument("--battle", type=int, help="try: battle id (default: 300 for party models, else the first "
                                              "formation with the enemy)")
    s.add_argument("--no-compare", action="store_true", help="try: skip the run on the unpatched build")
    s = add("summons", cmd_summons, "summons (Cameos): list, info, export creature models, cast, try a creature "
            "glTF in game, record a Cameo next to FF7's (docs/SUMMONS.md)")
    s.add_argument("action", choices=["list", "info", "export", "cast", "try", "record"])
    s.add_argument("names", nargs="*", help="FF7 name, Cameo name or 0-15 (shiva, Sacamano, 8)")
    s.add_argument("--out", help="export: folder (default work/extract/summons/<summon>); "
                                 "cast: shots folder (default out/<branch>/shots/summons); "
                                 "try: folder (default out/<branch>/try/summon-<KEY>); "
                                 "record: folder (default out/<branch>/cameos; one sub-folder per Cameo)")
    s.add_argument("--image", help="cast: disc image (.cue) to boot headless; try, record: the build to patch into "
                                   "(default: the newest build in out/)")
    s.add_argument("--gltf", help="try, record: the creature glTF (default: the one mod/summons/ names)")
    s.add_argument("--file", help="try, record: which creature file of the summon (ODIN1.BIN; default the first)")
    s.add_argument("--no-compare", action="store_true", help="try: skip the run on the unpatched build; "
                                                             "record: skip FF7's cast")
    s.add_argument("--frames", type=int, default=None, help="cast: frames to watch after casting (3600); "
                                                            "try: frames recorded after the confirm (1500); "
                                                            "record: the same (1800, more for the long summons)")
    s.add_argument("--every", type=int, default=120, help="cast: contact-sheet interval")
    s.add_argument("--keep", default="", help="cast: comma list of frames to save in full")
    s.add_argument("--files", action="store_true", help="cast: look for the summon's files in RAM")
    s.add_argument("--battle", type=int, default=None, help="record: the formation to cast in (default 324, the Guard "
                                                              "Scorpion; 300 = two MPs, for effects Death-immune enemies never get)")
    s.add_argument("--prune", action="store_true", help="record: first delete task branches' recordings of Cameos that "
                                                         "have a newer one on main")
    s.add_argument("--moments", default="", help="record: seconds after the confirm for the side-by-side stills "
                                                 "(8,11.5,16; default the Cameo's own, else where the casts differ most)")
    s = add("frog", cmd_frog, "the party's frog, the model of the Frog status (Potato; inside BATTLE.X): info, "
            "export FF7's to glTF, record the condition in a battle next to FF7's (docs/FORMATS.md)")
    s.add_argument("action", choices=["info", "export", "record"])
    s.add_argument("--out", help="export: folder (default work/extract/battle/FROG); "
                                 "record: folder (default out/<branch>/potato)")
    s.add_argument("--glb", action="store_true", help="export: one .glb instead of .gltf + .bin")
    s.add_argument("--image", help="record: the build to patch into (default: the newest build in out/)")
    s.add_argument("--gltf", help="record: the glTF (default mod/models/frog/)")
    s.add_argument("--no-compare", action="store_true", help="record: skip FF7's side")
    s = add("build", cmd_build, "build patched disc image(s)", disc_default=0)
    s.add_argument("--variant", default="normal", help="normal | debug-room | warp:<field id>[:<entry>] | naming:<0-8>")
    s.add_argument("--check", action="store_true",
                   help="don't build: check that the three built discs put every file they share at the same sector")
    s.add_argument("--demo", action="store_true",
                   help="Demo: Reactor's disc: this branch's built disc 1 + mod/demo's field edits -> out/demo/ (main) or out/<branch>/demo/")
    s.add_argument("--keep-missing-movies", action="store_true",
                   help="a movie whose re-made render isn't under $FS7_WORK keeps FF7's own (default: stop)")
    s = add("dialog", cmd_dialog, "find dialog (where) or render it in FF7's font (preview)")
    s.add_argument("action", choices=["where", "preview"])
    s.add_argument("query", nargs="?", help="where: regex to search for")
    s.add_argument("--map", help="preview: map name, e.g. MD1STIN")
    s.add_argument("--index", type=int, help="preview: string index")
    s.add_argument("--text", help="preview: text to render instead of the mod/original line (\\n = newline)")
    s = sub.add_parser("check", help="lint mod sources, art and the task board (fast)")
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("disk", help="what the ROM hack keeps on the local disk (cap FS7_LOCAL_CAP_GB; docs/DISK.md)")
    s.add_argument("--clean", action="store_true", help="remove orphaned task scratch, fs7 temp folders no "
                                                        "process uses, cached bases beyond FS7_TRY_BASES")
    s.add_argument("--dry-run", action="store_true", help="--clean, but only say what would go")
    s.add_argument("--temp-hours", type=float, default=6.0, help="--clean: temp folders untouched this long")
    s.set_defaults(fn=cmd_disk)
    s = sub.add_parser("task", help="task board: list, show, start, finish, note, new, cleanup")
    s.add_argument("action", choices=["list", "show", "start", "finish", "note", "new", "cleanup"])
    s.add_argument("id", nargs="?")
    s.add_argument("--owner", help="start: who is claiming (agent or session name)")
    s.add_argument("--who", default="agent", help="finish/note: who is writing")
    s.add_argument("--note", help="finish/note: text for the task's notes log")
    s.add_argument("--status", choices=["open", "claimed", "done", "blocked"], help="note: also set status")
    s.add_argument("--no-check", action="store_true", help="finish: skip make check (avoid)")
    s.add_argument("--all", action="store_true", help="list: include done tasks")
    s.add_argument("--title")
    s.add_argument("--stream", choices=["tools", "play", "writing", "art"])
    s.add_argument("--paths", default="")
    s.add_argument("--depends")
    s.add_argument("--body")
    s.set_defaults(fn=cmd_task)
    s = sub.add_parser("music", help="soundtrack cues in mod/music: list, render previews, hear them in game")
    s.add_argument("action", choices=["list", "render", "ingame", "fetch", "samples", "loudness"],
                   help="ingame: play cues through the game's sound driver in a build, record WAVs")
    s.add_argument("names", nargs="*", help="cue names (default: all)")
    s.add_argument("--image", help="ingame: the built disc image (default: out/<branch>/final-seinfeld-7-disc1.bin)")
    s.add_argument("--out", help="output folder (default: out/<branch>/music)")
    s.add_argument("--passes", type=int, default=2, help="render: times through a looping cue")
    s.add_argument("--mp3", action="store_true", help="render: also write MP3 (ffmpeg)")
    s.add_argument("--roll", action="store_true", help="render: also write a piano-roll PNG")
    s.set_defaults(fn=cmd_music)
    s = sub.add_parser("akao", help="FF7's music sequences on the disc: list, where, dump (docs/MUSIC.md)")
    s.add_argument("action", choices=["list", "where", "dump"])
    s.add_argument("ids", nargs="*", type=int, help="song ids (default: all)")
    s.add_argument("--disc", type=int, default=1)
    s.set_defaults(fn=cmd_akao)
    s = sub.add_parser("movie", help="FMVs: ls, extract, prep/assemble shots for a video model, encode; "
                                     "hooks (where each plays), scene (record it in game) (docs/FMV.md)")
    s.add_argument("action", choices=["ls", "extract", "prep", "assemble", "encode", "hooks", "scene"])
    s.add_argument("names", nargs="*", help="movie names, e.g. ONTRAIN (default: all)")
    s.add_argument("--disc", type=int, default=0, help="only this disc (default: every disc present)")
    s.add_argument("--force", action="store_true", help="extract: redo existing outputs")
    s.add_argument("--scale", type=int, default=2, help="prep: layout upscale factor")
    s.add_argument("--out", help="assemble: output video (default: $FS7_WORK/movies/<NAME>/<NAME>-new.mp4)")
    s.set_defaults(fn=cmd_movie)
    from .previs.cli import add_parser as add_previs   # fs7 previs (docs/FMV.md "Previs")
    add_previs(sub)
    from .cine.cli import add_parser as add_cine   # fs7 cine (docs/FMV.md "Cine")
    add_cine(sub)
    from .concept.cli import add_parser as add_concept   # fs7 concept (docs/ART.md "Generating concept art")
    add_concept(sub)
    from .ideas import add_parser as add_ideas   # fs7 ideas (docs/STUDIO.md "Ideas")
    add_ideas(sub)
    s = sub.add_parser("model", help="field models (BCX/BSX) <-> glTF: ls, export, import, try; intake: any "
                       "model made outside (GLB/glTF/FBX/OBJ) into the game (docs/MODELS.md)")
    s.add_argument("action", choices=["ls", "export", "import", "try", "intake", "brief"])
    s.add_argument("names", nargs="*", help="CLOUD (a party BCX), MD1STIN (a map's models), MD1STIN-03, "
                   "or party (default); import: glTF files named like that (default: mod/models/field); "
                   "try: one model name; intake: the file; brief: the asset (jerry/battle/CLOUD)")
    s.add_argument("--as", dest="as_", metavar="ASSET", help="intake: the board asset it replaces "
                   "(jerry/battle/CLOUD, jerry/field/CLOUD, summon/choco-mog) or a template key (battle-CLOUD)")
    s.add_argument("--file", help="intake: a summon's creature file (ODIN1.BIN; default its first)")
    s.add_argument("--rig", help="intake: the rig spec (mod/rigs) whose proxy is the transfer reference "
                   "(default: the model's chosen one)")
    s.add_argument("--bones", help="intake: TOML table {input bone name = FF7 bone number} for its own skeleton")
    s.add_argument("--up", choices=["y", "z", "-z", "x", "-x", "-y"], help="intake: the file's up axis "
                   "(default: found by overlap when it has no skeleton)")
    s.add_argument("--yaw", type=float, help="intake: turn it this many degrees about up (default: found)")
    s.add_argument("--scale", type=float, help="intake: scale factor (default: fitted to the starter's height)")
    s.add_argument("--max-polys", type=int, help="intake: polygon budget (default: the kind's, docs/MODELS.md)")
    s.add_argument("--textures", choices=["auto", "colours", "atlas"], default="auto",
                   help="intake: battle/summon textures: atlas the detailed parts (auto), all, or none")
    s.add_argument("--repose", choices=["auto", "always", "never"], default="auto",
                   help="intake: turn parts onto FF7's joints when the pose differs (auto)")
    s.add_argument("--proportions", choices=["auto", "file", "keep"], default="auto",
                   help="intake: bone lengths (battle, summon, field): a starter skeleton's (auto), also a "
                   "humanoid skeleton's (file), or FF7's (keep)")
    s.add_argument("--no-install", action="store_true", help="intake: check only; don't write into mod/")
    s.add_argument("--no-try", action="store_true", help="intake: skip the emulator")
    s.add_argument("--no-submit", action="store_true", help="intake: don't submit to the board's WIP stage")
    s.add_argument("--no-clips", action="store_true", help="intake: preview without animation clips")
    s.add_argument("--who", default="intake", help="intake: who submits (the board's event author)")
    s.add_argument("--note", help="intake: the note on the board submission")
    s.add_argument("--json", action="store_true", help="brief: as JSON (for a script or an agent prompt)")
    s.add_argument("--disc", type=int, default=1)
    s.add_argument("--image", help="read this disc image instead of the base disc (e.g. a build); "
                                   "try: the build to patch into (default: the newest build in out/)")
    s.add_argument("--out", help="export/import: folder (default: out/<branch>/models/field); "
                                 "try: folder (default out/<branch>/try/field-<NAME>)")
    s.add_argument("--gltf", help="try: the edited glTF (default mod/models/field/<NAME>.glb)")
    s.add_argument("--map", help="try: map to walk on (default MD1_1; a MAP-NN model: its map)")
    s.add_argument("--no-compare", action="store_true", help="try: skip the run on the unpatched build")
    s.add_argument("--format", choices=["glb", "gltf"], default="glb", help="export: .glb, or .gltf with .bin/.png")
    s.add_argument("--verbose", action="store_true", help="import: list every file written (a party model with new "
                   "bone lengths changes hundreds of maps)")
    s.set_defaults(fn=cmd_model)
    s = sub.add_parser("preview", help="render a field/battle/summon model PS1-style: turntable, every animation, "
                       "stats, skin check of a mod glTF (docs/ART.md)")
    s.add_argument("kind", choices=["field", "battle", "summon"])
    s.add_argument("name", help="field: CLOUD, MD1STIN-03; battle: CLOUD, ENEMY016, 16; summon: kujata, Sacamano")
    s.add_argument("--gltf", help="the edited glTF (default: mod/models/<kind>/<NAME>, if there)")
    s.add_argument("--no-mod", action="store_true", help="ignore mod/models: show the original only")
    s.add_argument("--image", help="read the mod version from this built disc image instead")
    s.add_argument("--disc", type=int, default=1)
    s.add_argument("--out", help="folder (default out/<branch>/preview/<kind>-<NAME>)")
    s.add_argument("--anims", default="own", help="clips for: own (default), all, none, map:<MAP> (field: add that "
                   "map's animations), or a list (0,3,5-7)")
    s.add_argument("--weapon", type=int, default=0, help="battle: weapon model to show (-1: none)")
    s.add_argument("--file", help="summon: which creature file (ODIN1.BIN)")
    s.add_argument("--views", type=int, default=8, help="turntable views")
    s.add_argument("--yaw", type=float, default=30.0, help="clip camera angle (0 = front)")
    s.add_argument("--scale", type=int, default=2, help="clip pixel scale")
    s.add_argument("--mp4", action="store_true", help="also write MP4 clips (ffmpeg)")
    s.add_argument("--no-clips", action="store_true", help="contact sheets only")
    s.add_argument("--check-only", action="store_true", help="just the skin check, as text (exit 1 on errors)")
    s.set_defaults(fn=cmd_preview)
    s = sub.add_parser("template", help="templates from FF7's originals (turnarounds, key poses, UV, Blender "
                       "starter, portraits, movie shots) into $FS7_WORK/templates (docs/ART.md)")
    s.add_argument("names", nargs="*", help="battle-CLOUD (a key), CLOUD, jerry (a cast member), shiva, EARITHDD, "
                   "jerry/battle/*")
    s.add_argument("--all-in-scope", action="store_true", help="every template on the review board (skips ones "
                   "already made by this version; --force redoes them)")
    s.add_argument("--kind", help="only these kinds: field,battle,summon,portrait,naming,movie")
    s.add_argument("--force", action="store_true", help="--all-in-scope: regenerate up-to-date templates too")
    s.add_argument("--out", help="write under this folder instead of $FS7_WORK/templates")
    s.add_argument("--disc", type=int, default=1)
    s.add_argument("--quiet", action="store_true", help="only the totals")
    s.add_argument("--jobs", type=int, default=1, help="processes (the bulk run: 4 takes ~1/3 of the time)")
    s.set_defaults(fn=cmd_template)
    s = sub.add_parser("background", help="field backgrounds: ls, export layered PNGs; small edits (logos, signs, "
                       "lettering) from mod/backgrounds: preview offline, try in the emulator (docs/ART.md)")
    s.add_argument("action", choices=["ls", "export", "preview", "try", "decal"])
    s.add_argument("names", nargs="*", help="maps, e.g. MD8_1 or 'MD1*' (preview default: every mod/backgrounds map)")
    s.add_argument("--disc", type=int, default=1)
    s.add_argument("--image", help="read this disc image instead of the base disc (try: the build to patch into, "
                                   "default the newest build in out/)")
    s.add_argument("--out", help="export: folder (default $FS7_WORK/extract/backgrounds); preview: folder (default "
                                 "out/<branch>/backgrounds); try: folder (default out/<branch>/try/background-<MAP>)")
    s.add_argument("--painted", help="decal: the exported plane PNG you painted on")
    s.add_argument("--plane", default="layer0", help="decal: which plane it is (default layer0)")
    s.add_argument("--name", help="decal: name of the decal PNG in mod/backgrounds/<MAP>/")
    s.add_argument("--settle", type=int, default=240, help="try: frames after the warp before the shot")
    s.add_argument("--entry", type=int, default=0, help="try: which of the map's entry points to warp to "
                   "(0 = the first; fs7 scenes lists them in $FS7_WORK/scenes-disc1.json)")
    s.set_defaults(fn=cmd_background)
    s = add("limits", cmd_limits, "list Snap! slots and limit records (base disc, or --built)")
    s.add_argument("--built", action="store_true", help="read this branch's built disc instead")
    s.add_argument("--try", dest="try_slot", metavar="SLOT",
                   help="headless: use Jerry's Snap! in SLOT (e.g. 1-3) in a battle on the built disc; "
                        "shots in out/<branch>/shots/snap-SLOT/")
    s.add_argument("--battle", type=int, help="--try / --record: battle id (scene x 4 + formation; "
                   "--try: 300, two MPs; --record: 324, the Guard Scorpion)")
    s.add_argument("--record", nargs="+", metavar=("WHO", "SLOT"),
                   help="record a party member's Snap!s in the engine, FF7's next to the mod's (jerry 1-1 2-2; "
                        "no slot: every slot they have): out/<branch>/snaps/<who>-<slot>/, the studio's Snaps tab")
    s.add_argument("--image", help="--record: the build to patch (default: this branch's, else main's)")
    s.add_argument("--out", help="--record: write here instead (one folder per Snap!)")
    s.add_argument("--no-compare", action="store_true", help="--record: skip FF7's take")
    s.add_argument("--moments", help="--record: seconds after the confirm for the side-by-side stills (2.4,5.1)")
    s.add_argument("--party-slot", type=int, choices=(0, 1, 2), default=0,
                   help="--record: the caster's party slot (1, 2: Jerry/George/Elaine fill the places before it; "
                        "folder <who>-<slot>-p1)")
    s.add_argument("--prune", action="store_true", help="--record: drop task branches' recordings main has newer")
    s = sub.add_parser("scenario", help="game-logic test scenarios: list, check, run (docs/TESTING.md)")
    s.add_argument("action", choices=["list", "check", "run"])
    s.add_argument("names", nargs="*", help="scenario names in tests/scenarios/ or .toml paths (default: all)")
    s.add_argument("--image", help="run: disc image (.cue; default out/<branch>/final-seinfeld-7-disc1.cue)")
    s.add_argument("--case", action="append", help="run: only this case (repeatable), e.g. --case shiva")
    s.add_argument("--out", help="run: report folder (default out/<branch>/scenarios)")
    s.add_argument("--timeout", type=float, metavar="SECONDS",
                   help="run: every case's wall-clock limit (default: the file's or case's timeout, else 900)")
    s.add_argument("--in-process", action="store_true",
                   help="run: cases in this process, not a worker (a hang inside the core then blocks the run)")
    s.add_argument("--jobs", "-j", type=int, default=1, metavar="N",
                   help="run: N emulator workers side by side (default 1; make scenarios uses SCENARIO_JOBS)")
    s.set_defaults(fn=cmd_scenario)
    s = sub.add_parser("studio", help="web viewers/editors (dialog, battle, text, images, maps, builds), "
                                      "3D model viewer and the art review board")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8472)
    s.add_argument("--edit", action="store_true", help="allow edits outside a task worktree (personal clones)")
    s.add_argument("--tailnet", action="store_true",
                   help="also publish it on the tailnet (tailscale serve https :PORT) until it stops")
    s.set_defaults(fn=cmd_studio)
    s = sub.add_parser("review", help="art review board: list, show, todo, ready, wip, note, shot, approve, "
                                      "changes, agent-pick, coverage, export, import, verify (docs/STUDIO.md)")
    s.add_argument("action", choices=["list", "show", "todo", "ready", "wip", "note", "shot", "approve", "changes",
                                      "agent-pick", "coverage", "export", "import", "verify"])
    s.add_argument("ids", nargs="*", help="asset ids, globs (jerry/*) or words; shot: ASSET PNG; "
                                          "agent-pick: candidate ids")
    s.add_argument("--bulk", action="store_true", help="approve: every asset the filters list (ids/globs, --stage, "
                                                       "--status, --group, --priority), one approval per stage")
    s.add_argument("--dry-run", action="store_true", help="approve --bulk: only list what would be approved")
    s.add_argument("--who", help="who is writing (your session name; Mikola for approvals)")
    s.add_argument("--note", help="text for a note, or with ready/wip/approve/changes")
    s.add_argument("--reply", help="note: event id to reply to (threads)")
    s.add_argument("--status", help="list: comma list of statuses (original,wip,ready,approved,changes,stale)")
    s.add_argument("--group", choices=["characters", "bosses", "summons", "movies", "portraits", "ui", "music"])
    s.add_argument("--priority", help="list: P1, P2 or P3")
    s.add_argument("--shots", action="store_true", help="list: include movie shots that are still original")
    s.add_argument("--all", action="store_true", help="coverage: list every original asset, movie shots too; "
                                                      "list: subjects without concept sheets too")
    s.add_argument("--json", action="store_true", help="list/coverage/verify: JSON")
    s.add_argument("--file", help="export/import: JSONL file (default mod/review.jsonl)")
    s.add_argument("--stage", help="pipeline stage for ready/wip/approve/changes/note/todo/list (concept, template, "
                                   "wip, final, ingame; storyboard, keyframe, layout, encoded; reference, score, "
                                   "render for music); default: the main stage (final; a shot's layout; a cue's "
                                   "render), note: the asset's current stage")
    s.add_argument("--fresh", action="store_true", help="verify: render again instead of using cached previews")
    s.add_argument("--jobs", type=int, help="verify: parallel renders (default 4)")
    s.set_defaults(fn=cmd_review)
    s = sub.add_parser("play", help="run the streaming play/debug server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8470)
    s.add_argument("--core", help="libretro core (default: build/cores/pcsx_rearmed_libretro.dylib)")
    s.set_defaults(fn=cmd_play)
    s = sub.add_parser("player", help="serve the release player (the game runs in the browser; docs/PLAY.md)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8473)
    s.add_argument("--releases", help="folder of releases (default out/release/)")
    s.set_defaults(fn=cmd_player)
    s = sub.add_parser("release", help="build the release: all three discs of main as CHD + m3u, manifest, changelog "
                                       "-> out/release/<version>/ (fs7.release)")
    s.add_argument("--version", help="default: the next 0.N.0")
    s.add_argument("--commit", help="default: origin/main")
    s.add_argument("--keep-src", action="store_true", help="keep the source worktree and out/release-src/")
    s.add_argument("--no-quick", action="store_true", help="skip the quick-start states")
    s.add_argument("--list", action="store_true", help="list the releases")
    s.add_argument("--force", action="store_true", help="build even if the latest release is already this commit")
    s.add_argument("--gh-pages", action="store_true", help="also sync the release to the GitHub Pages gh-pages branch")
    s.add_argument("--gh-pages-remote", help="override the gh-pages git remote URL")
    s.set_defaults(fn=cmd_release)
    s = sub.add_parser("ghpages", help="package and push a standalone WASM player on the orphan gh-pages branch "
                                       "(fs7.play.ghpages, docs/PLAY.md)")
    s.add_argument("--release", default="latest", help="release version under out/release/, 'latest', or release folder path")
    s.add_argument("--remote", help="target git remote URL (default: $FS7_GHPAGES_REMOTE or mikolalysenko/final-seinfeld-7)")
    s.add_argument("--branch", default="gh-pages", help="target branch (default: gh-pages)")
    s.add_argument("--stage", help="staging folder (default: out/gh-pages-stage)")
    s.add_argument("--no-verify", action="store_true", help="skip bit-exact SHA-1 reconstruction check")
    s.add_argument("--no-push", action="store_true", help="stage and commit locally without pushing")
    s.set_defaults(fn=cmd_ghpages)
    s = sub.add_parser("patches", help="xdelta patches from the base discs to a build or release, checksums, player "
                                       "guide -> <build>/patches/ (fs7.patches, docs/PATCHING.md)")
    s.add_argument("--build", help="build channel under out/ (default: this branch's)")
    s.add_argument("--release", help="a release version, or 'latest' (patches from its CHDs)")
    s.add_argument("--out", help="output folder (default: <build or release>/patches)")
    s.add_argument("--no-verify", action="store_true", help="skip applying each patch to its base disc")
    s.set_defaults(fn=cmd_patches)
    s = sub.add_parser("hwcheck", help="PS1 real-hardware checks: R3000A MIPS hazards, SPU budget, and optional "
                                       "built-disc CD-ROM ECC/MSF/CD-R/MDEC audit (fs7.hwcheck)")
    s.add_argument("image", nargs="?", help="optional built .bin/.cue disc image to audit")
    s.add_argument("--base", help="base retail .bin image for changed-sector ECC and MDEC diffing (auto-detected)")
    s.add_argument("--no-mdec", action="store_true", help="skip decoding MDEC frames of changed movies")
    s.add_argument("--json", action="store_true", help="emit JSON report")
    s.set_defaults(fn=cmd_hwcheck)
    args = p.parse_args(argv)
    config.purge_appledouble()   # a checkout on the NAS: drop macOS's ._ files before anything globs mod/
    args.fn(args)


if __name__ == "__main__":
    main()

"""`fs7 concept`: the concept-art runner (docs/ART.md "Generating concept art")."""

from __future__ import annotations

import sys
from pathlib import Path

from . import models, run, store
from .brief import load_all, resolve
from .guard import GuardError, lint_prompt
from .prompt import DIRECTIONS, FrameError
from .refs import Ref


def add_parser(sub) -> None:
    s = sub.add_parser("concept", help="concept art from the briefs with an image model: gen, list, show, submit, "
                                       "pick, discard, sheet, spend, briefs (docs/ART.md)")
    s.add_argument("action", choices=["gen", "list", "show", "submit", "pick", "agent-pick", "discard", "restore",
                                      "supersede", "sheet", "compare", "check", "spend", "briefs"])
    s.add_argument("ids", nargs="*", help="gen: brief ids, globs (CA-6*) or .toml paths; show/submit/pick/discard: "
                                          "candidate ids (CA-10-jerry/r1/v2); list/sheet: brief or subject "
                                          "(globs)")
    s.add_argument("--briefs", action="append", default=[], help="extra folder of brief TOMLs (before "
                                                                 "mod/concept/briefs)")
    s.add_argument("--variants", type=int, default=2, help="gen: candidates per brief (default 2)")
    s.add_argument("--model", default="openai", choices=["openai", "codex", "local"],
                   help="gen: image model backend (default openai)")
    s.add_argument("--model-id", help=f"gen: model id (default {models.MODEL}; local: {models.LOCAL_MODEL})")
    s.add_argument("--direction", choices=sorted(DIRECTIONS), help="gen: style direction (docs/ART.md)")
    s.add_argument("--quality", default="medium", help="gen: low, medium (default), high")
    s.add_argument("--size", help="gen: WxH (default per kind, e.g. 1536x1024)")
    s.add_argument("--ref", action="append", default=[], metavar="PATH=ROLE",
                   help="gen: an extra reference image and what to take from it")
    s.add_argument("--ref-candidate", action="append", default=[], metavar="ID=ROLE",
                   help="gen: a candidate image as a reference (character design to match)")
    s.add_argument("--add", default="", help="gen: one more line for the prompt (a correction after review)")
    s.add_argument("--jobs", type=int, default=3, help="gen: calls in parallel (default 3)")
    s.add_argument("--pass", dest="pass_name", default=run.DEFAULT_PASS, help="gen: budget pass name")
    s.add_argument("--cap-images", type=int, default=run.CAP_IMAGES, help="gen: stop at this many images per pass")
    s.add_argument("--cap-usd", type=float, default=run.CAP_USD, help="gen: stop before this much spend per pass")
    s.add_argument("--dry-run", action="store_true", help="gen: print prompts and references, call nothing")
    s.add_argument("--last", action="store_true",
                   help="gen: keyframes restyle the shot's last frame (the brief's cast_last, frame_last) into "
                        "candidates for key_last.png; long and loop shots only (docs/FMV.md, docs/ART.md)")
    s.add_argument("--trait-only", action="store_true",
                   help="gen: describe people by traits only (no show or character names); the runner falls back to "
                        "this by itself when the API refuses a named prompt")
    s.add_argument("--round", type=int, help="compare: the new round (default the newest); supersede: the round "
                                             "to mark (with --by)")
    s.add_argument("--by", type=int, help="supersede: the round that replaces it (0 clears the mark)")
    s.add_argument("--auto", action="store_true", help="supersede: mark every trait-only or direction b/c round older "
                                                       "than a brief's newest named direction-a round")
    s.add_argument("--old-round", type=int, help="compare: the round to show beside it (default the newest earlier "
                                                 "one in the same direction)")
    s.add_argument("--force", action="store_true", help="gen: briefs on hold or kept as FF7 too")
    s.add_argument("--from-board", action="store_true", help="pick: the picks made on the review board")
    s.add_argument("--no-ready", action="store_true", help="submit/pick: export only, don't mark the stage ready")
    s.add_argument("--reason", help="discard: why (likeness, branding, broken, off-brief)")
    s.add_argument("--who", default="claude-conceptgen", help="submit/pick: who marks it ready")
    s.add_argument("--note", default="", help="submit/pick: note on the ready status")
    s.add_argument("--out", help="sheet: PNG path (default $FS7_WORK/art/_sheets/<pattern>.png); compare: a folder "
                                 "(default $FS7_WORK/art/_sheets/compare/)")
    s.add_argument("--json", action="store_true", help="list/spend: JSON")
    s.set_defaults(fn=lambda args: sys.exit(main(args)))


def _refs(args) -> list[Ref]:
    out = []
    for spec in args.ref:
        path, _, role = spec.partition("=")
        out.append(Ref(Path(path).expanduser().resolve(), role or "reference image"))
    for spec in args.ref_candidate:
        cid, _, role = spec.partition("=")
        out.append(Ref(store.image_path(store.find(cid)), role or "character design to match exactly", (cid,)))
    return out


def main(args) -> int:
    dirs = [Path(d).expanduser() for d in args.briefs]
    a = args.action
    try:
        if a == "briefs":
            import tempfile
            with tempfile.TemporaryDirectory(prefix="fs7-briefs-") as tmp:   # a listing writes nothing to the NAS
                for b in load_all(dirs).values():
                    try:
                        run.prepare(b, args.direction, None, None, dirs, ref_folder=Path(tmp),
                                    names=not args.trait_only)
                        status = "ok"
                    except (GuardError, FrameError) as e:
                        status = str(e)
                    print(f"{b.id:28} {b.kind:9} {store.board_asset(b):26} "
                          f"{'HOLD ' + b.hold if b.hold else 'KEEP FF7' if b.keep_ff7 else status}")
            return 0
        if a == "gen":
            if not args.ids:
                print("gen: which briefs? (fs7 concept briefs)", file=sys.stderr)
                return 2
            bs = resolve(args.ids, dirs)
            caps = run.Caps(args.pass_name, args.cap_images, args.cap_usd)
            made = run.gen(bs, args.variants, args.model, args.model_id, args.direction, args.quality, args.size,
                           _refs(args), caps, args.jobs, args.dry_run, args.force, dirs, add=args.add,
                           names=not args.trait_only, last=args.last)
            return 0 if made or args.dry_run else 1
        if a == "list":
            rows = store.records(args.ids[0] if args.ids else None)
            if args.json:
                run.print_json([{k: v for k, v in r.items() if k != "_dir"} for r in rows])
                return 0
            for r in rows:
                print(f"{r['id']:30} {r.get('asset', ''):22} {r.get('direction') or '-':2} {r['model']:24} "
                      f"{r.get('quality', ''):6} US${(r.get('cost_usd') or 0):.3f} {r.get('status', ''):10} "
                      f"{'superseded ' if r.get('superseded') else ''}{r.get('exported') or ''}")
            print(f"{len(rows)} candidates")
            return 0
        if a == "show":
            for cid in args.ids:
                print(run.describe(store.find(cid)))
            return 0
        if a in ("submit", "pick"):
            final = a == "pick"
            ids = run.board_picks() if args.from_board else args.ids
            if not ids:
                print("nothing to export" + (" (no new picks on the board)" if args.from_board else ""))
                return 0
            done = run.export(ids, final)
            if not args.no_ready:
                run.mark_ready(sorted(done), args.who, args.note or ("pick" if final else "concept candidates"))
            return 0
        if a == "agent-pick":
            if not args.ids or not args.note:
                print("agent-pick: candidate ids and --note 'the one-line reason', please", file=sys.stderr)
                return 2
            run.agent_pick([(c, args.note) for c in args.ids], args.who)
            return 0
        if a == "supersede":
            if args.auto:
                bs = resolve(args.ids, dirs) if args.ids else list(load_all(dirs).values())
                done = run.supersede_auto(bs, args.who, args.dry_run)
                print(f"{len(done)} rounds {'to mark' if args.dry_run else 'marked'} superseded")
                return 0
            if len(args.ids) != 1 or args.round is None or args.by is None or (args.by and not args.reason):
                print("supersede: BRIEF --round N --by M --reason '...' (or --auto)", file=sys.stderr)
                return 2
            n = store.supersede(args.ids[0], args.round, args.by or None, args.reason or "", args.who)
            print(f"{args.ids[0]} r{args.round:02d}: {'superseded by r%02d' % args.by if args.by else 'live again'} "
                  f"({n} candidates)")
            return 0
        if a == "discard":
            if not args.reason:
                print("discard: --reason please (likeness, branding, broken, off-brief)", file=sys.stderr)
                return 2
            for cid in args.ids:
                run.discard(cid, args.reason)
                print(f"{cid}: discarded ({args.reason})")
            return 0
        if a == "restore":
            for cid in args.ids:
                run.restore(cid, args.note)
                print(f"{cid}: back to candidate")
            return 0
        if a == "sheet":
            pat = args.ids[0] if args.ids else None
            rows = store.records(pat)
            if not rows:
                print("no candidates")
                return 1
            dest = Path(args.out) if args.out else store.art_root() / "_sheets" / f"{(pat or 'all').replace('*', '_')}.png"
            print(run.contact_sheet(rows, dest))
            return 0
        if a == "compare":
            out = Path(args.out) if args.out else None
            for b in resolve(args.ids, dirs):
                dest = (out / f"{b.id}.png") if out else store.art_root() / "_sheets" / "compare" / f"{b.id}.png"
                print(run.compare_sheet(b.id, dest, args.round, args.old_round))
            return 0
        if a == "check":
            from .prompt import head_count, _keys
            briefs = load_all(dirs)
            for cid in args.ids:
                rec = store.find(cid)
                b = briefs.get(rec["brief"])
                if b is None or b.kind not in ("character", "costume", "npc"):
                    print(f"{cid}: not a character sheet; nothing to check")
                    continue
                heads = {k: v for k, v in (("battle", head_count((_keys(b, "battle") or [None])[0])),
                                           ("field", head_count((_keys(b, "field") or [None])[0]))) if v}
                if not heads:
                    print(f"{cid}: no measured head counts for its templates")
                    continue
                pr = run.proportion_check(rec, store.image_path(rec), heads)
                store.update(cid, proportions=pr, flags=pr["flags"])
                print(f"{cid}: {'ok' if pr['ok'] else 'not checked' if pr['ok'] is None else 'FLAG'} "
                      f"{'; '.join(pr['flags'])}  overlay {pr['overlay']}")
            return 0
        if a == "spend":
            tot = store.spend(None if not args.ids else args.ids[0])
            if args.json:
                run.print_json(tot)
            else:
                print(f"{tot['images']} images, {tot['failed']} failed calls, US${tot['usd']:.2f}")
                for m, v in tot["by_model"].items():
                    print(f"  {m:28} {v['images']:4} images  US${v['usd']:.2f}")
            return 0
    except (KeyError, ValueError, GuardError, run.ConceptError, FileExistsError) as e:
        print(f"fs7 concept {a}: {e}", file=sys.stderr)
        return 1
    return 2


__all__ = ["add_parser", "main", "lint_prompt"]

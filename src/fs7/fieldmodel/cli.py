"""`fs7 model …`: list field models, export them to glTF, import edited glTF."""

from __future__ import annotations

import sys
from pathlib import Path

from .. import config
from .psx import KINDS, PARTY_FILES


def _out(args) -> Path:
    if args.out:
        return Path(args.out)
    from ..tasks import channel
    return config.OUT / channel() / "models" / "field"


def _names(args, lib) -> list[str]:
    out = []
    for n in args.names or ["party"]:
        out += list(PARTY_FILES.values()) if n.lower() == "party" else [n]
    return out


def try_(args) -> None:
    """`fs7 model try NAME`: the model in the emulator (fs7.preview.ingame)."""
    from ..preview.cli import run_try
    run_try("field", args)


def run(args) -> None:
    if args.action == "try":
        return try_(args)
    from ..disc import Disc
    from . import Library, export, views
    image = Path(args.image) if args.image else config.base_bin(args.disc)
    disc = Disc.open(image)
    lib = Library(disc)
    try:
        if args.action == "ls":
            from .cast import by_instance
            cast = by_instance()                # MAP-NN -> the named cast's costume (T089)
            for name in _names(args, lib):
                for v in views(lib, name):
                    polys = sum(len(m.polys) for _, _, m in v.parts())
                    kinds = {}
                    for _, _, m in v.parts():
                        for p in m.polys:
                            kinds[KINDS[p.kind].name] = kinds.get(KINDS[p.kind].name, 0) + 1
                    who = PARTY_FILES.get(v.character, "")
                    print(f"{v.name:12} {who:8} face {v.face if v.face is not None else '-':>3}  "
                          f"{len(v.bones):2} bones {len(v.model.parts):2} parts {polys:4} polygons "
                          f"{len(v.animations):2} animations  "
                          + " ".join(f"{k} {n}" for k, n in sorted(kinds.items()))
                          + (f"  = {cast[v.name].id}" if v.name in cast else ""))
        elif args.action == "export":
            out = _out(args)
            for name in _names(args, lib):
                for path, stats in export(lib, name, out, args.format):
                    print(f"{path}: {stats['parts']} parts, {stats['polygons']} polygons, "
                          f"{stats['animations']} animations, {stats['textures']} textures")
        elif args.action == "import":
            from .. import lzss
            from .importer import PARTY_BUFFERS, ImportError_, import_all
            from .mod import sources
            srcs = [Path(n) for n in args.names]
            if not srcs:
                srcs, problems = sources(config.MOD)
                if problems:
                    sys.exit("\n".join(problems))
            try:
                result = import_all(lib, srcs)
            except ImportError_ as e:
                sys.exit(str(e))
            out = _out(args) / "import"
            out.mkdir(parents=True, exist_ok=True)
            for r in result.reports:
                print(r.summary())
                for n in r.notes if r.target != PARTY_BUFFERS else []:
                    print(f"  {n}")
            shown = 0
            for path, raw in sorted(result.files.items(), key=lambda x: (not x[0].endswith(".BCX"), x[0])):
                was = lzss.decompress(disc.read(path))
                if was == raw:
                    continue
                dest = out / path.split("/")[-1]
                dest.write_bytes(lzss.compress(raw))
                shown += 1
                if shown <= 12 or getattr(args, "verbose", False):
                    print(f"{dest} ({len(raw)} bytes decompressed, was {len(was)})")
            if shown > 12 and not getattr(args, "verbose", False):
                print(f"… {shown - 12} more files in {out} (a party model's map animations; --verbose lists them)")
        else:
            sys.exit(f"unknown action {args.action}")
    finally:
        disc.close()

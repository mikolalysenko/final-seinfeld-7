"""`fs7 disk`: what the ROM hack keeps on the mini's local disk (T203).

The local disk is small; the NAS is the big disk. Only these stay local:
the main checkout (source, .git, .venv), config.LOCAL (the emulator core,
the capped base-disc cache tries clone, and one scratch folder per task
worktree: its venv, try clones, play images, logs) and the fs7-* temp
folders tools make while they run. Task worktrees live on the NAS
(config.worktrees_root); the ones made before T203 sit in the local
<main>-worktrees/ until their tasks finish. docs/DISK.md has the layout.

`fs7 check` warns when the total passes FS7_LOCAL_CAP_GB (default 3),
naming the biggest folders; `fs7 disk --clean` removes what is safe to
remove (orphaned task scratch, abandoned temp folders, extra cached bases).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import config

CAP_GB = float(os.environ.get("FS7_LOCAL_CAP_GB", "3"))
TEMP_PREFIXES = ("fs7-", "fs7depth-", "fs7gen-")
GB = 1 << 30


@dataclass
class Entry:
    path: Path
    what: str
    bytes: int


def du(paths: list[Path]) -> dict[Path, int]:
    """Bytes on disk of each path (`du -sk`, one call; symlinks not followed)."""
    paths = [p for p in paths if p.exists() or p.is_symlink()]
    if not paths:
        return {}
    r = subprocess.run(["du", "-sk", *map(str, paths)], capture_output=True, text=True)
    sizes = {}
    for line in r.stdout.splitlines():
        k, _, name = line.partition("\t")
        sizes[Path(name)] = int(k) * 1024
    return sizes


def temp_dirs() -> list[Path]:
    tmp = Path(tempfile.gettempdir())
    return sorted(p for p in tmp.iterdir() if p.name.startswith(TEMP_PREFIXES) and p.is_dir()) \
        if tmp.is_dir() else []


def legacy_worktrees(main: Path | None = None) -> list[Path]:
    root = config.legacy_worktrees_root(main)
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def footprint(main: Path | None = None) -> list[Entry]:
    """Everything the ROM hack keeps on the local disk, biggest first."""
    main = main or config.MAIN
    local = config.local_root(main)
    rows: list[tuple[Path, str]] = []
    skip = {".git", ".venv", "build", "work", "out"}
    if main.is_dir():
        rows += [(p, "main checkout source") for p in sorted(main.iterdir()) if p.name not in skip]
        rows += [(main / ".git", "git objects (shared by every worktree)"), (main / ".venv", "main checkout venv")]
    if local.is_dir():
        for p in sorted(local.iterdir()):
            if p.name == "worktrees":
                rows += [(w, f"task {w.name}: local scratch (venv, try clones, logs)") for w in sorted(p.iterdir())]
            elif p.name == "try":
                rows.append((p, "base-disc cache for tries (FS7_TRY_BASES copies) + main's try clones"))
            else:
                rows.append((p, f"local scratch: {p.name}"))
    if local != main / "build" and (main / "build").is_dir():
        rows.append((main / "build", "main checkout build/"))
    rows += [(w, f"task worktree on the local disk: {w.name}") for w in legacy_worktrees(main)
             if config.on_local_disk(w)]
    temps = temp_dirs()
    sizes = du([p for p, _ in rows] + temps)
    out = [Entry(p, what, sizes.get(p, 0)) for p, what in rows]
    if temps:
        out.append(Entry(Path(tempfile.gettempdir()) / "fs7-*", f"{len(temps)} fs7 temp folders",
                         sum(sizes.get(p, 0) for p in temps)))
    # the source rows are many small folders: fold them into one
    src = [e for e in out if e.what == "main checkout source"]
    out = [e for e in out if e.what != "main checkout source"]
    out.append(Entry(main, "main checkout source (mod/, references/, ...)", sum(e.bytes for e in src)))
    return sorted(out, key=lambda e: -e.bytes)


def warnings(entries: list[Entry] | None = None, cap_gb: float = CAP_GB) -> list[str]:
    """One warning when the local footprint passes the cap, naming the biggest folders."""
    entries = footprint() if entries is None else entries
    total = sum(e.bytes for e in entries)
    if total <= cap_gb * GB:
        return []
    top = ", ".join(f"{e.path} {e.bytes / GB:.1f} GB ({e.what})" for e in entries[:4] if e.bytes > 50 << 20)
    return [f"disk: the ROM hack keeps {total / GB:.1f} GB on the local disk (cap {cap_gb:g} GB, "
            f"FS7_LOCAL_CAP_GB): {top}. `uv run fs7 disk` lists it; docs/DISK.md says where data goes"]


def _open_paths() -> set[str] | None:
    """Every path this user's processes hold open or sit in (lsof), or None if lsof fails."""
    r = subprocess.run(["lsof", "-u", str(os.getuid()), "-Fn", "-w"], capture_output=True, text=True)
    if r.returncode not in (0, 1) or not r.stdout:
        return None
    return {line[1:] for line in r.stdout.splitlines() if line.startswith("n/")}


def _newest_mtime(path: Path) -> float:
    newest = path.lstat().st_mtime
    for folder, dirs, files in os.walk(path):
        for name in dirs + files:
            try:
                newest = max(newest, os.lstat(os.path.join(folder, name)).st_mtime)
            except OSError:
                pass
    return newest


def clean(temp_hours: float = 6.0, dry_run: bool = False, log=print) -> int:
    """Remove what is safe to remove: task scratch folders whose worktree is
    gone, fs7 temp folders untouched for `temp_hours` that no process has
    open, and cached base discs beyond FS7_TRY_BASES that nothing pins.
    Returns the bytes freed."""
    from .preview.ingame import evict_bases
    from .tasks import task_worktrees
    main = config.MAIN
    freed = 0
    victims: list[Path] = []
    live = task_worktrees(main)
    scratch_root = config.local_root(main) / "worktrees"
    for p in sorted(scratch_root.iterdir()) if scratch_root.is_dir() else []:
        if p.name not in live or not live[p.name].exists():
            victims.append(p)
    held = _open_paths()
    if held is None:
        log("lsof failed: temp folders left alone")
    else:
        cutoff = time.time() - temp_hours * 3600
        for p in temp_dirs():
            prefix = str(p) + "/"
            if any(h == str(p) or h.startswith(prefix) for h in held):
                continue
            if _newest_mtime(p) < cutoff:
                victims.append(p)
    sizes = du(victims)
    for p in victims:
        freed += sizes.get(p, 0)
        log(f"{'would remove' if dry_run else 'removed'} {p} ({sizes.get(p, 0) / GB:.2f} GB)")
        if not dry_run:
            shutil.rmtree(p, ignore_errors=True)
    tries = config.local_root(main) / "try"
    if tries.is_dir() and not dry_run:
        before = du([tries]).get(tries, 0)
        for p in evict_bases(tries):
            log(f"removed cached base {p.name}")
        freed += before - du([tries]).get(tries, 0)
    return freed


def report(entries: list[Entry] | None = None) -> str:
    entries = footprint() if entries is None else entries
    total = sum(e.bytes for e in entries)
    lines = [f"{e.bytes / GB:6.2f} GB  {e.path}  ({e.what})" for e in entries if e.bytes >= 1 << 20]
    lines.append(f"{total / GB:6.2f} GB  total on the local disk (cap {CAP_GB:g} GB: FS7_LOCAL_CAP_GB)")
    try:
        from .tasks import task_worktrees
        wts = task_worktrees(config.MAIN)
        if wts:
            lines.append("task worktrees: " + ", ".join(
                f"{t} ({'local' if config.on_local_disk(p) else 'NAS'})" for t, p in sorted(wts.items())))
    except Exception:
        pass
    lines.append(f"new worktrees go to {config.worktrees_root()} (FS7_WORKTREES); local scratch is "
                 f"{config.LOCAL} (FS7_LOCAL)")
    return "\n".join(lines)

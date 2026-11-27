"""Paths and disc configuration.

Large data never lives in the repo: discs, extracted files and builds go
under $FS7_WORK and $FS7_OUT (on "mini" these are symlinks to the NAS).

Where things go (docs/DISK.md):

* `WORK`, `OUT` ($FS7_WORK, $FS7_OUT): shared data and builds, on the NAS.
* task worktrees: `worktrees_root()` ($FS7_WORKTREES), on the NAS when it is mounted.
* `LOCAL` ($FS7_LOCAL, default the main checkout's build/): the only local
  scratch, shared by every checkout: the emulator core, the capped cache of
  base discs that tries clone (APFS clones need a local disk), and one
  folder per task worktree (`SCRATCH`: its venv, try clones, play images, logs).
"""

from __future__ import annotations

import hashlib
import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def main_checkout(root: Path) -> Path:
    """The primary checkout `root` belongs to: `root` itself, or for a git
    worktree (whose .git is a file) the folder holding the shared .git.
    Reads files only, so importing config never runs git."""
    dotgit = root / ".git"
    try:
        if dotgit.is_file():
            m = re.match(r"gitdir:\s*(.+)", dotgit.read_text())
            if m:
                gitdir = Path(m.group(1).strip())
                gitdir = gitdir if gitdir.is_absolute() else (root / gitdir).resolve()
                common = gitdir / "commondir"
                rel = common.read_text().strip() if common.exists() else "../.."
                common_dir = Path(rel) if Path(rel).is_absolute() else (gitdir / rel).resolve()
                return common_dir.parent
    except OSError:
        pass
    return root


WORK = _env_path("FS7_WORK", ROOT / "work")
OUT = _env_path("FS7_OUT", ROOT / "out")
ROMS = _env_path("FS7_ROMS", Path("~/nas/media/roms/Emulation/roms/psx").expanduser())
BIOS = _env_path("FS7_BIOS", Path("~/nas/media/roms/Emulation/bios").expanduser())
NAS = _env_path("FS7_NAS", Path("~/nas/mini").expanduser())   # this machine's NAS share
MAIN = main_checkout(ROOT)
LOCAL = _env_path("FS7_LOCAL", MAIN / "build")   # local (APFS) scratch shared by every checkout
MOD = ROOT / "mod"


def local_root(main: Path | None = None) -> Path:
    """LOCAL as seen from main checkout `main` (the tests use throwaway repos)."""
    return LOCAL if main is None or main == MAIN else _env_path("FS7_LOCAL", main / "build")


def scratch_for(name: str, main: Path | None = None) -> Path:
    """The local scratch folder of task worktree `name` (a task id): LOCAL/worktrees/<name>."""
    return local_root(main) / "worktrees" / name


# this checkout's own local scratch (try clones, play images, logs): the main
# checkout keeps using LOCAL itself, a task worktree gets LOCAL/worktrees/<id>/
SCRATCH = LOCAL if ROOT == MAIN else scratch_for(ROOT.name)


def worktrees_root(main: Path | None = None) -> Path:
    """Where `fs7 task start` puts task worktrees: $FS7_WORKTREES, else
    <NAS>/worktrees/<repo> when the NAS share is mounted, else the old local
    <main>-worktrees/ next to the main checkout."""
    main = main or MAIN
    env = os.environ.get("FS7_WORKTREES")
    if env:
        return Path(env).expanduser()
    if nas_mounted():
        return NAS / "worktrees" / main.name
    return legacy_worktrees_root(main)


def legacy_worktrees_root(main: Path | None = None) -> Path:
    """The local worktree folder used before T203 (and when the NAS is down)."""
    main = main or MAIN
    return main.parent / f"{main.name}-worktrees"


def nas_mounted(timeout: float = 8.0) -> bool:
    """True if the NAS share answers a directory listing within `timeout`
    (it is an automounted NFS share that can hang)."""
    import threading
    key = f"nas:{NAS}"
    if key in _NAS_STATE:
        return _NAS_STATE[key]
    result = {"ok": False}

    def probe():
        try:
            result["ok"] = NAS.is_dir() and any(True for _ in os.scandir(NAS))
        except OSError:
            pass

    t = threading.Thread(target=probe, daemon=True)
    t.start()
    t.join(timeout)
    _NAS_STATE[key] = result["ok"]
    return result["ok"]


def on_local_disk(path: Path) -> bool:
    """True if `path` (or, if it does not exist yet, its nearest existing
    parent) is on the same volume as the home folder, so not on the NAS."""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return os.stat(path).st_dev == os.stat(Path.home()).st_dev
    except OSError:
        return True


def purge_appledouble(root: Path | None = None) -> int:
    """Delete macOS AppleDouble files (._name) in a checkout on the NAS. The
    NFS share has no extended attributes, so macOS writes one next to every
    file it creates there; pathlib globs such as mod/text/field/*.txt would
    then pick them up. They hold only xattrs (provenance), never content.
    A local checkout is left alone. Returns how many were removed."""
    root = root or ROOT
    if on_local_disk(root):
        return 0
    n = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "work", "out")]
        for f in files:
            if f.startswith("._"):
                try:
                    os.unlink(os.path.join(folder, f))
                    n += 1
                except OSError:
                    pass
    return n


_NAS_STATE: dict[str, bool] = {}


def readable(path: Path, timeout: float = 8.0) -> bool:
    """True if `path` exists and its first sector can be read within `timeout`.
    The data lives on an NFS share that can hang; a daemon thread keeps a stuck
    read from blocking the caller (and from blocking interpreter exit)."""
    import threading
    key = str(path)
    if key in _NAS_STATE:
        return _NAS_STATE[key]
    result = {"ok": False}

    def probe():
        try:
            with open(path, "rb") as f:
                f.read(2352)
            result["ok"] = True
        except OSError:
            pass

    t = threading.Thread(target=probe, daemon=True)
    t.start()
    t.join(timeout)
    _NAS_STATE[key] = result["ok"]
    return result["ok"]


def discs() -> dict[int, dict]:
    with open(ROOT / "config" / "discs.toml", "rb") as f:
        data = tomllib.load(f)
    return {int(k): v for k, v in data["disc"].items()}


def base_bin(disc: int) -> Path:
    return WORK / "disc" / f"ff7-disc{disc}.bin"


def cast() -> dict:
    with open(MOD / "cast.toml", "rb") as f:
        return tomllib.load(f)


def sha1(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_cue(bin_path: Path) -> Path:
    cue = bin_path.with_suffix(".cue")
    cue.write_text(f'FILE "{bin_path.name}" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n')
    return cue

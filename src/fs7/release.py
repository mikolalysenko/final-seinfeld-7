"""`make release` (T301): one playable build of current main for the release player.

    make release                     # = uv run fs7 release
    uv run fs7 release --version 0.2.0 --keep-src

1. A detached worktree of origin/main on the NAS ($FS7_WORKTREES/release-<sha>),
   with work/ and out/ linked as for a task, builds all three discs there
   (`fs7 build`, FS7_CHANNEL=release-src -> out/release-src/), then Demo:
   Reactor's own disc 1 (`fs7 build --demo`: disc 1 + the demo's field edits,
   which the three regular discs never carry) and its memory card, played and
   saved on that disc (`python -m fs7.demo save`; T294, T310).
2. Each disc becomes a CHD (`chdman createcd`) in out/release/<version>/,
   with its SHA-1, an m3u of the three regular discs, the demo disc
   (final-seinfeld-7-demo-disc1.chd, manifest `demo_disc`; the player fetches it
   only for the Demo: Reactor quick start), the wasm core the player runs it
   with (core/, so a release keeps its core and the states made for it), the
   demo card and the quick starts (quick/, fs7.play.player.quick, T302).
3. patches/: xdelta patches from the base discs to the three .bin, with cues, m3u,
   SHA1SUMS and the player guide (fs7.patches, docs/PATCHING.md; T021), each
   checked by applying it; the manifest's discs get their .bin SHA-1.
4. manifest.json: version, commit, build time, discs, core, quick starts, the
   changelog (tasks landed on main since the previous release, from the
   "task T###: done" commits, with their titles) and known issues
   (config/release.toml). out/release/latest.json names the newest; the
   player opens it by default.

The worktree and out/release-src/ (~2.2 GB of .bin) are removed at the end
unless --keep-src. Versions count up (0.1.0, 0.2.0, ...); a release folder is
never rewritten (the player caches its discs forever by name).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

from . import config

SRC_CHANNEL = "release-src"
DISC_NAME = "final-seinfeld-7-disc{n}"
DEMO_NAME = "final-seinfeld-7-demo-disc1"


class ReleaseError(RuntimeError):
    pass


def say(msg: str) -> None:
    print(msg, flush=True)     # interleaves with the build's own output in a log


def root() -> Path:
    return config.OUT / "release"


def releases() -> list[dict]:
    """Every release's manifest, oldest first."""
    out = []
    if root().exists():
        for m in root().glob("*/manifest.json"):
            if m.parent.name.startswith((".", "_")):
                continue
            try:
                out.append(json.loads(m.read_text()) | {"folder": m.parent.name})
            except (OSError, ValueError):
                pass
    return sorted(out, key=lambda r: r.get("built") or "")


def next_version(existing: list[dict]) -> str:
    best = (0, 0, 0)
    for r in existing:
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", str(r.get("version", "")))
        if m:
            best = max(best, tuple(int(x) for x in m.groups()))
    return f"{best[0]}.{best[1] + 1}.0"


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", "-c", "safe.directory=*", *args], cwd=cwd or config.ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def changelog(since: str | None, commit: str, cwd: Path | None = None, days: int = 7) -> list[dict]:
    """Tasks landed between two commits ("task T###: done"), newest first, with titles.
    No previous release: the last `days` days."""
    rng = [f"{since}..{commit}"] if since else [commit, f"--since={days}.days"]
    lines = git("log", "--format=%H %cs %s", *rng, cwd=cwd).splitlines()
    out, seen = [], set()
    for line in lines:
        sha, day, subject = line.split(" ", 2)
        m = re.fullmatch(r"task (T\d+): done", subject)
        if not m or m.group(1) in seen:
            continue
        tid = m.group(1)
        seen.add(tid)
        title = tid
        files = git("ls-tree", "--name-only", sha, "tasks/", cwd=cwd).splitlines()
        f = next((x for x in files if Path(x).name.startswith(tid + "-")), None)
        if f:
            text = git("show", f"{sha}:{f}", cwd=cwd)
            t = re.search(r"^title:\s*(.+)$", text, re.M)
            title = t.group(1).strip() if t else title
        out.append({"id": tid, "title": title, "landed": day})
    return out


def known_issues(checkout: Path | None = None) -> list[str]:
    p = (checkout or config.ROOT) / "config" / "release.toml"
    if not p.exists():
        return []
    return [str(k["issue"]) + (f" ({k['task']})" if k.get("task") else "")
            for k in tomllib.loads(p.read_text()).get("known", [])]


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path, env: dict | None = None, log=say) -> None:
    log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})})
    if p.returncode:
        raise ReleaseError(f"{' '.join(cmd)} failed ({p.returncode})")


def source_worktree(commit: str, log=say) -> Path:
    """A detached worktree of `commit` beside the task worktrees, data linked like a task's."""
    from . import tasks as T
    main = T.main_checkout()
    wt = T.worktree_root() / f"release-{commit[:8]}"
    if not wt.exists():
        wt.parent.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", "-q", "--detach", str(wt), commit, cwd=main)
    T._link_data(wt)
    T._link_venv(wt, f"release-{commit[:8]}", main)
    return wt


def drop_worktree(wt: Path) -> None:
    from . import tasks as T
    main = T.main_checkout()
    subprocess.run(["git", "-c", "safe.directory=*", "worktree", "remove", "--force", str(wt)], cwd=main,
                   capture_output=True)
    shutil.rmtree(wt, ignore_errors=True)
    subprocess.run(["git", "worktree", "prune"], cwd=main, capture_output=True)
    T.remove_scratch(wt.name, wt)


def disc_manifest(cue: Path, disc: int, variant: str, commit: str) -> dict:
    """Only package images whose builder recorded the selected revision and disc."""
    path = cue.with_suffix(".json")
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"Cannot read disc manifest {path}: {exc}") from exc
    if not isinstance(meta, dict) or (meta.get("disc"), meta.get("variant"), meta.get("commit")) != (disc, variant, commit):
        raise ReleaseError(f"{path}: expected {variant} disc {disc} from {commit}")
    return meta


def make_chd(cue: Path, chd: Path, log=say) -> None:
    tmp = chd.with_name(f".{chd.name}.tmp")
    run(["chdman", "createcd", "-i", str(cue), "-o", str(tmp), "-f", "-np", str(os.cpu_count() or 4)], cue.parent, log=log)
    os.replace(tmp, chd)


def make_patches(images: dict[int, Path], dest: Path, discs: list[dict], info: dict, log=say) -> dict | None:
    """The bring-your-own-disc patches (fs7.patches, T021) into the release's patches/, each checked by applying
    it to its base disc; adds each disc's .bin SHA-1 to `discs`. A failure only warns: the player needs none."""
    from . import patches as P
    try:
        pm = P.write(images, dest, info | {"built": time.strftime("%Y-%m-%dT%H:%M:%S")}, log=log)
    except (P.PatchError, OSError, subprocess.CalledProcessError) as e:
        log(f"warning: no patches ({e})")
        shutil.rmtree(dest, ignore_errors=True)
        return None
    by_disc = {p["disc"]: p for p in pm["discs"]}
    for d in discs:
        d["bin_sha1"] = by_disc[d["disc"]]["sha1"]
    return {"folder": dest.name, "bytes": sum(p["patch_bytes"] for p in pm["discs"]), "readme": "README.txt"}


@contextmanager
def one_at_a_time(log=say):
    """Hold the release lock: two runs share out/release-src (and its disc builds), so a second
    run started meanwhile waits here for the first instead of building over it (T329: one run's
    disc 3 came out at other sectors than its discs 1-2, another ended without publishing). A
    local flock: every run is on this machine, and the kernel drops it if a run dies."""
    import fcntl
    path = config.LOCAL / "release.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            log(f"another release is running ({f.read().strip() or 'pid unknown'}); waiting for it")
            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        f.truncate()
        f.write(f"pid {os.getpid()}, started {time.strftime('%H:%M:%S')}")
        f.flush()
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def already_released(commit: str, existing: list[dict]) -> dict | None:
    """The newest release when it was built from `commit`, else None."""
    if existing and existing[-1].get("commit_full") == commit:
        return existing[-1]
    return None


def build(version: str | None = None, keep_src: bool = False, quick: bool = True, commit: str | None = None,
          log=say, force: bool = False, gh_pages: bool = False, gh_pages_remote: str | None = None) -> Path:
    with one_at_a_time(log):
        dest = _build(version, keep_src, quick, commit, log, force)
    sync_gh = gh_pages or os.environ.get("FS7_GHPAGES_SYNC", "").lower() in ("1", "true", "yes")
    if sync_gh:
        from .play.ghpages.publish import PublishError, publish as publish_ghpages
        try:
            publish_ghpages(dest, remote=gh_pages_remote, log=log)
        except PublishError as e:
            raise ReleaseError(f"gh-pages sync failed: {e}") from e
    return dest


def _build(version: str | None, keep_src: bool, quick: bool, commit: str | None, log, force: bool) -> Path:
    if shutil.which("chdman") is None:
        raise ReleaseError("chdman not found (brew install rom-tools; sources.lock.json)")
    cores = config.LOCAL / "cores" / "wasm"
    if not (cores / "fs7core.wasm").exists():
        raise ReleaseError("no wasm core: make wasm-core first")
    git("fetch", "-q", "origin")
    commit = git("rev-parse", "--verify", f"{commit or 'origin/main'}^{{commit}}")
    existing = releases()
    same = already_released(commit, existing)
    if same and not version and not force:
        log(f"release {same['folder']} is already main {commit[:10]}: nothing new to release (--force builds anyway)")
        return root() / same["folder"]
    version = version or next_version(existing)
    dest = root() / version
    if dest.exists():
        raise ReleaseError(f"{dest} exists: a release is never rewritten (pick another --version)")
    prev = existing[-1] if existing else None
    t0 = time.time()
    log(f"release {version} from main {commit[:10]} (previous: {prev['folder'] if prev else 'none'})")
    wt = source_worktree(commit, log)
    src = config.OUT / SRC_CHANNEL
    try:
        env = {"FS7_CHANNEL": SRC_CHANNEL, "VIRTUAL_ENV": ""}
        run(["uv", "sync", "-q"], wt, env, log)
        run(["uv", "run", "fs7", "build"], wt, env, log)
        n_discs = sorted(int(m.group(1)) for p in src.glob("final-seinfeld-7-disc*.cue")
                         if (m := re.search(r"disc(\d)\.cue$", p.name)))
        if n_discs != [1, 2, 3]:
            raise ReleaseError(f"expected three discs in {src}, got {n_discs}")
        build_id = git("rev-parse", "--short", commit, cwd=wt)
        manifests = {n: disc_manifest(src / f"{DISC_NAME.format(n=n)}.cue", n, "normal", build_id)
                     for n in n_discs}
        demo, demo_cue = None, src / "demo" / f"{DEMO_NAME}.cue"
        try:
            run(["uv", "run", "fs7", "build", "--demo"], wt, env, log)
            run(["uv", "run", "python", "-m", "fs7.demo", "save", str(demo_cue)], wt, env, log)
            demo = demo_cue.parent / "fs7-demo-reactor.mcd"
        except ReleaseError as e:
            log(f"warning: no Demo: Reactor disc and card ({e})")
        stage = root() / f".{version}.partial"
        shutil.rmtree(stage, ignore_errors=True)
        (stage / "core").mkdir(parents=True)
        discs = []
        for n in n_discs:
            cue = src / f"{DISC_NAME.format(n=n)}.cue"
            chd = stage / f"{DISC_NAME.format(n=n)}.chd"
            make_chd(cue, chd, log)
            meta = manifests[n]
            discs.append({"disc": n, "file": chd.name, "bytes": chd.stat().st_size, "sha1": sha1(chd),
                          "bin_bytes": cue.with_suffix(".bin").stat().st_size, "built": meta.get("built"),
                          "commit": meta.get("commit")})
        patches = make_patches({d["disc"]: src / f"{DISC_NAME.format(n=d['disc'])}.bin" for d in discs}, stage / "patches",
                               discs, {"version": version, "commit": commit[:10]}, log)
        demo_disc = None
        if demo and demo.exists():
            chd = stage / f"{DEMO_NAME}.chd"
            meta = disc_manifest(demo_cue, 1, "demo", build_id)
            make_chd(demo_cue, chd, log)
            demo_disc = {"disc": 1, "file": chd.name, "bytes": chd.stat().st_size, "sha1": sha1(chd),
                         "bin_bytes": demo_cue.with_suffix(".bin").stat().st_size, "built": meta.get("built"),
                         "commit": meta.get("commit"), "demo": meta.get("demo", [])}
        m3u = "final-seinfeld-7.m3u"
        (stage / m3u).write_text("".join(d["file"] + "\n" for d in discs))
        for name in ("fs7core.js", "fs7core.wasm", "core.json"):
            shutil.copy2(cores / name, stage / "core" / name)
        core = json.loads((cores / "core.json").read_text()) | {"in_release": True}
        quicks: list[dict] = []
        (stage / "quick").mkdir()
        if demo and demo.exists():
            shutil.copy2(demo, stage / "quick" / demo.name)
            quicks.append({"id": "demo-reactor", "title": "Demo: Reactor", "kind": "card", "card": demo.name,
                           "group": "Demo", "disc": 1, "disc_file": demo_disc["file"] if demo_disc else None,
                           "thumb": None,
                           "note": "Jerry, George and Elaine at the first reactor with a Cameo kit, on the demo's "
                                   "own disc 1. Puts the demo's memory card in (yours is kept) and resets: "
                                   "Continue, Slot 1, File 01"})
            png = demo.parent / "demo-reactor.png"
            if png.exists():
                shutil.copy2(png, stage / "quick" / "demo-reactor.png")
                quicks[-1]["thumb"] = "demo-reactor.png"
        if quick and (wt / "src" / "fs7" / "play" / "player" / "quick.py").exists():
            # prepared moments on the HLE core (fs7.play.player.quick, T302), from the release's own code
            try:
                run(["uv", "run", "python", "-m", "fs7.play.player.quick", "make", "--build", SRC_CHANNEL,
                     "--out", str(stage / "quick")], wt, env, log)
                quicks += json.loads((stage / "quick" / "quick.json").read_text())
            except (ReleaseError, OSError, ValueError) as e:
                log(f"warning: no quick-start states ({e})")
        changes = changelog(prev.get("commit_full") if prev else None, commit, wt)
        manifest = {
            "version": version, "name": f"Final Seinfeld 7 {version}", "commit": commit[:10], "commit_full": commit,
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "previous": prev["folder"] if prev else None,
            "discs": discs, "patches": patches, "demo_disc": demo_disc, "m3u": m3u, "core": core, "bios": "HLE (the core's own)", "quick": quicks,
            "changelog": [f"{c['id']}: {c['title']}" for c in changes], "tasks": changes,
            "known_issues": known_issues(wt), "seconds": round(time.time() - t0),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=1))
        (stage / "CHANGELOG.txt").write_text(
            f"Final Seinfeld 7 {version} (main {commit[:10]}, {manifest['built']})\n\n"
            + "".join(f"* {c}\n" for c in manifest["changelog"])
            + ("\nKnown issues:\n" + "".join(f"* {k}\n" for k in manifest["known_issues"]) if manifest["known_issues"] else ""))
        for p in stage.rglob("._*"):
            p.unlink()
        os.replace(stage, dest)
        pointer = root() / ".latest.json.tmp"
        pointer.write_text(json.dumps({"folder": version, "version": version, "commit": commit[:10]}))
        os.replace(pointer, root() / "latest.json")
        log(f"release {version}: {dest} ({sum(d['bytes'] for d in discs) / 1e9:.2f} GB of CHD"
            + (f" + the demo disc {demo_disc['bytes'] / 1e6:.0f} MB" if demo_disc else "") + ", "
            f"{len(changes)} tasks since {prev['folder'] if prev else 'the last week'}, {round(time.time() - t0)} s)")
        return dest
    finally:
        if not keep_src:
            drop_worktree(wt)
            shutil.rmtree(src, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="fs7 release", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", help="default: the next 0.N.0")
    ap.add_argument("--commit", help="default: origin/main")
    ap.add_argument("--keep-src", action="store_true", help="keep the source worktree and out/release-src/")
    ap.add_argument("--no-quick", action="store_true", help="skip the quick-start states")
    ap.add_argument("--list", action="store_true", help="list releases")
    ap.add_argument("--force", action="store_true", help="build even if the latest release is already this commit")
    ap.add_argument("--gh-pages", action="store_true",
                    help="also sync the standalone player + deduplicated shards to the GitHub Pages gh-pages branch")
    ap.add_argument("--gh-pages-remote", default=None, help="override the gh-pages git remote URL")
    a = ap.parse_args(argv)
    if a.list:
        for r in releases():
            print(f"{r['folder']:10} {r.get('built', '')}  main {r.get('commit', '')}  {len(r.get('changelog', []))} changes")
        return 0
    try:
        build(a.version, a.keep_src, not a.no_quick, a.commit, force=a.force,
              gh_pages=a.gh_pages, gh_pages_remote=a.gh_pages_remote)
    except ReleaseError as e:
        print(f"fs7 release: {e}", file=sys.stderr)
        return 1
    return 0

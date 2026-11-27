"""The public GitHub repo: one squashed commit per release or update (T634, T638).

    uv run python tools/github_release.py --version 0.38.0 [--push]    # a release
    uv run python tools/github_release.py [--push]                     # the source as it is now

Mikola's rule (2026-11-27): "never push skills and internal docs to github, the github should be
minimal and have one squashed commit per release". So github.com/mikolalysenko/final-seinfeld-7
gets nothing but what this makes: the public tree of one commit of main, as ONE commit on top of
the last one GitHub has (no branches, no task history), authored with the GitHub no-reply address.
T638 (Mikola: "update and push a new commit onto the main github branch with the source changes
(again no markdown files)"): without --version the commit is an update, titled by date; its
message lists the changes since the source GitHub has (the subjects of main's commits, without task
numbers or board commits). Nothing is committed when the public tree hasn't changed.
T639 (Mikola: "update the github releases to include a downloadable link"): with --version, the
pushed commit also gets the GitHub Release v<version> (a pre-release when the version has a suffix)
with one download, final-seinfeld-7-<version>-patches.zip: the release's patches folder (--patches,
default $FS7_OUT/release/<version>/patches: the xdelta patches, cue sheets, m3u, README.txt and
patches.json), built from that same commit. Never a disc image: the game's data stays the
player's. The README links releases/latest.

The public tree is `git archive <commit>` (tracked files only) minus DROP, plus
release/github/README.md as the only markdown (README.md) and release/github/media/ as media/.
It refuses a tree with a private string (PRIVATE: the house's tailnet, LAN, home paths, an email
address) or a file over GitHub's 100 MB limit. Without --push the repo is left in --work to look at.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "mikolalysenko/final-seinfeld-7"
PATCHES = ["final-seinfeld-7-disc1.xdelta", "final-seinfeld-7-disc2.xdelta", "final-seinfeld-7-disc3.xdelta",
           "final-seinfeld-7.m3u", "README.txt", "patches.json"]
DISC_IMAGES = {".bin", ".chd", ".iso", ".img", ".pbp", ".ecm", ".mdf", ".mds", ".ccd", ".sub", ".cdi", ".nrg"}
URL = "https://github.com/mikolalysenko/final-seinfeld-7.git"
AUTHOR = ("Mikola Lysenko", "mikolalysenko@users.noreply.github.com")

# path patterns (fnmatch, on posix paths) that never go to GitHub
DROP = [
    "*.md",                                   # internal docs; README.md comes from release/github/
    "docs/*", "tasks/*", "AGENTS.md", "CLAUDE.md",
    ".claude/*", "*/.claude/*", ".agents/*", "*/.agents/*", ".codex/*", "*/.codex/*",
    "skills/*", "*/skills/*",                 # agent skills, anywhere
    "tests/*",                                # the gate's tests (they read the internal docs)
    "deploy/*", "tools/fmv_gen/*", "tools/dispatch.sh",   # the house's machines and agent services
    "references/*",                           # research media with their own credits
    "mod/graphics/wip/*", "mod/movies/previs/*",          # art-review exports, previs with local paths
    "mod/ideas/*", "mod/concept/*", "mod/graphics/concept/*",   # the idea board, concept briefs and art
    "release/*",                              # this script's inputs (README and media, added below)
]
PRIVATE = [r"tail[b]8e110",          # (written so this file doesn't match itself)
           r"\b192\.168\.\d+\.\d+", r"/Users/[a-z]", r"[A-Za-z0-9._%+-]+@(gmail|icloud|yahoo|hotmail|outlook)\.com"]
TEXT = {".py", ".toml", ".json", ".txt", ".sh", ".js", ".html", ".css", ".yaml", ".yml", ".cfg", ".ini", ".score", ".tsv", ""}
LIMIT = 95 * 1024 * 1024


def git(*args: str, cwd: Path = ROOT, env=None, capture=True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, env=env, check=True, text=True, capture_output=capture)
    return r.stdout.strip() if capture else ""


def dropped(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in DROP)


def public_tree(commit: str, dest: Path) -> list[str]:
    """Write the public tree of `commit` into `dest`; the problems found (empty: fit to publish)."""
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "src.tar"
        with tar.open("wb") as f:
            subprocess.run(["git", "archive", "--format=tar", commit], cwd=ROOT, check=True, stdout=f)
        with tarfile.open(tar) as t:
            files = [m for m in t.getmembers() if m.isfile()]
            t.extractall(dest, members=[m for m in files if not dropped(m.name)], filter="data")
            t.extractall(Path(tmp) / "pub", members=[m for m in files if m.name.startswith("release/github/")], filter="data")
        gh = Path(tmp) / "pub" / "release" / "github"           # the commit's own README and media
        if not (gh / "README.md").is_file():
            problems.append("release/github/README.md is missing in that commit")
        else:
            shutil.copyfile(gh / "README.md", dest / "README.md")
        if (gh / "media").is_dir():
            shutil.copytree(gh / "media", dest / "media", ignore=shutil.ignore_patterns("._*", ".DS_Store"))
    for p in sorted(dest.rglob("._*")):
        p.unlink()                                             # macOS AppleDouble files, never published
    for p in sorted(dest.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(dest).as_posix()
        if p.suffix == ".md" and rel != "README.md":
            problems.append(f"{rel}: markdown other than the README")
        if p.stat().st_size > LIMIT:
            problems.append(f"{rel}: {p.stat().st_size / 1e6:.0f} MB, over GitHub's limit")
        if p.suffix.lower() in TEXT and p.stat().st_size < 4_000_000:
            text = p.read_text(errors="ignore")
            for pat in PRIVATE:
                m = re.search(pat, text)
                if m:
                    problems.append(f"{rel}: private string {m.group(0)!r}")
    return problems


SOURCE = re.compile(r"The public tree of ([0-9a-f]{7,40})")
BOARD = re.compile(r"^task T\d+: ")                 # the task board's own commits
TASK = re.compile(r"^(T\d+[,:]\s*)+")              # a subject's task number


def previous_source(message: str) -> str | None:
    """The commit of main a public commit was made from (its message says)."""
    m = SOURCE.search(message or "")
    return m.group(1) if m else None


def summary(subjects: list[str], most: int = 40) -> list[str]:
    """Main's commit subjects as a change list: no board commits or merges, no task numbers, no
    duplicates, nothing private, at most `most` lines."""
    out, seen = [], set()
    for s in subjects:
        s = s.strip()
        if not s or BOARD.match(s) or s.startswith("Merge "):
            continue
        s = TASK.sub("", s).strip()
        if not s or s in seen or any(re.search(p, s) for p in PRIVATE):
            continue
        seen.add(s)
        out.append(s)
    return out[:most] + ([f"... and {len(out) - most} more"] if len(out) > most else [])


def changes(prev: str | None, source: str) -> list[str]:
    if not prev:
        return []
    try:
        log = git("log", "--no-merges", "--format=%s", f"{prev}..{source}")
    except subprocess.CalledProcessError:
        return []                                   # that commit isn't in this clone's history
    return summary(log.splitlines())


def commit_tree(tree: Path, work: Path, version: str | None, source: str, url: str) -> tuple[str | None, str | None]:
    """A repo in `work` whose main is one commit (`tree`) on top of GitHub's main; (commit, parent).
    The commit is None when GitHub's main already has this tree."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=work)
    parent = None
    if git("ls-remote", url, "refs/heads/main", cwd=work):
        git("fetch", "-q", "--depth", "1", url, "main", cwd=work)
        parent = git("rev-parse", "FETCH_HEAD", cwd=work)
    env = {**os.environ, "GIT_DIR": str(work / ".git"), "GIT_WORK_TREE": str(tree),
           "GIT_AUTHOR_NAME": AUTHOR[0], "GIT_AUTHOR_EMAIL": AUTHOR[1],
           "GIT_COMMITTER_NAME": AUTHOR[0], "GIT_COMMITTER_EMAIL": AUTHOR[1]}
    git("add", "-A", ".", cwd=tree, env=env)
    tree_id = git("write-tree", cwd=tree, env=env)
    if parent and git("rev-parse", f"{parent}^{{tree}}", cwd=tree, env=env) == tree_id:
        return None, parent
    prev = previous_source(git("log", "-1", "--format=%B", parent, cwd=tree, env=env)) if parent else None
    title = f"Final Seinfeld 7 {version}" if version else \
        f"Final Seinfeld 7, {git('show', '-s', '--format=%cs', source)}"
    listed = changes(prev, source)
    body = f"The public tree of {source}." + (f"\n\nSince {prev}:\n" + "\n".join(f"- {c}" for c in listed) if listed else "")
    message = f"{title}\n\n{body}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    leak = [p for p in PRIVATE if re.search(p, message)]
    if leak:
        raise SystemExit(f"the commit message has a private string ({leak[0]}): not publishing")
    args = ["commit-tree", tree_id, "-m", message] + (["-p", parent] if parent else [])
    commit = git(*args, cwd=tree, env=env)
    git("update-ref", "refs/heads/main", commit, cwd=work)
    return commit, parent


def same_commit(a: str, b: str) -> bool:
    try:
        return git("rev-parse", f"{a}^{{commit}}") == git("rev-parse", f"{b}^{{commit}}")
    except subprocess.CalledProcessError:
        return False


def patch_zip(patches: Path, version: str, source: str, out: Path, any_commit: bool = False) -> tuple[Path | None, list[str]]:
    """The release download: `patches` zipped as final-seinfeld-7-<version>-patches.zip in `out`,
    or the problems (a missing file, a disc image, patches built from another commit)."""
    if not patches.is_dir():
        return None, [f"{patches}: no patches folder (make release, or fs7 patches --build <branch>)"]
    names = sorted(p.name for p in patches.iterdir() if p.is_file() and not p.name.startswith("._") and p.name != ".DS_Store")
    problems = [f"{n}: missing in {patches}" for n in PATCHES if n not in names]
    problems += [f"{n}: a disc image never goes to GitHub" for n in names if Path(n).suffix.lower() in DISC_IMAGES]
    if "patches.json" in names:
        built = json.loads((patches / "patches.json").read_text()).get("commit", "")
        if not any_commit and not same_commit(built, source):
            problems.append(f"the patches were built from {built or '?'}, not {source} (--any-patches to use them anyway)")
    if problems:
        return None, problems
    path = out / f"final-seinfeld-7-{version}-patches.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:     # xdelta is compressed already
        for n in names:
            z.write(patches / n, f"final-seinfeld-7-{version}/{n}")
    return path, []


def release_notes(version: str, listed: list[str]) -> str:
    notes = ("Patches for your own Final Fantasy VII (USA) discs, all three.\n\n"
             "1. Unzip.\n"
             "2. Apply each .xdelta to its disc with xdelta3, Delta Patcher or ROM Patcher JS. README.txt names\n"
             "   the exact discs (SHA-1) and the commands.\n"
             "3. Open final-seinfeld-7.m3u in a PlayStation emulator (DuckStation, Beetle PSX, PCSX ReARMed).\n")
    if listed:
        notes += "\nChanges:\n" + "\n".join(f"- {c}" for c in listed) + "\n"
    return notes


def gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True)


def publish_release(version: str, target: str, asset: Path, notes: str) -> str:
    """Create GitHub Release v<version> on `target` with `asset`, or refresh an existing one."""
    tag, title = f"v{version}", f"Final Seinfeld 7 {version}"
    if gh("release", "view", tag, "--repo", REPO).returncode == 0:
        for args in (["release", "edit", tag, "--repo", REPO, "--title", title, "--notes", notes],
                     ["release", "upload", tag, str(asset), "--repo", REPO, "--clobber"]):
            r = gh(*args)
            if r.returncode:
                raise SystemExit(f"gh {' '.join(args[:2])}: {r.stderr.strip()}")
        return f"updated release {tag}"
    args = ["release", "create", tag, str(asset), "--repo", REPO, "--target", target, "--title", title, "--notes", notes]
    if "-" in version:
        args.append("--prerelease")
    r = gh(*args)
    if r.returncode:
        raise SystemExit(f"gh release create: {r.stderr.strip()}")
    return f"created release {tag}: {r.stdout.strip()}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", help="the release this commit is, e.g. 0.38.0 (default: an update, titled by date)")
    ap.add_argument("--commit", default="HEAD", help="the commit of main to publish (default HEAD)")
    ap.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "fs7-github-release",
                    help="where the public repo is assembled (local disk: a network volume adds ._ files)")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--push", action="store_true", help="push the commit to GitHub's main")
    ap.add_argument("--patches", type=Path, help="with --version: the patches folder for the download "
                                                 "(default $FS7_OUT/release/<version>/patches)")
    ap.add_argument("--any-patches", action="store_true", help="use patches built from another commit")
    ap.add_argument("--no-release", action="store_true", help="with --version: push the commit, no GitHub Release")
    a = ap.parse_args()
    if git("status", "--porcelain", "--untracked-files=no") and a.commit == "HEAD":
        raise SystemExit("the checkout has uncommitted changes: commit them, or name --commit")
    source = git("rev-parse", "--short=10", a.commit)
    tree = a.work.with_name(a.work.name + "-tree")
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    problems = public_tree(a.commit, tree)
    if problems:
        for p in problems:
            print("  " + p)
        raise SystemExit(f"{len(problems)} problems: not publishing")
    files = [p for p in tree.rglob("*") if p.is_file()]
    top: dict[str, int] = {}
    for p in files:
        k = p.relative_to(tree).parts[0]
        top[k] = top.get(k, 0) + p.stat().st_size
    print(f"public tree of {source}: {len(files)} files, {sum(top.values()) / 1e6:.0f} MB")
    for k, v in sorted(top.items(), key=lambda kv: -kv[1]):
        print(f"  {v / 1e6:8.1f} MB  {k}")
    asset = None
    if a.version and not a.no_release:          # the download, checked before anything is pushed
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from fs7 import config
        patches = a.patches or config.OUT / "release" / a.version / "patches"
        asset, problems = patch_zip(patches, a.version, source, a.work.parent, a.any_patches)
        if problems:
            for p in problems:
                print("  " + p)
            raise SystemExit("the release download isn't ready: not publishing (--no-release pushes the commit alone)")
        print(f"download: {asset.name} ({asset.stat().st_size / 1e6:.0f} MB, from {patches})")
    commit, parent = commit_tree(tree, a.work, a.version, source, a.url)
    if commit is None:
        print(f"GitHub's main ({parent[:10]}) already has this public tree: nothing to commit or push")
        if asset and a.push:
            print(publish_release(a.version, parent, asset, release_notes(a.version, [])))
        return 0
    print(f"commit {commit[:10]} on {'top of ' + parent[:10] if parent else 'nothing (the first)'}:")
    print("  " + git("log", "-1", "--format=%B", "main", cwd=a.work).replace("\n", "\n  "))
    if a.push:
        git("push", a.url, "main:main", cwd=a.work, capture=False)
        print(f"pushed to {a.url}")
        if asset:
            prev = previous_source(git("log", "-1", "--format=%B", parent, cwd=a.work)) if parent else None
            print(publish_release(a.version, commit, asset, release_notes(a.version, changes(prev, source))))
    else:
        print(f"not pushed: look in {a.work} (git -C {a.work} show --stat main), then run again with --push"
              + (f"; the download is {asset}" if asset else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

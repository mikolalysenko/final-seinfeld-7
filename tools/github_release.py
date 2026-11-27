"""The public GitHub repo: one squashed commit per release or update (T634, T638),
plus optional orphan `gh-pages` web/mobile WASM player sync (T636).

    uv run python tools/github_release.py --version 0.38.0 [--gh-pages] [--push]    # a release
    uv run python tools/github_release.py [--push]                                  # the source as it is now
    uv run python tools/github_release.py --gh-pages-only [--gh-pages-release DIR] [--push]  # gh-pages only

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
player's. The README links the releases list, including previews.

The public tree is `git archive <commit>` (tracked files only) minus DROP, plus
the public README, its media, and the player section of the patching guide as PATCHING.txt.
It refuses a tree with a private string (PRIVATE: the house's tailnet, LAN, home paths, an email
address) or a file over GitHub's 100 MB limit. Without --push the repo is left in --work to look at.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REPO = "mikolalysenko/final-seinfeld-7"
PATCHES = ["README.txt", "SHA1SUMS.txt", "patches.json", "final-seinfeld-7.m3u",
           *(f"final-seinfeld-7-disc{n}.{ext}" for n in (1, 2, 3) for ext in ("cue", "xdelta"))]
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
    from fs7.patches import player_guide

    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "src.tar"
        with tar.open("wb") as f:
            subprocess.run(["git", "archive", "--format=tar", commit], cwd=ROOT, check=True, stdout=f)
        with tarfile.open(tar) as t:
            files = [m for m in t.getmembers() if m.isfile()]
            with t.extractfile("docs/PATCHING.md") as guide:
                (dest / "PATCHING.txt").write_text(player_guide(guide.read().decode()))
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
    from fs7.patches import cue_text

    names = {p.name for p in patches.iterdir() if p.is_file()}
    problems = [f"{name}: missing in {patches}" for name in PATCHES if name not in names]
    problems += [f"{name}: a disc image never goes to GitHub"
                 for name in sorted(names) if Path(name).suffix.lower() in DISC_IMAGES and not name.startswith("._")]
    if problems:
        return None, problems
    path = out / f"final-seinfeld-7-{version}-patches.zip"
    try:
        # Read the small files once so the bytes checked are the bytes archived.
        docs = {name: (patches / name).read_bytes() for name in PATCHES if not name.endswith(".xdelta")}
        manifest = json.loads(docs["patches.json"])
        built = manifest["commit"]
        if not any_commit and (not built or not same_commit(built, source)):
            return None, [f"the patches were built from {built or '?'}, not {source} (--any-patches to use them anyway)"]
        discs = manifest["discs"]
        if [d["disc"] for d in discs] != [1, 2, 3]:
            raise ValueError("patches.json must describe discs 1, 2 and 3 in order")
        checksums = {}
        cues = []
        for d in discs:
            stem = f"final-seinfeld-7-disc{d['disc']}"
            if (d["cue"], d["file"], d["patch"]) != (stem + ".cue", stem + ".bin", stem + ".xdelta"):
                raise ValueError(f"disc {d['disc']}: filenames disagree with the release layout")
            if docs[d["cue"]].decode().splitlines() != cue_text(d["file"]).splitlines():
                raise ValueError(f"{d['cue']}: cue sheet disagrees with the disc layout")
            cues.append(d["cue"])
            checksums[d["file"]] = d["sha1"]
            checksums[d["patch"]] = d["patch_sha1"]
        if docs["final-seinfeld-7.m3u"].decode().splitlines() != cues:
            raise ValueError("final-seinfeld-7.m3u: expected the three cue sheets in order")
        sums = docs["SHA1SUMS.txt"].decode().splitlines()
        if sorted(sums) != sorted(f"{sha}  {name}" for name, sha in checksums.items()):
            raise ValueError("SHA1SUMS.txt disagrees with patches.json")
        if not docs["README.txt"].strip():
            raise ValueError("README.txt is empty")
        with tempfile.TemporaryDirectory(dir=out) as staging:
            staged = Path(staging) / path.name
            with zipfile.ZipFile(staged, "w", zipfile.ZIP_STORED) as archive:
                prefix = f"final-seinfeld-7-{version}/"
                for name, data in docs.items():
                    archive.writestr(prefix + name, data)
                for d in discs:
                    name = d["patch"]
                    digest = hashlib.sha1()
                    size = 0
                    with (patches / name).open("rb") as src, archive.open(prefix + name, "w") as dst:
                        while chunk := src.read(4 << 20):
                            dst.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
                    if size != d["patch_bytes"] or digest.hexdigest() != d["patch_sha1"]:
                        raise ValueError(f"{name}: bytes do not match patches.json")
            os.replace(staged, path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return None, [f"{patches}: {exc}"]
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


def check_release_tag(url: str, version: str, target: str) -> None:
    """An existing release tag pins its patch download to that public commit."""
    ref = f"refs/tags/v{version}"
    peeled = ref + "^{}"
    rows = git("ls-remote", url, ref, peeled).splitlines()
    refs = {name: oid for oid, name in (line.split() for line in rows)}
    tagged = refs.get(peeled) or refs.get(ref)
    if tagged and tagged != target:
        raise SystemExit(f"v{version} already points to {tagged}, but this download is for {target}")


def publish_release(version: str, target: str, asset: Path, notes: str | None) -> str:
    """Create GitHub Release v<version> on `target` with `asset`, or refresh an existing one."""
    tag, title = f"v{version}", f"Final Seinfeld 7 {version}"
    if gh("release", "view", tag, "--repo", REPO).returncode == 0:
        for args in (["release", "edit", tag, "--repo", REPO, "--title", title] + (["--notes", notes] if notes else []),
                     ["release", "upload", tag, str(asset), "--repo", REPO, "--clobber"]):
            r = gh(*args)
            if r.returncode:
                raise SystemExit(f"gh {' '.join(args[:2])}: {r.stderr.strip()}")
        return f"updated release {tag}"
    args = ["release", "create", tag, str(asset), "--repo", REPO, "--target", target, "--title", title, "--notes", notes or release_notes(version, [])]
    if "-" in version:
        args.append("--prerelease")
    r = gh(*args)
    if r.returncode:
        raise SystemExit(f"gh release create: {r.stderr.strip()}")
    return f"created release {tag}: {r.stdout.strip()}"


def sync_gh_pages(release: str | Path = "latest", *, url: str = URL, push: bool = False,
                  stage: Path | None = None, reuse_stage: bool = False, log=None) -> dict:
    """Stage (and push when `push=True`) the standalone WASM player onto the orphan `gh-pages` branch."""
    from fs7.play.ghpages.publish import PublishError, publish as publish_ghpages
    try:
        return publish_ghpages(release, remote=url, stage_dir=stage, verify=True,
                               push=push, reuse_stage=reuse_stage,
                               log=log or (lambda m: print(m, flush=True)))
    except PublishError as e:
        raise SystemExit(f"gh-pages sync failed: {e}") from e


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", help="the release this commit is, e.g. 0.38.0 (default: an update, titled by date)")
    ap.add_argument("--commit", default="HEAD", help="the commit of main to publish (default HEAD)")
    ap.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "fs7-github-release",
                    help="where the public repo is assembled (local disk: a network volume adds ._ files)")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--push", action="store_true", help="push the commit to GitHub's main (and gh-pages if selected)")
    ap.add_argument("--patches", type=Path, help="with --version: the patches folder for the download "
                                                 "(default $FS7_OUT/release/<version>/patches)")
    ap.add_argument("--any-patches", action="store_true", help="use patches built from another commit")
    ap.add_argument("--no-release", action="store_true", help="with --version: push the commit, no GitHub Release")
    ap.add_argument("--gh-pages", action="store_true",
                    help="also stage (and push with --push) the standalone WASM player on the orphan gh-pages branch")
    ap.add_argument("--gh-pages-only", action="store_true",
                    help="only stage/push the orphan gh-pages branch without touching main or GitHub Releases")
    ap.add_argument("--gh-pages-release", default=None,
                    help="release version or folder path for gh-pages (default: --version if given, else 'latest')")
    ap.add_argument("--gh-pages-stage", type=Path, default=None,
                    help="staging directory for gh-pages (default: out/gh-pages-stage)")
    ap.add_argument("--gh-pages-reuse-stage", action="store_true",
                    help="reuse existing verified shards in --gh-pages-stage and refresh static player files only")
    a = ap.parse_args()
    if a.gh_pages_only:
        rel = a.gh_pages_release or a.version or "latest"
        info = sync_gh_pages(rel, url=a.url, push=a.push, stage=a.gh_pages_stage,
                             reuse_stage=a.gh_pages_reuse_stage)
        if not a.push:
            print(f"gh-pages staged ({info['gh_pages_commit']}, {info['bytes'] / 1e6:.2f} MB) in {info['stage']}; "
                  "run again with --push to publish")
        return 0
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
        from fs7 import config
        patches = a.patches or config.OUT / "release" / a.version / "patches"
        asset, problems = patch_zip(patches, a.version, source, a.work.parent, a.any_patches)
        if problems:
            for p in problems:
                print("  " + p)
            raise SystemExit("the release download isn't ready: not publishing (--no-release pushes the commit alone)")
        print(f"download: {asset.name} ({asset.stat().st_size / 1e6:.0f} MB, from {patches})")
    commit, parent = commit_tree(tree, a.work, a.version, source, a.url)
    if asset and a.push:
        check_release_tag(URL, a.version, commit or parent)
    if commit is None:
        print(f"GitHub's main ({parent[:10]}) already has this public tree: nothing to commit or push")
        if asset and a.push:
            print(publish_release(a.version, parent, asset, None))
    else:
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
    if a.gh_pages:
        rel = a.gh_pages_release or a.version or "latest"
        info = sync_gh_pages(rel, url=a.url, push=a.push, stage=a.gh_pages_stage,
                             reuse_stage=a.gh_pages_reuse_stage)
        if not a.push:
            print(f"gh-pages staged ({info['gh_pages_commit']}, {info['bytes'] / 1e6:.2f} MB) in {info['stage']}; "
                  "run again with --push to publish")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

The public tree is `git archive <commit>` (tracked files only) minus DROP, plus
release/github/README.md as the only markdown (README.md) and release/github/media/ as media/.
It refuses a tree with a private string (PRIVATE: the house's tailnet, LAN, home paths, an email
address) or a file over GitHub's 100 MB limit. Without --push the repo is left in --work to look at.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", help="the release this commit is, e.g. 0.38.0 (default: an update, titled by date)")
    ap.add_argument("--commit", default="HEAD", help="the commit of main to publish (default HEAD)")
    ap.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "fs7-github-release",
                    help="where the public repo is assembled (local disk: a network volume adds ._ files)")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--push", action="store_true", help="push the commit to GitHub's main")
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
    commit, parent = commit_tree(tree, a.work, a.version, source, a.url)
    if commit is None:
        print(f"GitHub's main ({parent[:10]}) already has this public tree: nothing to commit or push")
        return 0
    print(f"commit {commit[:10]} on {'top of ' + parent[:10] if parent else 'nothing (the first)'}:")
    print("  " + git("log", "-1", "--format=%B", "main", cwd=a.work).replace("\n", "\n  "))
    if a.push:
        git("push", a.url, "main:main", cwd=a.work, capture=False)
        print(f"pushed to {a.url}")
    else:
        print(f"not pushed: look in {a.work} (git -C {a.work} show --stat main), then run again with --push")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

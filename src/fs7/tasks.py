"""Task board for agents working in parallel (see tasks/README.md).

Each task is tasks/T###-slug.md with a small header:

    ---
    id: T008
    title: Rewrite the opening in Seinfeld voice
    status: open            # open | claimed | done | blocked
    owner:
    stream: writing         # tools | play | writing | art
    paths: mod/text/field/  # what the task may change (space separated)
    depends: T002
    ---
    body: goal, done-when checklist, notes log

All board changes are commits pushed straight to origin/main from a task
worktree, so a claim is atomic: if two agents race, the second push is
rejected, it rebases, sees the task is taken, and stops. Nothing here needs
the shared main checkout to be clean.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import config

STATUSES = ("open", "claimed", "done", "blocked")
FIELDS = ("id", "title", "status", "owner", "stream", "paths", "depends")
REMOTE = "origin"
TRUNK = "main"


class TaskError(RuntimeError):
    pass


def git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd or config.ROOT, capture_output=True, text=True)
    if check and r.returncode:
        raise TaskError(f"git {' '.join(args)} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip()


def main_checkout() -> Path:
    """The primary checkout (first entry of `git worktree list`)."""
    first = git("worktree", "list", "--porcelain").splitlines()[0]
    return Path(first.split(" ", 1)[1])


def worktree_root() -> Path:
    """Where new task worktrees go (config.worktrees_root: the NAS on mini)."""
    return config.worktrees_root(main_checkout())


def task_worktrees(main: Path | None = None) -> dict[str, Path]:
    """Task id -> worktree path for every checkout on a task/T### branch,
    wherever it lives (the NAS root, or the local <main>-worktrees/ of
    worktrees made before T203)."""
    out: dict[str, Path] = {}
    path = None
    listing = git("worktree", "list", "--porcelain", cwd=main or main_checkout(), check=False)
    for line in listing.splitlines():
        if line.startswith("worktree "):
            path = Path(line.split(" ", 1)[1])
        elif line.startswith("branch refs/heads/task/") and path is not None:
            tid = line.rsplit("/", 1)[1]
            if re.fullmatch(r"T\d+", tid):
                out[tid] = path
    return out


def remove_scratch(task_id: str, worktree: Path | None = None, keep_venv: bool = False,
                   main: Path | None = None) -> list[Path]:
    """Delete a task's local scratch: LOCAL/worktrees/<id>/ (try clones, play
    images, logs; the venv too unless `keep_venv`), and the big folders a
    pre-T203 local worktree kept in its own build/ (try base discs, play images)."""
    import shutil
    removed = []
    scratch = config.scratch_for(task_id, main)
    targets = [p for p in scratch.iterdir() if not (keep_venv and p.name == "venv")] if scratch.is_dir() else []
    if worktree is not None and config.on_local_disk(worktree):
        targets += [worktree / "build" / "try", worktree / "build" / "play"]
    for p in targets:
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            continue
        removed.append(p)
    if not keep_venv and scratch.is_dir():
        shutil.rmtree(scratch, ignore_errors=True)
    return removed


@dataclass
class Task:
    path: Path
    meta: dict[str, str]
    body: str

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def status(self) -> str:
        return self.meta.get("status", "open")

    @property
    def depends(self) -> list[str]:
        return self.meta.get("depends", "").split()

    @property
    def paths(self) -> list[str]:
        return self.meta.get("paths", "").split()

    @classmethod
    def load(cls, path: Path) -> "Task":
        return cls.parse(path, path.read_text(encoding="utf-8"))

    @classmethod
    def parse(cls, path: Path, text: str) -> "Task":
        m = re.match(r"---\n(.*?)\n---\n?(.*)", text, re.S)
        if not m:
            raise TaskError(f"{path}: missing --- header")
        meta = {}
        for line in m.group(1).splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.split("#", 1)[0].strip()
        missing = [f for f in ("id", "title", "status", "stream") if not meta.get(f)]
        if missing or meta["status"] not in STATUSES:
            raise TaskError(f"{path}: bad header (missing {missing} or status {meta.get('status')!r})")
        return cls(path, meta, m.group(2))

    def save(self) -> None:
        head = "\n".join(f"{k}: {self.meta.get(k, '')}".rstrip() for k in FIELDS)
        self.path.write_text(f"---\n{head}\n---\n{self.body}", encoding="utf-8")

    def note(self, who: str, text: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M")
        if "\n## Notes" not in self.body:
            self.body = self.body.rstrip("\n") + "\n\n## Notes\n"
        self.body = self.body.rstrip("\n") + f"\n- {stamp} {who}: {text}\n"


def board(root: Path | None = None) -> dict[str, Task]:
    folder = (root or config.ROOT) / "tasks"
    tasks = {}
    for p in sorted(folder.glob("T[0-9]*.md")):
        t = Task.load(p)
        tasks[t.id] = t
    return tasks


def ready(t: Task, tasks: dict[str, Task]) -> bool:
    return t.status == "open" and all(tasks.get(d) is None or tasks[d].status == "done" for d in t.depends)


def remote_task(cwd: Path, t: Task) -> Task | None:
    """The task as it is on origin/main right now (after a fetch)."""
    rel = t.path.relative_to(cwd)
    r = subprocess.run(["git", "show", f"{REMOTE}/{TRUNK}:{rel}"], cwd=cwd, capture_output=True, text=True)
    return Task.parse(t.path, r.stdout) if r.returncode == 0 else None


def _commit_and_push(cwd: Path, files: list[Path], message: str, verify, before_rebase=None) -> None:
    """Commit `files`, push HEAD to origin/main, rebasing on races.
    `before_rebase` inspects origin/main after each fetch (e.g. "is the task
    still unclaimed?") and `verify` re-checks the board after each rebase;
    either raises if the change is no longer valid."""
    git("add", *[str(f) for f in files], cwd=cwd)
    ident = [] if git("config", "user.email", cwd=cwd, check=False) else \
        ["-c", "user.name=fs7 agent", "-c", "user.email=agents@final-seinfeld-7.local"]
    git(*ident, "commit", "-q", "-m", message, cwd=cwd)
    for attempt in range(5):
        r = subprocess.run(["git", "push", "-q", REMOTE, f"HEAD:{TRUNK}"], cwd=cwd, capture_output=True, text=True)
        if r.returncode == 0:
            return
        git("fetch", "-q", REMOTE, TRUNK, cwd=cwd)
        if before_rebase:
            before_rebase()
        rebase = subprocess.run(["git", "rebase", "-q", f"{REMOTE}/{TRUNK}"], cwd=cwd, capture_output=True, text=True)
        if rebase.returncode:
            subprocess.run(["git", "rebase", "--abort"], cwd=cwd, capture_output=True)
            raise TaskError(f"someone else changed the same files on {TRUNK}; rebase onto {REMOTE}/{TRUNK} "
                            f"by hand and resolve: {rebase.stdout.strip() or rebase.stderr.strip()}"[:600])
        verify()
    raise TaskError("gave up pushing after 5 attempts")


def _link_data(worktree: Path) -> None:
    """Point the worktree's work/ and out/ at the shared data (NAS on mini);
    builds then go to out/<branch>/ so parallel agents don't collide."""
    main = main_checkout()
    for name in ("work", "out"):
        src = main / name
        dst = worktree / name
        if dst.exists() or dst.is_symlink():
            continue
        target = src.resolve() if src.exists() else None
        if target:
            dst.symlink_to(target)


def _link_venv(worktree: Path, task_id: str, main: Path) -> Path:
    """The worktree's .venv is a symlink to LOCAL/worktrees/<id>/venv: a venv
    on the NAS takes minutes to sync (uv hardlinks from its local cache)."""
    venv = config.scratch_for(task_id, main) / "venv"
    venv.mkdir(parents=True, exist_ok=True)       # uv refuses a dangling .venv link
    link = worktree / ".venv"
    if not (link.exists() or link.is_symlink()):
        link.symlink_to(venv)
    return venv


def _add_worktree(main: Path, root: Path, task_id: str, branch: str, log=print) -> Path:
    """`git worktree add` under `root`; on the NAS, also checks that git
    accepts the share's squashed file owner (safe.directory). Falls back to
    the local root."""
    wt = root / task_id
    local = config.legacy_worktrees_root(main)
    untrusted = (f"note: git refuses worktrees under {root} (the NAS gives every file one squashed owner); "
                 f"run once\n  git config --global --add safe.directory '{root}/*'\n"
                 f"and NAS worktrees work (docs/DISK.md). This one goes to {local}.")
    if root != local and not config.on_local_disk(root) and not _git_trusts(wt, main):
        log(untrusted)
        return _add_worktree(main, local, task_id, branch, log)
    if wt.exists():
        raise TaskError(f"{wt} already exists (is the task already started here?)")
    wt.parent.mkdir(parents=True, exist_ok=True)
    git("worktree", "add", "-q", "-b", branch, str(wt), f"{REMOTE}/{TRUNK}", cwd=main)
    if config.on_local_disk(wt):
        return wt
    probe = subprocess.run(["git", "-C", str(wt), "rev-parse", "--git-dir"], capture_output=True, text=True)
    if probe.returncode:
        import shutil
        shutil.rmtree(wt, ignore_errors=True)
        git("worktree", "prune", cwd=main, check=False)
        git("branch", "-D", branch, cwd=main, check=False)
        log(untrusted if "dubious ownership" in probe.stderr else
            f"note: git cannot use a worktree under {root} ({probe.stderr.strip()[:200]}); using {local}")
        return _add_worktree(main, local, task_id, branch, log)
    return wt


def _git_trusts(path: Path, main: Path) -> bool:
    """Whether git's safe.directory settings cover `path` (the NAS squashes
    file owners, so git refuses a repository there otherwise)."""
    values = git("config", "--get-all", "safe.directory", cwd=main, check=False).splitlines()
    p = str(path)
    for v in values:
        v = v.strip()
        if v == "*" or v == p or (v.endswith("/*") and p.startswith(v[:-1])):
            return True
    return False


def start(task_id: str, owner: str, log=print) -> Path:
    """Claim a task and give it a worktree on branch task/<id>: under
    config.worktrees_root() (the NAS when it is mounted), with its .venv
    linked to local scratch."""
    main = main_checkout()
    git("fetch", "-q", REMOTE, TRUNK, cwd=main)
    branch = f"task/{task_id}"
    wt = _add_worktree(main, worktree_root(), task_id, branch, log)
    try:
        def check():
            tasks = board(wt)
            if task_id not in tasks:
                raise TaskError(f"no task {task_id}")
            t = tasks[task_id]
            if t.status != "open" or (t.meta.get("owner") and t.meta.get("owner") != owner):
                if t.status == "claimed" and t.meta.get("owner") == owner:
                    return t
                raise TaskError(f"{task_id} is {t.status} (owner {t.meta.get('owner') or '-'})")
            not_done = [d for d in t.depends if tasks.get(d) and tasks[d].status != "done"]
            if not_done:
                raise TaskError(f"{task_id} waits on {', '.join(not_done)}")
            return t

        t = check()
        if t.status == "open":
            t.meta["status"] = "claimed"
            t.meta["owner"] = owner
            t.note(owner, f"claimed (worktree {wt})")
            t.save()

            def taken(current: Task | None):
                if current is not None and current.meta.get("owner") not in ("", owner):
                    raise TaskError(f"{task_id} was claimed by {current.meta.get('owner')} first")

            _commit_and_push(wt, [t.path], f"task {task_id}: claimed by {owner}",
                             lambda: taken(board(wt)[task_id]), lambda: taken(remote_task(wt, t)))
        _link_data(wt)
        _link_venv(wt, task_id, main)
        config.purge_appledouble(wt)          # the checkout and the links made ._ files on the NAS
    except Exception:
        git("worktree", "remove", "--force", str(wt), cwd=main, check=False)
        git("branch", "-D", branch, cwd=main, check=False)
        remove_scratch(task_id, main=main)
        raise
    return wt


def finish(task_id: str, who: str, note: str = "", status: str = "done", run_check: bool = True) -> None:
    """From inside the task worktree: gate, mark the task, land it on main."""
    cwd = config.ROOT
    if git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd) != f"task/{task_id}":
        raise TaskError(f"run this inside the {task_id} worktree (branch task/{task_id})")
    dirty = [l for l in git("status", "--porcelain", cwd=cwd).splitlines() if not l.startswith("??")]
    if dirty:
        raise TaskError("commit your work first; uncommitted changes:\n  " + "\n  ".join(dirty))
    if run_check:
        r = subprocess.run(["make", "check"], cwd=cwd)
        if r.returncode:
            raise TaskError("make check failed; fix it (or mark the task blocked with a note)")
    t = board(cwd)[task_id]
    t.meta["status"] = status
    t.note(who, note or status)
    t.save()
    _commit_and_push(cwd, [t.path], f"task {task_id}: {status}", lambda: None)
    main = main_checkout()
    # fast-forward the shared checkout when it has no local edits (the play server runs there)
    if not [l for l in git("status", "--porcelain", cwd=main).splitlines() if not l.startswith("??")]:
        git("merge", "-q", "--ff-only", f"{REMOTE}/{TRUNK}", cwd=main, check=False)
    if status == "done":
        # the local scratch (try clones, play images, a pre-T203 worktree's base discs) goes now;
        # the venv stays until `fs7 task cleanup`, since this shell may still be using it
        remove_scratch(task_id, cwd, keep_venv=True, main=main)


@contextmanager
def board_checkout():
    """A throwaway detached worktree at origin/main for board-only commits
    (notes, new tasks). They then never touch the shared main checkout, and
    never push anyone's unfinished task-branch commits along with them."""
    main = main_checkout()
    git("fetch", "-q", REMOTE, TRUNK, cwd=main)
    # local and short-lived (a full checkout on the NAS takes about a minute); `fs7 disk --clean`
    # removes one a killed process left behind
    import tempfile
    path = Path(tempfile.gettempdir()) / f"fs7-board-{os.getpid()}-{time.monotonic_ns()}"
    git("worktree", "add", "-q", "--detach", str(path), f"{REMOTE}/{TRUNK}", cwd=main)
    try:
        yield path
    finally:
        git("worktree", "remove", "--force", str(path), cwd=main, check=False)


def update(task_id: str, who: str, note: str, status: str | None = None, cwd: Path | None = None) -> None:
    """Add a note (and optionally change status) without finishing, e.g. to
    record a blocker. Safe from anywhere: it commits in a throwaway checkout."""
    if cwd is None:
        with board_checkout() as wt:
            return update(task_id, who, note, status, cwd=wt)
    t = board(cwd)[task_id]
    if status:
        if status not in STATUSES:
            raise TaskError(f"status must be one of {STATUSES}")
        t.meta["status"] = status
    t.note(who, note)
    t.save()
    _commit_and_push(cwd, [t.path], f"task {task_id}: {status or 'note'}", lambda: None)


class IdTaken(TaskError):
    pass


def remote_ids(cwd: Path) -> dict[str, list[str]]:
    """Task ids on origin/main -> file names (after a fetch)."""
    out: dict[str, list[str]] = {}
    listing = git("ls-tree", "--name-only", f"{REMOTE}/{TRUNK}", "tasks/", cwd=cwd, check=False)
    for line in listing.splitlines():
        m = re.match(r"tasks/(T\d+)-", line)
        if m:
            out.setdefault(m.group(1), []).append(Path(line).name)
    return out


def new(title: str, stream: str, paths: str, body: str, depends: str = "", cwd: Path | None = None) -> Task:
    """File a task with the next free id. Ids are allocated against origin/main;
    if another agent takes the same id before our push lands, ours is
    renumbered and pushed again."""
    if cwd is None:
        with board_checkout() as wt:
            return new(title, stream, paths, body, depends, cwd=wt)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48]
    for _ in range(5):
        git("fetch", "-q", REMOTE, TRUNK, cwd=cwd)
        taken = set(board(cwd)) | set(remote_ids(cwd))
        n = max([int(i[1:]) for i in taken] + [0]) + 1
        tid = f"T{n:03d}"
        t = Task(cwd / "tasks" / f"{tid}-{slug}.md",
                 {"id": tid, "title": title, "status": "open", "owner": "", "stream": stream,
                  "paths": paths, "depends": depends}, "\n" + body.strip() + "\n")
        t.save()

        def collision():
            others = [f for f in remote_ids(cwd).get(tid, []) if f != t.path.name]
            if others:
                raise IdTaken(f"{tid} was taken by {others[0]}")

        try:
            _commit_and_push(cwd, [t.path], f"task {tid}: new ({title})", collision, collision)
            return t
        except IdTaken:
            # our commit only holds the new task file: drop it and take the next id
            git("reset", "-q", "--soft", "HEAD~1", cwd=cwd)
            git("rm", "-q", "--cached", str(t.path), cwd=cwd)
            t.path.unlink()
    raise TaskError("could not allocate a task id after 5 attempts")


def cleanup(task_id: str | None = None) -> list[str]:
    """Remove worktrees (and merged branches) of tasks that are done, with
    their local scratch (venv, try clones). Finds them wherever they live:
    on the NAS, or in the local <main>-worktrees/ of older tasks."""
    main = main_checkout()
    git("fetch", "-q", REMOTE, TRUNK, cwd=main, check=False)
    git("worktree", "prune", cwd=main, check=False)
    removed = []
    for tid, wt in sorted(task_worktrees(main).items()):
        if task_id and tid != task_id:
            continue
        if not wt.exists():
            continue
        tasks = board(wt)
        if tid in tasks and tasks[tid].status != "done" and not task_id:
            continue
        status = git("status", "--porcelain", cwd=wt, check=False)
        if [l for l in status.splitlines() if not l.startswith("??")]:
            continue   # uncommitted work: leave it alone
        git("worktree", "remove", "--force", str(wt), cwd=main)
        remove_scratch(tid, main=main)
        merged = subprocess.run(["git", "merge-base", "--is-ancestor", f"task/{tid}", f"{REMOTE}/{TRUNK}"],
                                cwd=main).returncode == 0
        if merged:
            git("branch", "-D", f"task/{tid}", cwd=main, check=False)
        removed.append(tid)
    return removed


def channel() -> str:
    """Build output sub-folder: the current branch, so parallel worktrees
    never overwrite each other's images (main -> out/main/)."""
    env = os.environ.get("FS7_CHANNEL")
    if env:
        return env
    branch = git("rev-parse", "--abbrev-ref", "HEAD", check=False) or "main"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", branch)

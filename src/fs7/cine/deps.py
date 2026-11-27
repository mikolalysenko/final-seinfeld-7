"""What a rendered cut used, and whether it still matches (docs/FMV.md "Consistency and rework").

When a cut renders, Blender reports what it loaded (tools/cine/stage.py `Reads`, `Stage.used`) and
the render adds what the plate came from; `cut.json` keeps it as `deps`:

    "deps": {
      "version": 1, "how": "render" | "adopt", "recorded": "2026-11-13 18:00:00",
      "files":  {"repo:mod/movies/cine/FUNERAL/s01_hold.py": "<sha256[:16]>",     every file the cut's code read or
                 "repo:mod/movies/cine/gang.py": "…",                            imported, the plate's keys, video,
                 "work:movies/FUNERAL/camera.bin": "…"},                         plate functions and subtitles
      "engine": {"repo:tools/cine/stage.py": "…", "repo:src/fs7/cine/render.py": "…",
                 "repo:src/fs7/cine/plates.py": "…"},                            the code that turns all that into pixels
      "cast":   {"susan": {"cast": "susan", "model": "work:movie-cast/cine/susan.blend", "height": 1.65,
                           "parts": {"rig": "…", "body": "…", "head.serene": "…"},   the parts on screen
                           "heads": {"serene": [[2, 269]]}, "fingerprint": 1}},     which head over which frames
      "plate":  {"kind": "clean", "made": "<clean.json digest>", "key": "<clean.digest without FF7's frames>"},
      "blender": "5.2.3 LTS"}

A cut is stale when any of these changed, and `check` says which: "susan head serene changed",
"plate re-cleaned", "stage.py changed (engine)". Tokens are `repo:<path in the checkout>` and
`work:<path under $FS7_WORK>`, so a record made in one worktree is read in another. A head's
change makes only the frames that show it stale (`State.frames`).

An engine or helper change that changes no pixel is declared in `mod/movies/cine/compat.toml`
(`fs7 cine compat FILE --note why`): the new file's hash counts as the old one's.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import config
from .cuts import Cut

VERSION = 1
# the code that turns a cut's inputs into its frames: all of stage.py and plates.py, and of render.py
# only what finishes a frame (its other functions assemble movies and draw sheets)
ENGINE = ("tools/cine/stage.py", "src/fs7/cine/plates.py", "src/fs7/cine/render.py#composite",
          "src/fs7/cine/render.py#finish", "src/fs7/cine/render.py#_bloom", "src/fs7/cine/render.py#_up",
          "src/fs7/cine/render.py#_down")
INPAINT = "src/fs7/previs/render.py#inpaint"       # the box smudge
NOT_FILES = ("tools/cine/stage.py", "tools/cine/fingerprint.py", "tools/cine/look.py")
LOOK = "tools/cine/look.py"                 # engine for the cuts that show a character with a canonical look


def compat_path() -> Path:
    return config.MOD / "movies" / "cine" / "compat.toml"


# ---- tokens and hashes ---------------------------------------------------------------------------

def _roots() -> list[tuple[str, str]]:
    """(kind, folder/) for the checkout and $FS7_WORK, as given and with links resolved."""
    out = []
    for kind, r in (("repo", config.ROOT), ("work", config.WORK)):
        for v in {os.path.abspath(r), os.path.realpath(r)}:
            out.append((kind, v.rstrip(os.sep) + os.sep))
    return out


def token(path) -> str | None:
    """An absolute path -> `repo:rel` (in the checkout) or `work:rel` (under $FS7_WORK); None
    outside both. The deepest root wins ($FS7_WORK may sit inside the checkout)."""
    raw = os.fsdecode(path)
    best = None
    for p in (os.path.abspath(raw), os.path.realpath(raw)):
        for kind, r in _roots():
            if p.startswith(r) and (best is None or len(r) > best[2]):
                best = (kind, p[len(r):], len(r))
        if best:
            break
    return f"{best[0]}:{best[1]}" if best else None


def path_of(tok: str) -> Path:
    kind, _, rel = tok.partition(":")
    if kind not in ("repo", "work"):
        return Path(tok)
    rel = rel.split("#", 1)[0]
    return (config.ROOT if kind == "repo" else config.WORK) / rel


def hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _def_source(text: str, name: str) -> str | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(text, node)
    return None


def content_hash(tok: str, data: bytes) -> str | None:
    """A token's hash from given file contents (`#name`: one top-level def's source only)."""
    if "#" in tok:
        src = _def_source(data.decode("utf-8", "replace"), tok.split("#", 1)[1])
        return hash_bytes(src.encode()) if src is not None else None
    return hash_bytes(data)


def short(tok: str) -> str:
    """What a reason calls a file: FUNERAL/common.py, gang.py, stage.py, work:movies/X/camera.bin."""
    kind, _, rel = tok.partition(":")
    if kind == "repo":
        for pre in ("mod/movies/cine/", "tools/cine/", "src/fs7/cine/", "mod/movies/cast/"):
            if rel.startswith(pre):
                return rel[len(pre):]
        return rel
    return tok


# ---- compat --------------------------------------------------------------------------------------

def read_compat(path: Path | None = None) -> list[dict]:
    import tomllib
    p = path or compat_path()
    if not p.exists():
        return []
    return list(tomllib.loads(p.read_text()).get("same", []))


def add_compat(file: str, old: str, new: str, note: str, who: str = "", path: Path | None = None) -> None:
    p = path or compat_path()
    if not p.exists():
        p.write_text("# Code changes that change no pixel (docs/FMV.md \"Consistency and rework\"): a cut rendered\n"
                     "# with `old` counts as rendered with `new`. Written by `fs7 cine compat FILE --note why`.\n")
    q = lambda s: json.dumps(s, ensure_ascii=False)       # a TOML basic string is a JSON string
    with p.open("a") as fh:
        fh.write(f"\n[[same]]\nfile = {q(file)}\nold = {q(old)}\nnew = {q(new)}\nnote = {q(note)}\n"
                 f"who = {q(who)}\ndate = {q(time.strftime('%Y-%m-%d'))}\n")


def _git_show(rev: str, rel: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(config.ROOT), "show", f"{rev}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def compat(file: str, note: str, rev: str = "HEAD", who: str = "") -> tuple[str, str]:
    """Declare the file as it is now pixel-for-pixel the same as at git `rev`: renders recorded
    with that version stay current. `file` is a repo path (or `path#function`). Returns (old, new)."""
    tok = file if file.startswith(("repo:", "work:")) else f"repo:{file}"
    if not tok.startswith("repo:"):
        raise ValueError("compat is for files in the repo")
    rel = tok[5:].split("#", 1)[0]
    now = path_of(tok)
    if not now.exists():
        raise ValueError(f"no {rel}")
    old_data = _git_show(rev, rel)
    if old_data is None:
        raise ValueError(f"{rel} is not in git at {rev}")
    old, new = content_hash(tok, old_data), content_hash(tok, now.read_bytes())
    if old == new:
        raise ValueError(f"{rel} is the same as at {rev}: nothing to declare")
    add_compat(tok[5:], old, new, note, who)
    return old, new


# ---- the checker ---------------------------------------------------------------------------------

@dataclass
class State:
    cut: Cut
    status: str                    # current | stale | not rendered | partial | untracked
    reasons: list[str] = field(default_factory=list)
    frames: list[int] | None = None   # frames whose inputs changed, when only some did (else all)
    rendered: str = ""

    @property
    def stale(self) -> bool:
        return self.status in ("stale", "not rendered", "partial")

    def line(self) -> str:
        if self.status in ("current", "untracked"):
            return f"current (rendered {self.rendered})" + (", no dependency record: fs7 cine adopt" if self.status == "untracked" else "")
        if self.status == "stale":
            part = f" (frames {spans(self.frames)})" if self.frames else ""
            return f"stale{part}: " + "; ".join(self.reasons)
        return self.status + (": " + "; ".join(self.reasons) if self.reasons else "")


def spans(frames: list[int]) -> str:
    out, run = [], []
    for f in sorted(frames):
        if run and f == run[-1] + 1:
            run.append(f)
        else:
            if run:
                out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = [f]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


class Checker:
    """Compares cuts' records with the files as they are now (hashes, cast part fingerprints and
    the compat table cached for one pass over many cuts)."""

    def __init__(self, blender=None, fingerprint=True, compat_rows: list[dict] | None = None):
        self._hash: dict[str, str | None] = {}
        self._parts: dict[str, dict | None] = {}
        self._blender_exe = blender
        self._blender_version = None
        self.fingerprint = fingerprint
        rows = read_compat() if compat_rows is None else compat_rows
        self.alias: dict[tuple[str, str], str] = {}
        for r in rows:
            f = r["file"] if r["file"].startswith(("repo:", "work:")) else f"repo:{r['file']}"
            self.alias[(f, r["new"])] = r["old"]

    def hash(self, tok: str) -> str | None:
        if tok not in self._hash:
            p = path_of(tok)
            try:
                self._hash[tok] = content_hash(tok, p.read_bytes()) if p.is_file() else None
            except OSError:
                self._hash[tok] = None
        return self._hash[tok]

    def canon(self, tok: str, h: str | None) -> str | None:
        seen = set()
        while h is not None and (tok, h) in self.alias and h not in seen:
            seen.add(h)
            h = self.alias[(tok, h)]
        return h

    def same(self, tok: str, recorded: str) -> bool | None:
        """True when the file still hashes as recorded (or as a declared equivalent); None if gone."""
        now = self.hash(tok)
        if now is None:
            return None
        return now == recorded or self.canon(tok, now) == self.canon(tok, recorded)

    def parts(self, model_tok: str) -> dict | None:
        """A cast model's part fingerprints now (its .parts.json sidecar; fingerprinted with Blender
        when the model has changed since, if allowed)."""
        if model_tok not in self._parts:
            p = path_of(model_tok)
            self._parts[model_tok] = read_parts(p)
            if self._parts[model_tok] is None and p.exists() and self.fingerprint and self._blender_exe:
                fingerprint([p], self._blender_exe)
                self._parts[model_tok] = read_parts(p)
        return self._parts[model_tok]

    def blender_version(self) -> str | None:
        if self._blender_version is None and self._blender_exe:
            r = subprocess.run([str(self._blender_exe), "-b", "--factory-startup", "--version"], capture_output=True, text=True)
            m = re.search(r"Blender (\S+(?: LTS)?)", r.stdout)
            self._blender_version = m.group(1) if m else ""
        return self._blender_version or None

    def check(self, cut: Cut, meta: dict | None = None) -> State:
        from .render import cut_dir
        if meta is None:
            p = cut_dir(cut) / "cut.json"
            try:
                meta = json.loads(p.read_text())
            except (OSError, ValueError):
                meta = None
        if meta is None:
            return State(cut, "not rendered")
        stamp = meta.get("rendered", "")
        if not meta.get("complete"):
            return State(cut, "partial", [f"{meta.get('rendered_frames')} of {cut.frames} frames rendered"], rendered=stamp)
        fdir = cut_dir(cut) / "frames"
        try:
            have = sum(1 for n in os.listdir(fdir) if n[:1].isdigit() and n.endswith(".png"))
        except OSError:
            have = 0
        if have < cut.frames and not (cut_dir(cut) / "cut.mp4").exists():
            return State(cut, "partial", [f"{have} of {cut.frames} finished frames on disk and no cut.mp4: re-render"],
                         rendered=stamp)
        deps = meta.get("deps")
        if not deps:
            if meta.get("digest") == cut.digest():
                return State(cut, "untracked", rendered=stamp)
            return State(cut, "stale", ["the cut or its movie's helpers changed since its render (before dependency "
                                        "tracking)" + legacy_hint(cut, stamp)], rendered=stamp)
        reasons, frames, whole = compare(self, cut, deps)
        if not reasons:
            return State(cut, "current", rendered=stamp)
        return State(cut, "stale", reasons, sorted(frames) if frames and not whole else None, rendered=stamp)


def compare(ck: Checker, cut: Cut, deps: dict) -> tuple[list[str], set[int], bool]:
    """(reasons, frames, whole): what changed since the record; `whole` when every frame is affected."""
    reasons: list[str] = []
    frames: set[int] = set()
    whole = False
    if deps.get("version") != VERSION:
        return ["recorded by an older fs7 cine (re-render or fs7 cine adopt)"], frames, True
    if deps.get("stale"):                    # adopted for `uses` only: the render was already out of date
        return [deps["stale"]], frames, True
    for tok, h in sorted(deps.get("files", {}).items()):
        if h is None:
            reasons.append(f"{short(tok)} is new since its render")
            whole = True
            continue
        s = ck.same(tok, h)
        if s is not True:
            reasons.append(f"{short(tok)} {'removed' if s is None else 'changed'}")
            whole = True
    for tok, h in sorted(deps.get("engine", {}).items()):
        s = ck.same(tok, h)
        if s is not True:
            reasons.append(f"{short(tok)} {'removed' if s is None else 'changed'} (engine; fs7 cine compat if no pixel changes)")
            whole = True
    for actor, e in sorted(deps.get("cast", {}).items()):
        who = actor if actor == e.get("cast", actor) else f"{actor} ({e.get('cast')})"
        p = path_of(e["model"])
        if not p.exists():
            reasons.append(f"{who}: model {short(e['model'])} is missing")
            whole = True
            continue
        if e.get("fingerprint") != FINGERPRINT_VERSION:
            reasons.append(f"{who}: fingerprinted by an older fingerprint.py (fs7 cine adopt --refresh)")
            whole = True
            continue
        now = ck.parts(e["model"])
        if now is None:
            reasons.append(f"{who}: model rebuilt since, not fingerprinted (needs Blender)")
            whole = True
            continue
        canon = canon_of(e.get("cast", actor))
        if e.get("height_from") == "canon" and canon.get("height") is not None \
                and abs(float(canon["height"]) - float(e.get("height", 0))) > 1e-6:
            reasons.append(f"{who}'s canonical height {e.get('height')} -> {canon['height']} m")
            whole = True
        looks = canon.get("look") or {}
        for part in sorted(set(e.get("look", {})) | {p for p in looks if p in e.get("parts", {})}):
            if e.get("look", {}).get(part) != look_digest(looks.get(part)):
                what = f"head {part[5:]}" if part.startswith("head.") else part
                reasons.append(f"{who} {what} look changed (mod/movies/cast/{e.get('cast', actor)}.cine.json)")
                if part.startswith("head."):
                    for a, b in e.get("heads", {}).get(part[5:], []):
                        frames.update(range(a, b + 1))
                else:
                    whole = True
        for part, h in sorted(e.get("parts", {}).items()):
            if now.get(part) == h:
                continue
            what = f"head {part[5:]}" if part.startswith("head.") else part
            reasons.append(f"{who} {what} {'removed' if part not in now else 'changed'}")
            if part.startswith("head."):
                for a, b in e.get("heads", {}).get(part[5:], []):
                    frames.update(range(a, b + 1))
            else:
                whole = True
    pl = deps.get("plate") or {}
    if pl.get("kind") == "clean":
        from . import clean
        now_made = clean_made(cut)
        try:
            spec = clean.spec_of(cut)
            key = clean.digest(cut, spec) if spec else None
        except Exception:
            key = None
        if key != pl.get("key"):
            reasons.append("clean plate's inputs changed (spec, masks or clean.VERSION): the next render re-cleans")
            whole = True
        elif now_made != pl.get("made"):
            reasons.append("plate re-cleaned")
            whole = True
    if deps.get("blender") and ck.blender_version() and ck.blender_version() != deps["blender"]:
        reasons.append(f"Blender {deps['blender']} -> {ck.blender_version()}")
        whole = True
    return reasons, frames, whole


def legacy_hint(cut: Cut, stamp: str) -> str:
    """For a render from before dependency records: which of its movie's files and shared modules
    git says changed after it (a hint, not a record: renders often come before their commit)."""
    if not stamp:
        return ""
    folder = cut.path.parent.relative_to(config.ROOT)
    r = subprocess.run(["git", "-C", str(config.ROOT), "log", f"--since={stamp}", "--name-only", "--format=", "--",
                        f":(glob){folder}/*.py", f":(glob){folder.parent}/*.py"], capture_output=True, text=True)
    names = sorted({Path(x).name for x in r.stdout.split() if x.endswith(".py")})
    if not names:
        return ""
    return "; git since then: " + ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")


def _git(*a) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(config.ROOT), *a], capture_output=True)


def digest_at(cut: Cut, commit: str) -> str | None:
    """`Cut.digest()` over the files as they were at a git commit (None if the cut wasn't there)."""
    import hashlib as _h
    from .cuts import read_cut_dict  # noqa: F401  (the same rule: a .py with a literal CUT is a cut)
    rel = cut.path.relative_to(config.ROOT).as_posix()
    folder = cut.path.parent.relative_to(config.ROOT).as_posix()
    shared = cut.path.parent.parent.relative_to(config.ROOT).as_posix()
    show = lambda p: (lambda r: r.stdout if r.returncode == 0 else None)(_git("show", f"{commit}:{p}"))
    listing = lambda d: _git("ls-tree", "--name-only", commit, d + "/").stdout.decode().split()
    me = show(rel)
    if me is None:
        return None
    h = _h.sha256(me)
    mine = [me]
    for p in sorted(listing(folder)):
        name = p.rsplit("/", 1)[-1]
        if not name.endswith(".py") or name.startswith(".") or p == rel:
            continue
        b = show(p)
        try:
            tree = ast.parse(b)
        except (SyntaxError, ValueError, TypeError):
            continue
        if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CUT" for t in n.targets)
                   for n in tree.body):
            h.update(b)
            mine.append(b)
    if cut.plate.get("clean") is True:
        b = show(rel[:-3] + ".clean.json")
        if b:
            h.update(b)
    names = {m for b in mine for m in re.findall(r"^\s*(?:from|import)\s+(\w+)", b.decode("utf-8", "replace"), re.M)}
    for p in sorted(listing(shared)):
        name = p.rsplit("/", 1)[-1]
        if name.endswith(".py") and name[:-3] in names and not name.startswith("."):
            h.update(show(p) or b"")
    return h.hexdigest()[:16]


def find_commit(cut: Cut, digest: str, limit: int = 120) -> str | None:
    """The newest git commit whose files give the cut the recorded `digest`: what a render from
    before dependency records was made from, when it was made from committed files."""
    folder = cut.path.parent.relative_to(config.ROOT).as_posix()
    r = _git("log", "--format=%H", f"-{limit}", "--", folder, f":(glob){Path(folder).parent.as_posix()}/*.py")
    for c in r.stdout.decode().split():
        if digest_at(cut, c) == digest:
            return c
    return None


def files_at(rec: dict, commit: str) -> dict:
    """A record's repo files hashed as they were at `commit` (a file not there then: None)."""
    out = {}
    for tok in rec.get("files", {}):
        if tok.startswith("repo:"):
            r = _git("show", f"{commit}:{tok[5:].split('#')[0]}")
            out[tok] = content_hash(tok, r.stdout) if r.returncode == 0 else None
        else:
            out[tok] = rec["files"][tok]
    return out


# ---- cast models ---------------------------------------------------------------------------------

def canon_of(cast: str) -> dict:
    """A cast member's canonical definition for the movies: the "movie" section of
    mod/movies/cast/<cast>.cine.json (height, look; stage.py applies it)."""
    p = config.MOD / "movies" / "cast" / f"{cast}.cine.json"
    try:
        return dict(json.loads(p.read_text()).get("movie") or {})
    except (OSError, ValueError):
        return {}


def look_digest(ops) -> str | None:
    """What a part's look ops change, as tools/cine/look.py `digest` hashes them (notes left out)."""
    if not ops:
        return None
    text = json.dumps([{k: v for k, v in op.items() if k != "note"} for op in ops], sort_keys=True)
    return hash_bytes(text.encode())


FINGERPRINT_VERSION = 1            # tools/cine/fingerprint.py VERSION


def read_parts(blend: Path) -> dict | None:
    side = blend.with_suffix(".parts.json")
    try:
        d = json.loads(side.read_text())
        st = blend.stat()
    except (OSError, ValueError):
        return None
    if d.get("blend") != {"size": st.st_size, "mtime_ns": st.st_mtime_ns} or d.get("version") != FINGERPRINT_VERSION:
        return None
    return d.get("parts")


def fingerprint(blends: list[Path], exe) -> dict[str, dict]:
    """Fingerprint cast models with Blender (writes each `<model>.parts.json`)."""
    script = config.ROOT / "tools" / "cine" / "fingerprint.py"
    r = subprocess.run([str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--",
                        *map(str, blends)], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        if line.startswith("PARTS "):
            d = json.loads(line[6:])
            out[d["model"]] = d["parts"]
    if r.returncode:
        raise RuntimeError("fingerprint.py failed:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-15:]))
    return out


# ---- making a record -----------------------------------------------------------------------------

def clean_made(cut: Cut) -> str | None:
    from . import clean
    try:
        return json.loads((clean.cache_dir(cut) / "clean.json").read_text()).get("digest")
    except (OSError, ValueError):
        return None


def _local_imports(path: Path, seen: set[Path]) -> None:
    """A module and the modules beside it or shared in mod/movies/cine/ that it imports, transitively."""
    if path in seen or not path.exists():
        return
    seen.add(path)
    from .cuts import root
    for name in re.findall(r"^\s*(?:from|import)\s+(\w+)", path.read_text(), re.M):
        for d in (path.parent, root()):
            q = d / f"{name}.py"
            if q.exists():
                _local_imports(q, seen)
                break


def plate_inputs(cut: Cut) -> tuple[list[Path], list[str], dict]:
    """What the cut's plate is made from, by its spec: (files, engine tokens, plate record)."""
    from . import clean
    from .cuts import resolve
    p = cut.plate
    files: list[Path] = []
    engine = list(ENGINE)
    rec: dict = {"kind": "ff7"}
    hooks = [s for s in (p.get("fn"), p.get("front"), p.get("over")) if isinstance(s, str) and ":" in s]
    if p.get("clean") and p.get("ff7"):
        spec = clean.spec_of(cut)
        rec = {"kind": "clean", "made": clean_made(cut), "key": clean.digest(cut, spec) if spec else None}
    elif p.get("fn"):
        rec = {"kind": "fn"}
    elif p.get("color") is not None:
        rec = {"kind": "color"}
    elif p.get("video"):
        rec = {"kind": "video"}
        files.append(resolve(p["video"], cut.path.parent))
    elif p.get("keys"):
        rec = {"kind": "keys"}
        folder = resolve(p["keys"], cut.path.parent)
        if p.get("still") is not None:
            use = [p["still"]]
        else:
            have = sorted(int(q.stem[1:]) for q in folder.glob("c*.png") if q.stem[1:].isdigit())
            use = sorted(p.get("use") or [k for k in have if cut.first <= k <= cut.last])
        files += [folder / f"c{k}.png" for k in use]
    elif p.get("hold") is not None:
        rec = {"kind": "hold"}
    elif p.get("retime"):
        rec = {"kind": "retime"}
        if p.get("erase"):
            engine.append(INPAINT)
    elif p.get("erase"):
        rec = {"kind": "smudge"}
        engine.append(INPAINT)
    if p.get("unletter"):
        files.append(config.MOD / "movies" / f"{cut.movie}.toml")
    seen: set[Path] = set()
    for s in hooks:
        from .cuts import root
        module = s.partition(":")[0]
        path = next((d / f"{module}.py" for d in (cut.path.parent, root()) if (d / f"{module}.py").exists()), None)
        if path is not None:
            _local_imports(path, seen)
    files += sorted(seen)
    return files, engine, rec


def record(cut: Cut, inputs: dict, blender: str | None, how: str, extra_files: list | None = None) -> dict:
    """The `deps` of cut.json from what Blender reported (`inputs`: stage.json's) and the plate's spec."""
    pfiles, engine, plate = plate_inputs(cut)
    files: dict[str, str] = {}
    skip = {f"repo:{x}" for x in NOT_FILES}
    for path, h in (inputs.get("files") or {}).items():
        t = token(path)
        if t and t not in skip:
            files[t] = h
    for path in [*pfiles, *(extra_files or [])]:
        t = token(path)
        if t and t not in files and Path(path).is_file():
            files[t] = content_hash(t, Path(path).read_bytes())
    if any(e.get("look") for e in (inputs.get("cast") or {}).values()):
        engine = [*engine, LOOK]
    eng = {}
    for rel in engine:
        t = f"repo:{rel}"
        h = content_hash(t, path_of(t).read_bytes()) if path_of(t).exists() else None
        if h:
            eng[t] = h
    cast = {}
    for actor, e in (inputs.get("cast") or {}).items():
        cast[actor] = {**e, "model": token(e["model"]) or e["model"]}
    return {"version": VERSION, "how": how, "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files,
            "engine": eng, "cast": cast, "plate": plate, "blender": blender,
            "poses": inputs.get("poses") or [], "props": inputs.get("props") or {}, "lights": inputs.get("lights")}


# ---- watching the plate's code read files ---------------------------------------------------------

class Reads:
    """Files the plate code opens while a cut renders (a plate function reading FF7's camera, a
    key folder), outside the cut's own output, the clean-plate cache (recorded by its key) and
    source files (imports are recorded by module)."""

    _installed = False
    current: "Reads | None" = None

    def __init__(self, skip: list[Path]):
        self.skip = sorted({v.rstrip(os.sep) + os.sep for s in skip for v in (os.path.abspath(s), os.path.realpath(s))})
        self.roots = [r for _, r in _roots()]
        self.paths: set[str] = set()

    def __enter__(self):
        import sys
        if not Reads._installed:
            sys.addaudithook(Reads._hook)
            Reads._installed = True
        Reads.current = self
        return self

    def __exit__(self, *exc):
        Reads.current = None

    @staticmethod
    def _hook(event, args):
        me = Reads.current
        if me is None or event != "open":
            return
        try:
            path, mode, flags = args
            if isinstance(path, int) or path is None:
                return
            if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
                return
            if mode is None and isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                return
            Reads.current = None
            try:
                p = os.path.abspath(os.fsdecode(path))
                real = os.path.realpath(p)
            finally:
                Reads.current = me
            if p.endswith((".py", ".pyc")) or "__pycache__" in p:
                return
            if any(x.startswith(s) for s in me.skip for x in (p, real)):
                return
            if any(x.startswith(r) for r in me.roots for x in (p, real)):
                me.paths.add(p)
        except Exception:
            pass


# ---- reverse lookup ------------------------------------------------------------------------------

def uses(query: str, records: list[tuple[Cut, dict | None]]) -> tuple[list[tuple[Cut, list[str]]], list[Cut]]:
    """Which cuts used `query`: a cast member (`susan`, or one head: `susan:serene`), a library pose
    (`kneel_hold`), a prop (`stand`, or its builder `gang.mic_stand`), or a file (a path, or
    what reasons call it: `gang.py`, `FUNERAL/common.py`, `stage.py`). -> ([(cut, what)], cuts
    with no record, which can't say)."""
    q = query.strip()
    who, _, head = q.partition(":")
    as_path = Path(q).expanduser()
    tok = token(as_path.resolve()) if as_path.exists() else None
    hits, unknown = [], []
    for cut, deps in records:
        if not deps:
            unknown.append(cut)
            continue
        what = []
        for actor, e in deps.get("cast", {}).items():
            if who in (actor, e.get("cast")):
                heads = e.get("heads", {})
                if head and head not in heads:
                    continue
                shown = {h: r for h, r in heads.items() if not head or h == head}
                what.append(f"{actor}: " + ", ".join(f"head {h} f{spans([f for a, b in r for f in range(a, b + 1)])}"
                                                      for h, r in sorted(shown.items())))
        if q in deps.get("poses", []):
            what.append(f"pose {q}")
        for name, kind in deps.get("props", {}).items():
            if q in (name, kind) or kind.endswith("." + q):
                what.append(f"prop {name} ({kind})")
        for kind in ("files", "engine"):
            for t in deps.get(kind, {}):
                if t == tok or short(t) == q or t.endswith("/" + q) or t.split(":", 1)[1] == q:
                    what.append(f"{short(t)}" + (" (engine)" if kind == "engine" else ""))
        if what:
            hits.append((cut, what))
    return hits, unknown

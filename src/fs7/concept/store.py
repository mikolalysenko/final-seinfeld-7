"""Where candidates live (the format agreed with T116's board gallery).

    $FS7_WORK/art/<brief id>/concept/
      r<NN>/<brief id>-r<NN>-<kk>.png       a candidate, as generated
      r<NN>/<brief id>-r<NN>-<kk>.json      its record (written after the PNG, tmp + rename)
      r<NN>/round.json                      {round, time, model, direction, quality, cost_usd, ...}
      refs/<name>-<sha1>.png                prepared reference images (layout guides, movie frames)
    $FS7_WORK/art/concept-spend.jsonl       one line per model call: the running total

A candidate id (CA-10-jerry-r01-02) is never reused for other pixels. The
record: id, brief, round, file, time, model, prompt (exactly what was sent),
references (paths relative to $FS7_WORK or the repo), cost_usd, sha1, size
[w, h], seconds, subject, plus backend, quality, direction, usage,
request_id, pass, reference_roles and status (candidate | discarded with
discard_reason). One file per image, no shared index (no locks over NFS).
Nothing here ever holds a secret: every write goes through
guard.assert_no_secrets.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .. import config
from . import guard
from .brief import Brief

SCHEMA = 1
LEDGER = "concept-spend.jsonl"
CAND_RE = re.compile(r"^(?P<brief>[A-Za-z0-9_.-]+?)-r(?P<round>\d{2,})-(?P<k>\d{2,})$")


def art_root() -> Path:
    return config.WORK / "art"


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj, where: str | None = None) -> None:
    text = json.dumps(obj, indent=1, ensure_ascii=False)
    guard.assert_no_secrets(text, where or str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text + "\n")
    os.replace(tmp, path)


def subject_of(b: Brief) -> str | None:
    """The board subject a brief belongs to (jerry, summon/shiva), or None for a
    sheet no subject claims (CA-01 style bible, props): the board files those
    under concept/<CA id>."""
    from ..review import concept_subjects, match_concept
    subjects = concept_subjects()
    keys = {s.key for s in subjects}
    if b.subject in keys:
        return b.subject
    for a in b.assets:
        k = a.split("/", 1)[1] if a.startswith("concept/") else ""
        if k in keys:
            return k
    if b.ca:
        _, who = match_concept(f"{b.id}.png" if b.id.startswith("CA-") else f"{b.ca}-{b.id}.png", subjects)
        if len(who) == 1:
            return who[0].key
    return None


def board_asset(b: Brief) -> str:
    """The board asset whose stage the candidates are for: a keyframe's shot (its keyframe stage), else
    the concept asset of the subject (concept/<subject>, or concept/<CA id> off the board)."""
    if b.kind == "keyframe" and b.assets:
        return b.assets[0]
    s = subject_of(b)
    return f"concept/{s}" if s else f"concept/{b.ca or b.id}"


def folder(brief_id: str) -> Path:
    return art_root() / brief_id / "concept"


def cid(brief_id: str, rnd: int, k: int) -> str:
    return f"{brief_id}-r{rnd:02d}-{k:02d}"


def parse_cid(c: str) -> tuple[str, int, int]:
    m = CAND_RE.match(c)
    if not m:
        raise KeyError(f"{c!r}: a candidate id is <brief id>-r<NN>-<kk> (CA-10-jerry-r01-02)")
    return m.group("brief"), int(m.group("round")), int(m.group("k"))


def round_dir(brief_id: str, rnd: int) -> Path:
    return folder(brief_id) / f"r{rnd:02d}"


def next_round(brief_id: str) -> int:
    d = folder(brief_id)
    rounds = [int(p.name[1:]) for p in d.glob("r[0-9]*") if p.is_dir() and p.name[1:].isdigit()] if d.is_dir() else []
    return max(rounds, default=0) + 1


CLAIM_LOCK = Path(os.environ.get("FS7_CONCEPT_LOCK", Path(tempfile.gettempdir()) / "fs7-concept-claim.lock"))


def claim_round(brief_id: str, info: dict) -> int:
    """Take the next round number for a brief. Runs on this machine take turns
    (a lock on the local disk: two simultaneous NFS mkdirs of the same folder
    both succeeded once), and the round's folder is made exclusively."""
    import fcntl
    folder(brief_id).mkdir(parents=True, exist_ok=True)
    with open(CLAIM_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            rnd = next_round(brief_id)
            while True:
                try:
                    round_dir(brief_id, rnd).mkdir()
                    break
                except FileExistsError:
                    rnd += 1
            write_round(brief_id, rnd, info)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return rnd


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def add_candidate(record: dict, png: bytes) -> dict:
    """Write the PNG, then its record next to it. Returns the record."""
    brief, rnd, k = parse_cid(record["id"])
    d = round_dir(brief, rnd)
    d.mkdir(parents=True, exist_ok=True)
    image = d / f"{record['id']}.png"
    while image.exists() or image.with_suffix(".json").exists():     # never reuse an id: take the next free one
        k += 1
        record = {**record, "id": cid(brief, rnd, k), "variant": k}
        image = d / f"{record['id']}.png"
    from PIL import Image
    import io
    size = list(Image.open(io.BytesIO(png)).size)
    record = {**record, "file": image.name, "sha1": sha1(png), "size": size}
    guard.assert_no_secrets(json.dumps(record), f"record {record['id']}")
    tmp = image.with_name(f".{image.name}.{os.getpid()}.tmp")
    tmp.write_bytes(png)
    os.replace(tmp, image)
    write_json(image.with_suffix(".json"), record)
    return record


def write_round(brief_id: str, rnd: int, info: dict) -> None:
    write_json(round_dir(brief_id, rnd) / "round.json", {"round": rnd, **info})


def records(brief_pattern: str | None = None) -> list[dict]:
    """Every candidate record (newest round last), optionally for briefs matching a glob."""
    import fnmatch
    root = art_root()
    out = []
    if not root.is_dir():
        return out
    for meta in sorted(root.glob("*/concept/r*/*.json")):
        if meta.name == "round.json" or meta.name.startswith("."):
            continue
        try:
            rec = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        if brief_pattern and not (fnmatch.fnmatch(rec.get("brief", ""), brief_pattern)
                                  or rec.get("id") == brief_pattern or rec.get("subject") == brief_pattern):
            continue
        rec["_dir"] = str(meta.parent)
        out.append(rec)
    return out


def find(c: str) -> dict:
    brief, rnd, _ = parse_cid(c)
    meta = round_dir(brief, rnd) / f"{c}.json"
    try:
        rec = json.loads(meta.read_text())
    except (OSError, ValueError):
        raise KeyError(f"no candidate {c} ({meta})") from None
    rec["_dir"] = str(meta.parent)
    return rec


def image_path(rec: dict) -> Path:
    return Path(rec["_dir"]) / rec["file"]


def update(c: str, **changes) -> dict:
    rec = find(c)
    d = Path(rec.pop("_dir"))
    rec.update(changes)
    write_json(d / f"{c}.json", rec)
    rec["_dir"] = str(d)
    return rec


def read_round(brief_id: str, rnd: int) -> dict:
    try:
        d = json.loads((round_dir(brief_id, rnd) / "round.json").read_text())
    except (OSError, ValueError):
        d = {}
    return d if isinstance(d, dict) else {}


def rounds(brief_id: str) -> list[int]:
    d = folder(brief_id)
    if not d.is_dir():
        return []
    return sorted(int(p.name[1:]) for p in d.glob("r[0-9]*") if p.is_dir() and p.name[1:].isdigit())


def supersede(brief_id: str, rnd: int, by: int | None, reason: str, who: str) -> int:
    """Mark a round superseded (T121, agreed with T120's review queue): round.json and every candidate
    sidecar of the round get superseded = {by, time, who, reason}; the board hides such rounds by default.
    by=None clears the mark. Returns the number of candidates marked."""
    mark = None if by is None else {"by": by, "time": now(), "who": who, "reason": reason}
    info = read_round(brief_id, rnd)
    if info or (round_dir(brief_id, rnd) / "round.json").exists():
        write_round(brief_id, rnd, {**{k: v for k, v in info.items() if k != "round"}, "superseded": mark})
    n = 0
    for meta in sorted(round_dir(brief_id, rnd).glob("*.json")):
        if meta.name == "round.json" or meta.name.startswith("."):
            continue
        try:
            rec = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        rec["superseded"] = mark
        write_json(meta, rec)
        n += 1
    return n


# -- spend ---------------------------------------------------------------------------------------------

def ledger_path() -> Path:
    return art_root() / LEDGER


def log_spend(entry: dict) -> None:
    line = json.dumps(entry, ensure_ascii=False)
    guard.assert_no_secrets(line, "spend ledger")
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(line + "\n")


def spend(pass_name: str | None = None) -> dict:
    """Totals from the ledger (one pass, or everything): images, USD, by model."""
    out = {"images": 0, "usd": 0.0, "failed": 0, "by_model": {}}
    try:
        lines = ledger_path().read_text().splitlines()
    except OSError:
        lines = []
    for ln in lines:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if pass_name and e.get("pass") != pass_name:
            continue
        m = out["by_model"].setdefault(e.get("model") or "?", {"images": 0, "usd": 0.0})
        if e.get("ok", True):
            out["images"] += 1
            m["images"] += 1
        else:
            out["failed"] += 1
        out["usd"] = round(out["usd"] + (e.get("cost_usd") or 0.0), 6)
        m["usd"] = round(m["usd"] + (e.get("cost_usd") or 0.0), 6)
    return out

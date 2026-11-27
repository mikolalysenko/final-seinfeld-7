"""The ideas tracker (T320): concepts, pitches and plot ideas, one entry each, with Mikola's decisions.

    mod/ideas/<area>.toml                 in the repo: what agents read and write (`[[idea]]` entries)
    $FS7_WORK/ideas/inbox/<ref>.json      the inbox: what the studio's Ideas board adds (the studio's checkout
                                          is read-only, like the cine notes of T296); one file per action

An entry:

    [[idea]]
    id = "snap-barret-1-1"        # unique across every file, never changed
    kind = "snap"                 # KINDS
    title = "George 1-1: Human Fund (Big Shot)"
    status = "proposed"           # STATUSES: idea -> proposed -> approved -> building -> built, or rejected / parked
    pitch = "..."                 # the pitch, markdown
    options = ["Human Fund", "Money for People"]   # names or variants to pick from
    recommended = "Human Fund"    # the agent's pick among the options
    picked = ""                   # Mikola's pick (the board, through `fs7 ideas sync`)
    decision = ""                 # what was decided, in a line; quote = Mikola's words; decided = the date; by = who
    source = "docs/SNAP_PITCHES.md (T316)"
    tasks = ["T316"]              # tasks it came from or that build it
    refs = ["snap:barret:1-1"]    # what it is about: condition:<FF7 key>, snap:<ff7 who>:<slot>, cameo:<summon key>,
                                  # movie:<NAME>, item:<n>, boss:<key>, cast:<key>, music:<cue> (the Design tab
                                  # shows the idea beside it)
    links = ["#cameos/knights"]   # studio deep links or repo paths
    tags = ["to-revisit"]
    updated = "2026-11-14 12:00:00"   # last decision; an inbox action older than this is already folded in
    [idea.snap]                   # kind-specific details (a Snap pitch: who, slot, ff7, gag, build, risk, ...)
    [[idea.comment]]              # who, date, text, ref (the inbox action it came from)

`fs7 ideas sync` (in a task worktree) folds the inbox's actions into these files; the studio shows them at
once, marked "not synced yet", by applying the same actions on top of the checkout's files. `fs7 ideas doc`
writes docs/SNAP_PITCHES.md's per-Snap sections and summary from mod/ideas/snaps.toml. The files are written
by `fmt`/`sync` in one canonical layout: keep comments in the header above the first entry, where they survive.
"""
from __future__ import annotations

import json
import re
import secrets
import time
import tomllib
from pathlib import Path

from . import config

KINDS = ("snap", "plot", "cameo", "boss", "joke", "music", "naming", "movie")
STATUSES = ("idea", "proposed", "approved", "building", "built", "rejected", "parked")
OPEN = ("idea", "proposed", "approved", "building")
ACTIONS = {"approve": "approved", "reject": "rejected", "park": "parked", "reopen": "proposed"}
KEYS = ("id", "kind", "title", "status", "pitch", "options", "recommended", "picked", "decision", "quote", "decided",
        "by", "source", "tasks", "refs", "links", "tags", "updated")
SNAP_KEYS = ("who", "slot", "ff7", "limit", "summary", "ff7_does", "gag", "build", "risk", "names", "help",
             "alternate", "extra")
ID = re.compile(r"^[a-z0-9][a-z0-9._-]{1,80}$")


class IdeasError(ValueError):
    pass


# -- reading -------------------------------------------------------------------------------------------------

def folder(mod: Path | None = None) -> Path:
    return (mod or config.MOD) / "ideas"


def files(mod: Path | None = None) -> list[Path]:
    d = folder(mod)
    return sorted(p for p in d.glob("*.toml") if not p.name.startswith(".")) if d.is_dir() else []


def read_file(path: Path) -> dict:
    """{"header": comment lines, "about": {"note": shown above the file's ideas}, "groups": {...}, "ideas": [...]} of one file (IdeasError if it can't be read)."""
    try:
        text = path.read_text(encoding="utf-8")
        data = tomllib.loads(text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise IdeasError(f"{path.name}: {e}") from None
    header = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            header.append(line)
        else:
            break
    while header and not header[-1].strip():
        header.pop()
    ideas = data.get("idea", [])
    if not isinstance(ideas, list):
        raise IdeasError(f"{path.name}: [[idea]] must be an array of tables")
    for i in ideas:
        i["file"] = path.name
    return {"header": header, "about": data.get("about", {}), "groups": data.get("group", {}), "ideas": ideas}


def load(mod: Path | None = None) -> list[dict]:
    """Every entry of every file, in file order; IdeasError on a file that doesn't parse or validate."""
    out = []
    for p in files(mod):
        out += read_file(p)["ideas"]
    problems = validate(out)
    if problems:
        raise IdeasError("; ".join(problems[:8]) + (f" (+{len(problems) - 8} more)" if len(problems) > 8 else ""))
    return out


def validate(ideas: list[dict]) -> list[str]:
    problems, seen = [], {}
    for i in ideas:
        where = f"{i.get('file', '?')}: {i.get('id', '(no id)')}"
        iid = i.get("id")
        if not isinstance(iid, str) or not ID.match(iid):
            problems.append(f"{where}: id must be lower-case letters, digits, . _ -")
        elif iid in seen:
            problems.append(f"{where}: id also in {seen[iid]}")
        else:
            seen[iid] = i.get("file", "?")
        if i.get("kind") not in KINDS:
            problems.append(f"{where}: kind {i.get('kind')!r} not one of {', '.join(KINDS)}")
        if i.get("status") not in STATUSES:
            problems.append(f"{where}: status {i.get('status')!r} not one of {', '.join(STATUSES)}")
        if not str(i.get("title", "")).strip():
            problems.append(f"{where}: no title")
        for k in ("options", "tasks", "refs", "links", "tags"):
            if not isinstance(i.get(k, []), list):
                problems.append(f"{where}: {k} must be a list")
        unknown = set(i) - set(KEYS) - {"file", "snap", "comment"}
        if unknown:
            problems.append(f"{where}: unknown keys {', '.join(sorted(unknown))}")
        if i.get("picked") and i.get("options") and i["picked"] not in i["options"]:
            pass                                     # a pick of his own words is fine: it shows as written
        if i.get("kind") == "snap" and not isinstance(i.get("snap", {}), dict):
            problems.append(f"{where}: [idea.snap] must be a table")
    return problems


# -- writing (one canonical layout, so sync can rewrite a file without losing anything) ------------------------

def _q(s: str) -> str:
    if "\n" in s:
        body = s.replace("\\", "\\\\").replace('"""', '""\\"')
        return '"""\n' + body + '"""'
    return json.dumps(s, ensure_ascii=False)


def _v(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return _q(v)
    if isinstance(v, list):
        parts = [_v(x) for x in v]
        one = "[" + ", ".join(parts) + "]"
        if len(one) <= 100 and "\n" not in one:
            return one
        return "[\n" + "".join(f"  {p},\n" for p in parts) + "]"
    raise IdeasError(f"can't write {type(v).__name__} {v!r}")


def _table(d: dict, order: tuple[str, ...]) -> list[str]:
    out = []
    for k in list(order) + sorted(set(d) - set(order)):
        if k in ("file", "snap", "comment") or k not in d:
            continue
        v = d[k]
        if v in ("", [], None):
            continue
        out.append(f"{k} = {_v(v)}")
    return out


def dumps(doc: dict) -> str:
    parts = ["\n".join(doc.get("header", []))] if doc.get("header") else []
    if doc.get("about"):
        parts.append("[about]\n" + "\n".join(_table(doc["about"], ("note",))))
    for key, g in (doc.get("groups") or {}).items():
        parts.append(f"[group.{key}]\n" + "\n".join(_table(g, ("heading", "label", "intro"))))
    for i in doc["ideas"]:
        block = ["[[idea]]"] + _table(i, KEYS)
        if i.get("snap"):
            block += ["", "[idea.snap]"] + _table(i["snap"], SNAP_KEYS)
        for c in i.get("comment", []):
            block += ["", "[[idea.comment]]"] + _table(c, ("who", "date", "text", "ref"))
        parts.append("\n".join(block))
    return "\n\n".join(parts) + "\n"


def write_file(path: Path, doc: dict) -> None:
    text = dumps(doc)
    tomllib.loads(text)                           # never write a file that doesn't read back
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# -- the inbox ------------------------------------------------------------------------------------------------

def inbox_dir() -> Path:
    import os
    env = os.environ.get("FS7_IDEAS_INBOX")           # tests and trial studios point it elsewhere
    return Path(env) if env else config.WORK / "ideas" / "inbox"


def now() -> str:
    """Local time with microseconds: an action and an agent's change in the same second still order."""
    t = time.time()
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1e6):06d}"


def add_event(idea_id: str, action: str, who: str = "", text: str = "", option: str = "", status: str = "",
              root: Path | None = None) -> dict:
    """One action from the board into the inbox: approve / reject / park / reopen [+ option, text as his quote],
    pick (option), status (any of STATUSES), comment (text)."""
    if action not in (*ACTIONS, "pick", "status", "comment"):
        raise IdeasError(f"unknown action {action!r}")
    if not ID.match(idea_id or ""):
        raise IdeasError(f"bad idea id {idea_id!r}")
    if action == "pick" and not option.strip():
        raise IdeasError("pick needs an option")
    if action == "comment" and not text.strip():
        raise IdeasError("a comment needs text")
    if action == "status" and status not in STATUSES:
        raise IdeasError(f"status must be one of {', '.join(STATUSES)}")
    d = root or inbox_dir()
    d.mkdir(parents=True, exist_ok=True)
    ref = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    ev = {"ref": ref, "id": idea_id, "action": action, "who": who.strip()[:60] or "mikola", "time": now()}
    for k, v in (("text", text.strip()[:4000]), ("option", option.strip()[:200]), ("status", status)):
        if v:
            ev[k] = v
    tmp = d / f".{ref}.tmp"
    tmp.write_text(json.dumps(ev, ensure_ascii=False, indent=1))
    tmp.rename(d / f"{ref}.json")
    return ev


def events(root: Path | None = None) -> list[dict]:
    d = root or inbox_dir()
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        if p.name.startswith("."):
            continue
        try:
            ev = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(ev, dict) and ev.get("id") and ev.get("action"):
            out.append(ev)
    return sorted(out, key=lambda e: (e.get("time", ""), e.get("ref", "")))


def _applies(i: dict, ev: dict) -> bool:
    if ev["action"] == "comment":
        return ev.get("ref") not in {c.get("ref") for c in i.get("comment", [])}
    return ev.get("time", "") > str(i.get("updated", ""))


def apply(ideas: list[dict], evs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Fold actions into the entries (in place). Returns (the actions that changed something, those whose idea
    is unknown). An action older than its idea's `updated` is already in the file and changes nothing."""
    by_id = {i["id"]: i for i in ideas}
    done, unknown = [], []
    for ev in evs:
        i = by_id.get(ev["id"])
        if i is None:
            unknown.append(ev)
            continue
        if not _applies(i, ev):
            continue
        who, day, text = ev.get("who", ""), ev.get("time", "")[:10], ev.get("text", "")
        a = ev["action"]
        if a == "comment":
            i.setdefault("comment", []).append({"who": who, "date": ev.get("time", "")[:19], "text": text, "ref": ev["ref"]})
        else:
            if a == "pick" or ev.get("option"):
                i["picked"] = ev.get("option", "")
            if a in ACTIONS or a == "status":
                i["status"] = ACTIONS.get(a) or ev["status"]
                verb = {"approve": "Approved", "reject": "Rejected", "park": "Parked", "reopen": "Reopened"}.get(
                    a, f"Status set to {i['status']}")
                i["decision"] = verb + (f": {ev['option']}" if ev.get("option") else "")
                i["quote"], i["decided"], i["by"] = text, day, who
            elif a == "pick":
                i["decision"] = f"Picked {ev['option']}"
                i["decided"], i["by"] = day, who
                if text:
                    i["quote"] = text
            i["updated"] = ev.get("time", "")
        done.append(ev)
    return done, unknown


def merged(mod: Path | None = None, root: Path | None = None) -> dict:
    """The entries with the inbox applied on top, for the board: each touched entry carries `pending`
    (the actions not folded into this checkout's files yet)."""
    ideas = load(mod)
    evs = events(root)
    pend: dict[str, list[dict]] = {}
    for ev in evs:
        i = next((x for x in ideas if x["id"] == ev["id"]), None)
        if i is not None and _applies(i, ev):
            pend.setdefault(ev["id"], []).append(ev)
    done, unknown = apply(ideas, evs)
    for i in ideas:
        if i["id"] in pend:
            i["pending"] = pend[i["id"]]
    return {"ideas": ideas, "pending": len(done), "unknown": unknown}


def sync(mod: Path | None = None, root: Path | None = None, dry_run: bool = False) -> dict:
    """Fold the inbox into mod/ideas/*.toml. Returns {"applied": [...], "unknown": [...], "files": [...]}."""
    paths = files(mod)
    docs = {p: read_file(p) for p in paths}
    every = [i for d in docs.values() for i in d["ideas"]]
    problems = validate(every)
    if problems:
        raise IdeasError("; ".join(problems))
    done, unknown = apply(every, events(root))
    touched = sorted({i["file"] for i in every if any(e["id"] == i["id"] for e in done)})
    if not dry_run:
        for p, d in docs.items():
            if p.name in touched:
                write_file(p, d)
    return {"applied": done, "unknown": unknown, "files": touched}


def fmt(mod: Path | None = None) -> list[str]:
    """Rewrite every file in the canonical layout; the names of those that changed."""
    changed = []
    for p in files(mod):
        d = read_file(p)
        text = dumps(d)
        if text != p.read_text(encoding="utf-8"):
            write_file(p, d)
            changed.append(p.name)
    return changed


def set_status(idea_id: str, status: str, who: str, note: str = "", mod: Path | None = None) -> Path:
    """An agent's change (fs7 ideas set): status, and `updated` so older inbox actions stay folded."""
    if status not in STATUSES:
        raise IdeasError(f"status must be one of {', '.join(STATUSES)}")
    for p in files(mod):
        d = read_file(p)
        for i in d["ideas"]:
            if i["id"] == idea_id:
                i["status"], i["updated"] = status, now()
                if note:
                    i.setdefault("comment", []).append({"who": who, "date": now()[:19], "text": note})
                write_file(p, d)
                return p
    raise IdeasError(f"no idea {idea_id}")


# -- docs/SNAP_PITCHES.md from mod/ideas/snaps.toml ----------------------------------------------------------

SNAP_FILE = "snaps.toml"
SNAP_DOC = "docs/SNAP_PITCHES.md"
MARK = "<!-- ideas:{0} (generated by `uv run fs7 ideas doc` from mod/ideas/snaps.toml: edit there) -->"
END = "<!-- /ideas:{0} -->"


def snap_name(i: dict) -> str:
    return i.get("picked") or i.get("recommended") or ""


def _heading(i: dict, label: str) -> str:
    s = i["snap"]
    if s["slot"] == "reel":
        return f"### {label} reel · {s['ff7']}"
    if s["slot"].startswith("slots: "):
        return f"### {label} Slots outcome · {s['ff7']} → {snap_name(i)}"
    return f"### {label} {s['slot']} · {s['ff7']} → {snap_name(i)}"


def _status_line(i: dict) -> str:
    bits = []
    if i["status"] != "proposed" or i.get("decision"):
        bits.append(f"**Status:** {i['status']}")
    if i.get("decision"):
        d = i["decision"] + (f" ({i.get('by') or 'Mikola'}, {i['decided']})" if i.get("decided") else "")
        bits.append(d + (f': "{i["quote"]}"' if i.get("quote") else ""))
    if i.get("picked") and i.get("picked") != i.get("recommended") and not i.get("decision", "").endswith(i["picked"]):
        bits.append(f"picked *{i['picked']}* (recommended *{i.get('recommended')}*)")
    return " · ".join(bits)


def snap_sections(doc: dict) -> tuple[str, str]:
    """(the summary table, every character's section) for the doc."""
    groups = doc.get("groups") or {}
    rows = ["| Who · slot | Name | The gag | Risk | Status |", "| --- | --- | --- | --- | --- |"]
    body = []
    current = None
    for i in doc["ideas"]:
        s = i.get("snap")
        if i.get("kind") != "snap" or not s or s.get("who") not in groups:
            continue
        g = groups[s["who"]]
        label = g.get("label", s["who"])
        rows.append(f"| {label} {s['slot']} | {snap_name(i)} | {s.get('summary', '')} | {s.get('risk', '')} | {i['status']} |")
        if s["who"] != current:
            current = s["who"]
            body += ["---", "", f"## {g.get('heading', label)}", ""]
            if g.get("intro"):
                body += [g["intro"].strip(), ""]
        body += [_heading(i, label), ""]
        st = _status_line(i)
        if st:
            body += [st, ""]
        for key, lab in (("ff7_does", "FF7:"), ("gag", "The gag:"), ("build", "Build:")):
            if s.get(key):
                txt = s[key].strip()
                body += [f"**{lab}**" + ("\n" if txt[:2] in ("1.", "- ") else " ") + txt, ""]
        if s.get("names"):
            body += [f"**Names:** {s['names'].strip()}", ""]
        if s.get("help"):
            body += [f"**Help:** {s['help'].strip()}", ""]
        if s.get("alternate"):
            body += [f"**Alternate:** {s['alternate'].strip()}", ""]
        for x in s.get("extra", []):
            body += [x.strip(), ""]
    return "\n".join(rows), "\n".join(body).rstrip() + "\n"


def render_doc(text: str, doc: dict) -> str:
    summary, sections = snap_sections(doc)
    for name, content in (("summary", summary), ("snaps", sections)):
        a, b = MARK.format(name), END.format(name)
        if a not in text or b not in text:
            raise IdeasError(f"{SNAP_DOC}: missing the {a} ... {b} markers")
        head, rest = text.split(a, 1)
        _, tail = rest.split(b, 1)
        text = head + a + "\n" + content.rstrip("\n") + "\n" + b + tail
    return text


def write_doc(mod: Path | None = None, root: Path | None = None, check: bool = False) -> bool:
    """Regenerate the doc's generated blocks; with check, only say whether it is current (True = current)."""
    path = (root or config.ROOT) / SNAP_DOC
    doc = read_file(folder(mod) / SNAP_FILE)
    old = path.read_text(encoding="utf-8")
    new = render_doc(old, doc)
    if check:
        return new == old
    if new != old:
        path.write_text(new, encoding="utf-8")
    return True


# -- the CLI ---------------------------------------------------------------------------------------------------

def add_parser(sub) -> None:
    s = sub.add_parser("ideas", help="the ideas tracker (mod/ideas/*.toml): list, show, inbox, sync, set, doc, fmt "
                                     "(docs/STUDIO.md \"Ideas\")")
    s.add_argument("action", choices=["list", "show", "inbox", "sync", "set", "doc", "fmt"])
    s.add_argument("id", nargs="?")
    s.add_argument("--kind", help="list: only this kind")
    s.add_argument("--status", help="list: only these statuses (comma-separated); set: the new status")
    s.add_argument("--who", default="", help="set: who is writing")
    s.add_argument("--note", default="", help="set: a comment to add")
    s.add_argument("--dry-run", action="store_true", help="sync: say what would change")
    s.add_argument("--check", action="store_true", help="doc: fail if docs/SNAP_PITCHES.md is out of date")
    s.add_argument("--force", action="store_true", help="sync: also on main (normally only in a task worktree)")
    s.set_defaults(fn=cli)


def cli(args) -> None:
    import sys
    a = args.action
    if a == "list":
        want = set(args.status.split(",")) if args.status else None
        rows = merged()["ideas"]
        for i in rows:
            if (args.kind and i["kind"] != args.kind) or (want and i["status"] not in want):
                continue
            mark = " *" if i.get("pending") else ""
            print(f"{i['status']:9} {i['kind']:7} {i['id']:34} {i['title']}{mark}")
        print("(* = a board action not synced into mod/ideas yet: fs7 ideas sync in a task worktree)")
    elif a == "show":
        i = next((x for x in merged()["ideas"] if x["id"] == args.id), None)
        if i is None:
            sys.exit(f"no idea {args.id}")
        print(json.dumps({k: v for k, v in i.items()}, indent=1, ensure_ascii=False))
    elif a == "inbox":
        m = merged()
        for i in m["ideas"]:
            for ev in i.get("pending", []):
                extra = " ".join(f"{k}={ev[k]!r}" for k in ("option", "status", "text") if ev.get(k))
                print(f"{ev['time']} {ev['who']:10} {ev['action']:8} {i['id']:34} {extra}")
        for ev in m["unknown"]:
            print(f"{ev['time']} {ev['who']:10} {ev['action']:8} {ev['id']:34} (no such idea)")
        print(f"{m['pending']} action(s) not in this checkout's mod/ideas yet ({inbox_dir()})")
    elif a == "sync":
        from .tasks import channel
        if channel() == "main" and not args.force and not args.dry_run:
            sys.exit("fs7 ideas sync writes mod/ideas: run it in a task worktree (fs7 task start), or --force")
        r = sync(dry_run=args.dry_run)
        for ev in r["applied"]:
            print(f"{'would fold' if args.dry_run else 'folded'} {ev['time']} {ev['who']} {ev['action']} {ev['id']}"
                  + (f" {ev.get('option') or ev.get('status') or ''}" if ev.get("option") or ev.get("status") else ""))
        for ev in r["unknown"]:
            print(f"skipped {ev['ref']}: no idea {ev['id']}")
        if r["files"] and not args.dry_run:
            print("changed: " + ", ".join(f"mod/ideas/{f}" for f in r["files"]))
            if SNAP_FILE in r["files"]:
                write_doc()
                print(f"regenerated {SNAP_DOC}")
        if not r["applied"]:
            print("nothing to fold in")
    elif a == "set":
        if not args.id or not args.status:
            sys.exit("fs7 ideas set ID --status STATUS --who NAME [--note TEXT]")
        p = set_status(args.id, args.status, args.who or "agent", args.note)
        print(f"{args.id}: {args.status} in mod/ideas/{p.name}")
        if p.name == SNAP_FILE:
            write_doc()
    elif a == "doc":
        ok = write_doc(check=args.check)
        if args.check and not ok:
            sys.exit(f"{SNAP_DOC} is out of date: uv run fs7 ideas doc")
        print(f"{SNAP_DOC}: {'current' if args.check else 'written'}")
    elif a == "fmt":
        ch = fmt()
        print("rewrote " + ", ".join(ch) if ch else "all canonical")

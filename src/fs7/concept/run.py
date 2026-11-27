"""fs7 concept: generate candidates from briefs, review them, export picks.

    gen     brief(s) -> N candidates each (one model call per image), on the NAS
    list    candidates by subject and brief (status, model, cost, export)
    show    one candidate's or brief's prompt, references and files
    submit  export candidates small to mod/graphics/concept/<brief>-r<R>v<N>.png and mark the
            concept stage ready (the board shows them before a pick)
    pick    export the chosen candidate as mod/graphics/concept/<brief>.png (replacing that brief's
            submitted candidates) and mark the concept stage ready; --from-board takes the picks
            made on the review board (T116)
    discard set a candidate aside with a reason (likeness, branding, broken)
    sheet   a contact sheet of candidates (for a quick look)
    spend   images and USD so far, from the ledger
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from .. import config
from . import guard, measure, models, store
from .brief import Brief, resolve
from .prompt import (DIRECTIONS, FRAME_KINDS, STORY_OBJECTS, FrameError, Prompt, build, mentions, picked_sheet,
                     story_objects, storyboard_text)
from .refs import Ref, rel, shot_info

EXPORT_MAX = 1024              # px on the long side for a pick in git
SUBMIT_MAX = 768               # candidates submitted for review (several per brief; ~230 KB each)
DEFAULT_PASS = "T115-first"           # --pass names a later pass (T117-named)
CAP_IMAGES = 150
CAP_USD = 30.0
# docs/FMV.md step 3: key_last.png too for long or loop shots. Long = over 3 s (more than 45 frames at 15 fps), the
# line T114's keyframe briefs drew ("and key_last.png ..., since the shot is long or moves"); loop = a silent .STR.
LONG_SHOT_FRAMES = 46


AGENT_PICK = "agent-pick"        # a provisional pick by an agent (review is non-blocking; Mikola's decisions win)
DECISIONS = ("pick", "reject", "reset", AGENT_PICK)


class ConceptError(RuntimeError):
    pass


@dataclass
class Caps:
    pass_name: str = DEFAULT_PASS
    images: int = CAP_IMAGES
    usd: float = CAP_USD


class _Budget:
    """Spend so far in the pass plus calls in flight; refuses a call that could
    cross a cap (an in-flight call is counted at the worst cost seen so far)."""

    def __init__(self, caps: Caps):
        self.caps = caps
        s = store.spend(caps.pass_name)
        self.images, self.usd = s["images"], s["usd"]
        self.inflight = 0
        self.worst = 0.0
        self.lock = threading.Lock()

    def take(self) -> bool:
        with self.lock:
            if self.images + self.inflight >= self.caps.images:
                return False
            if self.usd + (self.inflight + 1) * self.worst > self.caps.usd:
                return False
            self.inflight += 1
            return True

    def done(self, cost: float, ok: bool) -> None:
        with self.lock:
            self.inflight -= 1
            self.images += 1 if ok else 0
            self.usd += cost
            self.worst = max(self.worst, cost)


def _sha1(path: Path | None) -> str | None:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()[:16] if path else None
    except OSError:
        return None


def is_frame(b: Brief) -> bool:
    return b.kind == "keyframe" or (b.kind == "style" and any(k.lower().startswith("shot-") for k in b.templates))


def waiting_for(b: Brief, brief_dirs: list[Path] | None = None, last: bool = False) -> list[str]:
    """A keyframe waits until everyone in it (people, bosses, cameos) has a picked sheet: Mikola's pick or,
    since review must not block (Mikola, 2026-11-07), an agent's provisional pick. Either one is exported as
    mod/graphics/concept/<brief id>.png; a pick recorded on the board but not exported yet counts too. "In it"
    is the brief's cast (cast_last for `last`) when it names one, else everyone it depends on."""
    if b.kind != "keyframe":
        return []
    ids = (b.cast_last if last else b.cast)
    if ids is None:
        ids = b.depends
    deps = [d for d in resolve(ids, brief_dirs) if d.kind in FRAME_KINDS] if ids else []
    return [d.id for d in deps if pick_image(d) is None]


def needs_last(b: Brief) -> bool | None:
    """Does the shot need key_last.png too (docs/FMV.md step 3: long or loop shots)? None without the extraction."""
    if not b.movie:
        return None
    info = shot_info(b.movie, b.shot)
    if info is None:
        return None
    return info.get("frames", 0) >= LONG_SHOT_FRAMES or str(info.get("kind", "")).startswith("silent")


def frame_cast(b: Brief, last: bool = False, brief_dirs: list[Path] | None = None
               ) -> tuple[list[Brief], list[tuple[Brief, bool]]]:
    """Who and what a keyframe restyles: (the people FF7's frame shows, [(story object, shown in the frame)]).

    People come from the brief's `cast` (`cast_last` for the last frame), written by looking at the frame;
    [] means nobody. Each must be named by the storyboard's shot or the brief, or the brief is refused: the
    runner never adds people (KF-1). A brief without `cast` falls back to the people it depends on that the
    storyboard's shot or the brief names. Story objects: those in the cast (shown), and every other one the
    storyboard's shot or the brief mentions (sent with "only if the frame shows it", KF-3). Logos the brief
    depends on (CA-04) go in the same way: shown when the cast lists them, else only where FF7's frame has a
    mark or lettering to replace (OPENINGE 3's reactor logo comes later in the shot)."""
    explicit = b.cast_last if last else b.cast
    if last and explicit is None:
        raise FrameError(f"{b.id}: no cast_last: look at the shot's last frame and list who it shows "
                         "(cast_last = [] for nobody) before making key_last.png")
    _, section = storyboard_text(b.movie, b.shot) if b.movie else ("", "")
    said = "\n".join((section, b.title, b.description))
    if explicit is None:
        members = [d for d in resolve(b.depends, brief_dirs) if d.kind in FRAME_KINDS] if b.depends else []
        people = [m for m in members if mentions(said, m)]
        shown_objects: list[Brief] = []
    else:
        members = resolve(explicit, brief_dirs) if explicit else []
        people = [m for m in members if m.kind in FRAME_KINDS]
        for m in people:
            if not mentions(said, m):
                raise FrameError(f"{b.id}: {m.id} is in the {'last' if last else 'first'} frame's cast, but neither "
                                 f"the storyboard's shot {b.shot} nor the brief mentions them (never add people)")
        shown_objects = [m for m in members if m.kind in ("prop", "logo")]
    shown_ids = {m.id for m in shown_objects}
    others = [k for k in story_objects(said) if k not in shown_ids]
    objects = [(m, True) for m in shown_objects]
    if others:
        objects += [(m, False) for m in resolve(others, brief_dirs)]
    logos = [d for d in resolve([x for x in b.depends if x.startswith("CA-04-")], brief_dirs)
             if d.kind == "logo" and d.id not in shown_ids] if b.depends else []
    objects += [(d, explicit is None) for d in logos]   # a logo the brief depends on: sent, "only if shown"
    return people, objects


def _of_brief(cid: str, brief_id: str) -> bool:
    """Is `cid` a candidate of exactly this brief (CA-61-reality-tour-rabbi-r01-02 is not CA-61-reality-tour's)?"""
    try:
        return store.parse_cid(cid)[0] == brief_id
    except KeyError:
        return False


def frame_of(cid: str) -> str:
    """Which frame a keyframe candidate restyles: "last" (key_last.png) or "first" (key.png, the default)."""
    try:
        return "last" if store.find(cid).get("frame") == "last" else "first"
    except KeyError:
        return "first"


def store_pick(b: Brief, frame: str | None = None) -> tuple[str, str, str] | None:
    """The pick recorded in the review store for a brief, not necessarily exported: (candidate, action, who).
    Mikola's latest pick wins over any agent pick; an agent pick counts only while nobody has rejected or
    reset that candidate since (the latest decision per candidate decides, as on the board). `frame`
    ("first" or "last"): only the keyframe candidates that restyle that frame."""
    from .. import review
    try:
        evs = review.Store().events().get(store.board_asset(b), [])
    except Exception:                                   # noqa: BLE001 (no store: no picks)
        return None
    state: dict[str, tuple[str, str, str]] = {}
    for e in evs:
        if e.candidate and _of_brief(e.candidate, b.id) and e.action in DECISIONS:
            state[e.candidate] = (e.action, e.who, e.time)
    if frame:
        state = {c: v for c, v in state.items() if frame_of(c) == frame}
    live = sorted(((t, c, a, w) for c, (a, w, t) in state.items() if a in ("pick", AGENT_PICK)), reverse=True)
    human = [x for x in live if x[2] == "pick"]
    best = (human or live or [None])[0]
    return (best[1], best[2], best[3]) if best else None


def older_agent_picks(b: Brief, keep: str, frame: str | None = None) -> list[str]:
    """The brief's candidates whose latest decision is still an agent pick, other than `keep` (`frame`: only
    keyframe candidates of that frame, so key.png's and key_last.png's agent picks stand side by side)."""
    from .. import review
    state: dict[str, str] = {}
    for e in review.Store().events(fresh=True).get(store.board_asset(b), []):
        if e.candidate and _of_brief(e.candidate, b.id) and e.action in DECISIONS:
            state[e.candidate] = e.action
    return sorted(c for c, a in state.items() if a == AGENT_PICK and c != keep and
                  (frame is None or frame_of(c) == frame))


def pick_image(b: Brief) -> Path | None:
    """The picked design of a brief as an image: the exported sheet, else the candidate a pick names."""
    sheet = picked_sheet(b.id)
    if sheet:
        return sheet
    hit = store_pick(b)
    if hit:
        try:
            return store.image_path(store.find(hit[0]))
        except KeyError:
            return None
    return None


def prepare(b: Brief, direction: str | None = None, size: str | None = None, extra: list[Ref] | None = None,
            brief_dirs: list[Path] | None = None, ref_folder: Path | None = None, add: str = "",
            names: bool = True, stills: bool = True, last: bool = False) -> Prompt:
    """The prompt for a brief, linted. Raises guard.GuardError on a refused prompt or an actor photo
    among the inputs, prompt.FrameError on a keyframe that can't be made as briefed. Prepared reference images
    go to the brief's folder on the NAS (or `ref_folder`). `names`: the named prompt (show and character);
    False: the trait-only fallback. `last`: a keyframe's key_last.png (the shot's last frame)."""
    objects = None
    if b.kind == "keyframe":                      # who FF7's frame shows, and the story objects (T142)
        cast, objects = frame_cast(b, last, brief_dirs)
        if last:
            key = keyframe_path(b, last=False)
            if key is not None and key.exists():  # KF-6: the pair agrees in cast, costume, props and grading
                extra = [*(extra or []), Ref(key, "the approved first frame of this same shot (its key.png): keep "
                                                  "the cast, costumes, props and colour grading consistent with it; "
                                                  "take the composition only from image 1", (rel(key),))]
    else:
        cast = resolve(b.cast, brief_dirs) if b.cast else None
        if cast is None and is_frame(b):          # style frames: who they depend on
            cast = [d for d in resolve(b.depends, brief_dirs) if d.kind in FRAME_KINDS] if b.depends else []
    p = build(b, ref_folder or store.folder(b.id), direction, size, extra, cast, add, names=names, stills=stills,
              last=last, objects=objects)
    guard.check_prompt(p.text, f"brief {b.id}{'' if names else ' (trait-only)'}", names=names)
    guard.check_refs([r.path for r in p.refs], f"brief {b.id}")
    return p


def proportion_check(rec: dict, png: bytes | Path, heads: dict) -> dict:
    """The record's proportions entry (measure.check) and its overlay in concept/checks/<id>.png."""
    src = Image.open(io.BytesIO(png)) if isinstance(png, (bytes, bytearray)) else Image.open(png)
    overlay = store.folder(rec["brief"]) / "checks" / f"{rec['id']}.png"
    out = measure.check(src, heads, overlay)
    out["overlay"] = f"art/{rec['brief']}/concept/checks/{overlay.name}"
    return out


def gen(briefs: list[Brief], variants: int = 2, backend: str = "openai", model: str | None = None,
        direction: str | None = None, quality: str = "medium", size: str | None = None,
        extra: list[Ref] | None = None, caps: Caps | None = None, jobs: int = 3, dry_run: bool = False,
        force: bool = False, brief_dirs: list[Path] | None = None, engine=None, log=print,
        add: str = "", names: bool = True, last: bool = False) -> list[dict]:
    """Make `variants` candidates per brief. Returns the new index entries. `names`: the named prompt
    (show and character), falling back to the trait-only prompt when the API refuses it; False:
    trait-only from the start. `last`: keyframes restyle the shot's last frame, for key_last.png (only shots
    that need one, docs/FMV.md, unless `force`)."""
    caps = caps or Caps()
    engine = engine or models.get(backend, model)
    work: list[tuple[Brief, str | None, Prompt, int, int]] = []
    for b in briefs:
        if (b.hold or b.keep_ff7) and not force:
            log(f"{b.id}: skipped ({'hold: ' + b.hold if b.hold else 'keep FF7'}; --force to generate anyway)")
            continue
        if last and b.kind != "keyframe":
            log(f"{b.id}: skipped (--last is for keyframe briefs)")
            continue
        if last and needs_last(b) is False and not force:
            log(f"{b.id}: skipped (a short shot needs no key_last.png, docs/FMV.md; --force to make one anyway)")
            continue
        try:
            wait = waiting_for(b, brief_dirs, last)
        except KeyError as e:
            wait = [str(e)]
        if wait and not force:
            log(f"{b.id}: skipped (keyframe waiting for picked sheets: {', '.join(wait)}; --force to generate anyway)")
            continue
        try:
            p = prepare(b, direction, size, extra, brief_dirs, add=add, names=names, last=last)
        except guard.GuardError as e:
            log(f"{b.id}: REFUSED. {e}")
            continue
        except FrameError as e:
            log(f"{b.id}: skipped. {e}")
            continue
        alt = []                    # if the API refuses: the same prompt without show stills, then trait-only
        if p.stills:
            alt.append(prepare(b, direction, size, extra, brief_dirs, add=add, names=names, stills=False, last=last))
        if p.names:
            try:
                alt.append(prepare(b, direction, size, extra, brief_dirs, add=add, names=False, last=last))
            except guard.GuardError as e:
                log(f"{b.id}: no trait-only fallback ({e})")
        subject = store.subject_of(b)
        if dry_run:
            log(f"== {b.id} -> art/{b.id}/concept/ ({store.board_asset(b)}; {p.size}, direction {p.direction}, "
                f"{'named' if p.names else 'trait-only'}{f', {p.stills} show stills' if p.stills else ''}"
                f"{'; key_last.png' if p.last else ''}"
                f"{f'; FF7 frame f{p.source_frame}' if p.source_frame is not None else ''})\n{p.text}")
            for i, r in enumerate(p.refs, 1):
                log(f"  image {i}: {r.path}")
            continue
        rnd = store.claim_round(b.id, {"time": store.now(), "brief": b.id,
                                       "backend": getattr(engine, "backend", backend),
                                       "model": getattr(engine, "model", model), "direction": p.direction,
                                       "quality": quality, "size": p.size, "variants": variants,
                                       "pass": caps.pass_name, "names": p.names, "stills": p.stills,
                                       **({"frame": "last" if p.last else "first", "source_frame": p.source_frame}
                                          if b.kind == "keyframe" else {})})
        work += [(b, subject, p, alt, rnd, v) for v in range(1, variants + 1)]
    if dry_run or not work:
        return []
    budget = _Budget(caps)
    out: list[dict] = []
    lock = threading.Lock()

    def call(cid: str, b: Brief, p: Prompt):
        """One model call: (Result, None), or (None, the refusal message) when the safety system refused it,
        or (None, None) on any other failure or at the cap (all logged)."""
        if not budget.take():
            log(f"{cid}: not made: the pass {caps.pass_name!r} is at its cap ({caps.images} images / "
                f"US${caps.usd:.2f}); spent {budget.images} images, US${budget.usd:.2f}")
            return None, None
        job = models.Job(p.text, [r.path for r in p.refs], p.size, quality)
        created = store.now()
        try:
            return engine.run(job), None
        except Exception as e:                      # noqa: BLE001 (any backend failure is recorded, then skipped)
            msg = str(e)
            guard.assert_no_secrets(msg, "error message")
            budget.done(0.0, False)
            refused = isinstance(e, models.RefusedError)
            store.log_spend({"time": created, "pass": caps.pass_name, "candidate": cid, "brief": b.id,
                             "backend": getattr(engine, "backend", backend), "model": getattr(engine, "model", model),
                             "ok": False, "refused": refused, "names": p.names, "stills": p.stills,
                             "error": msg[:300], "cost_usd": 0.0})
            log(f"{cid}: {'REFUSED by the API' if refused else 'FAILED'}"
                f"{' (named prompt)' if refused and p.names else ''}"
                f"{' (with show stills)' if refused and p.stills else ''}: {msg[:300]}")
            return None, (msg[:300] if refused else None)

    def one(item):
        b, subject, p, alt, rnd, v = item
        cid = store.cid(b.id, rnd, v)
        created = store.now()
        res, refusal = call(cid, b, p)
        named_refused = stills_refused = None
        fallbacks = list(alt)
        while res is None and refusal and fallbacks:          # never reworded: the next prompt down the chain
            if p.stills:
                stills_refused = refusal
            elif p.names:
                named_refused = refusal
            p = fallbacks.pop(0)
            log(f"{cid}: falling back to the {'named prompt without show stills' if p.names else 'trait-only prompt'}")
            res, refusal = call(cid, b, p)
        if res is None:
            return None
        budget.done(res.cost_usd, True)
        rec = {
            "schema": store.SCHEMA, "id": cid, "brief": b.id, "round": rnd, "time": created, "model": res.model,
            "prompt": p.text, "references": [rel(r.path) for r in p.refs],
            "cost_usd": res.cost_usd if res.backend == "openai" else None, "seconds": round(res.seconds, 1),
            "subject": subject, "asset": store.board_asset(b), "kind": b.kind, "variant": v,
            "backend": res.backend, "quality": quality, "requested_size": p.size, "direction": p.direction,
            "direction_name": DIRECTIONS[p.direction][0], "reference_roles": [r.record() for r in p.refs],
            "usage": res.usage, "request_id": res.request_id, "seed": res.extra.get("seed"), "pass": caps.pass_name,
            "brief_file": _rel(b.path), "brief_sha1": _sha1(b.path), "status": "candidate", "lint": "ok",
            "add": add or None, "names": p.names, "named_refused": named_refused,
            "stills": p.stills, "stills_refused": stills_refused,
            "backend_info": {k: v for k, v in res.extra.items() if k != "seed"},
        }
        if b.kind == "keyframe":                     # which FF7 frame it restyles: key.png or key_last.png
            rec.update(frame="last" if p.last else "first", source_frame=p.source_frame)
        store.log_spend({"time": created, "pass": caps.pass_name, "candidate": cid, "brief": b.id,
                         "backend": res.backend, "model": res.model, "quality": quality, "size": p.size,
                         "refs": len(p.refs), "usage": res.usage, "cost_usd": res.cost_usd,
                         "seconds": round(res.seconds, 1), "ok": True})        # paid: logged before anything else
        if p.heads:                                  # the measured head counts: flag a sheet that misses them
            try:
                rec["proportions"] = proportion_check(rec, res.png, p.heads)
                rec["flags"] = rec["proportions"]["flags"]
            except Exception as e:                   # noqa: BLE001 (a check never costs a paid image)
                rec["proportions"] = {"error": f"{type(e).__name__}: {e}"[:200]}
        try:
            entry = store.add_candidate(rec, res.png)
        except (guard.GuardError, OSError) as e:
            log(f"{cid}: NOT SAVED: {e}")
            return None
        flags = "; FLAG: " + "; ".join(rec["flags"]) if rec.get("flags") else ""
        log(f"{cid}: {res.model} {p.size} {quality}, {'named' if p.names else 'trait-only'}, {res.seconds:.0f} s, "
            f"US${res.cost_usd:.4f} -> art/{b.id}/concept/r{rnd:02d}/{entry['file']}{flags}")
        with lock:
            out.append(entry)
        return entry

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        list(ex.map(one, work))
    s = store.spend(caps.pass_name)
    log(f"pass {caps.pass_name}: {s['images']} images, US${s['usd']:.2f} (caps {caps.images} / US${caps.usd:.2f})")
    return out


def _rel(p: Path | None) -> str | None:
    if p is None:
        return None
    try:
        return p.resolve().relative_to(config.ROOT).as_posix()
    except ValueError:
        return str(p)


# -- export ---------------------------------------------------------------------------------------------

def flat(src: Path | Image.Image, bg=(255, 255, 255)) -> Image.Image:
    """The image on a plain background. A model may answer with transparency
    (background=auto did, 2026-11-07); the colour under alpha 0 is noise that
    looks like a broken dark vignette when the alpha is dropped."""
    im = src if isinstance(src, Image.Image) else Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        base = Image.new("RGBA", im.size, bg + (255,))
        base.alpha_composite(im)
        return base.convert("RGB")
    return im.convert("RGB")


def export_png(src: Path, dest: Path, max_px: int = EXPORT_MAX, tag: str | None = None) -> dict:
    """A small copy for git: long side <= max_px, 256 colours, optimised PNG,
    tagged with the candidate it came from (tEXt fs7:candidate)."""
    im = flat(src)
    if max(im.size) > max_px:
        s = max_px / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    q = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    if tag:
        info.add_text("fs7:candidate", tag)
    q.save(dest, "PNG", optimize=True, pnginfo=info)
    return {"file": dest, "size": im.size, "bytes": dest.stat().st_size}


def _concept_dir(mod: Path | None = None) -> Path:
    return (mod or config.MOD) / "graphics" / "concept"


def export_name(rec: dict, final: bool) -> str:
    bid = rec["brief"]
    if not re.match(r"^CA-\d\d-[A-Za-z0-9_-]+$", bid):
        raise ConceptError(f"{bid}: only CA-xx-<name> briefs export to mod/graphics/concept/ "
                           "(keyframes go to the movie's keyframe stage)")
    return f"{bid}.png" if final else f"{rec['id']}.png"


def export(cids: list[str], final: bool, mod: Path | None = None, log=print) -> dict[str, list[str]]:
    """Export candidates small into mod/graphics/concept/: as <candidate id>.png
    (submitted for review) or, `final`, as <brief id>.png (the pick, replacing
    that brief's submitted ones). Each PNG carries fs7:candidate = '<id> <sha1>'.
    Returns {board asset: [file names]}."""
    out: dict[str, list[str]] = {}
    folder = _concept_dir(mod)
    for c in cids:
        rec = store.find(c)
        if rec.get("status") == "discarded":
            raise ConceptError(f"{c} was discarded ({rec.get('discard_reason')}); not exporting it")
        name = export_name(rec, final)
        if final:
            for old in folder.glob(f"{rec['brief']}-r[0-9]*-[0-9]*.png"):
                old.unlink()
                log(f"removed mod/graphics/concept/{old.name} (the pick supersedes it)")
        info = export_png(store.image_path(rec), folder / name, EXPORT_MAX if final else SUBMIT_MAX,
                          tag=f"{rec['id']} {rec['sha1']}")
        store.update(c, exported=f"mod/graphics/concept/{name}", **({"picked": store.now()} if final else {}))
        log(f"{c} -> mod/graphics/concept/{name} ({info['size'][0]}x{info['size'][1]}, {info['bytes'] // 1024} KB)")
        out.setdefault(rec.get("asset") or f"concept/{rec['brief'][:5]}", []).append(name)
    return out


def mark_ready(asset_ids: list[str], who: str, note: str = "", mod: Path | None = None, log=print,
               stage: str = "concept") -> None:
    from .. import review
    st = review.Store()
    assets = {a.id: a for a in review.inventory(mod)}
    for aid in asset_ids:
        a = assets.get(aid)
        if a is None:
            log(f"{aid}: not on the board; skipped")
            continue
        review.set_status(st, a, "ready", who, note, mod=mod, stage=stage)
        log(f"{aid}: {stage} stage ready ({len(a.sources)} sheets)")


# -- provisional agent picks (Mikola, 2026-11-07: review must not block) ---------------------------------

def record_decision(asset: str, stage: str, cid: str, sha1: str, who: str, action: str, text: str = ""):
    """A candidate decision in the review store. An agent's pick is action 'agent-pick' (agreed with T120):
    today's readers load it and ignore it; the board shows it as 'agent pick, not reviewed'. Written in
    Store.add's own format, through Store.add once it knows the action."""
    from .. import review
    st = review.Store()
    if action in review.ACTIONS:
        return st.add(asset, who, action, hash=sha1, text=text, stage=stage, candidate=cid,
                      branch_name=review.branch())
    import json
    import os
    import secrets
    from dataclasses import fields
    when = review._now()
    who = review._who(who)
    eid = f"{re.sub(r'[^0-9T]', '', when[:26])}-{who}-{secrets.token_hex(3)}"
    names = {f.name for f in fields(review.Event)}
    ev = {"id": eid, "asset": asset, "time": when, "who": who, "action": action, "status": None, "hash": sha1,
          "branch": review.branch(), "text": text.strip(), "reply_to": None, "file": None, "snapshot": False,
          "stage": stage, "candidate": cid}
    ev = {k: v for k, v in ev.items() if k in names}
    folder = st.events_dir / asset
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{eid}.tmp"
    tmp.write_text(json.dumps(ev, indent=1))
    os.replace(tmp, folder / f"{eid}.json")
    return ev


def keyframe_path(b: Brief, last: bool = False) -> Path | None:
    """$FS7_WORK/movies/<MOVIE>/gen/shotNN/key.png (key_last.png) of a keyframe brief (docs/FMV.md step 3)."""
    if b.kind != "keyframe" or not b.movie or not b.shot:
        return None
    return config.WORK / "movies" / b.movie / "gen" / f"shot{b.shot:02d}" / ("key_last.png" if last else "key.png")


def keyframe_dest(rec: dict, last: bool | None = None) -> Path:
    """Where a keyframe pick goes: $FS7_WORK/movies/<MOVIE>/gen/shotNN/key.png, or key_last.png for a candidate
    that restyles the shot's last frame (docs/FMV.md step 3)."""
    from .brief import load_all
    b = load_all().get(rec["brief"])
    dest = keyframe_path(b, rec.get("frame") == "last" if last is None else last) if b else None
    if dest is None:
        raise ConceptError(f"{rec['brief']}: not a keyframe brief with a movie and shot")
    return dest


def export_keyframe(c: str, log=print) -> Path:
    """A keyframe pick as the shot's key.png (key_last.png for a last-frame candidate), full size, tagged
    fs7:candidate and fs7:frame (the FF7 movie frame it restyles; not the shot's first frame when the brief sets
    frame =). Never over a key.png someone made by hand (one without our tag)."""
    rec = store.find(c)
    if rec.get("status") == "discarded":
        raise ConceptError(f"{c} was discarded ({rec.get('discard_reason')}); not exporting it")
    dest = keyframe_dest(rec)
    if dest.exists():
        try:
            tag = Image.open(dest).text.get("fs7:candidate", "")
        except OSError:
            tag = ""
        if not tag:
            raise ConceptError(f"{dest} exists and was not made by the runner; not replacing it")
    im = flat(store.image_path(rec))
    info = PngInfo()
    info.add_text("fs7:candidate", f"{rec['id']} {rec['sha1']}")
    if rec.get("source_frame") is not None:
        info.add_text("fs7:frame", f"f{rec['source_frame']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")
    im.save(tmp, "PNG", pnginfo=info)
    tmp.replace(dest)
    store.update(c, exported=str(dest.relative_to(config.WORK)), picked=store.now())
    src = rec.get("source_frame")
    log(f"{c} -> $FS7_WORK/{dest.relative_to(config.WORK)} ({im.width}x{im.height}"
        f"{'' if src is None else f', FF7 frame f{src}'})")
    return dest


def agent_pick(picks: list[tuple[str, str]], who: str, log=print) -> None:
    """Provisional picks, [(candidate id, one-line reason)]: export each like a pick (concept sheets to
    mod/graphics/concept/<brief id>.png, keyframes to the shot's key.png) and record an 'agent-pick' event with
    the reason. Skips a brief Mikola has already picked on the board."""
    from .brief import load_all
    briefs = load_all()
    ready: dict[str, list[str]] = {}
    for c, reason in picks:
        rec = store.find(c)
        b = briefs.get(rec["brief"])
        if b is None:
            raise ConceptError(f"{c}: no brief {rec['brief']}")
        frame = frame_of(c) if b.kind == "keyframe" else None     # key.png and key_last.png are picked apart
        hit = store_pick(b, frame)
        if hit and hit[1] == "pick" and hit[0] != c:
            log(f"{c}: skipped, Mikola picked {hit[0]} for {b.id}")
            continue
        stage = "keyframe" if b.kind == "keyframe" else "concept"
        asset = store.board_asset(b)
        for old in older_agent_picks(b, c, frame):  # one provisional pick per brief: the new one replaces the old
            rec_old = store.find(old)
            record_decision(asset, stage, old, rec_old["sha1"], who, "reset", f"replaced by the agent pick {c}")
            log(f"{old}: agent pick withdrawn (replaced by {c})")
        if stage == "keyframe":
            export_keyframe(c, log)
        else:
            export([c], True, log=log)
        record_decision(asset, stage, c, rec["sha1"], who, AGENT_PICK, reason)
        log(f"{c}: agent pick ({who}): {reason}")
        ready.setdefault(stage, []).append(asset)
    for stage, assets in ready.items():
        mark_ready(sorted(set(assets)), who, "agent pick, not reviewed", log=log, stage=stage)


def supersede_auto(briefs: list[Brief], who: str, dry_run: bool = False, log=print) -> list[tuple[str, int, int]]:
    """Mark older rounds superseded: every round before a brief's newest direction-a named round that was
    trait-only (the T115 first pass, made before named prompts) or in another style direction (b, c: not
    chosen, GAME_DESIGN 9.14). Rounds already marked keep their mark."""
    out = []
    for b in briefs:
        rs = store.rounds(b.id)
        infos = {r: store.read_round(b.id, r) for r in rs}
        named_a = [r for r in rs if infos[r].get("names") is True and infos[r].get("direction", "a") == "a"]
        if not named_a:
            continue
        top = max(named_a)
        for r in rs:
            info = infos[r]
            if r >= top or info.get("superseded"):
                continue
            if info.get("direction", "a") != "a":
                why = f"style direction {info.get('direction')}, not chosen (GAME_DESIGN 9.14); r{top:02d} replaces it"
            elif info.get("names") is not True:
                why = f"trait-only round ({info.get('pass') or 'first pass'}); the named round r{top:02d} replaces it"
            else:
                continue
            out.append((b.id, r, top))
            if dry_run:
                log(f"{b.id} r{r:02d}: would be superseded by r{top:02d} ({why})")
            else:
                n = store.supersede(b.id, r, top, why, who)
                log(f"{b.id} r{r:02d}: superseded by r{top:02d} ({n} candidates; {why})")
    return out


def board_picks(mod: Path | None = None) -> list[str]:
    """Candidates picked on the review board (T116) that aren't exported as the pick yet."""
    from .. import review
    if hasattr(review, "concept_picks"):                     # T116's reader
        rows = review.concept_picks(review.Store(), mod or config.MOD, config.WORK)
        return [r["candidate"] for r in rows if not r.get("exported")]
    return []


def discard(c: str, reason: str) -> dict:
    return store.update(c, status="discarded", discard_reason=reason, discarded=store.now())


def restore(c: str, note: str = "") -> dict:
    """Undo a discard (the reason stays in the record's history note)."""
    rec = store.find(c)
    hist = (rec.get("history") or []) + [{"time": store.now(), "was": rec.get("status"),
                                          "reason": rec.get("discard_reason"), "restored": note}]
    return store.update(c, status="candidate", discard_reason=None, history=hist)


# -- looking ----------------------------------------------------------------------------------------------

def compare_sheet(brief_id: str, dest: Path, new: int | None = None, old: int | None = None,
                  cell: int = 640) -> Path:
    """One brief's new round next to an older one (default: the newest round against the newest earlier
    round in the same style direction, else the one before it): old on the left, new on the right,
    each candidate labelled with its id, prompt mode and proportion flags."""
    recs = [r for r in store.records(brief_id) if r.get("brief") == brief_id]
    rounds = sorted({r["round"] for r in recs})
    if not rounds:
        raise ConceptError(f"{brief_id}: no candidates")
    new = new or rounds[-1]
    newer = [r for r in recs if r["round"] == new]
    direction = (newer[0].get("direction") if newer else None)
    if old is None:                 # the newest earlier round worth comparing: same direction, not all set aside
        earlier = [r for r in rounds if r < new]
        live = [r for r in earlier if any(x["round"] == r and x.get("status") != "discarded" for x in recs)]
        same = [r for r in live if any(x["round"] == r and x.get("direction") == direction for x in recs)]
        old = (same or live or earlier or [None])[-1]
    older = [r for r in recs if r["round"] == old] if old else []
    cols = max(1, max(len(older), 1) + len(newer))
    ims: list[tuple[Image.Image | None, str, dict | None]] = []
    for side, group in (("before", older), ("after", newer)):
        if not group:
            ims.append((None, f"{side}: none", None))
        for r in sorted(group, key=lambda r: r["id"]):
            im = flat(store.image_path(r))
            im.thumbnail((cell, cell))
            ims.append((im, f"{side}: {r['id']} ({r.get('direction') or '-'}, "
                            f"{'trait-only' if r.get('names') is False or 'names' not in r else 'named'}"
                            f"{', set aside' if r.get('status') == 'discarded' else ''})", r))
    ch = max((im.height for im, _, _ in ims if im), default=cell // 2) + 44
    sheet = Image.new("RGB", (cols * cell, ch + 30), (245, 245, 242))
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"{brief_id}: round {old or '-'} (left) and round {new} (right)", fill=(20, 20, 20))
    for i, (im, label, r) in enumerate(ims):
        x, y = i * cell, 30
        if im:
            sheet.paste(im, (x + (cell - im.width) // 2, y))
        d.text((x + 6, y + ch - 40), label, fill=(30, 30, 30))
        flags = (r or {}).get("flags") or []
        if flags:
            d.text((x + 6, y + ch - 24), "FLAG: " + flags[0][:90], fill=(180, 30, 30))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest)
    return dest


def contact_sheet(recs: list[dict], dest: Path, cell: int = 512) -> Path:
    cols = 3 if len(recs) > 4 else max(1, len(recs))
    rows = (len(recs) + cols - 1) // cols
    ims = []
    for r in recs:
        im = flat(store.image_path(r))
        im.thumbnail((cell, cell))
        ims.append((im, r))
    ch = max((im.height for im, _ in ims), default=cell) + 22
    sheet = Image.new("RGB", (cols * cell, rows * ch), (245, 245, 242))
    d = ImageDraw.Draw(sheet)
    for i, (im, r) in enumerate(ims):
        x, y = (i % cols) * cell, (i // cols) * ch
        sheet.paste(im, (x + (cell - im.width) // 2, y))
        d.text((x + 6, y + ch - 18), f"{r['id']}  {r.get('direction', '')}  {r.get('status', '')}"
                                     f"{'  FLAG' if r.get('flags') else ''}", fill=(30, 30, 30))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest)
    return dest


def describe(r: dict) -> str:
    lines = [f"{r['id']}  ({r.get('status')}{': ' + r['discard_reason'] if r.get('discard_reason') else ''})",
             f"  image   {store.image_path(r)}",
             f"  model   {r.get('backend')} {r['model']} {r.get('quality')} {r.get('size')}  direction {r.get('direction')}",
             f"  cost    US${(r.get('cost_usd') or 0):.4f}  {r.get('seconds')} s  {r.get('time')}",
             f"  board   {r.get('asset')}  export {r.get('exported') or '-'}",
             f"  prompt  {'trait-only' if r.get('names') is False or 'names' not in r else 'named'}"
             f"{' (the named prompt was refused: ' + r['named_refused'] + ')' if r.get('named_refused') else ''}"]
    for f in r.get("flags") or []:
        lines.append(f"  FLAG    {f}")
    for i, ref in enumerate(r.get("reference_roles") or [], 1):
        lines.append(f"  image {i} {ref['path']}: {ref['role'][:90]}")
    lines.append("  prompt  " + r["prompt"].replace("\n", "\n          "))
    return "\n".join(lines)


def print_json(obj) -> None:
    json.dump(obj, sys.stdout, indent=1, default=str)
    print()


def png_size(png: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(png)).size

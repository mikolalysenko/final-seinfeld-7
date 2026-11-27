"""`fs7 cine rebuild`: re-render what is stale and re-assemble the movies it touches (docs/FMV.md
"Consistency and rework"). Safe to stop and run again: each cut's record is written when its render
finishes, and a movie is assembled whenever its video lacks a cut's latest render, so a second run
picks up where the first stopped and a run with nothing to do costs a status pass.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import deps, render
from .cuts import CineError, find


@dataclass
class Plan:
    movie: str
    cuts: list = field(default_factory=list)        # [(cut, State, frames or None)]
    assemble: bool = False
    why: str = ""


def frames_on_disk(cut) -> bool:
    """A patch render needs the other frames: Blender's color/ and the finished frames/."""
    d = render.cut_dir(cut)
    rng = range(cut.first, cut.last + 1)
    return all((d / "frames" / f"{f:04d}.png").exists() and (d / "color" / f"{f:04d}.png").exists() for f in rng)


def plan(names: list[str], checker: deps.Checker, stale_only: bool = True, frames: bool = False,
         cut_names: set[str] | None = None, uses: str | None = None) -> list[Plan]:
    """What a rebuild does: per movie, the cuts to render (stale ones; with `uses`, only those whose
    record says they used that cast member, head, pose, prop or file) and whether to assemble."""
    import json
    out = []
    for name in names:
        found = find(name)
        p = Plan(name)
        for c in found:
            if cut_names and c.name not in cut_names:
                continue
            if uses:
                try:
                    rec = json.loads((render.cut_dir(c) / "cut.json").read_text()).get("deps")
                except (OSError, ValueError):
                    rec = None
                if not deps.uses(uses, [(c, rec)])[0]:
                    continue
            st = checker.check(c)
            if stale_only and not st.stale:
                continue
            only = st.frames if frames and st.frames and len(st.frames) < c.frames and frames_on_disk(c) else None
            p.cuts.append((c, st, only))
        ok, why = render.assembly_state(name, found)
        p.assemble = bool(p.cuts) or (not ok and not uses)
        p.why = why
        if p.cuts or p.assemble:
            out.append(p)
    return out


def run(plans: list[Plan], load_movie, exe, log=print) -> dict:
    """Render each plan's cuts, then assemble its movie. -> a summary."""
    summary = {"movies": [], "cuts": 0, "frames": 0, "seconds": 0.0, "failed": []}
    t_all = time.time()
    for p in plans:
        movie, shots = load_movie(p.movie)
        row = {"movie": p.movie, "cuts": [], "assembled": None}
        for c, st, only in p.cuts:
            t = time.time()
            try:
                m = render.render(c, movie, exe, only=only, patch=bool(only))
            except CineError as e:
                summary["failed"].append(f"{p.movie}/{c.name}: {str(e).splitlines()[0]}")
                log(f"{p.movie} {c.name}: FAILED: {str(e).splitlines()[0]}")
                continue
            secs = round(time.time() - t, 1)
            row["cuts"].append({"cut": c.name, "frames": m["rendered_frames"], "seconds": secs,
                                "why": "; ".join(st.reasons) or st.status})
            summary["cuts"] += 1
            summary["frames"] += m["rendered_frames"]
            log(f"{p.movie} {c.name}: {m['rendered_frames']} frames in {secs} s ({'; '.join(st.reasons) or st.status})")
        if any(f.startswith(p.movie + "/") for f in summary["failed"]):
            log(f"{p.movie}: not assembled (a cut failed)")
        elif p.assemble:
            t = time.time()
            rep = render.assemble(p.movie, movie, shots)
            row["assembled"] = {"seconds": round(time.time() - t, 1), "video": rep["video"], "missing": rep["missing"]}
            log(f"{p.movie}: assembled in {row['assembled']['seconds']} s -> {rep['video']}")
        summary["movies"].append(row)
    summary["seconds"] = round(time.time() - t_all, 1)
    return summary

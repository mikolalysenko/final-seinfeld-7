"""Motion & Disney cartoon-quality check for Snap! looks (T394, T617).

    uv run python mod/graphics/source/models/snap_motion.py jerry george elaine kramer frank susan air_bud peterman uncle_leo
    uv run python mod/graphics/source/models/snap_motion.py --preview jerry out/task-T617/previews/jerry

For every clip in a look (container entries, model slots, stored slots, and Uncle Leo form clips) it
decodes the frames and measures, per 15 fps frame:
  - `max_turn`: largest joint travel relative to the root (FF7 units)
  - `head`: largest local head rotation step (degrees)
  - `root_step`: largest root translation per frame
  - `statue`: longest consecutive run where no joint moves >= 3 units
  - `pop`: largest second-difference joint pop (out-and-back spike)
  - `skate`: worst horizontal foot sliding while grounded (FF7 units/frame, ignoring teleports)
  - `locks`: count of frames with hyperextended (>177.5 deg) or collapsed (<16 deg) knee/elbow bends
  - `range`: vertical root squash/stretch span + max joint excursion (flags stiff/lifeless clips)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import snap_kit as K
import snap_disney as D
from cameo_kit import ROOT

HEADS = {
    "CID": 3, "EARITH": 3, "CLOUD": 3, "BARRETT": 3, "TIFA": 2,
    "KETCY": 14, "YUFI": 3, "RED13": 5,
    "GALL": 16, "DEATHGIG": 3, "HELLMASK": 4, "CHAOS": 4,
}
RIGS = {
    "cid": "CID", "aeris": "EARITH", "cloud": "CLOUD", "barret": "BARRETT",
    "tifa": "TIFA", "yuffie": "YUFI", "red_xiii": "RED13", "cait_sith": "KETCY",
    "vincent": "VINSENT",
}


def _mats(frames):
    from fs7 import battlemodel as bm
    out = []
    for fr in frames:
        rots = [fr[3 + 3 * i: 6 + 3 * i] for i in range((len(fr) - 3) // 3)]
        out.append((np.array(fr[:3], float), [bm.rotation(r) for r in rots]))
    return out


def _turn(a, b) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def _limb_angle(p: K.Pose, upper: int, lower: int) -> float:
    """Interior angle (degrees, 180 = straight locked, 90 = right angle) at the joint between upper and lower."""
    a = -p.direction(upper)
    b = p.direction(lower)
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


def measure(frames, head: int, rig: K.Rig) -> dict:
    """Per 15 fps frame motion, foot-skate, joint-bend, and liveliness diagnostics."""
    m = _mats(frames)
    spec = D.RIG_SPECS.get(rig.name, {})
    legs = spec.get("legs") or {}
    arms = spec.get("arms") or {}
    pts, wpts, heads = [], [], []
    locks = 0
    for pos, rots in m:
        p0 = K.Pose(rig, np.zeros(3), rots)
        pw = K.Pose(rig, pos, rots)
        pts.append(np.array([p0.tip(b) for b in range(len(rots))]))
        wpts.append(np.array([pw.tip(b) for b in range(len(rots))]))
        heads.append(rots[head])
        # Check elbow/knee hyperextension locks or impossible fold-backs
        bad_frame = False
        for group in (legs, arms):
            for bones in group.values():
                if len(bones) >= 2:
                    ang = _limb_angle(p0, bones[0], bones[1])
                    if ang > 177.5 or ang < 16.0:
                        bad_frame = True
        if bad_frame:
            locks += 1

    worst, worst_at, head_worst, root_worst, still, run = 0.0, (0, 0), 0.0, 0.0, 0, 0
    skate, skate_at = 0.0, (0, "")
    # Ground threshold relative to the rig's stance floor (y ≈ 0 in FF7, y-down)
    floor_band = -25.0 if rig.name != "KETCY" else -90.0
    for t in range(1, len(m)):
        d = np.linalg.norm(pts[t] - pts[t - 1], axis=1)
        i = int(np.argmax(d))
        if d[i] > worst:
            worst, worst_at = float(d[i]), (t, i)
        head_worst = max(head_worst, _turn(heads[t - 1], heads[t]))
        rstep = float(np.linalg.norm(m[t][0] - m[t - 1][0]))
        root_worst = max(root_worst, rstep)
        run = run + 1 if d.max() < 3 else 0
        still = max(still, run)
        # Foot skate: grounded foot sliding horizontally while not in a fast FF7 teleport/dash
        if rstep < 260.0 and rig.name != "CHAOS":
            for side_key, bones in legs.items():
                foot_b = bones[-1]
                p_prev, p_cur = wpts[t - 1][foot_b], wpts[t][foot_b]
                if p_prev[1] >= floor_band and p_cur[1] >= floor_band:
                    horiz = float(math.hypot(p_cur[0] - p_prev[0], p_cur[2] - p_prev[2]))
                    if horiz > skate:
                        skate, skate_at = horiz, (t, side_key)

    pop, pop_at = 0.0, (0, 0)
    for t in range(1, len(m) - 1):
        e = np.linalg.norm(pts[t] - (pts[t - 1] + pts[t + 1]) / 2, axis=1)
        i = int(np.argmax(e))
        if e[i] > pop:
            pop, pop_at = float(e[i]), (t, i)

    roots_y = [float(pos[1]) for pos, _ in m]
    hip_span = round(max(roots_y) - min(roots_y)) if roots_y else 0
    pts_arr = np.stack(pts) if pts else np.zeros((1, 1, 3))
    excursion = round(float(np.max(np.linalg.norm(pts_arr - pts_arr[0:1], axis=2)))) if len(pts) > 1 else 0
    return {
        "frames": len(m), "max_turn": round(worst), "at": worst_at,
        "head": round(head_worst, 1), "root_step": round(root_worst),
        "statue": still, "pop": round(pop), "pop_at": pop_at,
        "skate": round(skate), "skate_at": skate_at, "locks": locks,
        "hip_span": hip_span, "excursion": excursion,
    }


def ff7_frames(effect: str, entry: int, rig: K.Rig):
    try:
        poses, _ = rig.ff7(effect, entry)
    except Exception:
        return None
    out = []
    for p in poses:
        row = list(p.root)
        for r in p.local:
            row += list(K.angles(r, (0, 0, 0)))
        out.append(row)
    return out


def _iter_clips(data: dict):
    """Yield `(kind_prefix, key, frames, rig_name_override, ff7_source)` for every clip in a look JSON."""
    if "form" in data and isinstance(data["form"], dict):
        form_name = data["form"]["model"]
        for key, c in sorted((data["form"].get("clips") or {}).items(), key=lambda kv: int(kv[0])):
            yield ("f", key, c["frames"], form_name, ("model", int(key)))
        return
    for kind, prefix in (("model", "m"), ("clips", "c"), ("stored", "s")):
        for key, c in sorted((data.get(kind) or {}).items(), key=lambda kv: int(kv[0])):
            src = ("effect", int(key)) if kind == "clips" else (("model", int(key)) if kind == "stored" else None)
            yield (prefix, key, c["body"]["frames"], None, src)


def report(stem: str) -> list[dict]:
    rows = []
    rigs: dict[str, K.Rig] = {}
    for path in sorted((ROOT / "mod" / "limits" / stem).glob("[!.]*.json")):
        data = json.loads(path.read_text())
        default_name = RIGS.get(data["who"], data["who"].upper())
        for prefix, key, frames, rig_override, ff7_src in _iter_clips(data):
            name = rig_override or default_name
            rig = rigs.setdefault(name, K.Rig.party(name))
            head = HEADS.get(name, 3)
            mine = measure(frames, head, rig)
            base = None
            if ff7_src is not None:
                if ff7_src[0] == "effect":
                    f = ff7_frames(data["effect"], ff7_src[1], rig)
                    base = measure(f, head, rig) if f else None
                elif ff7_src[0] == "model":
                    try:
                        n_ff7 = len(rig.model.animations()[0][ff7_src[1]].frames)
                        poses = [rig.pose(ff7_src[1], i) for i in range(n_ff7)]
                        f = [list(p.root) + [v for r in p.local for v in K.angles(r, (0, 0, 0))] for p in poses]
                        base = measure(f, head, rig)
                    except Exception:
                        base = None
            flag = (
                mine["pop"] > max(90.0, 1.3 * (base["pop"] if base else 0))
                or mine["head"] > max(12.0, 1.3 * (base["head"] if base else 0))
                or mine["statue"] >= 15
            )
            rows.append({
                "look": f"{stem}/{path.stem}", "slot": data["slot"], "clip": f"{prefix}{key}",
                **mine, "ff7_max": base and base["max_turn"], "ff7_head": base and base["head"],
                "ff7_pop": base and base["pop"], "ff7_skate": base and base["skate"],
                "flag": flag,
            })
    return rows


def render_previews(stem: str, out_dir: Path, only: set[str] | None = None) -> list[Path]:
    """Render multi-angle keyframe contact sheets for every clip of `stem` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rigs: dict[str, K.Rig] = {}
    written: list[Path] = []
    for path in sorted((ROOT / "mod" / "limits" / stem).glob("[!.]*.json")):
        if only and path.stem not in only:
            continue
        data = json.loads(path.read_text())
        default_name = RIGS.get(data["who"], data["who"].upper())
        for prefix, key, frames, rig_override, _ in _iter_clips(data):
            if len(frames) < 4:
                continue
            name = rig_override or default_name
            rig = rigs.setdefault(name, K.Rig.party(name))
            body = [(tuple(fr[:3]), [tuple(fr[3 + 3 * i:6 + 3 * i]) for i in range((len(fr) - 3) // 3)])
                    for fr in frames]
            c = K.Clip(body, None, f"{path.stem} {prefix}{key}")
            n = len(body)
            sample = sorted({0, n - 1, *[int(round(k * (n - 1) / 7)) for k in range(8)]})[:8]
            out = out_dir / f"{path.stem}-{prefix}{key}.png"
            K.preview(rig, c, out, frames=sample, yaws=(0, 45, 110), size=(200, 230),
                      title=f"{stem}/{path.stem} {prefix}{key} ({n}f)", close=True)
            written.append(out)
    return written


def seams(stem: str) -> list[tuple[str, str, int]]:
    """The jump (largest joint move, relative to the root) where one clip hands over to the next: the close-up's
    last frame into entry 0, entry n's last frame into entry n+1."""
    out = []
    for path in sorted((ROOT / "mod" / "limits" / stem).glob("[!.]*.json")):
        data = json.loads(path.read_text())
        rig = K.Rig.party(RIGS.get(data["who"], data["who"].upper()))
        seq = []
        if data.get("intro") is not None and str(data["intro"]) in (data.get("model") or {}):
            seq.append((f"m{data['intro']}", data["model"][str(data["intro"])]["body"]["frames"]))
        for k in sorted((data.get("clips") or {}), key=int):
            seq.append((f"c{k}", data["clips"][k]["body"]["frames"]))
        for (na, fa), (nb, fb) in zip(seq, seq[1:]):
            pa = K.Pose(rig, np.zeros(3), _mats([fa[-1]])[0][1])
            pb = K.Pose(rig, np.zeros(3), _mats([fb[0]])[0][1])
            d = max(float(np.linalg.norm(pa.tip(b) - pb.tip(b))) for b in range(len(pa.local)))
            out.append((f"{stem}/{path.stem}", f"{na}->{nb}", round(d)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", default=["frank", "susan"])
    ap.add_argument("--preview", type=Path, help="render contact sheets into this directory")
    ap.add_argument("--only", help="comma-separated look stems when using --preview")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    for stem in args.stems:
        if args.preview:
            for p in render_previews(stem, args.preview / stem, only=only):
                print("preview:", p)
            continue
        for r in report(stem):
            print(
                f"{'!!' if r['flag'] else '  '} {r['look']:30} {r['slot']} {r['clip']:4} n={r['frames']:3} "
                f"max={r['max_turn']:4} head={r['head']:4.1f} st={r['statue']:3} pop={r['pop']:4} "
                f"sk={r['skate']:3} lk={r['locks']:3} hip={r['hip_span']:3} exc={r['excursion']:4} "
                f"| ff7 pop={r['ff7_pop']} sk={r['ff7_skate']}"
            )


if __name__ == "__main__":
    main()

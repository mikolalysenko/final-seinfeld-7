"""Animation template check: does a mod glTF still follow its FF7 original's
skeleton and animations?

The mod's art approach is new meshes on FF7's skeletons and animations, so
FF7's rig is the template. This compares what a glTF file holds (its own
`boneNN` skeleton and its own animations, as Blender plays them; see
`gltfmodel`) with the original model on the base disc:

* **skeleton** (error): bones missing or extra, a bone under another parent
  (broken hierarchy);
* **animations** (error): animations missing or extra (matched by name, then
  in order), and an animation with another frame count than FF7's (at the
  kind's rate: field 30 fps, battle 15 fps; so a re-timed Blender export
  of the same length still counts the same);
* **proportions** (warning): each bone's length relative to the skeleton
  height H (vertical extent of the joints at rest) differs from FF7's by more
  than LENGTH_TOL, or the whole skeleton is more than SCALE_TOL bigger or
  smaller than FF7's;
* **trajectories** (warning): every joint's path through every animation,
  normalised: the body relative to its root by each skeleton's own height
  (so a bigger head or longer legs barely count), the root's height by its
  own skeleton's height too (longer legs raise the hips), but the root's path
  across the floor by FF7's height (root motion is a distance in the world:
  an attack still has to reach its target). Per animation the mean and the
  max deviation of a joint, in H; above MEAN_TOL or MAX_TOL it is a warning;
* **floor** (warning): the lowest joint going more than FLOOR_TOL below FF7's
  lowest in some frame (longer legs on FF7's hip height sink into the floor).

The build keeps FF7's animations unless extras.fs7_animation_import explicitly
selects replacement clips. Selected clips compare directly with the native
import result, including frame count and absolute joint positions. Unselected
clips retain the historical proportions/refit comparison below.

**Proportions** (T141, T145): battle, summon and field models take the file's bone
lengths within limits (battlemodel.LENGTH_RATIO, HEIGHT_RATIO; beyond them
the build refuses the file: an error here), so for those kinds a moved
joint, a changed length or a scaled armature is info, not a warning. The
build then refits FF7's clips to the new lengths (feet on FF7's floor,
weapons in the hand: battlemodel.refit_clips), so the trajectories and the
floor are compared with that build ("as built": FF7's clips on the file's
skeleton), the file's root moved the same way: what remains is the
author's own animation edits. Field models take bone lengths the same way
(T145, fieldmodel.proportions: the hip height refitted in every animation
the model plays), so they are compared as built too.

    from fs7.preview.animcheck import run
    rep = run("battle", "CLOUD", "mod/models/battle/CLOUD/CLOUD.glb", out=Path("x"))
    rep.level, rep.summary(), rep.to_json()       # x/animcheck.json, .txt, .png (ghost overlay)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .model import PreviewModel

VERSION = 6            # map instances compare inherited party clips with their native imports
LENGTH_TOL = 0.08      # of H: a bone this much longer/shorter than FF7's (relative to each height)
SCALE_TOL = 0.10       # the skeleton's height against FF7's
MEAN_TOL = 0.05        # of H: mean joint deviation over an animation
MAX_TOL = 0.20         # of H: worst joint in any frame
FLOOR_TOL = 0.05       # of FF7's H: the lowest joint below FF7's lowest
LEVELS = ("ok", "info", "warn", "error")


# -- rigs ---------------------------------------------------------------------------

@dataclass
class Rig:
    """Joint positions only (PS1 frame and units, y down): what the check compares."""
    source: str
    bones: list[int]                              # boneNN numbers
    parents: list[int]                            # per bone: parent bone number (-1 none)
    rest: np.ndarray                              # (B, 3)
    anim_names: list[str]
    anim_frames: list[int]
    positions: object                             # callable: anim index -> (F, B, 3)
    model: PreviewModel | None = None

    @property
    def height(self) -> float:
        return skeleton_height(self.rest)

    def parent_of(self, bone: int) -> int:
        return self.parents[self.bones.index(bone)]

    @property
    def root(self) -> int:
        return next((b for b, p in zip(self.bones, self.parents) if p < 0), self.bones[0] if self.bones else 0)


def skeleton_height(rest: np.ndarray) -> float:
    """Vertical extent of the joints at rest (the largest extent for flat rigs)."""
    if not len(rest):
        return 1.0
    ext = rest.max(0) - rest.min(0)
    h = float(ext[1])
    if h < 0.25 * float(ext.max()):
        h = float(ext.max())
    return max(h, 1.0)


def rig_from_model(m: PreviewModel) -> Rig:
    """An original (or built) model: its bones without the battle weapon."""
    nb = m.weapon_bone if m.weapon_bone is not None else len(m.parents)
    rest = m.poses(None)[0][:nb, :3, 3]
    return Rig(m.source, list(range(nb)), [int(p) for p in m.parents[:nb]], rest,
               [a.name for a in m.anims], [a.frames for a in m.anims],
               lambda i: m.poses(i)[:, :nb, :3, 3], m)


def rig_from_gltf(g) -> Rig:
    """A gltfmodel.GltfRig."""
    rest = g.joint_positions(None)[0]
    return Rig(f"{g.path.name} (as authored)", list(g.bones), list(g.parents), rest,
               [a.name for a in g.anims], [a.frames for a in g.anims], g.joint_positions, g.model)


# -- the report -------------------------------------------------------------------------

@dataclass
class Issue:
    level: str          # error, warn, info
    what: str           # skeleton, hierarchy, animations, frames, scale, length, trajectory, file
    text: str
    amount: float = 0.0

    def to_json(self) -> dict:
        return {"level": self.level, "what": self.what, "text": self.text, "amount": round(self.amount, 4)}


@dataclass
class AnimResult:
    name: str
    mod_name: str | None
    frames: int
    mod_frames: int | None
    max: float = 0.0
    mean: float = 0.0
    worst_frame: int = 0
    worst_bone: int = 0
    root: float = 0.0          # max deviation of the root's path alone
    floor: float = 0.0         # how far (H) the lowest joint goes below FF7's lowest, at worst
    floor_frame: int = 0
    floor_bone: int = 0

    def to_json(self) -> dict:
        return {"name": self.name, "mod_name": self.mod_name, "frames": self.frames, "mod_frames": self.mod_frames,
                "max": round(self.max, 4), "mean": round(self.mean, 4), "worst_frame": self.worst_frame,
                "worst_bone": self.worst_bone, "root": round(self.root, 4), "floor": round(self.floor, 4)}


@dataclass
class Report:
    kind: str
    name: str
    original: str
    mod: str
    issues: list[Issue] = field(default_factory=list)
    anims: list[AnimResult] = field(default_factory=list)
    skeleton: dict = field(default_factory=dict)
    ghost: str | None = None
    frames_shown: list[dict] = field(default_factory=list)

    @property
    def level(self) -> str:
        """ok (infos only), warn or error."""
        worst = max((LEVELS.index(i.level) for i in self.issues), default=0)
        return LEVELS[worst] if worst >= LEVELS.index("warn") else "ok"

    @property
    def ok(self) -> bool:
        return self.level != "error"

    def worst(self) -> AnimResult | None:
        done = [a for a in self.anims if a.mod_frames is not None]
        return max(done, key=lambda a: a.max) if done else None

    def summary(self) -> str:
        e = sum(i.level == "error" for i in self.issues)
        w = sum(i.level == "warn" for i in self.issues)
        n = len([a for a in self.anims if a.mod_frames is not None])
        worst = self.worst()
        tail = (f"; worst {worst.name} frame {worst.worst_frame} bone{worst.worst_bone:02d} {worst.max:.2f} H"
                if worst else "")
        if not e and not w:
            return f"follows FF7's template: {self.skeleton.get('bones', 0)} bones, {n} animations{tail}"
        bits = []
        if e:
            bits.append(f"{e} error{'s' * (e > 1)}")
        if w:
            bits.append(f"{w} warning{'s' * (w > 1)}")
        first = next(i for i in self.issues if i.level in ("error", "warn"))
        return f"{', '.join(bits)}: {first.text}" + (f" (+{e + w - 1} more)" if e + w > 1 else "")

    def text(self) -> str:
        s = self.skeleton
        lines = [f"animation template check: {self.name} ({self.kind}), {self.mod} against {self.original}",
                 f"  skeleton: {s.get('bones')} bones (FF7 {s.get('original_bones')}), height H {s.get('height', 0):.0f} "
                 f"units (FF7 {s.get('original_height', 0):.0f}), armature scale x{s.get('scale', 1):.2f}",
                 f"  tolerances: bone length {LENGTH_TOL:.2f} H, scale {SCALE_TOL:.0%}, joint paths mean "
                 f"{MEAN_TOL:.2f} H / max {MAX_TOL:.2f} H, floor {FLOOR_TOL:.2f} H"]
        if not any(i.level in ("warn", "error") for i in self.issues):
            lines.append("  " + self.summary())
        for i in self.issues:
            lines.append(f"  {i.level.upper():5} {i.what}: {i.text}")
        rows = sorted((a for a in self.anims if a.mod_frames is not None), key=lambda a: -a.max)
        if rows:
            lines.append("  animations, worst first (deviation in skeleton heights):")
            for a in rows[:12]:
                lines.append(f"    {a.name:14} {a.frames:3} frames  mean {a.mean:.3f}  max {a.max:.3f} "
                             f"(frame {a.worst_frame}, bone{a.worst_bone:02d})  root {a.root:.3f}")
            if len(rows) > 12:
                lines.append(f"    … {len(rows) - 12} more, all under {rows[12].max:.3f}")
        if self.ghost:
            lines.append(f"  ghost overlay: {self.ghost}")
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {"schema": 1, "kind": self.kind, "name": self.name, "original": self.original, "mod": self.mod,
                "level": self.level, "summary": self.summary(),
                "tolerances": {"length": LENGTH_TOL, "scale": SCALE_TOL, "mean": MEAN_TOL, "max": MAX_TOL,
                               "floor": FLOOR_TOL},
                "skeleton": self.skeleton, "issues": [i.to_json() for i in self.issues],
                "anims": [a.to_json() for a in self.anims], "ghost": self.ghost, "frames_shown": self.frames_shown}


# -- the comparison ------------------------------------------------------------------------

def _match(orig: list[str], mod: list[str]) -> tuple[list[tuple[int, int]], bool]:
    """(orig index, mod index) pairs: by name, then the leftovers in order."""
    pairs = []
    used = set()
    pos = {n: i for i, n in reversed(list(enumerate(mod)))}
    left_o = []
    for i, n in enumerate(orig):
        j = pos.get(n)
        if j is not None and j not in used:
            pairs.append((i, j))
            used.add(j)
        else:
            left_o.append(i)
    left_m = [j for j in range(len(mod)) if j not in used]
    by_order = bool(left_o and left_m)
    pairs += list(zip(left_o, left_m))
    return sorted(pairs), by_order


def _resample(p: np.ndarray, frames: int) -> np.ndarray:
    """(F, B, 3) -> (frames, B, 3) by phase (linear)."""
    if len(p) == frames:
        return p
    if len(p) == 1 or frames == 1:
        return np.repeat(p[:1], frames, 0)
    x = np.linspace(0, len(p) - 1, frames)
    i = np.floor(x).astype(int)
    j = np.minimum(i + 1, len(p) - 1)
    a = (x - i)[:, None, None]
    return p[i] * (1 - a) + p[j] * a


def compare(orig: Rig, mod: Rig, kind: str = "", name: str = "", built: Rig | None = None,
            refused: str = "", authored: set[str] | None = None) -> Report:
    """`built`: the model as the build makes it from this file when it takes the file's
    bone lengths (battle, summon); trajectories and the floor are then compared with
    it. `refused`: why the build refuses the file's lengths."""
    authored = authored or set()
    rep = Report(kind, name, orig.source, mod.source)
    add = rep.issues.append
    takes = kind in ("battle", "summon", "field") and built is not None and not refused   # the build takes new lengths
    common = [b for b in orig.bones if b in mod.bones]
    missing = [b for b in orig.bones if b not in mod.bones]
    extra = [b for b in mod.bones if b not in orig.bones]
    fmt = lambda bs: ", ".join(f"bone{b:02d}" for b in bs[:8]) + (f" (+{len(bs) - 8})" if len(bs) > 8 else "")  # noqa: E731
    if not mod.bones:
        add(Issue("error", "skeleton", "the file has no boneNN nodes: the skeleton is gone (keep the export's "
                                       "armature and bone names)"))
    if missing and mod.bones:
        add(Issue("error", "skeleton", f"{len(missing)} of FF7's {len(orig.bones)} bones missing: {fmt(missing)}",
                  len(missing)))
    if extra:
        add(Issue("error", "skeleton", f"{len(extra)} bones FF7 does not have: {fmt(extra)} (the game keeps FF7's "
                                       "skeleton)", len(extra)))
    reparented = []
    for b in common:
        po, pm = orig.parent_of(b), mod.parent_of(b)
        if po != pm:
            reparented.append(b)
            add(Issue("error", "hierarchy", f"bone{b:02d} hangs from "
                      + (f"bone{pm:02d}" if pm >= 0 else "nothing (a second root)")
                      + "; FF7's from " + (f"bone{po:02d}" if po >= 0 else "nothing (the root)")))
    ho, hm = orig.height, mod.height
    io = {b: i for i, b in enumerate(orig.bones)}
    im = {b: i for i, b in enumerate(mod.bones)}
    # the armature's scale: the median ratio of bone offsets (a re-proportioned
    # model moves a few joints; a scaled armature moves them all)
    ratios, moved = [], []
    for b in common:
        p = orig.parent_of(b)
        if p < 0 or p not in im or b in reparented:
            continue
        lo = float(np.linalg.norm(orig.rest[io[b]] - orig.rest[io[p]]))
        lm = float(np.linalg.norm(mod.rest[im[b]] - mod.rest[im[p]]))
        if lo > 1:
            ratios.append(lm / lo)
        if abs(lm - lo) > 2:
            moved.append((abs(lm - lo), b, lm - lo))
    scale = float(np.median(ratios)) if ratios else 1.0
    rep.skeleton = {"bones": len(mod.bones), "original_bones": len(orig.bones), "missing": missing, "extra": extra,
                    "reparented": reparented, "height": round(hm, 2), "original_height": round(ho, 2),
                    "scale": round(scale, 4), "moved": {f"bone{b:02d}": round(dl, 1) for _, b, dl in sorted(moved)}}
    if refused:
        add(Issue("error", "length", f"the build refuses this file: {refused}"))
    if mod.bones and abs(scale - 1) > SCALE_TOL and not takes:
        add(Issue("warn", "scale", f"the armature is scaled {scale:.2f}x (bones' median length against FF7's); the "
                                   "game keeps FF7's bone lengths, so scale the meshes, not the armature",
                  abs(scale - 1)))
    if moved:
        add(Issue("info", "joints", f"{len(moved)} joints moved from FF7's ("
                                    + ("the build takes the new bone lengths and refits FF7's clips to them"
                                       if takes else "the game keeps FF7's") + "): "
                                    + ", ".join(f"bone{b:02d} {dl:+.0f}" for _, b, dl in sorted(moved, reverse=True)[:6])
                                    + (" …" if len(moved) > 6 else "") + " units"))
    if not mod.bones:
        return rep
    lengths = {}
    long = []
    for b in common:
        p = orig.parent_of(b)
        if p < 0 or p not in im or b in reparented:
            continue
        lo = float(np.linalg.norm(orig.rest[io[b]] - orig.rest[io[p]])) / ho
        lm = float(np.linalg.norm(mod.rest[im[b]] - mod.rest[im[p]])) / hm
        lengths[f"bone{b:02d}"] = [round(lo, 4), round(lm, 4)]
        if abs(lm - lo) > LENGTH_TOL:
            long.append((abs(lm - lo), b, lo, lm))
    rep.skeleton["lengths"] = lengths
    if takes:
        if long:
            add(Issue("info", "proportions", f"{len(long)} bones differ from FF7's by more than {LENGTH_TOL:.2f} H "
                                             f"(the skeleton stands {hm / ho:.2f}x FF7's height): the build takes them"))
    else:
        for d, b, lo, lm in sorted(long, reverse=True)[:6]:
            add(Issue("warn", "length", f"bone{b:02d} (from bone{orig.parent_of(b):02d}) is {lm:.2f} H long, FF7's "
                                        f"{lo:.2f} H: the mesh you model around it will sit off FF7's joint in game", d))
        if len(long) > 6:
            add(Issue("warn", "length", f"{len(long) - 6} more bones off by more than {LENGTH_TOL:.2f} H", 0))
    motion = built if takes else orig
    if motion is not orig:
        rep.skeleton["motion"] = "as built (selected authored clips and refitted native clips)"
    if authored:
        add(Issue("info", "animations", "explicit native animation overrides: " + ", ".join(sorted(authored))))

    pairs, by_order = _match(orig.anim_names, mod.anim_names)
    matched_o = {i for i, _ in pairs}
    matched_m = {j for _, j in pairs}
    gone = [orig.anim_names[i] for i in range(len(orig.anim_names)) if i not in matched_o]
    more = [mod.anim_names[j] for j in range(len(mod.anim_names)) if j not in matched_m]
    if by_order:
        add(Issue("info", "animations", "some animations matched by order, not by name (keep the export's names)"))
    if gone:
        add(Issue("error", "animations", f"{len(gone)} of FF7's {len(orig.anim_names)} animations missing: "
                                         + ", ".join(gone[:8]) + ("…" if len(gone) > 8 else ""), len(gone)))
    if more:
        add(Issue("error", "animations", f"{len(more)} animations FF7 does not have: " + ", ".join(more[:8])
                                         + ("…" if len(more) > 8 else "") + " (the game plays only FF7's)", len(more)))
    cb_o = [motion.bones.index(b) for b in common]
    cb_m = [im[b] for b in common]
    ho = motion.height
    root = orig.root if orig.root in im else (common[0] if common else 0)
    off = []
    sunk = []
    for i in range(len(orig.anim_names)):
        if i not in matched_o:
            rep.anims.append(AnimResult(orig.anim_names[i], None, orig.anim_frames[i], None))
    for i, j in pairs:
        selected = orig.anim_names[i] in authored and takes
        fo, fm = motion.anim_frames[i] if selected else orig.anim_frames[i], mod.anim_frames[j]
        r = AnimResult(orig.anim_names[i], mod.anim_names[j], fo, fm)
        if fo != fm:
            add(Issue("error", "frames", f"{orig.anim_names[i]}: {fm} authored frames, the game plays {fo}",
                      abs(fm - fo)))
        if common:
            po = np.asarray(motion.positions(i), float)[:, cb_o]
            pm = _resample(np.asarray(mod.positions(j), float), fo)[:, cb_m]
            if motion is not orig and not selected:  # the file's root moved as the build moves FF7's
                lift = np.asarray(motion.positions(i), float)[:, motion.bones.index(motion.root), 1] - \
                    np.asarray(orig.positions(i), float)[:, orig.bones.index(orig.root), 1]
                pm = pm.copy()
                pm[..., 1] += lift[:len(pm), None]
            k = common.index(root)
            rm = pm[:, k:k + 1]
            qo = po / ho
            rq = rm / ho                       # the root's path across the floor: a world distance
            rq[..., 1] = rm[..., 1] / hm       # its height: in proportion (longer legs raise the hips)
            qm = pm / ho if selected else rq + (pm - rm) / hm
            d = np.linalg.norm(qm - qo, axis=-1)                 # (F, B)
            f, b = np.unravel_index(int(np.argmax(d)), d.shape)
            r.max, r.mean = float(d.max()), float(d.mean())
            r.worst_frame, r.worst_bone = int(f), int(common[b])
            r.root = float(d[:, k].max())
            # the floor: FF7's lowest joint per frame against the mod's (y down: larger = lower)
            low = (pm[..., 1].max(1) - po[..., 1].max(1)) / ho
            r.floor = float(low.max())
            r.floor_frame = int(np.argmax(low))
            r.floor_bone = int(common[int(np.argmax(pm[r.floor_frame, :, 1]))])
            if r.floor > FLOOR_TOL:
                sunk.append(r)
            if r.mean > MEAN_TOL or r.max > MAX_TOL:
                off.append(r)
        rep.anims.append(r)
    off.sort(key=lambda a: -a.max)
    for r in off[:4]:
        add(Issue("warn", "trajectory", f"{r.name}: joints off built paths by {r.mean:.2f} H on average, "
                                        f"{r.max:.2f} H at worst (bone{r.worst_bone:02d}, frame {r.worst_frame})", r.max))
    if len(off) > 4:
        add(Issue("warn", "trajectory", f"{len(off) - 4} more animations off built paths (up to "
                                        f"{off[4].max:.2f} H): " + ", ".join(a.name for a in off[4:12])
                  + (" …" if len(off) > 12 else ""), off[4].max))
    if sunk:
        w = max(sunk, key=lambda a: a.floor)
        add(Issue("warn", "floor", f"the lowest joint goes {w.floor:.2f} H below FF7's lowest in {len(sunk)} "
                                   f"animation{'s' * (len(sunk) > 1)} (worst {w.name} frame {w.floor_frame}, "
                                   f"bone{w.floor_bone:02d}): it sinks into the floor (longer legs need the root "
                                   "raised with them)", w.floor))
    return rep


# -- the ghost overlay ---------------------------------------------------------------------

KEY = (1, 2, 3)                    # a colour the rasteriser never writes (it keeps 5 bits per channel)
GHOST = (80, 220, 255)
MOD = (255, 160, 60)
WORST = (255, 60, 60)
PANEL = (300, 300)


def _scaled_about(mats: np.ndarray, k: float, centre: np.ndarray) -> np.ndarray:
    out = mats.copy()
    out[:, :3, :3] *= k
    out[:, :3, 3] = k * mats[:, :3, 3] + (1 - k) * centre
    return out


def _skeleton(d: ImageDraw.ImageDraw, cam, pts: np.ndarray, parents: list[int], bones: list[int], color,
              width: int, dot: int) -> np.ndarray:
    scr = cam.project(pts)[:, :2]
    idx = {b: i for i, b in enumerate(bones)}
    for i, p in enumerate(parents):
        if p in idx:
            d.line([tuple(scr[idx[p]]), tuple(scr[i])], fill=color, width=width)
    for x, y in scr:
        d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=color)
    return scr


def ghost_panel(orig: Rig, mod: Rig, rep: Report, oi: int, mi: int, fo: int, yaw: float) -> Image.Image:
    """One view of one frame: the mod as authored, FF7's pose (scaled to the
    mod's height about its root) as a cyan silhouette and skeleton."""
    from .raster import ortho
    from .render import draw, posed
    k = mod.height / orig.height
    fm = int(round(fo * (mod.anim_frames[mi] - 1) / max(1, orig.anim_frames[oi] - 1))) if orig.anim_frames[oi] > 1 else 0
    jo = np.asarray(orig.positions(oi), float)[fo]
    jm = np.asarray(mod.positions(mi), float)[min(fm, mod.anim_frames[mi] - 1)]
    r = jo[orig.bones.index(orig.root)] if orig.root in orig.bones else np.zeros(3)
    jo_s = r + (jo - r) * k
    pts = [jo_s, jm]
    om = mm = None
    if orig.model is not None and len(orig.model.tris):
        om = _scaled_about(orig.model.poses(oi)[fo], k, r)
        pts.append(posed(orig.model, om).reshape(-1, 3))
    if mod.model is not None and len(mod.model.tris):
        p = mod.model.poses(mi)
        mm = p[min(fm, len(p) - 1)]
        pts.append(posed(mod.model, mm).reshape(-1, 3))
    allp = np.concatenate(pts)
    lo, hi = allp.min(0), allp.max(0)
    centre = (lo + hi) / 2
    cam = ortho(centre, yaw + (mod.model.front if mod.model is not None else 0), 1.0, PANEL)
    ext = cam.project(allp)[:, :2]
    span = np.maximum(ext.max(0) - ext.min(0), 1.0)
    cam.scale = 0.86 * min(PANEL[0] / span[0], (PANEL[1] - 16) / span[1])
    if mm is not None:
        img = draw(mod.model, mm, cam, floor=False, dither=False, background=(24, 26, 32))
    else:
        img = Image.new("RGB", PANEL, (24, 26, 32))
    base = np.asarray(img, float)
    if om is not None:
        sil = np.asarray(draw(orig.model, om, cam, floor=False, dither=False, lighting=False, background=KEY,
                              highlight=np.ones(len(orig.model.tris), bool)))
        mask = (sil != KEY).any(-1)
        base[mask] = base[mask] * 0.7 + np.array(GHOST) * 0.3
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        base[edge] = GHOST
    out = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    _skeleton(d, cam, jo_s, orig.parents, orig.bones, GHOST, 3, 3)
    scr = _skeleton(d, cam, jm, mod.parents, mod.bones, MOD, 2, 2)
    res = next((a for a in rep.anims if a.name == orig.anim_names[oi]), None)
    if res is not None and res.worst_bone in mod.bones:
        x, y = scr[mod.bones.index(res.worst_bone)]
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=WORST, width=2)
    return out


def ghost_sheet(orig: Rig, mod: Rig, rep: Report, count: int = 3) -> Image.Image | None:
    """The worst frames (worst animation first, then any other over the
    tolerance), each from the 3/4 view and the side."""
    from . import sheets
    names_m = {n: j for j, n in enumerate(mod.anim_names)}
    done = [a for a in rep.anims if a.mod_frames is not None and a.mod_name in names_m]
    if not done or not mod.bones:
        return None
    done.sort(key=lambda a: -a.max)
    pick = [done[0]] + [a for a in done[1:] if a.max > MAX_TOL or a.mean > MEAN_TOL][:count - 1]
    rows = []
    rep.frames_shown = []
    for a in pick:
        oi = orig.anim_names.index(a.name)
        mi = names_m[a.mod_name]
        views = [ghost_panel(orig, mod, rep, oi, mi, a.worst_frame, yaw) for yaw in (30.0, 90.0)]
        rows.append(sheets.label(sheets.beside(*views), f"{a.name} frame {a.worst_frame}/{a.frames}: worst bone"
                                 f"{a.worst_bone:02d} {a.max:.2f} H, mean {a.mean:.2f} H", 12))
        rep.frames_shown.append({"anim": a.name, "frame": a.worst_frame, "bone": a.worst_bone, "max": round(a.max, 4)})
    key = sheets.label(Image.new("RGB", (rows[0].width, 1), sheets.PAPER),
                       "cyan: FF7 (scaled to the mod's height)   orange: the mod   red: worst joint", 11, sheets.DIM)
    return sheets.stack(key, *rows)


# -- running it ------------------------------------------------------------------------------

def original(kind: str, name: str, disc: int = 1, file: str | None = None) -> PreviewModel:
    """The template: the model on the base disc with its own animations."""
    from .sources import load
    kw = {"anims": "own"} if kind == "field" else ({"weapon": 0} if kind == "battle" else {"file": file})
    return load(kind, name, None, None, disc, **kw).model


def run(kind: str, name: str, gltf: Path, out: Path | None = None, disc: int = 1, file: str | None = None,
        orig_model: PreviewModel | None = None, ghost: bool = True) -> Report:
    """Check `gltf` against the original; with `out`, write animcheck.json,
    animcheck.txt and (when `ghost`) animcheck.png there."""
    from . import gltfmodel
    om = orig_model or original(kind, name, disc, file)
    o = rig_from_model(om)
    try:
        g = gltfmodel.load(Path(gltf), kind, name)
    except (OSError, ValueError, KeyError, IndexError) as e:
        rep = Report(kind, name.upper(), o.source, str(gltf))
        rep.issues.append(Issue("error", "file", f"can't read {gltf}: {e}"))
        return _write(rep, out)
    m = rig_from_gltf(g)
    built, refused, authored = _as_built(kind, name, Path(gltf), disc, file)
    rep = compare(o, m, kind, name.upper(), built, refused, authored)
    for n in g.notes:
        rep.issues.append(Issue("info", "file", n))
    if out is not None and ghost:
        img = ghost_sheet(built if authored and built is not None else o, m, rep)
        if img is not None:
            out.mkdir(parents=True, exist_ok=True)
            img.save(out / "animcheck.png")
            rep.ghost = str(out / "animcheck.png")
    return _write(rep, out)


def _as_built(kind: str, name: str, gltf: Path, disc: int, file: str | None) -> tuple[Rig | None, str, set[str]]:
    """Get the native rig, any import failure, and the clips that use native authored motion."""
    from ..fieldmodel.animation_import import selection
    from ..fieldmodel.gltf import Gltf
    from .sources import load
    kw = {"weapon": 0} if kind == "battle" else ({"anims": "own"} if kind == "field" else {"file": file})
    try:
        spec = selection(Gltf(gltf).doc)
        ld = load(kind, name, gltf, None, disc, **kw)
    except (OSError, ValueError, KeyError) as e:
        return None, str(e), set()
    if ld.errors:
        return None, "; ".join(ld.errors), set()
    # A map-only GLB inherits its party model's native clips, including retimed ones.
    authored = set(ld.extra.get("imported_clips", ()))
    if spec:
        authored.update(spec["clips"])
    if not ld.extra.get("lengths") and not authored:
        return None, "", authored
    return rig_from_model(ld.model), "", authored


def _write(rep: Report, out: Path | None) -> Report:
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "animcheck.json").write_text(json.dumps(rep.to_json(), indent=1))
        (out / "animcheck.txt").write_text(rep.text() + "\n")
    return rep

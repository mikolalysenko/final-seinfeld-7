"""Skin check: an edited model posed through every original animation, next
to the original, looking for what will look wrong in game.

FF7 skins rigidly (every polygon rides one bone), so "bad skinning" shows up
as geometry following the wrong bone. The checks, all in PS1 units, with
tolerances relative to the model's rest height H:

* **wrong bone**: a vertex rides bone b but sits on bone a's original
  geometry (nearest original vertex on a, much nearer than anything on b);
  flagged when b and a carry it apart by more than 8% of H in some frame.
* **stretch**: vertices of different bones that touch at rest (a welded
  seam) and drift apart by more than 6% of H in some frame, further than the
  original's seams between the same two bones ever open.
* **unweighted**: glTF meshes the importer skips or rejects (field: not
  skinned or zero weights; battle: not under a boneNN node), blended
  weights (FF7 keeps only the strongest bone), geometry on a bone that had
  none (it will not follow the body).
* **inside out**: a bone whose triangles' signed volume flipped against the
  original (Blender's negative scale or flipped normals); the game culls
  back faces, so those parts look hollow.
* **budget**: polygons against the game's limits (sources.Loaded.extra and
  docs/FORMATS.md), per-part format limits, file room.
* **proportions** (T141, field models T145): battle, summon and field models
  may take other bone lengths than FF7's (battlemodel.import_gltf,
  fieldmodel.proportions). The wrong-bone and seam
  checks then compare with FF7's geometry on the new skeleton (a shorter
  shin is not "on the thigh's geometry"), and two more checks look for what
  a proportion change can break, against FF7's model in the same frames:
  * **floor**: the lowest point of the body going more than FLOOR_SINK below
    FF7's (feet through the floor), or more than FLOOR_FLOAT above it where
    FF7's feet are on the floor (floating);
  * **weapon**: a weapon held in FF7's clip (fixed in one bone's frame, its
    hand) drifting more than WEAPON_DRIFT from that bone in the mod.

A re-cast with another body plan (docs/RIGS.md) puts parts on purpose where
other bones' geometry was (a rooster's head on Red XIII's neck bones). Its
rig spec (mod/rigs/<case>.toml, `[skin] by_design`) lists those (riding
bone, original bone) pairs; `by_design` turns their wrong-bone warnings into
info, so the check still catches accidental ones. Info issues are not
highlighted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import PreviewModel
from .render import posed

WRONG_BONE = 0.08      # of the rest height: how far two bones must carry a vertex apart
NEAR = 0.03            # of H: a vertex this close to its own bone's original geometry is fine
STRETCH = 0.06         # of H: a seam that opens wider than this (and wider than the original's)
WELD = 0.004           # of H: corners closer than this at rest form a seam
FLOOR_SINK = 0.04      # of H: the body's lowest point this far below FF7's (in the same frame)
FLOOR_FLOAT = 0.06     # of H: ... or this far above it while FF7's stands on its rest floor
FLOOR_CONTACT = 0.02   # of H: FF7's lowest point this near its rest floor counts as standing
WEAPON_HELD = 0.02     # of H: a weapon this still in one bone's frame (FF7's clip) is held by it
WEAPON_DRIFT = 0.05    # of H: the mod's weapon this far from where that bone held FF7's


@dataclass
class Issue:
    level: str                     # error, warn, info
    what: str                      # budget, unweighted, wrong-bone, stretch, inside-out
    text: str
    tris: list[int] = field(default_factory=list)      # triangles of the edited model to highlight
    where: tuple[int, int] | None = None               # (animation, frame) where it is worst
    amount: float = 0.0


@dataclass
class Report:
    name: str
    kind: str
    issues: list[Issue]
    anims: int = 0
    frames: int = 0
    height: float = 0.0

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    def flagged(self, n: int) -> np.ndarray:
        mask = np.zeros(n, bool)
        for i in self.issues:
            if i.tris and i.level != "info":
                mask[np.asarray(i.tris, int)] = True
        return mask

    def worst(self) -> Issue | None:
        posed_ = [i for i in self.issues if i.where is not None]
        return max(posed_, key=lambda i: i.amount) if posed_ else None

    def text(self, model: PreviewModel | None = None) -> str:
        head = (f"skin check: {self.name} ({self.kind}), {self.anims} animations, {self.frames} frames, "
                f"rest height {self.height:.0f} units")
        if not self.issues:
            return head + "\n  no problems found"
        out = [head]
        for i in sorted(self.issues, key=lambda i: ("error", "warn", "info").index(i.level)):
            where = ""
            if i.where is not None and model is not None and i.where[0] < len(model.anims):
                where = f" (worst: {model.anims[i.where[0]].name} frame {i.where[1]})"
            out.append(f"  {i.level.upper():5} {i.what}: {i.text}{where}")
        return "\n".join(out)

    def json(self) -> dict:
        return {"name": self.name, "kind": self.kind, "ok": self.ok, "animations": self.anims,
                "frames": self.frames, "height": self.height,
                "issues": [{"level": i.level, "what": i.what, "text": i.text, "triangles": len(i.tris),
                            "where": i.where, "amount": round(i.amount, 1)} for i in self.issues]}


def vertices(m: PreviewModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids, bone, bone-frame position) of every distinct vertex."""
    vid = m.tris.vid.reshape(-1)
    ids, first = np.unique(vid, return_index=True)
    bone = np.repeat(m.tris.bone, 3)[first]
    pos = m.tris.pos.reshape(-1, 3)[first]
    return ids, bone, pos


def to_model(mats: np.ndarray, bone: np.ndarray, pos: np.ndarray) -> np.ndarray:
    m = mats[bone]
    return np.einsum("nij,nj->ni", m[:, :3, :3], pos) + m[:, :3, 3]


def _nearest(a: np.ndarray, b: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For each row of a: (index into b, distance) of the nearest row of b."""
    idx = np.zeros(len(a), int)
    dist = np.full(len(a), np.inf)
    if not len(b):
        return idx, dist
    for s in range(0, len(a), chunk):
        d = np.linalg.norm(a[s:s + chunk, None] - b[None], axis=-1)
        k = d.argmin(1)
        idx[s:s + chunk] = k
        dist[s:s + chunk] = d[np.arange(len(k)), k]
    return idx, dist


def _pairs(x: np.ndarray, bone: np.ndarray, r: float, chunk: int = 512) -> np.ndarray:
    """(i, j) with i < j, different bones, |x_i - x_j| <= r."""
    out = []
    for s in range(0, len(x), chunk):
        d = np.linalg.norm(x[s:s + chunk, None] - x[None], axis=-1)
        i, j = np.nonzero(d <= r)
        i += s
        keep = (i < j) & (bone[i] != bone[j])
        out.append(np.stack([i[keep], j[keep]], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), int)


def _signed_volume(m: PreviewModel) -> dict[int, float]:
    p = m.tris.pos
    v = np.einsum("ti,ti->t", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6
    return {int(b): float(v[m.tris.bone == b].sum()) for b in np.unique(m.tris.bone)}


def check(mod: PreviewModel, orig: PreviewModel | None, loaded=None, gltf: Path | None = None,
          kind: str | None = None, by_design: dict | None = None) -> Report:
    """`by_design`: {"pairs": {(riding bone, original bone), ...}, "source": "mod/rigs/x.toml"}
    (fs7.preview.rigs.by_design), the deliberate re-mappings of a re-cast's rig."""
    kind = kind or mod.kind
    designed = set(map(tuple, (by_design or {}).get("pairs", ())))
    issues: list[Issue] = []
    if loaded is not None:
        issues += [Issue("error", "import", e) for e in loaded.errors]
    if gltf is not None:
        issues += weight_issues(Path(gltf), kind)
        if kind != "field" and orig is not None and len(orig.tris):
            have = gltf_joints(Path(gltf))
            kept = [b for b in np.unique(orig.tris.bone).tolist()
                    if b != orig.weapon_bone and f"bone{b:02d}" not in have]
            if kept and have:
                issues.append(Issue("info", "unweighted", "no mesh under " + ", ".join(f"bone{b:02d}" for b in kept)
                                    + " in the glTF: the import keeps the original geometry there"))
    issues += budget_issues(mod, orig, loaded)
    rep = Report(mod.name, kind, issues)
    if not len(mod.tris) or not mod.anims:
        return rep
    if orig is not None:
        rp = proportioned(orig, mod)
        if rp is not None:        # floor and weapon against FF7's model as it is; then FF7's on the new skeleton
            issues.append(Issue("info", "proportions", rp[1]))
            issues += floor_issues(mod, orig) + weapon_issues(mod, orig)
            orig = rp[0]          # wrong bones and seams: FF7's geometry on the new skeleton
    rest = mod.poses(0)[0]
    x_all = posed(mod, rest).reshape(-1, 3)
    h = float(np.ptp(x_all[:, 1])) or 1.0
    rep.height = h
    ids, bone, pos = vertices(mod)
    x = to_model(rest, bone, pos)
    tri_of_vertex = _tri_lookup(mod, ids)

    # geometry on bones that had none
    if orig is not None and len(orig.tris):
        had = set(np.unique(orig.tris.bone).tolist())
        for b in sorted(set(np.unique(mod.tris.bone).tolist()) - had):
            if b == mod.weapon_bone:
                continue
            tris = np.nonzero(mod.tris.bone == b)[0].tolist()
            root = " (the root: it stays put while the body animates)" if mod.parents[b] < 0 else ""
            issues.append(Issue("warn", "unweighted", f"{len(tris)} triangles on bone{b:02d}, which had no "
                                f"geometry in the original{root}", tris))
        # inside-out parts
        vo, vm = _signed_volume(orig), _signed_volume(mod)
        for b, v in vm.items():
            o = vo.get(b)
            if o is not None and abs(o) > 1 and abs(v) > 1 and np.sign(o) != np.sign(v):
                tris = np.nonzero(mod.tris.bone == b)[0].tolist()
                issues.append(Issue("warn", "inside-out", f"bone{b:02d}: its faces wind the other way than the "
                                    f"original's (flipped normals or a negative scale); the game culls back "
                                    f"faces, so it will look hollow", tris))

    # pose sweep
    anim_ids = list(range(len(mod.anims)))
    rest_inv = np.linalg.inv(rest)
    suspects = np.zeros(0, int)
    anchor = np.zeros(0, int)
    if orig is not None and len(orig.tris):
        oid, obone, opos = vertices(orig)
        ox = to_model(orig.poses(0)[0], obone, opos)
        k, d_best = _nearest(x, ox)
        a = obone[k]
        d_own = np.full(len(x), np.inf)
        for b in np.unique(bone):
            sel = bone == b
            mine = obone == b
            if mine.any():
                _, d_own[sel] = _nearest(x[sel], ox[mine])
        cand = (a != bone) & (d_own > np.maximum(2 * d_best, NEAR * h))
        if mod.weapon_bone is not None:
            cand &= bone != mod.weapon_bone
        suspects = np.nonzero(cand)[0]
        anchor = a[suspects]
    pairs = _pairs(x, bone, WELD * h)
    if mod.weapon_bone is not None and len(pairs):
        pairs = pairs[(bone[pairs[:, 0]] != mod.weapon_bone) & (bone[pairs[:, 1]] != mod.weapon_bone)]
    base_open = _seam_baseline(orig, h) if orig is not None else {}
    dev = np.zeros(len(suspects))
    dev_at = [(0, 0)] * len(suspects)
    sep = np.zeros(len(pairs))
    sep_at = [(0, 0)] * len(pairs)
    for ai in anim_ids:
        p = mod.poses(ai)
        rep.anims += 1
        rep.frames += len(p)
        rel = p @ rest_inv[None]                      # (F, B, 4, 4) rest -> frame
        if len(suspects):
            xs = np.c_[x[suspects], np.ones(len(suspects))]
            pb = np.einsum("fnij,nj->fni", rel[:, bone[suspects]], xs)
            pa = np.einsum("fnij,nj->fni", rel[:, anchor], xs)
            d = np.linalg.norm((pb - pa)[..., :3], axis=-1)       # (F, N)
            f = d.argmax(0)
            m = d[f, np.arange(len(f))]
            better = m > dev
            dev[better] = m[better]
            for n in np.nonzero(better)[0]:
                dev_at[n] = (ai, int(f[n]))
        if len(pairs):
            xi = np.c_[x[pairs[:, 0]], np.ones(len(pairs))]
            xj = np.c_[x[pairs[:, 1]], np.ones(len(pairs))]
            pi_ = np.einsum("fnij,nj->fni", rel[:, bone[pairs[:, 0]]], xi)
            pj = np.einsum("fnij,nj->fni", rel[:, bone[pairs[:, 1]]], xj)
            d = np.linalg.norm((pi_ - pj)[..., :3], axis=-1)
            f = d.argmax(0)
            m = d[f, np.arange(len(f))]
            better = m > sep
            sep[better] = m[better]
            for n in np.nonzero(better)[0]:
                sep_at[n] = (ai, int(f[n]))

    # wrong bone, grouped by (own bone, anchor bone)
    bad = dev > WRONG_BONE * h
    groups: dict[tuple[int, int], list[int]] = {}
    for n in np.nonzero(bad)[0]:
        groups.setdefault((int(bone[suspects[n]]), int(anchor[n])), []).append(n)
    for (b, a), ns in sorted(groups.items(), key=lambda kv: -max(dev[n] for n in kv[1])):
        worst = max(ns, key=lambda n: dev[n])
        tris = sorted({t for n in ns for t in tri_of_vertex[suspects[n]]})
        text = (f"{len(ns)} vertices ride bone{b:02d} but sit on bone{a:02d}'s original geometry; the two carry "
                f"them up to {dev[worst]:.0f} units apart")
        if (b, a) in designed:
            issues.append(Issue("info", "wrong-bone", text + f" (by design: {by_design.get('source', 'the rig')})",
                                tris, dev_at[worst], 0.0))
            continue
        issues.append(Issue("warn", "wrong-bone", text, tris, dev_at[worst], float(dev[worst])))
    # stretch, grouped by bone pair
    groups = {}
    for n in range(len(pairs)):
        i, j = pairs[n]
        key = tuple(sorted((int(bone[i]), int(bone[j]))))
        limit = max(STRETCH * h, 1.5 * base_open.get(key, 0.0))
        if sep[n] > limit:
            groups.setdefault(key, []).append(n)
    for key, ns in sorted(groups.items(), key=lambda kv: -max(sep[n] for n in kv[1])):
        worst = max(ns, key=lambda n: sep[n])
        tris = sorted({t for n in ns for v in pairs[n] for t in tri_of_vertex[v]})
        base = base_open.get(key)
        issues.append(Issue("warn", "stretch", f"seam bone{key[0]:02d}/bone{key[1]:02d}: {len(ns)} touching vertex "
                            f"pairs open up to {sep[worst]:.0f} units"
                            + (f" (the original's seams there: {base:.0f})" if base else
                               " (the original has no seam there)"), tris, sep_at[worst], float(sep[worst])))
    return rep


# -- proportions (T141) -------------------------------------------------------------

def _joints(m: PreviewModel, anim: int | None = 0) -> np.ndarray:
    nb = m.weapon_bone if m.weapon_bone is not None else len(m.parents)
    return m.poses(anim)[..., :nb, :3, 3]


def proportioned(orig: PreviewModel, mod: PreviewModel) -> tuple[PreviewModel, str] | None:
    """When `mod` has FF7's skeleton with other bone lengths: FF7's model posed on the mod's
    skeleton and clips (geometry is in bone frames, so that is FF7's mesh at the new
    proportions), and a line saying what changed. None when the proportions are FF7's."""
    from dataclasses import replace
    nb = orig.weapon_bone if orig.weapon_bone is not None else len(orig.parents)
    nm = mod.weapon_bone if mod.weapon_bone is not None else len(mod.parents)
    if nb != nm or list(orig.parents[:nb]) != list(mod.parents[:nm]) or not orig.anims or not mod.anims:
        return None
    jo, jm = _joints(orig)[0], _joints(mod)[0]
    lo = [float(np.linalg.norm(jo[i] - jo[p])) for i, p in enumerate(orig.parents[:nb]) if p >= 0]
    lm = [float(np.linalg.norm(jm[i] - jm[p])) for i, p in enumerate(mod.parents[:nm]) if p >= 0]
    moved = [(b, a) for b, a in zip(lm, lo) if abs(b - a) > 1.5]
    if not moved:
        return None
    if orig.weapon_bone is not None and mod.weapon_bone is None:
        return None
    ho = float(np.ptp(jo[:, 1])) or 1.0
    hm = float(np.ptp(jm[:, 1]))
    rp = replace(orig, poser=mod.poser, anims=mod.anims, source=f"{orig.source} on the mod's skeleton")
    return rp, (f"{len(moved)} bones take new lengths (the skeleton stands {hm / ho:.2f}x FF7's height); "
                "wrong-bone and seam checks use FF7's geometry on the new skeleton")


def _body_low(m: PreviewModel, anim: int) -> np.ndarray:
    """(F,) the lowest point (largest y: y is down) of the body, weapon left out, per frame."""
    from .render import posed
    keep = m.tris.bone != m.weapon_bone if m.weapon_bone is not None else np.ones(len(m.tris), bool)
    if not keep.any():
        return np.zeros(len(m.poses(anim)))
    sub = PreviewModel(m.name, m.kind, m.source, m.parents, _take(m.tris, keep), m.textures, m.anims, m.poser,
                       weapon_bone=m.weapon_bone)
    return np.array([posed(sub, p)[..., 1].max() for p in m.poses(anim)])


def _take(t, keep):
    from .model import Tris
    return Tris(t.bone[keep], t.pos[keep], t.rgb[keep], t.uv[keep], t.tex[keep], t.semi[keep], t.poly[keep],
                t.vid[keep], None if t.normal is None else t.normal[keep])


def floor_issues(mod: PreviewModel, orig: PreviewModel) -> list[Issue]:
    """Feet through the floor or floating, against FF7's model frame by frame."""
    if len(mod.anims) != len(orig.anims) or not len(orig.tris) or not len(mod.tris):
        return []
    from .render import posed
    lo0 = _body_low(orig, 0)
    h = float(np.ptp(posed(orig, orig.poses(0)[0]).reshape(-1, 3)[:, 1])) or 1.0
    rest_floor = float(lo0[0])
    sink = (0.0, 0, 0)
    flt = (0.0, 0, 0)
    n_sink = n_float = 0
    for a in range(len(orig.anims)):
        lo = lo0 if a == 0 else _body_low(orig, a)
        lm = _body_low(mod, a)
        f = min(len(lo), len(lm))
        d = lm[:f] - lo[:f]                       # > 0: the mod reaches lower (y down)
        if d.max() > FLOOR_SINK * h:
            n_sink += 1
            k = int(d.argmax())
            if d[k] > sink[0]:
                sink = (float(d[k]), a, k)
        standing = np.abs(lo[:f] - rest_floor) < FLOOR_CONTACT * h
        up = np.where(standing, -d, 0.0)
        if up.max() > FLOOR_FLOAT * h:
            n_float += 1
            k = int(up.argmax())
            if up[k] > flt[0]:
                flt = (float(up[k]), a, k)
    out = []
    if n_sink:
        out.append(Issue("warn", "floor", f"the body goes up to {sink[0]:.0f} units ({sink[0] / h:.2f} H) below "
                         f"FF7's lowest point in {n_sink} animation{'s' * (n_sink > 1)}: feet through the floor",
                         where=(sink[1], sink[2]), amount=sink[0]))
    if n_float:
        out.append(Issue("warn", "floor", f"the body's lowest point is up to {flt[0]:.0f} units ({flt[0] / h:.2f} H) "
                         f"above FF7's while FF7's stands on the floor, in {n_float} animation"
                         f"{'s' * (n_float > 1)}: floating", where=(flt[1], flt[2]), amount=flt[0]))
    return out


def weapon_issues(mod: PreviewModel, orig: PreviewModel) -> list[Issue]:
    """A weapon FF7 holds in one bone's frame (a hand) that the mod's clip leaves elsewhere."""
    if orig.weapon_bone is None or mod.weapon_bone is None or len(mod.anims) != len(orig.anims):
        return []
    wb = orig.weapon_bone
    h = float(np.ptp(_joints(orig)[0][:, 1])) or 1.0
    worst = (0.0, 0, 0, 0)
    bad = 0

    def local(p):
        r, o = p[:, :wb, :3, :3], p[:, :wb, :3, 3]              # (F, B, 3, 3), (F, B, 3)
        return np.einsum("fbji,fbj->fbi", r, p[:, wb, None, :3, 3] - o)
    places, spreads, frames = {}, {}, {}
    for a in range(len(orig.anims)):
        po, pm = orig.poses(a), mod.poses(a)
        f = min(len(po), len(pm))
        lo = local(po[:f])
        places[a] = (lo, local(pm[:f]))
        spreads[a] = np.linalg.norm(lo - lo.mean(0), axis=-1).max(0)
        frames[a] = f
    # the bone that holds it: the build's own rule (a one-frame clip follows the model's usual hand, T246)
    from ..battlemodel import HOLD_TOLERANCE, _holding_bones
    holds = _holding_bones(spreads, frames, HOLD_TOLERANCE * h)
    for a, (lo, lm) in places.items():
        hold = holds[a]
        if spreads[a][hold] > WEAPON_HELD * h:
            continue                              # not held still in this clip (thrown, twirled)
        d = np.linalg.norm(lm[:, hold] - lo[:, hold], axis=-1)
        if d.max() > WEAPON_DRIFT * h:
            bad += 1
            k = int(d.argmax())
            if d[k] > worst[0]:
                worst = (float(d[k]), a, k, hold)
    if not bad:
        return []
    return [Issue("warn", "weapon", f"the weapon leaves the hand: up to {worst[0]:.0f} units ({worst[0] / h:.2f} H) "
                  f"from where bone{worst[3]:02d} holds FF7's, in {bad} animation{'s' * (bad > 1)}",
                  where=(worst[1], worst[2]), amount=worst[0])]


def _tri_lookup(m: PreviewModel, ids: np.ndarray) -> list[list[int]]:
    """Distinct-vertex index -> triangles using it."""
    pos = {int(v): k for k, v in enumerate(ids)}
    out: list[list[int]] = [[] for _ in ids]
    for t, row in enumerate(m.tris.vid):
        for v in set(row.tolist()):
            out[pos[v]].append(t)
    return out


def _seam_baseline(orig: PreviewModel, h: float) -> dict[tuple[int, int], float]:
    """How far the original's own seams open, per bone pair, over its animations."""
    if not len(orig.tris) or not orig.anims:
        return {}
    rest = orig.poses(0)[0]
    _, bone, pos = vertices(orig)
    x = to_model(rest, bone, pos)
    pairs = _pairs(x, bone, WELD * h)
    if orig.weapon_bone is not None and len(pairs):
        pairs = pairs[(bone[pairs[:, 0]] != orig.weapon_bone) & (bone[pairs[:, 1]] != orig.weapon_bone)]
    if not len(pairs):
        return {}
    inv = np.linalg.inv(rest)
    sep = np.zeros(len(pairs))
    xi = np.c_[x[pairs[:, 0]], np.ones(len(pairs))]
    xj = np.c_[x[pairs[:, 1]], np.ones(len(pairs))]
    for ai in range(len(orig.anims)):
        rel = orig.poses(ai) @ inv[None]
        pi_ = np.einsum("fnij,nj->fni", rel[:, bone[pairs[:, 0]]], xi)
        pj = np.einsum("fnij,nj->fni", rel[:, bone[pairs[:, 1]]], xj)
        sep = np.maximum(sep, np.linalg.norm((pi_ - pj)[..., :3], axis=-1).max(0))
    out: dict[tuple[int, int], float] = {}
    for n, (i, j) in enumerate(pairs):
        key = tuple(sorted((int(bone[i]), int(bone[j]))))
        out[key] = max(out.get(key, 0.0), float(sep[n]))
    return out


# -- what the glTF itself says ------------------------------------------------

def gltf_joints(path: Path) -> set[str]:
    """Names of the boneNN/weaponNN nodes with a mesh node under them (battle glTFs)."""
    import re
    from ..battlemodel import Gltf
    try:
        doc = Gltf(path).doc
    except (OSError, ValueError, KeyError):
        return set()
    nodes = doc.get("nodes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    joint = re.compile(r"^(bone|weapon)\d+$")
    out = set()
    for i, n in enumerate(nodes):
        if "mesh" not in n or re.sub(r"\.\d{3}$", "", n.get("name", "")).lower().startswith("ref_"):
            continue
        j = i
        while j in parent and not joint.match(re.sub(r"\.\d{3}$", "", nodes[j].get("name", ""))):
            j = parent[j]
        name = re.sub(r"\.\d{3}$", "", nodes[j].get("name", ""))
        if joint.match(name):
            out.add(name)
    return out


def weight_issues(path: Path, kind: str) -> list[Issue]:
    """Meshes the importer would skip or misplace, read straight from the glTF."""
    import re
    out: list[Issue] = []
    try:
        if kind == "field":
            from ..fieldmodel.gltf import Gltf
            g = Gltf(path)
        else:
            from ..battlemodel import Gltf
            g = Gltf(path)
    except (OSError, ValueError, KeyError) as e:
        return [Issue("error", "import", f"{path}: can't read the glTF ({e})")]
    nodes = g.doc.get("nodes", [])
    meshes = g.doc.get("meshes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    joint = re.compile(r"^(bone|weapon)\d+$")
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        name = node.get("name") or meshes[node["mesh"]].get("name") or f"node {ni}"
        if re.sub(r"\.\d{3}$", "", name).lower().startswith("ref_"):
            continue                  # the template's reference layer: the importers skip it
        if kind == "field":
            if "skin" not in node:
                out.append(Issue("error", "unweighted", f"mesh {name!r} is not skinned to the armature "
                                 f"(parent it with Armature Deform, weights to one boneNN per face)"))
                continue
            zero = blended = total = 0
            for prim in meshes[node["mesh"]]["primitives"]:
                a = prim["attributes"]
                if "WEIGHTS_0" not in a:
                    continue
                w = np.asarray(g.accessor(a["WEIGHTS_0"]), float)
                s = np.sort(w, axis=1)
                total += len(w)
                zero += int((w.sum(1) < 1e-6).sum())
                blended += int((s[:, -2] > 0.05 * np.maximum(s[:, -1], 1e-9)).sum())
            if zero:
                out.append(Issue("error", "unweighted", f"mesh {name!r}: {zero} of {total} corners have no "
                                 f"weights (they land on the first joint)"))
            if blended:
                out.append(Issue("info", "unweighted", f"mesh {name!r}: {blended} of {total} corners are "
                                 f"weighted to 2+ bones; FF7 parts are rigid, the importer keeps the strongest"))
        else:
            if "skin" in node:
                out.append(Issue("error", "unweighted", f"mesh {name!r} is skinned; battle models want each "
                                 f"part parented to its boneNN node"))
                continue
            j = ni
            while j in parent and not joint.match(re.sub(r"\.\d{3}$", "", nodes[j].get("name", ""))):
                j = parent[j]
            if not joint.match(re.sub(r"\.\d{3}$", "", nodes[j].get("name", ""))):
                out.append(Issue("error", "unweighted", f"mesh {name!r} is not under a boneNN/weaponNN node: "
                                 f"the import ignores it"))
    return out


# -- budgets ----------------------------------------------------------------------

FIELD_PARTY_MAX = 424      # most polygons of a party BCX on disc 1 (RED); nothing larger is tested


def budget_issues(mod: PreviewModel, orig: PreviewModel | None, loaded=None) -> list[Issue]:
    from .. import battlemodel as bm
    out: list[Issue] = []
    extra = loaded.extra if loaded is not None else {}
    polys = mod.stats.get("polygons", mod.polygons)
    before = orig.stats.get("polygons") if orig is not None else None
    delta = f" (original {before})" if before is not None else ""
    if mod.kind == "battle":
        if polys >= bm.HANGS:
            out.append(Issue("error", "budget", f"{polys} polygons{delta}: a solo Cloud with {bm.HANGS}+ hung "
                             f"the battle (docs/FORMATS.md)"))
        elif polys > bm.BIGGEST:
            out.append(Issue("warn", "budget", f"{polys} polygons{delta}: more than any model in the game "
                             f"({bm.BIGGEST}); 3,639 worked solo, check it with a full party"))
        else:
            out.append(Issue("info", "budget", f"{polys} polygons{delta}, game's largest {bm.BIGGEST}"))
    elif mod.kind == "field":
        lvl = "warn" if polys > FIELD_PARTY_MAX and (before is None or polys > before) else "info"
        out.append(Issue(lvl, "budget", f"{polys} polygons{delta}; the largest party model has "
                         f"{FIELD_PARTY_MAX}; the field's RAM limit is not known yet"))
        if extra.get("packets"):
            out.append(Issue("info", "budget", f"GPU packets {extra['packets']:+d} bytes per frame buffer "
                             f"(the build raises the runtime buffer of every map it appears on)"))
        if "sectors" in extra and extra["sectors"][1] > extra["sectors"][0]:
            out.append(Issue("info", "budget", f"{extra['file']}: {extra['packed'][1]} bytes packed, "
                             f"needs {extra['sectors'][1]} sectors (has {extra['sectors'][0]}); the build moves it"))
    elif mod.kind == "summon" and "bytes" in extra:
        room, size = extra["bytes"]
        lvl = "error" if size > room else "info"
        out.append(Issue(lvl, "budget", f"creature container {size} bytes, room {room} in the overlay"))
    return out


def write(rep: Report, out: Path, model: PreviewModel | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "skin.txt").write_text(rep.text(model) + "\n")
    (out / "skin.json").write_text(json.dumps(rep.json(), indent=1))

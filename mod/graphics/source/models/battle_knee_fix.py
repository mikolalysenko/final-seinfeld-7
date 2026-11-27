"""A knee that bends backwards in a battle model's authored clips, turned to the front (T222).

    uv run python mod/graphics/source/models/battle_knee_fix.py kramer       # YUFI in place

Mikola, 2026-11-11: "kramers knee is bent backwards in the animation". In the clips authored
for Kramer's taller rig (extras.fs7_animation_import of YUFI.glb: the stance and what plays
from it) the left thigh leans back and the shin comes forward again: the knee sits 11 cm
behind the line from hip to ankle. On Yuffie's short legs and boots that was a stance; on
long trousers it is a leg bent the wrong way.

For every key of a selected clip where a knee is behind that line (measured against the way
the foot points), the thigh and shin are turned half a turn about the hip-ankle line, and
half a turn about their own length so their fronts still face front. Hip, ankle and foot
stay exactly where they were; the knee lands on the other side of the line, as far in front
as it was behind. Only the rotation keys of the two leg bones and the foot change. In a clip
that starts or ends in the stance and moves in between, only the keys that are the stance
are turned; a knee behind the line anywhere else (a lunge, a flip) is left alone and listed. A model that already has `fs7_knee_fix` is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_pass as fp  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
BEHIND = -0.03            # metres: a knee this far behind the hip-ankle line counts as bent backwards

# name -> (model, legs): a leg is (thigh, shin, foot, toe) bone names
SPECS = {"kramer": ("YUFI", (("bone21", "bone22", "bone23", "bone25"), ("bone27", "bone28", "bone29", "bone31")))}


def q2m(q: np.ndarray) -> np.ndarray:
    """(n, 4) quaternions x, y, z, w -> (n, 3, 3)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def m2q(m: np.ndarray) -> np.ndarray:
    out = np.zeros((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1) * 2
            q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q = [s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q = [(r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = np.sqrt(1 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4, (r[1, 0] - r[0, 1]) / s]
        out[i] = q
    return out


def knee_fix(src: Path, out: Path, legs) -> dict:
    g = fp.Glb(src)
    d = g.doc
    if "fs7_knee_fix" in d.get("extras", {}):
        raise ValueError(f"{src.name} already has its knee fix: start from the model before it")
    selected = d.get("extras", {}).get("fs7_animation_import", {}).get("clips", [])
    nodes = d["nodes"]
    index = {n.get("name"): i for i, n in enumerate(nodes)}
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    report = {"recipe": "mod/graphics/source/models/battle_knee_fix.py", "source_sha256": g.sha, "clips": {}, "left_alone": {}}
    half_roll = np.diag([-1.0, -1.0, 1.0])                     # half a turn about a bone's own length (its z)
    stance: dict[str, tuple] = {}                              # thigh -> the stance's (thigh, shin) local rotations

    def offset(acc: int) -> int:
        a = d["accessors"][acc]
        bv = d["bufferViews"][a["bufferView"]]
        return bv.get("byteOffset", 0) + a.get("byteOffset", 0)

    for anim in d.get("animations", []):
        name = anim.get("name")
        if name not in selected:
            continue
        rot = {}                                               # node -> (accessor, (keys, 3, 3))
        for ch in anim["channels"]:
            if ch["target"]["path"] == "rotation":
                acc = anim["samplers"][ch["sampler"]]["output"]
                rot[ch["target"]["node"]] = (acc, q2m(g._acc(acc).astype(float)))
        keys = {len(m) for _, m in rot.values()}
        if len(keys) != 1:
            report["left_alone"][name] = "its bones are keyed at different times"
            continue
        n = keys.pop()

        def local(i):
            if i in rot:
                return rot[i][1]
            q = np.array([nodes[i].get("rotation", [0, 0, 0, 1])], float)
            return np.repeat(q2m(q), n, 0)

        def world(i):
            """World rotation (n, 3, 3) and position (n, 3) of a node; translations are not animated below the root."""
            chain = [i]
            while chain[-1] in parent:
                chain.append(parent[chain[-1]])
            r = np.repeat(np.eye(3)[None], n, 0)
            p = np.zeros((n, 3))
            for k in reversed(chain):
                t = np.array(nodes[k].get("translation", [0, 0, 0]), float)
                p = p + np.einsum("nij,j->ni", r, t)
                r = r @ local(k)
            return r, p

        for thigh, shin, foot, toe in legs:
            ti, si, fi, oi = index[thigh], index[shin], index[foot], index[toe]
            if not all(k in rot for k in (ti, si, fi)):
                continue
            rw_t, hip = world(ti)
            rw_s, knee = world(si)
            rw_f, ankle = world(fi)
            _, toe_p = world(oi)
            fwd = toe_p - ankle
            fwd[:, 1] = 0
            fwd /= np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
            bend = np.einsum("ni,ni->n", knee - (hip + ankle) / 2, fwd)
            bad = bend < BEHIND
            if not bad.any():
                continue
            if bad.all() and thigh not in stance:
                stance[thigh] = (local(ti)[0].copy(), local(si)[0].copy())     # the stance, as it was authored
            if not bad.all():
                # a clip that starts or ends in the stance and moves in between: only the keys that
                # are the stance (both leg bones within 12 degrees of it) are turned, so the clip
                # meets the corrected stance; a knee behind the line elsewhere (a lunge, a flip) stays
                if thigh not in stance:
                    report["left_alone"][f"{name} {thigh}"] = f"behind in {int(bad.sum())} of {n} keys, no stance to compare"
                    continue
                def near(m, ref):
                    c = (np.einsum("nij,ij->n", m, ref) - 1) / 2
                    return np.degrees(np.arccos(np.clip(c, -1, 1))) < 12
                same = bad & near(local(ti), stance[thigh][0]) & near(local(si), stance[thigh][1])
                rest = bad & ~same
                if rest.any():
                    report["left_alone"][f"{name} {thigh}"] = (f"{int(rest.sum())} of {n} keys behind the line outside the "
                                                               f"stance ({bend[rest].min():.3f} m at most)")
                if not same.any():
                    continue
                bad = same
            u = ankle - hip
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            turn = 2 * np.einsum("ni,nj->nij", u, u) - np.eye(3)        # half a turn about the hip-ankle line
            new_t = np.where(bad[:, None, None], turn @ rw_t @ half_roll, rw_t)
            new_s = np.where(bad[:, None, None], turn @ rw_s @ half_roll, rw_s)
            rw_parent, _ = world(parent[ti])
            loc_t = np.transpose(rw_parent, (0, 2, 1)) @ new_t
            loc_s = np.transpose(new_t, (0, 2, 1)) @ new_s
            loc_f = np.transpose(new_s, (0, 2, 1)) @ rw_f                # the foot stays where it pointed
            for node, m in ((ti, loc_t), (si, loc_s), (fi, loc_f)):
                acc = rot[node][0]
                q = m2q(m)
                old = g._acc(acc).astype(float)
                flip = np.einsum("ni,ni->n", q, old) < 0                  # the nearer of the two equal quaternions
                q[flip] *= -1
                o = offset(acc)
                g.bin[o:o + q.size * 4] = q.astype("<f4").tobytes()
                rot[node] = (acc, m)
            # check: where is the knee now
            rw_s2, knee2 = world(si)
            _, ankle2 = world(fi)
            bend2 = np.einsum("ni,ni->n", knee2 - (hip + ankle2) / 2, fwd)
            report["clips"].setdefault(name, {})[thigh] = {
                "keys": n, "keys_turned": int(bad.sum()),
                "knee_behind_m": [round(float(bend[bad].min()), 3), round(float(bend[bad].max()), 3)],
                "knee_now_m": [round(float(bend2[bad].min()), 3), round(float(bend2[bad].max()), 3)],
                "ankle_moved_m": round(float(np.abs(ankle2 - ankle).max()), 5)}
    d.setdefault("extras", {})["fs7_knee_fix"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", choices=sorted(SPECS))
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    model, legs = SPECS[a.name]
    installed = BATTLE / model / f"{model}.glb"
    print(json.dumps(knee_fix(a.source or installed, a.out or installed, legs), indent=1))


if __name__ == "__main__":
    main()

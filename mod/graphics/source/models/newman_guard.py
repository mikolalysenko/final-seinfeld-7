"""Newman's battle guard, lowered (T237).

    uv run python mod/graphics/source/models/newman_guard.py            # SEFIROS and ENEMY332 in place

Mikola, 2026-11-11: "make sure to fix newman's battle poses". Newman's battle models (SEFIROS,
the guest in the flashback; ENEMY332, the final duel) play Sephiroth's clips. Sephiroth's guard
holds the blade level beside his head with both hands at the height of his eyes; on a short
man in a greatcoat that is a sleeve across the face and a letter opener through the head, in
the stance and in every clip that starts or ends there.

For every key of every clip, both arms are turned down about the line through the two
shoulders, and the weapon (keyed in the model's space) is turned with them, so the hands stay
on the hilt as they were. How far depends on the key: the full angle where the upper arms are
in the guard (within NEAR degrees of the stance's first key), none where they are FAR from it
(a swing, a cast, a fall), in between in between. The skeleton, the other bones and the timing
are untouched. The clips it changed are named in `extras.fs7_animation_import`, or the build would
keep FF7's.

A model that already has `fs7_newman_guard` is refused.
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
import battle_knee_fix as kf  # noqa: E402  (q2m, m2q)
import face_pass as fp  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
# model -> (the upper arms: their joints are the shoulders; the hands). The duel's skeleton has six bones fewer.
MODELS = {"SEFIROS": (("bone40", "bone45"), ("bone42", "bone47")), "ENEMY332": (("bone34", "bone39"), ("bone36", "bone41"))}
WEAPON = "weapon00"
STANCE = "anim00"
LOWER = 65.0                                    # degrees the guard comes down
NEAR, FAR = 18.0, 55.0                          # degrees from the guard: the full turn within NEAR, none beyond FAR


def _axis_turn(axis: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotations about (n, 3) unit axes."""
    a = np.radians(degrees)
    c, s = np.cos(a)[:, None, None], np.sin(a)[:, None, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    k = np.zeros((len(axis), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -z, y, z, -x, -y, x
    outer = np.einsum("ni,nj->nij", axis, axis)
    return c * np.eye(3) + s * k + (1 - c) * outer


def lower(src: Path, out: Path, arm_bones: tuple[str, str], hand_bones: tuple[str, str]) -> dict:
    g = fp.Glb(src)
    d = g.doc
    if "fs7_newman_guard" in d.get("extras", {}):
        raise ValueError(f"{src.name} already has the lowered guard: start from the model before it")
    nodes = d["nodes"]
    index = {n.get("name"): i for i, n in enumerate(nodes)}
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    arms, hands, weapon = [index[b] for b in arm_bones], [index[b] for b in hand_bones], index[WEAPON]
    report = {"recipe": "mod/graphics/source/models/newman_guard.py", "source_sha256": g.sha, "lowered_degrees": LOWER, "clips": {}}

    def offset(acc: int) -> int:
        a = d["accessors"][acc]
        bv = d["bufferViews"][a["bufferView"]]
        return bv.get("byteOffset", 0) + a.get("byteOffset", 0)

    def read(anim):
        rot, pos = {}, {}
        for ch in anim["channels"]:
            acc = anim["samplers"][ch["sampler"]]["output"]
            if ch["target"]["path"] == "rotation":
                rot[ch["target"]["node"]] = (acc, kf.q2m(g._acc(acc).astype(float)))
            elif ch["target"]["path"] == "translation":
                pos[ch["target"]["node"]] = (acc, g._acc(acc).astype(float))
        return rot, pos

    stance_rot, _ = read(next(a for a in d["animations"] if a.get("name") == STANCE))
    guard = {i: stance_rot[i][1][0] for i in arms}
    sign = None
    _rest_turn: list = [np.eye(3), np.zeros(3)]
    for anim in d["animations"]:
        rot, pos = read(anim)
        counts = {len(m) for _, m in rot.values()} | {len(p) for _, p in pos.values()}
        if len(counts) != 1 or not all(i in rot for i in arms) or weapon not in rot or weapon not in pos:
            report["clips"][anim.get("name")] = "left alone: its channels are keyed differently"
            continue
        n = counts.pop()

        def local(i):
            if i in rot:
                return rot[i][1]
            return np.repeat(kf.q2m(np.array([nodes[i].get("rotation", [0, 0, 0, 1])], float)), n, 0)

        def world(i):
            chain = [i]
            while chain[-1] in parent:
                chain.append(parent[chain[-1]])
            r, p = np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 3))
            for k in reversed(chain):
                t = pos[k][1] if k in pos else np.repeat(np.array([nodes[k].get("translation", [0, 0, 0])], float), n, 0)
                p = p + np.einsum("nij,nj->ni", r, t)
                r = r @ local(k)
            return r, p

        # how much of the turn each key takes: by how far the upper arms are from the guard
        far = np.zeros(n)
        for i in arms:
            c = (np.einsum("nij,ij->n", rot[i][1], guard[i]) - 1) / 2
            far = np.maximum(far, np.degrees(np.arccos(np.clip(c, -1, 1))))
        t = np.clip((FAR - far) / (FAR - NEAR), 0, 1)
        w = t * t * (3 - 2 * t)
        (rw1, s1), (rw2, s2) = world(arms[0]), world(arms[1])
        axis = s2 - s1
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        hand_before = (world(hands[0])[1] + world(hands[1])[1]) / 2
        if sign is None:                                        # which way is down: try it on the stance's first key
            up = _axis_turn(axis[:1], np.array([10.0]))[0] @ (hand_before[0] - s1[0])
            sign = -1.0 if up[1] > (hand_before[0] - s1[0])[1] else 1.0
        turn = _axis_turn(axis, sign * LOWER * w)
        if anim.get("name") == STANCE:
            _rest_turn[:] = [turn[0], s1[0]]
        for i, rw in ((arms[0], rw1), (arms[1], rw2)):
            rp, _ = world(parent[i])
            new = np.transpose(rp, (0, 2, 1)) @ (turn @ rw)
            q = kf.m2q(new)
            old = g._acc(rot[i][0]).astype(float)
            q[np.einsum("ni,ni->n", q, old) < 0] *= -1
            o = offset(rot[i][0])
            g.bin[o:o + q.size * 4] = q.astype("<f4").tobytes()
            rot[i] = (rot[i][0], new)
        wr, wp = rot[weapon][1], pos[weapon][1]                 # the weapon is keyed in the model's space
        q = kf.m2q(turn @ wr)
        old = g._acc(rot[weapon][0]).astype(float)
        q[np.einsum("ni,ni->n", q, old) < 0] *= -1
        o = offset(rot[weapon][0])
        g.bin[o:o + q.size * 4] = q.astype("<f4").tobytes()
        p = s1 + np.einsum("nij,nj->ni", turn, wp - s1)
        o = offset(pos[weapon][0])
        g.bin[o:o + p.size * 4] = p.astype("<f4").tobytes()
        hand_after = (world(hands[0])[1] + world(hands[1])[1]) / 2
        report["clips"][anim.get("name")] = {"keys": n, "keys_in_guard": int((w > .99).sum()), "keys_turned": int((w > .01).sum()),
                                             "hands_lowered_m": round(float((hand_before - hand_after)[:, 1].max()), 3)}
    # the weapon nodes' rest placement is the guard too (all sixteen slots; only the first is keyed): the same turn
    stance = next(a for a in d["animations"] if a.get("name") == STANCE)
    rot, pos = read(stance)
    n = len(rot[arms[0]][1])
    rest_turn = _rest_turn[0]
    rest_at = _rest_turn[1]
    for node in nodes:
        if node.get("name", "").startswith("weapon") and "mesh" not in node and "translation" in node:
            t = np.array(node["translation"], float)
            r = kf.q2m(np.array([node.get("rotation", [0, 0, 0, 1])], float))[0]
            node["translation"] = [float(v) for v in rest_at + rest_turn @ (t - rest_at)]
            node["rotation"] = [float(v) for v in kf.m2q((rest_turn @ r)[None])[0]]
    # the build keeps FF7's clips unless a clip is named here (fieldmodel/animation_import.py): the ones this turned
    changed = [name for name, r in report["clips"].items() if isinstance(r, dict) and r["keys_turned"]]
    spec = d.setdefault("extras", {}).setdefault("fs7_animation_import", {"version": 1, "clips": []})
    spec["clips"] = sorted(set(spec["clips"]) | set(changed))
    report["clips_selected_for_import"] = changed
    d.setdefault("extras", {})["fs7_newman_guard"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    for m in a.models:
        src = BATTLE / m / f"{m}.glb"
        print(m, json.dumps(lower(src, (a.out / f"{m}.glb") if a.out else src, *MODELS[m])))


if __name__ == "__main__":
    main()

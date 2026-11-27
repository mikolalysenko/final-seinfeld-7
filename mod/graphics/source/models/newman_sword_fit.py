"""Fit the guest and duel sword animations to Newman's greatcoat.

Run once on the T399 models. All distances are in the GLB's model units.
The chest's local X runs shoulder-to-shoulder, -Y is forward, +Z is up.
"""

import numpy as np

import battle_knee_fix as quat
import face_pass as fp
from cameo_kit import frame_of, unit
from newman_guard import BATTLE, MODELS


def swing(a, b):
    """Shortest rotation between two limb directions, preserving axial twist."""
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    sine, cosine = np.linalg.norm(axis), float(a @ b)
    if sine < 1e-9:
        if cosine >= 0:
            return np.eye(3)
        axis = unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))
        return 2 * np.outer(axis, axis) - np.eye(3)
    x, y, z = axis / sine
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def outside_coat(p, side):
    """Clear the belly with the entire fist. Leave an arm above or below the coat alone."""
    height = ease((p[2] + 0.65) / 0.16) * ease((0.41 - p[2]) / 0.12)
    radii = np.array([0.415, 0.385])
    xy = p[:2] / radii
    r = np.linalg.norm(xy)
    if r >= 1 or not height:
        return p
    normal = unit(xy) if r > 0.025 else np.array([side, 0])
    return p + np.r_[height * (1 - r) * normal * radii, 0.0]


def arm_rotations(joints, rotations, wrist, pole):
    """Reach a wrist with two rigid links, bending the elbow in its animation plane."""
    s, e, h = joints
    a, b = np.linalg.norm(e - s), np.linalg.norm(h - e)
    axis = unit(wrist - s)
    distance = np.clip(np.linalg.norm(wrist - s), abs(a - b) + 0.001, a + b - 0.001)
    along = (a * a - b * b + distance * distance) / (2 * distance)
    bend = frame_of(axis, pole)[:, 1]
    elbow = s + axis * along + bend * np.sqrt(max(0, a * a - along * along))
    wrist = s + distance * axis
    return (
        swing(e - s, elbow - s) @ rotations[0],
        swing(h - e, wrist - elbow) @ rotations[1],
        wrist,
    )


def fit(path):
    g = fp.Glb(path)
    d = g.doc
    if d["extras"].get("fs7_newman_sword_fit"):
        raise ValueError("Already fitted. Start from the model before the sword fit.")
    name = path.stem
    nodes = d["nodes"]
    ids = {n["name"]: i for i, n in enumerate(nodes)}
    parents = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}
    arms, hands = MODELS[name]
    chains = [(ids[a], parents[ids[h]], ids[h]) for a, h in zip(arms, hands)]
    chest, weapon = ids["bone01"], ids["weapon00"]
    centers = []
    for h in hands:
        xyz = g.soup(h + "_mesh").pos.reshape(-1, 3)
        centers.append((xyz.min(0) + xyz.max(0)) / 2)

    def write(acc, data):
        a = d["accessors"][acc]
        view = d["bufferViews"][a["bufferView"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.asarray(data, dtype="<f4").tobytes()
        g.bin[start : start + len(raw)] = raw
        if "min" in a:
            a.update(min=data.min(0).tolist(), max=data.max(0).tolist())

    guard = None
    edited = []
    for anim in sorted(d["animations"], key=lambda a: a["name"]):
        tracks = {
            (c["target"]["node"], c["target"]["path"]): anim["samplers"][c["sampler"]][
                "output"
            ]
            for c in anim["channels"]
        }
        rots = {
            i: quat.q2m(g._acc(acc))
            for (i, k), acc in tracks.items()
            if k == "rotation"
        }
        trans = {i: g._acc(acc) for (i, k), acc in tracks.items() if k == "translation"}
        if weapon not in rots or weapon not in trans:
            continue
        n = len(rots[weapon])
        local = {
            i: rots.get(
                i,
                np.tile(
                    quat.q2m(np.array([node.get("rotation", [0, 0, 0, 1])])), (n, 1, 1)
                ),
            )
            for i, node in enumerate(nodes)
        }
        world = {}

        def locate(i):
            if i not in world:
                r = local[i]
                p = trans.get(
                    i, np.tile(nodes[i].get("translation", [0, 0, 0]), (n, 1))
                )
                if i in parents:
                    pr, pp = locate(parents[i])
                    r, p = pr @ r, pp + (pr @ p[..., None])[..., 0]
                world[i] = r, p
            return world[i]

        for i in [chest, weapon, *(j for chain in chains for j in chain)]:
            locate(i)
        if guard is None:
            guard = [rots[upper][0].copy() for upper, _, _ in chains]
        angles = [
            np.arccos(np.clip(((rots[u] * ref).sum((1, 2)) - 1) / 2, -1, 1))
            for (u, _, _), ref in zip(chains, guard)
        ]
        weights = ease((60 - np.degrees(np.maximum(*angles))) / 42)
        targets = {j: [] for chain in chains for j in chain}
        blade_rot, blade_pos = [], []
        for f, weight in enumerate(weights):
            cr, cp = world[chest][0][f], world[chest][1][f]
            wr, wp = world[weapon][0][f], world[weapon][1][f]
            palms = [
                world[h][1][f] + world[h][0][f] @ c
                for (_, _, h), c in zip(chains, centers)
            ]
            # Keep the game's release/toss keys. During a held stroke the front hand drives the blade.
            held = ease((0.25 - np.linalg.norm(palms[1] - wp)) / 0.13)
            old_axis = wr[:, 2]
            direction = unit(
                (1 - weight) * old_axis + weight * (cr @ unit([-0.75, -0.45, 0.49]))
            )
            turn = swing(old_axis, direction)
            grip = (1 - weight) * palms[1] + weight * (
                cp + cr @ np.array([-0.035, -0.424, 0.025])
            )
            grip = cp + cr @ outside_coat(cr.T @ (grip - cp), -1)
            for j in (1, 0):  # main hand, then the support hand on the lower wrap
                u, e, h = chains[j]
                s, elbow, wrist = (world[i][1][f] for i in chains[j])
                ru, re, rh = (world[i][0][f] for i in chains[j])
                side = 1 if j == 0 else -1
                if j == 1:
                    dest = grip
                    hand_r = turn @ rh
                else:
                    together = held * ease(
                        (0.27 - np.linalg.norm(palms[0] - palms[1])) / 0.09
                    )
                    dest = (1 - together) * palms[0] + together * (
                        grip - 0.130 * direction
                    )
                    hand_r = turn @ rh
                dest = cp + cr @ outside_coat(cr.T @ (dest - cp), side)
                native_bend = (elbow - s) - unit(wrist - s) * (
                    (elbow - s) @ unit(wrist - s)
                )
                pole = (1 - weight) * unit(native_bend) + weight * (
                    cr @ unit([side, 0.16, -0.46])
                )
                arm, fore, wrist = arm_rotations(
                    (s, elbow, wrist), (ru, re), dest - hand_r @ centers[j], pole
                )
                targets[u].append(world[parents[u]][0][f].T @ arm)
                targets[e].append(arm.T @ fore)
                targets[h].append(fore.T @ hand_r)
                if j == 1:
                    grip = wrist + hand_r @ centers[j]
            blade_rot.append(turn @ wr)
            blade_pos.append((1 - held) * wp + held * (grip + 0.055 * direction))
        targets[weapon] = blade_rot
        for i, matrices in targets.items():
            acc = tracks[i, "rotation"]
            q = quat.m2q(np.asarray(matrices))
            q[(q * g._acc(acc)).sum(1) < 0] *= -1
            write(acc, q)
        write(tracks[weapon, "translation"], np.asarray(blade_pos))
        if anim["name"] == "anim00":
            for node in nodes:
                if (
                    node["name"].startswith("weapon")
                    and "mesh" not in node
                    and "translation" in node
                ):
                    node.update(
                        translation=blade_pos[0].tolist(),
                        rotation=quat.m2q(np.array(blade_rot[:1]))[0].tolist(),
                    )
        edited.append(anim["name"])
    spec = d["extras"]["fs7_animation_import"]
    spec["clips"] = sorted(set(spec["clips"]) | set(edited))
    d["extras"]["fs7_newman_sword_fit"] = {"clips": edited, "source_sha256": g.sha}
    g.save(path)


if __name__ == "__main__":
    for model in MODELS:
        fit(BATTLE / model / (model + ".glb"))

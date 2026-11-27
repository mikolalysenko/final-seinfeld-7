"""Scene-specific fitting for live models drawn over movie cameras."""

import numpy as np

from .. import lzss
from ..fieldmodel import rig
from ..fieldmodel.proportions import Body, Refit
from ..fieldmodel.psx import ModelFile


def biskdead_reaction(original: bytes, imported: bytes) -> bytes:
    """Keep young George's face in BISKDEAD's reaction close-up.

    The general model importer fits feet to the original floor. That lowers
    this shortened, kneeling actor out of the movie camera. Native playback
    establishes that the reaction cut starts at frame 21 of animation 19,
    before animation 20 takes over. Restore the original root height only
    there; the preceding cliff/hand blocking is a separate fitting problem.

    Replace existing translation values, without adding tracks or changing
    the model's already-checked RAM allocation. Refuse changed clip layouts
    or shared channels rather than moving another actor or body part.
    """
    old, new = ModelFile.from_file(original), ModelFile.from_file(imported)

    def require(ok, reason):
        if not ok:
            raise ValueError("BISKDEAD reaction: " + reason)

    require(
        old.kind == new.kind == "bsx" and len(old.models) == len(new.models) == 14,
        "MTCRL_3 model layout changed",
    )
    om, nm = old.models[3], new.models[3]
    require(
        om.model_id == nm.model_id == 2 and len(om.bones) == len(nm.bones) == 22,
        "young George actor changed",
    )
    if om.bones == nm.bones:
        return imported
    require(
        all(
            a[1:] == b[1:]
            and (a[0] == b[0] == 0 or a[0] and 0.65 <= b[0] / a[0] <= 0.70)
            for a, b in zip(om.bones, nm.bones)
        ),
        "shortened skeleton changed; refit the close camera",
    )
    require(len(om.animations) == len(nm.animations) == 21, "animation slots changed")
    changed = False
    for slot, first, count in ((19, 21, 30), (20, 0, 1)):
        oi, ni = om.animations[slot], nm.animations[slot]
        oa, na = old.animations[oi], new.animations[ni]
        require(oa.frames == na.frames == count, "reaction clip duration changed")
        require(
            sum(m.animations.count(ni) for m in new.models) == 1,
            "reaction animation is shared",
        )
        require(
            all(
                [p[0] for p in oa.pose(f)] == [p[0] for p in na.pose(f)]
                for f in range(count)
            ),
            "reaction poses changed; refit the close camera",
        )
        heights = [na.pose(f)[0][1][1] for f in range(count)]
        target = heights[:first] + [oa.pose(f)[0][1][1] for f in range(first, count)]
        if target == heights:
            continue
        flag, index = na.channels[0][0], na.channels[0][5]
        tracked = bool(flag & 0x20)
        uses = [
            (bone, axis)
            for bone, ch in enumerate(na.channels)
            for axis in range(3)
            if bool(ch[0] & (0x10 << axis)) == tracked and ch[4 + axis] == index
        ]
        require(
            uses == [(0, 1)] and index != 0xFF,
            "root height channel is shared or absent",
        )
        if tracked:
            na.translations[index] = target
        else:
            require(len(set(target)) == 1, "reaction height needs a new track")
            na.statics[index] = target[0]
        changed = True
    if not changed:
        return imported
    raw = new.build()
    require(len(raw) == len(lzss.decompress(imported)), "model allocation changed")
    return lzss.compress(raw)


def _hand_curve(body, animation, bone, lower):
    """Centre of the visible hand, in the movie actors' common model space."""
    vertices = body.verts[body.bone == bone]
    matrices = body.globals_(animation)[:, bone]
    heights = vertices @ matrices[0, 1, :3]
    # The two hand sculpts have different lengths. Track the distal pad,
    # including its motion as the wrist turns, rather than its bounding box.
    rank = np.argsort(heights)
    count = max(2, round(len(rank) * 0.19))
    local = vertices[rank[-count:] if lower else rank[:count]].mean(axis=0)
    return matrices[:, :3, :3] @ local + matrices[:, :3, 3], local


def _aim_chain(bones, pose, joints, hand, centre, target):
    """Fit the shoulder and elbow with damped least squares, keeping the wrist's rotation."""

    # Only the waving limb is variable. Compute forward kinematics for these
    # three joints in their already animated parent's frame.
    parent = rig.globals_(bones, pose)[bones[joints[0]][1]]
    wanted = parent[:3, :3].T @ (target - parent[:3, 3])
    source = np.array([pose[j][0] for j in joints], float).ravel()
    off = np.zeros_like(source)

    def point(angles):
        arm = np.eye(4)
        for j, rot in zip(joints, angles.reshape(-1, 3)):
            arm = arm @ rig.local(bones[j][0], rot, pose[j][1])
        arm = arm @ rig.local(bones[hand][0], *pose[hand])
        return arm[:3, :3] @ centre + arm[:3, 3]

    for _ in range(16):
        p = point(source + off)
        delta = wanted - p
        jac = (
            np.column_stack(
                [point(source + off + ax * 0.2) - p for ax in np.eye(len(off))]
            )
            / 0.2
        )
        # Prefer a small correction around the original pose. Do not let a
        # near-straight elbow reverse its bend to hit a distant target.
        step = np.linalg.solve(
            jac.T @ jac + 1.1 * np.eye(len(off)), jac.T @ delta - 0.19 * off
        )
        off = np.clip(off + np.clip(step, -5.0, 5.0), -39.0, 39.0)
        if np.linalg.norm(step) < 0.05:
            break
    return np.asarray(np.rint(source + off), int).reshape(-1, 3) % 256


def _set_arm_curves(anim, joints, poses):
    """Install only these angular channels. Reuse an existing byte track where possible."""

    for col, bone in enumerate(joints):
        ch = list(anim.channels[bone])
        for axis in range(3):
            values = np.asarray(poses[:, col, axis], np.uint8)
            if np.all(values == values[0]):
                ch[0] &= ~(1 << axis)
                ch[1 + axis] = int(values[0])
                continue
            track = values.tobytes()
            if track not in anim.rotations:
                if len(anim.rotations) >= 255:
                    raise ValueError("BISKDEAD grip exceeded the angular channel table")
                anim.rotations.append(track)
            ch[0] |= 1 << axis
            ch[1 + axis] = anim.rotations.index(track)
        anim.channels[bone] = tuple(ch)


def _compact_curves(anim):
    """Drop orphaned angular and root tracks left by replacing the arm channels."""
    for table, first, flag in [(anim.rotations, 1, 1), (anim.translations, 4, 16)]:
        used = sorted(
            {
                ch[first + ax]
                for ch in anim.channels
                for ax in range(3)
                if ch[0] & (flag << ax)
            }
        )
        remap = {old: new for new, old in enumerate(used)}
        table[:] = [table[i] for i in used]
        for bone, original in enumerate(anim.channels):
            ch = list(original)
            for ax in range(3):
                if ch[0] & (flag << ax):
                    ch[first + ax] = remap[ch[first + ax]]
            anim.channels[bone] = tuple(ch)


def biskdead_grip(original: bytes, imported: bytes) -> bytes:
    """Refit the cliff reach and release for George's shorter arms and Lloyd's replacement hand."""

    stock, scene = ModelFile.from_file(original), ModelFile.from_file(imported)
    if scene.models[3].bones == stock.models[3].bones:
        return imported

    # This fitting uses both replacement hand surfaces. A build replacing
    # just George (including the reaction-only geometry fixture) keeps its own posing.
    def hand_meshes(file, model, bone):
        return [
            (file.meshes[p.mesh].vertices, file.meshes[p.mesh].polys)
            for p in file.models[model].parts
            if p.bone == bone
        ]

    if hand_meshes(scene, 4, 8) == hand_meshes(stock, 4, 8):
        return imported

    # The jacket ends halfway down the shortened forearm. Continue its
    # existing four hem vertices to the wrist joint, tapering around the fist.
    george = scene.models[3]
    (sleeve_part,) = (p for p in george.parts if p.bone == 12)
    if (
        sum(p.mesh == sleeve_part.mesh for model in scene.models for p in model.parts)
        != 1
    ):
        raise ValueError("BISKDEAD forearm mesh is shared")
    sleeve = scene.meshes[sleeve_part.mesh]
    hem = min(sleeve.vertices[i][2] for poly in sleeve.polys for i in poly.v)
    wrist = george.bones[13][0] - 5
    changed = hem > wrist
    if changed:
        sleeve.vertices = [
            (round(x * 0.61), round(y * 0.61), wrist, pad)
            if z == hem
            else (x, y, z, pad)
            for x, y, z, pad in sleeve.vertices
        ]

    # The two field models share their mark and facing. Lloyd's field offset
    # and the shot at frame 40 are authored by MTCRL_3. Keep that movement in
    # the field by fitting to the original per-clip curves before the offset.
    # Let Lloyd reach partway toward George. Shorter replacement fingers meet
    # closer together than Barret's and Dyne's broad original palms.
    aim = {3: np.array([-10.0, 8.0, 53.0]), 4: np.array([6.0, -10.0, 49.0])}
    for index, hand, joints, clips in [
        (3, 13, (10, 11, 12), [(16, 35), (17, 30), (18, 30), (19, 30)]),
        (4, 8, (6, 7), [(12, 35), (13, 30), (14, 30), (15, 10)]),
    ]:
        old, new = stock.models[index], scene.models[index]
        if old.model_id != new.model_id or any(
            new.bones[j + 1][1] != j for j in joints
        ):
            raise ValueError("BISKDEAD gripping arm layout changed")
        base, actor = Body.of(stock, old), Body.of(scene, new)
        floor_fit = Refit(base, actor)
        for slot, length in clips:
            shared_index = new.animations[slot]
            src, dst = (
                stock.animations[old.animations[slot]],
                scene.animations[shared_index],
            )
            if dst.frames != src.frames or src.frames != length:
                raise ValueError("BISKDEAD gripping clip duration changed")
            if sum(m.animations.count(shared_index) for m in scene.models) != 1:
                raise ValueError("BISKDEAD gripping clip is shared")
            path, _ = _hand_curve(base, src, hand, index == 3)
            _, centre = _hand_curve(actor, src, hand, index == 3)
            standing = floor_fit.apply(src) or src
            rotations = []
            roots = []
            for f in range(length):
                # Always solve from the original rotations. Re-applying the fit
                # is deterministic and preserves the independent root-height fix.
                source = standing.pose(f)
                m = rig.globals_(new.bones, source)[hand]
                original_point = m[:3, :3] @ centre + m[:3, 3]
                weight = 1.0
                if slot == (16 if index == 3 else 12):
                    weight = float(np.clip((f - 17) / 13, 0, 1))
                if index == 3 and slot == 19:
                    weight = float(f < 21)
                if index == 4 and slot == 15:
                    weight = float(np.clip((9 - f) / 9, 0, 1))
                # Raise George’s near shoulder to the edge. Lloyd pulls up
                # slightly to meet the shorter reach until his scripted fall.
                r, tr = source[0]
                lift = 102 if index == 3 else 26
                height = round(tr[1] - lift * weight)
                if index == 3 and slot == 19 and f >= 21:
                    height = src.pose(f)[0][1][1]
                source[0] = (r, (tr[0], height, tr[2]))
                roots.append(height)
                # Use the original angular pose exactly outside the reach.
                if not weight:
                    rotations.append([source[j][0] for j in joints])
                    continue
                target = original_point + weight * (
                    path[f] + aim[index] - original_point
                )
                if index == 4:
                    target[1] -= 26 * weight
                rotations.append(
                    _aim_chain(new.bones, source, joints, hand, centre, target)
                )
            prior = [dst.pose(f) for f in range(length)]
            channel = list(dst.channels[0])
            track = list(map(int, roots))
            if len(set(track)) == 1:
                if track[0] not in dst.statics:
                    dst.statics.append(track[0])
                channel[0] &= ~0x20
                channel[5] = dst.statics.index(track[0])
            else:
                if track not in dst.translations:
                    dst.translations.append(track)
                channel[0] |= 0x20
                channel[5] = dst.translations.index(track)
            dst.channels[0] = tuple(channel)
            _set_arm_curves(dst, joints, np.array(rotations))
            _compact_curves(dst)
            changed |= any(dst.pose(f) != prior[f] for f in range(length))
    return lzss.compress(scene.build()) if changed else imported


def cliff_budget(disc, files, pending_field):
    """Check the post-fit MTCRL_3 model heap with the build's own party models."""
    from ..field import FieldDat
    from ..fieldmodel import budget
    from ..fieldmodel.psx import PARTY_FILES

    def raw(path):
        return files[path] if path in files else lzss.decompress(disc.read(path))

    field = pending_field or FieldDat.parse(raw("FIELD/MTCRL_3.DAT"))
    entries = budget.entries(field.sections[6])
    party = {e.character for e in entries if e.party}
    bcx = {i: budget.Bcx.of(raw(f"FIELD/{PARTY_FILES[i]}.BCX")) for i in party}
    return budget.live_end("MTCRL_3", files["FIELD/MTCRL_3.BSX"], entries, bcx)

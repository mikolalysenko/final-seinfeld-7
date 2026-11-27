"""Keep the palms facing the ladder and the soles level as the torso moves."""
import math
from mathutils import Quaternion


def align_contacts(actor, frames):
    keys = []
    for frame in frames:
        root, solved, move, _ = actor.state(frame)
        solved = dict(solved)
        basis, shift = actor.pose_keys.at(frame)
        basis = dict(basis)
        to_arm = (root @ actor.fit).to_quaternion().conjugated()
        for side, sign in (("L", 1), ("R", -1)):
            hand = Quaternion((0, 1, 0), math.radians(-90 * sign))
            fingers = hand @ Quaternion((0, 0, 1), math.radians(-120 * sign))
            for name, turn in (("hand." + side, hand), ("fingers." + side, fingers)):
                posed = actor.skel.fk(solved, move)
                parent = actor.skel.parent[name]
                local = (posed[parent] @ actor.skel.rel[name]).to_quaternion()
                wanted = to_arm @ turn @ actor.skel.rest[name].to_quaternion()
                solved[name] = basis[name] = local.conjugated() @ wanted
        for side in ("L", "R"):
            name = "foot." + side
            posed = actor.skel.fk(solved, move)
            parent = actor.skel.parent[name]
            local = (posed[parent] @ actor.skel.rel[name]).to_quaternion()
            wanted = to_arm @ actor.skel.rest[name].to_quaternion()
            solved[name] = basis[name] = local.conjugated() @ wanted
        keys.append((frame, (basis, shift)))
    # Evaluate the original torso animation first, then install the hand and foot keys.
    for frame, pose in keys:
        actor.pose_keys.key(frame, pose)
    actor._cache.clear()

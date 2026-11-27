"""Keep the letter grip steady through its hold and initial withdrawal.

The local hand/finger keys compensate for the arm's solved orientation. The
actor stance, target offsets and curl are fitted to the current Jerry mesh.
"""

import math
from mathutils import Quaternion


def align(actor, frames):
    keys = []
    for f in frames:
        root, solved, move, _ = actor.state(f)
        solved = dict(solved)
        basis, shift = actor.pose_keys.at(f)
        basis = dict(basis)
        to_arm = (root @ actor.fit).to_quaternion().conjugated()
        hand = Quaternion((0, 0, 1), math.radians(188))
        fingers = hand @ Quaternion((0, 0, 1), math.radians(35))
        for name, turn in [("hand.L", hand), ("fingers.L", fingers)]:
            posed = actor.skel.fk(solved, move)
            par = actor.skel.parent[name]
            local = (posed[par] @ actor.skel.rel[name]).to_quaternion()
            wanted = to_arm @ turn @ actor.skel.rest[name].to_quaternion()
            solved[name] = basis[name] = local.conjugated() @ wanted
        keys.append((f, (basis, shift)))
    for f, pose in keys:
        actor.pose_keys.key(f, pose)
    actor._cache.clear()


def arm_only(actor):
    """The insert camera sees the working arm through its shirt sleeve."""
    import bmesh

    for ob in actor.meshes:
        if ob in actor.heads.values():
            ob.visible_camera = False
            continue
        groups = {
            group.index
            for group in ob.vertex_groups
            if group.name
            in {"shoulder.L", "upper_arm.L", "forearm.L", "hand.L", "fingers.L"}
        }
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        deform = bm.verts.layers.deform.verify()
        outside = [
            v for v in bm.verts if sum(v[deform].get(i, 0) for i in groups) < 0.5
        ]
        bmesh.ops.delete(bm, geom=outside, context="VERTS")
        bm.to_mesh(ob.data)
        bm.free()
    actor.override("body", "Camera insert of Jerry's left arm and sleeve")


def withdrawal(c, actor, mail, release):
    """Open the fingers while the wrist remains inside the moving crystal."""
    from mathutils import Vector
    from gang import at_keys

    x, y, start_depth = c.camera.project(release, actor.where(release, "hand.L"))
    # Monotonically withdraw right & slightly down relative to the release wrist (x, y),
    # never lunging back left toward the card or hovering clipped against it.
    marks = [
        (release, (x, y)),
        (release + 5, (x + 16, y + 5)),
        (release + 12, (x + 48, y + 14)),
        (release + 20, (x + 100, y + 24)),
        (release + 30, (x + 175, y + 36)),
        (release + 42, (x + 265, y + 46)),
        (86, (x + 360, y + 54)),
    ]
    for f in range(release + 1, 87):
        xx, yy = at_keys(marks, f)
        cam, zoom = c.camera.matrix(f)
        # Keep depth smoothly receding as the fingers open and draw cleanly off screen right
        fraction = min(1.0, (f - release) / 10.0)
        depth = start_depth + 0.05 * fraction

        def point(xp, yp):
            return cam @ Vector(
                ((xp - 160) * depth / zoom, (112 - yp) * depth / zoom, -depth)
            )

        hand = point(xx, yy)
        shoulder = hand + cam.to_3x3() @ Vector((0.45, -0.015, -0.09))
        actor.place(f, pos=(0, 0, 0), yaw=180, ease="linear")
        actor.place(f, pos=shoulder - actor.where(f, "upper_arm.L"), ease="linear")
        actor.reach("hand.L", f, hand, hint=(0.25, 0.9, -0.35), ease="linear")
        actor.aim("hand.L", f, point(xx - 86, yy - 13), ease="linear")
        # Relax finger curl smoothly as Jerry releases the Black Mail
        uncurl = min(1.0, max(0.0, (f - release) / 10.0))
        actor.pose(f, "stand", **{"fingers.L": [("y", 28 * (1.0 - uncurl))]}, ease="linear")
    c.track("Jerry wrist on withdrawal", lambda f: actor.where(f, "hand.L"))

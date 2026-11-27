"""George catches Elaine's sleeves and keeps hold as they turn away from the fire."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def world_vertices(obj, indices):
    obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    coordinates = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", coordinates)
    matrix = np.array(obj.matrix_world)
    return coordinates.reshape(-1, 3)[indices] @ matrix[:3, :3].T + matrix[:3, 3]


def fit(c, george, elaine):
    frames = range(c.first, c.last + 1)
    # Both actors start low behind the catwalk. The turn carries the huddle
    # towards screen left; keep Elaine's face inside the original steel bay.
    places = [(actor, {f: actor.place_keys.at(f) for f in frames}) for actor in (elaine, george)]
    for actor, positions in places:
        for f, (x, y, z, *angles) in positions.items():
            shift = np.interp(f, [65, 76, 81, 96, 104, 119], [.33, .33, .09, .09, .26, .26])
            if actor is george:
                x -= np.interp(f, [65, 69, 73, 76], [.52, .49, .29, 0])
                y += np.interp(f, [74,76,78], [0,.055,0])
            actor.place(f, pos=(x + shift, y, z), yaw=angles[0], ease="linear")
    for f in (65, 70, 76):
        elaine.pose(f, "sit_prop", spine=[("x", -38)], chest=[("x", -14)],
                    neck=[("x", 14)], head=[("x", 22 if f == 70 else 13)])
    # He reaches from above her shoulder before he ducks behind her.
    for f in (76,77,78):
        george.pose(f, "hide", spine=[("x", 1)], chest=[("x", 1)],
                    neck=[("x", -18)], head=[("x", -8), ("z", 11)])
    # She turns on him and he flinches back before hunching over her.
    # The neck follows her gaze from outside her curls throughout the turn.
    for f, tilt, turn in ((89, -4, 8), (91, -9, 14), (92, -10, 16), (96, -7, 17)):
        george.pose(f, "hide", spine=[("x", -4)], chest=[("x", 0)],
                    neck=[("x", -14)], head=[("x", tilt), ("z", turn)])
    for f in (91, 96):
        elaine.pose(f, "glare", spine=[("x", 7), ("z", -12)],
                    chest=[("x", 3), ("z", -16)], neck=[("z", -28)],
                    head=[("z", -41), ("x", -7)])
    for f in (104, 108, 112, 116, 119):
        george.pose(f, "huddle", spine=[("x", 25 + (f//4)%2*2)],
                    chest=[("x", 14), ("y", -13)], neck=[("x", -3), ("y", -8)],
                    head=[("x", 15), ("z", 16)])
    elaine.bake(frames)
    coat = next(o for o in elaine.meshes if o.name == "elaine body")
    hair = elaine.heads["neutral"]
    curls = np.arange(0, len(hair.data.vertices), 35)
    sleeves = {}
    for side in ("L", "R"):
        group = coat.vertex_groups["upper_arm." + side].index
        sleeves[side] = [v.index for v in coat.data.vertices
                         if any(g.group == group and g.weight > .75 for g in v.groups)][::5]

    # Choose contact on each actual sleeve towards the approaching hand. Both
    # people face along the catwalk, so left reaches left around the hair.
    george.reaches.clear()
    george.aims.clear()
    george._cache.clear()
    previous = {}
    for f in frames:
        c.scene.frame_set(f)
        cloud = world_vertices(hair, curls)
        clearance = KDTree(len(cloud))
        for i, point in enumerate(cloud):
            clearance.insert(point, i)
        clearance.balance()
        wrists, directions = {}, {}
        for side, opposite in (("L", "R"), ("R", "L")):
            arm = "upper_arm." + side
            shoulder = elaine.where(f, arm)
            down = (elaine.where(f, "forearm." + side) - shoulder).normalized()
            outward = (shoulder - elaine.where(f, "upper_arm." + opposite)).normalized()
            toward = (george.where(f, arm) - shoulder).normalized()
            cower = np.interp(f, [78,82,87,91], [0,1,1,0]) if side == "L" else 0
            ring = shoulder + down * (.10 + .115*cower)
            surface = world_vertices(coat, sleeves[side])
            preferred = ring + outward * (.11+.035*cower) + toward * .045
            # Hair falls across the cap of her coat when she ducks. Follow
            # the nearest exposed upper sleeve, farther down the arm during
            # the huddle, so the palm can land without going through curls.
            distance = np.linalg.norm(surface - preferred, axis=1)
            if side in previous:
                distance += .22*np.linalg.norm(surface - surface[previous[side]], axis=1)
            choices = np.argsort(distance)[:560]
            scores = []
            for i in choices:
                center = surface[i]
                # Allow room for the wrist above and fingers below the palm.
                clear = min(clearance.find(center + np.array(down)*offset)[2]
                            for offset in (-.050, 0, .045))
                scores.append(distance[i] + 9*max(0, .085 + .036*cower - clear))
            previous[side] = choices[np.argmin(scores)]
            point = Vector(surface[previous[side]])
            normal = (point - ring).normalized()
            tangent = (down - normal * down.dot(normal)).normalized()
            wrists[side] = point - tangent * .050 + normal * (.020 + .008*cower)
            directions[side] = tangent
        # When Elaine ducks her forward shoulder drops away. George steps
        # with her, keeping some bend in both elbows through the reaction.
        if f >= 77:
            u = sum((wrists[s] - george.where(f, "upper_arm." + s) for s in wrists), Vector()) / 2
            u.z = 0
            u.normalize()
            advance = 0.
            for side in wrists:
                delta = wrists[side] - george.where(f, "upper_arm." + side)
                along = delta.dot(u)
                radius = .61
                advance = max(advance, along - max(.01, radius**2 - (delta.length_squared - along**2))**.5)
            pos = george.place_keys.at(f)
            # He lets go with the far hand when she catches him hiding.
            # Rock back into the clear while she looks over her near shoulder.
            flinch = np.interp(f,[87,90,92,96,99,102],[0,.45,1,1,.42,0])
            retreat = Vector((-.14,-.17,0))*flinch
            retreat.y += np.interp(f,[76,77,78,80],[0,.075,.055,0])
            george.place(f, pos=Vector(pos[:3]) + u * min(.40, advance) + retreat, ease="linear")
        for side in wrists:
            hand = "hand." + side
            elbow = (1 if side == "L" else -1, .18, -.55)
            target = wrists[side]
            if f < 77:
                # Approach below and outside the curls before lifting the palm.
                ready = george.where(f, "upper_arm." + side, local=(elbow[0]*.08, -.15, -.25))
                t = np.interp(f, [71, 77], [0, 1])
                target = ready.lerp(target, t*t*(3 - 2*t))
                if side == "R":
                    across = (elaine.where(f,"upper_arm.R") - elaine.where(f,"upper_arm.L")).normalized()
                    target += (across*.22 - Vector((0,0,.14))) * np.sin(np.pi*t)
            if side == "L" and 87 < f < 102:
                release = np.interp(f,[87,92,96,102],[0,1,1,0])
                guarded = george.where(f, "upper_arm.L", local=(.065,-.055,-.295))
                target = target.lerp(guarded, release)
            george.reach(hand, f, target, hint=elbow, ease="linear")
            george.aim(hand, f, target + directions[side] * .18, ease="linear")

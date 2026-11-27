"""Authored continuous bare hand, with four fingers and an opposed thumb."""

import bpy
import bmesh
from mathutils import Matrix, Vector


def make(c, name, color, forearm=0.42, scale=1):
    bm = bmesh.new()

    def ellipsoid(center, radii, rotation=None):
        verts = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=1)[
            "verts"
        ]
        basis = rotation.to_matrix().to_4x4() if rotation else Matrix.Identity(4)
        matrix = (
            Matrix.Translation(Vector(center)) @ basis @ Matrix.Diagonal((*radii, 1))
        )
        bmesh.ops.transform(bm, matrix=matrix, verts=verts)

    def segment(a, b, radius):
        a, b = Vector(a), Vector(b)
        direction = b - a
        ellipsoid(
            (a + b) / 2,
            (radius, radius, direction.length / 2 + radius),
            direction.to_track_quat("Z", "Y"),
        )

    ellipsoid((0, 0.065, 0), (0.047, 0.073, 0.023))
    ellipsoid((0, 0.012, 0), (0.028, 0.042, 0.022))
    if forearm:
        segment((0, -forearm, 0.008), (0, 0.015, 0), 0.029)
    for i, (x, base, length, spread) in enumerate(
        [
            (-0.035, 0.104, 0.079, -0.019),
            (-0.012, 0.12, 0.111, -0.007),
            (0.013, 0.119, 0.101, 0.009),
            (0.035, 0.104, 0.083, 0.021),
        ]
    ):
        points = [
            (x, base, 0),
            (x + spread * 0.45, base + length * 0.47, -0.008),
            (x + spread * 0.8, base + length * 0.8, -0.022),
            (x + spread, base + length, -0.039),
        ]
        for j, (a, b) in enumerate(zip(points, points[1:])):
            segment(a, b, (0.0105 - j * 0.001) * (0.88 if i == 0 else 1))
    # Thumb starts on the thenar pad and reaches across the palm's plane.
    ellipsoid((0.035, 0.045, -0.008), (0.026, 0.035, 0.024))
    for a, b, radius in [
        ((0.04, 0.035, -0.008), (0.07, 0.062, -0.025), 0.014),
        ((0.07, 0.062, -0.025), (0.079, 0.09, -0.045), 0.012),
        ((0.079, 0.09, -0.045), (0.074, 0.111, -0.052), 0.0105),
    ]:
        segment(a, b, radius)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    ob = bpy.data.objects.new(name, mesh)
    c.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    remesh = ob.modifiers.new("continuous palm and finger webbing", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.0015
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)
    smooth = ob.modifiers.new("soft skin transitions", "SMOOTH")
    smooth.factor = 0.6
    smooth.iterations = 4
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    ob.select_set(False)
    for v in ob.data.vertices:
        v.co *= scale
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.materials.append(c.principled(name + " skin", color, roughness=0.66))
    return ob


def open_fingers(ob, values, scale=1):
    """Gently straighten the four fingers; wrist and palm base stay fixed."""
    import common

    ob.shape_key_add(name="Basis")
    shape = ob.shape_key_add(name="Fingers reaching")
    for v in shape.data:
        p = v.co / scale
        along = common.smooth((p.y - 0.095) / 0.115)
        side = 1 - common.smooth((abs(p.x) - 0.055) / 0.020)
        v.co.z += 0.030 * scale * along * side
    for frame, value in values:
        shape.value = value
        shape.keyframe_insert("value", frame=frame)
    for layer in ob.data.shape_keys.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for point in curve.keyframe_points:
                        point.handle_left_type = point.handle_right_type = (
                            "AUTO_CLAMPED"
                        )


def key(ob, frame, wrist, fingers, palm_normal):
    y = (Vector(fingers) - Vector(wrist)).normalized()
    z = Vector(palm_normal)
    z = (z - y * z.dot(y)).normalized()
    x = y.cross(z).normalized()
    ob.location = wrist
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Matrix((x, y, z)).transposed().to_quaternion()
    ob.keyframe_insert("location", frame=frame)
    ob.keyframe_insert("rotation_quaternion", frame=frame)


def cuff(c, actor, hand):
    """Bridge the actual cut sleeve boundary to the authored wrist every frame."""
    import math

    body = next(o for o in actor.meshes if "head." not in o.name)
    actor.bake(range(c.first, c.last + 1))
    c.scene.frame_set(c.first)
    bpy.context.view_layer.update()
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    evaluated = ev.to_mesh()
    matrix = hand.matrix_world.inverted() @ ev.matrix_world
    selected = {
        v.index
        for e in bm.edges
        if e.is_boundary
        for v in e.verts
        if (matrix @ evaluated.vertices[v.index].co).length < 0.16
    }
    graph = {}
    for e in bm.edges:
        a, b = [v.index for v in e.verts]
        if e.is_boundary and a in selected and b in selected:
            graph.setdefault(a, []).append(b)
            graph.setdefault(b, []).append(a)
    ev.to_mesh_clear()
    bm.free()
    assert graph and all(len(v) == 2 for v in graph.values()), (
        "Sleeve cut must be a closed boundary"
    )
    start = min(graph)
    order = [start]
    prev, current = start, graph[start][0]
    while current != start:
        order.append(current)
        following = next(i for i in graph[current] if i != prev)
        prev, current = current, following
    assert len(order) == len(graph), "More than one sleeve boundary needs review"
    frames = {}
    for f in range(c.first, c.last + 1):
        c.scene.frame_set(f)
        bpy.context.view_layer.update()
        ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated = ev.to_mesh()
        outer = [ev.matrix_world @ evaluated.vertices[i].co for i in order]
        inv = hand.matrix_world.inverted()
        # Preserve boundary order around the wrist. Independent atan2 samples
        # reverse locally on this jagged sleeve cut and fold the bridge over itself.
        local = [inv @ p for p in outer]
        lengths = [
            (local[(i + 1) % len(local)] - p).length for i, p in enumerate(local)
        ]
        perimeter = sum(lengths)
        area = sum(
            p.x * local[(i + 1) % len(local)].z - p.z * local[(i + 1) % len(local)].x
            for i, p in enumerate(local)
        )
        direction = 1 if area > 0 else -1
        angles = []
        distance = 0
        for length in lengths:
            angles.append(direction * math.tau * distance / perimeter)
            distance += length
        differences = [math.atan2(p.z, p.x) - angle for p, angle in zip(local, angles)]
        phase = math.atan2(
            sum(math.sin(a) for a in differences), sum(math.cos(a) for a in differences)
        )
        end = max(p.y for p in local) + 0.005
        inner = [
            hand.matrix_world
            @ Vector(
                (0.030 * math.cos(angle + phase), end, 0.024 * math.sin(angle + phase))
            )
            for angle in angles
        ]
        frames[f] = outer + inner
        ev.to_mesh_clear()
    n = len(order)
    mesh = bpy.data.meshes.new("fitted shirt cuff")
    mesh.from_pydata(
        frames[c.first],
        [],
        [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
    )
    mesh.update()
    ob = bpy.data.objects.new("Jerry fitted shirt cuff", mesh)
    c.scene.collection.objects.link(ob)
    mesh.materials.append(
        c.principled("shirt cuff blue", (0.14, 0.24, 0.33), roughness=0.8)
    )
    for p in mesh.polygons:
        p.use_smooth = True
    ob.shape_key_add(name="Basis")
    for f, points in frames.items():
        key = ob.shape_key_add(name=f"frame {f}")
        for v, point in zip(key.data, points):
            v.co = point
        for tick, value in [(f - 1, 0), (f, 1), (f + 1, 0)]:
            key.value = value
            key.keyframe_insert("value", frame=tick)
    import common

    common.linear(mesh.shape_keys)
    c.notes["shirt_cuff"] = {
        "boundary_vertices": n,
        "frames": [c.first, c.last],
        "scope": "Authored bridge follows evaluated sleeve boundary; contact/self-intersection acceptance separate.",
    }

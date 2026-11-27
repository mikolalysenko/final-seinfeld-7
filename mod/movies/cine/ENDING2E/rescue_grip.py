"""Scene-local left hand curled over a fitted stone edge for the rescue study."""

import bpy
import bmesh
from mathutils import Matrix, Vector


def cut_left_hand(actor):
    body = next(o for o in actor.meshes if "head." not in o.name)
    wrist = actor.skel.rest["hand.L"].to_translation()
    elbow = actor.skel.rest["forearm.L"].to_translation()
    normal = (wrist - elbow).normalized()
    point = wrist - normal * (0.020 / actor.scale)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bmesh.ops.bisect_plane(
        bm,
        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
        plane_co=point,
        plane_no=normal,
        dist=1e-6,
        clear_outer=True,
        clear_inner=False,
    )
    weights = bm.verts.layers.deform.verify()
    group = body.vertex_groups["forearm.L"].index
    boundary = [v for v in bm.verts if abs((v.co - point).dot(normal)) < 2e-6]
    assert len(boundary) >= 8
    for v in boundary:
        for key in list(v[weights].keys()):
            del v[weights][key]
        v[weights][group] = 1.0
    bm.normal_update()
    bm.to_mesh(body.data)
    bm.free()
    actor.override("body", "Scene-local left sleeve cut for fitted rescue grip.")


def make(c):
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

    ellipsoid((0, 0.055, 0), (0.047, 0.065, 0.023))
    ellipsoid((0, 0.012, 0), (0.028, 0.042, 0.022))
    segment((0, -0.045, 0.008), (0, 0.015, 0), 0.029)
    fingers = [
        [
            (-0.035, 0.104, 0),
            (-0.035, 0.143, 0),
            (-0.035, 0.160, -0.025),
            (-0.035, 0.150, -0.050),
        ],
        [
            (-0.012, 0.120, 0),
            (-0.012, 0.160, 0),
            (-0.012, 0.180, -0.030),
            (-0.012, 0.150, -0.065),
        ],
        [
            (0.013, 0.119, 0),
            (0.013, 0.155, 0),
            (0.013, 0.175, -0.027),
            (0.013, 0.150, -0.060),
        ],
        [
            (0.035, 0.104, 0),
            (0.035, 0.135, 0),
            (0.035, 0.155, -0.023),
            (0.035, 0.150, -0.045),
        ],
    ]
    for i, points in enumerate(fingers):
        for j, (a, b) in enumerate(zip(points, points[1:])):
            segment(a, b, (0.0105 - j * 0.001) * (0.88 if i == 3 else 1))
    ellipsoid((-0.035, 0.045, -0.008), (0.026, 0.035, 0.024))
    for a, b, radius in [
        ((-0.04, 0.035, -0.008), (-0.07, 0.062, -0.025), 0.014),
        ((-0.07, 0.062, -0.025), (-0.079, 0.090, -0.045), 0.012),
        ((-0.079, 0.090, -0.045), (-0.074, 0.111, -0.052), 0.0105),
    ]:
        segment(a, b, radius)
    mesh = bpy.data.meshes.new("Jerry curled left hand")
    bm.to_mesh(mesh)
    bm.free()
    ob = bpy.data.objects.new(mesh.name, mesh)
    c.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    remesh = ob.modifiers.new("continuous finger and palm skin", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.0015
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)
    smooth = ob.modifiers.new("skin smoothing", "SMOOTH")
    smooth.factor = 0.6
    smooth.iterations = 4
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    ob.select_set(False)
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.materials.append(
        c.principled("Jerry grip skin", (0.52, 0.31, 0.20), roughness=0.66)
    )
    return ob


def support(c, hand, wrist, material):
    # The fingertips bear on the top; the thumb passes around the narrow side.
    pad = min(
        v.co.y for v in hand.data.vertices if v.co.z < -0.040 and abs(v.co.x) < 0.050
    )
    top = wrist.z + pad - 0.0001
    front = wrist.y + 0.025
    vertices = [
        (wrist.x + x, front + y + (0.08 if z < 0 and y == 0 else 0), top + z)
        for z in (-0.20, 0)
        for y in (0, 0.30)
        for x in (-0.060, 0.060)
    ]
    mesh = bpy.data.meshes.new("rescue finger support")
    mesh.from_pydata(
        vertices,
        [],
        [
            (0, 2, 3, 1),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (2, 6, 7, 3),
            (0, 4, 6, 2),
            (1, 3, 7, 5),
        ],
    )
    mesh.materials.append(material)
    ob = bpy.data.objects.new(mesh.name, mesh)
    c.scene.collection.objects.link(ob)
    bevel = ob.modifiers.new("worn stone edge", "BEVEL")
    bevel.width = 0.004
    bevel.segments = 2
    return ob


def fit_cuff(c, actor):
    """Keep the sleeve opening aligned to the forearm while the wrist bends."""
    import reaching_hand

    proxy = bpy.data.objects.new("rescue forearm cuff frame", None)
    c.scene.collection.objects.link(proxy)
    for f in range(c.first, c.last + 1):
        wrist = actor.where(f, "hand.L")
        elbow = actor.where(f, "forearm.L")
        root, _, _, pose = actor.state(f)
        normal = (root @ actor.fit @ pose["forearm.L"]).to_3x3() @ Vector((0, 0, 1))
        reaching_hand.key(proxy, f, wrist, wrist + (wrist - elbow), normal)
    reaching_hand.cuff(c, actor, proxy)
    bpy.data.objects["Jerry fitted shirt cuff"].name = "Jerry rescue left cuff"
    bpy.data.objects.remove(proxy, do_unlink=True)

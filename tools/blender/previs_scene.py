"""Blender side of `fs7 previs render` (docs/FMV.md "Previs").

    blender -b --factory-startup -P tools/blender/previs_scene.py -- job.json

fs7 (src/fs7/previs/render.py) resolves the spec into a job: per shot frame,
every actor's animation time and placement, IK targets, props, the camera
matrix and zoom. This script only builds that scene and renders it:

    <out>/color/0000.png   actors and props, RGBA over a transparent film
    <out>/depth/0000.png   16-bit grey: near = white, far and empty = black (range in blender.json)
    <out>/guides/0000.png  guide meshes only (walkmesh outlines), when the job has any
    <out>/pose.json        per frame: each actor's COCO keypoints and bone sticks, in pixels
    <out>/scene.blend      the staged scene (open it to adjust a pose or a camera by hand)
    <out>/blender.json     what ran: version, engine, timings, depth range

Blender frames 0..N-1 are the shot's frames in order. Runs on the Blender
5.2 Python API with nothing beyond it.
"""

import json
import math
import sys
import time

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ENGINES = {"eevee": "BLENDER_EEVEE", "workbench": "BLENDER_WORKBENCH", "cycles": "CYCLES"}


def log(*a):
    print("previs:", *a, flush=True)


def base_name(name):
    """'earith-0.001' -> 'earith-0' (Blender renames clashing actions)."""
    head, dot, tail = name.rpartition(".")
    return head if dot and tail.isdigit() and len(tail) == 3 else name


def set_action(obj, action):
    ad = obj.animation_data or obj.animation_data_create()
    ad.action = action
    if action is not None and hasattr(ad, "action_slot") and action.slots and ad.action_slot is None:
        ad.action_slot = action.slots[0]


def import_actor(a, scene):
    before_obj, before_act = set(bpy.data.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=a["gltf"], disable_bone_shape=True, import_scene_as_collection=True)
    new = [o for o in bpy.data.objects if o not in before_obj]
    arms = [o for o in new if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise RuntimeError(f"{a['gltf']}: expected one armature, found {len(arms)}")
    arm = arms[0]
    arm.name = a["name"]
    actions = {base_name(x.name): x for x in bpy.data.actions if x not in before_act}
    ad = arm.animation_data
    if ad:
        for t in list(ad.nla_tracks):
            ad.nla_tracks.remove(t)
    meshes = [o for o in new if o.type == "MESH"]
    if a.get("ps1_textures"):
        for m in {s.material for o in meshes for s in o.material_slots if s.material}:
            ps1_modulate(m)
    if a.get("cg"):
        movie_grade(meshes, a["cg"])
    return arm, actions, meshes


def movie_grade(meshes, levels):
    """A movie-grade read of a game model (T191): weld the split corners, smooth normals,
    Catmull-Clark subdivision after the skin, and a soft, slightly sheened material."""
    import bmesh
    for o in meshes:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        bm.to_mesh(o.data)
        bm.free()
        for poly in o.data.polygons:
            poly.use_smooth = True
        sub = o.modifiers.new("movie subdivision", "SUBSURF")
        sub.levels = 1
        sub.render_levels = levels
        sub.boundary_smooth = "PRESERVE_CORNERS"
        for slot in o.material_slots:
            m = slot.material
            bsdf = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None) if m and m.use_nodes else None
            if bsdf is None:
                continue
            bsdf.inputs["Roughness"].default_value = 0.6
            for name, v in (("Sheen Weight", 0.2), ("Subsurface Weight", 0.05), ("Specular IOR Level", 0.3)):
                if name in bsdf.inputs:
                    bsdf.inputs[name].default_value = v


PS1_GAIN = 2.0 ** 2.2   # the PS1 draws texel × vertex colour / 128: ×2 in sRGB is ×4.59 in linear


def ps1_modulate(m):
    """FF7's textured polygons (eyes, mouths) draw texel × vertex colour / 128,
    and texel 0 is see-through. The importer multiplies by the stored colour
    (half as bright) and leaves the see-through texels to whatever is behind,
    which on these models is a black polygon. Rebuild the colour as the PS1
    would show it over the face: transparent texels take the vertex colour,
    the rest texel × vertex colour × 2 (in sRGB), and the quad is opaque."""
    nt = m.node_tree
    tex = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeTexImage"), None) if nt else None
    vc = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeVertexColor"), None) if nt else None
    bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None) if nt else None
    if tex is None or vc is None or bsdf is None:
        return
    for sock in ("Base Color", "Alpha"):
        for link in list(bsdf.inputs[sock].links):
            nt.links.remove(link)
    prod = nt.nodes.new("ShaderNodeMix")
    prod.data_type, prod.blend_type = "RGBA", "MULTIPLY"
    prod.inputs["Factor"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], prod.inputs["A"])
    nt.links.new(vc.outputs["Color"], prod.inputs["B"])
    gain = nt.nodes.new("ShaderNodeMix")
    gain.data_type, gain.blend_type = "RGBA", "MULTIPLY"
    gain.inputs["Factor"].default_value = 1.0
    gain.inputs["B"].default_value = (PS1_GAIN, PS1_GAIN, PS1_GAIN, 1.0)
    nt.links.new(prod.outputs["Result"], gain.inputs["A"])
    pick = nt.nodes.new("ShaderNodeMix")
    pick.data_type = "RGBA"
    nt.links.new(tex.outputs["Alpha"], pick.inputs["Factor"])
    nt.links.new(vc.outputs["Color"], pick.inputs["A"])
    nt.links.new(gain.outputs["Result"], pick.inputs["B"])
    nt.links.new(pick.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Alpha"].default_value = 1.0


def bake_actor(a, arm, actions, scene, import_fps):
    """Sample the source actions at the job's times, then key the poses on
    the shot's frames (so IK and props layer on top)."""
    poses = []
    current = None
    for name, seconds in a["anim_times"]:
        act = actions.get(name)
        if act is None:
            raise RuntimeError(f"actor {a['name']}: no animation {name!r} (have {', '.join(sorted(actions))})")
        if act is not current:
            set_action(arm, act)
            current = act
        f = seconds * import_fps + act.frame_range[0]
        scene.frame_set(int(math.floor(f)), subframe=f - math.floor(f))
        poses.append({pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones})
    set_action(arm, None)
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm.rotation_mode = "XYZ"       # the importer leaves objects in quaternion mode: yaw is an euler key
    for i, pose in enumerate(poses):
        for pb in arm.pose.bones:
            pb.matrix_basis = pose[pb.name]
            for path in ("location", "rotation_quaternion", "scale"):
                pb.keyframe_insert(path, frame=i)
        x, y, z, yaw = a["transform"][i]
        arm.location = (x, y, z)
        arm.rotation_euler = (0.0, 0.0, math.radians(yaw))
        arm.scale = a["scale"]
        for path in ("location", "rotation_euler", "scale"):
            arm.keyframe_insert(path, frame=i)


def keyed_empty(name, positions):
    e = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(e)
    e.empty_display_size = 0.05
    for i, p in enumerate(positions):
        e.location = p
        e.keyframe_insert("location", frame=i)
    return e


def add_ik(a, arm):
    for ik in a.get("ik", []):
        pb = arm.pose.bones.get(ik["bone"])
        if pb is None:
            raise RuntimeError(f"actor {a['name']}: no bone {ik['bone']!r}")
        target = keyed_empty(f"ik {a['name']} {ik['bone']}", ik["positions"])
        c = pb.constraints.new("IK")
        c.target = target
        c.chain_count = ik["chain"]
        c.use_tail = False          # the bone's head (its joint) reaches the target


def material(name, colour, emission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    return m


def prop_mesh(p):
    sx, sy, sz = p["size"]
    bm = bmesh.new()
    if p["shape"] == "box":
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, (v.co.y + 0.5) * sy, v.co.z * sz))
    elif p["shape"] == "cylinder":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.5, radius2=0.5, depth=1.0)
        for v in bm.verts:   # axis z -> y, starting at the origin
            v.co = Vector((v.co.x * sx, (v.co.z + 0.5) * sy, v.co.y * sz))
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.5)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
    me = bpy.data.meshes.new(p["name"])
    bm.to_mesh(me)
    bm.free()
    return me


def add_prop(p, arms):
    obj = bpy.data.objects.new(p["name"], prop_mesh(p))
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material(p["name"], p["color"]))
    if p.get("attach"):
        actor, bone = p["attach"]
        c = obj.constraints.new("CHILD_OF")
        c.target = arms[actor]
        c.subtarget = bone
        c.use_scale_x = c.use_scale_y = c.use_scale_z = False   # an actor's proportions don't stretch props
        c.set_inverse_pending = False
        c.inverse_matrix = Matrix.Identity(4)
        obj.location = p.get("offset", (0, 0, 0))
    else:
        for i, pos in enumerate(p["positions"]):
            obj.location = pos
            obj.keyframe_insert("location", frame=i)
    if p.get("aim"):
        target = keyed_empty(f"aim {p['name']}", p["aim"])
        c = obj.constraints.new("DAMPED_TRACK")
        c.target = target
        c.track_axis = "TRACK_Y"
    return obj


def add_guide(g):
    me = bpy.data.meshes.new(g["name"])
    verts, faces = [], []
    for tri in g["triangles"]:
        faces.append(tuple(range(len(verts), len(verts) + 3)))
        verts += [tuple(p) for p in tri]
    me.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(g["name"], me)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("edges", "WIREFRAME")
    mod.thickness = g.get("thickness", 0.01)
    mod.use_replace = True
    obj.data.materials.append(material(g["name"], g["color"], emission=4.0))
    return obj


def add_camera(job, scene):
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = job.get("clip", [0.05, 2000.0])[0]
    cam.data.clip_end = job.get("clip", [0.05, 2000.0])[1]
    cam.rotation_mode = "QUATERNION"
    for i, c in enumerate(job["camera"]):
        cam.matrix_world = Matrix(c["matrix"])
        cam.keyframe_insert("location", frame=i)
        cam.keyframe_insert("rotation_quaternion", frame=i)
        cam.data.lens = c["zoom"] * 36.0 / 320.0
        cam.data.keyframe_insert("lens", frame=i)
    plate = job.get("plate_video")
    if plate:
        try:
            img = bpy.data.images.load(plate)
            img.source = "MOVIE"
            bg = cam.data.background_images.new()
            bg.image = img
            bg.image_user.frame_duration = job["frames"]
            bg.image_user.frame_start = 0
            bg.alpha = 1.0
            cam.data.show_background_images = True
        except Exception as e:  # viewport nicety only
            log("no plate in the viewport:", e)
    return cam


def add_light(job, scene):
    li = job.get("light", {})
    az, el = li.get("sun", [30.0, 50.0])
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = li.get("strength", 3.0)
    sun.data.color = li.get("color", [1.0, 1.0, 1.0])
    sun.rotation_euler = (math.radians(90 - el), 0.0, math.radians(az))
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    amb = li.get("ambient", 0.5)
    ac = li.get("ambient_color", [1.0, 1.0, 1.0])
    bg.inputs["Color"].default_value = (amb * ac[0], amb * ac[1], amb * ac[2], 1.0)
    bg.inputs["Strength"].default_value = 1.0


def set_engine(scene, engine, samples):
    scene.render.engine = ENGINES[engine]
    if engine == "eevee":
        scene.eevee.taa_render_samples = samples
    elif engine == "cycles":
        scene.cycles.samples = samples
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "METAL"
            prefs.get_devices()
            for d in prefs.devices:
                d.use = True
            scene.cycles.device = "GPU"
        except Exception as e:
            log("cycles on the CPU:", e)


def view_transform(scene, name):
    try:
        scene.view_settings.view_transform = name
        return name
    except TypeError:
        scene.view_settings.view_transform = "Standard"
        return "Standard"


def render_pass(scene, out, name, bits="8", mode="RGBA"):
    scene.render.filepath = f"{out}/{name}/"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = mode
    scene.render.image_settings.color_depth = bits
    t = time.time()
    bpy.ops.render.render(animation=True)
    return round(time.time() - t, 2)


def depth_range(scene, cam, objs, frames):
    near, far = float("inf"), 0.0
    dg = bpy.context.evaluated_depsgraph_get()
    for i in range(frames):
        scene.frame_set(i)
        inv = cam.matrix_world.inverted()
        for o in objs:
            ev = o.evaluated_get(dg)
            m = inv @ ev.matrix_world
            for c in ev.bound_box:
                z = -(m @ Vector(c)).z
                if z > 0:
                    near, far = min(near, z), max(far, z)
    if far <= 0:
        return 0.1, 10.0
    pad = 0.05 * max(far - near, 0.1)
    return max(0.01, near - pad), far + pad


def depth_material(near, far):
    m = bpy.data.materials.new("previs depth")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    cam = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = near
    mr.inputs["From Max"].default_value = far
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    zout = cam.outputs.get("View Z Depth") or cam.outputs[1]
    nt.links.new(zout, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def bone_heads(arm):
    return {b.name: b.head_local.copy() for b in arm.data.bones}


def keypoints_rest(arm, table):
    """Each table entry -> (bone, rest point in armature space)."""
    heads = bone_heads(arm)
    out = []
    for e in table:
        if e["bone"] not in heads:
            raise RuntimeError(f"{arm.name}: keypoint {e['name']} names no bone {e['bone']!r}")
        p = heads[e["bone"]]
        if e.get("toward"):
            q = heads[e["toward"]]
            length = (q - p).length
            p = p.lerp(q, e.get("t", 0.0)) + Vector(e.get("offset", (0, 0, 0))) * length
        else:
            p = p + Vector(e.get("offset", (0, 0, 0)))
        out.append((e["name"], e["bone"], p))
    return out


def pose_frames(job, scene, cam, arms):
    w, h = job["size"]
    rests = {a["name"]: keypoints_rest(arms[a["name"]], a["keypoints"]) if a.get("keypoints") else None
             for a in job["actors"]}

    def px(co):
        v = world_to_camera_view(scene, cam, co)
        return [round(v.x * w, 2), round((1.0 - v.y) * h, 2), round(v.z, 4)]

    frames = []
    for i in range(job["frames"]):
        scene.frame_set(i)
        dg = bpy.context.evaluated_depsgraph_get()
        people = []
        for a in job["actors"]:
            arm = arms[a["name"]].evaluated_get(dg)     # the pose after IK and constraints
            mw = arm.matrix_world
            sticks = []
            for pb in arm.pose.bones:
                if pb.parent:
                    p0, p1 = px(mw @ pb.parent.head), px(mw @ pb.head)
                    if p0[2] > 0 and p1[2] > 0:
                        sticks.append(p0[:2] + p1[:2])
            kp = {}
            for name, bone, rest in rests[a["name"]] or []:
                pb = arm.pose.bones[bone]
                posed = mw @ pb.matrix @ arm.data.bones[bone].matrix_local.inverted() @ rest
                kp[name] = px(posed)
            people.append({"actor": a["name"], "keypoints": kp, "bones": sticks})
        frames.append(people)
    return frames


def main():
    job_path = sys.argv[sys.argv.index("--") + 1]
    with open(job_path) as f:
        job = json.load(f)
    out = job["out"]
    timings = {}
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    import_fps = job.get("import_fps", 30)
    scene.render.fps = import_fps
    arms, actor_meshes = {}, []
    for a in job["actors"]:
        arm, actions, meshes = import_actor(a, scene)
        bake_actor(a, arm, actions, scene, import_fps)
        add_ik(a, arm)
        arms[a["name"]] = arm
        actor_meshes += meshes
    props = [add_prop(p, arms) for p in job.get("props", [])]
    guides = [add_guide(g) for g in job.get("guides", [])]
    timings["build"] = round(time.time() - t0, 2)

    scene.render.fps = job.get("fps", 15)
    scene.frame_start, scene.frame_end = 0, job["frames"] - 1
    scene.render.resolution_x, scene.render.resolution_y = job["size"]
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    cam = add_camera(job, scene)
    add_light(job, scene)
    set_engine(scene, job.get("engine", "eevee"), job.get("samples", 16))
    vt = view_transform(scene, "Standard")
    passes = job.get("passes", ["color", "depth", "pose"])

    for g in guides:
        g.hide_render = True
    if "color" in passes:
        timings["color"] = render_pass(scene, out, "color")
    info = {"blender": bpy.app.version_string, "engine": scene.render.engine, "view_transform": vt}
    if "depth" in passes:
        near, far = depth_range(scene, cam, actor_meshes + props, job["frames"])
        set_engine(scene, "eevee", 1)
        scene.render.filter_size = 0.0
        info["depth_view_transform"] = view_transform(scene, "Raw")
        bpy.context.view_layer.material_override = depth_material(near, far)
        timings["depth"] = render_pass(scene, out, "depth", "16", "BW")
        bpy.context.view_layer.material_override = None
        scene.render.filter_size = 1.5
        view_transform(scene, "Standard")
        set_engine(scene, job.get("engine", "eevee"), job.get("samples", 16))
        info["depth_range"] = [near, far]
    if guides and "guides" in passes:
        for o in actor_meshes + props:
            o.hide_render = True
        for g in guides:
            g.hide_render = False
        set_engine(scene, "eevee", 4)
        timings["guides"] = render_pass(scene, out, "guides")
        for o in actor_meshes + props:
            o.hide_render = False
        for g in guides:
            g.hide_render = True
    if "pose" in passes:
        t = time.time()
        with open(f"{out}/pose.json", "w") as f:
            json.dump({"size": job["size"], "frames": pose_frames(job, scene, cam, arms)}, f)
        timings["pose"] = round(time.time() - t, 2)
    if job.get("blend"):
        scene.frame_set(0)
        bpy.context.preferences.filepaths.save_version = 0     # no scene.blend1 backups
        bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)
    timings["total"] = round(time.time() - t0, 2)
    info["timings"] = timings
    with open(f"{out}/blender.json", "w") as f:
        json.dump(info, f, indent=1)
    log("done", json.dumps(timings))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)

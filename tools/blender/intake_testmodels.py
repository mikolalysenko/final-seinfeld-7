"""Blender side of tools/intake_testmodels.py: builds the crude intake test
models from the job's primitive specs and exports them the way an outside tool
would (OBJ Z-up in centimetres, FBX with an armature, GLB from the starter).

    blender -b --factory-startup -P tools/blender/intake_testmodels.py -- job.json
"""

import colorsys
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

COLOURS = {"skin": (236, 196, 160), "shirt_plain": (150, 190, 230), "jeans": (40, 56, 110), "shoe": (240, 240, 236)}


def log(*a):
    print("testmodels:", *a, flush=True)


def lin(c):
    x = c / 255
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def gl_to_blender(p):
    return Vector((p[0], -p[2], p[1]))


def material(name, textures):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if name in textures:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(textures[name])
        tex.interpolation = "Closest"
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        r, g, b = COLOURS.get(name, (128, 128, 128))
        bsdf.inputs["Base Color"].default_value = (lin(r), lin(g), lin(b), 1.0)
    return mat


def sphere_uvs(bm, centre):
    """Spherical UVs with u = 0.5 at the front (-Y) and v = 1 at the top, so the
    face texture's eyes look forward."""
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        us = []
        for loop in f.loops:
            d = (loop.vert.co - centre).normalized()
            u = 0.5 + math.atan2(d.x, -d.y) / (2 * math.pi)
            v = 0.5 + math.asin(max(-1.0, min(1.0, d.z))) / math.pi
            us.append([u, v])
        if max(u for u, _ in us) - min(u for u, _ in us) > 0.5:      # the seam at the back
            for p in us:
                if p[0] < 0.5:
                    p[0] += 1.0
        for loop, p in zip(f.loops, us):
            loop[uv].uv = p


def make_object(name, build, mat, textures):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    centre = build(bm)
    if mat == "face":
        sphere_uvs(bm, centre)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material(mat, textures))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def field(job):
    """Primitives in glTF space at FF7's rest pose -> OBJ, Z up, centimetres."""
    tex = job["textures"]
    for k, p in enumerate(job["prims"]):
        c = gl_to_blender(p["centre"])
        axes = [gl_to_blender(a) for a in zip(*p["axes"])]           # the columns
        h = p["half"]
        m = Matrix.Identity(4)
        for i in range(3):
            m.col[i][:3] = axes[i] * h[i]
        m.col[3][:3] = c
        if p["shape"] == "sphere":
            r = max(h)
            m = Matrix.Translation(c) @ Matrix.Scale(r, 4)

            def build(bm, m=m, c=c):
                bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.0, matrix=m, calc_uvs=True)
                return c
        elif p["shape"] == "box":
            def build(bm, m=m, c=c):
                bmesh.ops.create_cube(bm, size=2.0, matrix=m, calc_uvs=True)
                return c
        else:
            # a cylinder along the main axis (PCA's first)
            rot = Matrix.Identity(4)
            rot.col[0][:3], rot.col[1][:3], rot.col[2][:3] = axes[1] * h[1], axes[2] * h[2], axes[0] * h[0]
            rot.col[3][:3] = c

            def build(bm, m=rot, c=c):
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=1.0, radius2=1.0,
                                      depth=2.0, matrix=m, calc_uvs=True)
                return c
        make_object(f"{p['role'] or 'part'}_{k}", build, p["material"], tex)
    bpy.ops.wm.obj_export(filepath=job["out"], forward_axis="Y", up_axis="Z", global_scale=100.0,
                          export_materials=True, path_mode="ABSOLUTE")
    log(f"field: {len(job['prims'])} primitives -> {job['out']} (Z up, cm)")


def battle(job):
    """A humanoid armature in a T-pose with primitives skinned to it -> FBX."""
    s = job["scale"]
    tex = job["textures"]
    arm_data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (h, t, _) in job["bones"].items():
        eb = arm_data.edit_bones.new(name)
        eb.head, eb.tail = Vector(h) * s, Vector(t) * s
    for name, (_, _, parent) in job["bones"].items():
        if parent:
            arm_data.edit_bones[name].parent = arm_data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    for k, p in enumerate(job["prims"]):
        if p["shape"] == "segment":
            a, b = Vector(p["a"]) * s, Vector(p["b"]) * s
            d = b - a
            q = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
            r = p["radius"] * s
            m = Matrix.Translation((a + b) / 2) @ q @ Matrix.Diagonal((r, r, d.length / 2, 1))
            c = (a + b) / 2

            def build(bm, m=m, c=c):
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=1.0, radius2=1.0,
                                      depth=2.0, matrix=m, calc_uvs=True)
                return c
        elif p["shape"] == "ball":
            c = Vector(p["centre"]) * s
            m = Matrix.Translation(c) @ Matrix.Scale(p["radius"] * s, 4)

            def build(bm, m=m, c=c):
                bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.0, matrix=m, calc_uvs=True)
                return c
        else:
            c = Vector(p["centre"]) * s
            m = Matrix.Translation(c) @ Matrix.Diagonal((p["size"][0] * s / 2, p["size"][1] * s / 2,
                                                         p["size"][2] * s / 2, 1))

            def build(bm, m=m, c=c):
                bmesh.ops.create_cube(bm, size=2.0, matrix=m, calc_uvs=True)
                return c
        ob = make_object(f"{p['bone']}_{k}", build, p["material"], tex)
        vg = ob.vertex_groups.new(name=p["bone"])
        vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
        ob.parent = arm
        mod = ob.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
    bpy.ops.export_scene.fbx(filepath=job["out"], add_leaf_bones=False, path_mode="COPY", embed_textures=True,
                             bake_anim=False)
    log(f"battle: {len(job['bones'])} bones, {len(job['prims'])} primitives, {s}x -> {job['out']}")


def recolour(r, g, b):
    """Chocobo yellow -> chestnut; the rest a little warmer and darker."""
    h, sat, v = colorsys.rgb_to_hsv(r, g, b)
    if 0.08 < h < 0.2 and sat > 0.3:
        h, sat, v = 0.05, min(1.0, sat * 1.1), v * 0.55
    else:
        h, v = (h * 0.85) % 1.0, v * 0.9
    return colorsys.hsv_to_rgb(h, sat, v)


def summon(job):
    """FF7's creature from the starter, recoloured, inflated, wobbled and subdivided -> GLB."""
    bpy.context.scene.render.fps = 15
    bpy.ops.import_scene.gltf(filepath=job["starter"])
    meshes = 0
    for ob in list(bpy.data.objects):
        if ob.type != "MESH":
            continue
        if ob.name.lower().startswith("ref_"):
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        for _ in range(job["subdivide"]):
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        if bm.verts:
            c = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
            for v in bm.verts:
                d = v.co - c
                wob = 1.0 + 0.06 * math.sin(7.0 * v.co.x + 5.0 * v.co.z)
                v.co = c + d * job["inflate"] * wob
        bm.to_mesh(me)
        bm.free()
        for attr in me.color_attributes:
            for item in attr.data:
                r, g, b, a = item.color
                item.color = (*recolour(r, g, b), a)
        meshes += 1
    for img in bpy.data.images:
        if img.size[0] == 0:
            continue
        px = list(img.pixels)
        for i in range(0, len(px), 4):
            px[i:i + 3] = recolour(*px[i:i + 3])
        img.pixels = px
        path = str(Path(job["out"]).with_name(f"tex-{img.name}.png"))
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    bpy.ops.export_scene.gltf(filepath=job["out"], export_format="GLB")
    log(f"summon: {meshes} meshes subdivided and recoloured -> {job['out']}")


def main():
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    for j in job["jobs"]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        {"field": field, "battle": battle, "summon": summon}[j["kind"]](j)


main()

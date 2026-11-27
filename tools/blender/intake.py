"""Blender side of `fs7 model intake` (src/fs7/intake.py, docs/MODELS.md).

    blender -b --factory-startup -P tools/blender/intake.py -- job.json

Two jobs, both plain data in and out, so the fitting itself stays in Python:

* `convert`: import a model made elsewhere (.fbx, .obj, .glb/.gltf) with
  Blender's own importers and write it back as a .glb in glTF's frame (Y up,
  front +Z, metres): armatures in their rest pose, modifiers other than the
  armature applied, skins and vertex colours kept, no animations, images
  embedded. fs7.intake reads that file like any glTF.
* `decimate`: per group (the triangles one FF7 bone will carry), build a mesh
  from welded vertices, triangles and per-corner UVs and colours, run the
  Decimate modifier (collapse) down to the group's target triangle count and
  write the triangles back, with their corners' UVs and colours.

Runs on the Blender 5.2 Python API with nothing beyond it.
"""

import json
import sys
from pathlib import Path

import bpy


def log(*a):
    print("intake:", *a, flush=True)


def convert(job):
    src = Path(job["input"])
    ext = src.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(src), use_anim=False)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src), import_vertex_groups=True)
    else:
        raise SystemExit(f"intake: can't import {ext} files (GLB, glTF, FBX, OBJ)")
    for ob in bpy.data.objects:
        if ob.type == "ARMATURE":
            ob.data.pose_position = "REST"
        if ob.animation_data:
            ob.animation_data_clear()
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"intake: {src.name} has no mesh")
    for ob in meshes:
        if ob.data.color_attributes and ob.data.color_attributes.active_color is None:
            ob.data.color_attributes.active_color = ob.data.color_attributes[0]
    bpy.ops.export_scene.gltf(filepath=job["out"], export_format="GLB", export_animations=False,
                              export_skins=True, export_apply=True, export_yup=True,
                              export_vertex_color="ACTIVE", export_active_vertex_color_when_no_material=True)
    log(f"converted {src.name}: {len(meshes)} meshes, "
        f"{sum(1 for o in bpy.data.objects if o.type == 'ARMATURE')} armatures -> {job['out']}")


def decimate(job):
    out = []
    dg = bpy.context.evaluated_depsgraph_get()
    for g in job["groups"]:
        me = bpy.data.meshes.new(f"g{g['id']}")
        me.from_pydata(g["verts"], [], g["faces"])
        uv = me.uv_layers.new(name="UV") if g.get("uv") else None
        col = me.color_attributes.new("Color", "FLOAT_COLOR", "CORNER")
        uvs = [c for f in (g.get("uv") or []) for c in f]
        cols = [c for f in g["col"] for c in f]
        for loop in me.loops:          # from_pydata keeps faces and their corners in order
            r, gr, b = cols[loop.index]
            col.data[loop.index].color = (r, gr, b, 1.0)
            if uv is not None:
                uv.data[loop.index].uv = uvs[loop.index]
        me.update()
        ob = bpy.data.objects.new(f"g{g['id']}", me)
        bpy.context.scene.collection.objects.link(ob)
        n = len(g["faces"])
        if g["target"] < n:
            mod = ob.modifiers.new("Decimate", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = max(0.001, g["target"] / n)
            mod.use_collapse_triangulate = True
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        m = ev.to_mesh()
        m.calc_loop_triangles()
        ecol = m.color_attributes.get("Color")
        euv = m.uv_layers.get("UV") if uv is not None else None
        tris, tuv, tcol = [], [], []
        for t in m.loop_triangles:
            tris.append([list(m.vertices[v].co) for v in t.vertices])
            tcol.append([list(ecol.data[li].color)[:3] for li in t.loops])
            if euv is not None:
                tuv.append([list(euv.data[li].uv) for li in t.loops])
        ev.to_mesh_clear()
        out.append({"id": g["id"], "tris": tris, "col": tcol, "uv": tuv if euv is not None else None})
    Path(job["out"]).write_text(json.dumps({"groups": out}))
    log(f"decimated {len(out)} groups -> {job['out']}")


def main():
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    {"convert": convert, "decimate": decimate}[job["mode"]](job)


main()

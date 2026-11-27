"""Blender side of `python -m fs7.preview.rigs build` (docs/RIGS.md).

    blender -b --factory-startup -P tools/blender/rig_proxy.py -- job.json

Opens a T094 Blender starter (FF7's skeleton, animations and mesh), removes
the editable meshes (keeps the ref_* reference layer, the bone nodes, the
armature and every animation) and puts the job's proxy geometry on the
bones, the way a modeller would by hand:

* battle models and summon creatures: one mesh object `boneNN_mesh` per
  bone, parented to the `boneNN` empty, its vertices in that bone's frame;
* field models: one mesh object per bone, skinned to the armature with a
  single vertex group `boneNN` at weight 1 (FF7 skins rigidly), its
  vertices at the bind pose.

The job (written by fs7.preview.rigs) gives per bone the triangles in glTF
coordinates (Y up, metres; bone frame for battle, model space at the bind
pose for field) and a linear RGB colour per corner. The starter's own
vertex-colour material is reused, so Blender's default glTF export writes
COLOR_0. Then exports a .glb with the defaults, the scene set to the model's
frame rate first (15 fps battle and summon, 30 field) so the export keeps
FF7's keys and frame counts. Runs on the Blender 5.2
Python API with nothing beyond it.
"""

import json
import sys

import bpy


def log(*a):
    print("rig_proxy:", *a, flush=True)


def to_blender(p):
    """glTF (x, y, z), Y up -> Blender (x, -z, y), Z up (what the glTF importer does)."""
    return (p[0], -p[2], p[1])


def base(name):
    head, dot, tail = name.rpartition(".")
    return head if dot and tail.isdigit() and len(tail) == 3 else name


def colour_material(kind):
    want = "vertex colour" if kind == "field" else "ff7_color"
    mat = bpy.data.materials.get(want)
    if mat is None:          # a starter whose original has no untextured polygon: make the importer's setup
        mat = bpy.data.materials.new(want)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Color"
        nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_mesh(name, tris, colours, mat):
    verts, faces = [], []
    for t in tris:
        faces.append([len(verts), len(verts) + 1, len(verts) + 2])
        verts += [to_blender(p) for p in t]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    attr = me.color_attributes.new("Color", "FLOAT_COLOR", "CORNER")
    flat = [c for tri in colours for c in tri]
    for loop in me.loops:
        r, g, b = flat[loop.vertex_index]
        attr.data[loop.index].color = (r, g, b, 1.0)
    me.materials.append(mat)
    me.validate(clean_customdata=False)
    me.update()
    return me


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # at the model's own rate every FF7 frame is a Blender frame, so the export's
    # sampling gives back FF7's keys and frame counts (24 fps would resample them)
    bpy.context.scene.render.fps = int(job["fps"])
    bpy.context.scene.render.fps_base = 1.0
    bpy.ops.import_scene.gltf(filepath=job["starter"])
    kind = job["kind"]
    mat = colour_material(kind)
    removed = 0
    for o in list(bpy.data.objects):
        n = base(o.name)
        if o.type != "MESH" or n.lower().startswith("ref_") or o.parent is None:
            continue
        if kind != "field" and job.get("keep_weapon") and n.startswith("weapon"):
            continue
        bpy.data.objects.remove(o, do_unlink=True)
        removed += 1
    scene_coll = bpy.context.scene.collection
    made = 0
    if kind == "field":
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        for bone, part in sorted(job["bones"].items(), key=lambda kv: int(kv[0])):
            name = f"proxy_bone{int(bone):02d}"
            ob = bpy.data.objects.new(name, make_mesh(name, part["tris"], part["colours"], mat))
            scene_coll.objects.link(ob)
            ob.parent = arm
            vg = ob.vertex_groups.new(name=f"bone{int(bone):02d}")
            vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
            mod = ob.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
            made += 1
    else:
        empties = {base(o.name): o for o in bpy.data.objects if o.type == "EMPTY"}
        for bone, part in sorted(job["bones"].items(), key=lambda kv: int(kv[0])):
            joint = f"bone{int(bone):02d}"
            name = f"{joint}_mesh"
            ob = bpy.data.objects.new(name, make_mesh(name, part["tris"], part["colours"], mat))
            scene_coll.objects.link(ob)
            ob.parent = empties[joint]
            ob.matrix_parent_inverse.identity()
            ob.matrix_basis.identity()
            made += 1
    log(f"removed {removed} meshes, made {made} proxy meshes")
    bpy.ops.export_scene.gltf(filepath=job["out"], export_format="GLB")
    log("wrote", job["out"])


main()

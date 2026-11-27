"""Pose a rigged cast model and export it for previs (T191).

    blender -b -P pose.py -- rigged.blend poses.json out.glb

poses.json: {"name": {"bone": [[ax, ay, az, degrees], ...], ..., "_drop": metres}, ...}: each
bone turns about world axes (x right, y back, z up) in the listed order, parents before
children; "_drop" lowers the hips (kneeling). Each pose becomes a one-frame action, so a previs
actor plays it with `anim = "name"`.
"""
import json
import math
import sys

import bpy
import mathutils

a = sys.argv[sys.argv.index("--") + 1:]
src, poses_json, out = a[:3]
bpy.ops.wm.open_mainfile(filepath=src)
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
poses = json.loads(open(poses_json).read())
ORDER = ["hips", "spine", "chest", "neck", "head", "shoulder.L", "upper_arm.L", "forearm.L", "hand.L",
         "shoulder.R", "upper_arm.R", "forearm.R", "hand.R", "thigh.L", "shin.L", "foot.L",
         "thigh.R", "shin.R", "foot.R"]
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="POSE")
rig.animation_data_create()
rig.animation_data.use_nla = False      # finished poses' tracks must not drive the next pose
for name, pose in poses.items():
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    bpy.context.view_layer.update()
    for bname in ORDER:
        if bname not in pose:
            continue
        pb = rig.pose.bones[bname]
        for ax, ay, az, deg in pose[bname]:
            # a world-space turn about the bone's head, written into its local rotation
            world = rig.matrix_world @ pb.matrix
            q = mathutils.Quaternion(mathutils.Vector((ax, ay, az)).normalized(), math.radians(deg))
            loc = world.to_translation()
            new = mathutils.Matrix.Translation(loc) @ q.to_matrix().to_4x4() @ mathutils.Matrix.Translation(-loc) @ world
            pb.matrix = rig.matrix_world.inverted() @ new
            bpy.context.view_layer.update()
    if "_drop" in pose:
        hips = rig.pose.bones["hips"]
        world = rig.matrix_world @ hips.matrix
        hips.matrix = rig.matrix_world.inverted() @ (mathutils.Matrix.Translation((0, 0, -pose["_drop"])) @ world)
        bpy.context.view_layer.update()
    act = bpy.data.actions.new(name)
    rig.animation_data.action = act
    for pb in rig.pose.bones:
        for f in (1, 2):
            pb.keyframe_insert("rotation_quaternion", frame=f)
            pb.keyframe_insert("location", frame=f)
    track = rig.animation_data.nla_tracks.new()
    track.name = name
    track.strips.new(name, 1, act)
    rig.animation_data.action = None
rig.animation_data.use_nla = True
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.wm.save_as_mainfile(filepath=out.rsplit(".", 1)[0] + ".blend")
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animations=True,
                          export_animation_mode="NLA_TRACKS", export_yup=True)
print("posed", out, list(poses))

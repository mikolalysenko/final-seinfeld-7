"""Rig a generated A-pose cast model (T191): a humanoid armature placed from the mesh itself,
bound with Blender's automatic weights, saved with a test pose.

    blender -b -P rig.py -- in.blend out.blend [--faces 80000]

Joints come from the A-pose geometry: the height fractions of an adult figure for the hips,
spine, chest, neck and head; the arms from the vertices beyond the torso's width (the shoulder
where they leave it, the wrist at the far end, the elbow halfway); the legs from each side's
lower half (knee halfway, ankle near the floor).
"""
import sys

import bmesh
import bpy
import mathutils
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
src, out = a[:2]
faces = int(a[a.index("--faces") + 1]) if "--faces" in a else 0     # 0: keep (decimating splits UV seams into cracks)
bpy.ops.wm.open_mainfile(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
for o in meshes:
    n = len(o.data.polygons)
    if faces and n > faces * len(o.data.polygons) / sum(len(m.data.polygons) for m in meshes):
        d = o.modifiers.new("decimate", "DECIMATE")
        d.ratio = faces / sum(len(m.data.polygons) for m in meshes)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier=d.name)
V = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in meshes])
lo, hi = V.min(0), V.max(0)
H = hi[2] - lo[2]
z = lambda f: lo[2] + f * H
cx = np.median(V[:, 0])
cy = np.median(V[(V[:, 2] > z(.45)) & (V[:, 2] < z(.6)), 1])
# the torso's half width at the chest, from the band where the arms hang free
band = V[(V[:, 2] > z(.5)) & (V[:, 2] < z(.6))]
xs = np.sort(np.abs(band[:, 0] - cx))
torso = np.percentile(np.abs(band[:, 0] - cx), 55)


def arm(side):
    pts = V[(np.sign(V[:, 0] - cx) == side) & (np.abs(V[:, 0] - cx) > torso * 1.05) & (V[:, 2] > z(.35)) & (V[:, 2] < z(.84))]
    far = pts[np.argmax(np.abs(pts[:, 0] - cx) * 0.3 - pts[:, 2])]          # the hand: out and low
    wrist = pts[(np.linalg.norm(pts - far, axis=1) < .06 * H)].mean(0)
    sh = np.array([cx + side * torso * 0.95, cy, z(.815)])
    elbow = (sh + wrist) / 2 + np.array([0, 0.02 * H, 0])
    hand = wrist + (wrist - elbow) / np.linalg.norm(wrist - elbow) * .08 * H
    return sh, elbow, wrist, hand


def leg(side):
    pts = V[(np.sign(V[:, 0] - cx) == side) & (V[:, 2] < z(.48))]
    hip = np.array([np.median(pts[pts[:, 2] > z(.4), 0]), cy, z(.5)])
    ankle = np.array([np.median(pts[pts[:, 2] < z(.1), 0]), np.median(pts[pts[:, 2] < z(.1), 1]), z(.045)])
    knee = (hip + ankle) / 2 + np.array([0, -.01 * H, 0])
    toe = ankle + np.array([0, -.08 * H, -.035 * H])
    return hip, knee, ankle, toe


bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
rig = bpy.context.object
rig.name = "rig"
eb = rig.data.edit_bones
eb.remove(eb[0])


def bone(name, head, tail, parent=None, connect=False):
    b = eb.new(name)
    b.head, b.tail = mathutils.Vector(head), mathutils.Vector(tail)
    if parent:
        b.parent = eb[parent]
        b.use_connect = connect
    return b


P = lambda f: np.array([cx, cy, z(f)])
bone("hips", P(.47), P(.53))
bone("spine", P(.53), P(.64), "hips", True)
bone("chest", P(.64), P(.79), "spine", True)
bone("neck", P(.79), P(.85), "chest", True)
bone("head", P(.85), P(.99), "neck", True)
for side, s in ((1, "L"), (-1, "R")):
    sh, el, wr, hd = arm(side)
    bone(f"shoulder.{s}", P(.77) + np.array([side * .02 * H, 0, 0]), sh, "chest")
    bone(f"upper_arm.{s}", sh, el, f"shoulder.{s}", True)
    bone(f"forearm.{s}", el, wr, f"upper_arm.{s}", True)
    bone(f"hand.{s}", wr, hd, f"forearm.{s}", True)
    hp, kn, an, to = leg(side)
    bone(f"thigh.{s}", hp, kn, "hips")
    bone(f"shin.{s}", kn, an, f"thigh.{s}", True)
    bone(f"foot.{s}", an, to, f"shin.{s}", True)
bpy.ops.object.mode_set(mode="OBJECT")
# bind: inverse-distance weights to each bone's segment (Blender's heat weighting fails on
# generated meshes: they aren't manifold). The head part follows the head and neck only, so long
# hair doesn't pick up the arms.
segs = [(b.name, np.array(b.head_local), np.array(b.tail_local)) for b in rig.data.bones]
HEADONLY = {"head", "neck", "chest"}
for o in meshes:
    allowed = [sg for sg in segs if (o.name != "head" or sg[0] in HEADONLY)]
    P_ = np.array([o.matrix_world @ v.co for v in o.data.vertices])
    d = np.empty((len(P_), len(allowed)))
    for i, (_, a0, b0) in enumerate(allowed):
        ab = b0 - a0
        t = np.clip(((P_ - a0) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        d[:, i] = np.linalg.norm(P_ - (a0 + t[:, None] * ab), axis=1)
    w = 1.0 / np.maximum(d, 1e-3) ** 5
    top = np.argsort(-w, 1)[:, :4]
    groups = {name: o.vertex_groups.new(name=name) for name, _, _ in allowed}
    for vi in range(len(P_)):
        ws = w[vi, top[vi]]
        ws = ws / ws.sum()
        for k, wk in zip(top[vi], ws):
            if wk > 0.01:
                groups[allowed[k][0]].add([vi], float(wk), "REPLACE")
    o.parent = rig
    mod = o.modifiers.new("rig", "ARMATURE")
    mod.object = rig
unweighted = sum(1 for o in meshes for v in o.data.vertices if not v.groups)
# a test pose: arms raised in a wave, head tilted, a knee bent
pb = rig.pose.bones
from math import radians
pb["upper_arm.L"].rotation_mode = pb["forearm.L"].rotation_mode = "XYZ"
pb["upper_arm.L"].rotation_euler = (0, radians(-70), 0)
pb["forearm.L"].rotation_euler = (radians(-60), 0, 0)
pb["head"].rotation_mode = "XYZ"
pb["head"].rotation_euler = (0, radians(15), 0)
pb["thigh.R"].rotation_mode = "XYZ"
pb["thigh.R"].rotation_euler = (radians(40), 0, 0)
pb["shin.R"].rotation_mode = "XYZ"
pb["shin.R"].rotation_euler = (radians(-60), 0, 0)
bpy.ops.wm.save_as_mainfile(filepath=out)
print("rigged", out, "bones", len(rig.data.bones), "faces", sum(len(o.data.polygons) for o in meshes),
      "unweighted verts", unweighted)

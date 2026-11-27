"""Project the clean reference image onto the front of a generated model's head (T191).

The texture painter rebuilds the face from small synthesized views, so it comes out soft and
blotchy (a dark band under the nose, specks on the cheeks). The model is generated aligned with
the reference's front view, so the reference itself can be projected straight onto the
front-facing surfaces above the shoulders and mixed over the painted texture.

    blender -b --factory-startup -P face_project.py -- model.glb reference.png out.blend [--from 0.80]
"""
import sys

import bpy
import mathutils
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
glb, ref, out = args[:3]
frac = float(args[args.index("--from") + 1]) if "--from" in args else 0.80

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
img = bpy.data.images.load(ref)
w, h = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
alpha = px[..., 3] > 0.5 if px[..., 3].min() < 0.99 else (np.abs(px[..., :3] - px[2, 2, :3]).sum(-1) > 0.08)
ys, xs = np.nonzero(alpha)
u0, u1 = xs.min() / w, (xs.max() + 1) / w          # image rows run bottom-up in Blender's pixels
v0, v1 = ys.min() / h, (ys.max() + 1) / h

pts = np.array([o.matrix_world @ mathutils.Vector(c) for o in meshes for c in o.bound_box])
lo, hi = pts.min(0), pts.max(0)
up = 2 if (hi - lo)[2] >= (hi - lo)[1] else 1      # Z up after import, unless the model came in Y-up
fwd = 1 if up == 2 else 2                          # the front faces -Y (or +Z for a Y-up model)
sign = -1.0 if up == 2 else 1.0
neck = lo[up] + frac * (hi[up] - lo[up])

# register the model's front silhouette on the reference's: splat the vertices into a grid
# (dense meshes: a vertex per few pixels), then search scale and offset for the best overlap
G = 256
allv = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in meshes])
span = max(hi[0] - lo[0], hi[up] - lo[up])
def raster(xy):
    g = np.zeros((G, G), bool)
    ij = np.clip((xy * (G - 1)).astype(int), 0, G - 1)
    g[ij[:, 1], ij[:, 0]] = True
    for _ in range(2):                                   # close the gaps between splats
        g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)
    return g
# model silhouette in [0,1]^2 of the reference image frame, given an affine guess
ref_g = np.zeros((G, G), bool)
ry, rx = np.nonzero(alpha)
ref_g[(ry * (G - 1) // max(h - 1, 1)), (rx * (G - 1) // max(w - 1, 1))] = True
for _ in range(1):
    ref_g = ref_g | np.roll(ref_g, 1, 0) | np.roll(ref_g, 1, 1)
s0 = np.array([(allv[:, 0] - lo[0]) / (hi[0] - lo[0]), (allv[:, up] - lo[up]) / (hi[up] - lo[up])]).T
def place(sx, sy, dx, dy):
    return np.c_[u0 + dx + s0[:, 0] * (u1 - u0) * sx, v0 + dy + s0[:, 1] * (v1 - v0) * sy]
best = (-1.0, 1, 1, 0, 0)
for sx in np.linspace(.9, 1.1, 9):
    for sy in np.linspace(.9, 1.1, 9):
        for dx in np.linspace(-.04, .04, 9):
            for dy in np.linspace(-.04, .04, 9):
                m = raster(place(sx, sy, dx, dy))
                iou = (m & ref_g).sum() / max((m | ref_g).sum(), 1)
                if iou > best[0]:
                    best = (iou, sx, sy, dx, dy)
iou, SX, SY, DX, DY = best
print("silhouette fit: IoU %.3f scale %.3f %.3f offset %.3f %.3f" % best)

for o in meshes:
    me = o.data
    uv = me.uv_layers.new(name="reference")
    mask = me.color_attributes.new(name="reference_mask", type="FLOAT_COLOR", domain="CORNER")
    mw = o.matrix_world
    nm = mw.to_3x3().inverted().transposed()
    for poly in me.polygons:
        n = (nm @ poly.normal).normalized()
        facing = max(0.0, sign * n[fwd])
        for li in poly.loop_indices:
            co = mw @ me.vertices[me.loops[li].vertex_index].co
            s = (co[0] - lo[0]) / (hi[0] - lo[0])
            t = (co[up] - lo[up]) / (hi[up] - lo[up])
            uv.data[li].uv = (u0 + DX + s * (u1 - u0) * SX, v0 + DY + t * (v1 - v0) * SY)
            head = min(1.0, max(0.0, (co[up] - neck) / (0.03 * (hi[up] - lo[up]))))
            f = min(1.0, max(0.0, (facing - 0.55) / 0.15)) * head      # hard: blending two faces ghosts
            mask.data[li].color = (f, f, f, 1.0)
    for slot in o.material_slots:
        m = slot.material
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        base = bsdf.inputs["Base Color"].links[0].from_socket if bsdf.inputs["Base Color"].links else None
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img
        uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "reference"
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        att = nt.nodes.new("ShaderNodeVertexColor"); att.layer_name = "reference_mask"
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        nt.links.new(att.outputs["Color"], mix.inputs["Factor"])
        if base is not None:
            nt.links.new(base, mix.inputs["A"])
        nt.links.new(tex.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
img.pack()
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out, "up axis", "ZY"[up == 1], "mask from", round(neck, 3))

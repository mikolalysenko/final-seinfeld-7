"""Put a separately generated, high-detail head on a generated body (T191).

Image-to-3D paints a full-body model's face from small synthesized views, so close-ups come out
soft. Generating the head alone from a crop of the same reference gives a clean face. Both
meshes are framed on their own input's silhouette, so each maps into the reference's pixel
frame through its alpha bounds (the head's via the crop box); the head is cut below the neck,
the body above it, and the two are joined, with depth matched at the neck.

    blender -b --factory-startup -P head_swap.py -- body.glb body_input.png head.glb head_input.png \
        CROP_X0 CROP_Y0 CROP_X1 CROP_Y1 REF_W REF_H NECK_ROW out.blend
(crop box, reference size and the neck row in reference pixels, rows from the top)
    [--hair ROW] [--wings ROW CENTRE HALF] [--neck-down UNITS] [--hair-width F] [--hair-body] [--body-cut ROW] [--uncut-head]
"""
import sys

import bmesh
import bpy
import mathutils
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
body_glb, body_png, head_glb, head_png = a[:4]
cx0, cy0, cx1, cy1, RW, RH, NECK = map(float, a[4:11])
out = a[11]
HAIR = float(a[a.index("--hair") + 1]) if "--hair" in a else None   # row the body's own back hair reaches
# --wings ROW CENTRE HALF: a collar that stands up beside the jaw (Newman's coat). Between the
# neck row and ROW, what lies more than HALF pixels to either side of column CENTRE is collar:
# the body keeps it and the head gives it up, so it doesn't turn with the head.
WINGS = [float(v) for v in a[a.index("--wings") + 1:a.index("--wings") + 4]] if "--wings" in a else None
# --hair-width F: how far out the head's hair below the neck row is kept, in the head's own width above
# it (1.04): hair that spreads over the shoulders wider than the head is cut there as a straight wall.
HAIR_WIDTH = float(a[a.index("--hair-width") + 1]) if "--hair-width" in a else 1.04
# --hair-body: the body keeps its shoulders and its own hair beside the neck under the head's hair,
# instead of giving them up: where the head's curls leave gaps, the body shows instead of nothing.
HAIR_BODY = "--hair-body" in a
UNCUT_HEAD = "--uncut-head" in a
if UNCUT_HEAD and WINGS is not None:
    raise ValueError("--uncut-head cannot be combined with --wings")

bpy.ops.wm.read_factory_settings(use_empty=True)


def load(path, tag):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    o.name = tag
    return o


def alpha_box(png):
    img = bpy.data.images.load(png)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    al = px[..., 3] > 0.5
    ys, xs = np.nonzero(al)
    # Blender's rows run bottom-up: return (x0, x1, top, bottom) as fractions, rows from the top
    return xs.min() / w, (xs.max() + 1) / w, 1 - (ys.max() + 1) / h, 1 - ys.min() / h


def to_ref(o, box, frame):
    """Vertex positions -> reference pixel coords (x right, y down), through the mesh's
    bounds and its input's alpha bounds placed in `frame` (x0, y0, x1, y1) of the reference."""
    v = np.array([vv.co for vv in o.data.vertices])
    lo, hi = v.min(0), v.max(0)
    fx0, fy0, fx1, fy1 = frame
    bx0, bx1, by0, by1 = box
    px = fx0 + (bx0 + (v[:, 0] - lo[0]) / (hi[0] - lo[0]) * (bx1 - bx0)) * (fx1 - fx0)
    py = fy0 + (by0 + (hi[2] - v[:, 2]) / (hi[2] - lo[2]) * (by1 - by0)) * (fy1 - fy0)
    return v, px, py


body = load(body_glb, "body")
head = load(head_glb, "head")
vb, bpx, bpy_ = to_ref(body, alpha_box(body_png), (0, 0, RW, RH))
vh, hpx, hpy = to_ref(head, alpha_box(head_png), (cx0, cy0, cx1, cy1))
# body: pixels -> body units (a linear fit of its own map), so the head lands in body space
kx = np.polyfit(bpx, vb[:, 0], 1)
kz = np.polyfit(bpy_, vb[:, 2], 1)
new = np.c_[np.polyval(kx, hpx), vh[:, 1], np.polyval(kz, hpy)]
scale = abs(kx[0]) / abs((vh[:, 0].max() - vh[:, 0].min()) / (hpx.max() - hpx.min()))
neck_z = np.polyval(kz, NECK)
# depth: the head's neck centre onto the body's, scaled like x
near = lambda v, z: (np.abs(v[:, 2] - z) < 0.02 * (vb[:, 2].max() - vb[:, 2].min()))
by_mid = np.median(vb[near(vb, neck_z), 1])
hy = vh[:, 1] * scale
hy_mid = np.median(hy[near(new, neck_z)]) if near(new, neck_z).any() else np.median(hy)
new[:, 1] = hy - hy_mid + by_mid
for vv, p in zip(head.data.vertices, new):
    vv.co = mathutils.Vector(p)


def cut(o, keep_above, z):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    gone = [f for f in bm.faces if (sum(v.co.z for v in f.verts) / len(f.verts) < z) == keep_above]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(o.data)
    bm.free()


# the neck column: at the neck row the head model's ring of vertices around the face's middle
# (hair hanging beside it is apart from it)
_hv = np.array([v.co for v in head.data.vertices])
_ring = _hv[np.abs(_hv[:, 2] - neck_z) < .03]
mid = float(np.median(_hv[_hv[:, 2] > neck_z, 0]))
_xs = np.sort(_ring[:, 0])
_l = _r = mid
for x in _xs[_xs <= mid][::-1]:
    if _l - x > 0.012:
        break
    _l = x
for x in _xs[_xs >= mid]:
    if x - _r > 0.012:
        break
    _r = x
half = min(max(_r - mid, mid - _l), 0.34 * (_hv[:, 0].max() - _hv[:, 0].min())) + 0.006
neck_y = float(np.median(_ring[:, 1])) if len(_ring) else 0.0
_top = _hv[_hv[:, 2] > neck_z + 0.03]
head_half = float(np.percentile(np.abs(_top[:, 0] - mid), 99.5))      # the head and its hair, not the shoulders below
# the head brings its own neck: it runs on NECK_DOWN below the row, over the body's stump, whose
# cut rim (bare, unpainted) sits just under the row and is hidden inside it
NECK_DOWN = float(a[a.index("--neck-down") + 1]) if "--neck-down" in a else 0.05


def is_neck(c):
    return neck_z - NECK_DOWN <= c.z < neck_z and abs(c.x - mid) < half * 0.92 and c.y < neck_y + half


if HAIR is not None:
    # the body's own long hair lies on its upper back as a lump. It goes (what stands out
    # behind the plane of the back, from a little under the HAIR row up), and the head's hair,
    # which hangs further down at the back than at the sides, covers where it was
    hair_z = np.polyval(kz, HAIR)
    BACK_DOWN = 0.14
    bv = np.array([v.co for v in body.data.vertices])
    under = bv[(bv[:, 2] < hair_z - 0.2) & (bv[:, 2] > hair_z - 0.34) & (np.abs(bv[:, 0] - mid) < head_half)]
    back_y = float(np.percentile(under[:, 1], 97)) if len(under) > 50 else float(np.percentile(bv[:, 1], 90))
    bm = bmesh.new()
    bm.from_mesh(body.data)
    gone = [f for f in bm.faces if (c := f.calc_center_median()).z > hair_z - BACK_DOWN and c.y > back_y + 0.012
            and abs(c.x - mid) < head_half * 1.3]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(body.data)
    bm.free()
# Authored reconstruction needs the uncut curls, before rectangular trimming.
if not UNCUT_HEAD:
    if HAIR is None:
        # the head keeps above the neck row, and its neck a little below
        bm = bmesh.new()
        bm.from_mesh(head.data)
        gone = [f for f in bm.faces if (c := f.calc_center_median()).z < neck_z and not is_neck(c)]
        bmesh.ops.delete(bm, geom=gone, context="FACES")
        bm.to_mesh(head.data)
        bm.free()
    else:
        # ...and its hair to the HAIR row: what lies behind the neck, and what hangs beside it (the
        # collar and the chest between the hair's two sides are the body's)
        bm = bmesh.new()
        bm.from_mesh(head.data)
        gone = []
        for f in bm.faces:
            c = f.calc_center_median()
            if c.z >= neck_z:
                continue
            behind = c.y > neck_y + .02
            hair = (c.z > hair_z - (BACK_DOWN if behind else 0.0) and (behind or abs(c.x - mid) > half)
                    and abs(c.x - mid) < head_half * HAIR_WIDTH)
            if not hair and not is_neck(c):
                gone.append(f)
        bmesh.ops.delete(bm, geom=gone, context="FACES")
        bm.to_mesh(head.data)
        bm.free()
# --body-cut ROW: the body is cut at ROW instead of the neck row (the head is still placed and cut by
# the neck row): a body whose own chin hangs below the head's shows it as a wide skin bib under the jaw
# (Jerry); cut lower, the neck plug (rig.py) fills between the jaw and the collar
BODY_CUT = float(a[a.index("--body-cut") + 1]) if "--body-cut" in a else None
body_top = (neck_z if BODY_CUT is None else np.polyval(kz, BODY_CUT)) - 0.008 * (vb[:, 2].max() - vb[:, 2].min())
if WINGS is None and HAIR is not None:
    # the body keeps below the neck row, and between it and the HAIR row only its neck and
    # collar: the lumps of its own hair beside the neck go (the head's hair hangs there now)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    gone = [f for f in bm.faces if (c := f.calc_center_median()).z > body_top or
            (not HAIR_BODY and c.z > hair_z and half < abs(c.x - mid) < head_half * 1.04)]   # under the hair, never the arms
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(body.data)
    bm.free()
elif WINGS is None:
    cut(body, False, body_top)   # the body keeps below, a little overlap
else:
    wing_z, wing_x, wing_half = np.polyval(kz, WINGS[0]), np.polyval(kx, WINGS[1]), abs(kx[0]) * WINGS[2]
    for o, is_head in ((head, True), (body, False)):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        gone = []
        for f in bm.faces:
            c = f.calc_center_median()
            # the body's collar starts a little outside the head's jaw: the body's own (blurred)
            # cheeks between the two would show as skin-coloured slivers on the collar
            collar = c.z < wing_z and abs(c.x - wing_x) > wing_half * (1.0 if is_head else 1.1)
            if (is_head and collar) or (not is_head and c.z > body_top and not collar):
                gone.append(f)
        bmesh.ops.delete(bm, geom=gone, context="FACES")
        bm.to_mesh(o.data)
        bm.free()
for o in (body, head):
    for p in o.data.polygons:
        p.use_smooth = True
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out, "head scale %.3f" % scale, "neck z %.3f" % neck_z)

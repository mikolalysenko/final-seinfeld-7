"""Rig a generated A-pose cast model for the movies (docs/FMV.md "Cine").

    blender -b --factory-startup -P tools/cine/rig.py -- model.blend out.blend
        [--head NAME=other.blend ...] [--primary NAME] [--config rig.json] [--debug prefix] [--voxel 0.014]

(`model` may also be a body .glb straight from image-to-3D, for blocking before the head swap.)
`model.blend` holds two unrigged meshes, `body` and `head` (tools/cast3d/head_swap.py): 2 units
tall, z up, facing -y, in a T-pose (an A-pose's sleeves come out fused to the ribs). The result is one armature (`rig`) with the body and every
head variant skinned to it (`head.<NAME>`; `--head serene=susan-serene.blend` takes that file's
`head`). A shot shows one head at a time, which is how a face changes expression.

Skeleton. The joints come from the mesh in slices. Walking in from each fingertip, the arm
ends where a slice suddenly reaches down the ribs (the armpit); the wrist is the arm's thinnest
slice in its outer part. Walking down the trunk, the crotch is where it splits in two. `--config` overrides any landmark by name (the `landmarks` this prints), for
the models where a coat or a bag fools the slices.

Skin. Generated meshes are not manifold (Blender's bone-heat weighting gives up on them) and
inverse-distance weights bleed an arm's motion into the ribs next to it. So the weights are
solved on a proxy: the model voxel-remeshed into one clean closed surface, bone heat on that,
then carried back to the real vertices from the nearest proxy vertices. A head follows only
the head, neck and chest bones by height, so a face stays rigid and long hair stays put.
"""
import json
import math
import sys

import bmesh
import bpy
import mathutils
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
src, out = a[:2]


def opt(name, default=None):
    return a[a.index(name) + 1] if name in a else default


heads = [a[i + 1].split("=", 1) for i, v in enumerate(a) if v == "--head"]
primary = opt("--primary", "base")
config = json.loads(open(opt("--config")).read()) if opt("--config") else {}
continuous = config.get("continuous_weights")
if continuous:
    import runpy
    from pathlib import Path
    weight_ops = runpy.run_path(str(Path(__file__).with_name("skin_weights.py")))
debug = opt("--debug")
VOXEL = float(opt("--voxel", config.get("voxel", 0.014)))

if not src.endswith(".glb"):
    bpy.ops.wm.open_mainfile(filepath=src)
scene = bpy.context.scene
if src.endswith(".glb"):
    # a body straight from image-to-3D (no head swap yet): good enough to pose and block with
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=src)
    ms = [o for o in scene.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in ms:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ms[0]
    if len(ms) > 1:
        bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    body.parent = None
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    body.name = "body"
    for o in [o for o in scene.objects if o is not body]:
        bpy.data.objects.remove(o, do_unlink=True)
    head_objs = {}
else:
    body = bpy.data.objects["body"]
    head0 = bpy.data.objects["head"]
    head0.name = f"head.{primary}"
    head_objs = {primary: head0}
for name, path in heads:
    with bpy.data.libraries.load(path) as (frm, to):
        to.objects = [n for n in frm.objects if n == "head"]
    o = to.objects[0]
    scene.collection.objects.link(o)
    o.name = f"head.{name}"
    o.parent = None
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    o.vertex_groups.clear()
    head_objs[name] = o
for o in [body, *head_objs.values()]:
    o.parent = None
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    o.vertex_groups.clear()
    for p in o.data.polygons:
        p.use_smooth = True


def verts(o):
    n = len(o.data.vertices)
    v = np.empty(n * 3, np.float32)
    o.data.vertices.foreach_get("co", v)
    v = v.reshape(n, 3).astype(np.float64)
    m = np.array(o.matrix_world)
    return v @ m[:3, :3].T + m[:3, 3]


B = verts(body)
allv = np.concatenate([B, *[verts(o) for o in list(head_objs.values())[:1]]])
lo, hi = allv.min(0), allv.max(0)
H = hi[2] - lo[2]
cx = float(np.median(B[:, 0]))


def zf(f):
    return lo[2] + f * H


# ---- landmarks from slices ----------------------------------------------------
STEP = 0.008 * H
GAP = 0.012 * H
L = dict(config.get("landmarks", {}))      # name -> [x, y, z]; the config wins


def put(name, p):
    if name not in L:
        L[name] = [float(v) for v in p]
    return np.array(L[name], float)


# the arms: in a T-pose everything far from the middle is arm, and it is thin
far = B[np.abs(B[:, 0] - cx) > 0.3 * H]
if len(far) < 100 or np.ptp(far[:, 2]) > 0.25 * H:
    raise SystemExit("rig: the model is not in a T-pose (arms out level to the sides)")
arm_z = float(np.median(far[:, 2]))
upper = B[B[:, 2] > arm_z - 0.3 * H]
arm = {}
for side in (+1, -1):
    track = []                      # from the fingertip in: (x, centroid, thickness)
    x = side * float(np.max(side * (upper[:, 0] - cx))) + cx
    while side * (x - cx) > 0.02 * H:
        slab = upper[np.abs(upper[:, 0] - x) < STEP * 0.75]
        if len(slab) >= 6:
            # the armpit: the underside, level along the arm, drops away down the ribs
            if track and slab[:, 2].min() < arm_z - 0.16 * H:
                break
            track.append((x, slab.mean(0), float(np.ptp(slab[:, 1]) + np.ptp(slab[:, 2]))))
        x -= side * STEP
    arm[side] = track[::-1]         # armpit first

body_top = float(B[:, 2].max()) if head_objs else arm_z + 0.075 * H    # no head mesh: the neck sits above the arms
cy_chest = float(np.median(B[(B[:, 2] > arm_z - 0.14 * H) & (B[:, 2] < arm_z - 0.02 * H) & (np.abs(B[:, 0] - cx) < 0.06 * H), 1]))
head_pivot = put("head", [cx, cy_chest, body_top - 0.025 * H])
neck = put("neck", [cx, cy_chest, head_pivot[2] - 0.06 * H])
head_top = put("head_top", [cx, cy_chest, hi[2]])
torso_half = min(abs(arm[s][0][0] - cx) for s in (1, -1))

# the crotch: the highest slice of the trunk that is two pieces, apart at the middle
trunk = B[np.abs(B[:, 0] - cx) < torso_half * 1.1]


def segments(z):
    pts = trunk[np.abs(trunk[:, 2] - z) < STEP * 0.75]
    if len(pts) < 8:
        return []
    order = np.argsort(pts[:, 0])
    xs = pts[order, 0]
    cuts = np.nonzero(np.diff(xs) > GAP)[0]
    out, start = [], 0
    for c in [*cuts, len(xs) - 1]:
        p = pts[order[start:c + 1]]
        if len(p) >= 4:
            out.append((float(p[:, 0].min()), float(p[:, 0].max()), p.mean(0)))
        start = c + 1
    return out


crotch = None
for z in np.arange(arm_z - 0.2 * H, lo[2] + 0.1 * H, -STEP):
    big = [s for s in segments(z) if s[1] - s[0] > 0.03 * H]
    if len(big) == 2 and big[0][1] < cx + 0.03 * H and big[1][0] > cx - 0.03 * H:
        crotch = (z, big)
        break
neck_f = (neck[2] - lo[2]) / H
if crotch and (crotch[0] - lo[2]) / H > 0.3:
    hip_z = crotch[0] + 0.035 * H
    leg_x = {+1: float(crotch[1][1][2][0]), -1: float(crotch[1][0][2][0])}
else:                             # a coat or a skirt hides the legs: an adult's proportions
    hip_z = zf(float(config.get("hip_height", 0.56 * neck_f)))    # "hip_height": the hip joints, as a fraction of the height
    leg_x = {+1: cx + torso_half * 0.5, -1: cx - torso_half * 0.5}
cy_hip = float(np.median(trunk[np.abs(trunk[:, 2] - hip_z) < 0.04 * H, 1]))
hips = put("hips", [cx, cy_hip, hip_z + 0.02 * H])
spine = put("spine", hips + (neck - hips) * 0.28)
chest = put("chest", hips + (neck - hips) * 0.58)

joints = {}
for side, s in ((+1, "L"), (-1, "R")):
    track = arm[side]
    if len(track) < 20:
        raise SystemExit(f"rig: no {s} arm found ({len(track)} slices)")
    pts = np.array([t[1] for t in track])
    thick = np.array([t[2] for t in track])
    n = len(track)
    lo_i, hi_i = int(n * 0.6), int(n * 0.9)
    wi = lo_i + int(np.argmin(thick[lo_i:hi_i]))
    shoulder = put(f"shoulder.{s}", pts[0] + np.array([-side * 0.02 * H, 0, 0.01 * H]))
    wrist = put(f"wrist.{s}", pts[wi])
    elbow = put(f"elbow.{s}", pts[int(wi * 0.5)] + np.array([0, 0.006 * H, 0]))
    tip = put(f"fingertip.{s}", pts[-1] + np.array([side * 0.008 * H, 0, 0]))
    knuckle = put(f"knuckle.{s}", wrist + (tip - wrist) * 0.45)
    clav = put(f"clavicle.{s}", [cx + side * 0.03 * H, cy_chest, shoulder[2] - 0.025 * H])
    hip = put(f"hip.{s}", [leg_x[side], hips[1], hip_z])
    low = trunk[(np.sign(trunk[:, 0] - cx) == side) & (trunk[:, 2] < zf(.11)) & (trunk[:, 2] > zf(.05))]
    if len(low):
        # the shin above the shoe, not the shoe (its toe would pull the ankle forward)
        ax, ay = float(np.median(low[:, 0])), float(np.percentile(low[:, 1], 70))
    else:
        ax, ay = leg_x[side], hips[1]
    ankle = put(f"ankle.{s}", [ax, ay, zf(.05)])
    knee = put(f"knee.{s}", (hip + ankle) / 2 + np.array([0, -0.012 * H, 0]))
    toe = put(f"toe.{s}", ankle + np.array([0, -0.09 * H, -0.035 * H]))
    joints[s] = (clav, shoulder, elbow, wrist, knuckle, tip, hip, knee, ankle, toe)

# ---- the armature ---------------------------------------------------------------
bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
rig = bpy.context.object
rig.name = "rig"
rig.data.name = "rig"
eb = rig.data.edit_bones
eb.remove(eb[0])


def bone(name, head, tail, parent=None, connect=False):
    b = eb.new(name)
    b.head, b.tail = mathutils.Vector(head), mathutils.Vector(tail)
    b.roll = 0.0
    if parent:
        b.parent = eb[parent]
        b.use_connect = connect
    return b


bone("hips", hips - np.array([0, 0, 0.05 * H]), spine)
bone("spine", spine, chest, "hips", True)
bone("chest", chest, neck, "spine", True)
bone("neck", neck, head_pivot, "chest", True)
bone("head", head_pivot, [head_pivot[0], head_pivot[1], head_top[2]], "neck", True)
for s in ("L", "R"):
    clav, sh, el, wr, kn, tip, hip, knee, ankle, toe = joints[s]
    bone(f"shoulder.{s}", clav, sh, "chest")
    bone(f"upper_arm.{s}", sh, el, f"shoulder.{s}", True)
    bone(f"forearm.{s}", el, wr, f"upper_arm.{s}", True)
    bone(f"hand.{s}", wr, kn, f"forearm.{s}", True)
    bone(f"fingers.{s}", kn, tip, f"hand.{s}", True)
    bone(f"thigh.{s}", hip, knee, "hips")
    bone(f"shin.{s}", knee, ankle, f"thigh.{s}", True)
    bone(f"foot.{s}", ankle, toe, f"shin.{s}", True)
bpy.ops.object.mode_set(mode="OBJECT")
BONES = [b.name for b in rig.data.bones]

# ---- the proxy and its weights ----------------------------------------------------


def copy_of(o, name):
    c = o.copy()
    c.data = o.data.copy()
    c.name = name
    scene.collection.objects.link(c)
    return c


bpy.ops.object.select_all(action="DESELECT")
parts = [copy_of(body, "proxy")] + [copy_of(o, "proxy head") for o in list(head_objs.values())[:1]]
for p in parts:
    p.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
if len(parts) > 1:
    bpy.ops.object.join()
proxy = bpy.context.view_layer.objects.active
for slot in range(len(proxy.material_slots)):
    proxy.active_material_index = 0
    bpy.ops.object.material_slot_remove()
proxy.data.remesh_voxel_size = VOXEL
proxy.data.remesh_voxel_adaptivity = 0.0
bpy.ops.object.voxel_remesh()
# keep the outer surface only: shells inside the model would hide the bones from it
bm = bmesh.new()
bm.from_mesh(proxy.data)
bm.verts.ensure_lookup_table()
seen, comps = set(), []
for v in bm.verts:
    if v.index in seen:
        continue
    stack, comp = [v], []
    seen.add(v.index)
    while stack:
        u = stack.pop()
        comp.append(u)
        for e in u.link_edges:
            w = e.other_vert(u)
            if w.index not in seen:
                seen.add(w.index)
                stack.append(w)
    comps.append(comp)


def extent(comp):
    c = np.array([u.co for u in comp])
    return float(np.prod(np.ptp(c, axis=0) + 1e-6))


comps.sort(key=extent, reverse=True)
for comp in comps[1:]:
    bmesh.ops.delete(bm, geom=comp, context="VERTS")
bm.to_mesh(proxy.data)
bm.free()
bpy.ops.object.select_all(action="DESELECT")
proxy.select_set(True)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type="ARMATURE_AUTO")
PV = verts(proxy)
PW = np.zeros((len(PV), len(BONES)), np.float32)
gi = {g.index: BONES.index(g.name) for g in proxy.vertex_groups if g.name in BONES}
for v in proxy.data.vertices:
    for g in v.groups:
        if g.group in gi:
            PW[v.index, gi[g.group]] = g.weight
unsolved = int((PW.sum(1) < 1e-4).sum())
if unsolved > 0.02 * len(PV):
    raise SystemExit(f"rig: bone heat left {unsolved} of {len(PV)} proxy vertices without weights")
# smooth the proxy weights a little along the surface (voxel faces are stair-stepped)
edges = np.array([e.vertices[:] for e in proxy.data.edges])
for _ in range(int(config.get("smooth", 14))):
    acc = PW.copy()
    cnt = np.ones(len(PV), np.float32)
    np.add.at(acc, edges[:, 0], PW[edges[:, 1]])
    np.add.at(acc, edges[:, 1], PW[edges[:, 0]])
    np.add.at(cnt, edges[:, 0], 1)
    np.add.at(cnt, edges[:, 1], 1)
    PW = acc / cnt[:, None]
good = PW.sum(1) > 1e-4
kd = mathutils.kdtree.KDTree(int(good.sum()))
good_idx = np.nonzero(good)[0]
for k, i in enumerate(good_idx):
    kd.insert(PV[i], k)
kd.balance()


def assign(o, W):
    """Write normalized weights: continuous floats when opted in, legacy four otherwise."""
    if continuous:
        weight_ops["write"](o, W, BONES)
        o.parent = rig
        o.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        mod = o.modifiers.new("rig", "ARMATURE")
        mod.object = rig
        return
    top = np.argsort(-W, 1)[:, :4]
    tw = np.take_along_axis(W, top, 1)
    tw[tw < 0.02] = 0
    tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
    groups = [o.vertex_groups.new(name=n) for n in BONES]
    for b in range(len(BONES)):
        for k in range(4):
            sel = np.nonzero((top[:, k] == b) & (tw[:, k] > 0))[0]
            if not len(sel):
                continue
            # one call per distinct weight would be slow: bucket to 1/64
            q = np.round(tw[sel, k] * 64) / 64
            for val in np.unique(q):
                if val > 0:
                    groups[b].add(sel[q == val].tolist(), float(val), "ADD")
    o.parent = rig
    o.matrix_parent_inverse = mathutils.Matrix.Identity(4)
    mod = o.modifiers.new("rig", "ARMATURE")
    mod.object = rig


def own_legs(points, weights):
    """Trouser legs that touch are one piece in the proxy, so a knee drags the other leg along.
    Each side of the body keeps only its own leg's bones (eased across the middle)."""
    side = np.clip((points[:, 0] - cx) / (0.012 * H), -1, 1)                    # -1 right ... +1 left
    below = np.clip((hips[2] - points[:, 2]) / (0.05 * H), 0, 1)                # only below the hips
    for s_, keep in (("L", (side + 1) / 2), ("R", (1 - side) / 2)):
        for b in ("thigh", "shin", "foot"):
            i = BONES.index(f"{b}.{s_}")
            weights[:, i] *= 1 - below * (1 - keep)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)
    return weights


# The continuous option samples a smooth field across the whole volume. Other
# cast retain the established transfer until their dependent movies are reviewed.
W = np.zeros((len(B), len(BONES)), np.float32)
if continuous:
    W = weight_ops["volume"](B, PV, PW, continuous["spacing"])
else:
    for i, p in enumerate(B):
        acc = np.zeros(len(BONES), np.float32)
        tot = 0.0
        for _, k, d in kd.find_n(p, 8):
            w = 1.0 / max(d, 1e-4) ** 2
            acc += w * PW[good_idx[k]]
            tot += w
        W[i] = acc / tot
W = own_legs(B, W)
if not head_objs:
    # the body carries its own head: rigid above the neck
    hb = BONES.index("head")
    up = np.clip((B[:, 2] - neck[2]) / max(head_pivot[2] - neck[2], 1e-6), 0, 1)
    up = (up * (np.abs(B[:, 0] - cx) < torso_half * 0.7))[:, None]      # not the arms, level with the neck
    rigid = np.zeros_like(W)
    rigid[:, hb] = 1
    W = W * (1 - up) + rigid * up
assign(body, W)
BODY_W = W

# the heads: rigid above the chin, hair below it eased onto the neck and chest by height
bi = {n: i for i, n in enumerate(BONES)}
chin = float(L.get("chin", [0, 0, head_pivot[2] + 0.02 * H])[2])
for name, o in head_objs.items():
    V = verts(o)
    W = np.zeros((len(V), len(BONES)), np.float32)
    z = V[:, 2]
    t_head = np.clip((z - neck[2]) / max(chin - neck[2], 1e-6), 0, 1)
    t_head = t_head * t_head * (3 - 2 * t_head)
    t_chest = np.clip((neck[2] - z) / (0.06 * H), 0, 1)
    W[:, bi["head"]] = t_head
    W[:, bi["chest"]] = (1 - t_head) * t_chest
    W[:, bi["neck"]] = (1 - t_head) * (1 - t_chest)
    if config.get("rigid_heads"):
        # Long hair must travel with the skull rather than stretch to the torso.
        W[:] = 0
        W[:, bi["head"]] = 1
    assign(o, W)
    o.hide_render = o.hide_viewport = name != primary
bpy.data.objects.remove(proxy, do_unlink=True)

# ---- the body's texture: specks and hands --------------------------------------------------------
def despeckle(image):
    """Image-to-3D leaves unpainted texels (white specks) where no view saw the surface. A white
    texel with little white around it takes the colour of its painted neighbours."""
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    rgb = px[..., :3]
    white = (rgb.min(-1) > 0.72) & (rgb.max(-1) - rgb.min(-1) < 0.12)
    k = 4

    def box(a):
        c = np.cumsum(np.cumsum(np.pad(a, ((k + 1, k), (k + 1, k)) + ((0, 0),) * (a.ndim - 2)), 0), 1)
        return c[2 * k + 1:, 2 * k + 1:] - c[:-2 * k - 1, 2 * k + 1:] - c[2 * k + 1:, :-2 * k - 1] + c[:-2 * k - 1, :-2 * k - 1]

    n = float((2 * k + 1) ** 2)
    frac = box(white.astype(np.float32)) / n
    good = (~white).astype(np.float32)
    mean = box(rgb * good[..., None]) / np.maximum(box(good), 1.0)[..., None]
    speck = white & (frac < 0.4)
    rgb[speck] = mean[speck]
    image.pixels.foreach_set(px.reshape(-1))
    image.pack()
    return int(speck.sum())


specks = 0
for slot in body.material_slots:
    m = slot.material
    for node in (m.node_tree.nodes if m and m.node_tree else []):
        if node.type == "TEX_IMAGE" and node.image:
            specks += despeckle(node.image)

def head_image(o):
    for slot in o.material_slots:
        m = slot.material
        for node in (m.node_tree.nodes if m and m.node_tree else []):
            if node.type == "TEX_IMAGE" and node.image:
                return node.image
    return None


def pixels(image):
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


# every head in the first head's tone: the same reference re-drawn with another expression comes
# back a little lighter or darker, which would show when a shot changes heads
if len(head_objs) > 1:
    names = list(head_objs)
    ref = head_image(head_objs[names[0]])
    if ref is not None:
        rp = pixels(ref)[..., :3]
        painted = rp.max(-1) > 0.02
        r_mean, r_std = rp[painted].mean(0), rp[painted].std(0)
        for n in names[1:]:
            img = head_image(head_objs[n])
            if img is None:
                continue
            px = pixels(img)
            rgb = px[..., :3]
            mask = rgb.max(-1) > 0.02
            mean, std = rgb[mask].mean(0), rgb[mask].std(0)
            gain = np.clip(r_std / np.maximum(std, 1e-4), 0.7, 1.4)
            rgb[mask] = np.clip((rgb[mask] - mean) * gain + r_mean, 0, 1)
            img.pixels.foreach_set(px.reshape(-1))
            img.pack()

skin = config.get("skin")            # [r, g, b] 0-1 sRGB: the face's skin tone
if skin and head_objs and config.get("neck_plug"):
    # "neck_plug": radius as a fraction of the height. A plug of skin inside the neck: where the
    # head and the body don't quite meet (seen from below, mostly) the gap shows skin in shadow,
    # not the plate behind. Only for a neck that stands clear of the jaw and the collar.
    lin_skin = [(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92) * 0.8 for c in skin]
    ring = B[(np.abs(B[:, 2] - neck[2]) < 0.012 * H) & (np.abs(B[:, 0] - cx) < 0.14 * H)]
    rx = ry = float(config["neck_plug"]) * H
    cy_ = float(np.median(ring[:, 1])) if len(ring) > 20 else float(neck[1])
    z0, z1 = float(neck[2] - 0.03 * H), float(head_pivot[2] + 0.015 * H)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0)
    for v in bm.verts:
        v.co = mathutils.Vector((cx + v.co.x * rx, cy_ + v.co.y * ry, (z0 + z1) / 2 + v.co.z * (z1 - z0) / 2))
    me = bpy.data.meshes.new("neck plug")
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    mat = bpy.data.materials.new("neck plug")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*lin_skin, 1.0)
    bs.inputs["Roughness"].default_value = 0.7
    me.materials.append(mat)
    plug = bpy.data.objects.new("plug", me)
    scene.collection.objects.link(plug)
    PVp = verts(plug)
    Wp = np.zeros((len(PVp), len(BONES)), np.float32)
    t = np.clip((PVp[:, 2] - neck[2]) / max(head_pivot[2] - neck[2], 1e-6), 0, 1)
    Wp[:, BONES.index("head")] = t
    Wp[:, BONES.index("neck")] = (1 - t) * 0.6
    Wp[:, BONES.index("chest")] = (1 - t) * 0.4
    assign(plug, Wp)

if skin and config.get("tint_hands", True):
    # hands come out pale and blotchy (thin fingers, one view): blend them toward the face's
    # skin, by how much each vertex follows the hand and finger bones
    hw = np.zeros(len(B), np.float32)
    for name in ("hand.L", "fingers.L", "hand.R", "fingers.R"):
        hw += BODY_W[:, BONES.index(name)]
    attr = body.data.color_attributes.new("cine_hand", "FLOAT_COLOR", "POINT")
    cols = np.zeros((len(B), 4), np.float32)
    cols[:, :3] = np.clip(hw, 0, 1)[:, None]
    cols[:, 3] = 1
    attr.data.foreach_set("color", cols.reshape(-1))
    lin = [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in skin]
    for slot in body.material_slots:
        m = slot.material
        nt = m.node_tree if m else None
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt else None
        link = bsdf.inputs["Base Color"].links[0] if bsdf and bsdf.inputs["Base Color"].links else None
        if link is None:
            continue
        src_socket = link.from_socket
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "cine_hand"
        ramp = nt.nodes.new("ShaderNodeMapRange")
        ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = 0.25, 0.8
        ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.0, 0.88
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["B"].default_value = (*lin, 1.0)
        nt.links.new(vc.outputs["Color"], ramp.inputs["Value"])
        nt.links.new(ramp.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(src_socket, mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

# the tip of the nose, so a cut can find a face (the lips are a little below and behind it)
face_src = verts(next(iter(head_objs.values()))) if head_objs else B
# (in the lower half of the head: higher up, a fringe or a quiff can stand further forward)
front = face_src[(np.abs(face_src[:, 0] - cx) < 0.03 * H) & (face_src[:, 2] > head_pivot[2] + 0.02 * H)
                 & (face_src[:, 2] < head_pivot[2] + 0.55 * (head_top[2] - head_pivot[2]))]
nose = front[np.argmin(front[:, 1])] if len(front) else np.array([cx, head_pivot[1] - 0.1 * H, head_pivot[2] + 0.1 * H])
rig["cine_nose"] = [float(v) for v in nose]
if skin:
    rig["cine_skin"] = [float(v) for v in skin]
rig["cine_landmarks"] = json.dumps(L)
rig["cine_heads"] = json.dumps(sorted(head_objs))
rig["cine_primary"] = primary if head_objs else ""
rig["cine_height"] = H
rig["cine_floor"] = float(lo[2])
if config.get("authored_george"):
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("george.py")))["finish"](
        body, rig, head_objs.values())
if config.get("collar_join"):
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("collar.py")))["join"](body, head_objs.values(), config["collar_join"])
if config.get("authored_neck"):
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("neck.py")))["finish"](body, head_objs.values())
if config.get("authored_sweater"):
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("wardrobe.py")))["sweater"](
        body, rig, config["authored_sweater"])
if config.get("authored_hair_ends"):
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("hair_ends.py")))["finish"](
        head_objs.values(), config["authored_hair_ends"])
if config.get("authored_elaine_hair"):
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name("elaine.py")))["finish"](
        head_objs.values(), config["authored_elaine_hair"])
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
info = {"out": out, "bones": BONES, "heads": sorted(head_objs), "height": H, "voxel": VOXEL,
        "proxy_vertices": int(len(PV)), "unsolved_proxy_vertices": unsolved,
        "crotch_found": bool(crotch and (crotch[0] - lo[2]) / H > 0.3), "specks_filled": specks,
        "landmarks": {k: [round(float(x), 4) for x in v] for k, v in L.items()}}
print("RIG " + json.dumps(info))

# ---- a picture to check it by ---------------------------------------------------------
if debug:
    from math import radians
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 560, 640
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = False
    w = bpy.data.worlds.new("w")
    scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.3, 0.31, 0.34, 1)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 3.0
    sun.rotation_euler = (radians(55), 0, radians(25))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.3
    mat = bpy.data.materials.new("bone")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (1, 0.1, 0.1, 1)
    em.inputs[1].default_value = 3
    o_ = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], o_.inputs[0])
    sticks = []

    def stick(p, q, r=0.012):
        p, q = mathutils.Vector(p), mathutils.Vector(q)
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=r, depth=(q - p).length, location=(p + q) / 2)
        c = bpy.context.object
        c.rotation_euler = (q - p).to_track_quat("Z", "Y").to_euler()
        c.data.materials.append(mat)
        c.parent = None
        sticks.append(c)
        return c

    def shoot(name, loc, rot, test=False):
        cam.location, cam.rotation_euler = loc, rot
        scene.render.filepath = f"{debug}-{name}.png"
        bpy.ops.render.render(write_still=True)

    for o in head_objs.values():                 # show the first head while the body is checked
        o.hide_render = True
    first = next(iter(head_objs.values()), None)
    if first is not None:
        first.hide_render = False
    cam.data.clip_start, cam.data.clip_end = 0.01, 20
    shoot("t", (0, -6, 0), (radians(90), 0, 0))
    # the skeleton: the model cut open at its middle, so the bones inside show
    for b in rig.data.bones:
        stick(b.head_local, b.tail_local)
    cam.data.clip_start = 6.0 + float(np.median(B[:, 1]))
    shoot("skeleton", (0, -6, 0), (radians(90), 0, 0))
    for c in sticks:
        bpy.data.objects.remove(c, do_unlink=True)
    cam.data.clip_start = 0.01
    # each head: the face square on and three-quarter
    hz = float(head_pivot[2] + 0.42 * (head_top[2] - head_pivot[2]))
    cam.data.ortho_scale = float(head_top[2] - head_pivot[2]) * 1.55
    scene.render.resolution_x, scene.render.resolution_y = 480, 480
    for name, o in head_objs.items():
        for h in head_objs.values():
            h.hide_render = h is not o
        shoot(f"head-{name}", (cx, -6, hz), (radians(90), 0, 0))
        a34 = radians(38)
        shoot(f"head-{name}-34", (cx + 6 * math.sin(a34), float(head_pivot[1]) - 6 * math.cos(a34), hz), (radians(90), 0, a34))
    for h in head_objs.values():
        h.hide_render = h is not first
    cam.data.ortho_scale = 2.3
    scene.render.resolution_x, scene.render.resolution_y = 560, 640
    # a stress pose: an arm down with the forearm forward, an arm forward with the forearm up,
    # a knee up, the head turned and bowed
    pb = rig.pose.bones

    def turn(name, axis, deg):
        b = pb[name]
        world = rig.matrix_world @ b.matrix
        q = mathutils.Quaternion(mathutils.Vector(axis), radians(deg)).to_matrix().to_4x4()
        loc = mathutils.Matrix.Translation(world.to_translation())
        b.matrix = rig.matrix_world.inverted() @ (loc @ q @ loc.inverted() @ world)
        bpy.context.view_layer.update()

    turn("head", (1, 0, 0), 25)
    turn("head", (0, 0, 1), 30)
    turn("upper_arm.L", (0, 1, 0), 75)
    turn("forearm.L", (1, 0, 0), -80)
    turn("upper_arm.R", (0, 0, 1), 80)
    turn("forearm.R", (1, 0, 0), -70)
    turn("fingers.R", (0, 1, 0), 60)
    turn("thigh.R", (1, 0, 0), -60)
    turn("shin.R", (1, 0, 0), 70)
    turn("chest", (0, 0, 1), 15)
    shoot("pose", (4.2, -4.2, 0.8), (radians(82), 0, radians(45)))
    shoot("pose-side", (-6, 0, 0), (radians(90), 0, radians(-90)))

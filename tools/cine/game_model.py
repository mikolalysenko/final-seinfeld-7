"""A rigged cine cast model as a low-polygon, vertex-coloured .glb for the game (docs/MODELS.md).

    blender -b --factory-startup -P tools/cine/game_model.py -- cast.blend out.glb
        [--head NAME] [--head-tris 300] [--body-tris 900] [--face 0.45] [--features 0]
        [--legs 1.3] [--head-size 0.9] [--brows 1.2] [--glasses 0.42] [--pop 1.15] [--ends 0.24]
        [--dome 0.4] [--voxel 0.008] [--seal 2] [--tint RULES] [--tint-body RULES] [--hands gloves]
        [--head-pitch DEG] [--preview prefix] [--debug 1]

The movie cast (tools/cine/rig.py) is two million textured triangles in layers that touch and
cross; the game draws about a thousand flat-coloured ones per character, in rigid parts. This
paints the texture into colours, makes the body and the head one closed solid (`solid`),
collapses it to the budget region by region (hands and feet, the head with its face magnified,
the rest), cuts it into FF7's parts through the T-pose's joints and caps their ends
(`rigid_parts`), and gives every corner the mean colour of the full model's surface near it
(`recolour`): clean PS1 colours with crisp edges where the cloth changes.

The game draws the eyes and mouth itself (FF7's textured face polygons, which blink): none are
painted here. The eyes' place is found in the full head and printed (`marks`), and
`fs7 cine game` moves the slot's eye polygons there. Brows are the character's own, laid on as
small pieces, and round glasses can be (`--features 0`: none).

The armature (T-pose, the cine bone names) stays, so `fs7 model intake out.glb --as
jerry/battle/CLOUD --proportions file` can swing the parts into FF7's rest pose and keep the
caricature's own proportions.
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


def opt(name, default):
    if name not in a:
        return default
    v = a[a.index(name) + 1]
    return int(float(v)) if isinstance(default, int) else type(default)(v)


head_name = opt("--head", "")
HEAD_TRIS, BODY_TRIS, FACE = opt("--head-tris", 300), opt("--body-tris", 760), opt("--face", 0.45)
GLASSES = opt("--glasses", 0.0)        # round glasses: the lens radius in pupil distances (0.42 is George's; 0: none)
RIM = opt("--rim", 8)                  # sides of each frame
BROWS = opt("--brows", 1.0)            # the brow pieces' size against the cast model's brows
HOLLOW = opt("--hollow", 0.85)         # a lump only the wide sealing fills is a hollow when this much of its skin is wall
LIDS = opt("--lids", 2)                # 2: both sides of every joint are closed; 1: only the side toward the parent
DOME = opt("--dome", 0.4)              # how far a part's end cap bulges past its joint, in the cut's radii (0: flat lids)
ENDS = opt("--ends", 0.24)             # the hands' and feet's share of the body's triangles (0: as the collapse leaves it)
GAIN = opt("--gain", 1.0)              # brightness of the colours taken from the full model
POP = opt("--pop", 1.0)                # colour saturation: a little more reads better at PS1 sizes
preview = opt("--preview", "")

bpy.ops.wm.open_mainfile(filepath=src)
scene = bpy.context.scene
rig = next(o for o in scene.objects if o.type == "ARMATURE")
heads = {o.name.split("head.", 1)[1]: o for o in scene.objects if o.type == "MESH" and "head." in o.name}
keep = head_name if head_name in heads else (rig.get("cine_primary") or next(iter(heads), None))
for name, o in heads.items():
    if name != keep:
        bpy.data.objects.remove(o, do_unlink=True)
for o in [o for o in scene.objects if o.type == "MESH" and o.name == "plug"]:
    bpy.data.objects.remove(o, do_unlink=True)
body = bpy.data.objects["body"]
head = heads.get(keep)
for o in scene.objects:
    o.hide_viewport = o.hide_render = False
    o.hide_set(False)
for pb in rig.pose.bones:
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (1, 0, 0, 0)
    pb.location = (0, 0, 0)


def proportions(legs, head_size):
    """The caricature's own proportions, pushed: `legs` stretches everything below the hip joints
    down to the ankles (the feet move down whole; the cast's T-pose bodies are short-legged and
    FF7's battle stances want legs), `head_size` scales the head about the base of the neck.
    Moves the armature's joints and returns `move(points, of the head)` for everything else. It
    is applied after the solid is made: a head scaled first no longer sits in its collar, and the
    flood gets in round the neck."""
    hip = float(rig.data.bones["thigh.L"].head_local.z)
    ankle = float(rig.data.bones["foot.L"].head_local.z)
    neck = rig.data.bones["neck"].head_local.copy()
    pivot = np.array(neck, np.float32)

    def longer(z):                                      # hip to ankle stretched; the feet move down whole
        return np.where(z < ankle, z - (hip - ankle) * (legs - 1.0), np.where(z < hip, hip - (hip - z) * legs, z))

    def move(co, of_head_):
        co = np.array(co, np.float32).reshape(-1, 3).copy()
        co[:, 2] = longer(co[:, 2])
        mask = np.broadcast_to(np.asarray(of_head_, bool), (len(co),))
        co[mask] = pivot + (co[mask] - pivot) * head_size
        return co

    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    ends = {}                                           # from the bones as they were: connected bones share an end
    for b in rig.data.edit_bones:
        h, t = b.head.copy(), b.tail.copy()
        h.z, t.z = float(longer(np.float64(h.z))), float(longer(np.float64(t.z)))
        if head_size != 1.0 and b.name in ("neck", "head"):
            h, t = neck + (h - neck) * head_size, neck + (t - neck) * head_size
        ends[b.name] = (h, t)
    for b in rig.data.edit_bones:
        b.head, b.tail = ends[b.name]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    return move


def coords(o):
    n = len(o.data.vertices)
    co = np.empty(n * 3, np.float32)
    o.data.vertices.foreach_get("co", co)
    return co.reshape(n, 3)


LEGS, HEAD_SIZE = opt("--legs", 1.0), opt("--head-size", 1.0)


def find_nose():
    """The tip of the nose: the head's most forward point in its lower half, on the midline (the
    rig records one too; older rigs took a quiff for it)."""
    if head is None:
        return rig.get("cine_nose")
    n = len(head.data.vertices)
    co = np.empty(n * 3, np.float32)
    head.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    hb = rig.data.bones["head"]
    z0, z1 = float(hb.head_local.z), float(hb.tail_local.z)
    cx = float(hb.head_local.x)
    band = co[(np.abs(co[:, 0] - cx) < 0.03 * (z1 - z0) * 2.5) & (co[:, 2] > z0 + 0.04 * (z1 - z0)) & (co[:, 2] < z0 + 0.55 * (z1 - z0))]
    return [float(v) for v in band[np.argmin(band[:, 1])]] if len(band) else rig.get("cine_nose")


NOSE = find_nose()


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def paint(o):
    """The base-colour texture into a corner colour attribute (linear, as glTF's COLOR_0)."""
    me = o.data
    img = None
    for slot in o.material_slots:
        for n in (slot.material.node_tree.nodes if slot.material and slot.material.node_tree else []):
            if n.type == "TEX_IMAGE" and n.image:
                img = n.image
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
    col = px[y, x].copy()
    col[:, :3] = to_linear(col[:, :3])
    col[:, 3] = 1.0
    hand = me.color_attributes.get("cine_hand")
    skin = rig.get("cine_skin")
    if hand is not None and skin is not None:        # the rig's hand tint, by how much each vertex is hand
        hv = np.empty(len(me.vertices) * 4, np.float32)
        hand.data.foreach_get("color", hv)
        hv = hv.reshape(-1, 4)[:, 0]
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        f = np.clip((hv[lv] - 0.25) / 0.55, 0, 1)[:, None] * 0.88
        col[:, :3] = col[:, :3] * (1 - f) + to_linear(np.array(list(skin), np.float32)) * f
    attr = me.color_attributes.get("Col") or me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    attr.data.foreach_set("color", col.reshape(-1))
    me.color_attributes.active_color = attr
    me.color_attributes.render_color_index = list(me.color_attributes).index(attr)


def face_weight(co):
    """1 on the face (in front of the head, around the nose), falling to 0 behind the ears."""
    nose = np.array(list(NOSE), np.float32)
    top = float(rig.data.bones["head"].tail_local.z)
    r = max(top - nose[2], 0.05) * 1.05
    d = np.linalg.norm((co - nose) * np.array([1.0, 1.6, 1.0], np.float32), axis=1)
    w = np.clip(1.3 - d / r, 0, 1) * (co[:, 1] < nose[1] + r * 0.75)
    return w * w * (3 - 2 * w)


def face_features(o):
    """What the face needs that a thousand triangles can't hold as colour. Returns (pieces, marks):
    the brows as flat pieces to lay on the low-polygon face, [(name, [(x, y, z), ...] outline,
    (r, g, b) linear)], and where the eyes and mouth are, {"eyes": the point between them,
    "ipd": pupil to pupil, "mouth": its middle, "nose": its tip}: the game's own eye polygons go
    there. Each is looked for where a face keeps it, relative to the nose and the head's size."""
    if NOSE is None:
        return [], {}
    nose = np.array(list(NOSE), np.float32)
    co, col = points(o)
    lum = col @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sat = col.max(1) - col.min(1)
    top = float(rig.data.bones["head"].tail_local.z)
    R = max(top - nose[2], 0.05)                       # nose to crown: the face's yardstick
    x, y, z = co[:, 0] - nose[0], co[:, 1], co[:, 2] - nose[2]
    level = (np.abs(z) < 0.02) & (y < nose[1] + 0.12)
    if level.sum() > 50:                               # unless the crown is hair standing a head high
        R = min(R, 0.78 * float(np.percentile(x[level], 98) - np.percentile(x[level], 2)))   # (Kramer's): then by the face's width
    front = (y < nose[1] + 0.45 * R)
    skin = np.median(col[front & (np.abs(x) < 0.25 * R) & (z > -0.25 * R) & (z < 0.1 * R)], axis=0)
    skin_lum = float(skin @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    out = []

    def surface_y(px, pz):
        d = (x - px) ** 2 + (z - pz) ** 2
        near = np.argsort(np.where(front, d, 9e9))[:6]
        return float(y[near].min())

    def patch(name, cx, cz, rx, rz, colour, segs=8, tilt=0.0, lift=0.004):
        pts = []
        for i in range(segs):
            t = 2 * math.pi * i / segs
            ex, ez = rx * math.cos(t), rz * math.sin(t)
            px = cx + ex * math.cos(tilt) - ez * math.sin(tilt)
            pz = cz + ex * math.sin(tilt) + ez * math.cos(tilt)
            pts.append((nose[0] + px, surface_y(px, pz) - lift, nose[2] + pz))
        out.append((name, pts, tuple(float(v) for v in colour)))

    eyes = {}
    for side in (-1, 1):
        zone = front & (x * side > 0.06 * R) & (x * side < 0.62 * R) & (z > 0.02 * R) & (z < 0.62 * R)
        white = zone & (lum > max(0.5, skin_lum * 1.35)) & (sat < 0.22)
        dark = zone & (lum < min(0.12, skin_lum * 0.3))
        if opt("--debug", 0):
            print("EYE", side, "zone", int(zone.sum()), "skin_lum", round(skin_lum, 3), "white", int(white.sum()),
                  "dark", int(dark.sum()), "R", round(R, 3), "nose", [round(float(v), 3) for v in nose])
        if white.sum() > 40:                            # an open eye: its white
            cx, cz = float(np.median(x[white])), float(np.median(z[white]))
            rx = max(float(np.percentile(np.abs(x[white] - cx), 92)), 0.05 * R)
            rz = max(float(np.percentile(np.abs(z[white] - cz), 92)), 0.045 * R)
            eyes[side] = (cx, cz, rx, rz)
        elif dark.sum() > 20:                           # a closed eye: the lash line
            low = dark & (z < float(np.percentile(z[dark], 55)))
            cx, cz = float(np.median(x[low])), float(np.median(z[low]))
            rx = float(np.percentile(np.abs(x[low] - cx), 90))
            eyes[side] = (cx, cz, max(rx, 0.07 * R), 0.03 * R)
    for side, (cx, cz, rx, rz) in eyes.items():         # the brow: dark, above the eye
        zone = front & (np.abs(x - cx) < rx * 1.9) & (z > cz + rz * 1.05) & (z < cz + rz * 1.05 + 0.3 * R)
        dark = zone & (lum < skin_lum * 0.55)
        if dark.sum() > 25:                             # the lowest dark band: hair may hang above it
            dark &= z < float(np.percentile(z[dark], 3)) + 0.075 * R
        if dark.sum() > 25:
            bx, bz = x[dark], z[dark]
            mx, mz = float(np.median(bx)), float(np.median(bz))
            slope = float(np.polyfit(bx, bz, 1)[0]) if np.ptp(bx) > 1e-4 else 0.0
            half = float(np.percentile(np.abs(bx - mx), 92))
            thick = float(np.percentile(np.abs(bz - (mz + slope * (bx - mx))), 85))
            patch("brow", mx, mz, max(half, 0.1 * R) * BROWS, max(thick, 0.028 * R) * BROWS,
                  np.median(col[dark], axis=0) * 0.7, segs=6, tilt=math.atan(slope), lift=0.006)
    if len(eyes) == 1:                                  # one eye found: the other mirrors it
        (side, (cx, cz, rx, rz)), = eyes.items()
        eyes[-side] = (-cx, cz, rx, rz)
    if not eyes:
        eyes = {-1: (-0.21 * R, 0.32 * R, 0.07 * R, 0.05 * R), 1: (0.21 * R, 0.32 * R, 0.07 * R, 0.05 * R)}
    ex, ez = (eyes[-1][0] + eyes[1][0]) / 2, (eyes[-1][1] + eyes[1][1]) / 2
    if GLASSES > 0:
        # round frames: a ring about each eye and a bridge, in front of the game's eye polygons.
        # The cast model's own frames are a few texels wide: no collapse keeps them
        ipd = abs(eyes[1][0] - eyes[-1][0])
        r, t, segs = GLASSES * ipd, 0.075 * ipd, RIM
        dark = (0.035, 0.03, 0.028)
        for side in (-1, 1):
            cx, cz = eyes[side][0], eyes[side][1]
            ring = []
            for rad in (r + t, r - t):
                for i in range(segs):
                    a = 2 * math.pi * (i + 0.5) / segs
                    px, pz = cx + rad * math.cos(a), cz + rad * math.sin(a)
                    ring.append((nose[0] + px, surface_y(px, pz) - 0.012, nose[2] + pz))
            out.append(("ring", ring, dark))
        gap = ipd - 2 * (r + t)
        if gap > 0.02 * ipd:
            pts = [(ex + sx * gap / 2, ez + sz * t) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            out.append(("bridge", [(nose[0] + px, surface_y(px, pz) - 0.012, nose[2] + pz) for px, pz in pts], dark))
    marks = {"eyes": (float(nose[0] + ex), surface_y(ex, ez), float(nose[2] + ez)),
             "ipd": float(abs(eyes[1][0] - eyes[-1][0])), "nose": tuple(float(v) for v in nose),
             "skin": np.array(skin, np.float32)}
    zone = front & (np.abs(x) < 0.4 * R) & (z < -0.12 * R) & (z > -0.75 * R)
    redder = (col[:, 0] - col[:, 1]) - float(skin[0] - skin[1])
    lips = zone & ((redder > 0.06) | (lum < skin_lum * 0.4))
    if lips.sum() > 30:
        mx, mz = float(np.median(x[lips])), float(np.median(z[lips]))
        marks["mouth"] = (float(nose[0] + mx), surface_y(mx, mz), float(nose[2] + mz))
    return out, marks


def feature_mesh(features, onto):
    """The face's pieces as one small mesh on the head bone, laid on the figure as it came out
    (`onto`): its skin is not where the full model's was."""
    verts, faces, cols = [], [], []
    bpy.context.view_layer.update()
    for name, pts, colour in features:
        lift = 0.012 if name in ("ring", "bridge") else 0.006
        laid = []
        for x, y, z in pts:
            hit, at, _, _ = onto.ray_cast(mathutils.Vector((x, y - 1.0, z)), mathutils.Vector((0.0, 1.0, 0.0)))
            laid.append((x, (at.y if hit else y) - lift, z))
        pts = laid
        base = len(verts)
        if name == "ring":                              # an outer and an inner outline: the band between
            k = len(pts) // 2
            verts += pts
            for i in range(k):
                j = (i + 1) % k
                faces.append((base + k + i, base + j, base + i))
                faces.append((base + k + i, base + k + j, base + j))
                cols += [colour, colour]
            continue
        centre = tuple(float(np.mean([p[i] for p in pts])) for i in range(3))
        verts.append(centre)
        verts += pts
        k = len(pts)
        for i in range(k):
            faces.append((base, base + 1 + (i + 1) % k, base + 1 + i))      # seen from the front (-y)
            cols.append(colour)
    me = bpy.data.meshes.new("face")
    me.from_pydata(verts, [], faces)
    attr = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    data = np.repeat(np.array([(*c, 1.0) for c in cols], np.float32), 3, axis=0)
    attr.data.foreach_set("color", data.reshape(-1))
    me.color_attributes.active_color = attr
    ob = bpy.data.objects.new("face", me)
    scene.collection.objects.link(ob)
    vg = ob.vertex_groups.new(name="head")
    vg.add(list(range(len(verts))), 1.0, "REPLACE")
    ob.parent = rig
    mod = ob.modifiers.new("rig", "ARMATURE")
    mod.object = rig
    return ob


# FF7's parts: each rides one bone rigidly. Which cine bones make which part, and the bone it rides
# (the shoulder goes with the arm, as FF7's deltoids do)
PARTS = {"hips": ("hips",), "chest": ("spine", "chest"), "head": ("neck", "head"),
         **{f"{b}.{s_}": (f"{b}.{s_}",) for s_ in "LR" for b in ("forearm", "thigh", "shin", "foot")},
         "upper_arm.L": ("upper_arm.L", "shoulder.L"), "upper_arm.R": ("upper_arm.R", "shoulder.R"),
         "hand.L": ("hand.L", "fingers.L"), "hand.R": ("hand.R", "fingers.R")}


# the part each part hangs from
PARENT = {"chest": "hips", "head": "chest",
          **{f"upper_arm.{s_}": "chest" for s_ in "LR"}, **{f"forearm.{s_}": f"upper_arm.{s_}" for s_ in "LR"},
          **{f"hand.{s_}": f"forearm.{s_}" for s_ in "LR"}, **{f"thigh.{s_}": "hips" for s_ in "LR"},
          **{f"shin.{s_}": f"thigh.{s_}" for s_ in "LR"}, **{f"foot.{s_}": f"shin.{s_}" for s_ in "LR"}}


def decimate(o, tris, warp=None, guard=None):
    """Collapse to about `tris` triangles. `warp` (points -> 0..1) marks where detail must
    survive: that region is blown up before the collapse and shrunk back after, so the collapse,
    which only sees shape, spends more of its triangles there. `guard` = (vertex group, invert):
    only edges with an end in the group collapse (Blender skips an edge whose ends both weigh 0)."""
    bpy.context.view_layer.objects.active = o
    centre, k = None, FACE * 1.6
    if warp is not None:
        centre = np.array(list(NOSE), np.float32)
        co = coords(o)
        co = centre + (co - centre) * (1 + k * warp(co))[:, None]
        o.data.vertices.foreach_set("co", co.reshape(-1))
    for _ in range(10):                              # the ratio is of the current count: converge
        n = len(o.data.polygons)
        if n <= max(tris, 4) * 1.03:
            break
        d = o.modifiers.new("collapse", "DECIMATE")
        d.ratio = max(tris / n, 0.0005)
        d.use_collapse_triangulate = True
        if guard is not None:
            d.vertex_group, d.invert_vertex_group = guard
            d.vertex_group_factor = 1e-6                # no extra cost inside the group: only the lock
        bpy.ops.object.modifier_apply(modifier="collapse")
        if opt("--debug", 0) > 1:
            print("DECIMATE", n, "->", len(o.data.polygons), "wanted", tris, "guard", guard)
        if len(o.data.polygons) >= n:
            break                                       # nothing left that may collapse
    if warp is not None:
        # back along each ray from the centre: the radius r with r (1 + k w(c + r d)) = r', by bisection
        warped = coords(o) - centre
        far = np.linalg.norm(warped, axis=1)
        d = warped / np.maximum(far, 1e-9)[:, None]
        lo_r, hi_r = np.zeros_like(far), far.copy()
        for _ in range(32):
            mid = (lo_r + hi_r) / 2
            too_far = mid * (1 + k * warp(centre + d * mid[:, None])) > far
            hi_r = np.where(too_far, mid, hi_r)
            lo_r = np.where(too_far, lo_r, mid)
        co = centre + d * ((lo_r + hi_r) / 2)[:, None]
        o.data.vertices.foreach_set("co", co.reshape(-1))


def solid(pts, voxel, seal=2):
    """The body and the head as one clean closed surface, from points all over their surfaces.

    A generated model is not a solid: layers touch and cross (a coat on a shirt, fingers in a
    fist), hair is open sheets, the head and the body are open where they join. No collapse may
    remove an edge with three faces, so a small budget stalls at hundreds or thousands of
    triangles; Blender's voxel remesh takes the inside for outside through any opening and
    returns a hollow skin or lace. So the solid is made here: the points are put in a grid of
    voxels, thickened by 1 + `seal` voxels (which closes openings up to twice that), the outside
    is flooded from the grid's walls, what the flood did not reach is thinned back by as much,
    and its boundary is meshed and smoothed. Gaps narrower than 2 x `seal` voxels close (between
    fingers, a slit between trouser legs): at a thousand triangles they were not going to
    survive. The colours come from the full model afterwards. Returns the object, and which of
    `pts` lie on its outside."""
    wide = seal + 6                                      # the wider sealing that finds hollows (below)
    lo = pts.min(0) - voxel * (wide + 4)
    cell = np.floor((pts - lo) / voxel).astype(np.int32)
    shape = tuple(int(v) for v in cell.max(0) + wide + 5)
    grid = np.zeros(shape, bool)
    grid[cell[:, 0], cell[:, 1], cell[:, 2]] = True

    def grow(g):
        out_ = g.copy()
        out_[1:] |= g[:-1]
        out_[:-1] |= g[1:]
        out_[:, 1:] |= g[:, :-1]
        out_[:, :-1] |= g[:, 1:]
        out_[:, :, 1:] |= g[:, :, :-1]
        out_[:, :, :-1] |= g[:, :, 1:]
        return out_

    def sweeps(step):
        """`step(a, b, axis)` on each slice a and the one before it b, along every axis, both ways."""
        for axis in range(3):
            for i in range(1, shape[axis]):
                step(i, i - 1, axis)
            for i in range(shape[axis] - 2, -1, -1):
                step(i, i + 1, axis)

    def closed(by):
        """The points thickened by 1 + `by` voxels, the outside flooded from the walls, and what it
        did not reach thinned back by as much."""
        thick = grid
        for _ in range(1 + by):
            thick = grow(thick)
        free = ~thick
        outside = np.zeros(shape, bool)
        outside[0], outside[-1], outside[:, 0], outside[:, -1], outside[:, :, 0], outside[:, :, -1] = (True,) * 6
        outside &= free

        def spread(i, j, axis):
            o_, f_ = np.moveaxis(outside, axis, 0), np.moveaxis(free, axis, 0)
            o_[i] |= o_[j] & f_[i]
        while True:                                     # until nothing spreads
            before = int(outside.sum())
            sweeps(spread)
            if int(outside.sum()) == before:
                break
        lump_ = ~outside
        for _ in range(1 + by):                         # ~grow(~x) is one step of erosion
            lump_ = ~grow(~lump_)
        return lump_

    body_ = closed(seal)
    # A wide opening lets the flood into the figure (the neck of a hood round George's head): it
    # comes back hollow, a second wall inside the first. Sealing wider closes the opening, but also
    # every gap as narrow (between the legs, under the chin). So: of what only the wide sealing
    # fills, keep the lumps that are walled in nearly all round, the hollows, not the gaps
    extra = closed(wide) & ~body_
    hollows = 0
    if extra.any():
        label = np.where(extra, np.arange(extra.size, dtype=np.int64).reshape(shape) + 1, 0)

        def lowest(i, j, axis):
            l_ = np.moveaxis(label, axis, 0)
            both = (l_[i] > 0) & (l_[j] > 0)
            l_[i] = np.where(both, np.minimum(l_[i], l_[j]), l_[i])
        while True:
            before = int(label.sum())
            sweeps(lowest)
            if int(label.sum()) == before:
                break
        ids, inverse = np.unique(label[extra], return_inverse=True)
        walls, air = np.zeros(len(ids)), np.zeros(len(ids))
        index = np.zeros(shape, np.int64)
        index[extra] = inverse
        big = closed(wide)
        for axis in range(3):
            for shift in (1, -1):
                near_body = np.roll(body_, shift, axis) & extra
                near_air = np.roll(~big, shift, axis) & extra
                walls += np.bincount(index[near_body], minlength=len(ids))
                air += np.bincount(index[near_air], minlength=len(ids))
        size = np.bincount(inverse, minlength=len(ids))
        keep = (walls / np.maximum(walls + air, 1) > HOLLOW) & (size > 200)
        if opt("--debug", 0):
            for i in np.argsort(-size)[:6]:
                print("LUMP", "voxels", int(size[i]), "walled in", round(float(walls[i] / max(walls[i] + air[i], 1)), 2), "filled" if keep[i] else "left")
        hollows = int(keep.sum())
        body_ |= extra & keep[index]
    body_ |= grid                                       # a sheet one voxel thin is still there
    # a closed surface with no pinches: where two voxels touch only along an edge (an edge of four
    # faces) or only at a corner (a point two sheets share), the gap beside them is filled. Round a
    # lattice corner the eight voxels must be one solid lump and one empty lump
    def lump(bits):
        cells = [i for i in range(8) if bits >> i & 1]
        if not cells:
            return True
        seen_, stack = {cells[0]}, [cells[0]]
        while stack:
            c = stack.pop()
            for d in (1, 2, 4):
                n = c ^ d
                if n in cells and n not in seen_:
                    seen_.add(n)
                    stack.append(n)
        return len(seen_) == len(cells)
    sound = np.array([lump(b_) and lump(~b_ & 255) for b_ in range(256)])
    for _ in range(40):
        fixed = False
        for axis in range(3):
            g = np.moveaxis(body_, axis, 0)
            a_, b_, c_, d_ = g[:, :-1, :-1], g[:, 1:, :-1], g[:, :-1, 1:], g[:, 1:, 1:]
            cross = (a_ & d_ & ~b_ & ~c_) | (b_ & c_ & ~a_ & ~d_)
            if cross.any():
                fixed = True
                for quarter in (a_, b_, c_, d_):
                    quarter |= cross
        code = np.zeros(tuple(n - 1 for n in shape), np.uint8)
        blocks = []
        for i in range(8):
            block = body_[i & 1:shape[0] - 1 + (i & 1), i >> 1 & 1:shape[1] - 1 + (i >> 1 & 1), i >> 2 & 1:shape[2] - 1 + (i >> 2 & 1)]
            blocks.append(block)
            code |= block.astype(np.uint8) << i
        pinch = ~sound[code]
        if pinch.any():
            fixed = True
            for block in blocks:
                block |= pinch
        if not fixed:
            break
    # the boundary: a quad wherever a solid voxel has an empty neighbour, corners on the lattice
    quads = []
    unit = np.eye(3, dtype=np.int64)
    for axis in range(3):
        u, v = unit[(axis + 1) % 3], unit[(axis + 2) % 3]
        for side in (1, -1):
            beside = np.zeros(shape, bool)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            src[axis] = slice(1, None) if side == 1 else slice(None, -1)
            dst[axis] = slice(None, -1) if side == 1 else slice(1, None)
            beside[tuple(dst)] = body_[tuple(src)]
            at = np.argwhere(body_ & ~beside).astype(np.int64)
            if side == 1:
                at[:, axis] += 1
            ring = (at, at + u, at + u + v, at + v) if side == 1 else (at, at + v, at + u + v, at + u)
            quads.append(np.stack(ring, 1))
    quads = np.concatenate(quads)
    span = np.array(shape, np.int64) + 1
    key = (quads[..., 0] * span[1] + quads[..., 1]) * span[2] + quads[..., 2]
    corners, faces = np.unique(key.reshape(-1), return_inverse=True)
    lattice = np.stack([corners // (span[1] * span[2]), corners // span[2] % span[1], corners % span[2]], 1)
    me = bpy.data.meshes.new("figure")
    me.from_pydata((lo + lattice * voxel).tolist(), [], faces.reshape(-1, 4).tolist())
    o = bpy.data.objects.new("figure", me)
    scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    smooth = o.modifiers.new("smooth", "SMOOTH")        # off the staircase
    smooth.factor, smooth.iterations = 0.5, 8
    bpy.ops.object.modifier_apply(modifier="smooth")
    at = np.zeros(len(me.vertices) * 3, np.float32)     # a voxel holds its point anywhere inside it: the
    out_ = np.zeros(len(me.vertices) * 3, np.float32)   # skin stands half a voxel out. Back in along the normals
    me.vertices.foreach_get("co", at)
    me.vertices.foreach_get("normal", out_)
    me.vertices.foreach_set("co", at - out_ * voxel * 0.45)
    me.update()
    attr = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    me.color_attributes.active_color = attr
    # which points lie on the outside: within a voxel of the empty space. The rest are under
    # something (a shirt under a coat, a lining, the bottom of a fold): not what the figure shows
    near_air = grow(~body_)
    outer = near_air[cell[:, 0], cell[:, 1], cell[:, 2]]
    if opt("--debug", 0):
        bm = bmesh.new()
        bm.from_mesh(me)
        print("SOLID", "points", len(pts), "grid", shape, "voxel", round(voxel, 4), "surface voxels", int(grid.sum()),
              "solid voxels", int(body_.sum()), "hollows filled", hollows, "faces", len(me.polygons),
              "points outside", round(float(outer.mean()), 2),
              "pinched edges", sum(1 for e in bm.edges if len(e.link_faces) != 2), "pinched points", sum(1 for v in bm.verts if not v.is_manifold))
        bm.free()
    return o, outer


def rigid_parts(o, tris, head_tris, of_head):
    """The figure as FF7-style parts within `tris` triangles for the body and `head_tris` for the
    head, each riding one bone with weight 1. The mesh is collapsed whole (so the surface stays
    continuous), then cut flat through the joints of the T-pose (across the arm at the shoulder,
    elbow and wrist; level through the hip, knee and ankle; the legs apart; the trunk at the
    first spine joint), the head is what the head's own model covered (`of_head`: points -> bool;
    long hair hangs with it, down the back), and each part's cut ends are capped: a joint
    that bends shows a closed stump, not the inside of a sleeve.

    A cut adds no triangles: of every edge that crosses a joint's plane the nearer end is moved
    onto the plane (along its normal), which leaves a ring of edges in the plane to part along.
    Only the caps cost, and the collapse is repeated lower until parts and caps fit.

    The collapse runs in three passes, each on its own region with the others locked (Blender's
    Decimate with a vertex group collapses only edges whose both ends are in it): hands and feet
    to `ENDS` of the body's triangles (left to an even collapse they get a dozen each and come
    out as wedges), the head to `head_tris` with the face magnified, then the rest."""
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    parts = list(PARTS)
    J = {b.name: b.head_local.copy() for b in rig.data.bones}
    co = coords(o)                                      # the full mesh: a collapsed one has too few points to ask
    pit, crest, shoulder = {}, {}, {}
    for s_ in "LR":
        # the armpit: under the arm's underside at the elbow by a third of its thickness there, and
        # as far over its top. Beyond the shoulder, what lies below is the side of a coat and what
        # lies above is hair: neither is arm
        at = co[(np.abs(co[:, 0] - J[f"forearm.{s_}"].x) < 0.025) & (co[:, 2] > J["spine"].z)][:, 2]
        under, over = (float(v) for v in np.percentile(at, [4, 96])) if len(at) else (J["spine"].z,) * 2
        pit[s_] = max(under - 0.33 * (over - under), J["spine"].z)
        crest[s_] = over + 0.33 * (over - under)
        # the arm starts where its underside has come up to the arm's own level: at the shoulder
        # joint under a fitted sleeve, further out under a draped one (cut at the joint, the drape
        # stays on the trunk as a wing when the arm swings away)
        x0, x1 = J[f"upper_arm.{s_}"].x, J[f"forearm.{s_}"].x
        shoulder[s_] = x0 + 0.6 * (x1 - x0)
        for step in np.linspace(0.0, 0.6, 25):
            x = x0 + (x1 - x0) * step
            band = co[(np.abs(co[:, 0] - x) < 0.012) & (co[:, 2] > J["spine"].z) & (co[:, 2] < crest[s_])][:, 2]
            if len(band) and float(np.percentile(band, 4)) >= under - 0.5 * (over - under):
                shoulder[s_] = float(x)
                break

    if opt("--debug", 0):
        print("ARMS", {k: (round(shoulder[k], 3), round(float(J[f"upper_arm.{k}"].x), 3), round(pit[k], 3), round(crest[k], 3)) for k in "LR"},
              "(cut, joint, pit, crest)")

    def in_arm(x, z):
        return (((x > shoulder["L"]) & (z > pit["L"]) & (z < crest["L"]))
                | ((x < shoulder["R"]) & (z > pit["R"]) & (z < crest["R"])))

    def at_end(co):                                     # hands and feet
        return (co[:, 2] < J["foot.L"].z) | (in_arm(co[:, 0], co[:, 2]) & ((co[:, 0] > J["hand.L"].x) | (co[:, 0] < J["hand.R"].x)))

    def at_head(co):
        return of_head(co) & (co[:, 2] > J["spine"].z) & ~in_arm(co[:, 0], co[:, 2])

    def centres():
        mid = np.zeros(len(o.data.polygons) * 3, np.float32)
        o.data.polygons.foreach_get("center", mid)
        return mid.reshape(-1, 3)

    decimate(o, (tris + head_tris) * 5)                 # a halfway mesh to retry from
    co = coords(o)
    for name, inside in (("g_ends", at_end(co)), ("g_head", at_head(co)), ("g_locked", at_end(co) | at_head(co))):
        vg = o.vertex_groups.get(name) or o.vertex_groups.new(name=name)
        vg.add([int(i) for i in np.flatnonzero(inside)], 1.0, "REPLACE")
    halfway = o.data.copy()
    target = int(tris * 0.8)                            # the body's triangles before its caps

    def collapse(target):
        o.data = halfway.copy()
        mid = centres()
        ends, heads, n0 = int(at_end(mid).sum()), int(at_head(mid).sum()), len(o.data.polygons)
        want = int(ENDS * target) if ENDS > 0 else ends
        if ends > want:
            decimate(o, len(o.data.polygons) - (ends - want), guard=("g_ends", False))
        if heads > head_tris:
            decimate(o, len(o.data.polygons) - (heads - head_tris), guard=("g_head", False),
                     warp=face_weight if FACE > 0 and NOSE is not None else None)
        n1 = len(o.data.polygons)
        decimate(o, target + head_tris, guard=("g_locked", True))
        if opt("--debug", 0):
            print("COLLAPSE", "faces", n0, "hands and feet", ends, "->", want, "head", heads, "->", head_tris,
                  "then", n1, "->", len(o.data.polygons), "target", target + head_tris)

    planes = []                                         # (axis, where, which vertices it may move)
    waist, crotch = J["spine"].z, J["thigh.L"].z
    for s_, sign in (("L", 1), ("R", -1)):
        for x in (shoulder[s_], J[f"forearm.{s_}"].x, J[f"hand.{s_}"].x):
            planes.append((0, x, lambda v, lo=pit[s_], hi=crest[s_]: lo < v.co.z < hi))
        planes.append((2, pit[s_], lambda v, x=shoulder[s_], g=sign: (v.co.x - x) * g > -1e-6 and v.co.z > waist))
    for b in ("thigh.L", "shin.L", "foot.L", "spine"):
        planes.append((2, J[b].z, lambda v: True))
    planes.append((0, J["hips"].x, lambda v: v.co.z <= crotch + 1e-6))      # between the legs only

    def where(c, head_):
        if c.z > J["spine"].z:
            if in_arm(c.x, c.z):
                for s_, sign in (("L", 1), ("R", -1)):
                    if (c.x - shoulder[s_]) * sign > 0:
                        if (c.x - J[f"hand.{s_}"].x) * sign > 0:
                            return f"hand.{s_}"
                        return f"forearm.{s_}" if (c.x - J[f"forearm.{s_}"].x) * sign > 0 else f"upper_arm.{s_}"
            return "head" if head_ else "chest"
        if c.z < J["thigh.L"].z:
            s_ = "L" if c.x > J["hips"].x else "R"
            if c.z < J["foot.L"].z:
                return f"foot.{s_}"
            return f"shin.{s_}" if c.z < J["shin.L"].z else f"thigh.{s_}"
        return "hips"

    def lids(bm, layer, col, hole, across):
        """Close each part's cut ends: per joint plane the cut's edges are walked into a ring (an
        open run, as where two legs are one solid, is closed across) and filled. `LIDS` 1: only
        the end toward a part's parent is closed (a forearm's elbow, not the upper arm's): its cap
        stands in the parent's open end. Half the triangles, for a field model's budget."""
        def planes_of(v):
            return {i for i, (axis, value, _) in enumerate(planes) if abs(v.co[axis] - value) < 1e-6}
        for pi in range(len(parts)):
            rim = [e for e in bm.edges if e.is_boundary and not e[hole] and e.link_faces[0][layer] == pi]
            if LIDS < 2:
                up = parts.index(PARENT[parts[pi]]) if parts[pi] in PARENT else -1
                rim = [e for e in rim
                       if up in across.get(frozenset(tuple(round(c, 5) for c in v.co) for v in e.verts), ())]
            if not rim:
                continue
            groups = {}
            for e in rim:
                both = planes_of(e.verts[0]) & planes_of(e.verts[1])
                groups.setdefault(min(both) if both else -1, []).append(e)
            for plane, edges in groups.items():
                links = {}
                for e in edges:
                    for v in e.verts:
                        links.setdefault(v, []).append(e)
                used, runs = set(), []
                starts = [v for v, es in links.items() if len(es) == 1] + list(links)
                for v0 in starts:
                    run, v = [v0], v0
                    while True:
                        e = next((e for e in links[v] if e not in used), None)
                        if e is None:
                            break
                        used.add(e)
                        v = e.other_vert(v)
                        if v is v0:
                            break
                        run.append(v)
                    if len(run) > 1:
                        runs.append((run, v is v0))
                loops = [run for run, closed in runs if closed and len(run) >= 3]
                opened = [run for run, closed in runs if not closed]
                if opt("--debug", 0):
                    print("LID", parts[pi], "plane", plane, "closed", [len(r) for r in loops], "open", [len(r) for r in opened])
                while opened:                               # join the open runs end to nearest end
                    run = opened.pop(0)
                    while opened:
                        k = min(range(len(opened)), key=lambda i: min((run[-1].co - opened[i][0].co).length,
                                                                      (run[-1].co - opened[i][-1].co).length))
                        nxt = opened.pop(k)
                        if (run[-1].co - nxt[-1].co).length < (run[-1].co - nxt[0].co).length:
                            nxt = nxt[::-1]
                        run = run + nxt
                    if len(run) >= 3 and plane >= 0:
                        loops.append(run)
                for run in loops:
                    if len(set(run)) != len(run):
                        continue                            # a ring pinched at a point: leave it open
                    try:
                        f = bm.faces.new(run)
                    except ValueError:
                        continue
                    f[layer] = pi
                    # wound as the skin it closes: two faces that share an edge run along it in
                    # opposite directions (which side of the part's middle a lid lies on says
                    # nothing for a part that is not convex: a chest, a pair of hips)
                    for a_, b_ in zip(run, run[1:] + run[:1]):
                        e = bm.edges.get((a_, b_))
                        skin = next((g for g in e.link_faces if g is not f), None) if e is not None else None
                        if skin is not None:
                            along = [any(lp.vert is a_ and lp.link_loop_next.vert is b_ for lp in face.loops) for face in (f, skin)]
                            if along[0] == along[1]:
                                f.normal_flip()
                            break
                    f.normal_update()
                    for loop in f.loops:
                        others = [lp[col] for lp in loop.vert.link_loops if lp.face is not f]
                        if others:
                            loop[col] = tuple(float(np.mean([c[i] for c in others])) for i in range(4))
                    if DOME > 0 and plane >= 0 and len(f.verts) >= 4 and parts[pi] not in ("hips", "chest"):
                        # a limb's end is a cap, not a flat lid: its middle pushed out past the
                        # joint, into the neighbour. A bent joint then shows a rounded end where a
                        # flat cut gapes (FF7's own parts end in such caps). The trunk's lids stay
                        # flat: a bulge where an arm was stands out as a spike when the arm swings
                        mid, out_ = f.calc_center_median(), f.normal.copy()
                        reach = float(np.mean([(v.co - mid).length for v in f.verts]))
                        shade = tuple(float(np.mean([lp[col][i] for lp in f.loops])) for i in range(4))
                        made = bmesh.ops.poke(bm, faces=[f])
                        made["verts"][0].co = mid + out_ * reach * DOME
                        for t in made["faces"]:
                            t[layer] = pi
                            for loop in t.loops:
                                if loop.vert is made["verts"][0]:
                                    loop[col] = shade
                    elif len(f.verts) > 3:
                        for t in bmesh.ops.triangulate(bm, faces=[f])["faces"]:
                            t[layer] = pi

    for attempt in range(5):
        collapse(target)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        col = bm.loops.layers.float_color.get("Col") or bm.loops.layers.float_color.active
        hole = bm.edges.layers.int.new("hole")
        for e in bm.edges:
            e[hole] = 1 if e.is_boundary else 0
        moved = {0: set(), 2: set()}
        for axis, value, may in planes:
            for e in bm.edges:
                va, vb = e.verts
                if not (may(va) and may(vb)):
                    continue
                da, db = va.co[axis] - value, vb.co[axis] - value
                if da * db >= 0 or min(abs(da), abs(db)) < 1e-7:
                    continue
                v = min((va, vb), key=lambda v: (v in moved[axis], abs(v.co[axis] - value)))
                if v in moved[axis]:
                    continue                                # both ends sit on other joints: leave it
                v.co[axis] = value
                moved[axis].add(v)
        layer = bm.faces.layers.int.new("part")
        mids = [f.calc_center_median() for f in bm.faces]
        heads = of_head(np.array(mids, np.float32))
        for f, mid, head_ in zip(bm.faces, mids, heads):
            f[layer] = parts.index(where(mid, bool(head_)))
        border = [e for e in bm.edges if len({f[layer] for f in e.link_faces}) > 1]
        across = {}                                     # a cut edge (by its ends' places) -> the parts it parts
        for e in border:
            across[frozenset(tuple(round(c, 5) for c in v.co) for v in e.verts)] = {f[layer] for f in e.link_faces}
        bmesh.ops.split_edges(bm, edges=border)
        before = len(bm.faces)
        lids(bm, layer, col, hole, across)
        bmesh.ops.dissolve_degenerate(bm, dist=2e-4, edges=bm.edges[:])    # slivers a snap or a lid left
        for f in [f for f in bm.faces if len(f.verts) > 3]:
            pi = f[layer]
            for t in bmesh.ops.triangulate(bm, faces=[f])["faces"]:
                t[layer] = pi
        total, budget = len(bm.faces), tris + head_tris
        if opt("--debug", 0):
            print("PARTS", "attempt", attempt, "target", target, "collapsed", before, "with caps", total, "budget", budget)
        if total <= budget * 1.01 or attempt == 4:
            break
        bm.free()
        target = int(target - (total - budget) * 1.05)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    vert_part = {}
    for f in bm.faces:
        for v in f.verts:
            vert_part[v.index] = f[layer]
    faces = {}
    for f in bm.faces:
        faces[parts[f[layer]]] = faces.get(parts[f[layer]], 0) + 1
    bm.to_mesh(o.data)
    bm.free()
    o.vertex_groups.clear()
    ride = {"head": "head", **{part: PARTS[part][0] for part in parts if part != "head"}}
    by_part = {}
    for vi, pi in vert_part.items():
        by_part.setdefault(parts[pi], []).append(vi)
    for part, idx in by_part.items():
        o.vertex_groups.new(name=ride[part]).add(idx, 1.0, "REPLACE")
    arm = o.modifiers.new("rig", "ARMATURE")
    arm.object = rig
    for poly in o.data.polygons:
        poly.use_smooth = False
    return o, faces


def plugs(o, step, near=None):
    """Points across a model's open ends (the stump the head sits on, the neck the head was cut
    at), `step` apart: through such an end the flood gets inside and the solid comes back hollow.
    `near(point)`: which ends (a head of hair in sheets has an edge round every lock)."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0015)
    rim = {e for e in bm.edges if e.is_boundary}
    out_ = []
    while rim:
        e = rim.pop()
        loop, v = [e.verts[0]], e.verts[1]
        while v is not loop[0]:
            loop.append(v)
            nxt = next((x for x in v.link_edges if x in rim), None)
            if nxt is None:
                break
            rim.discard(nxt)
            v = nxt.other_vert(v)
        if v is not loop[0] or len(loop) < 8:
            continue
        ring = np.array([u.co for u in loop], np.float32)
        mid = ring.mean(0)
        spread = np.linalg.svd(ring - mid, compute_uv=False)
        if spread[2] > 0.25 * spread[1] or (near is not None and not near(mid)):
            continue                                    # not a flat ring: the outline of a sheet
        reach = float(np.linalg.norm(ring - mid, axis=1).max())
        for t in np.linspace(0.0, 1.0, max(2, int(reach / step) + 1)):
            a_ = mid + (ring - mid) * t
            b_ = np.roll(a_, -1, axis=0)
            for k in np.linspace(0.0, 1.0, max(2, int(float(np.linalg.norm(b_ - a_, axis=1).max()) / step) + 1), endpoint=False):
                out_.append(a_ + (b_ - a_) * k)
    bm.free()
    return np.concatenate(out_) if out_ else np.zeros((0, 3), np.float32)


def head_finder(body_pts, head_pts, most=60000):
    """points -> which lie on what the head's model covered (not the body's): by the nearest few
    points of the two full models."""
    rng = np.random.default_rng(3)
    a_ = body_pts if len(body_pts) <= most else body_pts[rng.choice(len(body_pts), most, replace=False)]
    b_ = head_pts if len(head_pts) <= most else head_pts[rng.choice(len(head_pts), most, replace=False)]
    tree = mathutils.kdtree.KDTree(len(a_) + len(b_))
    for i, c in enumerate(a_):
        tree.insert(c, i)
    for i, c in enumerate(b_):
        tree.insert(c, len(a_) + i)
    tree.balance()

    def of_head(co):
        return np.array([sum(i >= len(a_) for _, i, _ in tree.find_n(c, 5)) >= 3 for c in co], bool)
    return of_head


def points(o):
    """A painted mesh's vertices and their colours (the mean of each vertex's corners)."""
    me = o.data
    n = len(me.vertices)
    co = coords(o).copy()
    lc = np.empty(len(me.loops) * 4, np.float32)
    me.color_attributes["Col"].data.foreach_get("color", lc)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    col = np.zeros((n, 3), np.float32)
    cnt = np.zeros(n, np.float32)
    np.add.at(col, lv, lc.reshape(-1, 4)[:, :3])
    np.add.at(cnt, lv, 1)
    return co, col / np.maximum(cnt, 1)[:, None]


def recolour(o, full, pull=0.35, blend=0.09, most=250000, tints=None, head_tints=None, hands=None, eyes=None):
    """Each corner's colour from the full model: the mean of its surface within reach of a point
    a little inside the corner's own triangle. The collapse leaves each vertex whatever texel it
    sat on (a seam, a crease's shadow) to smear over a big triangle; this gives the triangle the
    colour of what it covers, and two triangles that meet across a hem keep the hem."""
    co, col = full
    if len(co) > most:
        pick = np.random.default_rng(7).choice(len(co), most, replace=False)
        co, col = co[pick], col[pick]
    tree = mathutils.kdtree.KDTree(len(co))
    for i, c in enumerate(co):
        tree.insert(c, i)
    tree.balance()
    bm = bmesh.new()
    bm.from_mesh(o.data)
    layer = bm.loops.layers.float_color.get("Col") or bm.loops.layers.float_color.active
    weights = bm.verts.layers.deform.active
    on_head = o.vertex_groups["head"].index if "head" in o.vertex_groups else -1
    seen = {}
    grey = np.array([0.2126, 0.7152, 0.0722], np.float32)
    for f in bm.faces:
        centre = f.calc_center_median()
        reach = min(max(0.3 * sum(e.calc_length() for e in f.edges) / len(f.edges), 0.006), 0.04)
        for loop in f.loops:
            at = loop.vert.co.lerp(centre, pull)
            near = [i for _, i, _ in tree.find_range(at, reach)]
            if not near:
                near = [tree.find(at)[1]]
            got = col[near]
            if len(got) >= 8:
                # the lit colour of the cloth, not the mean with its folds' shadows (a puffy coat
                # averaged came out a quarter darker than it looks): the brighter three fifths
                lum_ = got @ grey
                got = got[lum_ >= np.percentile(lum_, 40)]
            seen[loop] = got.mean(0) * GAIN
            if eyes is not None:
                # the full model's eyes (whites, pupils, lashes) would average into a dark band: the
                # game draws its own eyes there, on plain skin
                (ex, ey, ez), ipd, tone = eyes
                if at.y < ey + 0.6 * ipd:
                    w = 1.6 - 1.6 * math.hypot((at.x - ex) / (0.95 * ipd), (at.z - ez) / (0.34 * ipd))
                    if w > 0:
                        seen[loop] = seen[loop] + (tone - seen[loop]) * min(w, 1.0)
    # round a vertex, corners that saw nearly one colour share it (smooth shading, and two
    # triangles can be one quad); corners across a hem keep their own
    for v in bm.verts:
        groups = []
        for loop in v.link_loops:
            c = seen[loop]
            g = next((g for g in groups if np.abs(np.sqrt(g[0] / g[1]) - np.sqrt(c)).max() < blend), None)
            if g is None:
                groups.append([c.copy(), 1, [loop]])
            else:
                g[0] += c
                g[1] += 1
                g[2].append(loop)
        rules = head_tints if weights is not None and on_head in v[weights] else tints
        for total, n, loops in groups:
            c = total / n
            for src_, dst_, reach_ in rules or ():
                # a generated texture's colour put right (hair that came out too light): colours
                # near `src_` are scaled toward `dst_`, keeping their shading
                near = 1.0 - float(np.linalg.norm(np.sqrt(np.clip(c, 0, 1)) - np.sqrt(src_))) / reach_
                if near > 0:
                    c = c * (1 + min(near * 2, 1.0) * (dst_ / np.maximum(src_, 1e-4) - 1))
            if POP != 1.0:
                grey = float(c @ np.array([0.2126, 0.7152, 0.0722], np.float32))
                c = np.clip(grey + (c - grey) * POP, 0, 1)
            for loop in loops:
                loop[layer] = (float(c[0]), float(c[1]), float(c[2]), 1.0)
    if hands is not None and weights is not None:
        # bare hands come out of the generator pale and blotchy: the face's skin, at their own shading
        mine = {o.vertex_groups[n].index for n in ("hand.L", "hand.R") if n in o.vertex_groups}
        grey_ = np.array([0.2126, 0.7152, 0.0722], np.float32)
        loops = [lp for v in bm.verts if mine & set(v[weights].keys()) for lp in v.link_loops]
        if loops:
            lum = np.array([float(np.array(lp[layer][:3], np.float32) @ grey_) for lp in loops])
            for lp, k in zip(loops, np.clip(lum / max(float(lum.mean()), 1e-4), 0.6, 1.3)):
                c = np.clip(hands * k, 0, 1)
                lp[layer] = (float(c[0]), float(c[1]), float(c[2]), 1.0)
    bm.to_mesh(o.data)
    bm.free()


def tints(flag):
    """`--tint "r,g,b>r,g,b~reach;..."` (sRGB 0-255; reach 0-1 in gamma space, default 0.25): colour corrections."""
    out_ = []
    for rule in filter(None, opt(flag, "").split(";")):
        pair, _, reach_ = rule.partition("~")
        a_, b_ = (to_linear(np.array([float(v) for v in side.split(",")], np.float32) / 255.0) for side in pair.split(">"))
        out_.append((a_, b_, float(reach_ or 0.25)))
    return out_


counts = {}
features, marks = [], {}
paint(body)
of_body = points(body)
of_heads = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32))
if head is not None:
    paint(head)
    features, marks = face_features(head)
    if not opt("--features", 1):
        features = []
    of_heads = points(head)
tall = float(max(of_body[0][:, 2].max(), of_heads[0][:, 2].max() if len(of_heads[0]) else -9e9) - of_body[0][:, 2].min())
spots = [of_body[0], of_heads[0]]
for ob in (body, head):                                 # the vertices and the faces' middles: no voxel of surface missed
    if ob is not None:
        mid = np.zeros(len(ob.data.polygons) * 3, np.float32)
        ob.data.polygons.foreach_get("center", mid)
        spots.append(mid.reshape(-1, 3))
        ob.hide_render = True
        ob.hide_set(True)
voxel = opt("--voxel", 0.0) or tall / 260
neck = np.array(rig.data.bones["neck"].head_local, np.float32)
crown = float(rig.data.bones["head"].tail_local.z)
spots.append(plugs(body, voxel / 2))
if head is not None:                                    # the head's own open end is its neck: low, and under the skull
    spots.append(plugs(head, voxel / 2, near=lambda m: m[2] < neck[2] + 0.35 * (crown - neck[2])
                       and abs(m[0] - neck[0]) < 0.3 * (crown - neck[2])))
if opt("--debug", 0):
    print("PLUGS", "points across open ends", [len(x) for x in spots[-2:]])
figure, outer = solid(np.concatenate(spots), voxel, opt("--seal", 2))
del spots
for ob in (body, head):
    if ob is not None:
        bpy.data.objects.remove(ob, do_unlink=True)
body = head = None                                      # the figure is both
if LEGS != 1.0 or HEAD_SIZE != 1.0:
    # the proportions, on everything at once: the figure, the full models' points, the face
    move = proportions(LEGS, HEAD_SIZE)
    before = head_finder(of_body[0], of_heads[0]) if len(of_heads[0]) else (lambda co: np.zeros(len(co), bool))
    at = coords(figure)
    figure.data.vertices.foreach_set("co", move(at, before(at)).reshape(-1))
    figure.data.update()
    of_body, of_heads = (move(of_body[0], False), of_body[1]), (move(of_heads[0], True), of_heads[1])
    features = [(name, [tuple(float(v) for v in q) for q in move(pts, True)], colour) for name, pts, colour in features]
    for k in list(marks):
        if k == "ipd":
            marks[k] *= HEAD_SIZE
        elif k != "skin":
            marks[k] = tuple(float(v) for v in move(marks[k], True)[0])
    if NOSE is not None:
        NOSE = [float(v) for v in move(NOSE, True)[0]]
of_head = head_finder(of_body[0], of_heads[0]) if len(of_heads[0]) else (lambda co: np.zeros(len(co), bool))
n_body = len(of_body[0])
full = (np.concatenate([of_body[0], of_heads[0]]), np.concatenate([of_body[1], of_heads[1]]))
outer = outer[:len(full[0])]                            # of the vertices: only what shows gives its colour
if outer.sum() > 1000:
    full = (full[0][outer], full[1][outer])
del outer, of_body, of_heads
figure, part_sizes = rigid_parts(figure, BODY_TRIS, HEAD_TRIS, of_head)
skin_tone = marks.pop("skin", None)
recolour(figure, full, tints=tints("--tint-body"), head_tints=tints("--tint"),
         hands=skin_tone if opt("--hands", "skin") == "skin" else None,
         eyes=(marks["eyes"], marks["ipd"], skin_tone) if skin_tone is not None and "eyes" in marks else None)
del full
counts["head"] = part_sizes.get("head", 0)
counts["body"] = len(figure.data.polygons) - counts["head"]
if opt("--debug", 0):
    print("PART SIZES", part_sizes)
face = feature_mesh(features, figure) if features else None
if face is not None:
    counts["face"] = len(face.data.polygons)

# plain materials: the colours are the corners'
mat = bpy.data.materials.new("vertex colours")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes.get("Principled BSDF")
vc = nt.nodes.new("ShaderNodeVertexColor")
vc.layer_name = "Col"
nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.9
for o in [figure] + ([face] if face is not None else []):
    o.data.materials.clear()
    o.data.materials.append(mat)
    for name in [c.name for c in o.data.color_attributes if c.name != "Col"]:
        o.data.color_attributes.remove(o.data.color_attributes[name])

if preview:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 320, 400
    scene.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.5, 0.55, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 2.0
    sun.rotation_euler = (math.radians(55), 0, math.radians(25))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO"
    hz = float(rig.data.bones["head"].head_local.z) + 0.2
    for name, loc, rot, scale in (("front", (0, -6, 0), (math.radians(90), 0, 0), 2.3),
                                  ("34", (4.2, -4.2, 0.3), (math.radians(86), 0, math.radians(45)), 2.3),
                                  ("face", (0, -6, hz), (math.radians(90), 0, 0), 0.8),
                                  ("face34", (3, -3, hz), (math.radians(90), 0, math.radians(45)), 0.8)):
        cam.location, cam.rotation_euler, cam.data.ortho_scale = loc, rot, scale
        scene.render.filepath = f"{preview}-{name}.png"
        bpy.ops.render.render(write_still=True)

# FF7's rest pose is a stance, and its head bone leans with it: intake swings each part onto its
# FF7 bone, so the head arrives tipped back. `--head-pitch` nods it forward here to land level.
PITCH = opt("--head-pitch", 0.0)
if PITCH:
    pivot = rig.data.bones["head"].head_local.copy()
    turn = (mathutils.Matrix.Translation(pivot) @ mathutils.Matrix.Rotation(math.radians(PITCH), 4, "X")
            @ mathutils.Matrix.Translation(-pivot))
    if face is not None:
        face.data.transform(turn)
    gi = figure.vertex_groups["head"].index if "head" in figure.vertex_groups else -1
    for v in figure.data.vertices:
        if any(g.group == gi for g in v.groups):
            v.co = turn @ v.co
    for k, v in marks.items():
        if k != "ipd":
            marks[k] = tuple(turn @ mathutils.Vector(v))

# the character's height in the game's units (the cast models come out at whatever size the
# generator gave them: Kramer a head taller than he is)
HEIGHT = opt("--height", 0.0)
if HEIGHT > 0:
    at = coords(figure)
    grow_ = HEIGHT / float(np.ptp(at[:, 2]))
    bpy.ops.object.select_all(action="DESELECT")
    for o in (rig, figure, face):
        if o is not None:
            o.scale = (grow_,) * 3
            o.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    marks = {k: (v * grow_ if k == "ipd" else tuple(c * grow_ for c in v)) for k, v in marks.items()}

# FF7's pelvis bone is short and intake takes at most 3x its length: bring the first spine joint
# down toward the hips (the rest pose only: the mesh doesn't move)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
eb = rig.data.edit_bones
joint = eb["hips"].head.lerp(eb["spine"].head, 0.72)
eb["hips"].tail = joint
eb["spine"].head = joint
bpy.ops.object.mode_set(mode="OBJECT")

for o in scene.objects:
    o.select_set(o is rig or o is figure or o is face)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animations=False, export_yup=True,
                          export_apply=False, export_skins=True, use_selection=True, export_materials="NONE",
                          export_vertex_color="ACTIVE", export_active_vertex_color_when_no_material=True)
# the marks as the .glb has them: Y up, facing +Z
marks = {k: (round(v, 5) if k == "ipd" else [round(v[0], 5), round(v[2], 5), round(-v[1], 5)]) for k, v in marks.items()}
print("GAME " + json.dumps({"out": out, "head": keep, "triangles": counts, "features": [f[0] for f in features],
                            "marks": marks}))

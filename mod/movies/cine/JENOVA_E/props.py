"""JENOVA_E's own props, modelled here from a few numbers each (tools/cine/stage.py
`c.prop(props.babs)`): Babs, the Mother Dough, as she floats in FF7's tank; her dough tentacles;
the plaque that reads BABS; and the holdout that keeps FF7's helmet in front of her.

Babs follows the mod's design for her (concept CA-45: a blonde bob, blue eyeshadow, pearls, a
pink shawl, a body of risen dough with dough tentacles), built from balls, tubes and a lathe: no
texture, no generated mesh. Her origin is the point between her eyes; she faces -y; metres.
"""
import math

import bmesh
import bpy
from mathutils import Vector

SKIN = (1.0, 0.72, 0.56)
BLUSH = (1.0, 0.52, 0.50)
BLONDE = (0.86, 0.66, 0.30)
LIPS = (0.74, 0.10, 0.16)
SHADOW = (0.36, 0.48, 0.92)
LASH = (0.10, 0.06, 0.05)
PEARL = (0.95, 0.94, 0.90)
BLOUSE = (0.50, 0.56, 0.86)
SHAWL = (0.84, 0.40, 0.44)
SHAWL2 = (0.74, 0.30, 0.38)
DOUGH = (0.95, 0.88, 0.70)
DOUGH_DARK = (0.80, 0.68, 0.46)
TOWEL = (0.96, 0.96, 0.94)
STRIPE = (0.30, 0.38, 0.75)


def _faces(verts):
    return {f for v in verts for f in v.link_faces}


def _ball(bm, centre, radii, mat, seg=20, rings=12):
    r = bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=1.0)
    for v in r["verts"]:
        v.co = Vector((centre[0] + v.co.x * radii[0], centre[1] + v.co.y * radii[1], centre[2] + v.co.z * radii[2]))
    for f in _faces(r["verts"]):
        f.material_index = mat
        f.smooth = True
    return r["verts"]


def _tube(bm, pts, radii, mat, seg=10):
    """A tube along `pts` with a radius at each, capped."""
    pts = [Vector(p) for p in pts]
    rings = []
    ref = Vector((0.0, 1.0, 0.0))
    for i, (p, r) in enumerate(zip(pts, radii)):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        if abs(t.dot(ref)) > 0.95:
            ref = Vector((1.0, 0.0, 0.0))
        u = t.cross(ref).normalized()
        w = t.cross(u)
        ref = w.cross(t) if w.cross(t).length > 0.1 else ref          # carry the frame along: no twist
        rings.append([bm.verts.new(p + (u * math.cos(2 * math.pi * k / seg) + w * math.sin(2 * math.pi * k / seg)) * r)
                      for k in range(seg)])
    for a, b in zip(rings, rings[1:]):
        for k in range(seg):
            f = bm.faces.new((a[k], a[(k + 1) % seg], b[(k + 1) % seg], b[k]))
            f.material_index = mat
            f.smooth = True
    for ring in (rings[0][::-1], rings[-1]):
        f = bm.faces.new(ring)
        f.material_index = mat
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=list(_faces([v for ring in rings for v in ring])))


def _box(bm, centre, size, mat):
    r = bmesh.ops.create_cube(bm, size=1.0)
    for v in r["verts"]:
        v.co = Vector((centre[0] + v.co.x * size[0], centre[1] + v.co.y * size[1], centre[2] + v.co.z * size[2]))
    for f in _faces(r["verts"]):
        f.material_index = mat


def _bob(bm, mat, centre=(0.0, 0.03), fringe=0.014, front=40.0, seg=48):
    """Her hair: a bob lathed about the upright axis through `centre` (x, y), cut off blunt at
    the jaw, with the face's opening taken out of the front below the fringe."""
    profile = [(0.0, 0.136), (0.065, 0.130), (0.108, 0.102), (0.130, 0.058), (0.138, 0.0), (0.141, -0.05),
               (0.139, -0.096), (0.128, -0.114), (0.104, -0.112)]
    rings = [[bm.verts.new((centre[0] + r * math.sin(2 * math.pi * k / seg), centre[1] - r * math.cos(2 * math.pi * k / seg), z))
              for k in range(seg)] for r, z in profile]
    for (ra, rb), ((_, za), (_, zb)) in zip(zip(rings, rings[1:]), zip(profile, profile[1:])):
        for k in range(seg):
            ang = math.degrees(2 * math.pi * (k + 0.5) / seg)
            ang = ang - 360 if ang > 180 else ang                      # 0 = straight in front of her
            if abs(ang) < front and (za + zb) / 2 < fringe:
                continue                                               # her face
            f = bm.faces.new((ra[k], ra[(k + 1) % seg], rb[(k + 1) % seg], rb[k]))
            f.material_index = mat
            f.smooth = True


def _stole(bm, mat, seg=56, around=14):
    """The shawl: one soft roll of cloth round her neck and shoulders, high at the sides, thinner
    and lower where it crosses in a V under the pearls."""
    rings = []
    for k in range(seg):
        th = 2 * math.pi * k / seg                      # 0 = in front of her
        d = math.degrees(th)
        d = abs(d - 360 if d > 180 else d)
        w = max(0.0, 1 - d / 46.0)
        w = w * w * (3 - 2 * w)                         # 1 at the front's middle
        big, a, b = 0.18, 0.115 * (1 - 0.5 * w), 0.105 * (1 - 0.5 * w)
        centre = Vector((1.36 * big * math.sin(th), 0.05 - 0.9 * big * math.cos(th), -0.125 - 0.11 * w))
        out = Vector((math.sin(th), -math.cos(th), 0.0))
        rings.append([bm.verts.new(centre + out * (a * math.cos(2 * math.pi * j / around)) + Vector((0, 0, b * math.sin(2 * math.pi * j / around))))
                      for j in range(around)])
    for i in range(seg):
        ra, rb = rings[i], rings[(i + 1) % seg]
        for j in range(around):
            f = bm.faces.new((ra[j], rb[j], rb[(j + 1) % around], ra[(j + 1) % around]))
            f.material_index = mat if (i // 2) % 2 == 0 else mat + 1          # knitted in two pinks
            f.smooth = True


def babs(c, towel=True):
    """Babs. Points: eyes (the origin), lips, crown, hip (the middle of the dough, where the
    tentacles hang from)."""
    mats = [c.principled("babs skin", SKIN, roughness=0.55), c.principled("babs hair", BLONDE, roughness=0.45),
            c.principled("babs lips", LIPS, roughness=0.35), c.principled("babs eyeshadow", SHADOW, roughness=0.6),
            c.principled("babs lash", LASH, roughness=0.6), c.principled("babs pearl", PEARL, roughness=0.15),
            c.principled("babs blouse", BLOUSE, roughness=0.7), c.principled("babs shawl", SHAWL, roughness=0.95),
            c.principled("babs shawl dark", SHAWL2, roughness=0.95),
            c.principled("babs dough", DOUGH, roughness=0.8), c.principled("babs rouge", BLUSH, roughness=0.7),
            c.principled("babs towel", TOWEL, roughness=0.9), c.principled("babs towel stripe", STRIPE, roughness=0.9)]
    for m in mats:
        m.use_backface_culling = False
    SK, HA, LI, SH, LA, PE, BL, SW, _SW2, DO, DP, TW, ST = range(13)
    bm = bmesh.new()
    # -- the head
    _ball(bm, (0, 0.025, -0.005), (0.097, 0.100, 0.115), SK, seg=28, rings=16)
    _ball(bm, (0, 0.004, -0.066), (0.074, 0.084, 0.070), SK, seg=24, rings=14)     # the jaw and what is under it
    for side in (1, -1):
        _ball(bm, (side * 0.052, -0.062, -0.034), (0.020, 0.010, 0.014), DP, seg=12, rings=8)      # rouge
    for side in (1, -1):
        _ball(bm, (side * 0.036, -0.0745, 0.011), (0.021, 0.008, 0.012), SH)        # eyeshadow on a closed lid
        lash = [(side * (0.036 + 0.019 * math.cos(a)), -0.080 + 0.004 * abs(math.cos(a)), -0.001 - 0.0065 * math.sin(a))
                for a in [math.pi * k / 8 for k in range(9)]]
        _tube(bm, lash, [0.0028] * 9, LA, seg=6)                                   # the lid's line, lashes down
    _ball(bm, (0, -0.083, -0.030), (0.015, 0.020, 0.018), SK)                      # nose
    _ball(bm, (0, -0.0765, -0.064), (0.027, 0.012, 0.0085), LI)                    # lipstick
    _ball(bm, (0, -0.0775, -0.0675), (0.024, 0.011, 0.007), LI)
    _bob(bm, HA)
    # -- neck and pearls
    _tube(bm, [(0, 0.03, -0.08), (0, 0.035, -0.19)], [0.052, 0.058], SK, seg=14)
    for k in range(17):
        a = math.radians(-112 + 14 * k)
        droop = 0.045 * math.cos(a / 1.25) ** 2 if abs(a) < math.radians(112) else 0.0
        _ball(bm, (0.09 * math.sin(a), 0.03 - 0.085 * math.cos(a), -0.155 - droop), (0.0135,) * 3, PE, seg=10, rings=6)
    # -- the blouse, her arms, and the shawl wrapped high round her shoulders, open in a V at the front
    _ball(bm, (0, 0.035, -0.37), (0.19, 0.145, 0.22), BL, seg=28, rings=16)
    for side in (1, -1):
        shoulder, elbow, wrist = (side * 0.25, 0.03, -0.27), (side * 0.31, -0.02, -0.46), (side * 0.245, -0.16, -0.55)
        _tube(bm, [shoulder, elbow, wrist], [0.058, 0.05, 0.036], BL, seg=12)
        _ball(bm, (wrist[0] - side * 0.012, wrist[1] - 0.03, wrist[2] - 0.012), (0.036, 0.04, 0.034), SK)
    _stole(bm, SW)
    if towel:                                                                      # the dish towel in her right hand
        x, y, z = -0.245, -0.205, -0.66
        _box(bm, (x, y, z), (0.10, 0.008, 0.19), TW)
        for dz in (-0.045, -0.07):
            _box(bm, (x, y - 0.0015, z + dz), (0.101, 0.008, 0.012), ST)
    # -- the Mother Dough: risen, lumpy, pitted
    hip = Vector((0.0, 0.035, -0.63))
    dough = _ball(bm, hip, (0.215, 0.19, 0.20), DO, seg=40, rings=24)
    pits = [(math.radians(a), math.radians(e), r) for a, e, r in
            [(0, -10, 0.045), (48, 12, 0.035), (-52, -22, 0.04), (95, -15, 0.035), (-100, 8, 0.03), (20, -48, 0.035),
             (-25, 28, 0.028), (150, -5, 0.04), (-150, -30, 0.035), (70, -50, 0.03)]]
    for v in dough:
        d = (v.co - hip)
        n = Vector((d.x / 0.215, d.y / 0.19, d.z / 0.20)).normalized()
        az, el = math.atan2(n.x, -n.y), math.asin(max(-1.0, min(1.0, n.z)))
        swell = 0.014 * math.sin(3 * az + 1.0) * math.cos(2 * el) + 0.010 * math.sin(5 * az - 2 * el + 0.5)
        dent = 0.0
        for pa, pe, pr in pits:
            centre = Vector((math.sin(pa) * math.cos(pe), -math.cos(pa) * math.cos(pe), math.sin(pe)))
            ang = n.angle(centre) * 0.2                                # metres along the surface, about
            if ang < pr:
                dent = max(dent, 0.034 * (1 - (ang / pr) ** 2) ** 2)
        v.co = v.co + n * (swell - dent)
    o = c.mesh_object("babs", bm, mats, smooth=True)
    return o, {"eyes": (0, 0, 0), "lips": (0, -0.08, -0.066), "crown": (0, 0.03, 0.13), "hip": tuple(hip)}


def tentacle(c, out=0.0, length=0.55, lean=28.0, curl=150.0, thick=0.05, seed=0):
    """One of her dough tentacles: it hangs from its root at the origin, leaning outward toward
    the compass direction `out` (degrees: 0 = toward the camera side, -y; 90 = her left) and
    curling up at its tip."""
    bm = bmesh.new()
    a = math.radians(out)
    side = Vector((math.sin(a), -math.cos(a), 0.0))
    n = 18
    p, pts, radii = Vector((0, 0, 0)), [], []
    for i in range(n + 1):
        t = i / n
        phi = math.radians(lean + curl * t * t + 10 * math.sin(seed * 1.7 + t * 6.0))
        pts.append(p.copy())
        radii.append(thick * (1 - t) ** 0.75 + 0.008)
        p = p + (side * math.sin(phi) - Vector((0, 0, 1)) * math.cos(phi)) * (length / n)
    _tube(bm, pts, radii, 0, seg=10)
    m = c.principled("babs tentacle", DOUGH, roughness=0.8)
    m.use_backface_culling = False
    o = c.mesh_object("tentacle", bm, [m], smooth=True)
    return o, {"root": (0, 0, 0), "tip": tuple(pts[-1])}


def plaque(c, title="BABS", small=("THE MOTHER DOUGH", "KEEP REFRIGERATED"), width=0.305, height=0.14):
    """The tank's plaque: a metal plate standing in the xz plane, facing -y, its middle at the
    origin, `title` in block letters and two small lines under it, as FF7's reads JENOVA."""
    plate = c.principled("plaque", (0.40, 0.50, 0.64), roughness=0.42, metallic=0.6)
    rim = c.principled("plaque rim", (0.62, 0.72, 0.84), roughness=0.3, metallic=0.7)
    ink = c.principled("plaque letters", (0.03, 0.05, 0.10), roughness=0.6)
    bm = bmesh.new()
    _box(bm, (0, 0.006, 0), (width, 0.012, height), 0)
    b = 0.008
    for cx, cz, sx, sz in ((0, height / 2 - b / 2, width, b), (0, -height / 2 + b / 2, width, b),
                           (-width / 2 + b / 2, 0, b, height), (width / 2 - b / 2, 0, b, height)):
        _box(bm, (cx, -0.002, cz), (sx, 0.006, sz), 1)
    for sx in (1, -1):
        for sz in (1, -1):
            _ball(bm, (sx * (width / 2 - 0.018), -0.004, sz * (height / 2 - 0.018)), (0.006, 0.004, 0.006), 1, seg=10, rings=6)

    def letters(text, size, z, spacing, bold):
        cu = bpy.data.curves.new("plaque text", "FONT")
        cu.body, cu.size, cu.align_x, cu.align_y = text, size, "CENTER", "CENTER"
        cu.space_character, cu.offset, cu.extrude = spacing, bold, 0.0015
        ob = bpy.data.objects.new("plaque text", cu)
        bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob)
        first = len(bm.verts)
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        new = bm.verts[first:]
        for v in new:                                   # the text lies in xy: stand it up, facing -y
            v.co = Vector((v.co.x, -0.003 - v.co.z, z + v.co.y))
        for f in _faces(new):
            f.material_index = 2
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)

    letters(title, height * 0.36, height * 0.17, 1.35, 0.0022)
    for i, line in enumerate(small):
        letters(line, height * 0.105, -height * 0.16 - i * height * 0.16, 1.1, 0.0005)
    o = c.mesh_object("plaque", bm, [plate, rim, ink])
    return o, {"centre": (0, 0, 0)}


def holdout(c, width=6.0, height=3.0):
    """A sheet that cuts whatever is behind it out of the render, so FF7's own picture shows
    there: its lower edge is the origin's height, it stands in the xz plane. FF7's helmet stays
    in front of Babs's hair."""
    bm = bmesh.new()
    _box(bm, (0, 0, height / 2), (width, 0.002, height), 0)
    m = bpy.data.materials.new("holdout")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    hold = nt.nodes.new("ShaderNodeHoldout")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(hold.outputs[0], out.inputs["Surface"])
    o = c.mesh_object("holdout", bm, [m])
    o.visible_shadow = False
    return o, {"edge": (0, 0, 0)}

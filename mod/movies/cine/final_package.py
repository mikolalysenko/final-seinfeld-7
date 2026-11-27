"""The Final Package (the mod's Meteor; concept CA-91-final-package), modelled here by recipe so
it can be edited here. Shared by the movies it is in (CANONON, METEOSKY, PARASHOT, RCKTHIT2,
METEOFIX): a cut says `import final_package as fp` and `c.prop(fp.package)`.

An enormous brown-paper parcel: a crumpled kraft box lumpy with the stumps inside it, thick
twine round it both ways with a bow on top, packing tape, the address label with its red and
white edge (TO: JERRY), a block of stamps under wavy cancellation lines, the big red
cancellation ring, FRAGILE in red, one corner torn open with stumps and packing peanuts
showing, and its edges charred and glowing. `fire` is the ring of flame it hangs in, a separate
prop a cut turns to the camera.

Everything is exaggerated to read at 320x224, where the whole parcel may be 50 pixels: the
twine is rope, the label and the ring are a third of a face, the torn flaps break the outline.

Units: the box is 1.5 x 1.0 x 0.8 (x long, y front to back, z up) about its centre; a cut
scales it with `prop.size`. The front (-y) has the label, the stamps and the ring; the torn
corner is the top back right (+x, +y, +z), so its flaps stand above the outline from the
front; the bow is on top.
"""
import math
import random

try:                                    # Blender's side: the model. fs7's side (plates, mattes) imports
    import bmesh                        # this module too, for `attached`, without Blender
    import bpy
    from mathutils import Vector, noise
except ImportError:
    bmesh = bpy = noise = None
    Vector = tuple

HX, HY, HZ = 0.75, 0.5, 0.4
ROUND = 0.05
TWINE_R = 0.03
TORN = Vector((HX, HY, HZ))             # the torn corner: top, back, right
TORN_R = 0.42

KRAFT = (0.47, 0.30, 0.15)
KRAFT_IN = (0.62, 0.45, 0.26)           # the paper's inside, where it is torn back
TAPE = (0.66, 0.52, 0.30)
TWINE = (0.74, 0.62, 0.40)
LABEL = (0.92, 0.90, 0.84)
RED = (0.62, 0.07, 0.05)
INK = (0.07, 0.07, 0.12)
LINER = (0.91, 0.73, 0.49)
CRUMB = (0.86, 0.49, 0.18)
BERRY = (0.13, 0.035, 0.085)
PEANUT = (0.93, 0.90, 0.80)
STAMPS = ((0.16, 0.30, 0.55), (0.20, 0.45, 0.24), (0.55, 0.16, 0.22))

FACES = {                               # origin, u, v, normal: (u, v) are a face's own right and up
    "front": ((0, -HY, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "back": ((0, HY, 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "top": ((0, 0, HZ), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "bottom": ((0, 0, -HZ), (1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "right": ((HX, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "left": ((-HX, 0, 0), (0, -1, 0), (0, 0, 1), (-1, 0, 0)),
}


def _bulge(p):
    """How far the paper stands off the box at p: lumps from what is inside, and crumple."""
    return 0.030 * noise.noise(p * 1.7 + Vector((3.1, 0.2, 7.7))) + 0.011 * noise.noise(p * 5.3)


def _skin(p, lift=0.0):
    """A point of the plain box -> the same point on the rounded, lumpy parcel, `lift` above it."""
    h = (HX - ROUND, HY - ROUND, HZ - ROUND)
    q = Vector([min(max(p[i], -h[i]), h[i]) for i in range(3)])
    d = Vector(p) - q
    n = d.normalized() if d.length > 1e-6 else Vector((0, 0, 1))
    return q + n * (ROUND + _bulge(Vector(p)) + lift)


def _on(face, u, v, lift=0.0):
    o, uu, vv, _ = FACES[face]
    return _skin(Vector(o) + Vector(uu) * u + Vector(vv) * v, lift)


def _patch(bm, face, u0, v0, u1, v1, mat, lift=0.006, step=0.06, inside=None):
    """A flat thing stuck on a face (a label, tape): a grid that follows the paper. `inside(u, v)`
    keeps only part of it (a ring, a wavy line)."""
    nu, nv = max(1, round((u1 - u0) / step)), max(1, round((v1 - v0) / step))
    grid = [[bm.verts.new(_on(face, u0 + (u1 - u0) * i / nu, v0 + (v1 - v0) * j / nv, lift)) for i in range(nu + 1)]
            for j in range(nv + 1)]
    for j in range(nv):
        for i in range(nu):
            if inside and not inside(u0 + (u1 - u0) * (i + 0.5) / nu, v0 + (v1 - v0) * (j + 0.5) / nv):
                continue
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])).material_index = mat


def _stroke(bm, face, pts, width, mat, lift=0.007, step=0.03, closed=False):
    """A band of the given width through (u, v) points of a face, following the paper: smooth
    at any distance, where `_patch`'s grid shows its steps from close by."""
    n = len(pts)
    fine = []
    for i in range(n if closed else n - 1):
        (u0, v0), (u1, v1) = pts[i], pts[(i + 1) % n]
        k = max(1, round(math.hypot(u1 - u0, v1 - v0) / step))
        fine += [(u0 + (u1 - u0) * j / k, v0 + (v1 - v0) * j / k) for j in range(k)]
    if not closed:
        fine.append(pts[-1])
    m = len(fine)
    pairs = []
    for i, (u, v) in enumerate(fine):
        a = fine[(i - 1) % m] if (closed or i > 0) else fine[i]
        b = fine[(i + 1) % m] if (closed or i < m - 1) else fine[i]
        d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
        nu, nv = -(b[1] - a[1]) / d * width / 2, (b[0] - a[0]) / d * width / 2
        pairs.append((bm.verts.new(_on(face, u - nu, v - nv, lift)), bm.verts.new(_on(face, u + nu, v + nv, lift))))
    for i in range(m if closed else m - 1):
        a, b = pairs[i], pairs[(i + 1) % m]
        bm.faces.new((a[0], a[1], b[1], b[0])).material_index = mat


def _tube(bm, pts, r, mat, closed=False, seg=6):
    """A rope along `pts`."""
    n = len(pts)
    rings = []
    up = Vector((0.3, 0.5, 0.8)).normalized()
    for i, p in enumerate(pts):
        a, b = pts[(i - 1) % n] if (closed or i > 0) else p, pts[(i + 1) % n] if (closed or i < n - 1) else p
        t = (Vector(b) - Vector(a)).normalized()
        s = t.cross(up)
        if s.length < 1e-3:
            s = t.cross(Vector((1, 0, 0)))
        s.normalize()
        w = s.cross(t)
        up = w
        rings.append([bm.verts.new(Vector(p) + (s * math.cos(2 * math.pi * k / seg) + w * math.sin(2 * math.pi * k / seg)) * r)
                      for k in range(seg)])
    for i in range(n if closed else n - 1):
        a, b = rings[i], rings[(i + 1) % n]
        for k in range(seg):
            f = bm.faces.new((a[k], a[(k + 1) % seg], b[(k + 1) % seg], b[k]))
            f.material_index = mat
            f.smooth = True


def _loop(axis, at, n=72):
    """The twine's path round the box in the plane `axis` = at ('x': round the short way,
    'y': round the long way), standing a rope's radius off the paper."""
    a, b = (HY, HZ) if axis == "x" else (HX, HZ)
    pts = []
    per = 2 * (2 * a + 2 * b)
    for i in range(n):
        s = per * i / n
        if s < 2 * a:
            u, v = -a + s, b
        elif s < 2 * a + 2 * b:
            u, v = a, b - (s - 2 * a)
        elif s < 4 * a + 2 * b:
            u, v = a - (s - 2 * a - 2 * b), -b
        else:
            u, v = -a, -b + (s - 4 * a - 2 * b)
        p = Vector((at, u, v)) if axis == "x" else Vector((u, at, v))
        pts.append(_skin(p, TWINE_R * 0.75))
    return pts


def _text(bm, body, face, u, v, height, mat, lift=0.01, track=1.0):
    """Lettering on a face (Blender's own font), its left end at (u, v), `height` tall."""
    cu = bpy.data.curves.new("t", "FONT")
    cu.body, cu.size, cu.space_character = body, 1.0, track
    ob = bpy.data.objects.new("t", cu)
    bpy.context.scene.collection.objects.link(ob)
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    tmp = bmesh.new()
    tmp.from_mesh(me)
    bmesh.ops.triangulate(tmp, faces=tmp.faces[:])
    cap = max((x.co.y for x in tmp.verts), default=1.0) or 1.0
    made = {x: bm.verts.new(_on(face, u + x.co.x * height / cap, v + x.co.y * height / cap, lift)) for x in tmp.verts}
    for f in tmp.faces:
        try:
            bm.faces.new([made[x] for x in f.verts]).material_index = mat
        except ValueError:
            pass
    width = max((x.co.x for x in tmp.verts), default=0.0) * height / cap
    tmp.free()
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(me)
    return width


def muffin_bottom(bm, base, axis, r, h, liner, crumb, berry):
    """A fluted baking cup with the cap torn off. Berries break up the exposed crumb."""
    up = axis.normalized()
    right = up.orthogonal().normalized()
    back = up.cross(right)
    h = min(h, r * 1.1)
    sides = 24

    def point(x, y, z):
        return bm.verts.new(base + right * x + back * y + up * z)

    def rim(z, radius, torn=False):
        row = []
        for k in range(sides):
            angle = 2 * math.pi * k / sides
            rr = radius * (1.0 if k % 2 else 0.89)
            lift = 0.08 * h * math.sin(angle * 5) if torn else 0.0
            row.append(point(rr * math.cos(angle), rr * math.sin(angle), z + lift))
        return row

    foot, lip, cake = rim(0, r * 0.68), rim(h * 0.76, r), rim(h, r * 0.94, True)
    for low, high, material in ((foot, lip, liner), (lip, cake, crumb)):
        for k in range(sides):
            j = (k + 1) % sides
            bm.faces.new((low[k], low[j], high[j], high[k])).material_index = material
    bm.faces.new(foot[::-1]).material_index = liner
    centre = point(0, 0, h * 0.91)
    for k in range(sides):
        bm.faces.new((cake[k], cake[(k+1) % sides], centre)).material_index = crumb
    for x, y, radius in ((-.36, .18, .20), (.32, .35, .14), (.13, -.41, .18)):
        ring = [point(r * (x + radius * math.cos(k * math.tau / 6)),
                      r * (y + radius * math.sin(k * math.tau / 6)), h * .98) for k in range(6)]
        cap = point(x*r, y*r, h * 1.08)
        for k in range(6):
            bm.faces.new((ring[k], ring[(k+1) % 6], cap)).material_index = berry


def _paper(name, color, rough=0.85, grain=0.0, glow=1.0):
    """A surface that chars and glows where the mesh's `burn` value is high."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    b.inputs["Roughness"].default_value = rough
    burn = nt.nodes.new("ShaderNodeAttribute")
    burn.attribute_name = "burn"
    fac = burn.outputs[2]
    char = nt.nodes.new("ShaderNodeValToRGB")                       # paper -> char
    char.color_ramp.elements[0].position, char.color_ramp.elements[0].color = 0.22, (*color, 1)
    char.color_ramp.elements[1].position, char.color_ramp.elements[1].color = 0.62, (0.035, 0.02, 0.015, 1)
    nt.links.new(fac, char.inputs[0])
    base = char.outputs[0]
    if grain:
        tex = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = grain, 3.0
        nt.links.new(tex.outputs["Object"], ns.inputs["Vector"])
        rng = nt.nodes.new("ShaderNodeMapRange")
        rng.inputs["To Min"].default_value, rng.inputs["To Max"].default_value = 0.72, 1.22
        nt.links.new(ns.outputs[0], rng.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
        mul.inputs[0].default_value = 1.0
        nt.links.new(char.outputs[0], mul.inputs[6])
        nt.links.new(rng.outputs[0], mul.inputs[7])
        fine = nt.nodes.new("ShaderNodeTexNoise")                   # fibres and creases: seen only from close by
        fine.inputs["Scale"].default_value, fine.inputs["Detail"].default_value = grain * 14.0, 5.0
        nt.links.new(tex.outputs["Object"], fine.inputs["Vector"])
        frng = nt.nodes.new("ShaderNodeMapRange")
        frng.inputs["From Min"].default_value, frng.inputs["From Max"].default_value = 0.3, 0.7
        frng.inputs["To Min"].default_value, frng.inputs["To Max"].default_value = 0.84, 1.1
        nt.links.new(fine.outputs[0], frng.inputs["Value"])
        mul2 = nt.nodes.new("ShaderNodeMix")
        mul2.data_type, mul2.blend_type = "RGBA", "MULTIPLY"
        mul2.inputs[0].default_value = 1.0
        nt.links.new(mul.outputs[2], mul2.inputs[6])
        nt.links.new(frng.outputs[0], mul2.inputs[7])
        base = mul2.outputs[2]
        both = nt.nodes.new("ShaderNodeMath")
        both.operation = "ADD"
        nt.links.new(ns.outputs[0], both.inputs[0])
        nt.links.new(fine.outputs[0], both.inputs[1])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.35
        nt.links.new(both.outputs[0], bump.inputs["Height"])
        nt.links.new(bump.outputs[0], b.inputs["Normal"])
    nt.links.new(base, b.inputs["Base Color"])
    ember = nt.nodes.new("ShaderNodeValToRGB")                      # where it glows
    e = ember.color_ramp.elements
    e[0].position, e[0].color = 0.40, (0, 0, 0, 1)
    e[1].position, e[1].color = 1.0, (1.0, 0.85, 0.4, 1)
    for pos, col in ((0.58, (0.55, 0.02, 0.0, 1)), (0.80, (1.0, 0.24, 0.02, 1))):
        k = e.new(pos)
        k.color = col
    nt.links.new(fac, ember.inputs[0])
    nt.links.new(ember.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = glow
    return m


def package(c, torn=True, burn=1.0, glow=1.6, letters=True, seed=3, cuts=15, cracks=0, crack_seed=7):
    """The Final Package about its centre. `torn`: the top back right corner is torn open.
    `burn`: how far in from its edges it is charred (0 none, 1 as designed, 2 far gone);
    `glow`: how bright the burning edges are. `cracks`: how many splits run across it where
    something hit it (METEOFIX, after Frank's rocket): grooves in the paper, charred and glowing
    inside, taped across here and there, stumps poking out (0, the default: none; give `cuts`
    50 or more so a groove has the vertices to sink). Points: centre, label, ring (the
    cancellation mark), bow, torn, and the six face centres (front, back, top, bottom, right,
    left); with cracks, also crack0, crack1, ... (a point on each split, on the front)."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    names = ["kraft", "kraft inside", "tape", "twine", "label", "red", "ink", "baking liner", "crumb", "peanut",
             "stamp a", "stamp b", "stamp c", "dark", "blueberry"]
    K, KIN, TP, TW, LB, RD, IK, BK, WD, PN, SA, SB, SC, DK, BERRY_MAT = range(len(names))
    cols = [KRAFT, KRAFT_IN, TAPE, TWINE, LABEL, RED, INK, LINER, CRUMB, PEANUT, *STAMPS, (0.05, 0.03, 0.02), BERRY]
    mats = [_paper(f"package {n}", col, rough=0.3 if n == "tape" else 0.85, grain=7.0 if n.startswith("kraft") else 0.0, glow=glow)
            for n, col in zip(names, cols)]

    # the splits: each is where a plane (through near the middle, its normal at random) meets
    # the paper, made wavy with noise; vertices near it sink in and glow (`burn` below)
    crng = random.Random(crack_seed)
    planes = []
    for k in range(cracks):
        n = Vector((crng.uniform(-1, 1), crng.uniform(-0.25, 0.25), crng.uniform(-1, 1))).normalized()
        planes.append((n, crng.uniform(-0.25, 0.25), crng.uniform(0.022, 0.034)))

    def crack_depth(p):
        best = 0.0
        for n, off, w in planes:
            d = abs(n.dot(p) - off + 0.05 * noise.noise(p * 4.0 + n * 3.0))
            best = max(best, 1.0 - d / w)
        return best
    # the box: a cube cut into a grid, rounded and made lumpy (and sunk along the splits, whose
    # depth each vertex keeps in a layer: the burn below reads it)
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    split = bm.verts.layers.float.new("split") if planes else None
    flat = {}
    for v in bm.verts:
        p = Vector((v.co.x * HX, v.co.y * HY, v.co.z * HZ))
        flat[v] = p
        v.co = _skin(p)
        t = crack_depth(p) if planes else 0.0
        if t > 0:
            v[split] = t
            v.co = v.co - v.co.normalized() * 0.05 * t ** 0.7
    for f in bm.faces:
        f.smooth = True
    if torn:
        # the hole: every face near the corner, to a ragged line
        gone = []
        for f in bm.faces:
            ctr = sum((flat[v] for v in f.verts), Vector()) / len(f.verts)
            if (ctr - TORN).length < TORN_R * (1 + 0.3 * noise.noise(ctr * 6.0)):
                gone.append(f)
        rim = {e for f in gone for e in f.edges if any(g not in gone for g in e.link_faces)}
        rim_pts = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in rim]
        bmesh.ops.delete(bm, geom=gone, context="FACES")
        # the paper torn back from it: flaps standing out past the outline
        inward = (-TORN).normalized()
        for a, b in rim_pts:
            if rnd.random() < 0.55:
                continue
            mid = (a + b) / 2
            out = (mid - (TORN + inward * TORN_R * 0.9)).normalized()
            tip = mid + out * rnd.uniform(0.09, 0.26) + Vector([rnd.uniform(-0.04, 0.04) for _ in range(3)])
            bm.faces.new((bm.verts.new(a), bm.verts.new(b), bm.verts.new(tip))).material_index = KIN
        # what is inside: a dark back wall across the corner (a triangle between the three edges
        # that meet there, just inside the paper), stumps standing on it, packing peanuts
        reach = TORN_R * 1.9
        tri = []
        for i in range(3):
            q = TORN.copy()
            q[i] -= math.copysign(reach, TORN[i])
            tri.append(q + (-q).normalized() * 0.05)
        bm.faces.new([bm.verts.new(q) for q in tri]).material_index = DK
        def inside_pt(spread=1.0):
            w = sorted((rnd.random(), rnd.random()))
            a, b_, c_ = w[0], w[1] - w[0], 1 - w[1]
            q = tri[0] * a + tri[1] * b_ + tri[2] * c_
            mid = (tri[0] + tri[1] + tri[2]) / 3
            return mid + (q - mid) * spread
        for k in range(8):
            base = inside_pt(0.0 if k == 0 else 0.62)
            lean = (-inward + Vector([rnd.uniform(-0.35, 0.35) for _ in range(3)])).normalized()
            muffin_bottom(bm, base, lean, rnd.uniform(0.085, 0.125), rnd.uniform(0.2, 0.36), BK, WD, BERRY_MAT)
        for k in range(18):
            ctr = inside_pt(0.8) - inward * rnd.uniform(0.04, 0.3)
            made = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.03)
            sq = Vector([rnd.uniform(0.6, 1.5) for _ in range(3)])
            for v in made["verts"]:
                v.co = ctr + Vector((v.co.x * sq.x, v.co.y * sq.y, v.co.z * sq.z))
                for f in v.link_faces:
                    f.material_index = PN

    crack_pts = []
    for k, (n, off, w) in enumerate(planes):
        # a point of the split on the front face (y = -HY): n.x u + n.z v = off + n.y HY
        rhs = off + n.y * HY
        if abs(n.x) >= abs(n.z):
            v0 = crng.uniform(-0.2, 0.2)
            u = (rhs - n.z * v0) / n.x
        else:
            u = crng.uniform(-0.5, 0.5)
            v0 = (rhs - n.x * u) / n.z
        u, v0 = max(min(u, HX - 0.15), -HX + 0.15), max(min(v0, HZ - 0.12), -HZ + 0.12)
        crack_pts.append((u, v0))
        dirn = Vector((n.x, n.z)).normalized()
        for j, du in enumerate((-0.35, 0.3)):                     # tape across it, two strips
            cu_, cv_ = u + du * -dirn.y, v0 + du * dirn.x
            if abs(cu_) > HX - 0.1 or abs(cv_) > HZ - 0.08:
                continue
            _stroke(bm, "front", [(cu_ - dirn.x * 0.1, cv_ - dirn.y * 0.1), (cu_ + dirn.x * 0.1, cv_ + dirn.y * 0.1)], 0.07, TP, lift=0.006)
        for j in range(1):                                         # a stump poking out of it
            t = crng.uniform(-0.3, 0.3)
            pu, pv = u + t * -dirn.y, v0 + t * dirn.x
            if abs(pu) > HX - 0.08 or abs(pv) > HZ - 0.06:
                continue
            base = _on("front", pu, pv, -0.04)
            lean = (Vector((0, -1, 0)) + Vector((crng.uniform(-0.4, 0.4), 0, crng.uniform(-0.4, 0.4)))).normalized()
            muffin_bottom(bm, base, lean, crng.uniform(0.03, 0.045), crng.uniform(0.07, 0.11), BK, WD, BERRY_MAT)

    # tape: down both ends, and odd strips where the paper was patched
    for face in ("right", "left"):
        _patch(bm, face, -0.07, -HZ + 0.03, 0.07, HZ - 0.03, TP, lift=0.004)
    _patch(bm, "top", -0.62, 0.18, -0.2, 0.3, TP, lift=0.004)
    _patch(bm, "front", -0.72, -0.34, -0.5, -0.24, TP, lift=0.004)
    _patch(bm, "back", -0.5, -0.06, 0.5, 0.06, TP, lift=0.004)

    # the address label: a red and white edge, the address as bars, TO: JERRY
    u0, v0, u1, v1 = 0.17, -0.31, 0.71, 0.1
    _patch(bm, "front", u0, v0, u1, v1, LB, lift=0.006)
    edge = 0.035
    def border(u, v):
        if u0 + edge < u < u1 - edge and v0 + edge < v < v1 - edge:
            return False
        return int((u + v) / 0.05) % 2 == 0
    _patch(bm, "front", u0, v0, u1, v1, RD, lift=0.009, step=0.0175, inside=border)
    if letters:
        _text(bm, "TO: JERRY", "front", u0 + 0.06, v1 - 0.14, 0.075, IK, lift=0.011)
    for k, w in enumerate((0.36, 0.3, 0.33)):
        vv = v1 - 0.2 - 0.055 * k
        _patch(bm, "front", u0 + 0.06, vv - 0.022, u0 + 0.06 + w, vv, IK, lift=0.011)

    # the stamps, top right, under wavy cancellation lines
    for k, mat in enumerate((SA, SB, SC)):
        su = 0.3 + 0.14 * k
        _patch(bm, "front", su, 0.16, su + 0.12, 0.34, LB, lift=0.006)
        _patch(bm, "front", su + 0.015, 0.175, su + 0.105, 0.325, mat, lift=0.009)
    for k in range(4):
        base = 0.2 + 0.035 * k
        _patch(bm, "front", 0.2, 0.15, 0.74, 0.36, IK, lift=0.012, step=0.012,
               inside=lambda u, v, base=base: abs(v - (base + 0.012 * math.sin(u * 38.0))) < 0.007)

    # the cancellation mark: a big red ring, a smaller one inside it, two bars across
    cu, cv, r = -0.36, 0.0, 0.27
    for rad, wd in ((r, 0.048), (r * 0.68, 0.026)):
        _stroke(bm, "front", [(cu + rad * math.cos(2 * math.pi * k / 96), cv + rad * math.sin(2 * math.pi * k / 96)) for k in range(96)],
                wd, RD, closed=True)
    q = r * 0.68 * math.sqrt(0.5)
    _stroke(bm, "front", [(cu - q, cv - q), (cu + q, cv + q)], 0.06, RD, lift=0.008)
    _stroke(bm, "front", [(cu - q, cv + q), (cu + q, cv - q)], 0.06, RD, lift=0.0085)

    # FRAGILE, and small labels
    if letters:
        _text(bm, "FRAGILE", "top", -0.66, -0.38, 0.17, RD, lift=0.008)
        _text(bm, "FRAGILE", "back", -0.6, -0.33, 0.2, RD, lift=0.008)
        _text(bm, "FRAGILE", "right", -0.42, -0.3, 0.13, RD, lift=0.008)
    for face, (a, b_, w, h) in (("top", (0.2, -0.42, 0.3, 0.2)), ("back", (0.1, 0.12, 0.42, 0.2)), ("left", (-0.4, -0.3, 0.28, 0.2)),
                                 ("bottom", (-0.3, -0.2, 0.6, 0.4))):
        _patch(bm, face, a, b_, a + w, b_ + h, LB, lift=0.006)
        for k in range(3):
            _patch(bm, face, a + 0.03, b_ + h - 0.05 - 0.05 * k, a + w * (0.85 - 0.15 * k), b_ + h - 0.03 - 0.05 * k, IK, lift=0.009)

    # twine: round it the long way and the short way, a bow where they cross on top
    kx = 0.05
    _tube(bm, _loop("y", -0.02), TWINE_R, TW, closed=True)
    _tube(bm, _loop("x", kx), TWINE_R, TW, closed=True)
    knot = _skin(Vector((kx, -0.02, HZ)), TWINE_R * 1.6)
    for side in (-1, 1):
        loop = []
        for k in range(15):
            t = k / 14
            a = math.pi * t
            loop.append(knot + Vector((side * (0.03 + 0.25 * math.sin(a)), side * 0.08 * math.sin(2 * a) - 0.05 * math.sin(a),
                                       0.02 + 0.13 * math.sin(a) ** 2 + 0.035 * math.sin(2 * a))))
        _tube(bm, loop, TWINE_R * 0.9, TW)
        tail = [knot + Vector((side * 0.02 + side * 0.2 * t, -0.03 - 0.26 * t, 0.03 + 0.07 * math.sin(math.pi * t) - 0.05 * t))
                for t in (0, 0.25, 0.5, 0.75, 1.0)]
        _tube(bm, tail, TWINE_R * 0.9, TW)
    made = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=TWINE_R * 1.9)
    for v in made["verts"]:
        v.co = v.co + knot
        for f in v.link_faces:
            f.material_index = TW

    # where it burns: in from every edge, raggedly, and round the tear
    layer = bm.verts.layers.float.new("burn")
    reach = 0.2 * max(burn, 1e-3)
    for v in bm.verts:
        p = v.co
        d = sorted(max(h - abs(x), 0.0) for h, x in zip((HX, HY, HZ), p))[1]          # how far from the nearest edge
        b = max(0.0, 1 - d / reach) ** 1.25 * (0.62 + 0.75 * noise.noise(p * 3.1 + Vector((9, 4, 2))))
        if torn:
            b = max(b, 0.42 * max(0.0, 1 - abs((p - TORN).length - TORN_R) / 0.1))
        b = b * min(burn, 1.0) if burn < 1 else b
        if planes and v[split] > 0:
            b = max(b, 1.05 * v[split] ** 0.6)                         # the splits burn inside whatever `burn` says
        v[layer] = min(max(b, 0.0), 1.0)
    o = c.mesh_object("final package", bm, mats)
    pts = {"centre": (0, 0, 0), "label": (0.44, -HY, -0.1), "ring": (-0.36, -HY, 0.0), "bow": (kx, -0.02, HZ + 0.12),
           "torn": tuple(TORN)}
    pts.update({k: f[0] for k, f in FACES.items()})
    if planes:
        pts.update({f"crack{k}": tuple(_on("front", u, v)) for k, (u, v) in enumerate(crack_pts)})
    return o, pts


def fire(c, inner=0.45, peak=0.72, swirl=1.6, streaks=7.0, speed=0.045, level=1.0, seed=0.0, name="package fire", strength=1.0):
    """The ring of flame the Package hangs in: a disc of radius 1 standing in the xz plane
    (seen along y; a cut aims its +y at the camera and sizes it), clear inside `inner`,
    brightest at `peak`, gone at the rim: a deep red that is solid from about a third of the
    way up to the peak (it hides FF7's Meteor behind it), with bright streaks running round
    it and moving. `strength`: how bright it glows (1 as designed; under 1 for a dim, smoky
    sky). Points: centre."""
    bm = bmesh.new()
    ring = [bm.verts.new((math.cos(2 * math.pi * k / 64), 0.0, math.sin(2 * math.pi * k / 64))) for k in range(64)]
    bm.faces.new(ring)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    tex = N("ShaderNodeTexCoord")
    flat = N("ShaderNodeVectorMath")
    flat.operation = "MULTIPLY"
    flat.inputs[1].default_value = (1, 0, 1)
    nt.links.new(tex.outputs["Object"], flat.inputs[0])
    rad = N("ShaderNodeVectorMath")
    rad.operation = "LENGTH"
    nt.links.new(flat.outputs[0], rad.inputs[0])
    unit = N("ShaderNodeVectorMath")
    unit.operation = "NORMALIZE"
    nt.links.new(flat.outputs[0], unit.inputs[0])
    sw = N("ShaderNodeVectorMath")
    sw.operation = "SCALE"
    sw.inputs["Scale"].default_value = swirl
    nt.links.new(unit.outputs[0], sw.inputs[0])
    rs = N("ShaderNodeMath")
    rs.operation = "MULTIPLY"
    rs.inputs[1].default_value = streaks
    nt.links.new(rad.outputs["Value"], rs.inputs[0])
    comb = N("ShaderNodeCombineXYZ")
    nt.links.new(rs.outputs[0], comb.inputs["Y"])
    vec = N("ShaderNodeVectorMath")
    vec.operation = "ADD"
    nt.links.new(sw.outputs[0], vec.inputs[0])
    nt.links.new(comb.outputs[0], vec.inputs[1])
    ns = N("ShaderNodeTexNoise")
    ns.noise_dimensions = "4D"
    ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = 1.0, 2.5
    ns.inputs["W"].default_value = seed
    nt.links.new(vec.outputs[0], ns.inputs["Vector"])
    streak = N("ShaderNodeMapRange")
    streak.inputs["From Min"].default_value, streak.inputs["From Max"].default_value = 0.42, 0.72
    nt.links.new(ns.outputs[0], streak.inputs["Value"])
    def band(lo, hi, a, b):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = lo, hi
        n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = a, b
        nt.links.new(rad.outputs["Value"], n.inputs["Value"])
        return n
    up, down = band(inner, peak, 0.0, 1.0), band(peak, 1.0, 1.0, 0.0)
    env = N("ShaderNodeMath")
    env.operation = "MULTIPLY"
    nt.links.new(up.outputs[0], env.inputs[0])
    nt.links.new(down.outputs[0], env.inputs[1])
    hot = N("ShaderNodeMath")                                        # the streaks, hottest where the ring is
    hot.operation = "MULTIPLY"
    nt.links.new(streak.outputs[0], hot.inputs[0])
    nt.links.new(env.outputs[0], hot.inputs[1])
    inten = N("ShaderNodeMath")                                      # over a deep red that is there all round
    inten.operation = "MULTIPLY_ADD"
    inten.inputs[1].default_value, inten.inputs[2].default_value = 0.9, 0.1
    nt.links.new(hot.outputs[0], inten.inputs[0])
    ramp = N("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.16, 0.0, 0.0, 1)
    e[1].position, e[1].color = 1.0, (1.0, 0.93, 0.62, 1)
    for pos, col in ((0.14, (0.42, 0.01, 0.0, 1)), (0.38, (0.95, 0.09, 0.01, 1)), (0.62, (1.0, 0.36, 0.04, 1)), (0.84, (1.0, 0.72, 0.2, 1))):
        k = e.new(pos)
        k.color = col
    nt.links.new(inten.outputs[0], ramp.inputs[0])
    alpha = N("ShaderNodeMath")                                      # solid wherever the ring is: it hides what is behind
    alpha.operation = "MULTIPLY"
    alpha.use_clamp = True
    alpha.inputs[1].default_value = 3.2 * level
    nt.links.new(env.outputs[0], alpha.inputs[0])
    em = N("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    nt.links.new(ramp.outputs[0], em.inputs["Color"])
    tr = N("ShaderNodeBsdfTransparent")
    mix = N("ShaderNodeMixShader")
    out = N("ShaderNodeOutputMaterial")
    nt.links.new(alpha.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    o = c.mesh_object(name, bm, [m])
    o.visible_shadow = False
    c.each_frame(lambda f, w=ns.inputs["W"]: setattr(w, "default_value", seed + f * speed))
    return o, {"centre": (0, 0, 0)}


def flicker(c, prop, glow=1.6, amount=0.18):
    """The Package's burning edges breathe: call once after `c.prop(fp.package, glow=...)`."""
    socks = [m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"] for m in prop.obj.data.materials]
    def step(f):
        g = glow * (1 + amount * (0.6 * math.sin(f * 0.9) + 0.4 * math.sin(f * 2.3 + 1.0)))
        for s in socks:
            s.default_value = g
    c.each_frame(step)


def facing(prop, frame, pos, camera, size, ease=None):
    """Key a `fire` disc at `pos`, turned to a camera standing at `camera`, `size` across (its radius)."""
    prop.key(frame, pos=pos, aim=tuple(2 * Vector(pos) - Vector(camera)), ease=ease)
    prop.size(frame, (size, size, size), ease=ease)


class Screen:
    """A fixed camera for an object keyed by where FF7's is in the picture: it stands at
    (0, -dist, 0) looking along +y, so a thing at depth 0 moves one unit for `zoom / dist`
    pixels of the 320 x 224 picture. `pos(px, py)` is the world point behind a pixel,
    `units(pixels)` a size in pixels as a length there; `depth` is further from the camera."""

    def __init__(self, c, frame, dist=30.0, zoom=300.0):
        self.dist, self.zoom = dist, zoom
        self.eye = (0.0, -dist, 0.0)
        c.camera.key(frame, pos=self.eye, target=(0, 0, 0), zoom=zoom)

    def pos(self, px, py, depth=0.0):
        k = (self.dist + depth) / self.zoom
        return ((px - 160.0) * k, depth, -(py - 112.0) * k)

    def units(self, pixels, depth=0.0):
        return pixels * (self.dist + depth) / self.zoom


def attached(mask, solid=9, grow=60):
    """Of a 0-1 mask (fs7's side, numpy), keep what is joined to a part at least `solid` pixels
    thick: a vehicle's hull and the thin skids and blades that hang off it stay, loose flecks
    (white-hot bits of FF7's own fire that a colour key lets through) go."""
    import numpy as np
    from PIL import Image, ImageFilter
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8))
    seed = m.filter(ImageFilter.MinFilter(solid)).filter(ImageFilter.MaxFilter(solid))
    lim = np.asarray(m)
    cur = np.minimum(np.asarray(seed), lim)
    for _ in range(grow):
        nxt = np.minimum(np.asarray(Image.fromarray(cur).filter(ImageFilter.MaxFilter(3))), lim)
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur.astype(np.float32) / 255

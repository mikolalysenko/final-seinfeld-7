"""NIVLSFS's props, modelled by recipe (docs/FMV.md "Cine"): Newman's mailbag and its strap, the
page of the delivery record that burns in his glove, the flame on its burning edge, and the fire
in his glasses. No textures and no generated meshes: boxes, ribbons and shader nodes.

The page's burn and the flames' movement are shader values set per frame (`c.each_frame`), so a
cut keys them as functions of the frame: `record(c, front=fn)`, `flame(c, speed=...)`."""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector


def _box(bm, size, at=(0, 0, 0), rot=(0, 0, 0), mat=0, bevel=0.0):
    """A box `size` (x, y, z) centred at `at`, turned `rot` degrees about x, y, z."""
    r = bmesh.ops.create_cube(bm, size=1.0)
    m = (Matrix.Translation(at) @ Matrix.Rotation(math.radians(rot[2]), 4, "Z") @ Matrix.Rotation(math.radians(rot[1]), 4, "Y")
         @ Matrix.Rotation(math.radians(rot[0]), 4, "X") @ Matrix.Diagonal((*size, 1.0)))
    verts = r["verts"]
    faces = {f for v in verts for f in v.link_faces}
    if bevel:
        edges = {e for v in verts for e in v.link_edges}
        bmesh.ops.transform(bm, matrix=m, verts=verts)
        out = bmesh.ops.bevel(bm, geom=list(edges), offset=bevel, segments=2, affect="EDGES")
        faces = set(out["faces"]) | {f for f in faces if f.is_valid}
    else:
        bmesh.ops.transform(bm, matrix=m, verts=verts)
    for f in faces:
        if f.is_valid:
            f.material_index = mat
    return verts


def mailbag(c, seed=3):
    """A letter carrier's satchel, full: a canvas bag with a leather flap and buckle, hung with
    its broad face in the yz plane (thin along x; +x is the side against his hip, -x the side
    that shows), its mouth at z = 0 and its body below. Letters, a manila envelope and a rolled
    magazine stand out of the mouth, oversized so that a 25-pixel bag still reads as mail.
    Points: mouth (the middle of its opening), front and back (where the strap leaves it)."""
    rnd = random.Random(seed)
    w, h, t = 0.38, 0.29, 0.15
    bm = bmesh.new()
    mats = [c.principled("mailbag canvas", (0.50, 0.47, 0.40), roughness=0.9),
            c.principled("mailbag leather", (0.30, 0.17, 0.08), roughness=0.6),
            c.principled("mailbag brass", (0.80, 0.62, 0.25), roughness=0.35, metallic=1.0),
            c.principled("letter white", (0.95, 0.94, 0.90), roughness=0.8),
            c.principled("letter cream", (0.93, 0.86, 0.68), roughness=0.8),
            c.principled("letter manila", (0.80, 0.62, 0.36), roughness=0.8),
            c.principled("letter stamp", (0.70, 0.12, 0.10), roughness=0.7),
            c.principled("magazine", (0.35, 0.50, 0.70), roughness=0.6)]
    _box(bm, (t, w, h), at=(0, 0, -h / 2), mat=0, bevel=0.03)                          # the bag, bulging
    _box(bm, (t * 1.12, w * 0.9, h * 0.5), at=(0, 0, -h * 0.62), mat=0, bevel=0.05)
    _box(bm, (0.012, w * 1.02, h * 0.46), at=(-t / 2 - 0.008, 0, -h * 0.20), mat=1, bevel=0.004)   # the flap, on the side that shows
    _box(bm, (0.012, 0.05, 0.06), at=(-t / 2 - 0.018, 0, -h * 0.40), mat=2)            # its buckle
    # the mail: envelopes on end, fanned, standing well clear of the mouth
    n = 9
    for i in range(n):
        u = (i + 0.5) / n - 0.5
        ew, eh = rnd.uniform(0.20, 0.27), rnd.uniform(0.11, 0.14)
        up = rnd.uniform(0.045, 0.12)
        x = u * t * 0.72
        rot = (rnd.uniform(-10, 10), rnd.uniform(-6, 6) + u * 10, rnd.uniform(-7, 7))
        kind = (3, 4, 3, 5, 3, 4, 3, 3, 5)[i]
        verts = _box(bm, (0.007, ew, eh * 1.9), at=(x, rnd.uniform(-0.04, 0.04), up - eh * 0.95 + eh * 0.95), rot=rot, mat=kind)
        del verts
        if kind != 5:                                                                  # a stamp in its corner
            _box(bm, (0.009, 0.035, 0.04), at=(x, ew * 0.32, up + eh * 0.55), rot=rot, mat=6)
    # a rolled magazine at the back end of the mouth
    r = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.032, radius2=0.032, depth=0.34)
    bmesh.ops.transform(bm, matrix=Matrix.Translation((0.0, -w * 0.36, 0.06)) @ Matrix.Rotation(math.radians(12), 4, "X"), verts=r["verts"])
    for f in {f for v in r["verts"] for f in v.link_faces}:
        f.material_index = 7
    o = c.mesh_object("mailbag", bm, mats)
    return o, {"mouth": (0, 0, 0), "front": (0, -w / 2, -0.02), "back": (0, w / 2, -0.02)}


def strap(c, top=(0.16, 0.0, 0.23), low=(-0.31, 0.0, -0.33), depth=0.21, width=0.05, lift=0.0):
    """The mailbag's strap: a flat leather band round his body, over one shoulder (`top`) and
    down to the other hip (`low`), in the chest bone's space (x left, -y forward, z up). It is
    an ellipse through those two points, `depth` metres deep front to back, the band lying flat
    on him. Points: top, low."""
    a, b = Vector(top), Vector(low)
    mid = (a + b) / 2
    u = (a - b) / 2
    v = Vector((0, 1, 0)) * depth
    nrm = u.normalized().cross(Vector((0, 1, 0))).normalized()
    bm = bmesh.new()
    n = 40
    rows = []
    for i in range(n):
        ang = 2 * math.pi * i / n
        p = mid + u * math.cos(ang) + v * math.sin(ang)
        rows.append((bm.verts.new(p - nrm * width / 2), bm.verts.new(p + nrm * width / 2)))
    for i in range(n):
        x, y = rows[i], rows[(i + 1) % n]
        bm.faces.new((x[0], x[1], y[1], y[0]))
    m = c.principled("mailbag strap", (0.36, 0.21, 0.10), roughness=0.6)
    m.use_backface_culling = False
    o = c.mesh_object("mailbag strap", bm, [m], smooth=True)
    return o, {"top": tuple(a), "low": tuple(b)}


# ---- fire and the burning page ------------------------------------------------------------------

class _Nodes:
    """A little shader-graph writer: `n.math("MULTIPLY", a, b)` with sockets or numbers."""

    def __init__(self, m):
        m.use_nodes = True
        self.nt = m.node_tree
        self.nt.nodes.clear()

    def new(self, kind, **props):
        node = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def put(self, sock, v):
        if isinstance(v, (int, float)):
            sock.default_value = v
        else:
            self.nt.links.new(v, sock)

    def math(self, op, a, b=0.0, clamp=False):
        node = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.put(node.inputs[0], a)
        self.put(node.inputs[1], b)
        return node.outputs[0]

    def smooth(self, v, lo, hi, a=0.0, b=1.0):
        """`v` mapped from lo-hi to a-b, smoothstepped and clamped."""
        node = self.new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
        self.put(node.inputs["Value"], v)
        node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = lo, hi
        node.inputs["To Min"].default_value, node.inputs["To Max"].default_value = a, b
        return node.outputs[0]

    def ramp(self, v, stops):
        node = self.new("ShaderNodeValToRGB")
        e = node.color_ramp.elements
        e[0].position, e[0].color = stops[0][0], (*stops[0][1], 1)
        e[1].position, e[1].color = stops[-1][0], (*stops[-1][1], 1)
        for pos, col in stops[1:-1]:
            e.new(pos).color = (*col, 1)
        self.put(node.inputs[0], v)
        return node.outputs[0]

    def xyz(self):
        tex = self.new("ShaderNodeTexCoord")
        sep = self.new("ShaderNodeSeparateXYZ")
        self.nt.links.new(tex.outputs["Object"], sep.inputs[0])
        return sep.outputs[0], sep.outputs[1], sep.outputs[2]

    def noise(self, x, y, z, scale=1.0, detail=2.0, w=0.0):
        comb = self.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.put(comb.inputs[i], v)
        ns = self.new("ShaderNodeTexNoise", noise_dimensions="4D")
        ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = scale, detail
        ns.inputs["W"].default_value = w
        self.nt.links.new(comb.outputs[0], ns.inputs["Vector"])
        return ns.outputs[0], ns.inputs["W"]

    def emit_over_clear(self, color, alpha, strength=1.0):
        em = self.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = strength
        self.put(em.inputs["Color"], color)
        tr = self.new("ShaderNodeBsdfTransparent")
        mix = self.new("ShaderNodeMixShader")
        self.put(mix.inputs[0], alpha)
        self.nt.links.new(tr.outputs[0], mix.inputs[1])
        self.nt.links.new(em.outputs[0], mix.inputs[2])
        out = self.new("ShaderNodeOutputMaterial")
        self.nt.links.new(mix.outputs[0], out.inputs["Surface"])


FIRE = [(0.0, (0.25, 0.02, 0.0)), (0.30, (0.85, 0.16, 0.01)), (0.55, (1.0, 0.45, 0.06)),
        (0.80, (1.0, 0.78, 0.30)), (1.0, (1.0, 0.96, 0.78))]


def flame(c, speed=0.11, seed=0.0, level=1.0, name="flame"):
    """A tongue of flame: a card in the xz plane (seen along y; a cut turns it to the camera),
    its base on z = 0, one unit wide and two tall, narrowing to its tip, licking upward: noise
    rising through it moves its edges and its tip. Hottest low in the middle. `level`: how solid.
    Points: base, tip."""
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in ((-1.0, 0, -0.1), (1.0, 0, -0.1), (1.0, 0, 2.3), (-1.0, 0, 2.3))]
    bm.faces.new(vs)
    m = bpy.data.materials.new(name)
    n = _Nodes(m)
    x, _y, z = n.xyz()
    rise = n.math("SUBTRACT", z, 0.0)
    wob, w1 = n.noise(n.math("MULTIPLY", x, 1.3), 0.0, n.math("MULTIPLY", z, 0.9), scale=1.6, detail=3.0, w=seed)
    shake = n.math("SUBTRACT", wob, 0.5)
    xx = n.math("ADD", x, n.math("MULTIPLY", shake, n.math("MULTIPLY", z, 0.55)))
    zz = n.math("ADD", z, n.math("MULTIPLY", shake, 0.9))
    width = n.math("MAXIMUM", n.math("POWER", n.math("SUBTRACT", 1.0, n.math("MULTIPLY", zz, 0.5), clamp=True), 0.8), 0.01)
    width = n.math("MULTIPLY", width, n.smooth(z, -0.1, 0.35, 0.55, 1.0))
    r = n.math("DIVIDE", n.math("ABSOLUTE", xx), width)
    body = n.math("MULTIPLY", n.smooth(r, 1.0, 0.45), n.smooth(zz, 2.0, 1.2))
    body = n.math("MULTIPLY", body, n.smooth(rise, -0.1, 0.12))
    heat = n.math("MULTIPLY", body, n.math("ADD", n.smooth(zz, 1.8, 0.0, 0.25, 1.0), n.math("MULTIPLY", n.smooth(r, 0.8, 0.0), 0.15)), clamp=True)
    n.emit_over_clear(n.ramp(heat, FIRE), n.math("MULTIPLY", body, 1.6 * level, clamp=True), strength=1.6)
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    o = c.mesh_object(name, bm, [m])
    o.visible_shadow = False
    c.each_frame(lambda f, w=w1: setattr(w, "default_value", seed + f * speed))
    return o, {"base": (0, 0, 0), "tip": (0, 0, 2.0)}


def lens_fire(c, radius=0.031, speed=0.09, seed=0.0, level=1.0, name="lens fire"):
    """The fire in one lens of his glasses: a disc in the xz plane facing -y (on the head bone it
    faces where he looks), an orange sheen over all of it with flames reflected in it, licking
    up, bright where they are. `level` scales how much of the eye behind it is hidden.
    Points: centre."""
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=28, radius=radius)
    for v in bm.verts:
        v.co = (v.co.x, 0.0, v.co.y)
    m = bpy.data.materials.new(name)
    n = _Nodes(m)
    x, _y, z = n.xyz()
    k = 1.0 / radius
    u, v = n.math("MULTIPLY", x, k), n.math("MULTIPLY", z, k)
    lick, w1 = n.noise(n.math("MULTIPLY", u, 1.1), 0.0, n.math("MULTIPLY", v, 0.6), scale=1.4, detail=3.0, w=seed)
    low = n.smooth(v, 1.0, -0.9, 0.35, 1.0)                     # the flames stand up from the bottom of the lens
    heat = n.math("MULTIPLY", n.smooth(lick, 0.38, 0.72), low, clamp=True)
    rim = n.smooth(n.math("ADD", n.math("MULTIPLY", u, u), n.math("MULTIPLY", v, v)), 1.0, 0.8)
    alpha = n.math("MULTIPLY", n.math("ADD", n.math("MULTIPLY", heat, 0.62 * level), 0.30 * level), rim, clamp=True)
    n.emit_over_clear(n.ramp(n.math("ADD", n.math("MULTIPLY", heat, 0.85), 0.12), FIRE), alpha, strength=1.45)
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = True
    o = c.mesh_object(name, bm, [m])
    o.visible_shadow = False
    c.each_frame(lambda f, w=w1: setattr(w, "default_value", seed + f * speed))
    return o, {"centre": (0, 0, 0)}


RECORD = dict(w=0.12, h=0.16)


def record(c, front, seed=5, name="delivery record"):
    """The last page of the delivery record: a carbon-copy form (pale yellow, a red heading band,
    blue ruled lines, a column of boxes) in the xz plane, x from 0 to w, z from 0 to h, printed
    on its -y side. It burns from its bottom-right corner (w, 0, 0): `front(frame)` is how far
    the fire has eaten toward the top-left corner, 0-1 of the diagonal; behind the front it is
    gone, at the front it glows, just ahead of it it chars. The burnt edge is ragged.
    Points: held (top left, where the fingers are), corner (the burning one), centre."""
    rnd = random.Random(seed)
    w, h = RECORD["w"], RECORD["h"]
    diag = math.hypot(w, h)
    bm = bmesh.new()
    nx, nz = 24, 32
    layer = bm.verts.layers.float.new("dist")
    grid = [[bm.verts.new((w * i / nx, 0.0, h * j / nz)) for i in range(nx + 1)] for j in range(nz + 1)]
    for j in range(nz):
        for i in range(nx):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
    wav = [(rnd.uniform(5, 9), rnd.uniform(0, 6.28), rnd.uniform(0.015, 0.03)) for _ in range(3)]
    for row in grid:
        for vtx in row:
            dx, dz = w - vtx.co.x, vtx.co.z
            ang = math.atan2(dz, dx)
            ragged = sum(a * math.sin(k * ang * 3 + p) for k, p, a in wav)
            vtx[layer] = (math.hypot(dx, dz) / diag) + ragged + rnd.uniform(-0.006, 0.006)
    m = bpy.data.materials.new(name)
    n = _Nodes(m)
    attr = n.new("ShaderNodeAttribute", attribute_name="dist")
    dist = attr.outputs[2]
    fv = n.new("ShaderNodeValue")
    fv.outputs[0].default_value = 0.0
    ahead = n.math("SUBTRACT", dist, fv.outputs[0])                 # > 0: not burnt yet
    x, _y, z = n.xyz()
    # the print: blue ruled lines, a red heading band, a column of boxes down the right
    lines = n.smooth(n.math("PINGPONG", n.math("MULTIPLY", z, 1.0 / 0.012), 0.5), 0.40, 0.48)
    lines = n.math("MULTIPLY", lines, n.smooth(z, h - 0.040, h - 0.044))
    lines = n.math("MULTIPLY", lines, n.math("MULTIPLY", n.smooth(x, 0.008, 0.012), n.smooth(x, w - 0.008, w - 0.012)))
    box = n.math("MULTIPLY", n.smooth(x, w - 0.048, w - 0.045), n.smooth(x, w - 0.034, w - 0.037))
    head = n.math("MULTIPLY", n.smooth(z, h - 0.036, h - 0.032), n.smooth(z, h - 0.012, h - 0.016))
    paper = (0.93, 0.88, 0.62)
    col = n.new("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
    col.inputs[6].default_value, col.inputs[7].default_value = (*paper, 1), (0.22, 0.30, 0.62, 1)
    n.put(col.inputs[0], n.math("MAXIMUM", lines, n.math("MULTIPLY", box, 0.7)))
    col2 = n.new("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
    n.put(col2.inputs[6], col.outputs[2])
    col2.inputs[7].default_value = (0.70, 0.10, 0.08, 1)
    n.put(col2.inputs[0], head)
    # the burn: char just ahead of the front, a glowing rim at it, nothing behind it
    char = n.smooth(ahead, 0.075, 0.0)
    col3 = n.new("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
    n.put(col3.inputs[6], col2.outputs[2])
    col3.inputs[7].default_value = (0.03, 0.018, 0.012, 1)
    n.put(col3.inputs[0], char)
    glow = n.smooth(ahead, 0.022, 0.0)
    b = n.new("ShaderNodeBsdfPrincipled")
    b.inputs["Roughness"].default_value = 0.85
    n.put(b.inputs["Base Color"], col3.outputs[2])
    n.put(b.inputs["Emission Color"], n.ramp(glow, [(0.0, (0.0, 0.0, 0.0)), (0.35, (0.6, 0.05, 0.0)), (0.75, (1.0, 0.35, 0.03)), (1.0, (1.0, 0.8, 0.35))]))
    b.inputs["Emission Strength"].default_value = 3.0
    n.put(b.inputs["Alpha"], n.smooth(ahead, -0.004, 0.004))
    out = n.new("ShaderNodeOutputMaterial")
    n.nt.links.new(b.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "DITHERED"
    m.use_backface_culling = False
    o = c.mesh_object(name, bm, [m])
    c.each_frame(lambda f, s=fv.outputs[0]: setattr(s, "default_value", float(front(f))))
    return o, {"held": (0.018, 0.0, h - 0.02), "corner": (w, 0.0, 0.0), "centre": (w / 2, 0.0, h / 2)}


def front_point(fr, spread=0.0):
    """A point on the page's burning edge (page space) when the front is at `fr` (0-1 of the
    diagonal): `spread` -1 to 1 runs along the arc from its bottom end to its top end."""
    w, h = RECORD["w"], RECORD["h"]
    diag = math.hypot(w, h)
    ang = math.atan2(h, w) * (1.0 + 0.55 * spread)
    ang = min(max(ang, 0.05), math.pi / 2 - 0.05)
    r = fr * diag
    return (w - r * math.cos(ang), 0.0, r * math.sin(ang))

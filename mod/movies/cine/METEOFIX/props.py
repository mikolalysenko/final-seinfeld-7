"""METEOFIX's own props (tools/cine/stage.py: `c.prop(props.stump, seed=3)`): what tumbles round
the Final Package after Frank's rocket hit it. Each builder takes the stage and returns the
object and its named points. Units are the Package's (its box is 1.5 x 1.0 x 0.8 before a cut
scales it); everything here is drawn fat, to read at 320 x 224.

The rocket carried the Festivus Pole and several million stumps (docs/STORY.md ch. 14): so the
debris is stumps, torn kraft and packing peanuts, the Pole itself, and the pickup slip Vandelay
never left ("Sorry we missed you")."""
import math
import random

import bmesh
import bpy
from mathutils import Vector, noise

import final_package as fp


def _mats(c, names_cols, glow=1.6):
    return [fp._paper(f"debris {n}", col, rough=0.85, grain=7.0 if n.startswith("kraft") else 11.0 if n == "bark" else 0.0, glow=glow)
            for n, col in names_cols]


def _burn_layer(bm, fn):
    layer = bm.verts.layers.float.new("burn")
    for v in bm.verts:
        v[layer] = min(max(fn(v.co), 0.0), 1.0)


def stump(c, seed=0, r=0.1, h=0.26, glow=1.6):
    """A torn blueberry muffin bottom tumbling in its pleated paper liner."""
    bm = bmesh.new()
    mats = _mats(c, [("liner", fp.LINER), ("crumb", fp.CRUMB), ("blueberry", fp.BERRY)], glow)
    fp.muffin_bottom(bm, Vector((0, 0, 0)), Vector((0, 0, 1)), r, h, 0, 1, 2)
    # Cream-and-blue pleats read as a bakery wrapper even under the red lighting.
    mats.append(c.principled("blue bakery stripe", (0.11, 0.34, 0.58), roughness=0.9))
    for k, panel in enumerate(face for face in bm.faces if face.material_index == 0 and len(face.verts) == 4):
        if k % 4 < 2:
            panel.material_index = 3
    _burn_layer(bm, lambda p: max(0.0, 0.08 - p.z / r))
    o = c.mesh_object(f"muffin bottom {seed}", bm, mats)
    return o, {"top": (0, 0, min(h, 1.1*r)), "foot": (0, 0, 0)}


def shard(c, seed=0, size=0.35, glow=1.6):
    """A torn sheet of the Package's kraft: a crumpled ragged polygon, printed side out (a
    stripe of tape or a scrap of the label's red edge on some), its torn rim charred and glowing.
    Points: centre."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    mats = _mats(c, [("kraft", fp.KRAFT), ("kraft inside", fp.KRAFT_IN), ("tape", fp.TAPE), ("red", fp.RED)], glow)
    n = 11
    rim = []
    for k in range(n):
        a = 2 * math.pi * k / n + rnd.uniform(-0.15, 0.15)
        rr = size * rnd.uniform(0.55, 1.0)
        rim.append((rr * math.cos(a), rr * 0.75 * math.sin(a)))
    rows = 4
    grid = []
    for j in range(rows + 1):
        t = j / rows
        grid.append([bm.verts.new((x * t, y * t, size * 0.18 * noise.noise(Vector((x * t * 6 + seed, y * t * 6, seed))))) for x, y in rim])
    centre = bm.verts.new((0, 0, 0))
    mark = rnd.choice((0, 0, 2, 3))
    for k in range(n):
        bm.faces.new((centre, grid[1][k], grid[1][(k + 1) % n])).material_index = 0
        for j in range(1, rows):
            f = bm.faces.new((grid[j][k], grid[j + 1][k], grid[j + 1][(k + 1) % n], grid[j][(k + 1) % n]))
            f.material_index = mark if (mark and j == 2 and k % 4 < 2) else 0
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=size * 0.03)
    _burn_layer(bm, lambda p: (math.hypot(p.x, p.y / 0.75) / size - 0.55) * 2.4)
    o = c.mesh_object(f"shard {seed}", bm, mats)
    return o, {"centre": (0, 0, 0)}


def peanut(c, seed=0, size=0.06):
    """A packing peanut: a squashed figure-eight of foam. Points: centre."""
    bm = bmesh.new()
    m = c.principled("peanut", fp.PEANUT, roughness=0.9)
    for dx in (-0.45, 0.45):
        made = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=size * 0.55)
        for v in made["verts"]:
            v.co = Vector((v.co.x * 1.1 + dx * size, v.co.y * 0.7, v.co.z * 0.8))
    o = c.mesh_object(f"peanut {seed}", bm, [m], smooth=True)
    return o, {"centre": (0, 0, 0)}


def festivus_pole(c, length=2.4, r=0.035):
    """The Festivus Pole: plain aluminium, no decoration (that is the point), on its round
    foot. Drawn a little fat. Points: top, foot."""
    bm = bmesh.new()
    m = c.principled("aluminium", (0.82, 0.83, 0.86), roughness=0.22, metallic=1.0)
    c.lathe(bm, [(0.0, 0.0), (r * 5.0, 0.0), (r * 5.0, r * 0.8), (r * 1.6, r * 1.6), (r, r * 3.0), (r, length), (r * 0.6, length + r * 0.5),
                 (0.0, length + r * 0.6)], segments=16, mat=0)
    o = c.mesh_object("festivus pole", bm, [m], smooth=True)
    return o, {"top": (0, length, 0), "foot": (0, 0, 0), "middle": (0, length / 2, 0)}


def notice(c, w=0.9, h=0.62):
    """The pickup slip: a card, a red band across the top lettered SORRY WE MISSED YOU, then
    lines to fill in, a box ticked. Faces -y (lettered side). Points: centre."""
    bm = bmesh.new()
    card = c.principled("slip card", (0.95, 0.93, 0.86), roughness=0.8)
    red = c.principled("slip red", (0.7, 0.06, 0.05), roughness=0.7)
    ink = c.principled("slip ink", (0.06, 0.06, 0.1), roughness=0.7)
    white = c.principled("slip white", (1.0, 1.0, 1.0), roughness=0.7)

    def quad(x0, z0, x1, z1, mat, y=0.0):
        vs = [bm.verts.new((x0, y, z0)), bm.verts.new((x1, y, z0)), bm.verts.new((x1, y, z1)), bm.verts.new((x0, y, z1))]
        bm.faces.new(vs).material_index = mat
    quad(-w / 2, -h / 2, w / 2, h / 2, 0)
    quad(-w / 2, -h / 2, w / 2, h / 2, 0, y=0.002)                         # the back, plain
    quad(-w / 2 + 0.03, h / 2 - 0.25, w / 2 - 0.03, h / 2 - 0.03, 1, y=-0.002)
    for k in range(3):
        z = h / 2 - 0.34 - 0.09 * k
        quad(-w / 2 + 0.06, z - 0.012, w / 2 - 0.2, z + 0.012, 2, y=-0.002)
    quad(w / 2 - 0.16, -h / 2 + 0.06, w / 2 - 0.06, -h / 2 + 0.16, 2, y=-0.002)

    def text(body, x, z, height, mat):
        cu = bpy.data.curves.new("t", "FONT")
        cu.body, cu.size = body, 1.0
        ob = bpy.data.objects.new("t", cu)
        bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        tmp = bmesh.new()
        tmp.from_mesh(me)
        bmesh.ops.triangulate(tmp, faces=tmp.faces[:])
        cap = max((v.co.y for v in tmp.verts), default=1.0) or 1.0
        wid = max((v.co.x for v in tmp.verts), default=1.0) * height / cap
        made = {v: bm.verts.new((x - wid / 2 + v.co.x * height / cap, -0.004, z + v.co.y * height / cap)) for v in tmp.verts}
        for f in tmp.faces:
            try:
                bm.faces.new([made[v] for v in f.verts]).material_index = mat
            except ValueError:
                pass
        tmp.free()
        bpy.data.objects.remove(ob)
        bpy.data.curves.remove(cu)
        bpy.data.meshes.remove(me)
    text("SORRY", 0.0, h / 2 - 0.135, 0.085, 3)
    text("WE MISSED YOU", 0.0, h / 2 - 0.232, 0.062, 3)
    o = c.mesh_object("pickup slip", bm, [card, red, ink, white])
    return o, {"centre": (0, 0, 0)}

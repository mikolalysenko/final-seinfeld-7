"""OPENINGE's own props, modelled here so they can be edited here (tools/cine/stage.py:
`c.prop(props.muffin_top, bitten=1)`). Each builder takes the stage and returns the object and
its named points. Metres; a prop's own axes are x across, y front to back, z up.

The muffins are the mod's (concept CA-90): a golden sugared top with a few blueberries on a
pale stump in white fluted paper. They are a little over life size, as everything a hand holds
in these movies is, so they read at 320x224.
"""
import math
import random

import bmesh
import bpy

TOP_R, TOP_H = 0.062, 0.04            # the top: wider than the stump it sat on
CUP_R0, CUP_R1, CUP_H = 0.03, 0.043, 0.055

GOLD = (0.5, 0.21, 0.035)
CRUMB = (0.93, 0.78, 0.48)
PAPER = (0.9, 0.88, 0.84)
BERRY = (0.07, 0.07, 0.22)
KRAFT = (0.55, 0.39, 0.22)


def _ring(bm, r, z, n, wobble=0.0, phase=0.0, flute=0.0):
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        rr = r * (1 + wobble * math.sin(3 * a + phase) + 0.6 * wobble * math.sin(5 * a + 2 * phase))
        if flute and i % 2:
            rr *= 1 - flute
        out.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
    return out


def _skin(bm, rings, mat):
    n = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            f = bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
            f.material_index = mat
            f.smooth = True


def _dome(bm, r, h, n=20, rows=6, z0=0.0, wobble=0.05, phase=0.0, mat=0, lip=0.012):
    """A muffin top: a lip that hangs over the stump, then a lumpy dome. Returns its rings."""
    rings = [_ring(bm, r * 0.72, z0 - lip * 0.2, n, wobble, phase), _ring(bm, r, z0 + lip * 0.5, n, wobble, phase)]
    for k in range(1, rows):
        t = k / rows
        rings.append(_ring(bm, r * math.cos(t * math.pi / 2) ** 0.8, z0 + lip * 0.5 + (h - lip * 0.5) * math.sin(t * math.pi / 2),
                           n, wobble * (1 - t), phase))
    _skin(bm, rings, mat)
    cap = bm.verts.new((0, 0, z0 + h))
    last = rings[-1]
    for i in range(n):
        f = bm.faces.new((last[i], last[(i + 1) % n], cap))
        f.material_index = mat
        f.smooth = True
    under = bm.faces.new(rings[0][::-1])
    under.material_index = mat
    return rings


def _berries(bm, spots, r=0.0085, mat=1):
    for x, y, z in spots:
        made = bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=5, radius=r)
        for v in made["verts"]:
            v.co.x += x
            v.co.y += y
            v.co.z += z
            for f in v.link_faces:
                f.material_index = mat
                f.smooth = True


def _bite(bm, centre, radius, mat):
    """Scoop a bite out: everything inside the sphere is pushed back onto it and shows crumb."""
    cx, cy, cz = centre
    moved = set()
    for v in bm.verts:
        d = math.sqrt((v.co.x - cx) ** 2 + (v.co.y - cy) ** 2 + (v.co.z - cz) ** 2)
        if d < radius:
            k = radius / max(d, 1e-6)
            v.co.x, v.co.y, v.co.z = cx + (v.co.x - cx) * k, cy + (v.co.y - cy) * k, cz + (v.co.z - cz) * k
            moved.add(v)
    for f in bm.faces:
        if sum(v in moved for v in f.verts) >= 2:
            f.material_index = mat


def muffin_top(c, bitten=0, seed=1):
    """The top of a muffin, its underside at the origin, dome up. `bitten`: 0 whole, 1 a bite
    out of its -y edge (the side she eats from), 2 two bites: not much left. Points: centre,
    edge (where the first bite goes), under."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    mats = [c.principled("muffin top", GOLD, roughness=0.55), c.principled("blueberry", BERRY, roughness=0.3),
            c.principled("muffin crumb", CRUMB, roughness=0.9)]
    _dome(bm, TOP_R, TOP_H, phase=rnd.uniform(0, 6))
    _berries(bm, [(0.022, 0.012, TOP_H * 0.9), (-0.024, 0.02, TOP_H * 0.82), (0.004, -0.03, TOP_H * 0.8),
                  (-0.03, -0.014, TOP_H * 0.72)])
    if bitten >= 1:
        _bite(bm, (0.0, -TOP_R * 1.1, TOP_H * 0.45), TOP_R * 0.55, 2)
    if bitten >= 2:
        _bite(bm, (TOP_R * 0.95, -TOP_R * 0.5, TOP_H * 0.45), TOP_R * 0.55, 2)
    o = c.mesh_object("muffin top", bm, mats)
    return o, {"centre": (0, 0, TOP_H / 2), "edge": (0, -TOP_R, TOP_H * 0.4), "under": (0, 0, 0)}


def muffin_stump(c):
    """What is left when the top is gone: pale cake in its white fluted paper, the bottom at
    the origin. Points: centre, top (where the top sat), bottom."""
    bm = bmesh.new()
    mats = [c.principled("muffin paper", PAPER, roughness=0.8), c.principled("muffin crumb", CRUMB, roughness=0.9)]
    n = 24
    rings = [_ring(bm, CUP_R0, 0.0, n, flute=0.05), _ring(bm, (CUP_R0 + CUP_R1) / 2, CUP_H * 0.5, n, flute=0.09),
             _ring(bm, CUP_R1, CUP_H, n, flute=0.12)]
    _skin(bm, rings, 0)
    bm.faces.new(rings[0][::-1]).material_index = 0
    cake = [_ring(bm, CUP_R1 * 0.93, CUP_H * 0.96, n), _ring(bm, CUP_R1 * 0.6, CUP_H * 1.06, n)]
    _skin(bm, cake, 1)
    bm.faces.new(cake[-1]).material_index = 1
    o = c.mesh_object("muffin stump", bm, mats)
    return o, {"centre": (0, 0, CUP_H / 2), "top": (0, 0, CUP_H), "bottom": (0, 0, 0)}


def bakery_bag(c, w=0.21, d=0.13, h=0.25, tops=3):
    """A brown paper bakery bag on two paper handles, a few muffin tops showing over its edge:
    what Elaine carries on her arm where Aerith carries the flower basket. Its bottom is at the
    origin; it hangs from `hang`, the top of the handles' loop. Points: centre, bottom, mouth
    (the middle of its open top), hang."""
    bm = bmesh.new()
    mats = [c.principled("bakery bag", KRAFT, roughness=0.85), c.principled("bakery bag inside", (0.33, 0.23, 0.13), roughness=0.9),
            c.principled("muffin top", GOLD, roughness=0.55), c.principled("blueberry", BERRY, roughness=0.3)]
    # the body: a box that narrows a little to its base, the rim cut in a shallow zigzag
    cols = 8
    rim, base = [], []
    for sx, sy, across in ((-1, -1, True), (1, -1, False), (1, 1, True), (-1, 1, False)):
        for k in range(cols):
            t = k / cols
            if across:
                x, y = sx * (w / 2) * (1 - 2 * t), sy * d / 2
            else:
                x, y = sx * w / 2, sy * (d / 2) * (1 - 2 * t) * -1
            z = h + (0.008 if k % 2 else -0.004)
            rim.append(bm.verts.new((x, y, z)))
            base.append(bm.verts.new((x * 0.86, y * 0.82, 0.0)))
    n = len(rim)
    for i in range(n):
        f = bm.faces.new((base[i], base[(i + 1) % n], rim[(i + 1) % n], rim[i]))
        f.material_index = 0
    bm.faces.new(base[::-1]).material_index = 0
    # its dark inside, seen through the open top between the muffins
    bm.faces.new([bm.verts.new((v.co.x * 0.97, v.co.y * 0.97, h - 0.03)) for v in rim]).material_index = 1
    # two handles: flat paper loops over the long sides, tall enough for her forearm to pass cleanly above the muffins
    for sy in (-1, 1):
        prev = None
        for k in range(11):
            a = math.pi * k / 10
            x, z = -0.058 * math.cos(a), h + 0.115 * math.sin(a)
            y = sy * (d / 2) * (1 - 0.72 * math.sin(a))
            pair = (bm.verts.new((x - 0.006, y, z)), bm.verts.new((x + 0.006, y, z)))
            if prev:
                bm.faces.new((prev[0], prev[1], pair[1], pair[0])).material_index = 0
            prev = pair
    # the muffins in it: their tops stand over the rim
    for i in range(tops):
        x = (i - (tops - 1) / 2) * w * 0.3
        before = set(bm.verts)
        _dome(bm, TOP_R * 0.95, TOP_H, z0=h - 0.018 + 0.012 * (i % 2), phase=1.7 * i, mat=2)
        for v in set(bm.verts) - before:
            v.co.x += x
            v.co.y += 0.012 * (1 if i % 2 else -1)
        _berries(bm, [(x + 0.018, 0.0, h + 0.012 * (i % 2) + TOP_H * 0.55), (x - 0.02, 0.02, h + TOP_H * 0.45)], mat=3)
    o = c.mesh_object("bakery bag", bm, mats)
    return o, {"centre": (0, 0, h / 2), "bottom": (0, 0, 0), "mouth": (0, 0, h), "hang": (0, 0, h + 0.115)}


def crumb(c, seed=0, size=0.006):
    """A crumb of muffin: a small rough lump. Points: centre."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=size * rnd.uniform(0.6, 1.3))
    for v in bm.verts:
        v.co *= rnd.uniform(0.6, 1.3)
    o = c.mesh_object("crumb", bm, [c.principled("muffin crumb", CRUMB if seed % 3 else GOLD, roughness=0.9)])
    return o, {"centre": (0, 0, 0)}


def title_card(c, image="mod/graphics/source/title.png", width=1.0, pale=(0.95, 0.94, 0.9), edge=3):
    """The title art as a card to stand in front of the camera (in the xz plane, seen from
    -y, `width` metres wide, its middle at the origin): the title screen's picture (dark
    lettering on white paper) with the paper taken out, the dark lettering turned `pale` so it
    reads over Midgar at night, and a soft dark edge of `edge` pixels round everything. The
    card shines by itself; no light falls on it. Points: centre."""
    import numpy as np
    from pathlib import Path
    path = Path(image)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[4] / path
    src = bpy.data.images.load(str(path))
    iw, ih = src.size
    px = np.empty(iw * ih * 4, np.float32)
    src.pixels.foreach_get(px)
    px = px.reshape(ih, iw, 4)
    rgb = px[..., :3]
    lo, hi = rgb.min(-1), rgb.max(-1)
    alpha = np.clip((1.0 - lo) / 0.12, 0, 1)                    # how far from white paper
    alpha[(hi - lo < 0.08) & (lo > 0.8)] = 0.0                   # near-white greys are paper too
    dark = np.clip((0.3 - hi) / 0.18, 0, 1)                      # black lettering...
    out = rgb * (1 - dark[..., None]) + np.array(pale, np.float32) * dark[..., None]      # ...turned pale
    # un-mix the paper from soft edges, so a letter's rim is its own colour and not grey
    a3 = np.maximum(alpha, 1e-3)[..., None]
    out = np.where(dark[..., None] > 0.5, out, np.clip((out - (1 - a3)) / a3, 0, 1))
    # a dark edge: the alpha spread a few pixels, under the picture
    spread = alpha.copy()
    for _ in range(edge * max(iw // 640, 1)):
        p = np.pad(spread, 1, mode="edge")
        spread = np.maximum.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    for _ in range(2):
        p = np.pad(spread, 1, mode="edge")
        spread = (p[1:-1, 1:-1] * 2 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 6
    edge_a = spread * 0.85
    final_a = alpha + edge_a * (1 - alpha)
    final = out * (alpha / np.maximum(final_a, 1e-3))[..., None]             # the edge itself is black
    img = bpy.data.images.new("title card", iw, ih, alpha=True)
    img.pixels.foreach_set(np.concatenate([final, final_a[..., None]], -1).astype(np.float32).ravel())
    height = width * ih / iw
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("uv")
    corners = [((-width / 2, 0, -height / 2), (0, 0)), ((width / 2, 0, -height / 2), (1, 0)),      # seen from -y, +x is on the right
               ((width / 2, 0, height / 2), (1, 1)), ((-width / 2, 0, height / 2), (0, 1))]
    f = bm.faces.new([bm.verts.new(co) for co, _ in corners])
    for loop, (_, t) in zip(f.loops, corners):
        loop[uv].uv = t
    m = bpy.data.materials.new("title card")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"
    em = nt.nodes.new("ShaderNodeEmission")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], outn.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    o = c.mesh_object("title card", bm, [m])
    o.visible_shadow = False
    return o, {"centre": (0, 0, 0)}

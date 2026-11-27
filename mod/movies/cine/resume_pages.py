"""George's fabricated resume (concept CA-91-resume), modelled here by recipe: the loose pages
that drift among the islands of Jerry's mind in ZMIND11, ZMIND21 and ZMIND31 (a cut says
`import resume_pages as rp` and `c.prop(rp.page, seed=2)`).

A typed page: a photo box and a heading block at the top, sections of typed lines (bars: they
read as texture, never as text), and red pen all over it (a ring round a claim, a tick, a
line struck through, a cross over the last section, an arrow). `sheets=3` is the stapled set.
The paper is a little curled and gives off a little light of its own, so it reads in the
green dark.

Units: one page is 0.77 wide and 1.0 tall, standing in the xz plane about its centre, its
face to -y; a cut sizes it with `prop.size`.
"""
import math
import random

import bmesh

W, H = 0.77, 1.0
PAPER = (0.93, 0.91, 0.85)
BACK = (0.80, 0.78, 0.72)
INK = (0.13, 0.13, 0.16)
GREY = (0.42, 0.42, 0.45)
RED = (0.82, 0.07, 0.05)
STEEL = (0.6, 0.62, 0.66)


def _surf(u, v, curl, phase, lift=0.0, back=0.0):
    """Page coordinates (u across, v up, both about the middle) -> a point on the curled sheet."""
    bend = curl * (0.55 * math.sin((u / W + 0.5) * math.pi * 0.9 + phase) + 0.45 * math.sin((u / W + v / H) * 1.7 + 2 * phase))
    return (u, bend - lift + back, v)


def _strip(bm, pts, width, mat, curl, phase, lift, back=0.0, step=0.05):
    """A stroke of the given width through page points (a typed line, a pen line)."""
    for (u0, v0), (u1, v1) in zip(pts, pts[1:]):
        n = max(1, round(math.hypot(u1 - u0, v1 - v0) / step))
        d = math.hypot(u1 - u0, v1 - v0) or 1.0
        px, pz = -(v1 - v0) / d * width / 2, (u1 - u0) / d * width / 2
        prev = None
        for i in range(n + 1):
            t = i / n
            u, v = u0 + (u1 - u0) * t, v0 + (v1 - v0) * t
            pair = (bm.verts.new(_surf(u - px, v - pz, curl, phase, lift, back)), bm.verts.new(_surf(u + px, v + pz, curl, phase, lift, back)))
            if prev:
                bm.faces.new((prev[0], prev[1], pair[1], pair[0])).material_index = mat
            prev = pair


def _block(bm, u0, v0, u1, v1, mat, curl, phase, lift, back=0.0):
    _strip(bm, [(u0, (v0 + v1) / 2), (u1, (v0 + v1) / 2)], abs(v1 - v0), mat, curl, phase, lift, back)


def _sheet(bm, curl, phase, back, mats, rnd, marks, printed=True):
    P, B, I, G, R = mats
    nu, nv = 8, 10
    for face, lift, mat in ((0, 0.0, P), (1, -0.002, B)):
        grid = [[bm.verts.new(_surf(-W / 2 + W * i / nu, -H / 2 + H * j / nv, curl, phase, lift, back)) for i in range(nu + 1)]
                for j in range(nv + 1)]
        for j in range(nv):
            for i in range(nu):
                q = (grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
                f = bm.faces.new(q if face == 0 else q[::-1])
                f.material_index, f.smooth = mat, True
    if not printed:
        return
    L = 0.004
    left, right, top = -W / 2 + 0.07, W / 2 - 0.07, H / 2 - 0.07
    _block(bm, left, top - 0.17, left + 0.14, top, G, curl, phase, L, back)                   # the photo
    _block(bm, left + 0.19, top - 0.045, right - 0.05, top, I, curl, phase, L, back)          # the name
    for k in range(2):
        _block(bm, left + 0.19, top - 0.1 - 0.05 * k, right - 0.12 - 0.1 * k, top - 0.08 - 0.05 * k, G, curl, phase, L, back)
    rows = []
    v = top - 0.25
    for sec in range(4):
        _block(bm, left, v - 0.028, left + rnd.uniform(0.16, 0.26), v, I, curl, phase, L, back)   # a section's heading
        v -= 0.055
        for _ in range(rnd.choice((2, 3, 3))):
            end = right - rnd.uniform(0.0, 0.22)
            _block(bm, left + 0.04, v - 0.016, end, v, G, curl, phase, L, back)
            rows.append((left + 0.04, end, v - 0.008))
            v -= 0.038
        v -= 0.025
    pen, PL = 0.016, 0.007
    if "ring" in marks:                                                                       # a ring round a claim
        a0, a1, vv = rows[1]
        cu, cv, ru, rv = (a0 + a1) / 2, vv - 0.012, (a1 - a0) / 2 + 0.035, 0.05
        ring = [(cu + ru * math.cos(t) * (1 + 0.04 * math.sin(3 * t)), cv + rv * math.sin(t)) for t in [2 * math.pi * k / 22 + 0.3 for k in range(24)]]
        _strip(bm, ring, pen, R, curl, phase, PL, back, step=0.03)
    if "strike" in marks:                                                                     # a line struck through
        a0, a1, vv = rows[min(4, len(rows) - 1)]
        _strip(bm, [(a0 - 0.02, vv - 0.006), ((a0 + a1) / 2, vv + 0.006), (a1 + 0.02, vv - 0.004)], pen, R, curl, phase, PL, back)
    if "tick" in marks:
        a0, a1, vv = rows[min(6, len(rows) - 1)]
        _strip(bm, [(right - 0.04, vv + 0.01), (right - 0.01, vv - 0.035), (right + 0.045, vv + 0.06)], pen, R, curl, phase, PL, back)
    if "cross" in marks:                                                                      # the last section crossed out
        b0 = rows[-1][2] - 0.03
        t0 = rows[-3][2] + 0.03 if len(rows) >= 3 else b0 + 0.12
        _strip(bm, [(left + 0.02, t0), (right - 0.1, b0)], pen, R, curl, phase, PL, back)
        _strip(bm, [(left + 0.02, b0), (right - 0.1, t0)], pen, R, curl, phase, PL, back)
    if "arrow" in marks:
        a0, a1, vv = rows[2]
        tip = (a1 + 0.03, vv)
        _strip(bm, [(right + 0.03, vv + 0.11), (right + 0.02, vv + 0.04), tip], pen, R, curl, phase, PL, back)
        _strip(bm, [(tip[0] + 0.05, tip[1] + 0.035), tip, (tip[0] - 0.005, tip[1] + 0.06)], pen, R, curl, phase, PL, back)


def page(c, seed=0, marks=("ring", "strike", "tick", "cross", "arrow"), curl=0.05, sheets=1, glow=0.22):
    """One resume page (or, `sheets` > 1, the stapled set) about its centre, its face to -y.
    `seed`: which page (its lines and curl); `marks`: the red pen on it; `glow`: the light it
    gives off. Points: centre, top, bottom, corner (the stapled one, top left)."""
    rnd = random.Random(seed)
    bm = bmesh.new()
    mats = [c.principled("resume paper", PAPER, roughness=0.9, emission=PAPER, strength=glow),
            c.principled("resume back", BACK, roughness=0.9, emission=BACK, strength=glow * 0.8),
            c.principled("resume type", INK, roughness=0.8), c.principled("resume lines", GREY, roughness=0.8),
            c.principled("resume red pen", RED, roughness=0.6, emission=RED, strength=glow * 1.2),
            c.principled("resume staple", STEEL, roughness=0.3, metallic=0.8)]
    phase = rnd.uniform(0, 6.28)
    for k in range(sheets - 1, -1, -1):                       # the back sheets first, fanned a little
        if k:
            sub = bmesh.new()
            _sheet(sub, curl, phase, 0.016 * k, range(5), random.Random(seed + 17 * k), (), printed=False)   # one curl for the set: the sheets stay parallel
            ang = math.radians(-3.5 * k)
            for v in sub.verts:
                x, z = v.co.x + W / 2, v.co.z - H / 2                                  # turn about the stapled corner
                v.co.x, v.co.z = x * math.cos(ang) - z * math.sin(ang) - W / 2, x * math.sin(ang) + z * math.cos(ang) + H / 2
            me = c.mesh_object("tmp sheet", sub, []).data
            bm.from_mesh(me)
            ob = next(o for o in c.scene.collection.objects if o.data == me)
            import bpy
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(me)
        else:
            _sheet(bm, curl, phase, 0.0, range(5), rnd, marks)
    if sheets > 1:
        _strip(bm, [(-W / 2 + 0.03, H / 2 - 0.085), (-W / 2 + 0.085, H / 2 - 0.03)], 0.014, 5, curl, phase, 0.009)
    o = c.mesh_object("resume page", bm, mats, smooth=False)
    for m in o.data.materials:
        m.use_backface_culling = False
    return o, {"centre": (0, 0, 0), "top": (0, 0, H / 2), "bottom": (0, 0, -H / 2), "corner": (-W / 2, 0, H / 2)}

"""WH2E2's own props (tools/cine/stage.py `c.prop(props.stamp, ...)`), built from a few numbers.

`stamp`: the postmark on the White Materia, the last postage-paid seal: a cancellation (a date
ring with PAID in it and five wavy lines beside it) as thin strips of ink lying on a unit
sphere's surface, centred on the sphere's -y pole (the side toward a camera looking along +y).
Only the ink is there: the orb is FF7's, and the stamp is laid on it by keying this prop where
FF7's orb is and sizing it to its radius.
"""
import math

import bmesh
from mathutils import Vector


def _on_sphere(u, v, lift=1.004):
    """A point on the sphere from tangent-plane coordinates (u right, v up) at the -y pole:
    the azimuthal equidistant map, so lines keep their lengths as they wrap round."""
    r = math.hypot(u, v)
    if r < 1e-9:
        return Vector((0.0, -lift, 0.0))
    s = math.sin(r) / r
    return Vector((u * s, -math.cos(r), v * s)) * lift


def _strip(bm, pts, width, mat):
    """A ribbon of ink along a polyline of tangent-plane points."""
    rows = []
    for i, (u, v) in enumerate(pts):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, len(pts) - 1)]
        du, dv = b[0] - a[0], b[1] - a[1]
        n = math.hypot(du, dv) or 1.0
        nu, nv = -dv / n * width / 2, du / n * width / 2
        rows.append((bm.verts.new(_on_sphere(u + nu, v + nv)), bm.verts.new(_on_sphere(u - nu, v - nv))))
    for (a0, a1), (b0, b1) in zip(rows, rows[1:]):
        f = bm.faces.new((a0, a1, b1, b0))
        f.material_index = mat


def _ink(stage, name, color, alpha):
    """Ink that is not lit (the orb's glow is FF7's): a flat colour, `alpha` solid."""
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = 1.0
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = alpha
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = True
    return m


# the letters P, A, I, D as strokes in a unit box (x right, y up), for the middle of the ring
LETTERS = {
    "P": [[(0, 0), (0, 1), (0.6, 1), (0.8, 0.85), (0.8, 0.65), (0.6, 0.5), (0, 0.5)]],
    "A": [[(0, 0), (0.4, 1), (0.8, 0)], [(0.18, 0.42), (0.62, 0.42)]],
    "I": [[(0.3, 0), (0.3, 1)], [(0.05, 1), (0.55, 1)], [(0.05, 0), (0.55, 0)]],
    "D": [[(0, 0), (0, 1), (0.45, 1), (0.75, 0.8), (0.8, 0.5), (0.75, 0.2), (0.45, 0), (0, 0)]],
}


def stamp(stage, ink=(0.02, 0.16, 0.22), alpha=0.5, width=0.035, ring=0.36, centre=(-0.28, 0.06)):
    """The cancellation: a date ring of radius `ring` (in radians of the sphere) at `centre`,
    PAID in it, five wavy lines to its right. Points: centre (the ring's middle, on the sphere)."""
    bm = bmesh.new()
    mat = _ink(stage, "postmark ink", ink, alpha)
    cu, cv = centre
    for rad in (ring, ring * 0.8):                       # the ring, doubled
        n = 48
        pts = [(cu + rad * math.cos(2 * math.pi * i / n), cv + rad * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]
        _strip(bm, pts, width * (1.0 if rad == ring else 0.6), 0)
    h = ring * 0.42                                      # PAID across the middle
    x = cu - h * 1.6
    for ch in "PAID":
        for stroke in LETTERS[ch]:
            _strip(bm, [(x + px * h * 0.8, cv - h / 2 + py * h) for px, py in stroke], width * 0.55, 0)
        x += h * 0.85
    for k in range(5):                                   # the wavy lines
        v0 = cv + (k - 2) * ring * 0.36
        u0, u1 = cu + ring * 1.15, cu + ring * 3.4
        n = 40
        pts = [(u0 + (u1 - u0) * i / n, v0 + 0.045 * math.sin(i / n * 4 * math.pi)) for i in range(n + 1)]
        _strip(bm, pts, width * 0.8, 0)
    o = stage.mesh_object("postmark", bm, [mat])
    o.visible_shadow = False
    return o, {"centre": tuple(_on_sphere(cu, cv))}

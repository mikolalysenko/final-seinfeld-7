"""DUMCRUSH's own props (tools/cine/stage.py: `c.prop(props.chair)`, `c.prop(props.wheel)`). Metres;
a prop's own axes are x across, y front to back (-y is the front), z up.

The wheelchair is Mideel's clinic chair, a plain steel folding chair a little over life size (a
hand-held thing in these movies is oversized so it reads at 320x224): tube frame, a sling seat
and back in faded green canvas, push handles with black grips, armrests, a footrest, small
casters at the front. The two big wheels are their own props (`wheel`) so they can turn and come
off; `WHEELS` says where their hubs are on the chair."""
import math

import bmesh
from mathutils import Matrix, Vector

S = 1.08                         # over life size
HUB = (0.31 * S, 0.12 * S, 0.31 * S)     # the right wheel's hub (x mirrored for the left)
WHEELS = {"L": (HUB[0], HUB[1], HUB[2]), "R": (-HUB[0], HUB[1], HUB[2])}
SEAT = (0.0, 0.0, 0.5 * S)


def _tube(bm, a, b, r, mat=0, seg=8):
    a, b = Vector(a), Vector(b)
    d = b - a
    m = Matrix.Translation((a + b) / 2) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
    res = bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=d.length, matrix=m)
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat


def _slab(bm, centre, size, mat):
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(centre) @ Matrix.Diagonal((*size, 1.0)))
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat


def chair(stage):
    """The chair without its big wheels. Points: seat (where the hips sit), back (the middle of
    the backrest), handle.L / handle.R (the grips), foot (the footrest), hub.L / hub.R."""
    bm = bmesh.new()
    steel = stage.principled("chair steel", (0.62, 0.63, 0.66), roughness=0.3, metallic=0.75)
    canvas = stage.principled("chair canvas", (0.16, 0.24, 0.17), roughness=0.85)
    rubber = stage.principled("chair rubber", (0.03, 0.03, 0.03), roughness=0.7)
    r = 0.014 * S
    w, z0, zb = 0.24 * S, 0.5 * S, 1.0 * S
    yb, yf = 0.2 * S, -0.24 * S
    for s in (1, -1):
        x = s * w
        _tube(bm, (x, yf, z0), (x, yb, z0), r)                         # seat rail
        _tube(bm, (x, yb, 0.12 * S), (x, yb + 0.05 * S, zb), r)        # back upright, to the handle
        _tube(bm, (x, yb + 0.05 * S, zb), (x, yb + 0.2 * S, zb), r * 1.5, mat=2)    # grip
        _tube(bm, (x, yf, z0), (x, yf - 0.12 * S, 0.12 * S), r)        # front leg to the footrest
        _tube(bm, (x, yf + 0.02 * S, 0.06 * S), (x, yb, 0.12 * S), r)  # bottom rail
        _tube(bm, (x, yf + 0.04 * S, z0 + 0.2 * S), (x, yb, z0 + 0.22 * S), r)   # armrest
        _tube(bm, (x, yf + 0.06 * S, z0), (x, yf + 0.04 * S, z0 + 0.2 * S), r)
        _slab(bm, (x, yf + 0.13 * S, z0 + 0.215 * S), (0.05 * S, 0.22 * S, 0.025 * S), 2)
        # the front caster: a small fork and wheel
        c = (x, yf - 0.02 * S, 0.06 * S)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.06 * S, radius2=0.06 * S, depth=0.03 * S,
                              matrix=Matrix.Translation(c) @ Matrix.Rotation(math.pi / 2, 4, "Y"))
    _slab(bm, (0, (yf + yb) / 2, z0 + 0.01 * S), (2 * w, yb - yf, 0.02 * S), 1)                 # the sling seat
    _slab(bm, (0, yb + 0.03 * S, (z0 + zb) / 2 + 0.04 * S), (2 * w, 0.02 * S, (zb - z0) * 0.7), 1)   # the back
    _slab(bm, (0, yf - 0.16 * S, 0.11 * S), (2 * w * 0.8, 0.14 * S, 0.015 * S), 0)              # footrest
    o = stage.mesh_object("wheelchair", bm, [steel, canvas, rubber])
    return o, {"seat": SEAT, "back": (0, yb, 0.78 * S), "handle.L": (w, yb + 0.15 * S, zb), "handle.R": (-w, yb + 0.15 * S, zb),
               "foot": (0, yf - 0.16 * S, 0.12 * S), "hub.L": WHEELS["L"], "hub.R": WHEELS["R"]}


def _ring(bm, x, radius, thick, mat, n=28):
    for i in range(n):
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        _tube(bm, (x, radius * math.cos(a), radius * math.sin(a)), (x, radius * math.cos(b), radius * math.sin(b)), thick, mat, seg=6)


def wheel(stage, spokes=12):
    """One big wheel: a fat black tyre, a steel rim, crossed spokes, a hub and the hand rim a
    little outboard; its axle along x through the origin. Points: hub."""
    bm = bmesh.new()
    steel = stage.principled("wheel steel", (0.66, 0.67, 0.7), roughness=0.3, metallic=0.75)
    tyre = stage.principled("wheel tyre", (0.035, 0.035, 0.035), roughness=0.8)
    R = HUB[2]
    _ring(bm, 0.0, R - 0.016 * S, 0.02 * S, 1)
    _ring(bm, 0.0, R - 0.04 * S, 0.008 * S, 0)
    _ring(bm, 0.05 * S, R * 0.82, 0.008 * S, 0, n=20)
    for i in range(spokes):
        a = 2 * math.pi * i / spokes
        _tube(bm, (0.025 * S, 0, 0), (0.0, (R - 0.04 * S) * math.cos(a), (R - 0.04 * S) * math.sin(a)), 0.0045 * S, seg=4)
        _tube(bm, (-0.025 * S, 0, 0), (0.0, (R - 0.04 * S) * math.cos(a + 0.26), (R - 0.04 * S) * math.sin(a + 0.26)), 0.0045 * S, seg=4)
    for k in (-1, 1):
        _tube(bm, (k * 0.045 * S, R * 0.82, 0), (0.0, R - 0.04 * S, 0), 0.005 * S, seg=4)
    _tube(bm, (-0.04 * S, 0, 0), (0.06 * S, 0, 0), 0.03 * S, 0, seg=12)
    o = stage.mesh_object("wheel", bm, [steel, tyre])
    return o, {"hub": (0, 0, 0)}

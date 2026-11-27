"""SOUTHMK's own props (tools/cine/stage.py: `c.prop(props.girder)`). Each builder takes the stage
and returns the object and its named points. Metres; a prop's own axes are x across, y along,
z up.
"""
import math

import bmesh


def girder(stage, length=1.5, flange=0.16, web=0.2, bend=34.0, twist=22.0):
    """The broken end of the bridge's girder that Jerry hangs from: an I-beam whose last third
    bends down and twists, torn off ragged at the tip. +y runs along it from the root (y = 0,
    where it leaves the plate) to the torn tip; the tip is where a hand holds on. Points: root,
    tip (the top flange at the very end), grip (a hand's hold just short of the end)."""
    bm = bmesh.new()
    steel = stage.principled("girder steel", (0.05, 0.048, 0.046), roughness=0.6, metallic=0.6)
    rust = stage.principled("girder rust", (0.16, 0.06, 0.025), roughness=0.85)
    t = 0.022                                                        # flange and web thickness
    # the I in section (x across, z up), as a closed outline
    h, w = web / 2, flange / 2
    outline = [(-w, h), (w, h), (w, h - t), (t / 2, h - t), (t / 2, -h + t), (w, -h + t), (w, -h), (-w, -h),
               (-w, -h + t), (-t / 2, -h + t), (-t / 2, h - t), (-w, h - t)]
    steps = 14
    rings = []
    for i in range(steps + 1):
        s = i / steps
        y = s * length
        k = max(0.0, (s - 0.62) / 0.38)                              # the bent, twisted last part
        a = math.radians(-bend * k * k)
        tw = math.radians(twist * k)
        ring = []
        for j, (x, z) in enumerate(outline):
            # ragged at the tip: the last ring's points are pulled back unevenly
            yy = y - (0.05 * ((j * 37) % 5) / 4.0 if i == steps else 0.0)
            xr, zr = x * math.cos(tw) - z * math.sin(tw), x * math.sin(tw) + z * math.cos(tw)
            # the bend: about the x axis, from where the bent part starts
            y0 = 0.62 * length
            if yy > y0:
                d = yy - y0
                yy, zr = y0 + d * math.cos(a) - zr * math.sin(a), d * math.sin(a) + zr * math.cos(a)
            ring.append(bm.verts.new((xr, yy, zr)))
        rings.append(ring)
    n = len(outline)
    for i, (ra, rb) in enumerate(zip(rings, rings[1:])):
        for j in range(n):
            f = bm.faces.new((ra[j], ra[(j + 1) % n], rb[(j + 1) % n], rb[j]))
            f.material_index = 1 if (i > steps - 3 and j % 3 == 0) else 0
    bm.faces.new(rings[0][::-1])
    tip = bm.faces.new(rings[-1])
    tip.material_index = 1
    bm.normal_update()
    end = (rings[-1][0].co + rings[-1][1].co) / 2                   # the middle of the top flange
    grip = (rings[-3][0].co + rings[-3][1].co) / 2
    o = stage.mesh_object("girder", bm, [steel, rust])
    return o, {"root": (0, 0, 0), "tip": tuple(end), "grip": tuple(grip)}


def rail(stage, length=2.4, radius=0.028):
    """The walkway's handrail: a dark pipe along +x (x = 0 its middle) on two posts going down
    from it. Points: middle."""
    bm = bmesh.new()
    dark = stage.principled("rail paint", (0.07, 0.06, 0.055), roughness=0.5, metallic=0.4)
    mat = __import__("mathutils").Matrix
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=radius, radius2=radius, depth=length,
                          matrix=mat.Rotation(math.pi / 2, 4, "Y"))
    for x in (-length * 0.4, length * 0.4):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=radius * 0.8, radius2=radius * 0.8, depth=1.0,
                              matrix=mat.Translation((x, 0, -0.5)))
    o = stage.mesh_object("rail", bm, [dark])
    return o, {"middle": (0, 0, 0)}

"""BIKEGET's props (bmesh, built in Blender): Elaine's purse."""


def purse(stage, w=0.26, h=0.18, d=0.08):
    """A structured handbag hanging from its strap: the strap's top at the origin, the bag below it
    (-z), wide along x. Points: strap (the hand's hold), bag (the middle of the bag)."""
    import bmesh
    bm = bmesh.new()
    leather = stage.principled("purse leather", (0.05, 0.012, 0.01), roughness=0.45)
    clasp = stage.principled("purse clasp", (0.8, 0.65, 0.3), roughness=0.3, metallic=0.8)
    r = bmesh.ops.create_cube(bm, size=1.0)
    for v in r["verts"]:
        x, y, z = v.co
        top = z > 0
        v.co = (x * w * (0.82 if top else 1.0), y * d * (0.6 if top else 1.0), z * h - 0.13 - h / 2)
    for f in bm.faces:
        f.material_index = 0
    # Curved leather top-handle arch connecting the top of the purse body (z=-0.13) smoothly up
    # into Elaine's curled fingers at (0, 0, 0) — replaces the old inverted lathe call.
    import math
    from mathutils import Vector
    n_arc, segs, r_strap = 12, 6, 0.0075
    rings = []
    for k in range(n_arc + 1):
        a = math.pi * k / n_arc
        cx = -0.078 * math.cos(a)
        cz = -0.135 + 0.135 * math.sin(a)
        # Tangent along arch in XZ plane; perpendicular normal in XZ plane
        tx, tz = 0.078 * math.sin(a), 0.135 * math.cos(a)
        tl = math.hypot(tx, tz) or 1.0
        nx, nz = -tz / tl, tx / tl
        ring = []
        for s in range(segs):
            th = math.tau * s / segs
            ring.append(bm.verts.new((
                cx + nx * r_strap * math.cos(th),
                r_strap * math.sin(th),
                cz + nz * r_strap * math.cos(th),
            )))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for s in range(segs):
            s1 = (s + 1) % segs
            face = bm.faces.new((r0[s], r0[s1], r1[s1], r1[s]))
            face.material_index = 0
            face.smooth = True
    c = bmesh.ops.create_cube(bm, size=1.0)
    for v in c["verts"]:
        x, y, z = v.co
        v.co = (x * 0.03, y * 0.012 - d / 2 - 0.004, z * 0.02 - 0.13 - 0.02)
    for f in {f for v in c["verts"] for f in v.link_faces}:
        f.material_index = 1
    o = stage.mesh_object("purse", bm, [leather, clasp])
    return o, {"strap": (0, 0, 0), "bag": (0, 0, -0.13 - h / 2)}


def holdout(stage, corners):
    """A flat panel that cuts whatever is behind it out of the render, so FF7's pixels show there:
    the side of FF7's truck in front of the people getting into it. `corners`: four world points."""
    import bmesh
    import bpy
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in corners]
    bm.faces.new(vs)
    m = bpy.data.materials.new("holdout")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    h = nt.nodes.new("ShaderNodeHoldout")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(h.outputs[0], out.inputs["Surface"])
    m.use_backface_culling = False
    o = stage.mesh_object("holdout", bm, [m])
    o.visible_shadow = False
    return o, {"centre": tuple(sum(p[k] for p in corners) / 4 for k in range(3))}

"""Close a generated head/body collar after skinning, without moving either skeleton.

The generated meshes have separate UV vertices, so weld coincident positions before finding
their open rims. A strip connects the head's cut edge to the body's rim; its far end copies
the body's actual weights. The coat also gets a recessed lining, so looking down the collar
never reveals the background through the hollow torso. Opt in per cast recipe.
"""
import bmesh
import bpy
import mathutils


def _mesh(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.00001)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    return bm


def _bounds(vertices):
    lo = mathutils.Vector(tuple(min(v.co[i] for v in vertices) for i in range(3)))
    hi = mathutils.Vector(tuple(max(v.co[i] for v in vertices) for i in range(3)))
    return (lo + hi) / 2, hi - lo


def join(body, heads, spec):
    """`top` and `floor` are rest-space z coordinates; `color` is linear lining RGB."""
    bb = _mesh(body)
    boundary = [e for e in bb.edges if e.is_boundary]
    rim = {v for e in boundary for v in e.verts}
    if not rim:
        bb.free()
        raise ValueError("collar_join: body has no open collar rim")
    center, span = _bounds(rim)
    weights = bb.verts.layers.deform.active
    kd = mathutils.kdtree.KDTree(len(rim))
    for v in rim:
        kd.insert(v.co, v.index)
    kd.balance()

    for head in heads:
        bm = _mesh(head)
        deform = bm.verts.layers.deform.verify()
        body_index = bm.verts.layers.int.new("collar_body")
        uv = bm.loops.layers.uv.active
        edges = [e for e in bm.edges if e.is_boundary and max(v.co.z for v in e.verts) < spec["top"]]
        if not edges:
            bm.free()
            bb.free()
            raise ValueError(f"collar_join: {head.name} has no rim below top")
        hc, hs = _bounds({v for e in edges for v in e.verts})
        targets = {}
        for edge in edges:
            src = edge.link_loops[0]
            a, b = src.vert, src.link_loop_next.vert
            matches = []
            for v in (a, b):
                # Corresponding front/side/back points, not the spatially nearest rim:
                # the generated head's throat is much narrower than the coat opening.
                query = v.co.copy()
                for axis in (0, 1):
                    query[axis] = center[axis] + (v.co[axis] - hc[axis]) * span[axis] / max(hs[axis], 1e-6)
                point, index, distance = kd.find(query)
                if distance > spec.get("reach", 0.30):
                    break
                matches.append((point, index))
            if len(matches) != 2:
                continue
            dest = []
            for point, index in matches:
                if index not in targets:
                    vertex = bm.verts.new(point)
                    targets[index] = vertex
                    vertex[body_index] = index + 1  # zero means an original head vertex
                    for gi, weight in bb.verts[index][weights].items():
                        group = head.vertex_groups.get(body.vertex_groups[gi].name)
                        if group is None:
                            group = head.vertex_groups.new(name=body.vertex_groups[gi].name)
                        vertex[deform][group.index] = weight
                dest.append(targets[index])
            vertices = list(dict.fromkeys([b, a, *dest]))
            if len(vertices) < 3:
                continue
            try:
                face = bm.faces.new(vertices)
            except ValueError:  # adjacent edges can map to the same tiny body segment
                continue
            face.material_index = src.face.material_index
            face.smooth = True
            for loop in face.loops:
                loop[uv].uv = src[uv].uv if loop.vert in (a, dest[0]) else src.link_loop_next[uv].uv
        bm.to_mesh(head.data)
        bm.free()

    # Recessed cloth inside the collar. Each rim endpoint retains its existing weights.
    floor = bb.verts.new((center.x, center.y, spec["floor"]))
    floor[weights][body.vertex_groups["neck"].index] = 0.35
    floor[weights][body.vertex_groups["chest"].index] = 0.65
    material = bpy.data.materials.new("inner collar")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    color = nodes.new("ShaderNodeRGB")
    color.outputs[0].default_value = (*spec["color"], 1.0)
    material.node_tree.links.new(color.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    body.data.materials.append(material)
    for edge in boundary:
        loop = edge.link_loops[0]
        face = bb.faces.new([loop.link_loop_next.vert, loop.vert, floor])
        face.material_index = len(body.data.materials) - 1
        face.smooth = True
    bb.to_mesh(body.data)
    bb.free()

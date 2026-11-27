"""George in the lake pullback. Coordinates below are in the neutral head's rest space."""
import bpy
import numpy as np


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def fit_head(actor):
    # The shared rig's neck starts in front of his nose. A bow around that
    # point lifts the back of his skull out of his collar. Hinge this copy at
    # the centre of the authored throat, leaving the chest and arm binds alone.
    arm = actor.arm
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    neck, head = (arm.data.edit_bones[n] for n in ("neck", "head"))
    neck.use_connect = head.use_connect = False
    for bone in (neck, head):
        offset = .040 - bone.head.y
        bone.head.y += offset
        bone.tail.y += offset
    head.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    actor.skel = type(actor.skel)(arm)

    # The front drawing has a bald forehead; the reconstructed reverse is
    # one deep block of hair. Round the skull under a horseshoe fringe.
    mesh = actor.heads["neutral"].data
    points = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", points.ravel())
    x = points[:, 0] - .015
    y, z = points[:, 1].copy(), points[:, 2].copy()
    rear = smooth(.015, .105, y) * smooth(.565, .630, z)
    points[:, 1] -= .36 * np.maximum(0, y - .048) * rear
    points[:, 0] -= .055 * x * rear
    # Fit the upper shell radially. The broad blend below the crown keeps
    # the surface tangent continuous where skin and curls meet.
    center = np.array((.015, .040, .651), np.float32)
    radii = np.array((.148, .158, .151), np.float32)
    offset = points - center
    radius = np.linalg.norm(offset / radii, axis=1)
    rounded = smooth(.679, .747, z)
    points += offset * ((1 / np.maximum(radius, .2) - 1) * rounded)[:, None]
    # The hand-painted hair already frames the face. Carry the bare skin
    # rearward above a gradually rising horseshoe, feathering into the real
    # forehead across its depth, never across the middle of the forehead.
    hairline = .692 + .036 * smooth(-.060, .038, y) + .054 * smooth(.032, .20, y)
    fringe = smooth(hairline - .006, hairline + .009, z)
    forehead = smooth(-.073, -.014, y)
    scalp = fringe * (forehead + (1 - forehead) * smooth(.683, .753, z))

    # Sample the original forehead through the same texture and colour
    # management. The mask follows the mesh as he turns and leaves his
    # glasses, brows, temples and rear fringe in their original texture.
    skin_point = np.argmin((x / .04)**2 + ((y + .062) / .025)**2 + ((z - .750) / .026)**2)
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    loop = np.flatnonzero(indices == skin_point)[0]
    uv = mesh.uv_layers.active.data[int(loop)].uv[:]
    mask = mesh.attributes.new("funeral_scalp", "FLOAT", "POINT")
    mask.data.foreach_set("value", scalp.astype(np.float32))
    material = mesh.materials[0]
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes.get("Principled BSDF")
    original = shader.inputs["Base Color"].links[0].from_socket
    sample = nodes.new("ShaderNodeTexImage")
    sample.image = original.node.image
    coord = nodes.new("ShaderNodeCombineXYZ")
    coord.inputs[0].default_value, coord.inputs[1].default_value = uv[:]
    links.new(coord.outputs[0], sample.inputs["Vector"])
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = mask.name
    mix = nodes.new("ShaderNodeMixRGB")
    links.new(attribute.outputs["Fac"], mix.inputs[0])
    links.new(original, mix.inputs[1])
    links.new(sample.outputs["Color"], mix.inputs[2])
    links.new(mix.outputs[0], shader.inputs["Base Color"])
    # Expose the lower lip above the parka. The upper rings of the throat
    # carry the same head weight and must move with the jaw.
    seat = np.array((0, -.010, .031), dtype=np.float32)
    body = next(o for o in actor.meshes if o.name.endswith(" body"))
    group = body.vertex_groups["head"].index
    for vertex in body.data.vertices:
        for weight in vertex.groups:
            if weight.group == group:
                vertex.co = tuple(np.asarray(vertex.co) + seat * weight.weight)
    body.data.update()
    arm["cine_nose"] = (np.asarray(arm["cine_nose"]) + seat).tolist()
    mesh.vertices.foreach_set("co", (points + seat).ravel())
    mesh.update()
    # The original front and side overlap near his temples. Give both the
    # same continuous scalp normal so a grazing light cannot trace the join.
    normals = np.empty_like(points)
    mesh.vertices.foreach_get("normal", normals.ravel())
    dome_normal = (points - center) / radii**2
    dome_normal /= np.maximum(np.linalg.norm(dome_normal, axis=1, keepdims=True), 1e-6)
    normals += (dome_normal - normals) * rounded[:, None]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    normals[rounded == 0] = 0  # Blender keeps its automatic normals for these vertices.
    mesh.normals_split_custom_set_from_vertices(normals.tolist())
    actor.override("head", "rounded bald crown and throat pivot for George's bowed three-quarter close-up")


def expression(actor):
    # Centres in metres from the nose tip on this head. Keep the eye rims
    # still as his mouth softens and the inside ends of his eyebrows rise.
    def relief(p):
        x, y, z = p.T
        corner = np.exp(-((abs(x) - .042) / .026)**2 - ((y - .028) / .028)**2 - ((z + .055) / .019)**2)
        lift = corner * np.where(x < 0, 1., .60)
        return np.column_stack((.004 * np.sign(x) * lift, .002 * lift, .013 * lift))

    def guilt(p):
        x, y, z = p.T
        brow = np.exp(-((abs(x) - .032) / .023)**2 - ((y - .027) / .029)**2 - ((z - .084) / .016)**2)
        lip = np.exp(-((abs(x) - .037) / .026)**2 - ((y - .024) / .024)**2 - ((z + .055) / .016)**2)
        # The painted irises sit behind the frames. Move just this patch
        # toward Susan, leaving the rims and the whites at the corners still.
        iris = np.exp(-((abs(x) - .044) / .023)**2 - ((y - .048) / .012)**2 - ((z - .036) / .015)**2)
        return np.column_stack((.010 * iris - .003 * np.sign(x) * (brow + lip),
                                .002 * lip, .011 * brow - .005 * lip - .008 * iris))

    actor.morph("relief", relief)
    actor.morph("guilt", guilt)
    for f, a, b in ((0, 0, 0), (146, 0, 0), (162, 1, 0), (173, .90, 0),
                    (182, .10, .45), (193, 0, 1), (223, 0, .85), (269, 0, .65)):
        actor.morph_key(f, "relief", a, ease="smooth")
        actor.morph_key(f, "guilt", b, ease="smooth")

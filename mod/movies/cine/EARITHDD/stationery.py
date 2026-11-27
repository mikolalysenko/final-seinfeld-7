"""The last Ross invitation. Its postage and blue flap read at movie resolution."""


def invitation(c):
    import bmesh

    env = c.prop("envelope")
    mesh = env.obj.data
    mesh.materials.append(c.principled("Network blue", (.045, .16, .29), roughness=.82))
    ink = len(mesh.materials) - 1
    bm = bmesh.new()
    bm.from_mesh(mesh)

    def print_shape(y, points):
        face = bm.faces.new([bm.verts.new((x, y, z)) for x, z in points])
        face.material_index = ink

    # On the back, the discontinued adhesive shows at the edge of the flap.
    for side in (-1, 1):
        print_shape(.003, [(0, -.013), (side * .09, .055), (side * .09, .048), (0, -.020)])
    # The address and square of postage face the camera when she turns it over.
    for x, z, width, height in ((.051, .018, .028, .030), (-.055, .006, .067, .005),
                                (-.055, -.009, .088, .004)):
        print_shape(-.0026, [(x, z), (x + width, z), (x + width, z + height), (x, z + height)])
    bm.to_mesh(mesh)
    bm.free()
    return env

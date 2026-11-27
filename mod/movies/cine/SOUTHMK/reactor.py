"""Authored reactor catwalk: cast, rails, steel and fire occupy the same scene."""
import math


def sky(f, ff7, cut):
    import numpy as np
    y, x = np.mgrid[:224, :320].astype(float)
    if f >= 145:
        mist = 1 - y / 320
        return np.stack((14 + 17 * mist, 20 + 20 * mist, 25 + 23 * mist), axis=-1)
    glow = np.exp(-((x - 280) / 180) ** 2 - ((y - 125) / 150) ** 2)
    return np.stack((6 + 20 * glow, 8 + 8 * glow, 13 + 2 * glow), axis=-1)


def box(bm, center, size, material=0):
    import bmesh
    vertices = bmesh.ops.create_cube(bm, size=1)['verts']
    for v in vertices:
        v.co = [center[i] + v.co[i] * size[i] for i in range(3)]
    for face in {face for v in vertices for face in v.link_faces}:
        face.material_index = material


def tube(bm, a, b, radius, material=0, end=None, segments=16):
    import bmesh
    from mathutils import Vector, Matrix
    a, b = Vector(a), Vector(b)
    d = b - a
    transform = Matrix.Translation((a + b) / 2) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    vertices = bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=radius,
                                   radius2=radius if end is None else end, depth=d.length)['verts']
    for v in vertices:
        v.co = transform @ v.co
    for face in {face for v in vertices for face in v.link_faces}:
        face.material_index = material
        face.smooth = True


def metal(c, name, a, b):
    mat = c.principled(name, a, roughness=.67, metallic=.45)
    nt = mat.node_tree
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 9
    noise.inputs['Detail'].default_value = 3
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (*a, 1)
    ramp.color_ramp.elements[1].color = (*b, 1)
    nt.links.new(noise.outputs['Fac'], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], nt.nodes.get('Principled BSDF').inputs['Base Color'])
    return mat


def flame(c, center, height=5, radius=.85, phase=0):
    import bpy, bmesh
    mat = bpy.data.materials.new('reactor fire volume')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    coord = nt.nodes.new('ShaderNodeTexCoord')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.noise_dimensions = '4D'
    noise.inputs['Scale'].default_value = 4.5
    noise.inputs['Detail'].default_value = 3
    nt.links.new(coord.outputs['Generated'], noise.inputs['Vector'])
    density = nt.nodes.new('ShaderNodeValToRGB')
    density.color_ramp.elements[0].position = .49
    density.color_ramp.elements[0].color = (0, 0, 0, 1)
    density.color_ramp.elements[1].position = .72
    density.color_ramp.elements[1].color = (.65, .65, .65, 1)
    nt.links.new(noise.outputs['Fac'], density.inputs[0])
    volume = nt.nodes.new('ShaderNodeVolumePrincipled')
    volume.inputs['Color'].default_value = (.1, .035, .012, 1)
    volume.inputs['Emission Color'].default_value = (1, .18, .015, 1)
    nt.links.new(density.outputs[0], volume.inputs['Density'])
    energy = nt.nodes.new('ShaderNodeMath')
    energy.operation = 'MULTIPLY'
    energy.inputs[1].default_value = 2.0
    nt.links.new(density.outputs[0], energy.inputs[0])
    nt.links.new(energy.outputs[0], volume.inputs['Emission Strength'])
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(volume.outputs[0], out.inputs['Volume'])
    bm = bmesh.new()
    tube(bm, (0, 0, 0), (0, 0, height), radius, end=.03, segments=20)
    obj = c.mesh_object('rising fire', bm, [mat])
    obj.location = center
    def animate(f):
        noise.inputs['W'].default_value = phase + f / 12
        obj.scale.z = .9 + .12 * math.sin(f * .43 + phase)
        obj.rotation_euler.z = f * .027 + phase
    c.each_frame(animate)


def hanging(c, elaine, girder, grip):
    import bmesh
    from mathutils import Vector
    from common import world_at
    c.each_frame(lambda f: setattr(c.scene.eevee, 'use_raytracing', False))
    dark = metal(c, 'broken deck steel', (.025, .032, .036), (.10, .12, .12))
    rust = metal(c, 'broken deck rust', (.06, .055, .04), (.19, .12, .065))
    brass = c.principled('deck warning paint', (.29, .20, .035), roughness=.6)
    knees = (elaine.where(0, 'shin.L') + elaine.where(0, 'shin.R')) / 2
    forward = Vector(grip) - knees
    forward.z = 0
    forward.normalize()
    right = Vector((forward.y, -forward.x, 0))
    edge = knees + forward * .25
    z = knees.z - .075
    def point(x, y, dz=0):
        v = edge + right * x + forward * y
        return (v.x, v.y, z + dz)
    bm = bmesh.new()
    corners = [point(x, y) for x, y in ((-1.6, -5), (1.6, -5), (1.6, 0), (-1.6, 0))]
    bm.faces.new([bm.verts.new(p) for p in corners])
    for y in [i * -.12 for i in range(42)]:
        tube(bm, point(-1.6, y, -.01), point(1.6, y, -.01), .022, 1, segments=6)
    for x in (-1.6, 1.6):
        tube(bm, point(x, -5, -.12), point(x, 0, -.12), .11, 1)
        for y in (-4, -2, -.5):
            tube(bm, point(x, y), point(x, y, 1), .035, 2)
        tube(bm, point(x, -5, 1), point(x, -.5, 1), .035, 2)
    tube(bm, point(-1.6, 0, -.12), point(1.6, 0, -.12), .11, 1)
    tube(bm, girder.point(0, 'root'), point(0, -.4, -.2), .10, 1)
    # Supports fall into the shaft, outside Jerry's drop path.
    for x in (-1.4, 1.4):
        tube(bm, point(x, -2, -18), point(x, -2), .18)
    tank = Vector(world_at(c, 0, (285, 100), 12)) - Vector((0, 0, 8))
    tube(bm, tank, tank + Vector((0, 0, 18)), 2.0, 1, segments=48)
    c.mesh_object('torn catwalk', bm, [dark, rust, brass])
    fire = Vector(world_at(c, 0, (295, 160), 10)) - Vector((0, 0, 3))
    flame(c, tuple(fire), 7, 1.4, 1)


def shaft(c):
    import bmesh
    c.each_frame(lambda f: setattr(c.scene.eevee, 'use_raytracing', False))
    dark = metal(c, 'shaft steel', (.025, .032, .036), (.10, .12, .12))
    rust = metal(c, 'shaft casing', (.06, .055, .04), (.19, .12, .065))
    bm = bmesh.new()
    for z in (6, 12, 21):
        for x in (-3.2, 3.2):
            box(bm, (x, 0, z), (.22, 9, .38), 1)
        for y in (-3.2, 3.2):
            box(bm, (0, y, z), (7, .24, .38))
    for x, y in ((-3.2, -3.2), (3.2, -3.2), (-3.2, 3.2), (3.2, 3.2)):
        tube(bm, (x, y, -20), (x, y, 30), .24)
    tube(bm, (6, 6, -25), (6, 6, 35), 2.5, 1, segments=48)
    c.mesh_object('reactor shaft girders', bm, [dark, rust])
    flame(c, (3.8, 4, 6), 10, 2, 3)


def depths(c):
    import bmesh, bpy
    c.each_frame(lambda f: setattr(c.scene.eevee, 'use_raytracing', False))
    dark = metal(c, 'lower reactor steel', (.035, .045, .05), (.13, .15, .15))
    bm = bmesh.new()
    tube(bm, (80, 90, -600), (80, 90, -30), 60, segments=64)
    for z in (-80, -180, -300, -460):
        tube(bm, (80, 90, z-2), (80, 90, z+2), 65, segments=64)
        box(bm, (-65, 25, z), (15, 170, 3))
        box(bm, (-5, -60, z), (130, 12, 3))
    for x, y in ((-80, 100), (-95, -100), (150, -80)):
        tube(bm, (x, y, -650), (x, y, -40), 6)
    c.mesh_object('reactor below', bm, [dark])
    fog = bpy.data.materials.new('shaft mist')
    fog.use_nodes = True
    nt = fog.node_tree
    nt.nodes.clear()
    volume = nt.nodes.new('ShaderNodeVolumePrincipled')
    volume.inputs['Density'].default_value = .006
    volume.inputs['Color'].default_value = (.32, .39, .43, 1)
    volume.inputs['Emission Color'].default_value = (.11, .14, .16, 1)
    volume.inputs['Emission Strength'].default_value = .014
    output = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(volume.outputs[0], output.inputs['Volume'])
    bm = bmesh.new()
    box(bm, (0, 0, -350), (1300, 1300, 600))
    c.mesh_object('deep mist', bm, [fog])


def blast(c):
    import bmesh, bpy
    dark = metal(c, 'catwalk steel', (.025, .032, .036), (.10, .12, .12))
    rust = metal(c, 'reactor casing', (.06, .055, .04), (.19, .12, .065))
    brass = c.principled('rail warning paint', (.29, .20, .035), roughness=.6, metallic=.3)
    bm = bmesh.new()
    box(bm, (0, 0, -.12), (9, 2.5, .24))
    # Physical slats and seams carry contact shadows beneath the actors.
    for i in range(-36, 37):
        box(bm, (i * .12, 0, .006), (.018, 2.45, .012), 1)
    for y in (-1.2, 1.2):
        box(bm, (0, y, -.015), (9, .065, .08), 2)
    for x in (-4, -2, 0, 2, 4):
        tube(bm, (x, 1.15, 0), (x, 1.15, 1.0), .04, 2)
    for z in (.48, .98):
        tube(bm, (-4.5, 1.15, z), (4.5, 1.15, z), .035, 2)
    # The numbered tank and surrounding pipes are behind the acting space.
    tube(bm, (.6, 5, -4), (.6, 5, 12), 2.0, 1, segments=64)
    for z in (-2, 0, 2.5, 5, 7.5, 10):
        tube(bm, (.6, 5, z-.055), (.6, 5, z+.055), 2.07, 0, segments=64)
    for x, y, r in ((-3.2, 3, .28), (-4, 4, .45), (4, 6, .6)):
        tube(bm, (x, y, -5), (x, y, 14), r, 1)
    for x in (-6, 6):
        box(bm, (x, 5, 3), (.35, 15, 18))
    for z in (-3, 3, 8):
        box(bm, (0, 8, z), (14, .3, .28), 1)
    c.mesh_object('reactor catwalk and tank', bm, [dark, rust, brass])
    curve = bpy.data.curves.new('reactor number', 'FONT')
    curve.body = '05'
    curve.align_x = 'CENTER'
    curve.size = 1.7
    curve.extrude = .005
    obj = bpy.data.objects.new('reactor 05', curve)
    c.scene.collection.objects.link(obj)
    obj.location = (.6, 2.985, 3)
    obj.rotation_euler.x = math.pi / 2
    curve.materials.append(c.principled('painted number', (.47, .48, .4), roughness=.8))
    for x, y, h, radius, phase in ((2.1, 2.4, 5, 1.0, 0), (3.1, 3.8, 7, 1.2, 2), (1.2, 4, 4.5, .75, 5)):
        flame(c, (x, y, -.3), h, radius, phase)
    light = c.lamp((2.3, 1.4, 1.6), energy=900, color=(1, .31, .08), radius=1.5)
    c.each_frame(lambda f: setattr(light.obj.data, 'energy', 900 + 250 * math.sin(f * .7)))
    c.each_frame(lambda f: setattr(c.scene.eevee, 'use_raytracing', False))

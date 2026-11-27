"""Authored geometry for the getaway: one coordinate system for sets, vehicles and riders."""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector


class Mesh:
    def __init__(self, c):
        self.c, self.bm, self.mats = c, bmesh.new(), []

    def material(self, name, rgb, **kw):
        self.mats.append(self.c.principled(name, rgb, **kw))
        return len(self.mats) - 1

    def _finish(self, verts, mat, matrix, smooth=False):
        for v in verts:
            v.co = matrix @ v.co
        for face in {f for v in verts for f in v.link_faces}:
            face.material_index, face.smooth = mat, smooth

    def box(self, p, size, mat, bevel=0):
        verts = bmesh.ops.create_cube(self.bm, size=1)["verts"]
        self._finish(verts, mat, Matrix.Translation(p) @ Matrix.Diagonal((*size, 1)))
        if bevel:
            edges = list({e for v in verts for e in v.link_edges})
            bmesh.ops.bevel(self.bm, geom=edges, offset=bevel, segments=2, affect="EDGES", material=mat)

    def tube(self, a, b, radius, mat, radius2=None, segments=16):
        direction = Vector(b) - Vector(a)
        verts = bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=segments,
                                     radius1=radius, radius2=radius if radius2 is None else radius2,
                                     depth=direction.length)["verts"]
        mx = Matrix.Translation((Vector(a) + Vector(b)) / 2) @ direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
        self._finish(verts, mat, mx, True)

    def ball(self, p, scale, mat):
        verts = bmesh.ops.create_uvsphere(self.bm, u_segments=16, v_segments=10, radius=1)["verts"]
        self._finish(verts, mat, Matrix.Translation(p) @ Matrix.Diagonal((*scale, 1)), True)

    def object(self, name):
        return self.c.mesh_object(name, self.bm, self.mats)


def label(c, text, pos, size, mat, rot=(90, 0, 0), parent=None):
    data = bpy.data.curves.new(text, "FONT")
    data.body, data.size, data.align_x, data.align_y = text, size, "CENTER", "CENTER"
    data.extrude, data.bevel_depth = .001, .0005
    ob = bpy.data.objects.new(text, data)
    c.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    ob.location, ob.rotation_euler = pos, tuple(math.radians(v) for v in rot)
    ob.parent = parent
    return ob


def wheel(c, root, centre, radius, width, red=False):
    m = Mesh(c)
    rubber = m.material("rubber", (.014, .018, .025), roughness=.9)
    rim = m.material("cream wheel" if red else "steel wheel", (.82, .76, .55) if red else (.35, .39, .43), metallic=.45)
    hub = m.material("hub", (.65, .025, .018) if red else (.05, .09, .1), metallic=.25)
    # Lathe the shoulder and lip rather than capping a smooth cylinder.
    # The centre stays open between spokes, even in the axle-height inserts.
    def annulus(profile, material, segments=64):
        rings = []
        for x, r in profile:
            rings.append([m.bm.verts.new((x*width, r*radius*math.cos(k*math.tau/segments),
                                          r*radius*math.sin(k*math.tau/segments))) for k in range(segments)])
        for left, right in zip(rings, rings[1:] + rings[:1]):
            for k in range(segments):
                n = (k+1) % segments
                face = m.bm.faces.new((left[k], left[n], right[n], right[k]))
                face.material_index, face.smooth = material, True

    annulus([(-.41,.59),(-.51,.69),(-.52,.82),(-.46,.93),(-.31,.985),
             (-.16,1),(.16,1),(.31,.985),(.46,.93),(.52,.82),(.51,.69),(.41,.59)], rubber)
    annulus([(-.50,.55),(-.51,.625),(-.46,.665),(-.40,.65),(.40,.65),
             (.46,.665),(.51,.625),(.50,.55),(.35,.52),(-.35,.52)], rim)
    # A raised bead and relief grooves read on the tyre in the display close-up.
    for sign in (-1, 1):
        profile = [(sign*.515,.735),(sign*.538,.74),(sign*.538,.756),(sign*.515,.764)]
        # Mirroring the bead across the axle reverses its winding.
        annulus(profile if sign < 0 else profile[::-1], rubber)
    m.tube((-width*.48,0,0),(width*.48,0,0),radius*.18,hub,segments=20)
    for k in range(6):
        a = k*math.tau/6
        for sign in (-1, 1):
            m.tube((sign*width*.39, radius*.10*math.cos(a), radius*.10*math.sin(a)),
                   (sign*width*.29, radius*.58*math.cos(a+.17), radius*.58*math.sin(a+.17)),
                   radius*.064, rim, radius2=radius*.093, segments=8)
            m.ball((sign*width*.485, radius*.11*math.cos(a), radius*.11*math.sin(a)),
                   (radius*.022, radius*.024, radius*.024), rim)
    ob = m.object("turning wheel")
    ob.parent, ob.location = root, centre
    ob["radius"] = radius
    return ob


def spin(wheels, first, last, speed):
    for wheel_ob in wheels:
        for f in range(first, last+1):
            wheel_ob.rotation_euler.x = (f-first)*speed
            wheel_ob.keyframe_insert("rotation_euler", frame=f)

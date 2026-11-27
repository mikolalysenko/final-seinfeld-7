"""Finale study utilities: native framing and physical light geometry."""

import importlib.util
import math
from pathlib import Path
import bpy


def load_finale(name):
    path = Path(__file__).parents[2] / "cine" / "ENDING01" / f"{name}.py"
    spec = importlib.util.spec_from_file_location("ending2_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def tube(c, name, points, radius, material):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 1
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for p, co in zip(spline.points, points):
        p.co = (*co, 1)
    ob = bpy.data.objects.new(name, curve)
    c.scene.collection.objects.link(ob)
    curve.materials.append(material)
    return ob


def emissive(name, color, strength=1):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nt = material.node_tree
    nt.nodes.clear()
    shader = nt.nodes.new("ShaderNodeEmission")
    shader.inputs[0].default_value = (*color, 1)
    shader.inputs[1].default_value = strength
    output = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(shader.outputs[0], output.inputs["Surface"])
    return material


def key_input(socket, values):
    for frame, value in values:
        socket.default_value = value
        socket.keyframe_insert("default_value", frame=frame)


def frame_camera(c, frame, pos, target, zoom=270, roll=0):
    """Put the requested target at the 152-row picture's centre, canvas y=92.

    Native ENDING2E is 640x192 with half-width pixels; rows 152..191 are
    the subtitle band. Cine adds 16 rows above and below before rendering.
    Move the optical target down 20 projected pixels, without changing lens
    shift (so Stage.project remains authoritative).
    """
    from mathutils import Vector

    eye, at = Vector(pos), Vector(target)
    direction = at - eye
    rotation = direction.to_track_quat("-Z", "Y")
    up = rotation @ Vector((0, 1, 0))
    corrected = at - up * direction.length * (20 / zoom)
    c.camera.key(frame, pos=eye, target=corrected, zoom=zoom, roll=roll, ease="linear")


def linear(owner):
    if not owner.animation_data or not owner.animation_data.action:
        return
    for layer in owner.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for point in curve.keyframe_points:
                        point.interpolation = "LINEAR"


def sphere_mesh(name, material):
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)
    return mesh


def obj(c, name, mesh):
    ob = bpy.data.objects.new(name, mesh)
    c.scene.collection.objects.link(ob)
    return ob

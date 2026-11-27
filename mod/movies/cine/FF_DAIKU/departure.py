"""Development departure: the crew and ship share one authored moving scene.

The held poses are evaluated from the crew's final brace and the deck's final
support pose. Keeping Elaine down and George beside her preserves the action;
Frank, Peterman and Air Bud remain aboard. No original-character picture is
used in this scene. The study still requires visual/motion/native acceptance.
"""

import math
import bpy
from mathutils import Vector
import crew
import deck_action
import airship
import departure_world
import departure_camera


def _freeze(objects, prefix, offset):
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    result = []
    for ob in objects:
        if ob.type != "MESH" or ob.hide_render:
            continue
        ev = ob.evaluated_get(deps)
        data = bpy.data.meshes.new_from_object(
            ev, preserve_all_data_layers=True, depsgraph=deps
        )
        obj = bpy.data.objects.new(prefix + " " + ob.name, data)
        bpy.context.scene.collection.objects.link(obj)
        obj.matrix_world = ob.matrix_world.copy()
        obj.location += Vector(offset(ob))
        result.append(obj)
    return result


def _under(ob, root):
    while ob:
        if ob.name == root:
            return True
        ob = ob.parent
    return False


def cast(c):
    # Evaluated meshes no longer need their live armatures, but must keep their
    # measured canonical part fingerprints. This scene-local adapter preserves
    # normal Cine dependency/rework tracking after the source rigs are removed.
    held = {}
    live_used = c.used
    c.used = lambda: {**held, **live_used()}
    before = set(bpy.data.objects)
    crew.build(c)
    for prop in c.props.values():
        prop.bake([440])
    c.scene.frame_set(440)
    selected = [
        o
        for o in bpy.data.objects
        if o.name in ("frank body", "frank head.neutral")
        or o.name == "cargo box"
        or o.name.startswith("air bud ")
        or _under(o, "Peterman rolling tiger")
    ]

    def offset(ob):
        if ob.name.startswith("frank "):
            return (1.15, 0, 0)
        if ob.name.startswith("air bud ") or ob.name == "cargo box":
            return (0.46, 0, 0)
        return (3.84, 0, 0)

    frozen = _freeze(selected, "departure", offset)
    held["frank"] = c.used()["frank"]
    for ob in set(bpy.data.objects) - before - set(frozen):
        bpy.data.objects.remove(ob, do_unlink=True)
    c.actors.clear()
    c.props.clear()
    c.lights.clear()
    c.tracked.clear()
    c.frame_hooks.clear()
    # Rebuild the tested support pose from source, including hair compression
    # and eyelids, then preserve its evaluated surface in ship coordinates.
    before = set(bpy.data.objects)
    deck_action.build(c)
    for a in c.actors.values():
        a.bake([796])
    c.scene.frame_set(796)
    selected = [o for a in c.actors.values() for o in a.meshes]
    frozen2 = _freeze(selected, "departure", lambda ob: (-2.1, 0, 0))
    inputs = c.used()
    held.update({name: inputs[name] for name in c.actors})
    for ob in set(bpy.data.objects) - before - set(frozen2):
        bpy.data.objects.remove(ob, do_unlink=True)
    c.actors.clear()
    c.tracked.clear()
    c.notes["departure_cast"] = {
        "crew_pose": 440,
        "support_pose": 796,
        "method": "Evaluated source geometry, including materials; held in the moving ship frame.",
        "cast": ["frank", "george", "elaine", "peterman", "air_bud"],
    }
    return set(frozen + frozen2)


def _linear(obj):
    action = obj.animation_data.action
    if hasattr(action, "fcurves"):
        curves = action.fcurves
    else:
        curves = [
            fc
            for layer in action.layers
            for strip in layer.strips
            for bag in strip.channelbags
            for fc in bag.fcurves
        ]
    for curve in curves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"


def build(c):
    crew_objects = cast(c)
    departure_world.build(c)
    ship_objects = (
        airship.build()
        | crew_objects
        | {bpy.data.objects["deck fill"], bpy.data.objects["warm cabin spill"]}
    )
    bpy.context.view_layer.update()
    ship = bpy.data.objects.new("airship flight", None)
    c.scene.collection.objects.link(ship)
    for ob in ship_objects:
        if ob.parent is None:
            transform = ob.matrix_world.copy()
            ob.parent = ship
            ob.matrix_world = transform
    flight = [
        (857, (0, 0, 0)),
        (880, (-4, 0, 0)),
        (920, (-35, 0, 12)),
        (950, (-90, 0, 90)),
        (990, (-180, 0, 180)),
        (1030, (-380, 0, 360)),
        (1070, (-850, 0, 750)),
    ]
    for frame, position in flight:
        ship.location = position
        ship.keyframe_insert("location", frame=frame)
        pitch = 0 if frame < 880 else 10 if frame < 920 else 22 if frame < 950 else 26
        ship.rotation_euler.y = math.radians(pitch)
        ship.keyframe_insert("rotation_euler", frame=frame)
    for ob in ship_objects:
        if ob.name.startswith("engine propeller"):
            _linear(ob)
    departure_camera.build(c, ship)
    c.plate(c.first, 0)
    for frame, value in [(875, 1), (879, 0.9), (885, 0.4), (893, 0)]:
        c.flash(frame, value)
    c.exposure(1038, 1)
    c.exposure(1070, 0)
    c.each_frame(lambda f: setattr(c.scene.render, "film_transparent", False))

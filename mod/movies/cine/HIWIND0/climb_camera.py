"""Calibrate Jerry's projected head against the original climber on every rung."""

import math
import bpy
import numpy as np
from mathutils import Vector
from gang import at_keys


def fit(c, actor, hair, elevation):
    frames = range(c.first, c.last + 1)
    actor.bake(frames)
    head = actor.heads[actor.head_keys.at(c.first)]
    deps = bpy.context.evaluated_depsgraph_get()
    records = []
    for f in frames:
        c.scene.frame_set(f)
        obj = head.evaluated_get(deps)
        coords = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get("co", coords)
        matrix = np.array(obj.matrix_world)
        cloud = coords.reshape(-1, 3)[::7] @ matrix[:3, :3].T + matrix[:3, 3]
        centre = (cloud.min(axis=0) + cloud.max(axis=0)) / 2
        az, el = map(math.radians, (182, at_keys(elevation, f)))
        back = Vector(
            (math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))
        )
        rot = (-back).to_track_quat("-Z", "Y").to_matrix()
        view = (cloud - centre) @ np.array(rot)
        x, y, width = at_keys([(row[0], row[1:]) for row in hair], f, smooth=False)
        distance = 300 * np.ptp(view[:, 0]) / width
        pan = np.zeros(2)
        for _ in range(7):
            uv = (view[:, :2] - pan) * 300 / (distance - view[:, 2, None])
            low, high = uv.min(axis=0), uv.max(axis=0)
            measured = high[0] - low[0]
            pan += ((low + high) * 0.5 - np.array((x - 160, 112 - y))) * distance / 300
            distance *= measured / width
        target = Vector(centre) + rot @ Vector((*pan, 0))
        c.camera.key(
            f, pos=target + back * distance, target=target, zoom=300, ease="linear"
        )
        records.append(
            max(
                abs(measured - width),
                float(np.linalg.norm((low + high) * 0.5 - [x - 160, 112 - y])),
            )
        )
    c.note(
        "original_head_framing",
        {"frames": len(records), "maximum_error_px": round(max(records), 3)},
    )

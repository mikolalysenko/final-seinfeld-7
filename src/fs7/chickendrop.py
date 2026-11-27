"""Fit the pasture chicken to the flapping bird carried by MAGIC/CONF.BIN."""
import math
import struct

import numpy as np

from . import battlemodel as bm

MODEL = 0xBB4C
SECTIONS = (0x14, 0x381C, 0x3860, 0x38A8)


def _pose(model):
    position, rotations = model.animations()[0][0].frames[0]
    return model.skeleton.rest(rotations, position)


def _turn(points, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)))


def fit(overlay: bytes, chicken: bm.BattleModel) -> bytes:
    """Keep the native effect's animation, TIM, timing, stars and damage calculation."""
    if struct.unpack_from("<5I", overlay, MODEL) != (4, *SECTIONS):
        raise ValueError("Chicken Drop: unexpected CONF.BIN model table")
    bird = bm.BattleModel.parse(overlay[MODEL:], "Chicken Drop")
    if len(bird.skeleton.bones) != 6 or len(chicken.skeleton.bones) != 31:
        raise ValueError("Chicken Drop: unexpected bird rig")
    source, target = _pose(chicken), _pose(bird)
    # The spell only animates its wings. Bind the rest of the running bird in its first idle pose.
    triangles = {index: [] for index in (1, 3, 5)}
    for i, bone in enumerate(chicken.skeleton.bones):
        if bone.mesh is None:
            continue
        v = np.asarray(bone.mesh.vertices) @ source[i][:3, :3].T + source[i][:3, 3]
        dst = {5: 3, 10: 5}.get(i, 1)
        if dst != 1:
            side = 1 if i == 5 else -1
            shoulder = np.array((side * 205, -625, -60))
            v = _turn(v - shoulder, side * 65) + shoulder
        if i in (6, 7, 8):
            neck = np.array((0, -800, -135))
            v = (v - neck) * 1.27 + neck + (0, 0, -65)
        # A broad body and a three-quarter profile keep the comb and beak in silhouette.
        v = _turn(v * (1.36, 1.0, 1.16), 68)
        local = (v - target[dst][:3, 3]) @ target[dst][:3, :3]
        coordinates = {vertex: tuple(map(int, point))
                       for vertex, point in zip(bone.mesh.vertices, np.rint(local), strict=True)}
        for kind, tag, corners in bone.mesh.triangles():
            if kind != "color":
                raise ValueError("Chicken Drop requires a vertex-painted battle chicken")
            triangles[dst].append((kind, tag, tuple((coordinates[xyz], rgb) for xyz, rgb in corners)))
    for index, faces in triangles.items():
        bone = bird.skeleton.bones[index]
        bone.mesh = bm.build_mesh(faces, bone.mesh, flat=False)
    skeleton = bird.skeleton.encode()
    start, end = (MODEL + off for off in SECTIONS[:2])
    if len(skeleton) > end - start:
        raise ValueError(f"Chicken Drop: skeleton exceeds its native slot by {len(skeleton)-(end-start)} bytes")
    return overlay[:start] + skeleton.ljust(end - start, b"\x00") + overlay[end:]


def install(disc, mod, log):
    if (mod / "models/battle/ENEMY339/ENEMY339.glb").is_file():
        chicken = bm.load(disc, "ENEMY339")
        path = "MAGIC/CONF.BIN"
        disc.replace(path, fit(disc.read(path), chicken), "Chicken Drop: giant pasture chicken")
        log("Chicken Drop: installed the flapping pasture chicken in CONF.BIN")

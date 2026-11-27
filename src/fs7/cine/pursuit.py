"""Retarget the three highway troopers to the padded seat of their pursuit scooters."""
from copy import deepcopy

import numpy as np

from ..fieldmodel import psx, rig
from ..fieldmodel.animation_import import angles, encode_field

GUARDS = (6, 7, 8)
# Seat coordinates (lateral, rearward, up), shared with the geometry exporter.
WAIST = (0, .40, 1.19)
NECK = (0, 1.15, 2.01)
SHOULDER = (.61, .81, 1.96)
ELBOW = (.85, .03, 1.88)
GRIP = (.70, -.86, 1.59)
HIP = (.33, .32, 1.07)
KNEE = (.49, -.23, 1.01)
ANKLE = (.41, -.59, .54)


def side(point, sign):
    return (sign * point[0], *point[1:])


def seat_point(point):
    x, y, z = point
    return np.array((950*x, -950*z, 950*y-748))


def swing(rotation, direction):
    """Shortest turn of a bone's -Z axis toward its child, keeping its roll."""
    old = -rotation[:, 2]
    target = direction / np.linalg.norm(direction)
    x, y, z = np.cross(old, target)
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return (np.eye(3) + cross + cross @ cross / (1 + old @ target)) @ rotation


def paint_visor(mesh, orientation):
    """Fit three amber Shinra lenses into the existing visor's painted triangles."""
    faceplate = (47, 56, 67, 0)
    panels = []
    for poly in mesh.polys:
        if poly.colors[0][:3] != (255, 255, 0):
            poly.colors = tuple((min(255, r+22), min(255, g+27), min(255, b+35), light)
                                for r,g,b,light in poly.colors)
            panels.append(poly)
            continue
        corners = np.array([mesh.vertices[i][:3] for i in poly.v])
        centre = corners.mean(axis=0)
        if (orientation @ centre)[2] > -220:
            panels.append(psx.Poly(psx.KIND['f3'], poly.v, (faceplate,), pad=bytes(1)))
            continue
        # Inset the lens into the same triangle. Coplanar overlays flicker on PS1.
        inset = []
        for corner in corners:
            inset.append(len(mesh.vertices))
            mesh.vertices.append((*np.rint(centre + .66*(corner-centre)).astype(int), 0))
        for k in range(3):
            j = (k+1)%3
            panels.append(psx.Poly(psx.KIND['f4'], (poly.v[k], poly.v[j], inset[k], inset[j]), (faceplate,)))
        panels.append(psx.Poly(psx.KIND['g3'], tuple(inset),
                               ((255,202,91,0),(255,107,44,0),(223,68,33,0)), pad=bytes(1)))
    mesh.polys = panels
    mesh.sort()


def fit(file, uniform):
    from ..highway import replace_vehicle

    guard = file.models[GUARDS[0]]
    old = rig.globals_(guard.bones, file.animations[guard.animations[0]].pose(0))
    joints = {4: old[4][:3, 3], 5: seat_point(WAIST)}
    for sign, upper, lower, hip in ((-1, 6, 8, 13), (1, 10, 12, 16)):
        joints[upper] = joints[9] = seat_point(NECK)
        joints[upper+1] = seat_point(side(SHOULDER, sign))
        joints[lower] = seat_point(side(ELBOW, sign))
        joints[hip] = joints[4]
        joints[hip+1] = seat_point(side(HIP, sign))
        joints[hip+2] = seat_point(side(KNEE, sign))

    bones = list(guard.bones)
    correction = [np.eye(3) for _ in bones]
    # Several branches start at the neck or the pelvis. Each group shares
    # its parent's orientation and offset, exactly as on the original rig.
    for child, dest in joints.items():
        length, parent, flags = bones[child]
        if parent < 4:
            continue
        direction = dest - joints[parent]
        bones[child] = (-round(np.linalg.norm(direction)), parent, flags)
        turn = old[parent][:3, :3]
        correction[parent] = turn.T @ swing(turn, direction)
    for bone, sign, endpoint in [(8, -1, GRIP), (12, 1, GRIP), (15, -1, ANKLE), (18, 1, ANKLE)]:
        turn = old[bone][:3, :3]
        correction[bone] = turn.T @ swing(turn, seat_point(side(endpoint, sign)) - joints[bone])

    # Conjugate the joint rotations at every native key. The attack wind-ups,
    # hits and recoveries still rotate the newly fitted limbs around their sockets.
    for clip in set(guard.animations):
        original = file.animations[clip]
        rotations, translations = [], []
        for frame in range(original.frames):
            pose = original.pose(frame)
            row = []
            for bone, (rot, _) in enumerate(pose):
                parent = bones[bone][1]
                if bone < 4:
                    row.append(rot)
                    continue
                local = correction[parent].T @ rig.rotation(*rot) @ correction[bone]
                row.append(angles(local, 256, rot))
            rotations.append(row)
            translations.append([trans for _, trans in pose])
        file.animations[clip] = encode_field(rotations, translations, original)

    # Keep the visor, helmet and native vertex paint. Make the helmet just
    # large enough to read above the collar from the trailing camera.
    helmet = deepcopy(next(p for p in guard.parts if p.bone == 9))
    mesh = deepcopy(file.meshes[helmet.mesh])
    paint_visor(mesh, old[9][:3, :3])
    mesh.vertices = [(round(x*1.22), round(y*1.16), round(z*1.16), pad) for x,y,z,pad in mesh.vertices]
    helmet.mesh = len(file.meshes)
    file.meshes.append(mesh)
    guard.bones = bones
    guard.parts = [helmet]
    for bone, faces in uniform.items():
        replace_vehicle(file, GUARDS[0], faces, bone=int(bone), append=True)
    for index in GUARDS[1:]:
        file.models[index].bones = list(bones)
        file.models[index].parts = deepcopy(guard.parts)

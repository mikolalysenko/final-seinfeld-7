"""Build Costa's community ambassador and the three actors of his underwater hug."""

from math import cos, pi, sin

import numpy as np

import cameo_kit as k
from fs7 import battlemodel, config
from fs7.disc import Disc
from fs7.fieldmodel import rig
from fs7.fieldmodel.gltf import UBYTE, Writer
from fs7.fieldmodel.scene import Library
from midgar_neighbors import write_parts

join = k.Soup.join
RED = (193, 35, 35)
TUFT = (225, 52, 42)
BELLY = (179, 27, 37)
WHITE = (247, 239, 214)
ORANGE = (247, 126, 27)
MOUTH = (46, 13, 26)
PUPIL = (26, 22, 32)
TEAL = (36, 131, 141)
GOLD = (246, 189, 61)
DARK = (53, 69, 79)


def oval(at, radii, color, sides=8, bands=3):
    """Closed faceted ellipsoid with single vertices at both poles."""
    rings = []
    for j in range(1, bands):
        a = pi * j / bands
        rings.append(
            [
                (
                    sin(a) * sin(2 * pi * i / sides),
                    cos(a),
                    sin(a) * cos(2 * pi * i / sides),
                )
                for i in range(sides)
            ]
        )
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.extend(
            [
                ((0, 1, 0), rings[0][i], rings[0][j]),
                ((0, -1, 0), rings[-1][i], rings[-1][j]),
            ]
        )
        for upper, lower in zip(rings, rings[1:]):
            faces.extend(k.quad(upper[i], upper[j], lower[j], lower[i]))
    return (
        k.facets(faces, color, centre=(0, 0, 0), lit=(0.32, 0.17))
        .scaled(*radii)
        .moved(at)
    )


def face():
    # Open the front of the head at a curved lip seam. Its dark interior is part of
    # the silhouette, so the grin remains visible from the three-quarter battle camera.
    rings = []
    for y, radius, lip in [
        (0.82, 0.54, 0),
        (0.38, 0.94, 0),
        (-0.12, 1, 1),
        (-0.12, 1, -1),
        (-0.64, 0.70, 0),
    ]:
        row = []
        for i in range(12):
            a = 2 * pi * i / 12
            front = max(0, cos(a))
            opening = front**0.75
            row.append(
                (
                    radius * sin(a),
                    y + 0.19 * (1 - front) + lip * 0.19 * opening,
                    radius * 0.80 * cos(a) - (0.13 * opening if lip == -1 else 0),
                )
            )
        rings.append(row)
    skins = []
    for i in range(12):
        j = (i + 1) % 12
        for row, (hi, lo) in enumerate(zip(rings, rings[1:])):
            if row == 2 and hi[i] == lo[i] and hi[j] == lo[j]:
                continue
            f = k.quad(hi[i], hi[j], lo[j], lo[i])
            f = [tri for tri in f if len(set(tri)) == 3]
            if f:
                skins.append(
                    k.facets(
                        f,
                        MOUTH if row == 2 else RED,
                        centre=(0, 0, 0),
                        lit=(0.28, 0.20),
                    )
                )
        skins.append(
            k.facets(
                [
                    ((0, 1, 0), rings[0][i], rings[0][j]),
                    ((0, -0.84, 0), rings[-1][i], rings[-1][j]),
                ],
                RED,
                centre=(0, 0, 0),
            )
        )
    for side in (-1, 1):
        skins += [
            oval((side * 0.31, 0.77, 0.37), (0.34, 0.40, 0.34), WHITE, 8, 4),
            oval((side * 0.27, 0.78, 0.64), (0.145, 0.17, 0.12), PUPIL, 8, 3),
        ]
        # Short locks along the cheeks break up the outline without transparent fur cards.
        for y, z in [(0.26, -0.08), (-0.05, -0.14)]:
            skins.append(
                k.tube(
                    [
                        (side * 0.84, y + 0.13, z),
                        (side * 0.96, y + 0.02, z),
                        (side * 1.10, y - 0.15, z - 0.04),
                    ],
                    [0.13, 0.13, 0.012],
                    TUFT,
                    sides=4,
                )
            )
    skins.append(oval((0, 0.38, 0.83), (0.36, 0.43, 0.43), ORANGE, 10, 4))
    return join(skins)


def segment(a, b, r, color, sides=6):
    a, b = np.array(a), np.array(b)
    return k.tube(
        [a, a * 0.54 + b * 0.46, b], [r * 0.76, r, r * 0.68], color, sides=sides
    )


def credential(x, y, z, size):
    card = k.box((-0.31, -0.38, -0.055), (0.31, 0.38, 0.055), WHITE)
    stripe = k.box((-0.315, 0.16, 0.055), (0.315, 0.35, 0.085), TEAL)
    dot = oval((-0.10, -0.07, 0.06), (0.10, 0.12, 0.05), ORANGE, 6)
    clip = k.box((-0.07, 0.30, -0.02), (0.07, 0.47, 0.075), GOLD)
    return join([card, stripe, dot, clip]).scaled(size).moved((x, y, z))


def field_parts(view):
    mats = rig.globals_(view.bones, view.rest_pose())
    j = [m[:3, 3] @ rig.C for m in mats]
    parts = {
        1: oval((0, 404, 4), (92, 69, 83), BELLY),
        2: join(
            [oval((-24, 504, 13), (118, 128, 98), RED), credential(-74, 522, 91, 72)]
        ),
        3: face().scaled(151).turned(k.ry(-48)).moved((-47, 696, 20)),
    }
    for top, mid, hand in [(6, 7, 8), (11, 12, 13)]:
        parts[top] = segment(j[top], j[mid], 44, RED)
        parts[mid] = segment(j[mid], j[hand], 42, RED)
        end = j[hand] + 0.25 * (j[hand] - j[mid])
        parts[hand] = join(
            [
                oval(end, (45, 41, 46), TUFT),
                oval(end + (-29, 11, 18), (24, 22, 21), RED, 6),
            ]
        )
    for thigh, shin, foot in [(15, 16, 17), (19, 20, 21)]:
        parts[thigh] = segment(j[thigh], j[shin], 52, BELLY)
        parts[shin] = segment(j[shin], j[foot], 44, RED)
        parts[foot] = oval(j[foot] + (0, -8, 37), (62, 43, 86), TUFT)
    return parts


def write_field(view, parts):
    writer = Writer()
    rest = view.rest_pose()
    joints = []
    for bone, (length, parent, _) in enumerate(view.bones):
        local = rig.to_gltf(rig.local(length, *rest[bone]))
        node = writer.node(
            name=f"bone{bone:02}",
            translation=local[:3, 3].tolist(),
            rotation=rig.quaternion(local),
        )
        joints.append(node)
        if parent < 0:
            writer.doc["scenes"][0]["nodes"].append(node)
        else:
            writer.doc["nodes"][joints[parent]].setdefault("children", []).append(node)
    inverse = [
        np.linalg.inv(rig.to_gltf(m)).T.ravel() for m in rig.globals_(view.bones, rest)
    ]
    writer.doc["skins"] = [
        {
            "joints": joints,
            "inverseBindMatrices": writer.accessor(
                np.array(inverse), "MAT4", target=None
            ),
        }
    ]
    writer.doc["materials"] = [{"name": "vertex colour"}]
    for pi, part, _ in view.parts():
        shape = parts[part.bone]
        pos = shape.pos[:, [0, 2, 1]].reshape(-1, 3) / rig.SCALE
        colors = np.vectorize(rig.srgb_to_linear)(
            shape.col[:, [0, 2, 1]].reshape(-1, 3) / 255.0
        )
        attrs = {
            "POSITION": writer.accessor(pos, "VEC3", minmax=True),
            "COLOR_0": writer.accessor(colors, "VEC3"),
            "JOINTS_0": writer.accessor(
                np.tile([part.bone, 0, 0, 0], (len(pos), 1)), "VEC4", UBYTE
            ),
            "WEIGHTS_0": writer.accessor(
                np.tile([1.0, 0, 0, 0], (len(pos), 1)), "VEC4"
            ),
        }
        mesh = len(writer.doc["meshes"])
        writer.doc["meshes"].append(
            {
                "name": f"part{pi:02}",
                "primitives": [{"material": 0, "attributes": attrs}],
            }
        )
        writer.doc["scenes"][0]["nodes"].append(
            writer.node(name=f"part{pi:02}", mesh=mesh, skin=0)
        )
    writer.save(config.MOD / "models" / "field" / f"{view.name}.glb")


def boss():
    # The third leg is the kickstand of a little underwater lifeguard seat.
    parts = {
        3: segment((0, 1170, -550), (0, 600, -745), 145, TEAL),
        4: join(
            [
                segment((0, 610, -745), (0, 100, -770), 88, DARK),
                oval((0, 100, -774), (194, 92, 171), GOLD),
            ]
        ),
        5: join(
            [
                oval((0, 1830, 170), (488, 604, 409), RED, 9, 4),
                face().scaled(660).turned(k.ry(-46)).moved((0, 2550, 200)),
                credential(12, 1840, 561, 435),
                *[
                    join(
                        [
                            segment(
                                (side * 328, 2100, 274),
                                (side * 490, 1840, 400),
                                139,
                                RED,
                            ),
                            segment(
                                (side * 490, 1840, 400),
                                (side * 369, 1750, 619),
                                124,
                                TUFT,
                            ),
                            oval((side * 364, 1748, 637), (150, 113, 110), TUFT),
                        ]
                    )
                    for side in (-1, 1)
                ],
            ]
        ),
        7: oval((0, 2192, 175), (110, 140, 112), TEAL),
        17: join(
            [
                segment((-376, 2685, 24), (376, 2685, 24), 165, TEAL),
                *[
                    oval((side * 305, 2685, 24), (146, 178, 151), GOLD)
                    for side in (-1, 1)
                ],
            ]
        ),
        18: oval((0, 1320, 15), (655, 264, 594), TEAL, 10, 4),
    }
    # Hinged parallelogram behind his back follows the boss's lifting carriage.
    for bone, a, b, r in [
        (11, (0, 2160, -80), (0, 2350, -80), 81),
        (12, (0, 2360, -80), (0, 2150, -990), 82),
        (13, (0, 2150, -1000), (0, 2295, -1000), 107),
        (14, (0, 2290, -1000), (0, 2590, 0), 73),
    ]:
        parts[bone] = segment(a, b, r, DARK if bone in (12, 14) else GOLD)
    for side, rail, thigh, foot in [(1, 20, 25, 26), (-1, 22, 30, 31)]:
        parts[rail] = join(
            [
                segment((side * 230, 1390, 488), (side * 364, 1740, 641), 53, DARK),
                oval((side * 364, 1740, 641), (79, 81, 80), GOLD),
            ]
        )
        parts[thigh] = segment(
            (side * 481, 1260, 67), (side * 775, 623, 171), 233, BELLY
        )
        parts[foot] = join(
            [
                segment((side * 775, 623, 171), (side * 795, 191, 195), 185, RED),
                oval((side * 797, 165, 303), (265, 169, 355), TUFT, 9, 4),
            ]
        )
    return parts


def arm(native):
    root, angles = native.clips()[0][0][1].frames[0]
    pose = native.skeleton.rest(angles, root)
    j = [p[:3, 3] @ battlemodel.C for p in pose]
    side = np.sign(j[10][0])
    palm = j[14] + (side * -64, -155, 0)
    fingers = []
    for i in (-1, 0, 1):
        base = palm + np.array([side * -24, -95, i * 124])
        end = base + np.array([side * -245, -332 + abs(i) * 91, 29])
        fingers.append(segment(base, end, 98, TUFT))
        fingers.append(oval(end, (78, 88, 80), TUFT, 6))
    thumb = j[16] + (side * -180, -45, 126)
    return {
        10: segment(j[10], j[12], 243, RED),
        12: segment(j[12], j[14], 211, RED),
        14: join([oval(palm, (231, 281, 245), RED, 9, 4), *fingers]),
        16: segment(thumb, thumb + (side * -334, -180, 9), 123, TUFT),
    }


if __name__ == "__main__":
    disc = Disc.open(config.base_bin(1))
    guide = Library(disc).map_views("DEL2")[6]
    write_field(guide, field_parts(guide))
    for number in (258, 259, 260):
        native = battlemodel.load(disc, f"ENEMY{number}")
        write_parts(native, boss() if number == 258 else arm(native))
    disc.close()

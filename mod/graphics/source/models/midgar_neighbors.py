"""Build the vet cone, tail dentures, rental sign and stomping sneakers for two Midgar fights.

Run with uv run python mod/graphics/source/models/midgar_neighbors.py. The GLBs contain
only authored rigid parts. FF7 supplies the remaining meshes, animations, AI and cameras.
"""

from math import cos, pi, sin

import numpy as np

import cameo_kit as kit
from fs7 import battlemodel as bm, config
from fs7.disc import Disc
from fs7.fieldmodel.gltf import Writer

join = kit.Soup.join
IVORY = (232, 222, 185)
RUBBER = (49, 41, 47)
RED = (184, 48, 48)
BRASS = (217, 153, 57)


def extrusion(axis, lo, hi, profile, color):
    """A solid convex profile, with shaded caps and sides."""

    def vertex(a, b, depth):
        return np.insert([a, b], axis, depth)

    front = [vertex(a, b, lo) for a, b in profile]
    back = [vertex(a, b, hi) for a, b in profile]
    faces = []
    for i in range(len(front)):
        j = (i + 1) % len(front)
        faces.extend(kit.quad(front[i], front[j], back[j], back[i]))
    for side in (front, back):
        faces.extend((side[0], side[j], side[j + 1]) for j in range(1, len(side) - 1))
    return kit.facets(faces, color, lit=(0.34, 0.17))


def cone():
    # A hollow lampshade. The inside is separately wound so the face remains visible
    # through the open front when the dog swings around to bite.
    def ring(z, radius):
        return [
            (radius * cos(i * pi / 4), radius * sin(i * pi / 4), z) for i in range(8)
        ]

    rings = [ring(-40, 85), ring(185, 207), ring(185, 193), ring(-40, 74)]
    parts = []
    for row, color in enumerate(
        ((155, 193, 197), (248, 227, 159), (203, 215, 198), (91, 99, 95))
    ):
        for i in range(8):
            j = (i + 1) % 8
            a, b = rings[row], rings[(row + 1) % 4]
            quad = kit.quad(a[i], a[j], b[j], b[i])
            axis_point = (0, 0, 60)
            if row == 2:
                axis_point = np.mean(quad[0], axis=0) * (2, 2, 1)
            parts.append(kit.facets(quad, color, centre=axis_point, lit=(0.28, 0.12)))
    return join(parts)


def dentures():
    lower = kit.box((-65, -40, 0), (65, -15, 116), (177, 64, 74))
    upper = kit.box((-65, 36, -8), (65, 58, 108), (207, 88, 94))
    parts = [lower, upper]
    # Two opposing combs of teeth with actual air between the jaws.
    for x in (-30, 30):
        for y, tip in ((-15, 9), (36, 13)):
            base = [(x - 18, y, 99), (x + 18, y, 99), (x, y, 57)]
            point = (x, tip, 87)
            parts.append(
                kit.facets(
                    [(base[j], base[(j + 1) % 3], point) for j in range(3)], IVORY
                )
            )
    return join(parts)


def apartment():
    # The doorstep and the lit windows stay put while the keyed roof lifts off.
    parts = [
        kit.box((-665, 0, -730), (665, 966, 730), (125, 103, 86)),
        kit.box((-202, 46, 729), (202, 850, 758), IVORY),
        kit.box((-164, 50, 757), (164, 802, 780), (47, 104, 96)),
        kit.box((86, 358, 779), (131, 402, 807), BRASS),
        kit.box((-234, 0, 741), (234, 100, 898), (162, 152, 138)),
    ]
    for side in (-1, 1):
        for z in (-368, 302):
            # Deep cream frames and a single mullion read at battle resolution.
            window = join(
                [
                    kit.box((662, 390, z - 167), (680, 814, z + 167), IVORY),
                    kit.box((680, 426, z - 134), (686, 778, z + 134), (223, 161, 78)),
                    kit.box((686, 421, z - 16), (693, 780, z + 16), (71, 63, 61)),
                ]
            )
            parts.append(window if side == 1 else window.mirrored())
    return join(parts)


def roof():
    shell = extrusion(2, -850, 850, [(-795, 940), (795, 940), (0, 1590)], (108, 67, 68))
    trim = kit.box((-808, 915, -858), (808, 968, 858), (161, 112, 88))
    post = kit.box((-56, 1530, -55), (56, 1870, 55), RUBBER)
    # An estate agent's rooftop sign shaped like a giant brass latchkey. The bow has a real hole.
    # Use a polygonal annulus with front, back and inner faces.
    rings = [
        np.array([(r * cos(i * pi / 4), r * sin(i * pi / 4), z) for i in range(8)])
        for r, z in ((200, -40), (200, 40), (105, 40), (105, -40))
    ]
    strips = []
    for k in range(4):
        for i in range(8):
            j = (i + 1) % 8
            a, b = rings[k], rings[(k + 1) % 4]
            face = kit.quad(a[i], a[j], b[j], b[i])
            mid = (a[i] + a[j] + b[i] + b[j]) / 4
            inside = mid * (1.5, 1.5, 0) if k == 2 else (0, 0, 0)
            strips.append(kit.facets(face, BRASS, centre=inside, lit=(0.32, 0.16)))
    bow = join(strips).moved((-390, 0, 0))
    key = join(
        [
            bow,
            kit.box((-240, -48, -40), (490, 48, 40), BRASS),
            kit.box((270, -166, -40), (344, -46, 40), BRASS),
            kit.box((410, -205, -40), (490, -46, 40), BRASS),
        ]
    )
    angle = -pi / 2  # The Sector 6 battle camera looks across the long wall.
    return join(
        [
            shell,
            trim,
            post,
            key.turned(
                np.array(
                    [
                        [cos(angle), 0, sin(angle)],
                        [0, 1, 0],
                        [-sin(angle), 0, cos(angle)],
                    ]
                )
            ).moved((0, 1810, 0)),
        ]
    )


def high_top():
    # Side profile of a canvas basketball shoe. Long toe, high ankle and white sole
    # read across the whole formation. Two flat bands sit over the sloping tongue.
    sole = extrusion(
        0, -150, 150, [(0, -174), (0, 340), (54, 390), (83, 370), (77, -174)], IVORY
    )
    upper = extrusion(
        0, -140, 140, [(70, -164), (70, 350), (109, 341), (236, 45), (252, -149)], RED
    )
    toe = extrusion(0, -141, 141, [(70, 247), (70, 350), (109, 341), (148, 248)], IVORY)
    bands = []
    for z in (83, 155):
        y = 236 - (z - 45) * 127 / 296
        bands.append(
            extrusion(
                0,
                -141,
                141,
                [(y - 5, z), (y - 13, z + 23), (y + 2, z + 23), (y + 11, z)],
                IVORY,
            )
        )
    return join([sole, upper, toe, *bands])


def build(disc, number):
    name = f"ENEMY{number:03d}"
    native = bm.load(disc, name)
    root, angles = native.clips()[0][0][1].frames[0]
    pose = native.skeleton.rest(angles, root)

    def joint(i):
        return bm.C @ pose[i][:3, 3]

    if number == 17:
        parts = {
            4: cone().moved(joint(5)),
            14: dentures().scaled(1.85).moved(joint(14)),
        }
        parts[3] = kit.tube(
            [joint(3), joint(4)], [97, 88], (85, 65, 58), sides=5
        ).moved((0, -35, 0))
        # The tongue hangs out through the cone. The tail's end carries the other mouth.
        parts[6] = kit.tube(
            [(0, 0, 0), (0, -16, 56), (0, -45, 99)],
            [23, 23, 12],
            (199, 102, 113),
            sides=5,
        ).moved(joint(6))
    elif number == 44:
        parts = {1: apartment(), 4: roof()}
    else:
        # The front roof lifts on bone 44 during the reveal. Its TV antenna remains
        # on the roof while the four shoes track their individual foot bones.
        panel = extrusion(
            2, -450, 950, [(-804, 1260), (804, 1260), (0, 1940)], (108, 67, 68)
        )
        chimney = kit.box((115, 1730, 150), (290, 2080, 337), (136, 95, 80))
        aerial = [
            kit.tube([(202, 2070, 245), (202 + dx, 2340, 270)], [20, 9], IVORY, sides=4)
            for dx in (-190, 190)
        ]
        parts = {44: join([panel, chimney, *aerial])}
        for shin, foot in ((17, 18), (24, 25), (37, 38), (41, 42)):
            ankle = joint(foot)
            parts[foot] = high_top().moved((ankle[0], 0, ankle[2]))
            parts[shin] = kit.tube(
                [joint(shin), ankle], [88, 68], (196, 192, 169), sides=5
            )

    write_parts(native, parts)


def write_parts(native, parts):
    """Attach authored, world-space props to the original joints at the first idle key."""
    name = native.name
    root, angles = native.clips()[0][0][1].frames[0]
    pose = native.skeleton.rest(angles, root)
    writer = Writer()
    writer.doc["materials"] = [{"name": "ff7_color"}]
    # Keep the complete joint hierarchy for the Studio. Only the changed joints
    # carry mesh packets, and no retail textures or animation tracks are embedded.
    joints = []
    for i, bone_data in enumerate(native.skeleton.bones):
        offset = (
            root if i == 0 else (0, 0, native.skeleton.bones[bone_data.parent].length)
        )
        node = writer.node(
            name=f"bone{i:02d}",
            translation=bm._to_gltf(offset),
            rotation=bm._gl_rot(angles[i]),
        )
        joints.append(node)
        if i == 0:
            writer.doc["scenes"][0]["nodes"].append(node)
        else:
            writer.doc["nodes"][joints[bone_data.parent]].setdefault(
                "children", []
            ).append(node)
    for bone, shape in parts.items():
        matrix = pose[bone]
        local = (shape.pos @ bm.C - matrix[:3, 3]) @ matrix[:3, :3]
        pos = (local[:, [0, 2, 1]] @ bm.C / bm.SCALE).reshape(-1, 3)
        rgb = np.vectorize(bm.srgb_to_linear)(shape.col[:, [0, 2, 1]].round()).reshape(
            -1, 3
        )
        primitive = {
            "material": 0,
            "attributes": {
                "POSITION": writer.accessor(pos, "VEC3", minmax=True),
                "COLOR_0": writer.accessor(rgb, "VEC3"),
            },
        }
        writer.doc["meshes"].append({"primitives": [primitive]})
        writer.doc["nodes"][joints[bone]]["mesh"] = len(writer.doc["meshes"]) - 1
    path = config.MOD / "models" / "battle" / name / f"{name}.glb"
    path.parent.mkdir(exist_ok=True)
    writer.save(path)
    fitted, report = bm.import_gltf(native, path)
    problems = bm.budget_problems(native, fitted)
    if problems:
        raise ValueError((name, problems))
    print(
        name,
        report.changed,
        bm.footprint(native).heap - bm.footprint(fitted).heap,
        "bytes free",
    )


if __name__ == "__main__":
    disc = Disc.open(config.base_bin(1))
    try:
        for number in (17, 44, 45):
            build(disc, number)
    finally:
        disc.close()

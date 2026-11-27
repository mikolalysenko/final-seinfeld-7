"""The party regroups at the crater, using the original close-ups and over-the-shoulders."""

import math
import bpy
import numpy as np
from mathutils import Vector
import disney
from gang import POSES, at_keys, cast
import air_bud
from portraits import safari

# Eye marks (beak for the rooster) and the full apparent head width in display
# pixels. At the far ledge a ground mark and full figure height keep both feet planted.
SHOTS = {
    22: {
        "jerry": [(1575, 104, 104, 75, -3, 20), (1594, 109, 105, 77, 2, 20)],
        "elaine": [
            (1575, 166, 61, 75, 2, 10),
            (1585, 181, 43, 92, -12, 19),
            (1594, 178, 46, 97, -14, 21),
        ],
    },
    24: {
        "elaine": [
            (1715, 93, 15, 22, 120, 15),
            (1732, 101, 46, 22, 76, 24),
            (1749, 114, 49, 23, 66, 22),
        ],
        "jerry": [
            (1715, 133, 49, 28, 146, 20),
            (1732, 127, 56, 27, 150, 19),
            (1749, 130, 32, 31, 124, 9),
        ],
    },
    25: {
        "jerry": [
            (1750, 76, 84, 106, 18, 19),
            (1802, 94, 62, 101, 37, 2),
            (1854, 96, 55, 93, 66, 2),
        ],
        "elaine": [
            (1750, 204, 83, 92, -58, 4),
            (1802, 209, 89, 96, -46, 7),
            (1854, 277, 62, 104, -71, -4),
        ],
    },
    26: {
        "peterman": [(1855, 64, 70, 60, 7, 4), (1894, 37, 41, 87, 8, 1)],
        "george": [
            (1855, 103, 87, 34, 8, 4),
            (1874, 96, 81, 42, -3, 4),
            (1894, 76, 81, 54, -6, 6),
        ],
        "frank": [(1855, 170, 90, 30, -6, 4), (1894, 174, 82, 42, -15, 8)],
        "lil_jerry": [(1855, 210, 111, 36, -24, 12), (1894, 247, 111, 50, -29, 11)],
    },
    27: {
        "elaine": [
            (1895, 118, 72, 75, -20, -10),
            (1929, 117, 68, 77, -20, -10),
            (1964, 113, 63, 76, -24, -12),
        ],
        "jerry": [(1895, 201, 52, 117, -40, -11), (1964, 203, 48, 121, -35, -13)],
    },
    28: {
        "frank": [(1965, 37, 64, 48, 145, 1), (2024, 41, 63, 46, 140, 3)],
        "george": [(1965, 155, 70, 116, 155, 4), (2024, 151, 73, 114, 155, 5)],
        "kramer": [(1965, 273, 104, 4, -6, -1), (2024, 269, 107, 4, -14, 4)],
        "leo": [(1965, 293, 102, 5, -9, 3), (2024, 289, 105, 5, -12, -2)],
    },
    29: {
        "george": [
            (2025, 91, 53, 110, 8, -3),
            (2070, 91, 55, 114, 13, 4),
            (2104, 87, 56, 117, -19, 4),
        ],
        "frank": [
            (2025, 277, 25, 176, -65, 2),
            (2082, 281, 22, 180, -60, 4),
            (2104, 348, 20, 183, -61, 5),
        ],
    },
    30: {
        "lil_jerry": [
            (2105, 103, 124, 91, -17, 20),
            (2148, 99, 127, 106, -21, 17),
            (2194, 109, 131, 126, -25, 21),
        ]
    },
    31: {
        "frank": [
            (2195, 156, 52, 68, 19, 3),
            (2245, 157, 54, 71, 21, -9),
            (2314, 154, 49, 72, 26, -18),
        ],
        "george": [(2195, 47, 167, 59, 51, 3), (2314, 35, 163, 68, 57, 7)],
    },
    32: {
        "jerry": [
            (2315, 204, 82, 139, -68, 6),
            (2344, 204, 66, 139, -34, -18),
            (2374, 208, 62, 143, -41, -19),
        ],
        "elaine": [(2315, 99, 104, 74, -6, -15), (2374, 99, 101, 76, -8, -22)],
    },
}


def mark(x, y, depth):
    return Vector(((x - 160) * depth / 740, -7 + depth, 1.45 + (112 - y) * depth / 740))


def movement(c, a, who, shot, f, yaw, pitch):
    t = (f - c.first) / max(1, c.last - c.first)
    seed = sum(ord(ch) for ch in who) % 13
    style = who if who in disney.STYLES else "natural"
    st = disney.STYLES[style]
    b = 0.82 * math.sin(math.tau * f / st["b_per"] + seed) + 0.18 * math.sin(2 * math.tau * f / st["b_per"] + seed - 0.5)
    sw = math.sin(math.tau * f / st["s_per"] + seed * 1.7)
    pose = {
        "spine": [("x", -0.4 * st["chest"] * b), ("y", 0.5 * st["sway"] * sw)],
        "chest": [("x", -st["chest"] * b), ("y", 0.4 * st["sway"] * sw), ("z", -0.35 * st["sway"] * sw)],
        "neck": [("x", 0.35 * pitch + 0.4 * st["chest"] * b), ("z", 1.2 * sw)],
        "head": [("x", 0.65 * pitch + 0.5 * st["chest"] * b), ("z", 2.8 * sw), ("y", 1.5 * b)],
        "shoulder.L": [("z", st["sh_z"] * b)],
        "shoulder.R": [("z", -st["sh_z"] * b)],
        "upper_arm.L": [("y", 76), ("x", 4 + 2.0 * sw)],
        "upper_arm.R": [("y", -76), ("x", 4 - 2.0 * sw)],
        "forearm": [("x", -14 - 3.0 * b)],
        "fingers": [("y", 18)],
    }
    if shot == 26 and who == "george":
        # George's left arm waves via IK below; keep his right arm relaxed & counter-balancing
        # (fixed mirrored upper_arm.R sign bug that previously stuck his right arm in the air!)
        wave = math.sin(math.pi * t) ** 0.7
        pose["spine"] = [("x", -3 * wave), ("y", -5 * wave), ("z", 6 * wave)]
        pose["chest"] = [("x", -4 * wave), ("y", -4 * wave), ("z", 8 * wave)]
        pose["shoulder.L"] = [("z", 10 * wave)]
        pose["upper_arm.R"] = [("y", -74), ("x", 6 - 10 * wave)]
        pose["forearm.R"] = [("x", -22 - 14 * wave)]
    elif shot == 27 and who == "elaine":
        # Elaine's right arm waves via IK below; lean cheerfully into the wave with contrapposto
        wave = 1.0 - 0.35 * t
        pose["spine"] = [("x", -2 * wave), ("y", 4 * wave), ("z", -5 * wave)]
        pose["chest"] = [("x", -3 * wave), ("y", 4 * wave), ("z", -6 * wave)]
        pose["shoulder.R"] = [("z", -9 * wave)]
        pose["upper_arm.L"] = [("y", 74), ("x", 8)]
        pose["forearm.L"] = [("x", -26)]
    if shot == 22:
        pose["chest"] = [("x", 16 - 9 * t)]
        pose["forearm"] = [("x", -42)]
    if shot == 24:
        pose["spine"] = [("x", 34 - 16 * t)]
        pose["thigh"] = [("x", -50 + 24 * t)]
        pose["shin"] = [("x", 74 - 18 * t)]
    if shot == 28 and who in ("kramer", "leo"):
        # True 4-phase Disney gait for Kramer & Leo walking along the ridge
        ph = 4.0 * math.pi * t + (0.0 if who == "kramer" else 1.5)
        wc = disney.walk_cycle(ph, style="kramer" if who == "kramer" else "natural", amp=0.75)
        pose.update({k: v for k, v in wc.items() if k != "_shift"})
    a.place(f, pos=(0, 0, 0), yaw=yaw, ease="linear")
    a.pose(f, "stand", ease="linear", **pose)


def person(c, shot, who, rows, *, pose=movement, grip=None):
    a = cast(c, who, head="neutral" if who == "jerry" else None)
    frames = range(c.first, c.last + 1)
    for f in frames:
        x, y, w, yaw, pitch = at_keys([(r[0], r[1:]) for r in rows], f)
        pose(c, a, who, shot, f, yaw, pitch)
    a.bake(frames)
    obj = a.heads[a.head_keys.at(c.first)]
    deps = bpy.context.evaluated_depsgraph_get()
    measurements = {}
    # Take measurements before translating the armature to its floor mark.
    for f in frames:
        c.scene.frame_set(f)
        ev = obj.evaluated_get(deps)
        coords = np.empty(3 * len(ev.data.vertices), np.float32)
        ev.data.vertices.foreach_get("co", coords)
        matrix = np.asarray(ev.matrix_world)
        cloud = coords.reshape(-1, 3)[::21] @ matrix[:3, :3].T + matrix[:3, 3]
        eyes = a.where(f, "head", local=a.face(0, -0.023, 0.034))
        measurements[f] = (eyes, cloud - np.asarray(eyes))
    for f in frames:
        x, y, w, yaw, pitch = at_keys([(r[0], r[1:]) for r in rows], f)
        eyes, cloud = measurements[f]
        depth = 740 * np.ptp(cloud[:, 0]) / w
        for _ in range(4):
            projection = (
                ((x - 160) * depth / 740 + cloud[:, 0]) * 740 / (depth + cloud[:, 1])
            )
            depth *= np.ptp(projection) / w
        a.place(f, pos=mark(x, y, depth) - eyes, ease="linear")
        if grip is not None:
            grip(c, a, shot, who, f)
            continue
        if shot == 22:
            if who == "jerry":
                targets = [("R", 85, 115)]
            else:
                reach = at_keys(
                    [
                        (1575, (169, 102, 225, 91)),
                        (1581, (157, 119, 234, 96)),
                        (1589, (151, 138, 237, 99)),
                        (1594, (150, 139, 239, 98)),
                    ],
                    f,
                )
                targets = [("R", *reach[:2]), ("L", *reach[2:])]
        elif shot == 26 and who == "george":
            wx, wy = at_keys(
                [
                    (1855, (127, 90)),
                    (1869, (142, 56)),
                    (1874, (150, 43)),
                    (1880, (148, 73)),
                    (1894, (153, 116)),
                ],
                f,
            )
            targets = [("L", wx, wy)]
        elif shot == 27 and who == "elaine":
            targets = [
                (
                    "R",
                    61 + 4 * math.sin((f - 1895) / 8),
                    16 + 3 * math.cos((f - 1895) / 7),
                )
            ]
        else:
            targets = []
        for side, sx, sy in targets:
            ray = (mark(sx, sy, 1) - Vector((0, -7, 1.45))).normalized()
            shoulder = a.where(f, "upper_arm." + side)
            palm = Vector((0, -7, 1.45)) + ray * (shoulder - Vector((0, -7, 1.45))).dot(
                ray
            )
            a.reach(
                "hand." + side,
                f,
                palm,
                hint=(0.55 if side == "L" else -0.55, -0.35, -0.5),
                ease="linear",
            )
            finger = (
                Vector((-0.035, -0.13, -0.045))
                if shot == 22
                else Vector((0.018, -0.01, 0.16))
            )
            a.aim("hand." + side, f, palm + finger, ease="linear")
    return a


# Subtitle speech windows for Air Bud's close-up dialogue shots (s30, s72, s74)
_DOG_LINES = [
    (2114, 2158), (2159, 2192),
    (5449, 5508), (5511, 5570),
    (5643, 5667), (5668, 5712),
]


def bird(c, rows):
    """Stage Air Bud (golden retriever, red collar) aligned to Red XIII's camera-space marks."""
    dog = air_bud.Dog(c, height=0.72, name="air bud", pup=False, collar=True)
    for f in range(c.first, c.last + 1):
        x, y, width, yaw, pitch = at_keys([(r[0], r[1:]) for r in rows], f)
        phase = (f - c.first) / 15.0
        # Check if Air Bud is speaking a subtitle line on this frame
        speaking = any(a <= f <= b for a, b in _DOG_LINES)
        talk = max(0.0, math.sin((f - c.first) * 1.15)) * (0.65 + 0.35 * math.sin((f - c.first) * 0.43)) if speaking else 0.0
        # Expressive golden retriever listening/speaking head-tilt, floppy ear bounce & steady wag
        nod = 3.5 * math.sin(phase * 3.2) + (5.5 * math.sin(phase * 5.8) if speaking else 0.0)
        head_roll = 4.5 * math.sin(phase * 1.9) + (3.0 * math.cos(phase * 3.1) if speaking else 0.0)
        head_yaw = 4.0 * math.sin(phase * 2.1)
        ear_bounce = 3.5 + 4.5 * abs(math.sin(phase * 2.8)) + (3.5 * talk)
        kwargs = dict(
            yaw=yaw + 2.0 * math.sin(phase * 1.8),
            pitch=pitch * 0.55 + 1.5 * math.cos(phase * 2.4),
            head=(pitch * 0.35 + nod, head_roll, head_yaw),
            jaw_open=(11.0 + 16.0 * talk) if speaking else (12.0 + 2.5 * math.sin(phase * 3.5)),
            ears=(ear_bounce, 3.0 + 3.0 * math.sin(phase * 2.2)),
            wag=0.40 if not speaking else 0.28,
            wag_phase=phase * 6.5,
            tail_pitch=-2.0,
        )
        dog.key(f, (0, 0, 0), **kwargs)
        # Anchor mid-snout/eyes to Red XIII's frame mark (lifted 7px to match Red XIII's head/mane line)
        depth = 740 * 0.260 / width
        anchor = dog.where(f, "head", "eyes").lerp(dog.where(f, "head", "nose"), 0.40)
        dog.key(f, mark(x, y - 7, depth) - anchor, **kwargs)


def rider(c, rows):
    root = safari(c)
    for f in range(c.first, c.last + 1):
        x, y, width, yaw, pitch = at_keys([(r[0], r[1:]) for r in rows], f)
        root.rotation_euler.z = math.radians(yaw)
        depth = 740 * 0.78 / width
        root.location = mark(x, y, depth) - root.rotation_euler.to_matrix() @ Vector(
            (0, 0.023, 2.065)
        )
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)


def build(c):
    c.poses.update(POSES)
    shot = next(
        n
        for n, castrows in SHOTS.items()
        if next(iter(castrows.values()))[0][0] == c.first
    )
    c.camera.key(c.first, pos=(0, -7, 1.45), target=(0, 0, 1.45), zoom=740)
    for who, rows in SHOTS[shot].items():
        if who == "lil_jerry":
            bird(c, rows)
        elif who == "peterman":
            rider(c, rows)
        else:
            person(c, shot, who, rows)
    c.ambient(0.25, (0.70, 0.69, 0.54))
    c.sun(az=-48, el=61, strength=1.75, color=(1, 0.84, 0.60), angle=16)
    c.sun(az=132, el=34, strength=0.62, color=(0.67, 0.71, 0.48), angle=28)

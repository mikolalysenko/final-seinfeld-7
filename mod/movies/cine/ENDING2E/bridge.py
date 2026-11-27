"""The Highwind crew on the tilting deck, at the throttle and around its bridge windows."""

import math

from mathutils import Vector
import disney
from gang import POSES, at_keys
from company import bird, mark, person
from portraits import safari

# Camera-space eye marks measured against the disc. Width is across the hair
# silhouette. The catalogue rider's mark is on his face rather than his mount.
CAST = {
    2375: {
        "frank": [
            (2375, 91, 120, 42, 150, 0),
            (2386, 73, 132, 44, 153, 4),
            (2404, 84, 126, 53, 135, -8),
        ],
        "george": [
            (2375, 260, 145, 49, -149, 12),
            (2389, 269, 128, 64, -151, 10),
            (2404, 279, 114, 88, -137, 0),
        ],
    },
    2990: {
        "elaine": [
            (2990, 128, 21, 14, 142, 15),
            (3000, 144, 48, 14, 155, 3),
            (3019, 110, 82, 13, 164, -10),
        ],
        "jerry": [
            (2990, 145, 8, 17, -132, 8),
            (3002, 158, 37, 16, -147, 3),
            (3019, 165, 52, 16, -143, 2),
        ],
        "lil_jerry": [
            (2990, 120, 72, 25, 37, 17),
            (3003, 99, 96, 27, 52, 16),
            (3019, 69, 159, 28, 46, 25),
        ],
        "peterman": [
            (2990, 27, 24, 73, 106, 8),
            (3002, 12, 41, 70, 126, 11),
            (3019, -30, 99, 62, 136, 8),
        ],
        "george": [
            (2990, 276, -20, 84, 3, 16),
            (2997, 199, 23, 62, -22, -2),
            (3006, 185, 91, 45, -32, -8),
            (3019, 147, 124, 44, -46, 0),
        ],
    },
    3020: {
        "frank": [
            (3020, 124, 125, 160, 9, -9),
            (3029, 186, 69, 73, 18, 0),
            (3038, 160, 68, 65, 1, -1),
            (3048, 119, 62, 59, -8, -1),
            (3064, 103, 51, 58, 7, -6),
        ]
    },
    3065: {
        "frank": [
            (3065, 57, 245, 87, 157, -12),
            (3077, 49, 217, 90, 157, -10),
            (3095, 46, 189, 93, 157, -15),
            (3109, 45, 194, 94, 157, -16),
        ]
    },
    3110: {
        "frank": [
            (3110, 162, 62, 79, -6, -4),
            (3115, 190, 64, 77, 6, -9),
            (3124, 189, 47, 79, -7, -5),
        ]
    },
    5110: {
        "elaine": [
            (5110, 88, 61, 93, 168, -10),
            (5136, 73, 71, 90, 164, -10),
            (5162, 18, 85, 90, 168, -10),
        ],
        "jerry": [
            (5110, 178, 81, 63, -151, 2),
            (5136, 152, 89, 58, -153, 4),
            (5162, 117, 96, 54, -158, -2),
        ],
        "george": [
            (5110, 350, 3, 93, -141, -3),
            (5136, 289, 25, 79, -141, -1),
            (5162, 226, 41, 69, -141, 1),
        ],
        "lil_jerry": [(5110, 253, 178, 18, 158, 20), (5162, 173, 154, 18, 156, 16)],
    },
    5163: {
        "george": [
            (5163, 120, 94, 109, -46, 14),
            (5193, 117, 94, 123, -39, 8),
            (5230, 141, 97, 136, -8, 13),
            (5252, 154, 91, 130, 5, 0),
            (5273, 201, 91, 117, 55, 3),
            (5297, 196, 86, 115, 68, 3),
        ]
    },
    5298: {
        "peterman": [
            (5298, 164, 60, 155, -3, 2),
            (5342, 151, 61, 162, 8, 3),
            (5365, 160, 59, 164, 2, 4),
            (5391, 156, 55, 169, -9, 3),
            (5432, 149, 65, 164, 15, 8),
        ]
    },
    5433: {
        "lil_jerry": [
            (5433, 114, 121, 90, -13, 20),
            (5502, 110, 123, 88, -17, 16),
            (5539, 104, 125, 86, -19, 14),
            (5572, 99, 126, 84, -20, 12),
        ],
        "frank": [
            (5433, 301, -156, 69, 5, 0),
            (5502, 293, -152, 65, 0, 0),
            (5572, 276, -153, 64, 3, 0),
        ],
    },
    5643: {
        "lil_jerry": [
            (5643, 83, 125, 70, -65, 11),
            (5666, 83, 126, 102, -66, 16),
            (5693, 71, 125, 123, -68, 12),
            (5712, 67, 126, 129, -68, 17),
        ]
    },
    5805: {
        "frank": [
            (5805, 123, 60, 47, 62, 0),
            (5827, 111, 59, 48, 57, 4),
            (5849, 79, 56, 49, 45, -1),
        ],
        "george": [(5805, 163, 52, 32, 74, 8), (5849, 142, 50, 29, 62, 3)],
        "peterman": [(5805, 267, 48, 55, -131, 1), (5849, 263, 53, 55, -146, 1)],
    },
    5850: {
        "elaine": [
            (5850, 52, -69, 113, 146, -4),
            (5872, 53, -61, 116, 156, -6),
            (5894, 102, -52, 116, 158, -4),
        ],
        "jerry": [
            (5850, 172, 67, 64, 54, 15),
            (5872, 178, 66, 64, 9, 2),
            (5894, 183, 69, 64, -14, -3),
        ],
        "lil_jerry": [(5850, 294, 155, 33, -65, 19), (5894, 293, 159, 32, -54, 21)],
    },
    5895: {
        "elaine": [
            (5895, 182, 85, 156, 29, 2),
            (5906, 163, 82, 163, 16, -1),
            (5919, 156, 82, 170, 12, -4),
        ]
    },
    6320: {
        "elaine": [
            (6320, 82, 105, 17, 147, 1),
            (6359, 87, 112, 15, 159, 1),
            (6399, 94, 120, 14, 161, 2),
        ],
        "jerry": [
            (6320, 130, 88, 19, 179, 1),
            (6359, 133, 101, 17, -178, -1),
            (6399, 136, 109, 16, -173, 1),
        ],
        "george": [
            (6320, 207, 92, 27, 163, 4),
            (6359, 208, 101, 25, 166, 4),
            (6399, 206, 112, 23, 171, 6),
        ],
    },
    6400: {
        "jerry": [
            (6400, 162, 99, 152, -2, 3),
            (6422, 161, 97, 151, -4, 4),
            (6444, 163, 100, 152, -2, 6),
        ]
    },
}

# The left hand stays on the deck rail as Frank reaches with his right.
# The next insert follows his right glove to the transverse chromium bar.
GRIPS = {
    3020: {
        "L": [
            (3020, 324, -15),
            (3029, 323, 42),
            (3038, 272, 36),
            (3048, 247, 36),
            (3064, 212, 42),
        ],
        "R": [
            (3020, -70, 224),
            (3030, 125, 109),
            (3042, 21, 138),
            (3054, 27, 87),
            (3064, 41, 89),
        ],
    },
    3065: {
        "R": [
            (3065, 173, 163),
            (3071, 177, 137),
            (3076, 183, 111),
            (3085, 179, 113),
            (3095, 177, 112),
            (3109, 179, 111),
        ]
    },
    3110: {"R": [(3110, 64, 147), (3115, 64, 130), (3120, 62, 119), (3124, 59, 114)]},
    5805: {"L": [(5805, 211, 155), (5827, 191, 151), (5849, 159, 151)]},
    6320: {"L": [(6320, 147, 114), (6359, 149, 125), (6399, 149, 132)]},
}


def pose(c, actor, who, shot, f, yaw, pitch):
    t = (f - c.first) / max(1, c.last - c.first)
    seed = sum(ord(ch) for ch in who) % 13
    style = who if who in disney.STYLES else "natural"
    st = disney.STYLES[style]
    b = 0.82 * math.sin(math.tau * f / st["b_per"] + seed) + 0.18 * math.sin(2 * math.tau * f / st["b_per"] + seed - 0.5)
    sw = math.sin(math.tau * f / st["s_per"] + seed * 1.4)
    turns = {
        "spine": [("x", -0.35 * st["chest"] * b), ("y", 0.45 * st["sway"] * sw)],
        "chest": [("x", 2 - st["chest"] * b), ("y", 0.35 * st["sway"] * sw), ("z", -0.3 * st["sway"] * sw)],
        "neck": [("x", 0.3 * pitch + 0.35 * st["chest"] * b)],
        "head": [("x", 0.7 * pitch + 0.45 * st["chest"] * b), ("z", 2.0 * sw), ("y", 1.2 * b)],
        "shoulder.L": [("z", st["sh_z"] * b)],
        "shoulder.R": [("z", -st["sh_z"] * b)],
        "upper_arm": [("y", 76)],
        "forearm": [("x", -14 - 2.5 * b)],
        "fingers": [("y", 17)],
    }
    lean = roll = 0
    if shot == 2990:
        # Staggered tumbling lurch as the deck tilts
        lurch = math.sin(math.pi * t)
        lean = 16 + 20 * t + 5 * lurch
        roll = (-16 - 57 * t) if who == "george" else (12 - 36 * t)
        turns.update(
            spine=[("x", 8 * lurch), ("y", (-8 if who == "george" else 6) * lurch)],
            thigh=[("x", -34 - 12 * lurch)],
            shin=[("x", 48 + 16 * lurch)],
            upper_arm=[("y", 30 - 12 * lurch)],
            forearm=[("x", -36 - 14 * lurch)],
        )
    elif shot == 3020:
        # Fix Frank's locked wooden torso on s37_grab: strained heave reaching for throttle, pull recoil & effort!
        heave = math.sin(math.pi * max(0.0, min(1.0, (f - 3024) / 28.0)))
        recoil = math.sin(math.pi * max(0.0, min(1.0, (f - 3044) / 20.0)))
        lean = 110 + 10 * heave - 5 * recoil
        roll = -14 - 7 * heave + 4 * recoil
        turns["spine"] = [("x", -8 * heave + 6 * recoil), ("z", -10 * heave + 5 * recoil)]
        turns["chest"] = [("x", -6 * heave + 4 * recoil), ("z", -14 * heave + 6 * recoil)]
        turns["shoulder.R"] = [("z", -12 * heave)]
        turns["head"] = [("x", pitch - 79 + 6 * heave - 4 * recoil), ("z", -8 * heave + 4 * recoil)]
        turns["fingers"] = [("y", 54)]
    elif shot == 3110:
        # Crisp throttle-stop slam with anticipation & overshoot recoil!
        slam = 1.0 - (1.0 - t) ** 3
        overshoot = math.sin(math.pi * t)
        lean = 109 + 6 * overshoot - 4 * slam
        roll = -11 - 5 * overshoot
        turns["spine"] = [("x", 8 * slam + 5 * overshoot), ("z", 7 * slam)]
        turns["chest"] = [("x", 6 * slam + 4 * overshoot), ("z", 9 * slam)]
        turns["head"] = [("x", pitch - 79 - 5 * overshoot), ("z", 6 * slam)]
        turns["fingers"] = [("y", 54)]
    elif shot == 3065:
        # Heavy strained throttle haul: builds tension then pulls with shoulder weight
        pull = math.sin(math.pi * max(0.0, min(1.0, (f - 3067) / 24.0)))
        lean = 32 + 7 * pull
        roll = -19 - 5 * pull
        turns["spine"] = [("x", 8 * pull), ("z", -8 * pull)]
        turns["chest"] = [("x", 6 * pull), ("z", -10 * pull)]
        turns["shoulder.R"] = [("z", -10 * pull)]
        turns["fingers"] = [("y", 58)]
    elif shot == 5805 and who == "frank":
        lean = 11 + 2.5 * b
        turns["forearm"] = [("x", -46 - 4 * b)]
    elif shot == 5850 and who == "jerry":
        turns["upper_arm.L"] = [("y", 56), ("x", -27 - 4 * t)]
        turns["forearm.L"] = [("x", -31 - 14 * t)]
    elif shot == 2375:
        lean = 15 - 12 * t
        turns["chest"] = [("x", 9 - 6 * t - st["chest"] * b)]
    actor.place(f, pos=(0, 0, 0), yaw=yaw, pitch=lean, roll=roll, ease="linear")
    actor.pose(f, "stand", ease="linear", **turns)


def grip(c, actor, shot, who, f):
    if who != ("jerry" if shot == 6320 else "frank"):
        return
    camera = Vector((0, -7, 1.45))
    for side, keys in GRIPS.get(shot, {}).items():
        x, y = at_keys([(r[0], r[1:]) for r in keys], f)
        direction = (mark(x, y, 1) - camera).normalized()
        shoulder = actor.where(f, "upper_arm." + side)
        depth = (shoulder - camera).dot(direction)
        palm = camera + direction * depth
        # Wrist behind the contact. Curl the fingers around the part of the bar
        # that passes in front of the palm; use the actual wrist after IK.
        length = actor.skel.length["hand." + side] * actor.scale
        across = Vector(
            (
                0.16 if side == "R" else -0.16,
                -0.24,
                0.9 if shot in (3065, 3110) else -0.91,
            )
        ).normalized()
        pad = 0.139 if shot in (3065, 3110) else 0.55 * length
        wrist = palm - across * pad
        actor.reach(
            "hand." + side,
            f,
            wrist,
            hint=(0.55 if side == "L" else -0.55, -0.32, -0.65),
            ease="linear",
        )
        if shot == 3065 or shot == 3110:
            # This close camera is keyed to the handle. Slide Frank's stance
            # toward it until the actual curled palm, measured after IK, lands
            # on the bar. The elbow and the red sleeve follow with the torso.
            for _ in range(7):
                error = wrist - actor.where(f, "hand." + side)
                if error.length < 0.0005:
                    break
                actor.place(
                    f,
                    pos=Vector(actor.place_keys.at(f)[:3]) + error * 1.12,
                    ease="linear",
                )
        actual = actor.where(f, "hand." + side)
        actor.aim("hand." + side, f, actual + across * length, ease="linear")
        if f in (c.first, (c.first + c.last) // 2, c.last):
            projected = c.camera.project(f, actual + across * pad)
            c.notes.setdefault("grip_pixels", []).append(
                [
                    f,
                    side,
                    round(x, 1),
                    round(y, 1),
                    round(projected[0], 1),
                    round(projected[1], 1),
                ]
            )


def catalogue(c, rows):
    root = safari(c)
    # The book, fingers and cover lettering stay a single rigid assembly.
    for f in range(c.first, c.last + 1):
        x, y, w, yaw, pitch = at_keys([(r[0], r[1:]) for r in rows], f)
        t = (f - c.first) / max(1, c.last - c.first)
        if c.first == 5298:
            # Resting on the tiger, he tips the catalogue toward the listeners,
            # pauses, then draws it back under his chin.
            u = math.sin(math.pi * t) ** 2
            for obj in root.children:
                if obj.name.startswith(("hand", "catalogue")):
                    if "catalogue_rest" not in obj:
                        obj["catalogue_rest"] = list(obj.location)
                    rest = Vector(obj["catalogue_rest"])
                    # Mesh vertices are often modelled in common space, so
                    # translate every bound piece by the same displacement.
                    obj.location = rest + Vector((0.027 * u, -0.031 * u, 0.058 * u))
                    obj.keyframe_insert("location", frame=f)
        root.rotation_euler = (
            math.radians(
                3 * math.sin(2 * math.pi * t) if c.first == 2990 else -pitch * 0.30
            ),
            0,
            math.radians(yaw),
        )
        depth = 740 * 0.78 / w
        root.location = mark(x, y, depth) - root.rotation_euler.to_matrix() @ Vector(
            (0, 0.023, 2.065)
        )
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)


def speak(c, actor, who):
    lines = {
        3020: [(3029, 15)],
        3110: [(3110, 9)],
        5163: [(5164, 14), (5194, 29), (5248, 25)],
        5895: [(5905, 12)],
        6400: [(6412, 11)],
    }.get(c.first)
    if not lines:
        return
    # Add speech-synced upper-body emphasis & anticipation inhales (arms=0 preserves bridge grips!)
    disney.speak_act(actor, lines, amp=0.65, arms=0.0, seed=c.first % 31)
    from acting import Face

    # Only Jerry has a scanned lip calibration in the shared library. The
    # other heads use a small lower-face deformation through their own mesh.
    if who == "jerry":
        face = Face(c, actor, who)
        for f, n in lines:
            face.say(f, n, amount=0.42, beat=3)
        face.finish(range(c.first, c.last + 1))
    else:
        import numpy as np

        def jaw(p):
            x, y, z = p.T
            w = (
                np.clip((-0.033 - z) / 0.035, 0, 1)
                * np.clip((0.107 - abs(x)) / 0.037, 0, 1)
                * np.clip((0.088 - y) / 0.041, 0, 1)
            )
            return np.column_stack((0 * w, 0.003 * w, -0.015 * w))

        actor.morph("forming words", jaw)
        for f in range(c.first, c.last + 1):
            value = max(
                (
                    max(0, math.sin((f - start) * 1.08))
                    * min(1, (start + n + 1 - f) / 3)
                    for start, n in lines
                    if start <= f <= start + n
                ),
                default=0,
            )
            actor.morph_key(f, "forming words", value, ease="linear")


def build(c):
    c.poses.update(POSES)
    c.camera.key(c.first, pos=(0, -7, 1.45), target=(0, 0, 1.45), zoom=740)
    for who, rows in CAST[c.first].items():
        if who == "lil_jerry":
            bird(c, rows)
        elif who == "peterman":
            catalogue(c, rows)
        else:
            actor = person(c, c.first, who, rows, pose=pose, grip=grip)
            speak(c, actor, who)
            if c.first in (3065, 3110):
                from throttle_hand import fit

                fit(c, actor)
    if 2990 <= c.first <= 3110 or 5110 <= c.first <= 5712:
        c.sun(az=-59, el=38, strength=2.1, color=(1, 0.52, 0.27), angle=16)
        c.sun(az=112, el=36, strength=1.1, color=(0.43, 0.59, 0.81), angle=20)
        if c.first in (3065, 3110):
            lamp = c.lamp((0, -5.9, 2.8), energy=0, color=(1, 0.11, 0.02), radius=0.8)
            for f in range(c.first, c.last + 1):
                lamp.key(
                    f,
                    energy=17 + 15 * math.sin((f - 3065) * math.pi / 7),
                    ease="linear",
                )
        c.ambient(0.23, (0.46, 0.51, 0.58))
    elif c.first == 2375:
        c.sun(az=-54, el=57, strength=1.4, color=(0.80, 0.72, 0.53), angle=15)
        c.ambient(0.18, (0.46, 0.48, 0.45))
    else:
        c.sun(az=-51, el=36, strength=1.6, color=(0.63, 0.86, 0.88), angle=20)
        c.sun(az=137, el=25, strength=1.05, color=(0.23, 0.94, 0.57), angle=18)
        c.ambient(0.21, (0.40, 0.52, 0.57))

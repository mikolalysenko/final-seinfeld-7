"""Tumble, recovery and the last exchange, fitted to the disc's eye lines."""

import math

import bpy
import numpy as np

import disney
import gang

# Frame, projected eye centre, visible head width, body roll, pitch and yaw.
# The lens changes abruptly at the two insert cuts within the long first shot.
FALL = [
    (0, 149, 111, 10, 118, -20, -16),
    (29, 157, 113, 11, 124, -18, -19),
    (59, 167, 120, 12, 129, -16, -18),
    (60, 160, 162, 119, 143, -5, -14),
    (66, 151, 155, 133, 142, -6, 7),
    (75, 149, 162, 126, 139, 3, 13),
    (86, 173, 156, 110, 132, -3, -7),
    (97, 185, 159, 98, 130, -3, -15),
    (109, 175, 152, 91, 125, -8, 8),
    (119, 175, 143, 70, 119, -9, 6),
    (120, 182, 124, 23, 119, -10, -4),
    (131, 175, 117, 10, 122, -9, -12),
    (145, 160, 112, 3.9, 136, -8, -15),
    (160, 160, 112, 1.0, 150, -6, -16),
    (180, 160, 112, 0.40, 158, -4, -16),
]
RETURN = [
    (682, 170, 160, 27, 167, -19, 0),
    (691, 160, 143, 34, 156, -18, 0),
    (701, 146, 125, 42, 141, -17, -5),
    (709, 136, 112, 55, 133, -12, -9),
    (713, 129, 105, 71, 121, -10, -10),
    (714, 103, 108, 214, -37, 6, -7),
    (723, 110, 111, 201, -35, 6, -8),
    (724, 147, 116, 81, -34, -7, -9),
    (738, 150, 110, 111, -33, -9, -7),
    (752, 149, 110, 138, -31, -7, -6),
    (768, 148, 109, 160, -26, -5, -4),
    (822, 151, 111, 169, -11, -9, -2),
    (851, 155, 111, 178, -9, -7, -2),
]
COURIER = [
    (769, 155, 116, 12, 0, 5, 6),
    (778, 150, 110, 20, 0, 7, 6),
    (788, 145, 88, 33, 0, 9, 7),
    (789, 148, 103, 112, 0, 9, 10),
    (795, 147, 112, 142, 0, 7, 10),
    (808, 148, 110, 178, 0, 6, 9),
    (821, 149, 108, 183, 0, 5, 9),
]


def marks(rows, f):
    a = np.asarray(rows, float)
    return [np.interp(f, a[:, 0], column) for column in a.T[1:]]


def lens(c, actor, rows, high, courier=False):
    """Track the posed head through the lens, including foreshortening during its turn."""
    zoom = 300
    frames = range(c.first, c.last + 1)
    actor.bake(frames)
    head = actor.heads["calm" if courier else "neutral"]
    graph = bpy.context.evaluated_depsgraph_get()
    for f in frames:
        x, y, width, *_ = marks(rows, f)
        c.scene.frame_set(f)
        ev = head.evaluated_get(graph)
        coords = np.empty(3 * len(ev.data.vertices), np.float32)
        ev.data.vertices.foreach_get("co", coords)
        mx = np.array(ev.matrix_world)
        verts = coords.reshape(-1, 3)[::16] @ mx[:3, :3].T + mx[:3, 3]
        eyes = np.asarray(actor.where(f, "head", local=actor.face(0, -0.023, 0.034) if courier else actor.face(-.0014, -.065, .085)))
        elev = math.radians(high)
        az = math.radians(-marks(rows, f)[-1]) if courier else 0
        back = np.array(
            [
                math.sin(az) * math.cos(elev),
                -math.cos(az) * math.cos(elev),
                math.sin(elev),
            ]
        )
        right = np.array([math.cos(az), math.sin(az), 0])
        up = np.cross(back, right)
        points = (verts - eyes) @ np.column_stack([right, up, back])
        distance = zoom * np.ptp(points[:, 0]) / width
        for _ in range(6):
            pan = (160 - x) * distance / zoom
            u = (points[:, 0] - pan) * zoom / (distance - points[:, 2])
            distance *= np.ptp(u) / width
        target = (
            eyes
            + right * (160 - x) * distance / zoom
            + up * (y - 112) * distance / zoom
        )
        c.camera.key(
            f, pos=target + back * distance, target=target, zoom=zoom, ease="linear"
        )


def sleeping_eyes(points):
    """Fold the eye texture into the lid crease, keeping the cheek and brow attached."""
    delta = np.zeros_like(points)
    x, y, z = points.T
    for cx in (-0.050, 0.048):
        dx = (x - cx) / 0.032
        line = 0.083 - 0.0035 * np.minimum(dx**2, 1)
        horizontal = np.clip((1.35 - abs(dx)) / 0.37, 0, 1)
        face = np.clip((0.116 - y) / 0.025, 0, 1)
        # Compress only the central aperture. The surrounding skin meets
        # its top and bottom edges monotonically throughout the blink.
        mapped = np.interp(
            z - line, [-0.055, -0.032, 0.036, 0.056], [-0.055, -0.0006, 0.0006, 0.056]
        )
        dz = np.where((z - line > -0.055) & (z - line < 0.056), mapped - (z - line), 0)
        delta[:, 2] += horizontal * face * dz
    return delta


def flight(c, returning=False):
    import poses
    import world

    c.poses.update(poses.POSES)
    rows = RETURN if returning else FALL
    jerry = gang.cast(c, "jerry", head="neutral")
    jerry.pivot = (0, 0, 0.88)
    for f in range(c.first, c.last + 1):
        _, _, _, roll, pitch, yaw = marks(rows, f)
        t = math.sin(f * 0.076)
        t2 = math.sin(f * 0.043 + 1.1)
        jerry.place(f, pos=(0, 0, 0), pitch=pitch, roll=roll, yaw=yaw, ease="linear")
        floating = not returning or f < 714
        if floating:
            jerry.pose(
                f,
                "adrift",
                ease="linear",
                **{
                    "spine": [("x", -4.0 + t2 * 3.5), ("y", t * 2.5)],
                    "chest": [("x", -4.0 + math.sin(f * 0.076 - 0.5) * 4.0)],
                    "neck": [("x", 1.5 + t * 2.0), ("z", t2 * 2.5)],
                    "head": [("x", 3.0 + t * 3.5), ("z", t * 2.5), ("y", t2 * 3.0)],
                    "upper_arm.L": [("y", 40.0 + t2 * 7.0), ("x", 15.0 + t * 8.0)],
                    "upper_arm.R": [("y", -40.0 + t * 6.5), ("x", 15.0 + t2 * 7.5)],
                    "forearm.L": [("x", -18.0 + math.sin(f * 0.076 - 0.6) * 8.0)],
                    "forearm.R": [("x", -18.0 + math.cos(f * 0.068 - 0.4) * 7.5)],
                    "thigh.L": [("x", -14.0 + t2 * 7.0)],
                    "shin.L": [("x", 23.0 + math.sin(f * 0.065 - 0.7) * 9.0)],
                    "thigh.R": [("x", 9.0 - t * 6.5)],
                    "shin.R": [("x", 12.0 + math.cos(f * 0.072 - 0.5) * 8.5)],
                },
            )
        else:
            # Smooth resolute settle after the f714 awakening cut into grounded confrontation poise
            settle = min(1.0, max(0.0, (f - 714.0) / 18.0))
            s = settle * settle * (3.0 - 2.0 * settle)
            breath = math.sin((f - 714) * 0.095)
            jerry.pose(
                f,
                "steady",
                ease="linear",
                **{
                    "spine": [("x", -2.5 + 1.2 * s + breath * 0.8)],
                    "chest": [("x", -2.0 + 1.0 * s + breath * 1.1)],
                    "neck": [("x", 1.0 * (1.0 - s) - 0.8 * s), ("z", math.sin(f * 0.05) * 1.2)],
                    "head": [("x", 2.0 * (1.0 - s) - 1.5 * s + breath * 0.6),
                             ("z", math.sin(f * 0.05 - 0.3) * 1.8)],
                    "upper_arm.L": [("y", 62.0 + 6.0 * s), ("x", 10.0 - 2.0 * s)],
                    "upper_arm.R": [("y", -(63.0 + 5.5 * s)), ("x", 9.0 - 1.5 * s)],
                    "forearm": [("x", -18.0 + 5.0 * s + breath * 1.2)],
                },
            )
    # Pre-bake layered zero-G trailing limb drift & grounded confrontation life
    if not returning:
        disney.weightless_drift(jerry, c.first, c.last, amp=0.75, seed=11)
        disney.overlap(jerry, "limp", scale=0.60)
    else:
        if c.first < 714:
            disney.weightless_drift(jerry, c.first, min(c.last, 713), amp=0.70, seed=13)
        if c.last >= 714:
            disney.alive(jerry, max(c.first, 714), c.last, style="jerry", amp=0.50, hips=0.0, seed=19)
        disney.overlap(jerry, "solemn", scale=0.60, first=max(c.first, 714) if c.first < 714 <= c.last else None)
    jerry.morph("eyes in flight", sleeping_eyes)
    if not returning:
        jerry.morph_key(c.first, "eyes in flight", 1)
    elif c.first < 714:
        for frame, amount in [(682, 1), (716, 1), (718, 0.50), (721, 0), (768, 0)]:
            jerry.morph_key(frame, "eyes in flight", amount, ease="smooth")
    lens(c, jerry, rows, 0)
    if not returning:
        world.mail(c, 0, 180, count=8)
        for f, level in [
            (0, 0.58),
            (59, 0.62),
            (60, 1),
            (140, 0.92),
            (164, 0),
            (180, 0),
        ]:
            c.opacity(f, level, ease="linear")
    for f, exposure in [(0,1.0),(60,1.16),(82,1.42),(105,1.18),(120,1.08),
                        (682,1.54),(702,1.24),(714,1.20),(724,1.14),(851,1.14)]:
        c.exposure(f,exposure)
    c.sun(az=-46, el=36, strength=3.4, color=(1, 0.88, 0.72), angle=14)
    c.sun(az=126, el=32, strength=1.9, color=(0.65, 0.78, 1), angle=20)
    c.ambient(0.17, (0.79, 0.82, 0.87))


def courier(c):
    import courier_props
    import uniform

    man = gang.cast(c, "newman", head="calm")
    uniform.dress(man)
    man.place(c.first, pos=(0, 0, 0), yaw=0)
    man.pose(c.first, "stand", head=[("x", -3)], chest=[("x", 0)])
    # courier_props fits a static world-space strap mesh to the torso/shoulders at c.first,
    # so keep spine/chest/shoulders locked while giving neck, head, and free left hand calm life.
    courier_props.attach(c, man)
    for f in range(c.first, c.last + 1):
        pitch = marks(COURIER, f)[-2]
        t = f - c.first
        sway = math.sin(t * 0.14)
        sway2 = math.sin(t * 0.085 + 0.9)
        man.pose(
            f,
            "stand",
            ease="linear",
            **{
                "chest": [("x", 0)],
                "neck": [("x", pitch * 0.30 + sway * 0.7), ("z", sway2 * 1.4), ("y", sway * 0.6)],
                "head": [("x", pitch * 0.70 + sway * 1.0), ("z", sway2 * 2.2), ("y", -sway2 * 1.2)],
                "forearm.L": [("x", -10.0 + sway * 2.5)],
                "hand.L": [("x", sway2 * 3.0)],
                "fingers.L": [("y", 18.0 + sway * 4.0)],
            },
        )
    disney.overlap(man, "heavy", scale=0.55,
                   exclude=("torso", "legs", "arm.R", "shoulder.L", "upper_arm.L"))
    lens(c, man, COURIER, 31 if c.first == 769 else 12, courier=True)
    c.sun(az=-58, el=44, strength=3.8, color=(1, 0.82, 0.64), angle=9)
    c.sun(az=130, el=28, strength=1.1, color=(0.72, 0.81, 1), angle=17)
    c.ambient(0.075, (0.47, 0.54, 0.62))


def drift(c):
    c.camera.key(c.first, pos=(0, -3, 1), target=(0, 0, 1), zoom=300)

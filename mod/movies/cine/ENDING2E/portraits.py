"""Bridge and Lifestream portraits, using the same rig in every camera."""

from mathutils import Vector
import disney
from gang import POSES, cast

# Position of the eyes (the beak for the rooster), pixels per metre, camera-side
# head turn and pitch. The short flashes are cut on the original eye lines.
PORTRAITS = {
    "george": (102, 61, 728, -66, -3),
    "lil_jerry": (70, 110, 448, -67, 12),
    "peterman": (146, 49, 205, 4, 4),
    "frank": (139, 78, 476, -23, 1),
    "elaine": (178, 91, 636, 67, 0),
    "jerry": (111, 80, 465, -29, 0),
    "susan": (160, 106, 464, 0, 13),
}


def camera(c):
    c.camera.key(c.first, pos=(0, -3, 1.45), target=(0, 0, 1.45), zoom=300)


def mark(x, y, scale):
    return Vector(((x - 160) / scale, -3 + 300 / scale, 1.45 + (112 - y) / scale))


def safari(c):
    import sys
    from pathlib import Path
    import bpy

    path = str(Path(__file__).resolve().parents[1] / "FF_DAIKU")
    sys.path.insert(0, path)
    try:
        import peterman

        created = peterman.build()
    finally:
        sys.path.remove(path)
    carriage = bpy.data.objects.new("Peterman and the wheeled tiger", None)
    c.scene.collection.objects.link(carriage)
    for ob in created:
        if ob.parent is None:
            ob.parent = carriage
    return carriage


def open_eyes(actor, first, last):
    """Close the painted eyelids on one mesh and open them into the green light."""
    import numpy as np

    def lids(p):
        a = np.zeros_like(p)
        x, y, z = p.T
        for sign in (-1, 1):
            dx = (x - sign * 0.041) / 0.032
            centre = 0.038 + sign * (x - sign * 0.041) * 0.12
            weight = np.clip(1 - dx**6, 0, 1) * np.clip((0.071 - y) / 0.020, 0, 1)
            # Taper the deformation away from both the brow and the cheek.
            weight *= np.clip(1 - ((z - centre) / 0.033) ** 4, 0, 1)
            a[:, 2] += (centre - z) * weight * 0.93
        return a

    actor.morph("returning gaze", lids)
    for f, w in [
        (first, 1),
        (7758, 1),
        (7761, 0.76),
        (7765, 0.08),
        (7768, 0),
        (last, 1 if last <= 7758 else 0),
    ]:
        actor.morph_key(f, "returning gaze", w, ease="smooth")


def stage(c, who):
    import math

    c.poses.update(POSES)
    camera(c)
    x, y, scale, yaw, pitch = PORTRAITS[who]
    if who == "lil_jerry":
        import air_bud

        dog = air_bud.Dog(c, height=0.72, name="air bud", pup=False, collar=True)
        for f in range(c.first, c.last + 1):
            turn = (f - c.first) / max(1, c.last - c.first)
            e = turn * turn * (3.0 - 2.0 * turn)
            kwargs = dict(
                yaw=yaw + 4.0 * e,
                pitch=6.0 + 2.0 * math.sin(turn * math.pi),
                head=(-4.0 - 4.0 * e, 3.0 * math.sin(turn * math.pi), -4.0 * e),
                jaw_open=14.0 + 3.0 * e,
                ears=(5.0 + 4.0 * e, 6.0 * e),
                wag=0.35,
                wag_phase=turn * 3.0,
                tail_pitch=-4.0,
            )
            dog.key(f, (0, 0, 0), **kwargs)
            anchor = dog.where(f, "head", "eyes").lerp(dog.where(f, "head", "nose"), 0.48)
            shift = mark(x + 12, y - 14, scale * 0.76) - anchor
            dog.key(f, shift, **kwargs)
    elif who == "peterman":
        root = safari(c)
        for f in range(c.first, c.last + 1):
            t = (f - c.first) / max(1, c.last - c.first)
            root.rotation_euler = (math.radians(-1.2 * math.sin(t * math.pi)), 0.0, math.radians(yaw + 1.8 * math.sin(t * math.pi)))
            root.location = mark(x, y, scale) - root.rotation_euler.to_matrix() @ Vector((0, 0.023, 2.065))
            root.keyframe_insert("location", frame=f)
            root.keyframe_insert("rotation_euler", frame=f)
    else:
        a = cast(c, who, head="gentle" if who == "susan" else None)
        if who == "susan":
            open_eyes(a, c.first, c.last)
        style = who if who in disney.STYLES else "natural"
        disney.alive(a, c.first, c.last, style=style, amp=0.75 if who == "susan" else 0.85,
                     arms=0.0, hips=0.0, seed=sum(ord(ch) for ch in who) % 11)
        for f in range(c.first, c.last + 1):
            t = (
                (f - 7733) / (7787 - 7733)
                if who == "susan"
                else (f - c.first) / max(1, c.last - c.first)
            )
            turn = (1 - math.cos(t * math.pi)) * 0.5
            lower = pitch - 4.8 * turn if who == "susan" else pitch + 2.0 * turn
            a.pose(f, "stand", chest=[("x", -1.5 * turn if who == "susan" else 1.2 * turn)],
                   neck=[("z", 0.9 * turn)], head=[("x", lower), ("z", 2.8 * turn)], ease="linear")
            a.place(f, pos=(0, 0, 0), yaw=yaw, ease="linear")
            pivot = a.where(f, "head", local=a.face(0, -0.023, 0.034))
            a.place(
                f,
                pos=mark(x + 0.7 * turn, y - 0.8 * turn, scale) - pivot,
                ease="linear",
            )
    if who == "susan":
        c.sun(az=-40, el=38, strength=1.0, color=(0.42, 1, 0.46), angle=24)
        c.ambient(0.13, (0.23, 0.58, 0.35))
        for f, gain in [
            (c.first, 0.22),
            (7750, 0.55),
            (7763, 0.72),
            (7776, 1.08),
            (7782, 0.96),
            (7787, 0),
            (c.last, 0),
        ]:
            c.opacity(f, gain, ease="smooth")
    else:
        c.sun(az=-51, el=36, strength=3.6, color=(1, 0.71, 0.39), angle=19)
        c.sun(az=130, el=23, strength=1.3, color=(0.77, 0.87, 1), angle=26)
        c.ambient(0.26, (0.69, 0.65, 0.60))
        rim = c.lamp((-0.65, -3.2, 2.05), energy=0, color=(1, 0.88, 0.66), radius=0.75)
        rim.key(c.first, energy=0)
        rim.key(c.last, energy=95, ease="out")
        c.exposure(c.first, 0.75)
        c.exposure(c.last, 1.86, ease="out")

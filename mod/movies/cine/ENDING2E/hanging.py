"""Camera reverses and faces following the catch. The hands keep their world contacts."""

import math
import bpy
from mathutils import Quaternion
import disney
from gang import at_keys
from ledge_camera import MARKS, fit
from acting import Face
from performance import stage


def build(c):
    shot = next(n for n, rows in MARKS.items() if rows[0][0] == c.first)
    stage(c, "rescue_action", 1023, 1191)
    jerry, elaine = (c.actors[name] for name in ("jerry", "elaine"))
    keep = set(jerry.meshes + elaine.meshes)
    for obj in c.scene.objects:
        if (
            obj.type == "MESH"
            and obj not in keep
            and obj.name
            not in {
                "Jerry curled left hand",
                "Elaine reaching right hand",
                "Jerry rescue left cuff",
                "Elaine rescue jacket cuff",
            }
        ):
            obj.hide_render = True
    c.plate(c.first, 1)
    c.ambient(0.23, (0.75, 0.74, 0.55))
    c.sun(az=-70, el=62, strength=1.4, color=(1, 0.86, 0.64), angle=28)
    if shot == 20:
        c.sun(az=153, el=-10, strength=1.0, color=(0.26, 1, 0.70), angle=35)
    poses = {a: a.pose_keys.at(1191) for a in (jerry, elaine)}
    face = Face(c, jerry)
    face.jaw(c.first, 0)
    for start, words in [(1214, 32), (1296, 25), (1347, 18), (1401, 29)]:
        if c.first <= start <= c.last:
            face.say(start, words, cps=15, amount=0.42, beat=3)
    for f in range(c.first, c.last + 1):
        beat = math.sin((f - 1191) * 0.15)
        for a, data, look in [(jerry, poses[jerry], -28), (elaine, poses[elaine], -79)]:
            inherited, shift = data
            local = dict(inherited)
            if shot == 18:
                look = -36 if a is jerry else 60
            if shot == 21:
                look = 3 if a is jerry else -12
            if shot == 19 and a is elaine:
                look += 8 * math.sin((f - 1291) / 51)
            if shot == 20 and a is elaine:
                look = at_keys(
                    [(1393, -102), (1460, -113), (1490, -94), (1531, -116)], f
                )
            nod = (3 if a is jerry else 7) * math.sin((f - 1180) * 0.041) + 0.65 * beat
            if a is elaine and shot in (19, 20):
                nod += at_keys(
                    [
                        (1291, 5),
                        (1392, 20),
                        (1393, 24),
                        (1470, -17),
                        (1505, -22),
                        (1531, -10),
                    ],
                    f,
                )
            rotation = a.skel.fk(local, shift * a.model_h, upto="head")[
                "head"
            ].to_quaternion()
            turn = Quaternion((0, 0, 1), math.radians(look)) @ Quaternion(
                (1, 0, 0), math.radians(nod)
            )
            local["head"] = local["head"] @ rotation.conjugated() @ turn @ rotation
            a.pose_keys.key(f, (local, shift), ease="linear")
            a._cache.clear()
    # Alive breathing, speech body acting & gentle hanging sway (arms=0 keeps world hand contacts locked!)
    disney.overlap(jerry, "natural", scale=0.75, exclude=("arms", "legs"))
    disney.overlap(elaine, "natural", scale=0.75, exclude=("arms", "legs"))
    disney.alive(jerry, c.first, c.last, style="jerry", amp=0.72, arms=0.0, hips=0.0, seed=1)
    disney.alive(elaine, c.first, c.last, style="anxious", amp=0.78, arms=0.0, hips=0.0, seed=2)
    active_lines = [(start, words) for start, words in [(1214, 32), (1296, 25), (1347, 18), (1401, 29)]
                    if c.first - 10 <= start <= c.last]
    if active_lines:
        disney.speak_act(jerry, active_lines, cps=15.0, amp=0.7, arms=0.0, seed=shot)
    fit(c, shot, jerry, elaine)
    face.finish(range(c.first, c.last + 1))
    c.notes["scope"] = (
        "The original eye lines follow the same held grip and waist support into the ledge dialogue."
    )

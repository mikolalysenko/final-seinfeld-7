"""What NIVLSFS's cuts share: Newman and his one head, the fire's light, the mailbag at his hip,
the letter opener he drags, and his walk into the fire.

The wide view's geometry is `layout` (shared with the plate functions in `fire`): a level
camera at (0, 0, 0.72) looking along +y, Newman on the line of sight that keeps him on picture
column 195, the ground z = 0. The close view (f0-109) is its own small world: Newman at the
origin facing -y.
"""
import math

import acting
import gang
import layout as L
from acting import frame_head, frame_point  # noqa: F401  (the cuts import them from here)

OPENER = dict(length=1.5, grip=0.3)             # EARITHDD's letter opener


def newman(c):
    """Newman and his one head for the whole movie (`calm`, as in JENOVA_E), with its face."""
    man = gang.cast(c, "newman", head="calm")
    return man, acting.Face(c, man, "newman")


def fire_light(c, front=1.0, rim=1.0, fill=0.10):
    """He stands in the middle of a fire: a hot edge from behind and from both sides, the glow
    of the flames at his knees coming up his front. Returns the front light (it flickers)."""
    orange, hot = (1.0, 0.52, 0.16), (1.0, 0.74, 0.34)
    c.sun(az=180, el=28, strength=2.6 * rim, color=hot, angle=20)
    c.sun(az=105, el=10, strength=1.5 * rim, color=orange, angle=25)
    c.sun(az=-105, el=10, strength=1.5 * rim, color=orange, angle=25)
    key = c.sun(az=0, el=-32, strength=1.1 * front, color=orange, angle=30)
    c.ambient(fill, (1.0, 0.5, 0.2))
    return key


def close_light(c, key=2.4, rim=1.0, fill=0.06):
    """The close view: the fire is all round him. The big flames at the left of FF7's picture
    (his right) light that side of his face hot orange; the fire behind him edges his hair and
    shoulders; a little orange comes up from below. Returns the key (it flickers)."""
    k = c.sun(az=-62, el=6, strength=key, color=(1.0, 0.50, 0.15), angle=25)
    c.sun(az=160, el=35, strength=1.8 * rim, color=(1.0, 0.70, 0.30), angle=20)
    c.sun(az=110, el=15, strength=1.0 * rim, color=(1.0, 0.45, 0.12), angle=25)
    c.sun(az=10, el=-30, strength=0.55, color=(1.0, 0.45, 0.12), angle=30)
    c.ambient(fill, (1.0, 0.45, 0.2))
    k.key(0, energy=key)
    return k


LENS = dict(x=0.051, forward=-0.017, up=0.038, radius=0.031)     # read off a marked close-up of the `calm` head


def lens_fires(c, man, frames, level=1.0):
    """The fire in his glasses: a disc of reflected flame on each lens, riding the head."""
    import props
    for i, side in enumerate((1.0, -1.0)):
        p = c.prop(props.lens_fire, name=f"lens fire {i}", radius=LENS["radius"], seed=7.0 * i + 1, level=level)
        for f in frames:
            p.key(f, pos=man.face(side * LENS["x"], LENS["forward"], LENS["up"]), on=(man, "head"), ease="linear")


def flicker(light, first, last, base, depth=0.18, seed=1):
    """A fire's light is never steady: key `light` every three frames about `base`."""
    import random
    rnd = random.Random(seed)
    for f in range(first, last + 3, 3):
        light.key(f, energy=base * (1.0 + rnd.uniform(-depth, depth)), ease="linear")


def wear_mailbag(c, man, frames, bag_at=(-0.335, -0.03, 0.05), sway=None):
    """The mailbag on its strap: the strap rides his chest, the bag hangs from it at his right
    hip, swinging a little (`sway(frame)` degrees fore and aft)."""
    import props
    strap = c.prop(props.strap, name="strap")
    bag = c.prop(props.mailbag, name="mailbag")
    for f in frames:
        strap.key(f, pos=(0, 0, 0), on=(man, "chest"), ease="linear")
        s = sway(f) if sway else 0.0
        bag.key(f, pos=bag_at, rot=(s, 0, 8), on=(man, "hips"), ease="linear")
    return bag, strap


def drag_opener(c, man, first):
    """The giant letter opener in his left hand, its point on the ground behind him and out to
    his left: keyed in his own space, so it comes round with him and trails as he walks."""
    opener = c.prop("opener", **OPENER)
    pommel = (0.31, 0.06, 0.68)
    reach = math.sqrt(OPENER["length"] ** 2 - (pommel[2] - 0.02) ** 2)
    out = 0.52                                   # how much of that reach is out to his left
    tip = (pommel[0] + reach * out, pommel[1] + reach * math.sqrt(1 - out * out), 0.02)
    opener.key(first, pos=pommel, aim=tip, roll=20, on=man)
    man.reach("hand.L", first, opener.at("grip", (0.01, 0.04, 0.02), man), hint=(0.25, 0.78, -0.45))
    return opener


def walk(man, first=L.WALK[0], last=L.WALK[1], pose="walk"):
    """Newman's walk, slow and heavy: four-phase spline gait with weight-drop squash at contact,
    lateral hip shift and pelvic roll over the supporting leg, opposing chest twist, and delayed
    forearm drag on his swinging free right arm."""
    half = L.STEP / 2.0
    k = 0
    while first + k * half <= last + half:
        f = int(round(first + k * half))
        step, phase = divmod(k, 2)
        side = 1.0 if step % 2 == 0 else -1.0          # +1: the left leg is the one in front (or coming through)
        lead, trail = ("L", "R") if side > 0 else ("R", "L")
        if phase == 0:                                  # contact/down: lead leg lands, hips drop, chest counter-twists
            legs = {f"thigh.{lead}": [("x", -23)], f"shin.{lead}": [("x", 8)], f"foot.{lead}": [("x", -8)],
                    f"thigh.{trail}": [("x", 16)], f"shin.{trail}": [("x", 18)], f"foot.{trail}": [("x", 14)]}
            body = dict(_shift=(0.005 * side, 0.0, -0.020),
                        hips=[("y", -3.0 * side), ("z", 7.0 * side)],
                        spine=[("x", 4), ("y", 1.5 * side), ("z", -3.0 * side)],
                        chest=[("x", 3), ("z", -8.0 * side)],
                        head=[("x", 1), ("z", 4.0 * side)],
                        **{"upper_arm.R": [("y", -79), ("x", 8 - 14 * side)],
                           "forearm.R": [("x", -18 - 8 * side)]})
        else:                                           # passing/up: hip shifts over stance leg, trail knee lifts
            legs = {f"thigh.{lead}": [("x", 2)], f"shin.{lead}": [("x", 3)], f"foot.{lead}": [("x", 0)],
                    f"thigh.{trail}": [("x", -8)], f"shin.{trail}": [("x", 38)], f"foot.{trail}": [("x", -10)]}
            body = dict(_shift=(0.018 * side, 0.0, 0.004),
                        hips=[("y", 4.0 * side), ("z", 0.0)],
                        spine=[("x", 2), ("y", -3.0 * side)],
                        chest=[("x", 1), ("y", 2.0 * side), ("z", 2.0 * side)],
                        head=[("x", 3), ("z", -1.5 * side)],
                        **{"upper_arm.R": [("y", -79), ("x", 8 + 4 * side)],
                           "forearm.R": [("x", -22 + 6 * side)]})
        man.pose(f, pose, ease="spline" if k else None, **legs, **body)
        k += 1

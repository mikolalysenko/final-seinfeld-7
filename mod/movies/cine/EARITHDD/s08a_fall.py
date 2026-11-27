"""Shot 8, first part (f606-679): Susan in profile against the light. She tips forward out of
the frame, and the White Materia, the last postage-paid seal, drops out of her hair. The authored
seal close-up dissolves over this complete shot; no original hair can show through.

(The storyboard has a hair ribbon slip loose first, as Aerith's does; movie Susan wears none,
so the seal simply comes free as she goes.)"""
import disney
from common import altar_light, cast

CUT = {
    "shot": 8, "frames": [606, 679],
    "note": "Susan tips forward; the seal falls from her hair",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "use": [606, 622, 638, 654, 668]},
    "bloom": 0.3,
}

# she goes over her knees: the whole body pitches about them, and the shins, which stay on the
# floor, turn back by as much; upper body & arms yield progressively to gravity instead of a rigid hinge
TIP = [
    (606, 0, None, "kneel_dazed", {"upper_arm": [("y", 80), ("x", 6)], "forearm": [("x", -10)]}),
    (624, -1.5, "antic_soft", "kneel_dazed", {"spine": [("x", 2)], "head": [("x", -4), ("y", -3)],
                                              "upper_arm": [("y", 78), ("x", 2)], "forearm": [("x", -12)]}),
    (634, 9, "in", "kneel_fall", {"spine": [("x", 8)], "chest": [("x", 10)], "neck": [("x", -4)], "head": [("x", -6)],
                                  "upper_arm": [("y", 74), ("x", -14)], "forearm": [("x", -18)]}),
    (650, 48, "in", "kneel_fall", {"spine": [("x", 14)], "chest": [("x", 16)], "neck": [("x", 4)], "head": [("x", 2)],
                                   "upper_arm": [("y", 70), ("x", -42)], "forearm": [("x", -22)], "hand": [("x", -12)]}),
    (675, 74, "out", "kneel_fall", {"spine": [("x", 14)], "chest": [("x", 16)], "neck": [("x", 10)], "head": [("x", 10)],
                                    "upper_arm": [("y", 66), ("x", -60)], "forearm": [("x", -24)], "hand": [("x", -16)]}),
]


def build(c):
    susan = cast(c, "susan", head="pained")
    susan.pivot = (0, -0.03, 0.07)
    susan.place(606, pos=(0, 0, 0), yaw=0, pitch=0)
    for f, pitch, ease, base, extra in TIP:
        susan.place(f, pitch=pitch, ease=ease)
        susan.pose(f, base, shin=[("x", 96 - pitch)], foot=[("x", 50)], ease=ease, **extra)
    # Limp successive-breaking-of-joints lag on head, shoulders, arms & wrists as gravity takes her
    disney.overlap(susan, "limp", scale=0.95, exclude=("legs",))
    disney.alive(susan, 606, 632, style="susan", amp=0.5, sway=0.3, arms=0.2, hips=0.0, fade=4.0, seed=14)

    seal = c.prop("orb", radius=0.02, strength=1.1)
    crown = lambda f: tuple(susan.where(f, "head", 0.8, local=(0.0, 0.14, 0.0)))
    seal.visible(606, False)
    seal.visible(632, True)
    seal.key(632, pos=crown(632))
    seal.key(648, pos=(-0.25, 0.42, 1.32), ease="out")   # thrown up and back as her head goes down...
    seal.key(675, pos=(-0.3, 0.5, 1.12), ease="in")      # ...and starting to fall

    # in profile from her left; once she goes the camera follows her head most of the way down
    c.camera.key(606, pos=(1.5, -0.12, 1.05), target=(0.0, -0.12, 1.07), zoom=420)
    c.camera.key(630, pos=(1.5, -0.14, 1.05), target=(0.0, -0.16, 1.07))
    for f in range(633, 676, 3):
        head = susan.where(f, "head", 0.45)
        y = -0.16 + (head.y + 0.16) * 0.55 + 0.12
        z = max(1.07 + (head.z - 1.0) * 0.72, 0.52)
        c.camera.key(f, pos=(1.5, y, z), target=(0.0, y, z + 0.02), ease="linear")
    altar_light(c, shaft=0.8)

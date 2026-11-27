"""Shot 1 (f0-145): close on the sleeping Newman's arm inside the crystal. Jerry's hand reaches in
from the right through the crystal's skin holding the Black Mail, a black shipping label glowing
violet; he lets it go and draws his hand back, and the crystal carries the label on past Newman's arm and
to his chest and sinks into it like a stamp into wet wax, leaving a violet stain; the camera rises with
it to his face, eyes shut. Played straight and slow."""

import math
from mathutils import Vector

import crystal
import disney
import gang
import props
from gang import frame_point

CUT = {
    "shot": 1,
    "frames": [0, 145],
    "note": "Jerry's hand brings the Black Mail into the crystal; it sinks into Newman's chest",
    "plate": {"fn": "reach:press", "over": "reach:glass"},
    "bloom": 0.35,
}

# Story-synchronized initial label path in the picture: (frame, x, y)
ORB = [
    (0, 275, 105),
    (8, 275, 100),
    (16, 180, 105),
    (24, 125, 110),
    (32, 105, 108),
    (40, 100, 108),
    (48, 100, 111),
    (56, 92, 90),
]
LET_GO = (
    16  # Jerry's hand opens as far in as he can reach; the crystal carries the label on
)
PLANE_Y = (
    -0.13
)  # the label travels this far in front of Newman (his forearm is at y = 0)
# the camera after he lets go: it follows the label to the chest (frame, x, y of the label,
# distance, azimuth, elevation), then rises to his face (eyes: same columns)
FOLLOW = [
    (64, 100, 83, 0.72, 14, 7),
    (72, 115, 81, 0.70, 12, 8),
    (80, 135, 111, 0.66, 10, 9),
    (88, 140, 131, 0.62, 8, 10),
    (96, 155, 167, 0.60, 6, 10),
    (104, 180, 212, 0.58, 5, 11),
]
FACE = [
    (112, 170, 60, 0.56, 4, 10),
    (120, 160, 75, 0.54, 2, 10),
    (145, 160, 72, 0.52, 0, 10),
]
SINK = (90, 102)  # the label meets his chest, and is gone into it


def build(c):
    man = crystal.newman(c)
    man.place(0, pos=(0, 0, 0), yaw=0)
    man.pose(0, "float")
    man.pose(SINK[0], "float", head=[("x", 8)], ease="smooth")
    man.pose(SINK[1] + 4, "float", chest=[("x", -4)], head=[("x", 13)], ease="in_out3")
    man.pose(145, "float", chest=[("x", -2)], head=[("x", 12)], ease="smooth")
    disney.overlap(man, "solemn", scale=0.85)
    disney.alive(man, 0, 145, style="sleeping", amp=0.8, sway=0.35, arms=0.45, hips=0.1, seed=2)
    # Subtle involuntary chest pulse as the Black Mail sinks into him
    man.layer(lambda f: {"chest": [("x", -3.0 * math.sin(math.pi * (f - SINK[0]) / (SINK[1] - SINK[0] + 4)))],
                         "shoulder.L": [("z", 3.5 * math.sin(math.pi * (f - SINK[0]) / (SINK[1] - SINK[0] + 4)))],
                         "shoulder.R": [("z", -3.5 * math.sin(math.pi * (f - SINK[0]) / (SINK[1] - SINK[0] + 4)))]}
              if SINK[0] <= f <= SINK[1] + 4 else {})
    crystal.eyelids(c, man, list(range(0, 146)))

    # the camera holds on his left forearm and hand (his body off to the left) while the hand comes in
    hand = man.where(0, "hand.L")
    frame_point(c, 0, hand, 15, 6, 0.8, (165, 182), zoom=300)
    frame_point(c, LET_GO, hand, 15, 6, 0.8, (165, 182), zoom=300)

    # The floating label enters from Jerry, then clears the rebuilt torso.
    mail = c.prop(props.black_mail)
    m, zoom = c.camera.matrix(0)
    cam = m.to_translation()

    def on_plane(px):
        d = m.to_3x3() @ Vector(((px[0] - 160) / zoom, -(px[1] - 112) / zoom, -1.0))
        t = (PLANE_Y - cam.y) / d.y
        return cam + d * t

    for f, x, y in ORB:
        mail.key(f, pos=tuple(on_plane((x, y))), rot=(0, 0, 8))
    import crystal_body

    surface = crystal_body.chest_surface(man, range(SINK[0] - 4, 146))
    chest = tuple(surface[SINK[0]] + Vector((0, -0.04, 0)))
    inside = tuple(surface[SINK[1]] + Vector((0, 0.07, 0)))
    mail.key(SINK[0], pos=chest, rot=(0, 0, 0), ease="smooth")
    mail.key(SINK[1], pos=inside, rot=(0, 0, 0), ease="in")
    import crystal_chamber

    c.note(
        "letter_clearance", crystal_chamber.keep_letter_clear(man, mail, range(0, 91))
    )
    mail.visible(SINK[1] + 1, False)
    lamp = c.lamp((0, 0, 0), energy=14.0, color=props.VIOLET, radius=0.04)
    for f in range(0, SINK[1] + 1):
        lamp.key(f, pos=tuple(mail.point(f, "front")))
    lamp.key(SINK[1] + 6, energy=0.0)

    stain = c.prop(props.stain)
    for f in range(SINK[0] - 4, 146):
        stain.key(
            f,
            pos=tuple(surface[f] + Vector((0, -0.003, 0))),
            rot=(0, 0, 0),
            ease="linear",
        )
    stain.size(SINK[0] - 4, (0.001, 1, 0.001))
    stain.size(SINK[1], (0.07, 1, 0.07), ease="out")
    stain.size(122, (0.10, 1, 0.10))
    stain.size(140, (0.05, 1, 0.05), ease="in")
    crystal_body.fit_glow(man, stain, range(SINK[0] - 4, 146))
    stain.visible(0, False)
    stain.visible(SINK[0] - 4, True)

    # Jerry, outside the crystal at the right of the picture (out of it), his left hand on the label;
    # once his hand is back he steps away, out of the picture the camera turns to
    j = gang.cast(c, "jerry", head="dazed")
    # Keep his body outside the close camera while the reachable hand holds its fitted target.
    j.place(0, pos=(1.35, -0.30, -0.10), yaw=180)
    j.place(LET_GO + 4, pos=(1.35, -0.30, -0.10))
    j.place(LET_GO + 24, pos=(2.2, -0.6, -0.10), ease="in")
    j.pose(0, "stand")
    j.reach(
        "hand.L",
        0,
        lambda f: mail.point(f, "grip") + Vector((0.2373, 0.039, -0.01)),
        hint=(0.6, 0.2, -1.0),
    )
    j.reach(
        "hand.L",
        LET_GO,
        lambda f: mail.point(f, "grip") + Vector((0.2373, 0.039, -0.01)),
        hint=(0.6, 0.2, -1.0),
    )
    j.pose(LET_GO, "stand")
    j.pose(LET_GO + 8, "stand", upper_arm=[("y", 76), ("x", 30)])

    for f, x, y, d, az, el in FOLLOW:
        frame_point(
            c,
            f,
            (
                mail.point(f, "centre")
                if f <= SINK[1]
                else surface[f] + Vector((0, -0.003, 0))
            ),
            az,
            el,
            d,
            (x, y),
            zoom=300,
        )
    eyes = lambda f: man.where(f, "head", local=man.face(0, 0, 0.035))
    for f, x, y, d, az, el in FACE:
        frame_point(c, f, eyes(f), az, el, d, (x, y), zoom=300)
    crystal.light(c, key=1.22, fill=0.64)
    crystal.in_stone(
        man,
        0.55,
        0.95,
        tint=0.17,
        props=[c.props["newman lid 0"], c.props["newman lid 1"]],
    )
    c.exposure(0, 0.85)
    import mail_grip

    mail_grip.arm_only(j)
    mail_grip.align(j, range(LET_GO + 1))
    mail_grip.withdrawal(c, j, mail, LET_GO)
    # The gold pulse climbs with the label as it meets the sleeper.
    pulse = c.lamp((-0.6, -0.6, 2.0), energy=0, color=(1, 0.84, 0.34), radius=0.6)
    for f, energy in [(75, 0), (91, 36), (108, 55), (130, 31), (145, 18)]:
        pulse.key(f, energy=energy)

    import crystal_chamber

    crystal_chamber.skin(c)

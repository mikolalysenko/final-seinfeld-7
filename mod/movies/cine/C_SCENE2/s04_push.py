"""Shot 4 (f114-177): A slow push through authored mineral growth into the crystal, to the real Newman
asleep inside it: eyes shut, arms at his sides, in his Vandelay-issue undershirt, head a little
bowed. Played straight; as unsettling as FF7's sleeping god."""

import crystal
import disney

CUT = {
    "shot": 4,
    "frames": [114, 177],
    "note": "the push into the crystal: Newman asleep inside",
    "plate": {"fn": "stone:push", "over": "stone:glass"},
}

# where his eyes are in FF7's picture and the camera's distance from them: (frame, x, y, distance)
EYES = [
    (114, 154, -255, 1.56),
    (120, 154, -194, 1.50),
    (126, 155, -118, 1.41),
    (130, 156, -62, 1.35),
    (134, 157, -17, 1.29),
    (138, 158, 19, 1.23),
    (142, 159, 37, 1.19),
    (146, 159, 51, 1.15),
    (152, 159, 65, 1.05),
    (160, 159, 77, 0.94),
    (168, 159, 79, 0.87),
    (177, 159, 79, 0.86),
]


def build(c):
    man = crystal.newman(c)
    man.place(114, pos=(0, 0, 0), yaw=0)
    man.pose(114, "float")
    man.pose(177, "float", head=[("x", 12)], ease="in_out3")
    disney.overlap(man, "solemn", scale=0.85)
    disney.alive(man, 114, 177, style="sleeping", amp=0.95, sway=0.5, arms=0.7, hips=0.15, seed=1)
    disney.weightless_drift(man, 114, 177, amp=0.28, head=0.25, arms=0.45, legs=0.35, seed=1)
    crystal.eyelids(c, man, list(range(114, 178)))
    crystal.in_stone(
        man,
        0.55,
        0.95,
        tint=0.17,
        props=[c.props["newman lid 0"], c.props["newman lid 1"]],
    )
    eyes = lambda f: man.where(f, "head", local=man.face(0, 0, 0.035))
    import math
    from mathutils import Vector
    from gang import at_keys

    # The optical axis stays nearly level as the camera rises from below
    # the figure. Translating the camera preserves that horizon even when
    # the eyes are more than a picture height above the top of the shot.
    tilt = math.radians(8)
    back = Vector((0, -math.cos(tilt), math.sin(tilt)))
    up = Vector((0, math.sin(tilt), math.cos(tilt)))
    for f in range(114, 178):
        x, y, distance = at_keys([(row[0], row[1:]) for row in EYES], f, smooth=False)
        target = eyes(f) - up * ((112 - y) * distance / 300)
        target.x -= (x - 160) * distance / 300
        c.camera.key(f, pos=target + back * distance, target=target, zoom=300)
    crystal.light(c, key=1.22, fill=0.64)
    c.exposure(114, 0.85)

    import crystal_chamber

    crystal_chamber.skin(c)

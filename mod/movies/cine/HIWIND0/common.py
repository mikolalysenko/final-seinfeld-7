"""What HIWIND0's cuts share: Jerry on the tower's ladder with the stand across his back, and FF7's
camera as measured off its frames (the one staging, f0-130).

The camera descends the tower to Jerry's level and rises past the Highwind.
Its scale and aim match the visible head on the original hair track.
"""
import math

import disney
import gang

SIDE = "L"

# (frame, x, y, width): the middle of Cloud's hair in the picture and how wide it is, smoothed
HAIR = [(0, 171, 94, 22), (6, 168, 89, 25), (12, 161, 79, 30), (18, 164, 74, 36), (24, 177, 61, 44), (30, 178, 81, 54),
        (36, 173, 76, 58), (42, 163, 76, 62), (48, 165, 100, 66), (54, 176, 97, 72), (60, 188, 83, 74), (66, 187, 100, 74),
        (72, 177, 101, 66), (78, 167, 104, 52), (84, 159, 131, 35), (90, 147, 159, 26), (96, 138, 181, 21), (102, 136, 193, 18),
        (108, 134, 202, 14), (114, 133, 210, 11), (120, 132, 218, 9), (126, 131, 224, 7), (132, 130, 232, 6)]
# The original camera descends from above the tower to the climber's level,
# then rises just as he drops below the lens and the Highwind crosses it.
ELEVATION = [(0,42),(12,37),(24,29),(36,19),(48,10),(60,4),(72,2),
             (84,5),(96,7),(108,8),(132,9)]

LAST = 132
LOOK = 60                       # he stops and looks up: the airship's shadow
DUCK = 72                       # its hull comes over: he flattens against the ladder
PEEK = 96                       # ...and peeks up
CLIMB_ON = 106                  # and climbs on


def staging(c):
    """Jerry climbs the ladder toward us, hand over hand, the microphone stand across his back.
    He stops and looks up over his shoulder, mouth falling open (the airship); as its hull comes
    over he flattens himself against the ladder, head down between his arms (it is a hundred
    metres up); he peeks, and climbs on."""
    import acting
    import props
    jerry = gang.cast(c, "jerry", head="neutral")
    stand = gang.sling(c.prop(gang.mic_stand, name="stand", fat=.83), jerry, side=SIDE)
    lad = c.prop(props.ladder, name="ladder")
    ly = -0.30                                           # the ladder's rails, in front of him
    lad.key(0, pos=(0, ly, 0))
    # The original metal rungs already cross the live composite. Keep the
    # aligned contact geometry below the top landing of the service ladder.
    r = props.RUNG
    # the climb: a half-cycle moves one hand and the other foot up a rung, and him with them
    moves = [f for f in range(0, LOOK - 3, 6)] + [f for f in range(CLIMB_ON, LAST, 6)]
    z = 0.10
    limbs = {"hand.L": 5, "hand.R": 4, "foot.L": 1, "foot.R": 1}    # rung index each is on; both feet start on rung 1
    where = {"hand.L": (0.13, ly + 0.086), "hand.R": (-0.13, ly + 0.086), "foot.L": (0.16, ly + 0.16), "foot.R": (-0.16, ly + 0.16)}
    hints = {"hand.L": (0.8, 0.4, -0.6), "hand.R": (-0.8, 0.4, -0.6), "foot.L": (0.7, -0.3, 0.0), "foot.R": (-0.7, -0.3, 0.0)}

    def target(limb):
        x, y = where[limb]
        return (x, y, limbs[limb] * r + (0.1098 if "foot" in limb else -0.158))

    for limb in limbs:
        jerry.reach(limb, 0, target(limb), hint=hints[limb])
    jerry.place(0, pos=(0, 0.05, z), yaw=0)
    for i, f in enumerate(moves):
        pair = ("hand.R", "foot.L") if i % 2 == 0 else ("hand.L", "foot.R")
        side = 1 if i % 2 == 0 else -1                           # pulling side alternates each rung
        for limb in pair:
            jerry.reach(limb, f, target(limb), hint=hints[limb])
            start = target(limb)
            limbs[limb] += 1
            # Pull clear before rising. Shoes approach the next rung from above;
            # hooked fingers approach from below, with their palms facing the steel.
            arc = (((1, 0.015), (2, r / 2), (3, r - 0.015)) if limb.startswith("hand.")
                   else ((1, 0.10), (2, r + 0.04), (3, r + 0.04)))
            for dt, rise in arc:
                jerry.reach(limb, f + dt, (start[0], start[1] + 0.14, start[2] + rise), hint=hints[limb])
            jerry.reach(limb, f + 4, target(limb), hint=hints[limb], ease="out")
        z += r / 2
        # Weight shifts onto pulling side and dips slightly before hauling upward
        jerry.place(f + 2, pos=(0.018 * side, 0.055, z - r * 0.36), ease="spline")
        jerry.place(f + 5, pos=(0.006 * side, 0.048, z), ease="spline")
        jerry.pose(f, "climb", _shift=(0.014 * side, 0.0, -0.016),
                   hips=[("y", -4 * side), ("z", 5 * side)],
                   spine=[("x", 6), ("y", 3 * side)],
                   chest=[("x", -2), ("z", -8 * side)],
                   head=[("x", -15), ("z", 5 * side)], ease="spline" if i else None)
        jerry.pose(f + 3, "climb", _shift=(-0.008 * side, 0.0, 0.008),
                   hips=[("y", 3 * side), ("z", -3 * side)],
                   spine=[("x", 2)], chest=[("x", -4), ("z", 6 * side)],
                   head=[("x", -12), ("z", -4 * side)], ease="spline")
    stop = moves[[k for k, f in enumerate(moves) if f < LOOK][-1]] + 5
    jerry.place(CLIMB_ON, pos=(0, 0.05, jerry.place_keys.at(stop)[2]), ease="smooth")
    jerry.pose(LOOK - 2, "climb", head=[("x", -12), ("z", -4)], ease="antic_soft")
    jerry.pose(LOOK + 5, "look_up", ease="overshoot")                    # comic double-take up at airship
    jerry.pose(DUCK - 2, "look_up", head=[("x", -16), ("z", 26)], ease="antic_soft")
    jerry.pose(DUCK + 3, "duck", ease="snap")                            # crisp flinch flatten against ladder
    jerry.pose(PEEK - 2, "duck", ease="smooth")
    jerry.pose(PEEK + 4, "peek_up", ease="in_out3")                      # cautious peek up
    jerry.pose(CLIMB_ON - 2, "peek_up", ease="smooth")
    jerry.pose(CLIMB_ON + 2, "climb", ease="spline")
    # Overlap & alive breathing BEFORE grip.align_contacts so palms & soles lock onto rungs cleanly
    # (arms=0.0 in alive and excluding hand/fingers/foot in overlap preserves exact rung alignment!)
    disney.overlap(jerry, "snappy", scale=0.8, exclude=("hand", "fingers", "foot"))
    disney.alive(jerry, 0, LAST, style="jerry", amp=0.7, arms=0.0, hips=0.35, seed=2)
    # Nervous tremble while flattened under the roaring Highwind hull
    jerry.layer(lambda f: {"spine": [("x", 1.8 * math.sin(f * 2.1))], "head": [("y", 2.2 * math.cos(f * 2.3))]}
                if DUCK + 3 <= f <= PEEK - 2 else {}, fade=2.0)
    face = acting.Face(c, jerry, "jerry")
    face.jaw(0, 0.0)
    face.jaw(LOOK + 3, 0.0)
    face.jaw(LOOK + 7, 0.92, ease="overshoot_soft")                      # jaw drops a beat after head snaps up
    face.jaw(DUCK, 0.92)
    face.jaw(DUCK + 3, 0.0, ease="snap")
    face.finish(range(0, LAST + 1))

    import grip
    grip.align_contacts(jerry, range(LAST + 1))

    from climb_camera import fit
    fit(c, jerry, HAIR, ELEVATION)
    # sunset: low and warm from the side the girders are lit from, pink sky above
    c.sun(az=222, el=26, strength=3.2, color=(1.0, 0.68, 0.45), angle=20)
    c.sun(az=60, el=50, strength=0.6, color=(0.75, 0.6, 0.85), angle=40)
    c.ambient(0.22, (0.9, 0.72, 0.75))
    return jerry, stand, lad

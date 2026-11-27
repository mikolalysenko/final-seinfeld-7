"""What SOUTHMK's cuts share: the cast at the gang's heights, the light of the burning reactor,
and the five stagings (the girder, f0-49; the railing, f50-64; the blast, f65-119; the fall past
the lens, f120-144; the fall into the fog, f145-215).

FF7's camera holds still in every shot of this movie, so each staging has one fixed camera,
matched to FF7's framing by where a point of ours lands in the picture (gang.frame_point), and
things are placed by picture position and distance (`world_at`)."""
import math

import disney
import gang

STAND = None                    # the microphone stand is on his back all movie (gang.sling)
SIDE = "L"


def world_at(c, frame, px, dist):
    """The world point `dist` metres in front of the camera that lands on picture point `px`
    (320x224) at `frame`."""
    m, zoom = c.camera.matrix(frame)
    from mathutils import Vector
    p = Vector(((px[0] - 160) / zoom * dist, (112 - px[1]) / zoom * dist, -dist))
    return tuple(m @ p)


def fall(z0, f0, f, g=9.8, scale=1.0):
    """Height of something let go at frame f0 from z0, at frame f (15 frames a second)."""
    t = max(0.0, f - f0) / 15.0
    return z0 - 0.5 * g * scale * t * t


def fire_light(c, az, el, strength=3.0, fill=0.35, ambient=0.12):
    """The reactor burning: a hot orange key from `az`, a dim cool fill from the other side."""
    c.sun(az=az, el=el, strength=strength, color=(1.0, 0.62, 0.3), angle=25)
    c.sun(az=az + 180, el=20, strength=fill, color=(0.45, 0.6, 0.75), angle=40)
    c.ambient(ambient, (0.75, 0.7, 0.68))


# ---- shot 1 (f0-49): on the girder ---------------------------------------------------------------

SLIP = 39                       # his fingers open
GONE = 47                       # out of the bottom of the picture (FF7's Cloud is gone by f47)


def girder_scene(c):
    """Jerry hangs one-handed from the torn girder with the stand across his back, looking up at
    Elaine, who lies over the walkway's edge above him reaching down. He tugs his lapel straight
    with his free hand (chin up: he meant to do this), gives her a one-armed shrug (what can you
    do), and his fingers open; he drops away down the picture still mid-shrug while she lunges
    after him."""
    import props
    g = c.prop(props.girder, name="girder")
    root, aim = (-1.55, 0.55, 0.5), (0.12, -0.05, 0.0)
    g.key(0, pos=root, aim=aim, roll=8)
    grip = tuple(g.point(0, "grip"))

    jerry = gang.cast(c, "jerry", head="neutral")
    stand = gang.sling(c.prop(gang.mic_stand, name="stand", fat=1.6), jerry, side=SIDE)
    hang = (grip[0] + 0.05, grip[1] + 0.06, grip[2] - 1.97)
    yaw = 18
    jerry.place(0, pos=hang, yaw=yaw)
    # a slow pendulum swing on the arm (spline so he never freezes at the ends)
    for f, dy in ((0, 0.0), (12, 0.04), (24, -0.03), (SLIP, 0.02)):
        jerry.place(f, pos=(hang[0], hang[1] + dy, hang[2]), yaw=yaw + dy * 60, ease="spline" if f else None)
    jerry.pose(0, "hang")
    jerry.pose(8, "hang", chest=[("x", -2)], head=[("x", -28), ("z", 15)], ease="spline")
    jerry.pose(12, "hang_tug", ease="antic_soft")
    jerry.pose(19, "hang_tug", chest=[("x", -11)], head=[("x", -35), ("z", 22), ("y", -5)], ease="overshoot")
    jerry.pose(23, "hang", ease="spline")
    jerry.pose(27, "hang_shrug", ease="overshoot")                               # crisp Seinfeld shrug
    jerry.pose(35, "hang_shrug", head=[("x", -20), ("z", 2), ("y", 22)], ease="spline")
    jerry.pose(SLIP - 1, "hang_shrug", head=[("x", -8), ("z", -14), ("y", 4)], ease="snap")  # comic glance at fingers
    jerry.pose(SLIP, "hang_shrug", head=[("x", -12), ("z", -16), ("y", 8)], ease="overshoot")
    jerry.pose(SLIP + 3, "drop", ease="snap")
    jerry.pose(GONE + 2, "drop", **{"thigh.L": [("x", -52)], "thigh.R": [("x", 14)]}, ease="spline")
    # Pendulum leg-lag while hanging (legs trail his body swing with gravity!) + snappy overlap
    disney.overlap(jerry, "snappy", scale=0.85, exclude=("hand.R", "fingers.R"))
    disney.alive(jerry, 0, SLIP, style="jerry", amp=0.85, arms=0.2, hips=0.45, seed=1)
    jerry.layer(lambda f: {
        "thigh.L": [("x", 9.0 * math.sin((f - 3.0) * 0.26)), ("y", -4.0 * math.cos((f - 3.0) * 0.22))],
        "shin.L": [("x", 12.0 * math.sin((f - 5.0) * 0.26))],
        "thigh.R": [("x", -7.0 * math.sin((f - 2.0) * 0.26)), ("y", 4.0 * math.cos((f - 2.0) * 0.22))],
        "shin.R": [("x", 10.0 * math.sin((f - 4.5) * 0.26))],
    }, first=0, last=SLIP, fade=2.0)
    disney.flail(jerry, SLIP + 1, GONE + 2, intensity=0.6, seed=3, fade=2.0)
    jerry.squash(SLIP, 0.0).squash(SLIP + 4, 0.038, "in")
    # The wrist sits below the beam; the curled fingertips meet its underside.
    from hang_contact import wrist, AIM_OFFSET
    from mathutils import Vector
    jerry.reach("hand.R", 0, wrist, hint=(-0.6, 0.4, 0.3))
    jerry.reach("hand.R", SLIP, wrist, hint=(-0.6, 0.4, 0.3), weight=1.0)
    jerry.reach("hand.R", SLIP + 2, wrist, hint=(-0.6, 0.4, 0.3), weight=0.0)
    over_grip = lambda f: Vector(wrist(f)) + Vector(AIM_OFFSET)
    jerry.aim("hand.R", 0, over_grip)
    jerry.aim("hand.R", SLIP, over_grip)
    jerry.aim("hand.R", SLIP + 2, over_grip, weight=0)
    lapel = lambda f: jerry.where(f, "chest", local=(-0.09, -0.17, 0.1))
    jerry.reach("hand.L", 9, lapel, hint=(0.8, 0.1, -0.6), weight=0.0)
    jerry.reach("hand.L", 13, lapel, hint=(0.8, 0.1, -0.6), weight=1.0, ease="out", arc=(0.06, -0.07, 0.04))
    jerry.reach("hand.L", 16, lambda f: jerry.where(f, "chest", local=(-0.09, -0.18, 0.02)), hint=(0.8, 0.1, -0.6), weight=1.0, ease="snap")
    jerry.reach("hand.L", 19, lambda f: jerry.where(f, "chest", local=(-0.09, -0.17, 0.1)), hint=(0.8, 0.1, -0.6), weight=1.0, ease="out")
    jerry.reach("hand.L", 23, lapel, hint=(0.8, 0.1, -0.6), weight=0.0, ease="out")
    # the drop: straight down, faster than life
    for f in range(SLIP, GONE + 3):
        jerry.place(f, pos=(hang[0], hang[1], fall(hang[2], SLIP + 1, f, scale=2.2)), yaw=yaw + (f - SLIP) * 2,
                    pitch=-(f - SLIP) * 1.5, ease="linear")

    # the camera: high in front of him, looking down past his raised hand
    gang.frame_point(c, 0, (grip[0], grip[1], grip[2] - 0.85), 12, 52, 3.1, (178, 150), zoom=300, roll=-14)

    # Elaine: flat on her front on the walkway above, urgently reaching & coaxing him up (never frozen!)
    elaine = gang.cast(c, "elaine", head="neutral")
    eyaw = 40
    elaine.pivot = (0.0, 0.0, 0.0)
    elaine.place(0, pos=(-1.4, 1.6, 0.9), yaw=eyaw)
    elaine.pose(0, "kneel_reach")
    want = world_at(c, 0, ELAINE_PX, ELAINE_DIST)
    for _ in range(3):                                   # slide her until her head is there
        have = elaine.where(0, "head", 0.45)
        x, y, z = elaine.place_keys.at(0)[:3]
        elaine.place(0, pos=(x + want[0] - have[0], y + want[1] - have[1], z + want[2] - have[2]))
    base = elaine.place_keys.at(0)[:3]
    elaine.pose(10, "kneel_reach", spine=[("x", 41)], chest=[("x", 32), ("z", 6)],
                head=[("x", -22), ("z", 12)], **{"upper_arm.R": [("z", 76), ("y", -36)], "forearm.R": [("x", -26)]}, ease="spline")
    elaine.pose(22, "kneel_reach", spine=[("x", 36)], chest=[("x", 28), ("z", -5)],
                head=[("x", -28), ("z", -6)], **{"upper_arm.L": [("z", -78), ("y", 38)], "forearm.L": [("x", -22)]}, ease="spline")
    elaine.pose(32, "kneel_reach", spine=[("x", 42)], chest=[("x", 34), ("z", 5)],
                head=[("x", -32), ("z", -8)], **{"upper_arm.R": [("z", 78), ("y", -30)]}, ease="spline")
    elaine.pose(SLIP, "kneel_reach", spine=[("x", 34)], chest=[("x", 26)], head=[("x", -36)], ease="antic_soft")  # gasp pull-back
    elaine.pose(GONE, "kneel_lunge", ease="overshoot")
    disney.overlap(elaine, "snappy", scale=0.85)
    disney.alive(elaine, 0, GONE, style="anxious", amp=1.1, hips=0.25, seed=2)
    elaine.place(SLIP, pos=base)
    elaine.place(GONE, pos=(base[0] + 0.14, base[1] - 0.14, base[2] - 0.04), ease="overshoot_soft")
    return jerry, elaine, g, stand, grip


ELAINE_PX = (70, 36)            # where FF7's Tifa has her head in shot 1
ELAINE_DIST = 3.1


# ---- shot 2 (f50-64): at the railing -------------------------------------------------------------

BLAST = 55                      # the tank's fire reaches her


def railing_scene(c):
    """Close on Elaine at the railing, the reactor's tank and its 05 beside her: she is looking
    down over the rail where he went when the tank goes up; the fire lights her face, her head
    snaps away from it and her forearm comes up over her face, and the blast shoves her back."""
    import props
    elaine = gang.cast(c, "elaine", head="neutral")
    elaine.place(50, pos=(0, 0, 0), yaw=0)
    rail = c.prop(props.rail, name="rail")
    rail.key(50, pos=(0, -0.32, 1.0))
    elaine.pose(50, "rail_lean", head=[("x", 12), ("z", -16)])
    elaine.pose(53, "rail_lean", head=[("x", 16), ("z", -8)], ease="spline")
    elaine.pose(BLAST - 1, "rail_lean", chest=[("z", 6)], head=[("x", 8), ("z", 26)], ease="snap")  # whips round at the roar
    elaine.pose(BLAST + 2, "flinch", ease="overshoot")
    elaine.pose(64, "flinch", spine=[("x", 2), ("z", -34)], head=[("x", 20), ("z", -32)], ease="spline")
    disney.overlap(elaine, "snappy", scale=0.8, exclude=("hand.L",))
    disney.alive(elaine, 50, 64, style="anxious", amp=0.9, arms=0.2, seed=3)
    disney.impulse(elaine, BLAST, duration=10, forward=-14.0, side=-14.0, squash=0.025, head_whip=1.2, arms=0.45)
    for hand, s in (("hand.L", 1), ("hand.R", -1)):
        on_rail = rail.at((s * 0.24, 0, 0.02))
        elaine.reach(hand, 50, on_rail, hint=(s * 0.8, 0.3, -0.4))
        elaine.reach(hand, BLAST, on_rail, hint=(s * 0.8, 0.3, -0.4), weight=1.0)
        elaine.reach(hand, BLAST + 2, on_rail, hint=(s * 0.8, 0.3, -0.4), weight=1.0 if hand == "hand.L" else 0.0)
    elaine.place(BLAST, pos=(0, 0, 0))
    elaine.place(64, pos=(0.0, 0.16, 0.0), ease="snap")                 # shoved back from the rail
    head = (0, -0.12, 1.42)
    gang.frame_point(c, 50, head, 0, 6, 1.7, (114, 98), zoom=300)
    gang.frame_point(c, 64, head, 0, 6, 1.55, (112, 96), zoom=300)
    # the fire: in the picture's right (az 30), low, growing
    c.sun(az=40, el=10, strength=1.0, color=(1.0, 0.6, 0.25), angle=30)
    hot = c.lamp((1.2, -1.6, 1.0), energy=0.0, color=(1.0, 0.72, 0.38), radius=1.0)
    for f, e in ((50, 150.0), (BLAST, 500.0), (58, 1300.0), (64, 1500.0)):
        hot.key(f, energy=e, ease="linear")
    c.ambient(0.12, (0.7, 0.66, 0.65))
    return elaine


# ---- shot 3 (f65-119): the blast -----------------------------------------------------------------

IN = 76                         # George reaches her
SHIELD = 80                     # ...and is crouched behind her, her between him and the fire
LOOK = 89                       # she turns round to glare at him
SPIN, SPUN = 96, 104            # he swings the pair of them round: his back to the fire


def blast_scene(c):
    """Elaine is down on the catwalk, propped on her hands, facing the fire (the picture's right).
    George scurries in from the left bent double, pulls her up onto her knees and crouches behind
    her: she is between him and the blast. He peeks over her shoulder; she cowers, then turns
    round and glares at him. He swings the two of them round in front of her, so his back is to
    the fire, and hunches over her with his arms round her as the fire washes past."""
    george = gang.cast(c, "george", head="neutral")
    elaine = gang.cast(c, "elaine", head="neutral")
    ex, gx = 0.16, -0.56                       # where she kneels; where he crouches behind her (clear of torso clip)
    # -- Elaine
    elaine.place(65, pos=(ex - 0.25, 0.0, 0), yaw=90)
    elaine.place(IN, pos=(ex - 0.25, 0.0, 0), yaw=90)
    elaine.place(SHIELD, pos=(ex, 0.0, 0), yaw=90, ease="overshoot_soft")
    elaine.pose(65, "sit_prop")
    elaine.pose(70, "sit_prop", head=[("x", 14), ("z", 12)], ease="spline")
    elaine.pose(IN, "sit_prop", head=[("x", -2), ("z", -24)], ease="overshoot_soft")
    elaine.pose(SHIELD, "kneel_up", ease="overshoot_soft")
    elaine.pose(SHIELD + 3, "cower", ease="snap")
    elaine.pose(LOOK - 2, "cower", head=[("x", 10), ("z", -14)], ease="antic_soft")
    elaine.pose(LOOK + 2, "glare", ease="overshoot")
    elaine.pose(SPIN, "glare", head=[("z", -42), ("x", -8), ("y", -10)], ease="smooth")
    elaine.pose(SPUN, "cower", ease="in_out3")
    elaine.pose(119, "cower", head=[("x", 22)], ease="smooth")
    disney.overlap(elaine, "snappy", scale=0.85, exclude=("hand.L", "hand.R"))
    disney.alive(elaine, 65, 119, style="anxious", amp=1.0, arms=0.2, hips=0.2, seed=4)
    elaine.layer(lambda f: {"spine": [("x", 2.0 * math.sin(f * 2.1))], "head": [("x", 2.5 * math.cos(f * 2.3))]}
                 if f >= SPUN else {}, fade=2.0)
    face = lambda side, up: (lambda f: elaine.where(f, "head", local=elaine.face(side * 0.06, 0.07, up)))
    for hand, side in (("hand.L", 1), ("hand.R", -1)):
        hint = (side * 0.7, 0.1, -0.7)
        elaine.reach(hand, SHIELD, face(side, 0.03), hint=hint, weight=0.0)
        elaine.reach(hand, SHIELD + 3, face(side, 0.03), hint=hint, weight=1.0, ease="out")
        elaine.reach(hand, LOOK - 1, face(side, 0.03), hint=hint, weight=1.0)
        elaine.reach(hand, LOOK + 2, face(side, 0.03), hint=hint, weight=0.0, ease="out")
        elaine.reach(hand, SPUN - 2, face(side, 0.05), hint=hint, weight=0.0)
        elaine.reach(hand, SPUN + 1, face(side, 0.05), hint=hint, weight=1.0, ease="out")
    # Keep the near hand against her own chest during the glare; the old
    # hands-on-hips sweep passes straight through George's puffer sleeve.
    close_hand = lambda f: elaine.where(f, "chest", local=(-0.08, -0.22, 0.05))
    for f in (LOOK + 2, SPIN, SPIN + 3):
        elaine.reach("hand.R", f, close_hand, hint=(-0.6, -0.3, -0.5), weight=1.0, ease="smooth")
    # -- George: frantic bouncing scurry -> guilty shrink -> centrifugal swing -> shuddering huddle
    george.place(65, pos=(-1.9, 0.35, 0), yaw=90)
    for i, f in enumerate(range(66, IN, 2)):
        bob = -0.095 if i % 2 == 0 else -0.055
        george.pose(f, "scurry_a" if i % 2 == 0 else "scurry_b", _shift=(0, -0.02, bob),
                    chest=[("x", 16), ("z", 8 if i % 2 == 0 else -8)], ease="spline" if i else None)
    george.place(IN - 1, pos=(gx - 0.05, 0.35, 0), yaw=90, ease="snap")
    george.place(SHIELD, pos=(gx, 0.02, 0), yaw=90, ease="overshoot_soft")
    george.pose(IN + 1, "hide", ease="overshoot")
    george.pose(SHIELD + 2, "peek", ease="overshoot")
    george.pose(LOOK, "peek", head=[("x", -10), ("z", 20)], ease="smooth")
    george.pose(LOOK + 3, "hide", head=[("x", 16), ("z", -8)], ease="snap")          # caught: guilty squash shrink
    george.pose(SPIN, "hide", head=[("x", 18), ("z", -14)], ease="smooth")
    george.pose(SPUN, "huddle", ease="overshoot_soft")
    george.pose(119, "huddle", spine=[("x", 44)], head=[("x", 24)], ease="smooth")
    george.squash(LOOK, 0.0).squash(LOOK + 3, -0.042, "snap").squash(SPIN, -0.015, "smooth").squash(SPUN, 0.0, "smooth")
    disney.overlap(george, "snappy", scale=0.85, exclude=("hand.L", "hand.R"))
    disney.alive(george, SHIELD, 119, style="george", amp=1.1, arms=0.15, hips=0.25, seed=5)
    # Centrifugal lean during the 180 spin + organic fire-blast shudder during huddle
    george.layer(lambda f: {"spine": [("y", -14.0 * math.sin(math.pi * (f - SPIN) / (SPUN - SPIN)))],
                            "chest": [("y", -10.0 * math.sin(math.pi * (f - SPIN) / (SPUN - SPIN)))]}
                 if SPIN <= f <= SPUN else (
                     {"spine": [("x", 3.2 * math.sin(f * 2.0))], "chest": [("x", 2.8 * math.sin(f * 2.0 - 0.5))],
                      "head": [("x", 4.0 * math.sin(f * 2.3)), ("y", 2.5 * math.cos(f * 1.9))]}
                     if f > SPUN else {}))
    shoulder = lambda side: (lambda f: elaine.where(f, "chest", local=(side * 0.16, 0.02, 0.12)))
    for hand, side in (("hand.L", -1), ("hand.R", 1)):
        george.reach(hand, IN - 1, shoulder(side), hint=(0.6 * (1 if hand.endswith("L") else -1), 0.2, -0.6), weight=0.0)
        george.reach(hand, IN + 2, shoulder(side), hint=(0.6 * (1 if hand.endswith("L") else -1), 0.2, -0.6), weight=1.0)
        george.reach(hand, SPIN, shoulder(side), hint=(0.6 * (1 if hand.endswith("L") else -1), 0.2, -0.6), weight=1.0)
        george.reach(hand, SPIN + 3, shoulder(side), hint=(0.6 * (1 if hand.endswith("L") else -1), 0.2, -0.6), weight=0.0)
    # -- the swing: the pair turns 180 degrees about the point between them, George arcing wide
    # in front (no parka-through-torso clipping!), ending on the fire's side facing her
    mid = ((ex + gx) / 2, 0.02)
    for f in range(SPIN, SPUN + 1):
        t = (f - SPIN) / (SPUN - SPIN)
        t = t * t * (3 - 2 * t)
        a = math.radians(180 * t)
        for actor, x0, yaw0, shrink in ((elaine, ex, 90, -0.04), (george, gx, 90, -0.10)):
            rx, ry = x0 - mid[0], 0.02 - mid[1]
            r = math.hypot(rx, ry) - shrink * math.sin(math.pi * t)
            ang = math.atan2(ry, rx) + a
            actor.place(f, pos=(mid[0] + r * math.cos(ang), mid[1] + r * math.sin(ang), 0), yaw=yaw0 + 180 * t, ease="linear")
    # in the huddle he is close over her
    george.place(119, pos=(mid[0] + (mid[0] - gx) * 0.86, mid[1], 0), yaw=270)
    elaine.place(119, pos=(mid[0] - (ex - mid[0]) * 0.9, mid[1], 0), yaw=270)
    # -- the camera: level with them, close
    gang.frame_point(c, 65, (mid[0], 0.0, 0.5), 0, 4, 2.0, (150, 136), zoom=300)
    # -- the light: the fire on the right, white-hot, and getting brighter
    c.sun(az=95, el=15, strength=4.0, color=(1.0, 0.75, 0.45), angle=30)
    c.sun(az=260, el=30, strength=0.6, color=(1.0, 0.45, 0.2), angle=30)        # the orange steel on the left
    c.ambient(0.18, (0.8, 0.7, 0.6))
    for f, e in ((65, 0.95), (90, 1.05), (119, 1.15)):
        c.exposure(f, e)
    return george, elaine


# ---- shots 4-5 (f120-144): down past the girders and past the lens ------------------------------

# where his chest is in the picture and how far off it is, read off FF7's Cloud (he falls at a
# camera that looks straight up, head to the picture's left, face down at us)
LENS = [(120, (150, 108), 5.6), (124, (138, 120), 4.6), (128, (150, 132), 3.6), (131, (165, 140), 2.8),
        (134, (150, 148), 2.0), (136, (135, 156), 1.5), (137, (118, 160), 1.25), (138, (90, 166), 1.0),
        (139, (30, 178), 0.8), (140, (-150, 200), 0.58), (141, (-760, 240), 0.45), (144, (-1500, 300), 0.3)]
SCREAM = 133


def lens_scene(c):
    """He comes down out of the dark between the girders face-down at the camera, arms and legs
    going, turning a little as he falls; his mouth opens as he gets close, and he fills the
    picture and is past the lens."""
    import acting
    c.camera.key(120, pos=(0, 0, 0), target=(0, 0, 10), zoom=300)
    jerry = gang.cast(c, "jerry", head="neutral")
    stand = gang.sling(c.prop(gang.mic_stand, name="stand", fat=1.2), jerry, side=SIDE)
    jerry.pivot = (0.0, 0.0, 1.2)
    for f in range(120, 145):
        px = gang.at_keys([(r[0], r[1]) for r in LENS], f, smooth=False)
        d = math.exp(gang.at_keys([(r[0], math.log(r[2])) for r in LENS], f, smooth=False))
        chest = world_at(c, 120, px, d)
        t = (f - 120) / 24.0
        jerry.place(f, pos=(chest[0], chest[1], chest[2] - 1.2), yaw=-90 + 25 * t, pitch=96 - 18 * math.sin(t * 5),
                    roll=14 * math.sin(t * 7), ease="linear")
    for i, f in enumerate(range(120, 141, 3)):
        jerry.pose(f, "flail_a" if i % 2 == 0 else "flail_b", ease="spline" if i else None)
    jerry.pose(136, "spread", head=[("x", -26)], ease="overshoot")
    jerry.pose(141, "spread", head=[("x", -30)], ease="spline")
    disney.overlap(jerry, "limp", scale=0.7)
    disney.flail(jerry, 120, 144, intensity=0.8, seed=11, fade=2.0)
    face = acting.Face(c, jerry, "jerry")
    face.jaw(120, 0.0)
    face.jaw(SCREAM - 3, 0.1)
    face.jaw(SCREAM + 1, 1.0, ease="overshoot_soft")
    face.jaw(144, 1.0)
    face.finish(range(120, 145))
    c.each_frame(lambda f: visibility(jerry, stand, f, f < 142))
    # the fire far below lights him from under the girders; the plate's steel is orange-lit
    c.sun(az=0, el=-60, strength=3.2, color=(1.0, 0.6, 0.28), angle=30)
    c.sun(az=180, el=-20, strength=1.2, color=(1.0, 0.45, 0.2), angle=30)
    c.ambient(0.14, (0.8, 0.65, 0.55))
    return jerry, stand


# ---- shot 6 (f145-190): away into the fog --------------------------------------------------------

# where his chest is and how far below the camera, from FF7's Cloud tracked by colour (orange-lit
# against the grey fog): 130 px long at f147, 43 at f151, 12 at f161, a speck by f183
FOG = [(145, (175, 60), 0.7), (146, (160, 110), 1.6), (147, (140, 155), 4.0), (149, (145, 160), 7.5),
       (151, (146, 163), 12.0), (155, (147, 164), 21.0), (161, (150, 164), 44.0), (171, (146, 162), 130.0),
       (183, (140, 161), 260.0), (190, (139, 161), 360.0)]


def fog_scene(c):
    """Straight down from above: he goes past the lens and away into the fog on his back, looking
    up at us, still giving the shrug from the girder (what can you do), turning slowly, until he
    is a speck and gone."""
    c.camera.key(145, pos=(0, 0, 0), target=(0, 0.0001, -10), zoom=300)
    jerry = gang.cast(c, "jerry", head="neutral")
    stand = gang.sling(c.prop(gang.mic_stand, name="stand", fat=2.0, glow=0.15), jerry, side=SIDE)
    jerry.pivot = (0.0, 0.0, 1.0)
    for f in range(145, 191):
        px = gang.at_keys([(r[0], r[1]) for r in FOG], f, smooth=False)
        d = math.exp(gang.at_keys([(r[0], math.log(r[2])) for r in FOG], f, smooth=False))
        chest = world_at(c, 145, px, d)
        jerry.place(f, pos=(chest[0], chest[1], chest[2] - 1.0), yaw=200 + (f - 145) * 2.2, pitch=-90 + 10 * math.sin((f - 145) / 6.0),
                    ease="linear")
    jerry.pose(145, "flail_a")
    jerry.pose(148, "flail_b", ease="spline")
    jerry.pose(152, "shrug", ease="overshoot")             # ...and there it is again
    jerry.pose(190, "shrug", head=[("y", 14), ("x", -10)], ease="spline")
    disney.overlap(jerry, "limp", scale=0.75)
    disney.weightless_drift(jerry, 150, 190, amp=0.75, arms=0.35, legs=1.2, head=0.7, seed=9, fade=3.0)
    # lit from above by the fire, the fog's grey from below; the fog veils him as he sinks into it
    c.sun(az=20, el=70, strength=4.2, color=(1.0, 0.5, 0.22), angle=30)
    c.ambient(0.2, (0.7, 0.72, 0.75))
    c.each_frame(lambda f: visibility(jerry, stand, f, f < 191))
    c.exposure(218, 1.0)
    c.exposure(241, 0.0, ease="linear")
    c.plate(218, 1.0)
    c.plate(241, 0.0, ease="linear")
    return jerry, stand


def visibility(actor, prop, frame, shown):
    """Let the actor leave the shot without fading the authored environment."""
    wanted = actor.heads.get(actor.head_keys.at(frame))
    heads = set(actor.heads.values())
    for mesh in actor.meshes:
        mesh.hide_render = not shown or (mesh in heads and mesh != wanted)
    prop.obj.hide_render = not shown

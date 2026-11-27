"""What ONTRAIN's cuts share: Jerry, the microphone stand across his back, FF7's camera as
measured off its frames, and the two stagings (the leap, f0-58; the roof, f60-92).

Both stagings keep Jerry at the stage's origin and move the camera's framing instead (gang.follow):
FF7's camera tilts and sweeps the whole time and carries no camera blocks, so where his feet
land in the picture, and how big he is, were read off FF7's frames (Cloud tracked by the colour
of his hair), and the stage's camera is turned until Jerry's feet land there.
"""
import disney
import gang

SIDE = "L"                      # the microphone stands over his left shoulder in this movie: the roof's camera is on his left

# ---- the leap (shot 1, f0-58): the ledge, the jump, the landing ---------------------------------

WALKS, WINDUP, JUMP, LANDS = 12, 27, 30, 46      # he reaches the edge; sinks; leaves it; his feet touch the roof

# The middle of Cloud's hair in FF7's frames 0-43, tracked by its colour (orange against the
# night): he walks up to the edge of the lit wall (f0-12, his legs behind it), stands on it,
# goes up (f30-36) and comes down past it.
HAIR = [(145, 8), (144, 7), (143, 7), (144, 8), (142, 8), (143, 10), (143, 9), (142, 10), (142, 8), (143, 7), (142, 8), (141, 10), (141, 13), (140, 15), (140, 18), (139, 21), (139, 23), (139, 26), (138, 28), (138, 29), (138, 32), (137, 34), (137, 36), (136, 37), (136, 40), (136, 41), (136, 44), (137, 46), (138, 48), (140, 48), (139, 41), (139, 37), (139, 30), (138, 26), (138, 23), (139, 20), (140, 17), (142, 18), (143, 20), (143, 26), (145, 34), (148, 47), (149, 65), (152, 84)]

# After that he is in the wall's shadow and was read off the frames: (frame, az, el, pixels a
# metre, where his feet are in the 320x224 picture) as he lands and FF7's camera sweeps in.
ROOF_ROWS = [
    (44, 14, -20, 30, (153, 133)), (45, 16, -16, 31, (151, 146)), (46, 18, -12, 32, (150, 149)), (47, 19, -11, 34, (148, 147)),
    (48, 20, -10, 36, (143, 142)), (49, 22, -9, 38, (142, 138)), (50, 24, -8, 40, (140, 136)), (51, 28, -8, 44, (133, 135)),
    (52, 32, -7, 48, (128, 133)), (53, 40, -7, 58, (115, 138)), (54, 48, -6, 70, (100, 150)), (55, 56, -5, 86, (75, 170)),
    (56, 62, -5, 92, (40, 172)), (57, 68, -4, 96, (8, 172)), (58, 72, -4, 98, (-25, 172)),
]
FEET = 33                       # Cloud's boots are this far under the middle of his hair when he stands
SIZE = 26.0                     # pixels a metre on the ledge: Jerry stands 46 px, as tall as Cloud with his spikes


def leap_rows():
    """FF7's camera for the leap, as gang.follow takes it: where Jerry's feet are and how big
    he is on every frame. Walking up (f0-12) he is lower, coming up behind the wall; in the
    air his feet hang a little lower than Cloud's boots stood."""
    rows = []
    for f, (x, y) in enumerate(HAIR):
        if 0 < f < 28 or 31 < f < 38:                                    # the slow parts: take the tracker's jitter out
            near = HAIR[f - 1:f + 2]
            x, y = sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near)
        low = 7.0 * max(0.0, 1.0 - f / WALKS) + (3.0 if f >= JUMP else 0.0)
        size = SIZE + max(0, f - 40)
        rows.append((f, 12, -33 + max(0, f - 30) * 0.6, size, (x, y + FEET + low)))
    return rows + ROOF_ROWS


def wall_edge(f, x=145.0):
    """The row of the lit wall's top edge at column x in frame f (f0-13): measured either side
    of Cloud as the first warm row under the sky. It comes down 2.42 rows a frame as FF7's
    camera tilts up, and lies a little lower to the left."""
    return 15.0 + 2.42 * f - 0.033 * (x - 145.0)


def leap(c):
    """Jerry walks up to the edge of the overpass wall with the stand across his back, looks
    over, and teeters; he shrugs; he pinches his nose, puts the other arm straight up and
    goes off like a man into a pool. At the top of the jump the pose goes: arms wheeling, legs
    running on air, down past the wall. He comes down on the car's roof on both feet, knees
    deep and arms straight out, tips forward, tips back, and has it."""
    jerry = gang.cast(c, "jerry", head="neutral")
    jerry.place(0, pos=(0, 0, 0), yaw=0)
    # far off he is 46 pixels tall: the stand is drawn fat so its pole is two pixels; on the
    # roof, close, it is the stand of the close-up
    far = gang.sling(c.prop(gang.mic_stand, name="stand far", fat=3.0, glow=0.1), jerry, side=SIDE)
    near = gang.sling(c.prop(gang.mic_stand, name="stand", fat=1.25), jerry, side=SIDE)
    far.visible(LANDS + 3, False)
    near.visible(-10 ** 6, False)
    near.visible(LANDS + 3, True)

    # -- up to the edge: four springy contrapposto steps (the wall hides his legs)
    for i, f in enumerate(range(0, WALKS + 1, 3)):
        s = 1 if i % 2 == 0 else -1
        jerry.pose(f, "walk", _shift=(0.01 * s, 0, -0.016 if i % 2 else 0.004),
                   spine=[("x", 3), ("y", -3 * s)], chest=[("x", 2), ("z", 8 * s)], head=[("x", -2), ("z", -3 * s)],
                   **{"upper_arm.L": [("y", 74), ("x", 26 * s)], "forearm.L": [("x", -24 - 10 * s)],
                      "upper_arm.R": [("y", -74), ("x", -26 * s)], "forearm.R": [("x", -24 + 10 * s)]},
                   ease="spline" if i else None)
    # -- the edge: a look over it, comic windmill teeter, and crisp Seinfeld shrug
    jerry.pose(14, "teeter", ease="overshoot")
    jerry.pose(16, "teeter_b", ease="overshoot")
    jerry.pose(18, "teeter", chest=[("x", -8), ("y", 10)], head=[("x", 18), ("y", -8)], ease="spline")
    jerry.pose(20, "shrug", ease="overshoot")                        # ...but what can you do
    jerry.pose(23, "shrug", head=[("y", -12), ("x", 5), ("z", -6)], ease="smooth")
    jerry.pose(25, "pool", ease="overshoot_soft")                    # nose, arm up
    jerry.pose(WINDUP, "pool", chest=[("x", -6)], ease="smooth")
    jerry.pose(JUMP - 1, "pool", **POOL_SINK, ease="antic")          # deep anticipation crouch
    # -- the jump: stretched launch -> hang time -> staggered panic flail
    jerry.pose(JUMP + 1, "pool", _shift=(0, 0, 0.025), spine=[("x", -8)], chest=[("x", -8)],
               **{"thigh": [("x", -8)], "shin": [("x", 8)], "foot": [("x", 36)]}, ease="snap")
    jerry.pose(JUMP + 6, "pool", **{"thigh": [("x", -10)], "shin": [("x", 14)], "foot": [("x", 30)]}, ease="spline")
    for i, f in enumerate(range(JUMP + 8, LANDS, 2)):
        jerry.pose(f, "air_a" if i % 2 == 0 else "air_b", ease="spline")
    nose = lambda f: jerry.where(f, "head", local=jerry.face(-0.03, 0.05, -0.005))
    jerry.reach("hand.R", 22, nose, hint=(-0.5, -0.5, -0.7), weight=0.0)
    jerry.reach("hand.R", 25, nose, hint=(-0.5, -0.5, -0.7), weight=1.0, ease="out", arc=(-0.09, -0.06, 0.04))
    jerry.reach("hand.R", JUMP + 6, nose, hint=(-0.5, -0.5, -0.7), weight=1.0)
    jerry.reach("hand.R", JUMP + 8, nose, hint=(-0.5, -0.5, -0.7), weight=0.0, ease="out")
    jerry.place(JUMP + 6, pitch=0)
    jerry.place(JUMP + 9, pitch=-14, ease="overshoot_soft")          # leaning back, as if that slowed it
    jerry.place(LANDS - 2, pitch=-8, ease="spline")
    jerry.place(LANDS, pitch=4, ease="in")
    jerry.place(LANDS + 3, pitch=0, ease="out")
    # -- the roof: squash impact, counter-wheeling recovery, and crisp settle
    jerry.pose(LANDS, "land", ease="snap")
    jerry.pose(LANDS + 1, "land", _shift=(0, 0, -0.17), spine=[("x", 26)], ease="out")
    jerry.pose(49, "tip_fwd", ease="overshoot")
    jerry.pose(52, "tip_back", ease="overshoot")
    jerry.pose(54, "tip_fwd", spine=[("x", 12)], chest=[("x", 8), ("y", 6)], ease="spline")
    jerry.pose(57, "steady", ease="overshoot_soft")
    jerry.pose(58, "steady")

    # Grounded physical squash & stretch on takeoff and landing impact (feels weighty, never rubbery)
    jerry.squash(WINDUP, 0.0).squash(JUMP - 1, -0.042, "out").squash(JUMP + 1, 0.040, "snap").squash(JUMP + 5, 0.0, "smooth")
    jerry.squash(LANDS - 1, 0.025, "in").squash(LANDS + 1, -0.048, "snap").squash(49, 0.015, "out").squash(52, -0.018, "smooth").squash(56, 0.0, "smooth")
    disney.overlap(jerry, "snappy", scale=0.85, exclude=("hand.R",))
    disney.flail(jerry, JUMP + 7, LANDS - 1, intensity=0.55, seed=7, fade=2.0)
    disney.alive(jerry, 55, 58, style="jerry", amp=0.9, seed=1)

    gang.follow(c, leap_rows())
    # the night: sodium lamps from below and in front, the reactor's green from the sky behind
    c.sun(az=-35, el=8, strength=2.6, color=(1.0, 0.8, 0.5), angle=20)
    c.sun(az=150, el=55, strength=0.9, color=(0.5, 0.9, 0.7), angle=30)
    c.ambient(0.14, (0.75, 0.9, 0.85))
    return jerry


# the knees going down under the pool pose
POOL_SINK = {"_shift": (0, 0, -0.07), "thigh": [("x", -40)], "shin": [("x", 66)], "foot": [("x", -26)], "spine": [("x", 10)]}


# ---- the roof (shot 1, f60-92): close, from beside the car ---------------------------------------

HIT = 66                        # Jerry's forehead (and mic stand) meets the tunnel's steel clearance beam!
DOWN = 70                       # he slams flat on his back
SITS = 81                       # he groggily sits up clutching his forehead
LAST = 92                       # the roof has carried him out of the picture
SCALE = 104.0                   # slightly closer so Jerry's double-take, headbonk and dazed face read unmistakably
ROOF_Y = 180                    # the row of the picture the roof's top is on
YAW = 35                        # he kneels three-quarters to the camera; the train runs toward -y (the picture's left)

# The right edge of FF7's Cloud, frame by frame (the 95th percentile of his orange highlights):
# he is fixed to the roof, so this is how the roof slides under FF7's camera. From f92 it is
# carried on at the same speed (he has left the picture; the roof is all but black).
_EDGE = {75: 219, 76: 218, 77: 214, 78: 208, 79: 201, 80: 193, 81: 184, 82: 174, 83: 160, 84: 147, 85: 134, 86: 119,
         87: 103, 88: 84, 89: 68, 90: 49, 91: 31}

# Crisp 3-frame camera impact shake on the headbonk (f66-68) so the viewer feels the CLANG-BONK!
_SHAKE = {HIT: (4.5, -5.5), HIT + 1: (-3.5, 4.0), HIT + 2: (2.0, -2.0)}


def edge(f):
    if f <= 74:
        return 188 + 2.29 * (f - 60)
    return _EDGE[f] if f in _EDGE else 31 - 18 * (f - 91)


def anchor(f):
    """Where the stage's origin (the roof under Jerry's knee) is in the picture at frame f."""
    sx, sy = _SHAKE.get(f, (0.0, 0.0))
    return (edge(f) - 65.0 + sx, ROOF_Y + sy)


# how lit FF7's own frames are (mean of the picture, 0-255): the wall outside, the dark, the lamps going by
LUM = {60: 21, 61: 18.5, 62: 17.5, 63: 17, 64: 19.8, 65: 15.8, 66: 10.9, 67: 5.1, 68: 3.8, 69: 18.8, 70: 31, 71: 38, 72: 30,
       73: 11.3, 74: 5.7, 75: 3.8, 76: 3.3, 77: 3.2, 78: 3.5, 79: 3.3, 80: 3.7, 81: 4.7, 82: 6.5, 83: 8.2, 84: 10.5, 85: 13,
       86: 16.5, 87: 17.6, 88: 18.3, 89: 15.3, 90: 11.3, 91: 7.3, 92: 4.9}


def roof(c):
    """Close on the car's roof. Jerry on one knee with the microphone standing up over his
    shoulder, tugging his lapels straight, chin up: he meant to do that. The industrial
    yellow-striped tunnel girder rushes in at forehead height; he double-takes (f64), flinches
    half a beat too late (f65), and BONKS his forehead squarely into the beam (f66) — snapping
    his head back into his dazed expression in a burst of sparks and camera shake as the beam
    clotheslines him flat on his back with his sneakers in the air (f67-75). In the tunnel he
    groggily sits up clutching and rubbing his bonked forehead as the roof carries him away."""
    import math
    jerry = gang.cast(c, "jerry", head="neutral")
    # Swap to Jerry's stunned/dazed face on the exact frame of the headbonk!
    jerry.head(60, "neutral")
    jerry.head(HIT, "dazed")
    stand = gang.sling(c.prop(gang.mic_stand, name="stand", fat=1.25), jerry, side=SIDE)
    a = math.radians(YAW)
    back = (-math.sin(a), math.cos(a))                              # behind him, in the world's xy
    # pitch turns him about his hips, so falling back and sitting up leave them where they are
    jerry.pivot = (0.0, 0.05, 0.5 * jerry.height)
    hips = jerry.pivot[2]
    lie = (back[0] * 0.34, back[1] * 0.34, 0.30 - hips)             # flat: his back on the stand, on the roof
    sit = (back[0] * 0.34, back[1] * 0.34, 0.13 - hips)             # sitting: on the roof itself

    # Keep Jerry upright on the exact BONK frame (f66) so his forehead visibly smashes FLUSH into the
    # steel clearance beam, THEN launch immediate whiplash recoil across f67 -> f68 -> f70!
    jerry.place(60, pos=(0, 0, 0), yaw=YAW, pitch=0)
    jerry.place(HIT, pos=(0, 0, 0), yaw=YAW, pitch=-3, ease="snap")
    jerry.place(HIT + 1, pos=(back[0] * 0.14, back[1] * 0.14, -0.06), yaw=YAW, pitch=-40, ease="snap")
    jerry.place(HIT + 2, pos=(back[0] * 0.26, back[1] * 0.26, -0.16), yaw=YAW, pitch=-74, ease="linear")
    jerry.place(DOWN, pos=lie, yaw=YAW, pitch=-92, ease="out")
    jerry.place(DOWN + 2, pos=(lie[0], lie[1], lie[2] + 0.065), pitch=-82, ease="out")       # crisp comic bounce
    jerry.place(DOWN + 4, pos=lie, pitch=-91, ease="in")
    jerry.place(DOWN + 6, pos=lie, pitch=-90, ease="out")
    jerry.place(SITS - 3, pos=(lie[0], lie[1], lie[2] - 0.02), pitch=-72, ease="antic_soft") # heave anticipation
    jerry.place(SITS, pos=sit, pitch=-24, ease="overshoot_soft")                             # groggy sit-up
    jerry.place(LAST, pos=sit, pitch=-20, ease="smooth")

    # -- the body (smug lapel puff -> wide-eyed double-take -> flinch -> DIRECT FOREHEAD BONK -> whiplash -> dazed sit)
    jerry.pose(60, "proud")
    jerry.pose(62, "proud", chest=[("x", -11)], head=[("x", -15), ("z", 16)], ease="overshoot")
    jerry.pose(64, "seen", ease="snap")
    jerry.pose(HIT - 1, "flinch", ease="snap")
    jerry.pose(HIT, "bonk", ease="snap")
    jerry.pose(HIT + 1, "flung", ease="snap")
    jerry.pose(HIT + 2, "flung", spine=[("x", -18)], head=[("x", -18)],
               **{"thigh.L": [("x", -84)], "shin.L": [("x", 30)],
                  "thigh.R": [("x", -68)], "shin.R": [("x", 48)]}, ease="linear")
    jerry.pose(DOWN, "feet_up", ease="overshoot")
    jerry.pose(DOWN + 3, "feet_up", **{"thigh.L": [("x", -84)], "shin.L": [("x", 26)],
                                       "thigh.R": [("x", -90)], "shin.R": [("x", 14)]}, ease="spline")
    jerry.pose(DOWN + 6, "feet_up", **{"thigh.L": [("x", -72)], "shin.L": [("x", 14)],
                                       "thigh.R": [("x", -62)], "shin.R": [("x", 36)]}, ease="spline")
    jerry.pose(SITS, "sit", spine=[("x", 15)], chest=[("x", 14)], head=[("x", 10), ("z", 14)],
               **{"fingers.L": [("y", 34)]}, ease="overshoot_soft")
    for i, f in enumerate(range(SITS + 3, LAST + 1, 3)):                           # groggy dazed head wobble
        jerry.pose(f, "sit", spine=[("x", 15), ("y", 4 if i % 2 else -4)],
                   head=[("x", 10), ("z", 22 if i % 2 else 4), ("y", 8 if i % 2 else -7)],
                   **{"fingers.L": [("y", 34)]}, ease="spline")

    # Crisp physical squash/stretch on the BONK and roof slam!
    jerry.squash(HIT - 1, -0.015, "in").squash(HIT, -0.060, "snap").squash(HIT + 1, 0.042, "out").squash(DOWN, -0.038, "snap").squash(DOWN + 3, 0.0, "smooth")
    disney.overlap(jerry, "snappy", scale=0.72, exclude=("hand.L", "hand.R"))
    disney.impulse(jerry, HIT + 1, duration=8, forward=-22.0, side=6.0, squash=0.0, head_whip=1.35, arms=0.70)
    disney.alive(jerry, SITS, LAST, style="jerry", amp=0.95, arms=0.0, hips=0.2, seed=4)

    # -- his hands: smug lapel tug (f60-63); later tenderly rubbing his high forehead (leaving his dazed eyes 100% clear!)
    chest = lambda f, x, y, z: jerry.where(f, "chest", local=(x, y, z))
    for hand, side in (("hand.L", 1), ("hand.R", -1)):
        hint = (side * 0.8, 0.1, -0.6)
        jerry.reach(hand, 60, lambda f, s=side: chest(f, s * 0.09, -0.16, 0.12), hint=hint)
        jerry.reach(hand, 62, lambda f, s=side: chest(f, s * 0.085, -0.17, 0.04), hint=hint, ease="snap")
        jerry.reach(hand, 63, lambda f, s=side: chest(f, s * 0.085, -0.17, 0.04), hint=hint)
        jerry.reach(hand, 64, lambda f, s=side: chest(f, s * 0.085, -0.17, 0.04), hint=hint, weight=0.0)
    # Left hand reaches cleanly up to the top-front crown/hairline so BOTH wide dazed eyes stay 100% unobstructed!
    brow_wrist = lambda f, dx=0.0, dz=0.0: jerry.where(f, "head", local=jerry.face(0.105 + dx, 0.010, 0.175 + dz))
    brow_aim = lambda f: jerry.where(f, "head", local=jerry.face(-0.02, 0.045, 0.205))
    jerry.reach("hand.L", SITS - 5, lambda f: brow_wrist(f), hint=(0.95, 0.15, -0.75), weight=0.0)
    jerry.reach("hand.L", SITS - 1, lambda f: brow_wrist(f), hint=(0.95, 0.15, -0.75), weight=1.0, ease="overshoot_soft", arc=(0.06, 0.0, 0.08))
    jerry.aim("hand.L", SITS - 1, brow_aim)
    for i, f in enumerate(range(SITS + 1, LAST + 1, 2)):
        dx = 0.024 if i % 2 == 0 else -0.016
        dz = 0.016 if i % 2 == 0 else -0.010
        jerry.reach("hand.L", f, lambda f, dx=dx, dz=dz: brow_wrist(f, dx, dz), hint=(0.95, 0.15, -0.75), ease="smooth")
        jerry.aim("hand.L", f, brow_aim, ease="smooth")
    prop_at = (sit[0] + back[0] * 0.32 - back[1] * 0.26, sit[1] + back[1] * 0.32 + back[0] * 0.26, 0.05)
    jerry.reach("hand.R", SITS - 5, prop_at, hint=(-0.6, 0.8, 0.2), weight=0.0)
    jerry.reach("hand.R", SITS, prop_at, hint=(-0.6, 0.8, 0.2), weight=1.0)

    # -- the stand: clipped right after his forehead and knocked askew behind him
    s = 1.0 if SIDE == "R" else -1.0
    askew = (-0.3 * s, 0.42, 0.86)
    gang.sling(stand, jerry, HIT - 1, side=SIDE)
    gang.sling(stand, jerry, HIT + 1, side=SIDE, mic=(-0.22 * s, 0.64, 0.72), ease="out")
    gang.sling(stand, jerry, DOWN, side=SIDE, mic=askew)

    # Measure Jerry's EXACT forehead world position AT f66 (HIT) so the yellow-striped steel girder
    # presses LITERALLY FLUSH against his forehead & hairline on f66 — unmistakable direct headbonk!
    forehead = tuple(jerry.where(HIT, "head", local=jerry.face(0.0, 0.060, 0.095)))
    beam_z = forehead[2] - 0.015                                     # squarely hits forehead & curls; cleanly clears arms/sneakers!
    # Crisp radial comic impact sparks bursting RIGHT OUT of the forehead-to-girder contact point!
    gang.sparks(c, HIT, (forehead[0] + 0.05, forehead[1] + 0.02, forehead[2] + 0.02), n=32, seed=3,
                velocity=((-1.3, 1.9), (0.8, 4.6), (-2.4, 2.2)), life=7,
                size=0.020, strength=3.4, color=(1.0, 0.66, 0.14), gravity=5.2)
    # Secondary spark shower as the mic stand drags across the girder one frame later
    mic_hit = tuple(stand.point(HIT, "mic"))
    gang.sparks(c, HIT + 1, (mic_hit[0], mic_hit[1] + 0.15, beam_z + 0.02), n=16, seed=7,
                velocity=((-0.8, 1.4), (1.4, 5.5), (-2.2, 0.5)), life=6,
                size=0.016, strength=2.4, color=(1.0, 0.42, 0.08), gravity=6.0)
    # Warm soft impact accent on Jerry's bonked face (no blown-out white hotspot on the beam!)
    flare = c.lamp((forehead[0] + 0.62, forehead[1] + 0.25, forehead[2] - 0.12), energy=0.0, color=(1.0, 0.78, 0.38), radius=0.28)
    for f, e in ((HIT - 1, 0.0), (HIT, 55.0), (HIT + 1, 20.0), (HIT + 2, 0.0)):
        flare.key(f, energy=e, ease="linear")

    # -- the tunnel's industrial steel clearance girder and dark tunnel ceiling behind it
    slab = c.prop(tunnel_roof, name="tunnel")
    speed = 0.76                                                     # readable rush-in across f62..66!
    for f in range(60, LAST + 1):
        # At f == HIT, leading lip (y=0) sits flush at forehead[1] + 0.03 (zero gap!)
        slab.key(f, pos=(0.0, forehead[1] + 0.03 + (f - HIT) * speed, beam_z), ease="linear")

    # -- the camera: beside the car, level with its roof; the roof slides under it (+ impact shake on f66-68)
    for f in range(60, LAST + 1):
        gang.frame_point(c, f, (0, 0, 0), 90, 6, 400.0 / SCALE, anchor(f), zoom=400, ease="linear")

    # -- the light: warm station sodium lamps + gentle tunnel rim so Jerry's dazed face always reads cleanly
    c.sun(az=300, el=14, strength=3.0, color=(1.0, 0.74, 0.40), angle=20)
    c.sun(az=52, el=24, strength=1.9, color=(1.0, 0.84, 0.58), angle=28)
    c.ambient(0.18, (0.82, 0.86, 0.78))
    for f in range(60, LAST + 1):
        c.exposure(f, max(0.76, min(1.22, 0.46 + LUM[f] / 24.0)), ease="linear")
    return jerry


def tunnel_roof(stage, length=40.0, width=5.0, depth=3.0):
    """Midgar industrial tunnel entrance: a visibly lit riveted steel I-beam clearance girder
    with worn yellow-and-black hazard stripes on the leading lip (y = -0.45..0, z = 0..0.38),
    transitioning seamlessly into the pitch-black tunnel ceiling behind it (y = -40..-0.42)."""
    import bmesh
    from mathutils import Vector

    bm = bmesh.new()
    dark = stage.principled("tunnel dark", (0.0015, 0.001, 0.0008), roughness=1.0)
    steel = stage.principled("tunnel steel girder", (0.11, 0.10, 0.095), roughness=0.58, metallic=0.55)
    under = stage.principled("tunnel steel underside", (0.016, 0.015, 0.014), roughness=0.94)
    yellow = stage.principled("clearance hazard yellow", (0.82, 0.54, 0.03), roughness=0.58)
    stripe_blk = stage.principled("clearance hazard black", (0.018, 0.018, 0.020), roughness=0.65)
    mats = [dark, steel, yellow, stripe_blk, under]

    def add_box(cx, cy, cz, sx, sy, sz, mi, bottom_mi=None):
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co = Vector((v.co.x * sx + cx, v.co.y * sy + cy, v.co.z * sz + cz))
        for f in {f for v in r["verts"] for f in v.link_faces}:
            f.material_index = bottom_mi if (bottom_mi is not None and f.normal.z < -0.5) else mi

    # 1. Pitch-dark tunnel roof behind the front girder (merges cleanly into FF7's black tunnel frames)
    add_box(0.0, -0.42 - length * 0.5, depth * 0.5, width, length, depth, 0)

    # 2. Chunky Midgar industrial steel I-beam lintel at the leading face (y = -0.44..0.0, z = 0.0..0.44)
    # Dark matte underside so the beam never casts a bright grey ceiling stripe on f67-69!
    add_box(0.0, -0.22, 0.035, width, 0.44, 0.07, 1, bottom_mi=4)
    add_box(0.0, -0.22, 0.22, width, 0.36, 0.30, 1, bottom_mi=4)
    add_box(0.0, -0.22, 0.40, width, 0.46, 0.08, 1, bottom_mi=4)
    add_box(0.0, -0.22, 1.72, width, 0.42, 2.56, 0)

    # 3. Bold alternating yellow/black low-clearance hazard plates across the leading lip (+Y face)
    # AND along the bottom corner so the beam pops unmistakably from f62 -> f66!
    n_stripes = 16
    sw = width / n_stripes
    for i in range(n_stripes):
        x0 = -width * 0.5 + (i + 0.5) * sw
        mi = 2 if (i % 2 == 0) else 3
        add_box(x0, -0.015, 0.16, sw * 0.98, 0.036, 0.19, mi)

    # 4. Raised industrial bolts/gussets along the front lip so the steel beam reads as solid metal!
    for i in range(-8, 9):
        add_box(i * 0.28, -0.002, 0.035, 0.045, 0.025, 0.040, 1)
        add_box(i * 0.28, -0.002, 0.400, 0.045, 0.025, 0.040, 1)

    o = stage.mesh_object("tunnel roof", bm, mats, smooth=False)
    o.visible_shadow = False
    return o, {"lip": (0, 0, 0)}

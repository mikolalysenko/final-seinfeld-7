"""What DUMCRUSH's cuts share: the wheelchair (its frame and its two big wheels, keyed as one),
Jerry limp in it, Elaine pushing, and the camera by where they are in FF7's picture.

Jerry is catatonic all movie (docs/STORY.md ch. 13): one head, `dazed`, slumped, his head
lolling with every bump; the joke is Elaine running flat out while he sits there."""
import math

import disney
import gang


class Chair:
    """The wheelchair keyed like an actor (where its seat is, yaw, pitch, roll about the seat),
    with its wheels turning on their hubs by how far it has rolled (`spin`, degrees)."""

    def __init__(self, c, name="chair"):
        import props
        self.c, self.props = c, props
        self.frame = c.prop(props.chair, name=name)
        self.wheels = {s: c.prop(props.wheel, name=f"{name} wheel {s}") for s in ("L", "R")}
        self.keys = {}

    def matrix(self, seat, yaw=0.0, pitch=0.0, roll=0.0):
        from mathutils import Matrix
        r = Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(pitch), 4, "X") @ Matrix.Rotation(math.radians(roll), 4, "Y")
        return Matrix.Translation(seat) @ r @ Matrix.Translation([-v for v in self.props.SEAT])

    def key(self, f, seat, yaw=0.0, pitch=0.0, roll=0.0, spin=0.0, wheels_on=True, ease="linear"):
        from mathutils import Matrix
        m = self.matrix(seat, yaw, pitch, roll)
        loc, q, _ = m.decompose()
        self.frame.key(f, pos=tuple(loc), rot=tuple(math.degrees(a) for a in q.to_euler("XYZ")), ease=ease)
        for s, w in self.wheels.items():
            if wheels_on is True or (isinstance(wheels_on, dict) and wheels_on.get(s) is None):
                wm = m @ Matrix.Translation(self.props.WHEELS[s]) @ Matrix.Rotation(math.radians(-spin), 4, "X")
            else:
                wm = wheels_on[s]
            loc, q, _ = wm.decompose()
            w.key(f, pos=tuple(loc), rot=tuple(math.degrees(a) for a in q.to_euler("XYZ")), ease=ease)
        self.keys[f] = (tuple(seat), yaw, pitch, roll)

    def point(self, f, name):
        return self.frame.point(f, name)


def seat_jerry(c, chair, frames, head_roll=None):
    """Jerry in the chair on every one of `frames`: his hips on its seat, turned with it, slumped,
    his head lolling (`head_roll(f)`: degrees, or a gentle wobble)."""
    jerry = gang.cast(c, "jerry", head="dazed")
    jerry.pose(frames[0], "slump")
    hip0 = None
    for f in frames:
        seat, yaw, pitch, roll = chair.keys[f]
        jerry.place(f, pos=(0, 0, 0), yaw=0, pitch=0, roll=0, ease="linear")
        if hip0 is None:
            hip0 = jerry.where(f, "hips")
        jerry.pivot = (hip0[0], hip0[1], hip0[2])
        m = chair.matrix(seat, yaw, pitch, roll)
        from mathutils import Vector
        s = m @ Vector(chair.props.SEAT)
        jerry.place(f, pos=(s[0] - hip0[0], s[1] - hip0[1] + 0.02, s[2] - hip0[2] + 0.03), yaw=yaw, pitch=pitch, roll=roll, ease="linear")
        lol = head_roll(f) if head_roll else 9 * math.sin(f / 5.0)
        jerry.pose(f, "slump", head=[("x", 12), ("y", lol)], neck=[("x", 10), ("y", lol * 0.5)], ease="linear")
    disney.overlap(jerry, "limp", scale=0.8, exclude=("hand.L", "hand.R"))
    disney.ride_physics(jerry, lambda f: chair.keys[max(frames[0], min(frames[-1], int(round(f))))],
                        frames[0], frames[-1], amp=1.1, head=1.35, arms=0.0)
    # his hands stay in his lap
    for hand, s in (("hand.L", 1), ("hand.R", -1)):
        jerry.reach(hand, frames[0], lambda f, s=s: chair.point(f, "seat") + chair_up(chair, f, s * 0.07, -0.16, 0.14),
                    hint=(s * 0.6, 0.2, -0.6))
    return jerry


def chair_up(chair, f, x, y, z):
    """A vector in the chair's own space (x across, -y forward, z up) at frame f, in world units."""
    from mathutils import Vector
    seat, yaw, pitch, roll = chair.keys[f]
    m = chair.matrix(seat, yaw, pitch, roll)
    return m.to_3x3() @ Vector((x, y, z))


def pusher(c, chair, frames, gait):
    """Elaine behind the chair with her hands on its grips on every one of `frames`, legs going
    by `gait(f)` -> pose name (or a (name, changes) pair)."""
    elaine = gang.cast(c, "elaine", head="neutral")
    for f in frames:
        seat, yaw, pitch, roll = chair.keys[f]
        a = math.radians(yaw)
        back = (-math.sin(a), math.cos(a))                     # behind the chair
        hx = (chair.point(f, "handle.L") + chair.point(f, "handle.R")) / 2
        elaine.place(f, pos=(hx[0] + back[0] * 0.42, hx[1] + back[1] * 0.42, 0.0), yaw=yaw, ease="linear")
        g = gait(f)
        name, ch = (g, {}) if isinstance(g, str) else g
        elaine.pose(f, name, ease="linear", **ch)
    for hand, side in (("hand.L", "handle.L"), ("hand.R", "handle.R")):
        elaine.reach(hand, frames[0], chair.frame.at(side), hint=(0.6 if hand.endswith("L") else -0.6, 0.3, -0.7))
        elaine.aim(hand, frames[0], lambda f, side=side: chair.point(f, side) + chair_up(chair, f, 0, -.10, -.03))
    return elaine


# ---- shot 1 (f0-149): down the path and across the walkway ----------------------------------------

# where Jerry's head is in FF7's picture (Cloud's hair, tracked by colour f12-100; read off the
# frames before and after) and how big a metre is there, with the camera's compass round them:
# they come down the path toward us and to the left, turn, and run away up the walkway
PATH = [(0, 15, 12, 14, (168, 58)), (12, 15, 12, 17, (166, 64)), (24, 20, 12, 26, (146, 103)), (36, 30, 12, 40, (122, 133)),
        (48, 45, 12, 52, (92, 137)), (56, 60, 12, 54, (81, 126)), (64, 90, 12, 50, (78, 115)), (72, 120, 12, 40, (99, 116)),
        (80, 150, 12, 28, (124, 112)), (90, 170, 12, 20, (150, 105)), (100, 175, 12, 16, (166, 102)), (112, 180, 12, 15, (169, 99)),
        (124, 210, 12, 16, (172, 104)), (136, 240, 12, 17, (167, 109)), (149, 250, 12, 18, (163, 107))]
HEAVE = 54                      # the ground heaves: she braces
RUN = 62                        # and runs


def path_scene(c):
    chair = Chair(c)
    frames = list(range(0, 150))
    y, spin = 0.0, 0.0
    R = chair.props.HUB[2]
    for f in frames:
        speed = 0.09 if f < HEAVE else (0.02 if f < RUN else 0.2)
        y -= speed
        spin += math.degrees(speed / R)
        heave = 4 * math.sin((f - HEAVE) / 2.0) * math.exp(-(f - HEAVE) / 10.0) if f >= HEAVE else 0.0
        chair.key(f, (0, y, chair.props.SEAT[2]), yaw=0, pitch=heave, roll=heave * 0.6, spin=spin)
    jerry = seat_jerry(c, chair, frames, head_roll=lambda f: (9 if f < RUN else 16) * math.sin(f / (5.0 if f < RUN else 2.5)))

    def gait(f):
        if HEAVE <= f < RUN:
            return ("brace", {"spine": [("x", 24)], "chest": [("x", 12)], "head": [("x", -14), ("z", 12)]})
        return ("brace", {"spine": [("x", 16 if f < HEAVE else 28)],
                          "chest": [("x", 6 if f < HEAVE else 14)],
                          "head": [("x", -10 if f < HEAVE else -18)]})
    elaine = pusher(c, chair, frames, gait)
    # Smooth athletic 4-phase Disney wheelchair push (walks -> braces on heave -> leans into full sprint)
    disney.overlap(elaine, "snappy", scale=0.8, exclude=("hand.L", "hand.R", "legs"))
    disney.walk_layer(elaine, 0, HEAVE, speed=1.0 / 12.0, style="push", amp=0.95, arms=0.0, legs=1.0, torso=0.85, fade=2.5)
    disney.impulse(elaine, HEAVE, duration=10, forward=12.0, side=-8.0, squash=0.03, head_whip=1.1, arms=0.0)
    disney.walk_layer(elaine, RUN, 149, speed=1.0 / 6.5, style="push", amp=1.25, arms=0.0, legs=1.2, torso=1.0, fade=2.5)
    disney.alive(elaine, HEAVE, RUN, style="anxious", amp=1.0, arms=0.0, hips=0.25, fade=2.0, seed=1)
    gang.follow(c, PATH, point=lambda f: jerry.where(f, "head", 0.9))
    c.sun(az=200, el=50, strength=3.0, color=(1.0, 0.95, 0.85), angle=10)
    c.sun(az=20, el=30, strength=0.8, color=(0.8, 0.95, 0.85), angle=30)
    c.ambient(0.35, (0.75, 0.85, 0.8))
    c.floor(z=0.0)
    return chair, jerry, elaine


def world_at(c, frame, px, dist):
    """The world point `dist` metres in front of the camera that lands on picture point `px`."""
    from mathutils import Vector
    m, zoom = c.camera.matrix(frame)
    return tuple(m @ Vector(((px[0] - 160) / zoom * dist, (112 - px[1]) / zoom * dist, -dist)))


def light_day(c):
    c.sun(az=200, el=50, strength=3.0, color=(1.0, 0.95, 0.85), angle=10)
    c.sun(az=20, el=30, strength=0.8, color=(0.8, 0.95, 0.85), angle=30)
    c.ambient(0.35, (0.75, 0.85, 0.8))


# ---- shot 2 (f150-179): close on the two of them as the ground tilts --------------------------------

def close_scene(c):
    """Close: Jerry in the chair in front, slack, staring at nothing, his head lolling as the
    ground tilts; Elaine behind him gripping the handles, looking round at it in alarm, then at
    him. The camera tilts with the ground."""
    chair = Chair(c)
    frames = list(range(150, 180))
    for f in frames:
        t = (f - 150) / 29.0
        chair.key(f, (0, 0, chair.props.SEAT[2]), yaw=-35, pitch=-4 * t, roll=8 * t + 1.5 * math.sin(f), spin=0)
    jerry = seat_jerry(c, chair, frames, head_roll=lambda f: 6 + 14 * math.sin((f - 150) / 6.0))
    # Fix 1-frame head snap at f166 -> dramatic alarmed look back, gasp anticipation, whip turn to Jerry!
    def close_gait(f):
        if f < 162:
            u = (f - 150) / 12.0
            return ("brace", {"spine": [("x", 20 + 2 * u), ("z", 8)], "chest": [("z", 10)],
                              "neck": [("x", -6), ("z", 18 + 3 * u)],
                              "head": [("x", -10), ("z", 28 + 4 * u), ("y", -4)]})
        if f < 165:
            # Anticipation gasp before whipping round
            return ("brace", {"spine": [("x", 18), ("z", 10)], "chest": [("z", 12)],
                              "neck": [("x", -10), ("z", 22)], "head": [("x", -14), ("z", 34), ("y", -6)]})
        if f <= 170:
            u = (f - 165) / 5.0
            # Snappy overshoot curve into frantic look down at Jerry
            t = 1.0 + 2.4 * ((u - 1.0) ** 3) + 1.4 * ((u - 1.0) ** 2)
            return ("brace", {"spine": [("x", 22 + 4 * t), ("z", 10 - 18 * t)], "chest": [("z", 12 - 22 * t)],
                              "neck": [("x", -10 + 8 * t), ("z", 22 - 36 * t)],
                              "head": [("x", -14 + 12 * t), ("z", 34 - 56 * t), ("y", -6 + 12 * t)]})
        return ("brace", {"spine": [("x", 26), ("z", -8)], "chest": [("z", -10)],
                          "neck": [("x", -2), ("z", -14)], "head": [("x", -2), ("z", -22), ("y", 6)]})
    elaine = pusher(c, chair, frames, close_gait)
    disney.overlap(elaine, "snappy", scale=0.8, exclude=("hand.L", "hand.R", "legs"))
    disney.alive(elaine, 150, 179, style="anxious", amp=1.15, arms=0.0, hips=0.2, seed=2)
    head = jerry.where(150, "head", 0.6)
    for f in frames:
        t = (f - 150) / 29.0
        gang.frame_point(c, f, head, 30, 6, 1.35, (92 + 6 * t, 118 + 4 * t), zoom=300, roll=-10 * t, ease="linear")
    light_day(c)
    return chair, jerry, elaine


# ---- shot 3 (f180-224): the walkway goes; the chair tips and they are thrown -----------------------

# where the chair's seat is in FF7's picture and how big a metre is, as FF7's camera comes in on
# the tilting walkway and the chair tumbles at it
TIP = [(180, 20, 12, 22, (170, 105)), (188, 25, 12, 24, (165, 112)), (196, 30, 10, 36, (152, 130)),
       (202, 30, 8, 60, (130, 152)), (208, 30, 6, 100, (190, 162)), (214, 30, 4, 150, (240, 190)), (219, 30, 4, 190, (300, 220)), (224, 30, 4, 230, (380, 260))]
TIPS = 190                      # the chair tips forward
GONE3 = 224


def tip_scene(c):
    chair = Chair(c)
    frames = list(range(180, GONE3 + 1))
    spin = 0.0
    for f in frames:
        t = max(0, f - TIPS)
        pitch = -min(140, t * t * 0.9)                         # forward, over and over
        drop = -0.004 * t * t
        spin += 9 + t
        chair.key(f, (0, -0.02 * t * t * 0.3, chair.props.SEAT[2] + drop), yaw=0, pitch=pitch, roll=-t * 3, spin=spin)
    # Jerry: in the chair until it tips, then thrown out forward, still limp
    jerry = gang.cast(c, "jerry", head="dazed")
    seated = list(range(180, TIPS + 3))
    jerry.pose(180, "slump")
    hip = None
    for f in seated:
        seat, yaw, pitch, roll = chair.keys[f]
        jerry.place(f, pos=(0, 0, 0))
        if hip is None:
            hip = jerry.where(f, "hips")
        jerry.place(f, pos=(seat[0] - hip[0], seat[1] - hip[1], seat[2] - hip[2] + 0.03), yaw=0, pitch=pitch * 0.6, ease="linear")
    base = jerry.place_keys.at(TIPS + 2)[:3]
    for f in range(TIPS + 3, GONE3 + 1):
        t = f - TIPS
        jerry.place(f, pos=(base[0] + 0.02 * t, base[1] - 0.09 * t, base[2] + 0.12 * t - 0.03 * t * t), pitch=-8 * t, roll=4 * t, ease="linear")
    jerry.pose(TIPS + 4, "sink", ease="out")
    jerry.pose(GONE3, "thrown", ease="spline")
    disney.overlap(jerry, "limp", scale=0.85)
    disney.weightless_drift(jerry, TIPS + 2, GONE3, amp=1.1, seed=4, fade=2.0)
    # Elaine: holding on, then flung up and over beside it with panicked staggered flailing
    elaine = gang.cast(c, "elaine", head="neutral")
    elaine.pivot = (0.0, 0.0, 0.85)                      # thrown, she turns about her middle
    elaine.place(180, pos=(0.05, 0.62, 0), yaw=0)
    elaine.pose(180, "brace")
    elaine.pose(TIPS, "brace", head=[("x", -22), ("z", 12)], ease="antic_soft")
    for f in range(TIPS, GONE3 + 1):
        t = f - TIPS
        elaine.place(f, pos=(-0.25 - 0.03 * t, 0.62 - 0.07 * t, 0.15 * t - 0.025 * t * t), pitch=-6 * t, roll=-3 * t, ease="linear")
    elaine.pose(TIPS + 5, "thrown", ease="overshoot")
    elaine.pose(GONE3, "thrown", head=[("x", 20)], ease="spline")
    disney.overlap(elaine, "limp", scale=0.8, exclude=("hand.L", "hand.R"))
    disney.flail(elaine, TIPS + 2, GONE3, intensity=0.85, seed=3, fade=2.5)
    for hand, side in (("hand.L", "handle.L"), ("hand.R", "handle.R")):
        elaine.reach(hand, 180, chair.frame.at(side), hint=(0.6 if hand.endswith("L") else -0.6, 0.3, -0.7))
        elaine.reach(hand, TIPS + 1, chair.frame.at(side), hint=(0.6 if hand.endswith("L") else -0.6, 0.3, -0.7), weight=1.0)
        elaine.reach(hand, TIPS + 4, chair.frame.at(side), hint=(0.6 if hand.endswith("L") else -0.6, 0.3, -0.7), weight=0.0)
    gang.follow(c, TIP, point=lambda f: tuple(chair.point(f, "seat")))
    # from f200 she flies through where FF7's Tifa is, at the chair's distance
    for f in range(200, GONE3 + 1):
        px = gang.at_keys([(r[0], r[1]) for r in TIFA3], f, smooth=False)
        size = gang.at_keys([(r[0], r[3]) for r in TIP], f, smooth=False)
        p = world_at(c, f, px, 300.0 / size * 0.95)
        t = f - 200
        elaine.place(f, pos=(p[0], p[1], p[2] - 0.85), yaw=40, pitch=-30 - 9 * t, roll=-20 - 4 * t, ease="linear")
    jerry.pivot = (0.0, 0.0, 0.85)
    for f in range(196, GONE3 + 1):
        px = gang.at_keys([(r[0], r[1]) for r in JERRY3], f, smooth=False)
        size = gang.at_keys([(r[0], r[3]) for r in TIP], f, smooth=False)
        p = world_at(c, f, px, 300.0 / size * 0.9)
        t = f - 196
        jerry.place(f, pos=(p[0], p[1], p[2] - 0.85), yaw=-20, pitch=-40 - 8 * t, roll=10 + 3 * t, ease="linear")
    light_day(c)
    return chair, jerry, elaine


JERRY3 = [(196, (152, 128)), (202, (142, 150)), (206, (150, 192)), (210, (152, 236)), (219, (156, 330))]
TIFA3 = [(200, (100, 128)), (204, (88, 128)), (208, (74, 124)), (212, (64, 136)), (216, (46, 160)), (219, (20, 190)), (222, (-20, 215)), (224, (-60, 240))]


# ---- shot 4 (f225-300): down into the Lifestream ------------------------------------------------------

# (frame, picture point, distance below the camera), read off FF7's figures' size
# Projected centres and camera distances. The chair breaks away below Jerry
# after entering from the bottom-right. The falling planks are in the native plate.
SINK_E = [(225,(97,-155),2.3),(229,(98,-70),2.55),(232,(90,-11),3.0),
          (235,(94,21),3.7),(238,(110,45),4.2),(241,(119,59),5.0),
          (245,(127,73),6.1),(250,(131,76),7.7),(255,(138,84),10.4),
          (262,(146,92),14.6),(270,(149,101),20.8),(278,(145,101),32),
          (287,(146,101),53),(300,(147,101),120)]
SINK_J = [(225,(366,280),2.9),(226,(343,254),3.1),(229,(278,198),3.8),
          (232,(267,179),4.4),(235,(249,174),4.9),(241,(224,163),6.1),
          (247,(207,157),8.4),(254,(198,133),10.8),(262,(186,116),15.4),
          (270,(174,123),24),(278,(160,120),36),(287,(149,118),58),(300,(146,118),115)]
SINK_C = [(225,(398,306),3.3),(229,(303,239),3.9),(235,(261,207),5.0),
          (241,(226,195),6.2),(247,(207,177),8.5),(254,(197,153),11),
          (262,(186,140),15.6),(270,(174,134),24),(278,(160,130),36),
          (287,(151,123),58),(300,(146,120),115)]


def sink_scene(c):
    """From straight above: Elaine and Jerry drop into the green Lifestream among the planks, the
    empty chair turning over beside him, and sink away out of sight, the glow closing over them."""
    c.camera.key(225, pos=(0, 0, 0), target=(0, 0.0001, -10), zoom=300)
    jerry = gang.cast(c, "jerry", head="dazed")
    elaine = gang.cast(c, "elaine", head="neutral")
    chair = Chair(c)
    for a in (jerry, elaine):
        a.pivot = (0.0, 0.0, 0.9)
    for f in range(225, 301):
        def at(rows):
            px = gang.at_keys([(r[0], r[1]) for r in rows], f, smooth=False)
            d = math.exp(gang.at_keys([(r[0], math.log(r[2])) for r in rows], f, smooth=False))
            return world_at(c, 225, px, d)
        pe, pj, pc = at(SINK_E), at(SINK_J), at(SINK_C)
        t = f - 225
        elaine.place(f, pos=(pe[0], pe[1], pe[2] - 0.9), yaw=28 + 5.2 * t, pitch=-80 + 6 * math.sin(t / 7), ease="linear")
        jerry.place(f, pos=(pj[0], pj[1], pj[2] - 0.9), yaw=42 - 5.1 * t, pitch=-90 + 8 * math.sin(t / 9), ease="linear")
        chair.key(f, pc, yaw=40 + 3 * t, pitch=60 + 4 * t, roll=20, spin=2 * t)
    elaine.pose(225, "thrown")
    elaine.pose(242, "sink", ease="in_out3")
    elaine.pose(300, "sink", head=[("x", 16)], ease="spline")
    disney.overlap(elaine, "limp", scale=0.9)
    disney.weightless_drift(elaine, 225, 300, amp=1.05, seed=5, fade=3.0)
    jerry.pose(225, "thrown")
    jerry.pose(242, "sink", ease="in_out3")
    jerry.pose(300, "sink", ease="spline")
    disney.overlap(jerry, "limp", scale=0.95)
    disney.weightless_drift(jerry, 225, 300, amp=1.15, seed=6, fade=3.0)
    c.sun(az=0, el=80, strength=2.0, color=(0.85, 1.0, 0.9), angle=30)
    c.ambient(0.5, (0.55, 1.0, 0.75))
    for f, o in ((246, 1.0), (262, 0.8), (276, 0.5), (290, 0.22), (300, 0.0)):
        c.opacity(f, o, ease="linear")
    return chair, jerry, elaine

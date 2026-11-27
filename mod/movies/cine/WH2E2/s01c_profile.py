"""Shot 1, the profile (f276-358): Susan seen from her left in the mist, kneeling with the
invitation between her palms, face lifted to the light; she bows her head, and FF7's camera
rises over her shoulder and her hair as the picture dissolves into the seal."""
from mathutils import Vector

import disney
from common import fade_below, frame_point, glow, invitation, pray, stream_light, susan

CUT = {
    "shot": 1, "frames": [276, 361],
    "note": "Susan in profile: face lifted, then bowed",
    "plate": {"fn": "mist:profile", "over": "mist:veil"},
    "bloom": 0.3,
}

# her eye in FF7's picture, the camera's distance and where it stands
# (frame, x, y, distance, azimuth, elevation)
EYE = [
    (276, 262, 112, 1.0, 84, 6),
    (288, 240, 112, 1.0, 84, 6),
    (296, 215, 114, 1.0, 85, 6),
    (304, 185, 116, 1.0, 86, 7),
    (312, 155, 115, 1.0, 88, 8),
    (320, 101, 111, 1.0, 92, 10),
    (328, 52, 126, 1.0, 100, 14),
    (336, 10, 129, 1.0, 110, 20),
    (346, -54, 124, 1.0, 122, 28),
    (362, -119, 111, 1.0, 136, 36),
]


def build(c):
    s = susan(c)
    s.place(276, pos=(0, 0, 0), yaw=0)
    s.pose(276, "pray_up")
    s.pose(306, "pray_up", chest=[("x", -2)], head=[("x", -17)], ease="in_out3")
    s.pose(312, "pray_up", chest=[("x", -1)], head=[("x", -14)], ease="antic_soft")
    s.pose(330, "pray", chest=[("x", 3)], neck=[("x", 6)], head=[("x", 20)], ease="in_out3")
    s.pose(362, "pray", chest=[("x", 4)], head=[("x", 24)], ease="smooth")
    disney.overlap(s, "solemn", scale=0.9, exclude=("hand.L", "hand.R"))
    disney.alive(s, 276, 361, style="susan", amp=0.85, sway=0.65, arms=0.0, hips=0.12, seed=2)
    fade_below(s, 0.40, 0.72)
    env = invitation(c)
    pray(c, s, 276, env)
    lamp = glow(c, env, strength=.46)
    for f in range(276, 362):
        lamp.key(f, pos=tuple(env.point(f, "centre") + Vector((0.05, -0.06, 0.02))))
    eye = lambda f: s.where(f, "head", local=s.face(0.035, -0.02, 0.035))      # her left eye
    for f, x, y, d, az, el in EYE:
        frame_point(c, f, eye(f), az, el, d, (x, y), zoom=300)
    stream_light(c, key=0.8, fill=0.85)
    c.exposure(276, 0.88)
    c.opacity(276, 0.0)
    c.opacity(292, 0.69, ease="out")
    c.opacity(327, 0.69)
    c.opacity(342, 0.46)
    c.opacity(355, 0.0, ease="in")
    c.opacity(362, 0.0)

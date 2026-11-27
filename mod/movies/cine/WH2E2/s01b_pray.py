"""Shot 1, the prayer (f124-272): Susan in the Lifestream behind the white shell, kneeling, the
sealed invitation pressed upright between her palms at her chin, head bowed, eyes closed. The
light that rises out of her comes from the invitation and runs down into the shell (FF7's
beam). FF7's camera drifts down and in; she fades into the mist as it does."""
from mathutils import Vector

import disney
from common import fade_below, frame_point, glow, invitation, pray, stream_light, susan

CUT = {
    "shot": 1, "frames": [124, 272],
    "note": "Susan prays with the sealed invitation between her palms",
    "plate": {"fn": "mist:prayer", "front": "mist:shell", "over": "mist:veil"},
    "bloom": 0.3,          # one grade for the shot (T354: was 0.5, s01c 0.3, s01d 0)
    "fade_out": 5,
}

# where her face is in FF7's picture (between the eyes), how far the camera stands, and from where
# (frame, x, y, distance, azimuth, elevation)
FACE = [
    (124, 250, -40, 1.45, 34, 4),
    (132, 238, -22, 1.45, 34, 4),
    (140, 212, 12, 1.45, 34, 4),
    (150, 200, 40, 1.45, 34, 4),
    (160, 188, 62, 1.45, 34, 4),
    (170, 180, 72, 1.45, 34, 4),
    (200, 170, 77, 1.45, 34, 4),
    (224, 172, 95, 1.35, 34, 4),
    (244, 165, 80, 0.98, 30, 2),
    (266, 158, 90, 0.88, 28, 0),
]


def build(c):
    s = susan(c)
    s.place(124, pos=(0, 0, 0), yaw=0)
    s.pose(124, "pray")
    s.pose(200, "pray", chest=[("x", 2)], head=[("x", 17), ("y", -2)], ease="in_out3")
    s.pose(244, "pray", chest=[("x", 0), ("z", 3)], neck=[("z", 3)], head=[("x", 12), ("z", 8)], ease="in_out3")
    s.pose(266, "pray", chest=[("x", -1), ("z", 4)], head=[("x", 10), ("z", 10)], ease="smooth")
    disney.overlap(s, "solemn", scale=0.9, exclude=("hand.L", "hand.R"))
    disney.alive(s, 124, 272, style="susan", amp=0.85, sway=0.65, arms=0.0, hips=0.12, seed=1)
    fade_below(s, 0.40, 0.72)
    env = invitation(c)
    pray(c, s, 124, env, height=0.02)
    lamp = glow(c, env, strength=.65)
    eyes = lambda f: s.where(f, "head", local=s.face(0, 0, 0.035))
    for f in range(124, 273):
        lamp.key(f, pos=tuple(env.point(f, "centre") + Vector((0, -0.07, 0.02))))
    for f, x, y, d, az, el in FACE:
        frame_point(c, f, eyes(f), az, el, d, (x, y), zoom=300)
    stream_light(c, key=0.8, fill=0.85)
    c.exposure(124, 0.88)
    c.opacity(124, 0.67)
    c.opacity(248, 0.67)
    c.opacity(268, 0.0, ease="in")       # gone with FF7's figure (mist.PRAYER_CLEAR): no smudge left behind
    c.opacity(272, 0.0)

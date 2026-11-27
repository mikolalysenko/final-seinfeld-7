"""Shot 1, wide (f96-251): Newman small in the middle of the fire, facing us, head down, the
mailbag full at his right hip, the letter opener in his left hand, point down behind him; flames
to the knee. He turns away to his left, head first (f140-158), the mailbag swinging past us in
profile, and walks into the fire, slow and even, dragging the letter opener toward us along the
ground (f158-237). The fire takes him (f238-251). It fades in over the close cut through FF7's
dissolve (f96-109); FF7's fire alone and its fade (f252-301) are FF7's."""
import math

import disney
import layout as L
from common import drag_opener, fire_light, flicker, newman, walk, wear_mailbag

CUT = {
    "shot": 1, "frames": [96, 251],
    "note": "Newman stands in the fire, turns and walks into it dragging the letter opener; the fire takes him",
    # FF7's frame with its figure's column (and its sword's corner) from the clean fire after the
    # figure has gone; that same clean fire laid back over his legs (fire.py)
    "plate": {"fn": "fire:wide", "over": "fire:flames"},
    "fade_in": 14,
}

FIRST, LAST = 96, 251


def build(c):
    man, face = newman(c)
    frames = range(FIRST, LAST + 1)
    t0, t1 = L.TURN

    # where he stands and which way he faces: still, then round to his left, then away from us
    for f in frames:
        if f <= t0:
            yaw = 0.0
        elif f < t1:
            u = (f - t0) / float(t1 - t0)
            yaw = 180.0 * u * u * (3 - 2 * u)
        else:
            yaw = 180.0
        man.place(f, pos=L.position(f), yaw=yaw, ease="linear")

    # standing, menacing breath, then sequential head -> shoulder -> hip turn with weight transfer
    man.pose(FIRST, "bowed")
    man.pose(118, "bowed", chest=[("x", 5)], head=[("x", 19), ("z", -2)], ease="spline")
    man.pose(t0 - 4, "bowed", _shift=(-0.012, 0.0, -0.008), chest=[("x", 4), ("z", -4)],
             head=[("x", 17), ("z", -4)], ease="antic_soft")                     # weight gathers onto right foot
    man.pose(t0 + 5, "bowed", _shift=(0.014, 0.0, -0.012), spine=[("z", 6)], chest=[("x", 3), ("z", 12)],
             neck=[("x", 6), ("z", 16)], head=[("x", 9), ("z", 34)], ease="out") # head & eyes lead the turn
    man.pose(t0 + 11, "walk", _shift=(0.018, 0.0, -0.006), hips=[("z", 10)], spine=[("z", 8)],
             chest=[("x", 2), ("z", 10)], neck=[("x", 3), ("z", 8)], head=[("x", 4), ("z", 14)], ease="spline")
    walk(man, t1, LAST, pose="walk")
    disney.overlap(man, "heavy", scale=0.85, exclude=("hand.L", "fingers.L"))
    disney.alive(man, FIRST, t1, style="newman", amp=0.9, arms=0.35, hips=0.4, fade=4.0, seed=2)

    # the mailbag: centrifugal swing trails the turn by ~2 frames, then swings with stride inertia
    def sway(f):
        if f < t0 + 1:
            return 1.2 * math.sin(f * 0.1)
        if f < t1 + 10:
            u = (f - (t0 + 1)) / float(t1 + 9 - t0)
            return 22.0 * math.sin(math.pi * u) * math.exp(-0.4 * u)
        return 7.5 * math.sin((f - t1 - 2.0) * 2 * math.pi / (2 * L.STEP))
    wear_mailbag(c, man, frames, sway=sway)

    drag_opener(c, man, FIRST)
    face.finish(frames)

    # a level camera, still: FF7's wide view
    c.camera.key(FIRST, pos=(0, 0, L.CAM_H), target=(0, 10, L.CAM_H), zoom=L.ZOOM)
    c.track("head", lambda f: man.where(f, "head", 0.5))
    c.track("feet", lambda f: L.position(f))

    key = fire_light(c)
    flicker(key, FIRST, LAST, 1.1)

    # the fire takes him: he thins into the flames
    c.opacity(L.VANISH[0], 1.0)
    c.opacity(LAST, 0.0, ease="in")

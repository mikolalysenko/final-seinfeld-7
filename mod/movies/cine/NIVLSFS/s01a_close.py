"""Shot 1, close (f0-109): Newman's face in the fire, head bowed over the last page of the
delivery record burning in his glove. He lets it go (f44) and it falls out of the picture, still
burning; then he lifts his face to us, slowly, with nothing in it (f60-92), the fire in his
glasses. Under FF7's dissolve (f96-109) the wide cut fades in over this one.

Where this movie plays in the game (NIVL_B2, as the map starts) the PS1 shows f1 and then skips
to about f32 to catch the picture up with the sound, FF7's movie as much as ours: so the page
burns until f50, and the burning is still on screen in the game for a second before he drops it."""
import math

import disney
import props
from common import close_light, flicker, frame_point, lens_fires, newman

CUT = {
    "shot": 1, "frames": [0, 109],
    "note": "Newman's face in the fire: the delivery record burns in his glove, he lets it go and lifts his face",
    # FF7's close frames with its figure darkened into the night behind him; its flames kept
    "plate": {"fn": "fire:close"},
}

DROP = 50                    # he lets the page go
LIFT = (60, 92)              # and lifts his face


def front(f):
    """How far the fire has eaten into the page (0-1 of its diagonal) at frame f."""
    if f <= DROP:
        return 0.13 + (0.47 - 0.13) * f / DROP
    return min(0.47 + (f - DROP) * 0.016, 0.95)


def build(c):
    from mathutils import Vector

    man, face = newman(c)
    man.place(0, pos=(0, 0, 0), yaw=0)
    bowed = dict(chest=[("x", 4)], neck=[("x", 8), ("z", -9)], head=[("x", 18), ("z", -24), ("y", -4)])
    held = {"upper_arm.R": [("y", -36), ("x", -34)], "forearm.R": [("x", -82)], "fingers.R": [("y", -58)]}
    released = {"upper_arm.R": [("y", -38), ("x", -30)], "forearm.R": [("x", -76)], "fingers.R": [("y", -14)]}
    man.pose(0, "stand", **bowed, **held)
    man.pose(DROP - 6, "stand", **{**bowed, "chest": [("x", 3)], "head": [("x", 17), ("z", -25), ("y", -4)]},
             **held, ease="smooth")
    man.pose(DROP - 2, "stand", **{**bowed, "chest": [("x", 5)], "head": [("x", 19), ("z", -25), ("y", -5)]},
             **held, ease="antic_soft")                                         # deliberate pre-release poise
    man.pose(DROP + 3, "stand", **{**bowed, "head": [("x", 24), ("z", -20), ("y", -4)]},
             **released, ease="out")                                            # fingers open cleanly at release
    man.pose(LIFT[0] - 2, "stand", **{**bowed, "chest": [("x", 6)], "head": [("x", 28), ("z", -16), ("y", -2)]},
             ease="smooth")                                                     # eyes follow falling burning page
    man.pose(LIFT[0] + 2, "stand", **{**bowed, "chest": [("x", 5)], "head": [("x", 25), ("z", -15), ("y", -2)]},
             ease="antic_soft")
    man.pose(LIFT[1], "stand", chest=[("x", 1)], neck=[("x", 2), ("z", -4)], head=[("x", 2), ("z", -8), ("y", 0)],
             ease="in_out3")                                                    # slow, chilling lift
    man.pose(109, "stand", chest=[("x", 2)], neck=[("x", 2), ("z", -4)], head=[("x", 2.5), ("z", -8), ("y", 0)],
             ease="smooth")
    disney.overlap(man, "heavy", scale=0.85, exclude=("upper_arm.R", "forearm.R", "hand.R", "fingers.R"))
    disney.alive(man, 0, 109, style="newman", amp=0.95, arms=0.0, hips=0.18, seed=1)

    # the page: held out at his right, tilted up toward him and toward us; his fingers pinch the upper-left corner
    eye0 = man.where(0, "head", local=man.face(0, 0, 0.035))
    page = c.prop(props.record, front=front)
    at = (eye0[0] - 0.25, eye0[1] - 0.13, eye0[2] - 0.13)
    page.key(0, pos=at, rot=(-12, 0, -26))
    page.key(DROP, pos=(at[0] + 0.004, at[1], at[2] + 0.005), rot=(-14, 2, -25))
    for k, f in enumerate(range(DROP + 2, DROP + 17, 2)):
        t = (f - DROP) / 16.0
        page.key(f, pos=(at[0] - 0.05 * t, at[1] - 0.04 * t, at[2] - 0.75 * t * t - 0.05 * t),
                 rot=(-14 + 50 * t, 10 * math.sin(t * 5), -25 + 30 * t), ease="linear")

    # Aim the wrist cleanly behind/below the left edge of the page so gloved fingers pinch the paper corner
    # without clipping. After DROP, hold stationary as fingers release, then smoothly lower the arm out of frame
    # instead of chasing the falling page!
    wrist_off = (-0.056, 0.018, -0.016)
    aim_off = (0.022, -0.004, 0.006)
    rel_wrist = Vector(page.point(DROP, "held")) + Vector(wrist_off)
    rel_aim = Vector(page.point(DROP, "held")) + Vector(aim_off)
    hint_r = (-0.85, 0.55, -0.65)

    man.reach("hand.R", 0, page.at("held", wrist_off, man), hint=hint_r)
    man.reach("hand.R", DROP, page.at("held", wrist_off, man), hint=hint_r)
    man.reach("hand.R", DROP + 3, tuple(rel_wrist + Vector((-0.012, 0.010, -0.018))), hint=hint_r, ease="smooth")
    man.reach("hand.R", DROP + 13, tuple(rel_wrist + Vector((-0.048, 0.045, -0.36))), hint=hint_r, ease="smooth")
    man.reach("hand.R", DROP + 20, tuple(rel_wrist + Vector((-0.048, 0.045, -0.36))), hint=hint_r, weight=0.0, ease="smooth")

    man.aim("hand.R", 0, page.at("held", aim_off, man))
    man.aim("hand.R", DROP, page.at("held", aim_off, man))
    man.aim("hand.R", DROP + 3, tuple(rel_aim + Vector((-0.01, 0.0, -0.02))), ease="smooth")
    man.aim("hand.R", DROP + 13, tuple(rel_aim + Vector((-0.04, 0.04, -0.38))), ease="smooth")
    man.aim("hand.R", DROP + 20, None, weight=0.0, ease="smooth")

    # the camera: a little to his right and above him; his eyes right of the middle, as FF7's are
    def eyes(f):
        return man.where(f, "head", local=man.face(0, 0, 0.035))
    frame_point(c, 0, eyes(0), -16, 11, 0.56, (200, 118), zoom=330)
    frame_point(c, 109, eyes(0), -14, 11, 0.52, (194, 116), zoom=330, ease="linear")

    # the fire on the page's burning edge, and its light on his face
    flames = [c.prop(props.flame, name=f"page flame {i}", seed=3.0 * i, speed=0.13 + 0.03 * i) for i in range(2)]
    lamp = c.lamp((0, 0, 0), energy=0.0, color=(1.0, 0.55, 0.18), radius=0.04)
    cam = lambda f: c.camera.matrix(f)[0].to_translation()
    for f in range(0, 110):
        fr = front(f)
        for i, (fl, spread, k) in enumerate(zip(flames, (-0.45, 0.5), (1.0, 0.75))):
            pos = page.point(f, props.front_point(fr, spread))
            size = (0.026 + 0.06 * fr) * k * (1 + 0.08 * math.sin(f * 1.7 + i))
            props_facing(fl, f, pos, cam(f), size)
        mid = page.point(f, props.front_point(fr, 0.0))
        lamp.key(f, pos=(mid[0] + 0.05, mid[1] + 0.02, mid[2] + 0.12), energy=(0.9 + 1.1 * fr) * (1 + 0.2 * math.sin(f * 2.1)) if f < DROP + 20 else 0.0,
                 ease="linear")
    lens_fires(c, man, range(0, 110))
    face.finish(range(0, 110))
    key = close_light(c)
    flicker(key, 0, 109, 2.4)


def props_facing(prop, frame, pos, camera, size):
    """A flame card at `pos` turned to the camera, upright, `size` across."""
    p = tuple(pos)
    away = (2 * p[0] - camera[0], 2 * p[1] - camera[1], p[2])
    prop.key(frame, pos=p, aim=away, ease="linear")
    prop.size(frame, (size, size, size), ease="linear")

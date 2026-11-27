"""NIVLSFS's wide view in numbers, for the cuts (Blender) and the plate functions (numpy) alike.

FF7's wide view (f110 on) does not move. Its figure stands on the centreline with
the top of its head on row 22 and its legs in the flames, turns away at f140-158 and walks
straight up the picture, shrinking toward a horizon a little above the middle. A level camera
0.72 m up looking along +y gives that: at `NEAR` metres a 1.60 m man's head is on row 22 and
his feet on row 185, and at 4.9 m (f210) his head is on row 58, where FF7's is.

The stage: the camera stands at (0, 0, CAM_H); he is at `position(frame)`, on the line of
sight that keeps him on the centreline; the ground is z = 0.
"""
import gang

ZOOM = 300.0
CAM_H = 0.72
SIDE = 1.0 / ZOOM             # head and planted feet stay on native column 161
NEAR = 2.94                   # how far off he stands (f96-158)
HEIGHT = gang.HEIGHT["newman"]       # Newman's canonical height

DISSOLVE = (96, 109)          # FF7 dissolves from the close view to the wide one
TURN = (140, 158)             # he turns away
WALK = (158, 251)             # and walks into the fire
STEP, STRIDE = 11, 0.415      # frames and metres a step: slow and even
VANISH = (236, 251)           # the fire takes him
CLEAN = (252, 270)            # FF7's fire alone, before its fade to black


def walked(f):
    """Metres he has walked by frame f (eased over the first step)."""
    t = max(0.0, min(f, WALK[1]) - WALK[0])
    v = STRIDE / STEP
    return v * t * t / (2.0 * STEP) if t < STEP else v * (t - STEP / 2.0)


def depth(f):
    return NEAR + walked(f)


def position(f):
    """Where his feet are at frame f (world)."""
    d = depth(f)
    return (SIDE * d, d, 0.0)


def rows(f):
    """(row of the top of his head, row of his feet) in the 224-row picture at frame f."""
    d = depth(f)
    return 112.0 - (HEIGHT - CAM_H) * ZOOM / d, 112.0 + CAM_H * ZOOM / d

"""What the movies starring the gang share (ONTRAIN, SOUTHMK, HIWIND0, DUMCRUSH, BIKEGET: Jerry,
George, Elaine and whoever rides with them). A module directly in mod/movies/cine/ is importable
from every movie's cuts, poses and plate functions (`import gang`), and a cut goes stale when it
changes; OPENINGE keeps its own copies of the camera helpers in its common.py.

    cast(c, "jerry")                   the rigged cast member as its canonical definition has it
    HEIGHT                             the cast's heights (from mod/movies/cast/<name>.cine.json "movie")
    POSES                              base poses: `POSES = {**gang.POSES, ...}` in a movie's poses.py
    frame_point / frame_head / orbit   the camera by where a point lands in FF7's picture
    follow(c, actor, rows)             ... keyed from rows of measurements, one camera key a row
    mic_stand, sling(stand, jerry)     Jerry's microphone stand, and it across his back
    sparks(c, frame, at, ...)          a burst of sparks
    at_keys, mix, carried              small helpers for keyed values
    wipe(img, box), box_at(rows, f)    plate functions: a box of FF7's frame filled from its sides

A face that acts (a jaw, a line of dialog, a smile on the one head) is acting.py, shared by
every movie: add a cast member's numbers to acting.FACES.

Units are the stage's (tools/cine/stage.py): metres, z up, a character faces -y at yaw 0 with
its left at +x; frames are movie frames; picture points are pixels of the 320x224 movie.
"""
import json
import math
import os


def _canon_heights():
    """name -> metres, from each cast member's canonical definition for the movies
    (mod/movies/cast/<name>.cine.json, "movie": {"height": ...}; docs/FMV.md "Consistency and rework")."""
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cast")
    out = {}
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if n.endswith(".cine.json") and not n.startswith("."):
            with open(os.path.join(d, n)) as fh:
                m = json.load(fh).get("movie") or {}
            if "height" in m:
                out[n[:-len(".cine.json")]] = float(m["height"])
    return out


HEIGHT = _canon_heights()


def cast(c, name, head=None, height=None, why=None):
    """The cast member `name` on stage `c` as its canonical definition has it (height, look): every
    movie goes through here or `c.actor`. Another height needs `why` (a cut's record keeps it)."""
    return c.actor(name, height=height, head=head, why=why)


# ---- poses every movie starts from ---------------------------------------------------------------
#
# Turns are degrees about the character's own axes, parents first (stage.py): for a limb that
# hangs down, ("x", -20) swings it forward and ("x", 20) back; ("z", -80) on an upper arm brings
# it from the T-pose round to the front, ("y", 76) lets it hang, ("y", -70) lifts it overhead.
# A family name (upper_arm) is mirrored for the right side; a side named by itself is not, so on
# upper_arm.R the signs of y and z turns are the other way round (("y", 70) lifts it).

ARMS_DOWN = {"upper_arm": [("y", 76), ("x", 6)], "forearm": [("x", -10)], "fingers": [("y", 12)]}

POSES = {
    "t": {},
    # standing, arms hanging
    "stand": {**ARMS_DOWN},
    # standing, hands on hips, elbows out: a man looking something over
    "hips": {"upper_arm": [("y", 48), ("x", 14)], "forearm": [("y", 62), ("z", -58)], "fingers": [("y", 30)]},
    # walking (feet placed by reach)
    "walk": {"_base": "stand", "_shift": (0, 0, -0.012), "spine": [("x", 3)], "chest": [("x", 2)], "head": [("x", -3)],
             "fingers": [("y", 38)]},
    # upright on one knee, the left foot forward and flat, the right knee down
    "knee": {"_shift": (0, 0.02, -0.19), "thigh.L": [("x", -82)], "shin.L": [("x", 88)], "thigh.R": [("x", 6)],
             "shin.R": [("x", 92)], "foot.R": [("x", 50)], **ARMS_DOWN},
    # flat on the back, arms by the sides (place the actor with pitch=-90: feet stay, head goes back)
    "supine": {"upper_arm": [("y", 70)], "forearm": [("x", -6)], "head": [("x", 6)]},
}


# ---- keyed values ------------------------------------------------------------------------------

def at_keys(keys, f, smooth=True):
    """The value of [(frame, value), ...] at frame f: numbers or tuples, eased between rows
    (`smooth=False`: straight lines)."""
    keys = sorted(keys)
    if f <= keys[0][0]:
        return keys[0][1]
    for (fa, va), (fb, vb) in zip(keys, keys[1:]):
        if f <= fb:
            t = (f - fa) / (fb - fa)
            if smooth:
                t = t * t * (3 - 2 * t)
            if isinstance(va, (int, float)):
                return va + (vb - va) * t
            return tuple(a + (b - a) * t for a, b in zip(va, vb))
    return keys[-1][1]


def mix(a, b, t):
    """Between points a and b, eased."""
    t = max(0.0, min(1.0, t))
    t = t * t * (3 - 2 * t)
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def carried(prop, frames, where, rot=(0, 0, 0)):
    """Key `prop` on every frame at the world point `where(frame)` with the turn `rot(frame)` (or
    a fixed one): a thing in a hand that stays the right way up whatever the hand does."""
    for f in frames:
        prop.key(f, pos=tuple(where(f)), rot=rot(f) if callable(rot) else rot, ease="linear")


# ---- the camera, by where things land in FF7's picture -------------------------------------------

def orbit(c, frame, az, el, dist, at, zoom=None, roll=0.0, ease=None):
    """The camera on a sphere about `at`: `az` is where it stands by the figure's compass (0 = in
    front of a figure at yaw 0, 90 = at its left, 180 = behind it), `el` degrees above `at`."""
    a, e = math.radians(az), math.radians(el)
    pos = (at[0] + dist * math.sin(a) * math.cos(e), at[1] - dist * math.cos(a) * math.cos(e), at[2] + dist * math.sin(e))
    c.camera.key(frame, pos=pos, target=at, zoom=zoom, roll=roll, ease=ease)


def frame_point(c, frame, point, az, el, dist, px, zoom=300, roll=0.0, ease=None):
    """The camera `dist` metres from the world `point`, on its compass (`orbit`), turned so the
    point lands on picture point `px`: how a cut is matched to FF7's framing of its own figure.
    Apparent size is zoom / dist pixels a metre."""
    point = tuple(point)
    at = list(point)
    a, e = math.radians(az), math.radians(el)
    pos = (point[0] + dist * math.sin(a) * math.cos(e), point[1] - dist * math.cos(a) * math.cos(e), point[2] + dist * math.sin(e))
    for _ in range(5):                                      # the turn changes the projection a little: settle
        c.camera.key(frame, pos=pos, target=at, zoom=zoom, roll=roll, ease=ease)
        m, _z = c.camera.matrix(frame)
        right, up = m.col[0].xyz, m.col[1].xyz
        x, y, _d = c.camera.project(frame, point)
        dx, dy = (px[0] - x) / zoom * dist, (px[1] - y) / zoom * dist
        at = [t - right[i] * dx + up[i] * dy for i, t in enumerate(at)]
    c.camera.key(frame, pos=pos, target=at, zoom=zoom, roll=roll, ease=ease)


def frame_head(c, actor, frame, az, el, dist, px, zoom=300, ease=None):
    """`frame_point` on the middle of the actor's head."""
    frame_point(c, frame, actor.where(frame, "head", 0.45), az, el, dist, px, zoom, ease=ease)


def follow(c, rows, point=(0.0, 0.0, 0.0), zoom=300, every=1):
    """Key the camera on every `every`-th frame from `rows` of measurements off FF7's frames,
    [(frame, az, el, px per metre, (x, y)), ...], eased between rows: the world `point` (a
    function of the frame, or fixed: where the figure's feet are) lands on (x, y) at that size.
    One staging, FF7's moving camera: measure a few frames, block over {"ff7": True}, adjust."""
    first, last = rows[0][0], rows[-1][0]
    for f in range(first, last + 1, every):
        az = at_keys([(r[0], r[1]) for r in rows], f, smooth=False)
        el = at_keys([(r[0], r[2]) for r in rows], f, smooth=False)
        size = at_keys([(r[0], r[3]) for r in rows], f, smooth=False)
        px = at_keys([(r[0], tuple(r[4])) for r in rows], f, smooth=False)
        p = point(f) if callable(point) else point
        frame_point(c, f, p, az, el, zoom / size, px, zoom=zoom, ease="linear")


# ---- Jerry's microphone stand --------------------------------------------------------------------

def mic_stand(stage, length=1.64, fat=1.0, glow=0.0):
    """Jerry's weapon, where Cloud has the Buster Sword: an oversized chrome microphone stand. +y
    runs up the pole from the middle of its heavy round base (y = 0) to the top of the
    microphone (y = length): a weighted disc, a pole in two telescoped parts with a clutch
    collar, a clip, and a fat ribbed stage microphone with a dark band. `fat` thickens the pole
    and the microphone (far shots: a 3 cm pole is under a pixel when Jerry is 25 pixels tall);
    `glow` lets the chrome give a little light of its own in a dark shot. Points: base, low
    (a hand's hold low on the pole), grip (the clutch), neck (under the microphone), mic (its top)."""
    import bmesh
    bm = bmesh.new()
    chrome = stage.principled("stand chrome", (0.82, 0.84, 0.88), roughness=0.32, metallic=0.55,
                              emission=(0.8, 0.82, 0.86) if glow else None, strength=glow)
    dark = stage.principled("stand dark", (0.06, 0.06, 0.07), roughness=0.6)
    grille = stage.principled("stand grille", (0.62, 0.64, 0.68), roughness=0.45, metallic=0.4,
                              emission=(0.6, 0.62, 0.66) if glow else None, strength=glow)
    r = 0.017 * fat
    head = 0.2                                                     # the microphone's own length
    neck = length - head
    stage.lathe(bm, [(0.0, -0.012), (0.17, -0.012), (0.175, 0.0), (0.16, 0.022), (0.06, 0.04), (r * 1.6, 0.06)], segments=20, mat=0)   # base
    stage.lathe(bm, [(r * 1.25, 0.06), (r * 1.25, neck * 0.55)], segments=10, mat=0)                         # lower tube
    stage.lathe(bm, [(r * 2.0, neck * 0.55), (r * 2.2, neck * 0.55 + 0.03), (r * 2.0, neck * 0.55 + 0.07)], segments=10, mat=1)   # clutch
    stage.lathe(bm, [(r, neck * 0.55 + 0.07), (r, neck - 0.02)], segments=10, mat=0)                         # upper tube
    stage.lathe(bm, [(r * 2.0, neck - 0.02), (r * 2.2, neck + 0.01), (r * 1.4, neck + 0.03)], segments=10, mat=1)   # clip
    m = 0.05 * (0.6 + 0.4 * fat)                                   # the microphone: a fat ribbed capsule
    prof = [(m * 0.45, neck + 0.03), (m * 0.8, neck + 0.05)]
    for i in range(5):                                             # ribs
        y = neck + 0.06 + i * 0.022
        prof += [(m * 1.0, y), (m * 0.88, y + 0.011)]
    prof += [(m * 0.96, neck + 0.175), (m * 0.7, neck + 0.192), (0.0, length)]
    stage.lathe(bm, prof, segments=14, mat=2)
    stage.lathe(bm, [(m * 1.03, neck + 0.045), (m * 1.03, neck + 0.062)], segments=14, mat=1)               # the dark band under the grille
    o = stage.mesh_object("microphone stand", bm, [chrome, dark, grille], smooth=False)
    return o, {"base": (0, 0, 0), "low": (0, length * 0.3, 0), "grip": (0, neck * 0.55 + 0.035, 0), "neck": (0, neck, 0),
               "mic": (0, length, 0)}


# where the stand lies across Jerry's back, in his chest's carried space (x left, -y forward, z
# up, metres from the chest bone's head): the base out behind his left hip, the microphone
# standing up over his right shoulder, clear of his hair (Cloud's hilt is over his right)
SLUNG = {"base": (0.25, 0.2, -0.62), "mic": (-0.21, 0.19, 0.95)}


def sling(stand, actor, frame=-10 ** 6, side="R", base=None, mic=None, ease=None):
    """The stand across `actor`'s back from `frame` on, carried by the chest (it turns with the
    body, so a jump or a fall takes it along). `side`: the shoulder the microphone stands over;
    "L" where a camera on his left would lose it behind his head (it is hidden from any camera
    that has his head between it and the microphone). `base` / `mic` move its ends (chest
    space) for a knock or a swing: key it again at a later frame and it blends there."""
    s = 1.0 if side == "R" else -1.0
    b, m = base or SLUNG["base"], mic or SLUNG["mic"]
    if base is None:
        b = (b[0] * s, b[1], b[2])
    if mic is None:
        m = (m[0] * s, m[1], m[2])
    stand.key(frame, pos=b, aim=m, on=(actor, "chest"), ease=ease)
    return stand


# ---- sparks ---------------------------------------------------------------------------------------

def sparks(c, frame, at, n=14, seed=1, velocity=((-1.0, 1.0), (-0.6, 0.6), (-0.4, 1.2)), life=9, size=0.014,
           color=(1.0, 0.62, 0.18), strength=9.0, gravity=4.0, name="spark"):
    """A burst of `n` sparks from the world point `at` at `frame`: each flies off at a speed
    drawn from `velocity` (metres a second: a range for x, for y and for z; shift a range to
    throw them one way, as the wind of a moving train does), falls under `gravity`, and is
    gone within `life` frames. Give the cut some "bloom"."""
    import random
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        p = c.prop("orb", name=f"{name}{seed}-{i}", radius=size * rnd.uniform(0.6, 1.4), color=color, strength=strength * rnd.uniform(0.6, 1.3))
        v = tuple(rnd.uniform(*r) for r in velocity)
        start, end = frame + rnd.randint(0, 1), frame + rnd.randint(max(3, life - 4), life)
        for f in range(start, end + 1):
            t = (f - start + 0.5) / 15.0
            p.key(f, pos=(at[0] + v[0] * t, at[1] + v[1] * t, at[2] + v[2] * t - 0.5 * gravity * t * t), ease="linear")
        p.visible(-10 ** 6, False)
        p.visible(start, True)
        p.visible(end, False)
        out.append(p)
    return out


# ---- plate functions (numpy only: these run in fs7, not in Blender) -------------------------------

def wipe(img, box, margin=3, soft=2):
    """FF7's frame `img` (float, 224x320x3) with `box` (x0, y0, x1, y1) filled row by row from
    the pixels just outside its left and right edges, blended across: what is behind a figure
    when the background is a blur going sideways (a wall or tunnel lamps past a train), dark, or
    plain. Where the box touches the picture's edge the other side fills it. `soft` blurs the
    fill down its rows so one bright pixel at an edge does not draw a line. Returns a new
    array; use it from a cut's `{"fn": "module:function"}` plate."""
    import numpy as np
    out = np.array(img, np.float32)
    h, w = out.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return out
    left = out[y0:y1 + 1, max(0, x0 - margin):x0].mean(1) if x0 > 0 else None
    right = out[y0:y1 + 1, x1 + 1:x1 + 1 + margin].mean(1) if x1 < w - 1 else None
    if left is None and right is None:
        return out
    left = right if left is None else left
    right = left if right is None else right
    if soft:
        k = np.ones(2 * soft + 1, np.float32) / (2 * soft + 1)
        pad = lambda a: np.pad(a, ((soft, soft), (0, 0)), mode="edge")
        left = np.stack([np.convolve(pad(left)[:, ch], k, "valid") for ch in range(3)], 1)
        right = np.stack([np.convolve(pad(right)[:, ch], k, "valid") for ch in range(3)], 1)
    t = ((np.arange(x0, x1 + 1) - x0 + 1) / (x1 - x0 + 2)).astype(np.float32)[None, :, None]
    out[y0:y1 + 1, x0:x1 + 1] = left[:, None, :] * (1 - t) + right[:, None, :] * t
    return out


def box_at(rows, f):
    """A box keyed over frames, [[frame, x0, y0, x1, y1], ...], at frame f (straight lines
    between rows, the first and last rows held outside them)."""
    return at_keys([(r[0], tuple(r[1:5])) for r in rows], f, smooth=False)

"""What BIKEGET's cuts share: the run cycle, floor paths and picture coordinates read off
FF7's frames, a still camera's world, and the showroom's light.

Cast (docs/STORY.md ch. 5): Jerry on the mobility scooter (Cloud), Elaine (Tifa), Susan
(Aerith), George (Barret), and Kramer driving the Vandelay golf cart. One head each."""
import math

import gang

HEADS = {"jerry": "neutral", "elaine": "neutral", "susan": "pained", "george": "neutral"}


def cast(c, name):
    return gang.cast(c, name, head=HEADS[name])


# ---- a still camera over a flat floor -----------------------------------------------------------
#
# FF7's still shots are matched by a level camera at the origin looking along +y at `eye` metres up,
# with the picture's middle row on the horizon: a floor point seen at picture row y is
# zoom * eye / (y - 112) metres ahead. Shot 1's floor (Tifa's feet at row 197 and 113 px tall at
# f12, Aerith's at 166 and 72 px at f52) gives eye = 1.24 m and the horizon on the middle row.

class Still:
    def __init__(self, c, eye=1.24, zoom=300, horizon=112.0, first=0, last=0, tilt=0.0):
        self.c, self.eye, self.zoom, self.horizon = c, eye, zoom, horizon
        t = math.radians(tilt)
        c.camera.key(first, pos=(0, 0, eye), target=(0, 10 * math.cos(t), eye - 10 * math.sin(t)), zoom=zoom, ease="hold")

    def floor(self, px, py):
        """The floor point (x, y, 0) seen at picture point (px, py)."""
        d = self.zoom * self.eye / max(py - self.horizon, 1.0)
        return ((px - 160.0) / self.zoom * d, d, 0.0)

    def at(self, px, py, d):
        """The world point `d` metres ahead of the (level) camera seen at picture point (px, py)."""
        return ((px - 160.0) / self.zoom * d, d, self.eye - (py - self.horizon) / self.zoom * d)

    def path(self, rows):
        """Rows [(frame, (px, py)), ...] of where feet touch the floor in FF7's picture -> the same
        rows in floor points."""
        return [(f, self.floor(*p)) for f, p in rows]


def along(rows, f):
    """Where on a floor path [(frame, (x, y, z)), ...] at frame f (straight lines between rows,
    carried on at the end speeds outside them), and the yaw of the way it is going."""
    rows = sorted(rows)
    if f <= rows[0][0]:
        (fa, a), (fb, b) = rows[0], rows[1]
    elif f >= rows[-1][0]:
        (fa, a), (fb, b) = rows[-2], rows[-1]
    else:
        for (fa, a), (fb, b) in zip(rows, rows[1:]):
            if fa <= f <= fb:
                break
    t = (f - fa) / (fb - fa)
    p = tuple(a[k] + (b[k] - a[k]) * t for k in range(3))
    yaw = math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1])))
    return p, yaw


def smooth_yaw(rows, f, span=4):
    """The direction of travel at f, averaged over `span` frames either side (no snap at a row)."""
    a, _ = along(rows, f - span)
    b, _ = along(rows, f + span)
    return math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1])))


# ---- running ------------------------------------------------------------------------------------

def run(actor, rows, frames, gait="run", period=8, phase=0.0, bob=0.045, yaw_add=0.0, changes=None):
    """`actor` runs along the floor path `rows` over `frames`: placed on the path every frame (the
    hips bob at each float), posed through the gait's four keys (`gait`_l, _fl, _r, _fr: contact,
    float, contact, float) every quarter `period`. `changes(f)`: bone turns added at f."""
    first, last = frames[0], frames[-1]
    for f in frames:
        p, _ = along(rows, f)
        yaw = smooth_yaw(rows, f) + yaw_add
        q = ((f - first) / period + phase) % 1.0
        up = bob * abs(math.sin(2 * math.pi * q))        # highest in the floats (q = .25, .75)
        actor.place(f, pos=(p[0], p[1], up), yaw=yaw, ease="linear")
    names = [f"{gait}_l", f"{gait}_fl", f"{gait}_r", f"{gait}_fr"]
    k = 0
    while True:
        f = first + (k - phase * 4) * period / 4.0
        if f > last + period / 4.0:
            break
        if f >= first - period / 4.0:
            fi = int(round(f))
            ch = changes(fi) if changes else {}
            actor.pose(fi, names[k % 4], ease="spline" if k else None, **ch)
        k += 1


# ---- shot 3 ---------------------------------------------------------------------------------------

# FF7's Tifa in shot 3, read off gridded frames: (frame, her middle, the top of her head, her feet)
# in the picture. She comes off the stage toward the lens (f139-169), turns and walks away to the
# right (f169-187) and is behind the truck by f193.
TIFA = [(139, 250, 47, 162), (145, 221, 48, 158), (151, 191, 66, 212), (157, 156, 56, 206), (163, 139, 40, 202),
        (169, 131, 44, 210), (175, 144, 51, 203), (181, 192, 64, 189), (187, 272, 85, 182), (190, 300, 90, 180)]


# ---- shot 5: the truck on its podium -----------------------------------------------------------------
#
# FF7's camera is still until the bike passes it. The truck's near side is TRUCK_D metres from the lens
# (FF7's Tifa at its door is 93 px tall, a 1.6 m figure); its body below the windows (picture rows
# 112-215, from its nose to the end of its bed, and the floor under it) is a holdout, so whoever climbs in behind it keeps only
# a head in the window. From f334 it pulls away left: REAR is its tail's picture column by frame
# (its colour, measured), and the holdout and everyone aboard slide with it.

TRUCK_D = 5.3
REAR = [(326, 277), (334, 277), (336, 269), (338, 249), (340, 229), (342, 209), (344, 189), (346, 165), (348, 151),
        (350, 147), (352, 145), (354, 133), (356, 115), (358, 91), (359, 80)]


def truck_shift(f, d=TRUCK_D, zoom=300):
    """How far (metres along x) the truck has gone left by frame f, at distance d."""
    return (gang.at_keys(REAR, f, smooth=False) - 277) / zoom * d


def truck_side(c, cam):
    import props
    corners = [cam.at(px, py, TRUCK_D) for px, py in ((-40, 112), (330, 112), (330, 215), (-40, 215))]
    return c.prop(props.holdout, corners=corners)


def place_rows(actor, cam, rows, frames, yaw, shift=None):
    """`actor` on rows [(frame, px, feet py, distance), ...] (straight lines between them), turned
    to yaw(f), slid by shift(f) metres along x."""
    for f in frames:
        px, py, d = gang.at_keys([(r[0], tuple(r[1:4])) for r in rows], f, smooth=False)
        p = cam.at(px, py, d)
        dx = shift(f) if shift else 0.0
        actor.place(f, pos=(p[0] + dx, p[1], p[2]), yaw=yaw(f) if callable(yaw) else yaw, ease="linear")


# ---- Jerry on FF7's bike -----------------------------------------------------------------------------
#
# FF7's bike stays FF7's pixels: Jerry is rendered sitting where Cloud sits, framed by where Cloud's
# head is in FF7's picture (gang.follow on Jerry's head), Cloud's hair smudged out round him, and
# the parts of the bike in front of the rider laid back over Jerry where a shot shows them.

def rider(c, side="L", fat=1.0, head=None):
    """Jerry astride, the microphone stand across his back over the shoulder `side` (the one the
    camera can see), at the origin facing -y."""
    jerry = cast(c, "jerry")
    stand = c.prop(gang.mic_stand, fat=fat)
    gang.sling(stand, jerry, side=side)
    return jerry, stand


def bike_pose(jerry, frames, look=None, lean=None):
    """The bike pose on every key frame in `frames`, with the head turned by look(f) = (z, x)
    degrees (to the lens, round, down) and the body leaned by lean(f) = (x, y) degrees."""
    for f in frames:
        ch = {}
        if look:
            z, x = look(f)
            ch["head"] = [("x", -12 + x), ("z", z * 0.7)]
            ch["neck"] = [("x", -16), ("z", z * 0.3)]
        if lean:
            x, y = lean(f)
            ch["spine"] = [("x", 22 + x), ("y", y)]
        jerry.pose(f, "bike", ease="linear", **ch)


def head_rows(rows, az=0.0, el=0.0, scale=1.0):
    """Camera rows for gang.follow from Cloud's head measured in FF7's frames: [(frame, x, y, px a
    metre), ...] with Jerry's head put on (x, y)."""
    return [(r[0], az(r[0]) if callable(az) else az, el(r[0]) if callable(el) else el, r[3] * scale, (r[1], r[2])) for r in rows]


def corridor_light(c):
    """The dark corridor: headlights from in front and low, a cool fill."""
    c.sun(az=30, el=12, strength=2.6, color=(0.95, 0.97, 1.0), angle=10)
    c.sun(az=200, el=40, strength=0.8, color=(0.7, 0.75, 1.0), angle=30)
    c.ambient(0.25, (0.6, 0.65, 0.85))


# ---- light ---------------------------------------------------------------------------------------

def showroom(c, key=(60, 40, 2.2), fill=0.35):
    """The showroom: a cool key from the display lights at the right, a dim blue-violet fill, and
    the floor's shadows."""
    c.sun(az=key[0], el=key[1], strength=key[2], color=(0.92, 0.95, 1.0), angle=12)
    c.sun(az=key[0] + 160, el=25, strength=0.7, color=(0.75, 0.7, 1.0), angle=30)
    c.ambient(fill, (0.62, 0.66, 0.85))
    c.floor(z=0.0, strength=0.45)


# ---- shot 2: up the display bike -------------------------------------------------------------------
#
# FF7's Cloud's eyes, f118-138 (his hair by colour: its lowest rows hang level with his eyes; read off
# enlarged frames), carried on above the picture before his hair comes into it: (frame, x, y).
EYES2 = [(104, 96, -52), (110, 100, -34), (114, 104, -24), (118, 108, -13), (122, 110, -3), (124, 110, 8),
         (126, 110, 14), (128, 110, 23), (130, 112, 29), (132, 114, 39), (134, 116, 47), (136, 118, 54), (138, 120, 60)]


# ---- shot 4: down the stairs and the skid --------------------------------------------------------------
#
# FF7's Cloud's head, (frame, x, y of its middle, px a metre: Jerry's seat where Cloud's is): his hair by colour
# in a window that follows it to f232 (the camera jolts as the bike lands at f223), then read off
# enlarged frames (the tail light and the brass pipes behind him pass the hair's colour test).
HEAD4 = [(215, 282, 21, 26), (216, 277, 21, 26), (217, 272, 20, 27), (218, 267, 21, 28), (219, 270, 27, 30),
         (220, 275, 36, 32), (221, 276, 43, 34), (222, 273, 48, 36), (223, 267, 62, 40), (224, 262, 38, 42),
         (225, 255, 23, 44), (226, 246, 9, 48), (227, 247, 14, 52), (228, 239, 24, 55), (229, 220, 29, 58),
         (230, 207, 22, 61), (231, 195, 21, 64), (233, 165, 17, 70), (235, 122, 9, 80), (237, 132, 14, 82),
         (239, 139, 12, 80), (241, 121, 14, 76), (243, 86, 15, 70), (245, 57, 29, 62), (247, 42, 44, 56),
         (249, 36, 53, 50), (251, 35, 57, 46), (253, 35, 63, 42), (255, 35, 64, 40)]


# ---- Jerry on the bike under a still camera ------------------------------------------------------------
#
# Where FF7's camera holds still and the party shares it (shot 5), the camera cannot follow Jerry
# (gang.follow): he is placed instead, every frame, so that the middle of his head lands on Cloud's in
# FF7's picture at the size asked, turned so the camera stands at `az` by his compass.

def still_rider(jerry, cam, rows, frames, az):
    """Place `jerry` (posed already, no place keys yet) on every frame in `frames` from rows
    [(frame, x, y, px a metre), ...] (straight lines between them) and az(f) (degrees: 0 = the
    camera in front of him, -90 = at his right)."""
    local = {f: jerry.where(f, "head", 0.45) for f in frames}      # no place keys: his own space
    for f in frames:
        x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in rows], f, smooth=False)
        d = cam.zoom / s
        X, Y, Z = cam.at(x, y, d)
        yaw = math.degrees(math.atan2(-X, Y)) - (az(f) if callable(az) else az)
        a = math.radians(yaw)
        lx, ly, lz = local[f]
        jerry.place(f, pos=(X - (lx * math.cos(a) - ly * math.sin(a)), Y - (lx * math.sin(a) + ly * math.cos(a)), Z - lz),
                    yaw=yaw, ease="linear")


# ---- shot 5: Jerry rolls in on the bike in front of the truck --------------------------------------------
#
# FF7's Cloud's head, (frame, x, y of its middle, px a metre for Jerry's): his hair by colour (f288-317) and
# read off enlarged frames as the bike swings round past the lens (f324-329); off the picture in between.
HEAD5 = [(284, -120, 78, 120), (286, -40, 82, 120), (288, 10, 86, 120), (289, 34, 90, 120), (290, 68, 95, 120), (291, 95, 98, 120),
         (292, 108, 100, 120), (294, 112, 100, 120), (296, 112, 95, 120), (298, 106, 91, 120), (300, 107, 90, 120),
         (304, 111, 89, 120), (308, 112, 87, 122), (309, 122, 85, 124), (310, 133, 90, 126), (311, 153, 89, 128),
         (312, 175, 88, 130), (313, 197, 83, 135), (314, 224, 80, 140), (315, 250, 74, 148), (316, 274, 70, 155),
         (317, 298, 64, 160), (318, 318, 60, 165), (320, 360, 50, 180), (323, 380, 40, 220), (324, 330, 35, 240),
         (325, 296, 42, 260), (326, 232, 42, 320), (327, 150, 40, 340), (328, 5, 15, 360), (329, -160, 20, 380),
         (333, -400, 20, 380)]
AZ5 = [(284, -85), (308, -85), (312, -60), (316, -40), (320, -10), (323, 40), (325, 80), (326, 95), (333, 100)]


# ---- shot 6: past the lettering, the bike comes at the lens -------------------------------------------
#
# FF7's Cloud's head, (frame, x, y of its middle, px a metre): his hair by colour (static lamps left out) to
# f390, read off enlarged frames after (the colour test takes his face and arms in too); he comes out
# from behind the truck's glass at f382 and goes out under the picture after f400.
HEAD6 = [(382, 204, 104, 22), (384, 215, 105, 24), (386, 227, 107, 26), (388, 236, 109, 30), (390, 244, 113, 36),
         (392, 252, 121, 44), (395, 252, 133, 58), (397, 247, 139, 80), (399, 235, 156, 110), (400, 230, 170, 125)]


# shot 6's truck coming out of the smashed glass case at the left and past the lens (f380-392), read off
# enlarged frames (FF7's camera holds still): Aerith's head behind the windscreen's left pane (Susan's goes there)
# and Tifa's behind its right (Elaine's), (frame, x, y, height in px: 10 at f380, 19 at f387, then the windscreen
# goes out at the left, Aerith last at f388); the two panes, (frame, [(x, y) x 4]); Barret's head and shoulders behind the cab past the
# spare wheel (George's), (frame, x, y, px), f385-389; Red XIII in the bed's corner going past the lens at the
# bottom left, his tail's flame up (Lil Jerry), (frame, x, y of his middle, height in px), f390-392.
S6 = [(380, 85, 95, 10), (381, 85, 111, 11), (382, 77, 115, 11), (383, 66, 107, 12), (384, 57, 102, 15), (385, 46, 101, 17),
      (386, 36, 100, 18), (387, 16, 105, 19), (388, 6, 125, 20)]
E6 = [(380, 106, 97, 10), (381, 106, 112, 11), (382, 102, 115, 11), (383, 91, 106, 12), (384, 85, 103, 15), (385, 75, 101, 17),
      (386, 65, 100, 18), (387, 50, 103, 19)]
PANE6L = [(380, [(73, 89), (97, 89), (97, 104), (73, 104)]), (381, [(64, 98), (96, 98), (96, 121), (64, 121)]),
          (382, [(59, 96), (88, 96), (88, 124), (59, 124)]), (383, [(47, 98), (77, 98), (77, 116), (47, 116)]),
          (384, [(37, 92), (70, 92), (70, 111), (37, 111)]), (385, [(22, 88), (59, 88), (59, 110), (22, 110)]),
          (386, [(7, 86), (49, 86), (49, 109), (7, 109)]), (387, [(-4, 90), (32, 90), (32, 114), (-4, 114)]),
          (388, [(-4, 100), (19, 100), (19, 136), (-4, 136)])]
PANE6R = [(380, [(100, 89), (119, 89), (119, 104), (100, 104)]), (381, [(99, 98), (118, 98), (118, 121), (99, 121)]),
          (382, [(91, 96), (115, 96), (115, 124), (91, 124)]), (383, [(80, 98), (114, 98), (114, 116), (80, 116)]),
          (384, [(73, 92), (103, 92), (103, 111), (73, 111)]), (385, [(62, 88), (93, 88), (93, 110), (62, 110)]),
          (386, [(52, 86), (83, 86), (83, 109), (52, 109)]), (387, [(35, 90), (66, 90), (66, 114), (35, 114)])]
G6 = [(385, 100, 110, 13), (386, 95, 108, 14), (387, 92, 110, 15), (388, 82, 116, 16), (389, 67, 133, 18)]
R6 = [(390, 48, 152, 34), (391, 30, 176, 40), (392, 18, 190, 50)]


# ---- shot 7: down the flight of stairs -----------------------------------------------------------------
#
# FF7's camera holds still at the stairs; the bike goes away down them at the right, the truck over the
# lens after it. Cloud's head, (frame, x, y of its middle, px a metre), read off enlarged frames (his hair
# is dim in the stairwell and Red XIII's mane passes the colour test): 13 px across at f401, 6 at f417; he goes
# into the dark at f423-424 (and is a dim spot of a few pixels to f427: FF7's).
HEAD7 = [(401, 43, 111, 45), (402, 60, 112, 44), (403, 85, 104, 40), (404, 100, 108, 38), (405, 110, 108, 35),
         (406, 127, 107, 32), (407, 144, 104, 30), (408, 162, 95, 29), (409, 176, 94, 28), (410, 192, 87, 27),
         (411, 204, 86, 26), (412, 217, 80, 25), (413, 224, 78, 25), (414, 234, 72, 24), (417, 260, 64, 22),
         (420, 277, 57, 20), (422, 285, 57, 18), (424, 290, 60, 17)]

# The truck after the bike in shot 7, its passengers read off enlarged, gamma-lifted frames (FF7's camera
# holds still from f401 to f430): Barret's head (George's goes there), (frame, x, y of its middle, its height
# in px); Red XIII (Lil Jerry perches on the bed's side at his column), (frame, x, y of his middle, his height
# in px); the top edge of the bed's near side, (frame, [(x, y), ...]); the round lamp on the cab's roof just
# behind Barret's head, a box (frame, x0, y0, x1, y1) kept out of the fill. Barret is 22 px a head at f409
# (seen from the side, leaning to the cab against the stairwell's wall), 12 at f413, 9 from f420 (standing
# facing the lens, his arms out on the sides); Red XIII 55 px at f410, 20 at f424.
G7 = [(408, 14, 14, 30), (409, 69, 44, 22), (410, 92, 65, 16), (411, 106, 88, 13), (412, 125, 89, 12), (413, 141, 89, 12), (414, 152, 89, 11),
      (415, 161, 88, 11), (416, 167, 85, 11), (417, 174, 81, 10), (418, 181, 78, 10), (419, 184, 75, 10), (420, 187, 73, 9),
      (422, 197, 72, 9), (424, 205, 73, 9), (426, 211, 75, 8), (428, 214, 74, 8), (430, 217, 74, 8)]
R7 = [(410, 15, 85, 55), (411, 45, 100, 40), (412, 75, 108, 35), (413, 100, 115, 30), (414, 110, 115, 29), (415, 120, 114, 28),
      (416, 139, 112, 28), (417, 147, 106, 26), (418, 151, 98, 24), (419, 162, 102, 24), (420, 172, 90, 22), (421, 173, 95, 21),
      (422, 181, 89, 21), (424, 188, 90, 20), (426, 197, 85, 19), (428, 203, 82, 18), (430, 208, 80, 18)]
RIM7 = [(408, [(-4, 80), (40, 87), (80, 95), (125, 106)]), (409, [(-4, 80), (40, 84), (80, 90), (125, 100)]), (410, [(-4, 112), (60, 114), (110, 115), (150, 117)]),
        (411, [(-4, 118), (60, 119), (120, 120), (165, 121)]), (412, [(20, 126), (80, 124), (130, 120), (175, 114)]),
        (413, [(60, 128), (110, 122), (140, 116), (180, 108)]), (416, [(100, 130), (140, 118), (160, 112), (200, 100)]),
        (420, [(140, 111), (170, 102), (195, 93), (220, 86)]), (424, [(160, 108), (185, 99), (205, 91), (230, 85)]),
        (430, [(180, 101), (205, 92), (222, 86), (240, 82)])]
DOME7 = [(408, 28, -4, 72, 30), (409, 78, 26, 110, 52), (410, 95, 50, 121, 70), (411, 112, 74, 131, 84), (412, 127, 74, 143, 83), (413, 137, 68, 151, 82),
         (416, 159, 62, 173, 76), (420, 184, 54, 200, 66), (424, 198, 55, 213, 68), (430, 210, 56, 224, 68)]


def rim_y(rows, f, x):
    """The row of a keyed polyline (RIM7: [(frame, [(x, y), ...]), ...]) at picture column x and frame f."""
    rows = sorted(rows, key=lambda r: r[0])
    pts = rows[0][1] if f <= rows[0][0] else rows[-1][1]
    for (fa, pa), (fb, pb) in zip(rows, rows[1:]):
        if fa <= f <= fb:
            t = (f - fa) / (fb - fa)
            pts = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in zip(pa, pb)]
            break
    if x <= pts[0][0]:
        (xa, ya), (xb, yb) = pts[0], pts[1]
    elif x >= pts[-1][0]:
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
    else:
        (xa, ya), (xb, yb) = next((a, b) for a, b in zip(pts, pts[1:]) if a[0] <= x <= b[0])
    return ya + (yb - ya) * (x - xa) / max(xb - xa, 1e-6)


# ---- people placed by picture point under a camera that follows Jerry ---------------------------------
#
# Where a cut's camera is keyed to frame Jerry (gang.follow), FF7's other figures in the same picture are
# placed in that camera's view every frame: at a picture point and a distance, turned so the camera stands
# at `az` by their compass. Call after the camera is keyed. Off the picture they are put far away below.

HIDE = (5000.0, 5000.0, -500.0)


def seen(c, f, x, y, d):
    """The world point `d` metres in front of the camera keyed at frame f, at picture point (x, y)."""
    from mathutils import Vector
    m, zoom = c.camera.matrix(f)
    return tuple(m @ Vector(((x - 160.0) / zoom * d, -(y - 112.0) / zoom * d, -d)))


def facing(c, f, p, az):
    """The yaw that turns a figure at world point p so the camera at frame f stands at `az` by its compass
    (0 = in front of it, +90 = at its left)."""
    m, _ = c.camera.matrix(f)
    return math.degrees(math.atan2(-(p[0] - m.translation[0]), p[1] - m.translation[1])) - az


def put_seen(actor, c, f, x, y, d, az, bone="head", along=0.45):
    """Place `actor` (posed at f already) so the point `along` its `bone` is at picture point (x, y), `d`
    metres from the camera, the camera at `az` by its compass."""
    p = seen(c, f, x, y, d)
    yaw = facing(c, f, p, az)
    actor.place(f, pos=(0, 0, 0), yaw=yaw, ease="linear")
    h = actor.where(f, bone, along)
    actor.place(f, pos=(p[0] - h[0], p[1] - h[1], p[2] - h[2]), yaw=yaw, ease="linear")


# ---- shot 9: the truck beside the bike in the corridor -------------------------------------------------
#
# Read off enlarged, gamma-lifted frames: Aerith's head behind the wheel in the windscreen's left pane (Susan's
# goes there) and Tifa's in its right pane (Elaine's), (frame, x, y of its middle, its height in px); the two
# panes, (frame, [(x, y) x 4]); Barret's bare arm hanging over the cab's front wing from behind it (George's
# goes there), a box (frame, x0, y0, x1, y1), and his shoulder at the cab's corner and his hand on the wing,
# the cab's outline (its roof, its pillar at the windscreen's left and its front wing), (frame, [(x, y) x 6]);
# (frame, sx, sy, hx, hy); a dark red shape beside it (Red XIII's mane?) goes in the box too. The truck comes
# up from behind the bike's glare at the left (f491) and holds beside it from f500; Tifa's head is 11 px at f491,
# 18 from f504; Aerith's is behind the bike's glare and the pillar to f493.
S9 = [(491, 185, 96, 10), (492, 193, 96, 10), (493, 201, 96, 11), (494, 209, 95, 11), (495, 217, 94, 12), (496, 226, 93, 12), (497, 234, 94, 13), (498, 241, 95, 14), (500, 252, 97, 15),
      (504, 254, 99, 16), (508, 254, 100, 17), (516, 255, 100, 17)]
E9 = [(491, 203, 95, 11), (492, 213, 95, 11), (493, 221, 95, 12), (494, 229, 94, 12), (495, 237, 94, 12), (496, 247, 93, 13),
      (497, 257, 93, 14), (498, 263, 93, 15), (500, 275, 95, 16), (504, 279, 99, 17), (508, 279, 101, 18), (516, 279, 101, 18)]
PANE9L = [(491, [(176, 83), (192, 83), (192, 103), (176, 103)]), (494, [(198, 83), (218, 83), (218, 103), (198, 103)]),
          (496, [(216, 83), (236, 83), (236, 103), (216, 103)]), (497, [(228, 82), (245, 82), (245, 103), (228, 103)]),
          (500, [(240, 82), (260, 82), (260, 108), (240, 108)]), (504, [(243, 86), (265, 86), (265, 110), (243, 110)]),
          (508, [(243, 89), (265, 89), (265, 113), (243, 113)])]
PANE9R = [(491, [(194, 83), (220, 83), (226, 103), (194, 103)]), (494, [(220, 83), (246, 83), (252, 103), (220, 103)]),
          (496, [(238, 83), (266, 83), (272, 103), (238, 103)]), (497, [(247, 82), (272, 82), (279, 103), (247, 103)]),
          (500, [(264, 82), (296, 82), (303, 108), (264, 108)]), (504, [(269, 86), (303, 86), (311, 110), (269, 110)]),
          (508, [(269, 89), (303, 89), (312, 113), (269, 113)])]
ARM9 = [(496, 201, 88, 224, 114), (498, 203, 86, 237, 121), (500, 203, 86, 244, 123), (503, 203, 86, 246, 125), (506, 203, 88, 248, 126)]
CAB9 = [(491, [(190, 82), (320, 82), (320, 224), (185, 224), (185, 105), (190, 100)]),
        (494, [(204, 83), (320, 83), (320, 224), (200, 224), (200, 104), (204, 100)]),
        (496, [(214, 83), (320, 83), (320, 224), (203, 224), (203, 106), (214, 102)]),
        (498, [(229, 81), (320, 81), (320, 224), (204, 224), (204, 108), (229, 105)]),
        (500, [(238, 80), (320, 80), (320, 224), (204, 224), (204, 110), (238, 108)]),
        (508, [(241, 80), (320, 80), (320, 224), (204, 224), (204, 111), (241, 109)])]
ARMPTS9 = [(496, 220, 92, 208, 108), (498, 230, 90, 212, 114), (500, 237, 92, 214, 117), (503, 238, 93, 214, 118), (506, 239, 95, 215, 119)]


def truck9(c, frames):
    """Shot 9's truck (the camera keyed already): Susan at the wheel and Elaine beside her in the windscreen,
    staring ahead, George leaning out from behind the cab's corner, his arm draped over its front wing, looking
    across at the bike; off the picture outside their rows."""
    from mathutils import Vector
    susan, elaine, george = cast(c, "susan"), cast(c, "elaine"), cast(c, "george")
    for f in frames:
        susan.pose(f, "sit", ease="linear", head=[("x", -4), ("z", -6)], neck=[("x", 2)])
        elaine.pose(f, "sit", ease="linear", head=[("x", -2), ("z", 12)], upper_arm=[("y", 70), ("x", -10)])
        george.pose(f, "ride", ease="linear", spine=[("x", 30), ("y", -10)], neck=[("x", -14), ("z", -8)], head=[("x", -10), ("z", -12)])
        for actor, rows, az, hm in ((susan, S9, 12, 0.40), (elaine, E9, -6, 0.42)):    # Aerith's and Tifa's heads and hair, metres
            if rows[0][0] <= f:                                   # held from their last row
                x, y, s = gang.at_keys([(r[0], tuple(r[1:4])) for r in rows], f, smooth=False)
                put_seen(actor, c, f, x, y, 300.0 * hm / s, az)
            else:
                actor.place(f, pos=HIDE, yaw=0, ease="linear")
        if ARM9[0][0] <= f:                                       # his head out past the cab's corner, a little behind it
            sx, sy, hx, hy = gang.at_keys([(r[0], tuple(r[1:5])) for r in ARMPTS9], f, smooth=False)
            s = gang.at_keys([(r[0], r[3]) for r in E9], f, smooth=False)
            put_seen(george, c, f, sx - 9, sy - 11, 300.0 * 0.42 / s + 1.0, 35)
        else:
            george.place(f, pos=HIDE, yaw=0, ease="linear")

    def hand(f):                                                  # his hand down on the wing
        sx, sy, hx, hy = gang.at_keys([(r[0], tuple(r[1:5])) for r in ARMPTS9], f, smooth=False)
        s = gang.at_keys([(r[0], r[3]) for r in E9], f, smooth=False)
        return seen(c, f, hx, hy, 300.0 * 0.42 / s + 0.4)
    george.reach("hand.R", frames[0], hand, hint=(-1.0, 0.0, -0.3))


# ---- shot 8: head-on down the long escalator -----------------------------------------------------------
#
# FF7's Cloud's head, (frame, x, y of its middle, px a metre for Jerry's), read off enlarged frames (the wood
# floor beside the escalator passes the hair's colour test): 5 px across at f431, 32 at f449; he goes past
# the lens at the bottom left at f452-453 and is gone at f454.
HEAD8 = [(431, 147, 23, 20), (434, 146, 23, 22), (437, 144, 27, 28), (440, 141, 29, 40), (442, 138, 33, 52),
         (444, 134, 37, 60), (446, 129, 38, 80), (448, 118, 43, 100), (449, 110, 52, 125), (450, 103, 62, 130),
         (451, 86, 85, 135), (452, 65, 102, 190), (453, 18, 180, 240)]


# ---- shot 11: close on his face in the wind (f549-563) ---------------------------------------------------
#
# FF7's Cloud's head, (frame, x, y of its middle, px a metre for Jerry's): the middle of his hair by colour
# (its spikes fill x 150-300, y 0-117) brought down to where his skull is.
HEAD11 = [(549, 210, 62, 430), (551, 222, 64, 430), (553, 236, 64, 430), (555, 236, 65, 430), (557, 235, 66, 430),
          (559, 228, 65, 430), (561, 214, 62, 430), (563, 206, 60, 430)]


def wind_hair(p, back=0.05, down=0.035):
    """A morph for Jerry's head (actor.morph): his hair flattened by a wind from in front, pushed back and
    down the more the higher it is over his brow; the face stays (metres from the tip of the nose)."""
    import numpy as np
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    t = np.clip((z - 0.165) / 0.06, 0.0, 1.0)            # from his hairline up (his brows are 10 cm over the tip of his nose)
    w = t * t * (3 - 2 * t)
    return np.stack([0 * w, back * w, -down * w * np.clip(1.2 - y / 0.2, 0.2, 1.0)], 1)

# shot 11, the bike from behind past the display screen (f564-586): Cloud's head (the back of his hair), read
# off enlarged frames (the bike's tail lamp beside and under it is orange-red too): (frame, x, y of its middle,
# px a metre for Jerry's: 4 x its width). 29 px across at f564, 18 at f576, 5 at f586.
HEAD11B = [(564, 185, 19, 116), (566, 178, 21, 118), (568, 154, 27, 120), (570, 133, 29, 120), (572, 124, 31, 108),
           (574, 121, 54, 88), (576, 120, 83, 72), (578, 120, 103, 56), (580, 121, 115, 40), (582, 121, 123, 32),
           (584, 121, 128, 24), (586, 122, 133, 20)]


# shot 11's end (f585-586): the truck's bed goes over the low lens; Barret's face beside the round lamp on the cab's
# roof (George's goes there), (frame, x, y, px), and Red XIII's head and mane, huge, going out at the right (Lil
# Jerry), (frame, x, y of his middle, px; Lil Jerry stands on the bed's side under it: FEET11, (frame, x, y));
# the lamp, a box (frame, x0, y0, x1, y1), stays in front.
G11 = [(585, 255, 50, 26), (586, 215, 91, 24)]
R11 = [(585, 302, 46, 64), (586, 272, 62, 72)]
FEET11 = [(585, 296, 82), (586, 268, 100)]
DOME11 = [(585, 177, 20, 234, 94), (586, 172, 58, 206, 103)]


# ---- shot 12: through the showroom's giant window (f587-609) ---------------------------------------------
#
# FF7's Cloud's head, (frame, x, y of its middle, px a metre for Jerry's): read off enlarged, brightened frames
# to f602 (the big screen at the right passes the hair's colour test), his hair by colour after it. Head-on
# behind the bike's front as it comes at the window (f587-594, his hair 5-6 px across; out at the top at
# f595), then from his right and above as he bursts out through the glass and flies off to the right
# (f597-609, his hair 10-30 px across).
HEAD12A = [(587, 40, 127, 14), (589, 65, 110, 14), (591, 68, 83, 14), (592, 84, 70, 15), (593, 106, 43, 17),
           (594, 133, 12, 20)]
HEAD12B = [(597, 42, 101, 40), (598, 62, 92, 44), (599, 74, 85, 48), (600, 61, 85, 52), (601, 37, 80, 56),
           (602, 28, 65, 60), (603, 47, 67, 62), (604, 92, 73, 66), (605, 137, 87, 70), (606, 186, 92, 70),
           (607, 213, 97, 64), (608, 234, 106, 64), (609, 240, 113, 56)]


# ---- shot 14: the bike away down the highway (f662-679) ---------------------------------------------------
#
# FF7's Cloud's head from behind, (frame, x, y of its middle, px a metre): his hair by colour to f668, read off
# enlarged frames after (the yellow-green "5" sign is right behind him at f669-675); px a metre from the bike's
# height (the top of his hair to the bottom of the rear tyre, 1.45 m). 20 px across at f662, 5 at f668; the
# truck's front wheel comes over him at f680.
HEAD14 = [(662, 112, 10, 82), (663, 87, 30, 57), (664, 73, 42, 43), (665, 65, 50, 38), (666, 61, 56, 33),
          (667, 61, 61, 29), (668, 62, 64, 26), (669, 61, 65, 24), (670, 61, 66, 22), (671, 60, 68, 21),
          (672, 57, 71, 20), (673, 55, 71, 19), (674, 54, 71.5, 18), (675, 53.5, 72.5, 17), (676, 51, 73.5, 16),
          (677, 50.5, 76, 16), (678, 52, 82.5, 16), (679, 51.5, 91.5, 16)]


# ---- shot 15: the truck away along the highway (f682-730) --------------------------------------------------
#
# FF7's camera runs low behind the truck and lets it go. Read off enlarged frames: Barret's head (George's goes
# there), (frame, x, y of its middle, px a metre from its size, a 0.28 m head); Red XIII (Lil Jerry), (frame, x,
# y of his body's middle, px a metre); the truck, (frame, its middle column, the top row of its tailgate, half
# its width in px), from its tail lamps (by colour to f698) and its pale tailgate panel after. The passengers
# are 18 px heads at f684, 7 at f706, a few pixels from f720; the truck goes behind the barrier at f731.
G15 = [(684, 60, 16, 64), (685, 47, 24, 60), (686, 36, 32, 50), (687, 18, 40, 48), (688, 20, 42, 45), (690, 8, 55, 40),
       (692, 13, 64, 36), (694, 7, 77, 32), (696, 22, 83, 30), (698, 28, 90, 29), (700, 35, 93, 28), (702, 48, 100, 26),
       (704, 54, 103, 25), (706, 65, 100, 25), (708, 74, 104, 25), (710, 85, 109, 24), (712, 90, 110, 23),
       (714, 95, 111, 22), (716, 94, 111, 21), (718, 89, 119, 17), (720, 81, 119, 15), (722, 75, 122, 13),
       (724, 75, 123, 11), (726, 80, 123, 10), (728, 85, 123, 8), (730, 91, 124, 7)]
R15 = [(684, 20, 12, 64), (685, 10, 18, 60), (686, 3, 25, 50), (687, -10, 35, 48), (694, -6, 92, 32), (696, 4, 100, 30),
       (698, 8, 98, 29), (700, 16, 104, 28), (702, 29, 106, 26), (704, 44, 110, 25), (706, 53, 110, 25), (708, 66, 111, 25),
       (710, 78, 113, 24), (712, 85, 114, 23), (714, 89, 115, 22), (716, 84, 117, 21), (718, 82, 118, 17),
       (720, 76, 119, 15), (722, 72, 122, 13), (724, 75, 123, 11), (726, 77, 124, 10), (728, 82, 124, 8), (730, 89, 125, 7)]
TRUCK15 = [(684, 67, 25, 75), (685, 38, 40, 60), (686, 20, 50, 52), (687, 6, 58, 46), (688, -5, 65, 42), (690, -5, 77, 35),
           (692, 2, 87, 30), (694, 7, 95, 26), (696, 13, 105, 22), (698, 19, 111, 20), (700, 23, 113, 19), (702, 33, 114, 18),
           (704, 50, 116, 18), (706, 63, 117, 17), (708, 73, 117, 17), (710, 82, 118, 17), (712, 88, 119, 16),
           (714, 91, 120, 15), (716, 90, 121, 14), (718, 84, 123, 12), (720, 78, 124, 11), (722, 74, 125, 10),
           (724, 75, 126, 9), (726, 79, 126, 8), (728, 83, 127, 7), (730, 92, 127, 6)]

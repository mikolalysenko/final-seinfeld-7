"""Shot 2 (f270-359): under the lake, looking up at the bright surface: Susan's body drifts down
through the light, a dark shape against it, toward us and to the right, eyes closed, hands
folded."""
from common import fold_hands, frame_point, susan

CUT = {
    "shot": 2, "frames": [270, 359],
    "note": "Susan sinks through the light, seen from below",
    "plate": {"fn": "reflections:water_light", "clean": True},
}

# FF7's figure: where her middle is in the picture and how long she is there (pixels, head to feet)
# (frame, x, y, length)
MID = [(270, 99, 78, 76), (288, 105, 78, 80), (306, 112, 75, 82), (324, 138, 81, 92), (342, 170, 98, 100),
       (351, 187, 113, 108), (359, 200, 124, 114)]
TILT = [(270, 18), (324, 22), (359, 26)]          # how far her head leans to the right of the picture's up


def at(rows, f):
    for a, b in zip(rows, rows[1:]):
        if a[0] <= f <= b[0]:
            t = (f - a[0]) / (b[0] - a[0])
            return [x + (y - x) * t for x, y in zip(a[1:], b[1:])]
    return list(rows[-1][1:]) if f > rows[-1][0] else list(rows[0][1:])


def build(c):
    import disney

    s = susan(c)
    s.pivot = (0, 0, 0.85)                          # she turns about her middle
    for f in range(270, 360, 6):
        roll = at(TILT, f)[0]
        s.place(f, pos=(0, 0, -0.85), yaw=-8 + 10 * (f - 270) / 89, pitch=-18, roll=roll, ease="linear")
    s.place(359, pos=(0, 0, -0.85), yaw=2, pitch=-18, roll=at(TILT, 359)[0], ease="linear")
    s.pose(270, "drift")
    s.pose(315, "drift", spine=[("z", 4), ("x", -3)], head=[("x", -8), ("y", 4)], ease="spline")
    s.pose(359, "drift", spine=[("z", 6), ("x", -5)], head=[("x", -12), ("y", -3)], ease="smooth")
    # Gentle underwater buoyancy drift on legs, spine, and head while keeping her folded hands steady
    disney.weightless_drift(s, 270, 359, amp=0.95, arms=0.0, legs=1.25, head=0.9, seed=7)
    fold_hands(s, 270)
    mid = lambda f: s.where(f, "spine", 0.0)
    for f in range(270, 360, 3):
        x, y, length = at(MID, f)
        frame_point(c, f, mid(f), 0, -28, 300 * 1.25 / length, (x, y), zoom=300, ease="linear")
    frame_point(c, 359, mid(359), 0, -28, 300 * 1.25 / at(MID, 359)[2], at(MID, 359)[:2], zoom=300, ease="linear")
    # backlit by the bright surface above plus soft underwater blue-cyan caustic fill so she reads clearly
    c.sun(az=180, el=55, strength=3.0, color=(0.7, 0.95, 1.0), angle=15)
    c.sun(az=28, el=24, strength=1.05, color=(0.45, 0.82, 1.0), angle=35)
    c.sun(az=-42, el=-15, strength=0.45, color=(0.25, 0.65, 0.95), angle=40)
    c.ambient(0.34, (0.28, 0.60, 0.96))
    c.exposure(270, 0.90)

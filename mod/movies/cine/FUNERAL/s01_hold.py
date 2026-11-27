"""The lake opens on Susan. The pullback finds George holding her. His hand stays
under her shoulders a moment after he lets go at her waist."""
from gang import cast
from common import FLOAT, fold_hands, frame_point, lake_light, susan, waterline
from _george import expression, fit_head

CUT = {
    "shot": 1, "frames": [0, 269],
    "note": "George lets out a breath, catches himself and holds Susan under her shoulders",
    "plate": {"fn": "reflections:shoreline", "clean": True}, "samples": 48,
    "bloom": 0.25,
}

# FF7's fade up from black (its frames' mean against the shot's, f0-44)
FADE = [(0, 0.0), (2, 0.0), (8, 0.08), (16, 0.29), (24, 0.54), (32, 0.78), (40, 0.96), (44, 1.0)]

# One continuous pull-back, composed for this shared 3D set. The old per-frame
# source tracking made her face slide abruptly as the camera changed angle.
FACE = [
    (2, 188, 64, .64, -60, 70, 0, 300), (42, 213, 84, .76, -59, 68, 0, 300),
    (67, 204, 91, .85, -58, 62, 0, 295), (96, 215, 132, .96, -55, 49, 0, 263),
    (116, 216, 150, 1.00, -52, 40, 0, 235), (137, 228, 161, 1.04, -48, 32, 0, 216),
    (161, 236, 168, 1.06, -43, 22, 0, 200), (183, 245, 177, 1.08, -38, 17, 0, 192),
    (215, 246, 179, 1.10, -34, 14, 0, 190), (239, 248, 191, 1.13, -32, 13, 0, 190),
    (269, 250, 220, 1.14, -31, 13, 0, 190),
]
LOWER = (193, 246)


def build(c):
    s = susan(c)
    s.place(2, pos=FLOAT, yaw=-90, pitch=-90)               # feet toward -x, head toward +x, face up
    s.place(LOWER[0], pos=FLOAT)
    s.place(LOWER[1], pos=(FLOAT[0], FLOAT[1], FLOAT[2] - 0.17), ease="smooth")
    s.place(269, pos=(FLOAT[0], FLOAT[1], FLOAT[2] - 0.32), ease="in")
    s.pose(2, "float")
    fold_hands(s, 2)
    waterline(s, depth=.21, tint=.78, clear=.42)

    george = cast(c, "george", head="neutral")
    fit_head(george)
    expression(george)
    george.place(2, pos=(0.09, 0.40, -0.46), yaw=0)
    # The shoulders ease on the exhale. His head comes up just long enough
    # to see his mouth, then turns back to Susan before either hand lets go.
    for f, chest, neck, bow, turn, shoulders, shift in (
        (2, 4, 6, 15, 18, 2, -.235), (143, 4, 6, 15, 18, 2, -.235),
        (162, -3, 2, 4, -9, 10, -.247), (173, -3, 2, 4, -9, 10, -.247),
        (184, 1, 4, 12, 18, 6, -.240), (197, 4, 5, 19, 32, 5, -.242),
        (224, 5, 5, 20, 34, 5, -.244), (246, 7, 5, 21, 35, 5, -.246),
    ):
        george.pose(f, "kneel_hold", chest=[("x", chest)], neck=[("x", neck)],
                    head=[("x", bow), ("z", turn)], shoulder=[("y", shoulders)],
                    _shift=(0, .01, shift), ease="smooth")
    george.pose(269, "kneel_up", neck=[("x", 5)], head=[("x", 18), ("z", 36)],
                shoulder=[("y", 5)], ease="smooth")

    for hand, bone, along, side, release in (("hand.R", "hips", 0.3, -1, 224),
                                            ("hand.L", "chest", 0.5, 1, 242)):
        def support(f, bone=bone, along=along):
            return s.where(f, bone, along, local=(-0.04, 0.13, 0.0))

        for f, weight in ((2, 1.0), (release, 1.0), (release + 15, 0.0)):
            george.reach(hand, f, support, hint=(side * 0.5, 0.15, -0.8),
                         weight=weight, ease="smooth")
    waterline(george, depth=.23, tint=.68, clear=.56)

    face = lambda f: s.where(f, "head", local=s.face(0, 0, 0.035))
    for f, x, y, d, az, el, roll, zoom in FACE:
        frame_point(c, f, face(f), az, el, d, (x, y), zoom=zoom, roll=roll)
    lake_light(c)
    c.sun(az=-28, el=24, strength=1.05, color=(1.0, .91, .80), angle=32)
    for f, v in FADE:
        c.exposure(f, v)


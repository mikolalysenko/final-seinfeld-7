"""Shot 3 (f360-541): close on Susan's face under the water, eyes closed and calm; then straight
down from above as she sinks away, smaller and smaller, into the deep blue, until the picture
goes dark. She lies still, face up, hands folded; the camera backs away from her as FF7's does
(which reads as her sinking), and she darkens with FF7's fade."""
from common import fold_hands, frame_point, susan, waterline

CUT = {
    "shot": 3, "frames": [360, 541],
    "note": "Susan's face under the water, then she sinks away into the dark",
    "plate": {"fn": "lake:down"},
}

# her face in FF7's picture and the camera's distance from it: (frame, x, y, distance)
# (the close frames keep her on the middle column: near the vertical a sideways shift of the
# target swings the camera's azimuth, and with it its roll)
FACE = [(360,160,106,.37),(363,160,65,.53),(368,160,62,.94),
        (376,160,77,1.36),(382,160,88,1.78),(398,160,96,2.52),
        (422,159,103,4.35),(438,160,107,6.10),(454,160,108,8.70),
        (470,160,111,13.3),(486,160,113,19.2),(502,160,115,27.4),(541,160,117,41)]
# FF7's fade to black (its frames' mean against the shot's)
FADE = [(455, 1.0), (470, 0.82), (480, 0.64), (490, 0.46), (500, 0.30), (510, 0.155), (520, 0.067),
        (530, 0.015), (536, 0.0)]


def build(c):
    s = susan(c)
    s.place(360, pos=(0, -0.85, 0), yaw=0, pitch=-90)        # on her back, head toward +y
    s.pose(360, "drift")
    s.pose(541, "drift", head=[("x", -8)])
    fold_hands(s, 360)
    waterline(s, level=10.0, depth=0.001, tint=.58, clear=.82)     # all of her is under the water
    face = lambda f: s.where(f, "head", local=s.face(0, 0, 0.035))
    for f, x, y, d in FACE:
        # from her feet' side, so her head is up; less steep while close, so the view never passes
        # the vertical (where its roll flips)
        frame_point(c, f, face(f), 0, 78.0, d, (x, y), zoom=300)
    c.sun(az=10, el=80, strength=2.4, color=(0.75, 0.92, 1.0), angle=20)
    c.ambient(0.45, (0.4, 0.62, 1.0))
    for f, v in FADE:
        c.exposure(f, v)

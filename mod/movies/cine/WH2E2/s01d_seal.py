"""Shot 1, the seal (f362-424; FF7 cuts to the pavilion at f425): the White Materia turning in
the mist, FF7's own orb, now with a faint postmark on it: a date ring with PAID and five wavy
lines. The last postage-paid seal went through. The orb is FF7's pixels; the postmark
(`props.stamp`) is ink on a sphere keyed onto FF7's orb (centre and half-width read off gridded
frames and drawn back over them), turning slowly as the orb's own swirls do."""

import props

CUT = {
    "shot": 1, "frames": [362, 424],
    "note": "the White Materia, with a faint postmark: the seal went through",
    "plate": {"ff7": True},
    "bloom": 0.3,          # one grade for the shot (T354: s01c dissolves into this at f361/362)
}

# FF7's orb: (frame, centre x, centre y, half-width) in its 320x224 picture; it is 7% taller
# than wide there (FF7's pixels are not square)
ORB = [(358, 152, 118, 57), (368, 155, 117, 57), (374, 155, 117, 57), (380, 155, 114, 57),
       (386, 157, 112, 57), (392, 160, 114, 60), (398, 167, 120, 60), (404, 173, 128, 60),
       (410, 177, 132, 62), (416, 180, 128, 65), (422, 175, 131, 65), (427, 175, 131, 65)]
D = 2.0             # how far in front of the camera the orb is put (any distance: the size follows)
ZOOM = 300


def orb_at(f):
    for a, b in zip(ORB, ORB[1:]):
        if a[0] <= f <= b[0]:
            t = (f - a[0]) / (b[0] - a[0])
            return [x + (y - x) * t for x, y in zip(a[1:], b[1:])]
    return list(ORB[-1][1:]) if f > ORB[-1][0] else list(ORB[0][1:])


def build(c):
    mark = c.prop(props.stamp)
    for f in range(362, 425):
        x, y, r = orb_at(f)
        pos = ((x - 160) / ZOOM * D, D, -(y - 112) / ZOOM * D)
        rad = r / ZOOM * D
        turn = -10 + 32 * (f - 362) / (424 - 362)          # degrees about the vertical: it turns
        mark.key(f, pos=pos, rot=(0, 0, turn), ease="linear")
        mark.size(f, (rad, rad, rad * 1.07), ease="linear")
    c.camera.key(362, pos=(0, 0, 0), target=(0, 1, 0), zoom=ZOOM)
    c.ambient(0.0)
    c.opacity(362, 0.0)
    c.opacity(367, 1.0)

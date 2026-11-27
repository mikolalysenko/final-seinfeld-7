"""f270-371: out through FF7's sweep of fire (f264-290), the camera pulls back: the whole Final
Package, split, taped and burning in its ring of fire, FF7's lightning crackling over it, hangs
over the curve of the blue Planet with the small red moon beside it. No smaller than before.
Placed by where FF7's Meteor is in the picture (mattes.PULL) and big enough to cover it; the
Planet, the moon and the stars are FF7's frames."""
import final_package as fp

import common
from mattes import pull

CUT = {
    "shot": 1, "frames": [270, 371],
    "note": "the pull-back: the whole split, burning Package over the Planet, the red moon beside it",
    "plate": {"ff7": True, "front": "mattes:orbit"},
    "fade_in": 16, "bloom": 0.2,
}


def build(c):
    first, last = CUT["frames"]
    sc = fp.Screen(c, first, dist=200.0, zoom=2000.0)
    pk = common.package(c, glow=2.4)
    for f in range(first, last + 1):
        x, y, reach = pull(f)
        t = (f - first) / (last - first)
        s = sc.units(1.3 * reach) / 1.7
        pk.key(f, pos=sc.pos(x, y), rot=(20 - 6 * t, 6 + 8 * t, -30 + 12 * t), ease="linear")
        pk.size(f, (s, s, s), ease="linear")
    c.sun(az=-40, el=35, strength=2.2, color=(1.0, 0.85, 0.7))
    c.sun(az=150, el=-20, strength=2.0, color=(1.0, 0.35, 0.12))
    c.ambient(0.25, (1.0, 0.55, 0.45))

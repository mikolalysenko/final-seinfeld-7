"""f36-90: out of FF7's black and its swirl of red fire, the Final Package swings in from the
right (where FF7's Meteor's red surface comes in and grows as FF7's camera closes), split, taped
and burning, stumps flying off it. Placed by where FF7's Meteor is in the picture (a fixed, flat
camera: fp.Screen), big enough to cover it. FF7's stars and fire; f0-35 are FF7's (black,
stars, the first flames). Dissolves into the next view (FF7's own dissolve, f84-90)."""
import math

import final_package as fp

import common
import props

CUT = {
    "shot": 1, "frames": [36, 89],
    "note": "the split, burning Package swings in from the right in FF7's fire",
    "plate": {"ff7": True, "front": "mattes:discharge"},
    "fade_in": 6, "bloom": 0.15,
}

# FF7's Meteor's red surface, read off gridded frames: (frame, centre x, centre y, radius) in pixels
METEOR = [(36, 400, 95, 120), (50, 360, 110, 130), (60, 330, 150, 150), (70, 280, 215, 170), (78, 250, 260, 200), (90, 230, 290, 240)]
FLY = [(220, 30, -1.5, 0), (262, 16, 1.2, 1), (300, 52, 2.0, 2), (240, 64, -2.2, 3), (282, 86, 1.0, 4)]     # x, y, spin, seed


def _at(f):
    for (a, *va), (b, *vb) in zip(METEOR, METEOR[1:]):
        if f <= b:
            t = max(0.0, (f - a) / (b - a))
            return [x + (y - x) * t for x, y in zip(va, vb)]
    return METEOR[-1][1:]


def build(c):
    first, last = CUT["frames"]
    sc = fp.Screen(c, first, dist=200.0, zoom=2000.0)
    pk = common.package(c)
    for f in range(first, last + 1):
        x, y, r = _at(f)
        t = (f - first) / (last - first)
        s = sc.units(2.3 * r) / 1.7
        pk.key(f, pos=sc.pos(x, y), rot=(18 + 14 * t, 8 - 10 * t, -42 + 26 * t), ease="linear")
        pk.size(f, (s, s, s), ease="linear")
    for x, y, spin, seed in FLY:                       # stumps flying off it, where FF7's rocks are
        st = c.prop(props.stump, name=f"flying {seed}", seed=60 + seed)
        st.size(first, (sc.units(26),) * 3)
        for f in range(first, last + 1):
            k = f - first
            st.key(f, pos=sc.pos(x - 0.6 * k, y - 0.35 * k, depth=-30), rot=(40 + spin * 3 * k, 20, spin * 5 * k), ease="linear")
        st.visible(first, False)
        st.visible(54, True)
    common.lights(c, first, last)

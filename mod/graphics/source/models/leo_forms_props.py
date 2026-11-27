"""Uncle Leo's four forms as the dumb everyday reason for each monster (T392): the geometry.

    uv run python mod/graphics/source/models/snap_comedy.py uncle_leo     # writes the looks that use this

Mikola, 2026-11-18: "uncle leo's moves make no sense right now. make it funnier and more relevant to the
transformation". Each form is what visibly happened to Leo:

* **Ear Hair** (GALL, Galian Beast): his ear and nose hair grows until he is a full hairy beast. Huge grey
  tufts burst out of both ears and a bush of nose hair hangs over the moustache; the coat is grey fur.
* **Static Shock** (DEATHGIG, Death Gigas): he shuffled across the carpet in his slippers. His grey side hair
  stands straight out in spikes, he wears a maroon bathrobe and big blue slippers.
* **Hot Towel** (HELLMASK, Hellmasker): the barber's hot towel wrapped over his face (bald dome and grey side
  hair above it, the nose bump), the white smock is the barber's cape, the chainsaw a giant pair of electric
  hair clippers.
* **JERRY! HELLO!** (CHAOS): he spotted Jerry. The wings are a second pair of long brown-sleeved arms with
  big open hands, flapped as he waves like a maniac.

The installed form models (uncle_leo_forms_ff7.py, T234) are not rebuilt: the looks change them at build time
(fs7.snaps.edit_form): `add` puts flat polygons on a bone's mesh and keeps the engine's eye polygons, `meshes`
replaces a bone's mesh, `recolour` repaints a part. Heads are built in the face frame of uncle_leo_ff7.py
(x across, y up, z out of the face, metres before the head's scale) and moved onto the form's head bone exactly
as uncle_leo_forms_ff7.build puts Leo's head there.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

import cameo_kit as C
import uncle_leo_ff7 as lf
import uncle_leo_forms_ff7 as ff

SCALE = 512                                    # FF7 units per glTF metre (fs7.battlemodel.SCALE)
HAIR = (212, 210, 212)                         # Leo's grey hair, a little lighter than the tufts' dark
HAIR_DARK = (120, 116, 120)
FUR = (88, 78, 72)                            # the beast's coat as hair
ROBE = (112, 30, 40)                           # the bathrobe
SLIPPER = (96, 128, 205)                       # big blue slippers
TOWEL, TOWEL_SHADE = (236, 232, 220), (178, 172, 160)
CAPE = (214, 220, 228)
SLEEVE = lf.COAT
SKIN = (196, 134, 104)


def face_to_bone(form: str):
    """Face-frame points (..., 3) -> the form's head bone frame in FF7 units: uncle_leo_forms_ff7.build's
    placement (the head upright where FF7's was, the form's scale), then the importer's (x, -y, -z) * 512."""
    spec = ff.FORMS[form]
    container = ff.BATTLE / form / f"{form}.glb"
    st = lf.stance(container)
    with tempfile.TemporaryDirectory() as tmp:
        ff7, hf = lf.ff7_model(Path(tmp), form)
        was = lf._part(ff7, spec["head"])
    m = hf[spec["head"]]
    middle = was.pos.reshape(-1, 3)
    middle = ((middle.min(0) + middle.max(0)) / 2) @ m[:3, :3].T + m[:3, 3]
    r = ff.upright(lf.stance(ff.BATTLE / ff.LEO / f"{ff.LEO}.glb"))
    scale = lf.HEAD_SCALE * spec["scale"]
    at = middle - r @ (ff.HEAD_MIDDLE * scale) + r @ np.array([0.0, spec["up"], spec["out"]])
    inv = np.linalg.inv(st[spec["head"]])

    def move(p):
        q = ((np.asarray(p, float) * scale) @ r.T + at) @ inv[:3, :3].T + inv[:3, 3]
        return q * np.array([SCALE, -SCALE, -SCALE])
    return move


def _shade(colour, d, light=(.30, .78, .55), lo=.62, hi=1.18):
    light = np.asarray(light) / np.linalg.norm(light)
    d = np.asarray(d, float)
    d = d / max(np.linalg.norm(d), 1e-9)
    return np.clip(np.asarray(colour, float) * (lo + (hi - lo) * (.5 + .5 * float(d @ light))), 0, 255)


def spike(base, direction, length, radius, colour, tip_colour=None, twist=0.0):
    """A three-sided spike from `base` along `direction`: 3 triangles (and its open end is hidden in the head),
    corner colours darker at the root, lighter at the tip. Returns (tris, cols, centre)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < .9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    ring = [np.asarray(base, float) + radius * (math.cos(t + twist) * a + math.sin(t + twist) * b)
            for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
    tip = np.asarray(base, float) + d * length
    root = _shade(colour, d) * .78
    top = _shade(tip_colour or colour, d) * 1.08
    tris, cols = [], []
    for k in range(3):
        tris.append((ring[k], ring[(k + 1) % 3], tip))
        cols.append([root, root, np.clip(top, 0, 255)])
    return tris, cols, np.asarray(base, float)


def _soup(parts, move) -> C.Soup:
    """[(tris, cols, centre)] in the face frame -> a cameo_kit Soup on the head bone, wound outward."""
    out = []
    for tris, cols, centre in parts:
        t = move(np.array(tris, float).reshape(-1, 3)).reshape(-1, 3, 3)
        out.append(C.facets(t, np.array(cols, float), move(np.asarray(centre)[None])[0]))
    return C.Soup.join(out)


def ear_hair(move) -> C.Soup:
    """Two bushes of grey hair bursting sideways out of his ears (seven long spikes each, fanned up, out and
    down), wider than his head: they read at 320 x 240 from any side. Then the nose hair: a bush of six
    spikes hanging from his nostrils over the moustache."""
    parts = []
    for sign in (1, -1):
        ear = np.array([.112 * sign, .088, .018])
        for k, (up, fwd, length) in enumerate(((.0, .0, .30), (.55, .1, .26), (-.45, .15, .22), (.95, -.05, .2),
                                               (-.85, .05, .17), (.25, .55, .21), (.3, -.5, .22), (-.2, -.25, .25))):
            d = np.array([sign * 1.0, up, fwd])
            parts.append(spike(ear + [0, .006 * k - .018, 0], d, length, .034, HAIR_DARK, HAIR, twist=k))
    nose = np.array([0.0, .052, .158])
    for k, (x, length) in enumerate(((-.03, .085), (-.012, .1), (.008, .105), (.026, .09), (-.045, .07), (.042, .07))):
        parts.append(spike(nose + [x * .5, 0, 0], [x * 3, -1.0, .45], length, .012, HAIR_DARK, HAIR, twist=k))
    return _soup(parts, move)


def static_hair(move) -> C.Soup:
    """His grey side hair standing straight out on end: spikes radiating from the band of hair over his ears
    and round the back of his head, plus three on the bald crown, all pointing away from the middle."""
    parts = []
    edge = lf._edge()
    for i in range(4, 13):
        e = edge[i]
        for j, f in enumerate((.15, .45)):
            p = lf._skull(e, f * lf.TUFT_TOP[min(i, 16 - i)])
            out = p - lf.DOME_C
            out = out / np.linalg.norm(out) + [0, .25 + .2 * j, 0]
            parts.append(spike(p, out, .16 + .04 * ((i + j) % 2), .02, HAIR_DARK, HAIR, twist=i + j))
    for x in (-.04, 0.0, .04):
        p = lf.DOME_C + [x, lf.DOME_UP * .95, -.01]
        parts.append(spike(p - [0, .01, 0], [x * 4, 1.0, -.1], .11, .014, HAIR_DARK, HAIR, twist=x * 10))
    return _soup(parts, move)


def towel_head(move) -> C.Soup:
    """Leo's head under a barbershop hot towel: the towel wrapped round his face from under the chin to the
    brow (a band of 10 x 4 facets, its rolled top and bottom edges darker), the nose making a bump in it; the
    bald dome and the grey side hair above it as on his own head; the red scarf at the neck."""
    rings = []
    for y, rx, rz in ((-.065, .132, .165), (-.005, .146, .200), (.055, .150, .212), (.115, .146, .198), (.168, .132, .165)):
        ring = []
        for k in range(11):
            a = math.radians(-125 + 25 * k)
            ring.append(np.array([rx * math.sin(a), y, .015 + rz * math.cos(a)]))
        rings.append(ring)
    tris, cols = [], []
    for j in range(4):
        edge = j in (0, 3)
        for k in range(10):
            a, b, c, d = rings[j][k], rings[j][k + 1], rings[j + 1][k + 1], rings[j + 1][k]
            for t in ((a, b, c), (a, c, d)):
                tris.append(t)
                cols.append([_shade(TOWEL_SHADE if edge else TOWEL, p - [0, .05, 0]) for p in t])
    parts = [(tris, cols, np.array([0.0, .05, .015]))]
    nose = np.array([0.0, .055, .228])
    bump = [nose + [-.03, .03, -.02], nose + [.03, .03, -.02], nose + [.03, -.03, -.02], nose + [-.03, -.03, -.02]]
    tip = nose + [0, -.005, .03]
    parts.append(([(bump[k], bump[(k + 1) % 4], tip) for k in range(4)],
                  [[_shade(TOWEL, [0, .3, 1])] * 3 for _ in range(4)], nose))
    # wisps of steam rising off the hot towel: three thin white spikes from the top edge
    for x in (-.06, 0.0, .06):
        parts.append(spike(np.array([x, .16, .12]), [x, 1.0, .2], .09, .01, TOWEL, (250, 250, 250)))
    head = _soup(parts, move)
    skull = []
    for s in (lf.dome(np.array(SKIN, float)), lf.tufts(), ff.scarf_roll()):
        p = move(s.pos.reshape(-1, 3)).reshape(-1, 3, 3)
        skull.append(C.facets(p, np.clip(s.srgb, 0, 255), move(lf.DOME_C[None])[0]))
    # the back of the head and the neck under the scarf: a skin cap behind the towel
    back = []
    ring = [np.array([.12 * math.sin(math.radians(a)), y, .015 + .14 * math.cos(math.radians(a))])
            for y in (-.04, .11) for a in range(125, 236, 22)]
    n = len(ring) // 2
    for k in range(n - 1):
        a, b, c, d = ring[k], ring[k + 1], ring[n + k + 1], ring[n + k]
        back += [(a, b, c), (a, c, d)]
    skull.append(_soup([(back, [[_shade(SKIN, [0, 0, -1])] * 3 for _ in back], np.array([0.0, .05, .015]))], move))
    return C.Soup.join([head, *skull])


def clippers(length: float, width: float) -> C.Soup:
    """Giant electric hair clippers along the chainsaw's bone (-z from the grip): a dark rounded body, a silver
    blade head with a comb of eight teeth at the far end, a red power switch and a cord trailing from the grip."""
    body = C.tube([(0, 0, -40), (0, 0, -length * .30), (0, 0, -length * .78)],
                  [(width * .55, width * .42), (width * .75, width * .5), (width * .8, width * .55)],
                  (46, 48, 54), sides=8)
    head = C.box((-width * .95, -width * .35, -length * .98), (width * .95, width * .35, -length * .78), (196, 198, 206))
    teeth = C.Soup.join([C.box((-width * .95 + i * width * .25, -width * .1, -length * 1.08),
                               (-width * .95 + i * width * .25 + width * .12, width * .1, -length * .97), (232, 232, 238))
                         for i in range(8)])
    switch = C.box((-width * .22, -width * .66, -length * .45), (width * .22, -width * .46, -length * .32), (200, 40, 36))
    cord = C.tube([(0, 0, -30), (0, width * .3, 40), (0, width * .9, 110)], [width * .12] * 3, (30, 30, 32), sides=4)
    return C.Soup.join([body, head, teeth, switch, cord])


def sleeve(length: float, r0: float, r1: float) -> C.Soup:
    """A brown coat sleeve along -z from the joint, as wide as Leo's arm on a creature this size."""
    return C.tube([(0, 0, 30), (0, 0, -length * .5), (0, 0, -length - 20)], [r0, (r0 + r1) / 2, r1], SLEEVE, sides=6)


def waving_hand(size: float, sign: float) -> C.Soup:
    """A big open hand at the end of a wing-arm, palm flat in the wing's plane (y-z), fingers spread along -z:
    a cuff, the palm and five fingers, on both faces (it is seen from either side as he flaps)."""
    cuff = C.tube([(0, 0, 20), (0, 0, -size * .2)], [size * .3, size * .3], SLEEVE, sides=6)
    palm = C.box((-size * .09, -size * .32, -size * .62), (size * .09, size * .32, -size * .15), SKIN)
    fingers = []
    for k, a in enumerate((-38, -16, 0, 16, 34)):
        t = math.radians(a)
        ln = size * (.42 if k in (1, 2, 3) else .34) * (.85 if k == 0 else 1)
        base = np.array([0.0, size * .24 * math.sin(t) * 1.4, -size * .6])
        tip = base + ln * np.array([0.0, math.sin(t), -math.cos(t)])
        if k == 0:                                     # the thumb, out to the side from low on the palm
            base = np.array([0.0, sign * size * .3, -size * .3])
            tip = base + size * .3 * np.array([0.0, sign * .9, -.45])
        fingers.append(C.tube([base, tip], [size * .065, size * .05], SKIN, sides=4))
    return C.Soup.join([cuff, palm, *fingers])


def clippings(z0: float, z1: float, seed: int, chips: int = 10) -> C.Soup:
    """A fan of hair clippings along -z from `z0` to `z1` (the bone is aimed past the clipper head): thin chips,
    dark brown and grey, spread wider towards the far end, each drawn from both sides (they tumble)."""
    rng = np.random.default_rng(seed)
    tris, cols = [], []
    for k in range(chips):
        z = -(z0 + (z1 - z0) * (k + rng.random()) / chips)
        r = 6 + 34 * (-z - z0) / max(1.0, z1 - z0)
        a = rng.random() * 2 * math.pi
        c = np.array([r * math.cos(a), r * math.sin(a), z])
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        w = np.cross(d, rng.normal(size=3))
        w /= np.linalg.norm(w)
        p0, p1, p2 = c - d * 60, c + d * 60, c + w * 42
        colour = (60, 40, 28) if k % 3 == 0 else (214, 210, 202)
        for tri in ((p0, p1, p2), (p0, p2, p1)):
            tris.append(tri)
            cols.append([colour] * 3)
    return C.Soup(np.array(tris, float), np.array(cols, float))

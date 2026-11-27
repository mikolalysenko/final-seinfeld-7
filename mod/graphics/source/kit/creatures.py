"""Story-boss creatures on the model kit (T176): FF7's monster recoloured to its brief's palette,
the brief's signature parts sculpted on (mod/concept/briefs/CA-40..47).

    uv run python mod/graphics/source/kit/creatures.py kramers-father

Bizarro Newman (T219) keeps only FF7's skeleton and clips: every part is lofted here (`_loft`,
`_panel`, `_bands`, `_envelope`); see `bizarro_newman`.
"""
import sys
from pathlib import Path

import numpy as np

from fs7 import config, intake, tasks
from fs7.modelkit import Group, Kit, preview, shade
from fs7.modelkit import sculpt as S

STEEL, YELLOW, BLACK, GOLD = (182, 186, 194), (236, 190, 36), (30, 30, 34), (214, 150, 60)
E, C = S.ellipsoid, S.capsule


def kit(asset: str, cls=Kit) -> Kit:
    real = intake.ff7_roles
    intake.ff7_roles = lambda ref: {}             # monsters: bones are named in each recipe
    try:
        return cls(asset)
    finally:
        intake.ff7_roles = real


def at(k: Kit, bone: int, *p):
    """A model-space point in `bone`'s frame (the kit sculpts relative to the joint, model axes)."""
    return tuple(np.array(p, float) - k.ref.joint(bone))


RECIPES = {}   # the CA-40 Muffin Stumper reskin was reverted (T541): FF7's Guard Scorpion stays



def repalette(k: Kit, palette: list, sel: np.ndarray | None = None, floor: float = .5) -> None:
    """Recolour FF7's monster to a brief's palette: its colours clustered (k-means on chroma and
    brightness) into len(palette) groups, darkest to brightest onto the palette sorted the same
    way, each corner keeping FF7's light and dark."""
    sel = np.ones(len(k.pos), bool) if sel is None else sel
    idx = np.flatnonzero(sel & k.keep)
    m = k.orig[idx].mean(1)
    lum = m.mean(1, keepdims=True)
    feat = np.c_[m / np.maximum(m.sum(1, keepdims=True), 1) * 3, lum / max(float(lum.max()), 1) * 1.5]
    n = min(len(palette), len(idx))
    rng = np.random.default_rng(0)
    cen = feat[rng.choice(len(feat), n, replace=False)]
    for _ in range(40):
        a = np.argmin(((feat[:, None] - cen[None]) ** 2).sum(-1), 1)
        cen = np.array([feat[a == j].mean(0) if (a == j).any() else cen[j] for j in range(n)])
    order = np.argsort([lum[a == j].mean() if (a == j).any() else 0 for j in range(n)])
    pal = sorted(palette, key=lambda c: sum(c))
    for rank, j in enumerate(order):
        mask = np.zeros(len(k.pos), bool)
        mask[idx[a == j]] = True
        k.paint(mask, pal[rank], floor=floor)


AUTO = {   # brief palettes (CA-41..47): FF7's monster recoloured
    "close-talker-3000": ("close-talker-3000/battle/ENEMY033", [(90, 92, 100), (200, 204, 212), (40, 160, 150), (250, 220, 160)]),
    "lopper": ("lopper/battle/ENEMY037", [(30, 30, 30), (70, 84, 50), (110, 90, 60), (150, 40, 40)]),
    "lobby-photo-board": ("lobby-photo-board/battle/ENEMY066", [(70, 72, 80), (120, 84, 50), (170, 130, 80), (220, 200, 170)]),
    "lobby-photo-board-2": ("lobby-photo-board/battle/ENEMY067", [(70, 72, 80), (120, 84, 50), (170, 130, 80), (220, 200, 170)]),
    "pig-man": ("pig-man/battle/ENEMY064", [(120, 120, 124), (110, 150, 200), (220, 140, 150), (244, 186, 190)]),
    "pig-man-2": ("pig-man/battle/ENEMY065", [(120, 120, 124), (110, 150, 200), (220, 140, 150), (244, 186, 190)]),
    "bottle-deposit-truck": ("bottle-deposit-truck/battle/ENEMY071", [(40, 40, 46), (40, 110, 70), (52, 62, 120), (220, 220, 210)]),
}


def auto(name: str) -> Kit:
    asset, palette = AUTO[name]
    k = kit(asset)
    repalette(k, palette)
    return k


for _n in AUTO:
    RECIPES[_n] = (lambda n: (lambda: auto(n)))(_n)


DOUGH = [(150, 60, 40), (190, 130, 60), (236, 222, 190), (120, 200, 180)]
AUTO.update({
    "babs-birth": ("babs/battle/ENEMY095", DOUGH), "babs": ("babs/battle/ENEMY196", DOUGH),
    "babs-death": ("babs/battle/ENEMY234", DOUGH), "babs-synthesis": ("babs/battle/ENEMY324", DOUGH),
    "jack-klompus": ("jack-klompus/battle/ENEMY163", [(170, 140, 100), (236, 220, 140), (244, 242, 236)]),
    "lesser-babka": ("lesser-babka/battle/ENEMY139", [(110, 66, 36), (120, 190, 140), (236, 226, 200)]),
    "lesser-babka-2": ("lesser-babka/battle/ENEMY138", [(110, 66, 36), (120, 190, 140), (236, 226, 200)]),
    "low-high-talker": ("low-high-talker/battle/ENEMY228", [(120, 120, 126), (220, 80, 160), (200, 190, 230)]),
    "low-high-talker-2": ("low-high-talker/battle/ENEMY229", [(120, 120, 126), (220, 80, 160), (200, 190, 230)]),
    "oil-bladder": ("oil-bladder/battle/ENEMY091", [(26, 24, 26), (110, 70, 44), (220, 176, 60)]),
    "oil-bladder-2": ("oil-bladder/battle/ENEMY092", [(26, 24, 26), (110, 70, 44), (220, 176, 60)]),
    "pickup-window": ("pickup-window/battle/ENEMY195", [(130, 132, 138), (70, 100, 150), (220, 206, 170)]),
    "restaurant-dragon": ("restaurant-dragon/battle/ENEMY193", [(24, 22, 24), (180, 30, 30), (230, 190, 70)]),
    "seven": ("seven/battle/ENEMY154", [(50, 70, 170), (190, 40, 40), (240, 240, 240)]),
    "seven-2": ("seven/battle/ENEMY155", [(50, 70, 170), (190, 40, 40), (240, 240, 240)]),
    "seven-3": ("seven/battle/ENEMY156", [(50, 70, 170), (190, 40, 40), (240, 240, 240)]),
    "smog-strangler": ("smog-strangler/battle/ENEMY177", [(90, 70, 46), (226, 190, 60), (240, 150, 60)]),
    "armoire": ("armoire/battle/ENEMY258", [(70, 44, 30), (120, 40, 60), (200, 160, 70)]),
    "armoire-2": ("armoire/battle/ENEMY259", [(70, 44, 30), (120, 40, 60), (200, 160, 70)]),
    "armoire-3": ("armoire/battle/ENEMY260", [(70, 44, 30), (120, 40, 60), (200, 160, 70)]),
    "bookmobile": ("bookmobile/battle/ENEMY299", [(40, 90, 60), (200, 160, 70), (230, 220, 190)]),
    "bookmobile-2": ("bookmobile/battle/ENEMY300", [(40, 90, 60), (200, 160, 70), (230, 220, 190)]),
    "regifted-whatley": ("whatley/battle/ENEMY309", [(190, 40, 40), (230, 190, 80), (236, 222, 190)]),
    "whatley-dds": ("whatley/battle/ENEMY306", [(150, 220, 200), (200, 204, 212), (244, 244, 244)]),
    "whatley-dds-2": ("whatley/battle/ENEMY307", [(150, 220, 200), (200, 204, 212), (244, 244, 244)]),
    "whatley-dds-3": ("whatley/battle/ENEMY308", [(150, 220, 200), (200, 204, 212), (244, 244, 244)]),
    # Bizarro Newman: the three slots only (T219 rebuilds them from nothing, `bizarro_newman`; the palettes are unused)
    "bizarro-newman": ("newman/battle/ENEMY325", [(120, 170, 230), (220, 180, 70), (244, 244, 248)]),
    "bizarro-newman-2": ("newman/battle/ENEMY326", [(120, 170, 230), (220, 180, 70), (244, 244, 248)]),
    "bizarro-newman-3": ("newman/battle/ENEMY327", [(120, 170, 230), (220, 180, 70), (244, 244, 248)]),
    "safer-newman": ("newman/battle/ENEMY331", [(40, 44, 80), (150, 154, 162), (236, 200, 170), (236, 226, 200)]),
    # the Wutai guests' battle forms on their monsters, in the guests' own colours (CA-46)
    "jimmy": ("jimmy/battle/ENEMY178", [(50, 70, 170), (200, 40, 50), (244, 244, 244)]),
    "ping": ("ping/battle/ENEMY179", [(20, 18, 20), (60, 80, 130), (150, 150, 100), (226, 220, 196)]),
    "sid-fields": ("sid-fields/battle/ENEMY180", [(30, 28, 30), (110, 76, 50), (140, 140, 146), (236, 236, 236)]),
    "mr-wilhelm": ("mr-wilhelm/battle/ENEMY181", [(40, 44, 80), (140, 130, 116), (236, 236, 236)]),
    "kramers-father": ("kramers-father/battle/ENEMY182", [(20, 20, 22), (40, 38, 40), (200, 130, 60)]),
})
for _n in AUTO:
    RECIPES[_n] = (lambda n: (lambda: auto(n)))(_n)


# -- signature features on the recoloured bosses (T180) ------------------------------------------

def region(k: Kit, bone: int, above: float | None = None):
    """The bone's geometry (optionally only above a height): centre, min, max (model space)."""
    p = k.pos[(k.bone == bone) & k.keep].reshape(-1, 3)
    if above is not None:
        p = p[p[:, 1] > above]
    return (p.min(0) + p.max(0)) / 2, p.min(0), p.max(0)


def close_talker() -> Kit:
    """CA-41: a big screen face with an enormous eager smile on the sales robot's head."""
    k = auto("close-talker-3000")
    c, lo, hi = region(k, 4)
    z = hi[2] + .02
    w, h = .48, .4                      # FF7's head is a small knob: the screen is the new head
    o = lambda *q: at(k, 4, *q)
    smile = [C(o(c[0] + w * .8 * np.cos(a), c[1] - h * .15 + h * .5 * np.sin(a), z + .06),
               o(c[0] + w * .8 * np.cos(b), c[1] - h * .15 + h * .5 * np.sin(b), z + .08), .045, k=0)
             for a, b in zip(np.radians(np.linspace(200, 340, 8))[:-1], np.radians(np.linspace(200, 340, 8))[1:])]
    k.sculpt(4, [Group("screen", [S.box(o(c[0], c[1], z), (w, h, .06), round_=.04)], (40, 150, 140), 24),
                 Group("glow", [E(o(c[0], c[1], z + .03), (w * .9, h * .85, .03))], (120, 230, 210), 24),
                 Group("smile", smile, (250, 250, 240), 60),
                 Group("eyes", [E(o(c[0] + s_ * w * .4, c[1] + h * .3, z + .07), (.07, .1, .04)) for s_ in (-1, 1)],
                       (20, 40, 40), 24)])
    return k


def pig_man(name: str = "pig-man") -> Kit:
    """CA-43: Whatley's pig man: a pink snout and ears on the creature's head."""
    k = auto(name)
    c0, lo0, hi0 = region(k, 1)
    c, lo, hi = region(k, 1, above=hi0[1] - .55)
    o = lambda *q: at(k, 1, *q)
    nose = (c[0], c[1] - .05, hi[2] + .02)
    k.sculpt(1, [Group("snout", [C(o(nose[0], nose[1], nose[2] - .1), o(nose[0], nose[1], nose[2] + .3), .26, .3, k=0)],
                       (240, 160, 170), 30),
                 Group("nostrils", [S.ball(o(nose[0] + s_ * .11, nose[1], nose[2] + .58), .07) for s_ in (-1, 1)],
                       (120, 50, 60), 12),
                 Group("ears", [E(o(c[0] + s_ * (hi[0] - lo[0]) * .38, hi[1] + .1, c[2]), (.2, .32, .07), rot=(0, 0, s_ * 30))
                                for s_ in (-1, 1)], (236, 150, 160), 20),
                 Group("wristband", [S.ball(o(c0[0], c0[1], hi0[2]), .001)], (250, 250, 250), 4)])
    return k


def lopper() -> Kit:
    """CA-42: the sewer heap: glossy black trash bags piled on the monster's back."""
    k = auto("lopper")
    c, lo, hi = region(k, 3)
    o = lambda *q: at(k, 3, *q)
    rng = np.random.default_rng(42)
    bags = [E(o(c[0] + rng.uniform(-.8, .8), hi[1] - .1 + rng.uniform(0, .5), c[2] + rng.uniform(-1.2, .3)),
              (rng.uniform(.35, .55), rng.uniform(.3, .45), rng.uniform(.35, .55)), k=.04) for _ in range(9)]
    ties = [S.ball(o(b.args["c"][0] + k.ref.joint(3)[0], 0, 0), .001) for b in bags[:0]]
    k.sculpt(3, [Group("bags", bags, (28, 30, 32), 120)] + ([Group("ties", ties, (200, 180, 60), 4)] if ties else []))
    return k


def photo_board(name: str = "lobby-photo-board") -> Kit:
    """CA-43: the lobby photo board: a cork panel on its front pinned with tenant photos."""
    k = auto(name)
    c, lo, hi = region(k, 1)
    o = lambda *q: at(k, 1, *q)
    z = hi[2] + .02
    w, h = (hi[0] - lo[0]) * .35, (hi[1] - lo[1]) * .25
    cy = c[1] + h * .4
    photos, faces, hair = [], [], []
    rng = np.random.default_rng(7)
    for i in range(4):
        for j in range(3):
            px, py = c[0] - w * .75 + i * w * .5, cy - h * .6 + j * h * .6
            photos.append(S.box(o(px, py, z + .05), (w * .2, h * .24, .02)))
            faces.append(S.ball(o(px, py - h * .03, z + .08), min(w, h) * .09))
            hair.append(E(o(px, py + h * .08, z + .08), (min(w, h) * .1, min(w, h) * .05, .03)))
    k.sculpt(1, [Group("cork", [S.box(o(c[0], cy, z), (w, h, .04), round_=.02)], (176, 130, 80), 12),
                 Group("photos", photos, (240, 236, 226), 12 * 12),
                 Group("faces", faces, (230, 176, 140), 12 * 10),
                 Group("hair", hair, (70, 50, 40), 12 * 8)])
    return k


def bottle_truck() -> Kit:
    """CA-44: the deposit truck: rows of green bottles stacked in its open back."""
    k = auto("bottle-deposit-truck")
    c, lo, hi = region(k, 2)
    o = lambda *q: at(k, 2, *q)
    bottles, caps = [], []
    for i in range(5):
        for j in range(3):
            x, zz = lo[0] + (hi[0] - lo[0]) * (.15 + .175 * i), lo[2] + (hi[2] - lo[2]) * (.12 + .12 * j)
            bottles.append(C(o(x, hi[1] - .05, zz), o(x, hi[1] + .5, zz), .14, .1, k=0))
            caps.append(S.ball(o(x, hi[1] + .66, zz), .07))
    k.sculpt(2, [Group("bottles", bottles, (60, 190, 100), 15 * 12),
                 Group("caps", caps, (240, 240, 230), 15 * 4),
                 Group("crate", [S.box(o(c[0], hi[1] - .1, lo[2] + (hi[2] - lo[2]) * .24), ((hi[0] - lo[0]) * .45, .08,
                                                                                         (hi[2] - lo[2]) * .2))],
                       (150, 110, 60), 12)])
    return k


RECIPES.update({"close-talker-3000": close_talker, "pig-man": pig_man, "lopper": lopper,
                "lobby-photo-board": photo_board, "bottle-deposit-truck": bottle_truck})



# -- T181: the remaining briefs' props ----------------------------------------------------------

def ring(c, r: float, n: int, size, plane: str = "xz", phase: float = 0.0):
    """n points on a circle of radius r around c (in the xz or xy plane): balls or ellipsoids."""
    out = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False) + phase:
        d = (np.cos(a) * r, 0, np.sin(a) * r) if plane == "xz" else (np.cos(a) * r, np.sin(a) * r, 0)
        out.append(np.array(c, float) + d)
    return out


def jack_klompus() -> Kit:
    """CA-46: Jack on the Materia Keeper: a pastel sun visor and slicked grey hair on the head,
    a white belt, the astronaut pen in a claw."""
    k = auto("jack-klompus")
    o = lambda *q: at(k, 4, *q)
    k.sculpt(4, [Group("hair", [E(o(0, 3.2, .45), (.6, .3, .8))], (176, 176, 182), 40),
                 Group("visor", [E(o(0, 3.42, .65), (.66, .12, .7)), E(o(0, 3.4, 1.6), (.62, .05, .75), rot=(-8, 0, 0))],
                       (150, 220, 190), 40)])
    c2, lo2, hi2 = region(k, 2)
    o2 = lambda *q: at(k, 2, *q)
    k.sculpt(2, [Group("belt", [E(o2(c2[0], c2[1] - .15, c2[2]), (hi2[0] - c2[0] + .08, .14, hi2[2] - c2[2] + .08))],
                       (244, 244, 240), 24)])
    tip = region(k, 9)[0]
    q = lambda *v: at(k, 9, *v)
    k.sculpt(9, [Group("pen", [C(q(tip[0], tip[1] + .2, tip[2] - .1), q(tip[0] + .1, tip[1] + 2.2, tip[2] + .6), .13, .1, k=0)],
                       (210, 214, 224), 16),
                 Group("pen tip", [C(q(tip[0] + .1, tip[1] + 2.2, tip[2] + .6), q(tip[0] + .12, tip[1] + 2.55, tip[2] + .72), .09, .02, k=0)],
                       (40, 40, 50), 8)])
    return k


def lesser_babka(name: str = "lesser-babka") -> Kit:
    """CA-46: the ghostly cinnamon loaf: a crumb halo over its head, a cinnamon swirl in the
    crust, pale glaze dripping from the crown."""
    k = auto(name)
    c, lo, hi = region(k, 2)
    o = lambda *q: at(k, 2, *q)
    halo = [S.ball(o(*p), .13) for p in ring((c[0], hi[1] + .55, c[2]), .85, 12, None)]
    glaze = [E(o(c[0] + x, hi[1] - .05, c[2] + z), (.28, .12, .28)) for x, z in ((-.4, .2), (.35, .3), (0, -.3), (0, .5))]
    k.sculpt(2, [Group("halo", halo, (200, 140, 70), 12 * 8), Group("glaze", glaze, (246, 236, 214), 40)])
    c1, lo1, hi1 = region(k, 1)
    o1 = lambda *q: at(k, 1, *q)
    t = np.linspace(0, 3.2 * np.pi, 13)
    pts = [(c1[0] + .15 * a * np.cos(a), c1[1] + .15 * a * np.sin(a), hi1[2] - .02) for a in t]
    swirl = [C(o1(*a), o1(*b), .09, k=0) for a, b in zip(pts[:-1], pts[1:])]
    k.sculpt(1, [Group("swirl", swirl, (110, 56, 30), 12 * 8)])
    return k


def low_high_talker(name: str = "low-high-talker") -> Kit:
    """CA-46: the Low Talker's frilly puffy collar on one neck, the High Talker's shrieking open
    mouth on the other head."""
    k = auto(name)
    k.paint(k.keep, (178, 178, 186), floor=.5)                      # a neutral grey body
    k.paint(k.bones(23, 24, 25, 26, 27, 28), (200, 186, 236), floor=.55)   # the Low Talker: pale lavender
    k.paint(k.bones(10, 11, 12, 13, 14, 15), (236, 70, 150), floor=.5)     # the High Talker: hot pink
    c, lo, hi = region(k, 24)
    o = lambda *q: at(k, 24, *q)
    frill = [E(o(*p), (.24, .16, .24)) for p in ring(c, .42, 10, None)]
    k.sculpt(24, [Group("collar", frill, (250, 248, 252), 10 * 10)])
    c2, lo2, hi2 = region(k, 13)
    o2 = lambda *q: at(k, 13, *q)
    k.sculpt(13, [Group("mouth", [E(o2(c2[0], c2[1] - .05, hi2[2] - .02), (.17, .2, .08))], (70, 10, 30), 16),
                  Group("teeth", [E(o2(c2[0], c2[1] + .14, hi2[2] + .02), (.14, .035, .04)),
                                  E(o2(c2[0], c2[1] - .24, hi2[2] + .02), (.12, .03, .04))], (250, 250, 244), 16)])
    return k


def oil_bladder(name: str = "oil-bladder") -> Kit:
    """CA-46: the rubber oil bladder: the great sac oily black, a valve and handwheel on top,
    rubber patches, a gold Kramerica stencil plate."""
    k = auto(name)
    sac = k.bones(40, 41, 42, 43, 44, 45, 46)
    k.paint(sac, (34, 32, 34), floor=.45)
    k.paint(k.keep & ~sac, (110, 72, 46), floor=.5)
    c, lo, hi = region(k, 43)
    o = lambda *q: at(k, 43, *q)
    top = (c[0], hi[1] - .1, c[2])
    wheel = [S.ball(o(*p), .1) for p in ring((top[0], top[1] + .9, top[2]), .45, 8, None)]
    k.sculpt(43, [Group("valve", [C(o(*top), o(top[0], top[1] + .9, top[2]), .2, k=0)], (150, 150, 156), 16),
                  Group("wheel", wheel + [S.ball(o(top[0], top[1] + .9, top[2]), .12)], (200, 40, 30), 8 * 8),
                  Group("stencil", [S.box(o(hi[0] + .02, c[1], c[2]), (.04, .35, .8), round_=.02)], (226, 180, 60), 12),
                  Group("patch", [S.box(o(lo[0] - .02, c[1] + .2, c[2] + .3), (.04, .4, .4), rot=(12, 0, 0), round_=.03)],
                        (120, 80, 50), 12)])
    c2, lo2, hi2 = region(k, 44)
    o2 = lambda *q: at(k, 44, *q)
    k.sculpt(44, [Group("patches", [S.box(o2(c2[0] + x, c2[1] + y, c2[2]), (.04, .35, .38), rot=(0, 0, r), round_=.03)
                                    for x, y, r in ((hi2[0] - c2[0] - .05, .2, 10), (lo2[0] - c2[0] + .05, -.2, -15))],
                        (120, 80, 50), 24)])
    return k


def pickup_window() -> Kit:
    """CA-46: the post-office counter wall: a roll-down shutter, a beige counter ledge, a service
    bell, a ticket dispenser and a 'window closed' plaque."""
    k = auto("pickup-window")
    c, lo, hi = region(k, 1)
    o = lambda *q: at(k, 1, *q)
    z = hi[2]
    ribs = [S.box(o(-5.0, y, z + .12), (2.2, .1, .08)) for y in np.arange(3.6, 7.4, .32)]
    k.sculpt(1, [Group("shutter", [S.box(o(-5.0, 5.5, z + .05), (2.4, 2.1, .06))] + ribs, (150, 154, 160), 60),
                 Group("counter", [S.box(o(0, 3.2, z + .5), (7.6, .14, .55), round_=.04)], (226, 210, 176), 20),
                 Group("bell", [E(o(5.0, 3.5, z + .6), (.32, .22, .32)), S.ball(o(5.0, 3.78, z + .6), .07)], (230, 190, 60), 24),
                 Group("dispenser", [S.box(o(6.6, 4.6, z + .2), (.4, .55, .25), round_=.06)], (200, 40, 40), 12),
                 Group("plaque", [S.box(o(-5.0, 2.7, z + 1.1), (1.0, .28, .04))], (244, 244, 236), 12)])
    return k


def restaurant_dragon() -> Kit:
    """CA-46: the lacquered decor dragon: gold menu tassels hanging from its heads' whiskers,
    a host's podium before it."""
    k = auto("restaurant-dragon")
    for b in (5, 15, 21):
        c, lo, hi = region(k, b)
        o = lambda *q, b=b: at(k, b, *q)
        tassels = [C(o(c[0] + s_ * .25, lo[1] + .05, hi[2] - .15), o(c[0] + s_ * .3, lo[1] - .6, hi[2] - .1), .05, k=0)
                   for s_ in (-1, 1)]
        ends = [S.ball(o(c[0] + s_ * .3, lo[1] - .68, hi[2] - .1), .11) for s_ in (-1, 1)]
        k.sculpt(b, [Group("tassels", tassels, (236, 196, 70), 16), Group("tassel ends", ends, (200, 30, 30), 16)])
    o = lambda *q: at(k, 1, *q)
    k.sculpt(1, [Group("podium", [S.box(o(2.4, .7, 2.6), (.45, .7, .35), round_=.05)], (60, 30, 24), 12),
                 Group("podium top", [S.box(o(2.4, 1.45, 2.65), (.55, .06, .45), rot=(-15, 0, 0))], (230, 190, 70), 12),
                 Group("menu", [S.box(o(2.4, 1.53, 2.7), (.3, .02, .22), rot=(-15, 0, 0))], (244, 236, 214), 8)])
    return k


RECIPES.update({"jack-klompus": jack_klompus, "lesser-babka": lesser_babka, "low-high-talker": low_high_talker,
                "oil-bladder": oil_bladder, "pickup-window": pickup_window, "restaurant-dragon": restaurant_dragon})


def front(k: Kit, bone: int, x: float, y: float, r: float = .3, back: bool = False) -> float:
    """The z of the bone's surface facing the camera (+z, or -z with back) near (x, y)."""
    p = k.pos[(k.bone == bone) & k.keep].reshape(-1, 3)
    near = p[(np.abs(p[:, 0] - x) < r) & (np.abs(p[:, 1] - y) < r)]
    near = p if len(near) == 0 else near
    return float(near[:, 2].min() if back else near[:, 2].max())


def seven(name: str = "seven", bone: int = 1) -> Kit:
    """CA-46: the numbered experiment: a big white 7 on the jersey front (each form, each half)."""
    k = auto(name)
    c, lo, hi = region(k, bone)
    x0, y0 = c[0] + .2, c[1] + .4
    z = front(k, bone, x0, y0, .6) + .1
    o = lambda *q: at(k, bone, *q)
    seg = [C(o(x0 - .45, y0 + .5, z), o(x0 + .45, y0 + .5, z), .13, k=0),
           C(o(x0 + .45, y0 + .5, z), o(x0 - .1, y0 - .7, z), .13, k=0)]
    k.sculpt(bone, [Group("seven", seg, (246, 246, 246), 40)])
    return k


def smog_strangler() -> Kit:
    """CA-46: the smog over Rapps's shape: brown-yellow cloud puffs round the body, two long
    grasping arms of smoke, streetlights glowing through."""
    k = auto("smog-strangler")
    c, lo, hi = region(k, 2)
    o = lambda *q: at(k, 2, *q)
    rng = np.random.default_rng(3)
    puffs = [E(o(c[0] + rng.uniform(-1.1, 1.1), c[1] + rng.uniform(-1.0, .9), c[2] + rng.uniform(-.6, .6)),
               rng.uniform(.4, .65, 3), k=.08) for _ in range(9)]
    arms, hands = [], []
    for s_ in (-1, 1):
        a, b, e = (c[0] + s_ * .6, c[1] + .2, c[2] + .3), (c[0] + s_ * 1.4, c[1] - .3, c[2] + 1.6), (c[0] + s_ * 1.0, c[1] - .6, c[2] + 2.9)
        arms += [C(o(*a), o(*b), .32, .24, k=.05), C(o(*b), o(*e), .24, .18, k=.05)]
        hands += [C(o(*e), o(e[0] + s_ * f * .25, e[1] - .2 + abs(f) * .05, e[2] + .55), .08, .05, k=.02) for f in (-1, 0, 1)]
    lamps = [S.ball(o(c[0] + x, c[1] + y, c[2] + .75), .14) for x, y in ((-.7, .3), (.6, -.4), (.1, .7))]
    k.sculpt(2, [Group("smog", puffs, (150, 120, 60), 9 * 24), Group("smoke arms", arms + hands, (186, 156, 70), 120),
                 Group("lamps", lamps, (255, 170, 60), 30)])
    return k


def armoire() -> Kit:
    """CA-47: a huge walnut armoire on the mechanical legs: carved doors, brass handles, a crown."""
    k = auto("armoire")
    c, lo, hi = region(k, 5)
    o = lambda *q: at(k, 5, *q)
    w, h, d = .95, 1.25, .75
    cy = c[1] + .1
    zf = c[2] + d
    k.sculpt(5, [Group("cabinet", [S.box(o(c[0], cy, c[2]), (w, h, d), round_=.04)], (86, 52, 32), 24),
                 Group("doors", [S.box(o(c[0] + s_ * w * .48, cy - .05, zf + .02), (w * .44, h * .86, .04), round_=.02) for s_ in (-1, 1)],
                       (120, 74, 44), 24),
                 Group("crown", [S.box(o(c[0], cy + h + .1, c[2]), (w + .12, .12, d + .1), round_=.03),
                                 E(o(c[0], cy + h + .3, zf - .1), (.35, .2, .08))], (70, 42, 26), 24),
                 Group("handles", [S.ball(o(c[0] + s_ * .14, cy, zf + .1), .07) for s_ in (-1, 1)] +
                                  [S.ball(o(c[0] + s_ * w * .48, cy + h * .62, zf + .08), .09) for s_ in (-1, 1)],
                       (226, 186, 80), 4 * 12)])
    return k


def bookmobile(name: str = "bookmobile") -> Kit:
    """CA-47: the library bookmobile on Proud Clod's legs: shelves of spines along the flanks,
    a returns slot and Bookman's badge on the cab, a date stamp for a fist."""
    k = auto(name)
    c, lo, hi = region(k, 2)
    o = lambda *q: at(k, 2, *q)
    rng = np.random.default_rng(5)
    spines = {0: [], 1: [], 2: []}
    for s_ in (-1, 1):
        x = (hi[0] if s_ > 0 else lo[0]) + s_ * .02
        for row, y in enumerate((c[1] - .9, c[1] + .5)):
            for i in range(8):
                zz = lo[2] + .35 + i * (hi[2] - lo[2] - .7) / 7
                hh = rng.uniform(.45, .6)
                spines[rng.integers(3)].append(S.box(o(x, y + hh - .6, zz), (.12, hh, .17)))
    shelves = [S.box(o((hi[0] if s_ > 0 else lo[0]) + s_ * .02, y, c[2]), (.18, .06, (hi[2] - lo[2]) / 2))
               for s_ in (-1, 1) for y in (c[1] - 1.55, c[1] - .15, c[1] + 1.25)]
    k.sculpt(2, [Group("shelves", shelves, (200, 170, 110), 6 * 12)] +
             [Group(f"spines {i}", spines[i], col, len(spines[i]) * 12)
              for i, col in enumerate(((150, 40, 40), (40, 70, 140), (226, 214, 180)))])
    c3, lo3, hi3 = region(k, 3)
    o3 = lambda *q: at(k, 3, *q)
    k.sculpt(3, [Group("returns slot", [S.box(o3(c3[0], c3[1] - .3, hi3[2] + .02), (.75, .12, .05))], (20, 20, 22), 12),
                 Group("badge", [E(o3(c3[0] + .7, c3[1] + .45, hi3[2] + .02), (.24, .24, .05))], (226, 186, 80), 16)])
    c9, lo9, hi9 = region(k, 9)
    o9 = lambda *q: at(k, 9, *q)
    k.sculpt(9, [Group("stamp", [S.box(o9(c9[0], lo9[1] + .3, c9[2]), (.8, .35, .8), round_=.06)], (60, 60, 64), 12),
                 Group("stamp pad", [S.box(o9(c9[0], lo9[1] - .08, c9[2]), (.72, .08, .72))], (140, 30, 40), 12)])
    return k


def regifted_whatley() -> Kit:
    """CA-47: Whatley wrapped up as a regift: a ribbon round the chest, a bow, a gift tag."""
    k = auto("regifted-whatley")
    c, lo, hi = region(k, 2)
    o = lambda *q: at(k, 2, *q)
    zf = hi[2] + .01
    k.sculpt(2, [Group("ribbon", [S.box(o(c[0], c[1] - .05, c[2] + .05), (hi[0] - c[0] + .02, .035, hi[2] - c[2] + .03)),
                                  S.box(o(c[0], c[1], zf), (.035, (hi[1] - lo[1]) / 2, .02))], (200, 30, 40), 24),
                 Group("bow", [E(o(c[0] + s_ * .09, c[1] + .12, zf + .03), (.09, .05, .03), rot=(0, 0, s_ * 25)) for s_ in (-1, 1)] +
                       [S.ball(o(c[0], c[1] + .12, zf + .04), .035)], (220, 40, 50), 30),
                 Group("tag", [S.box(o(c[0] + .16, c[1] - .12, zf + .02), (.05, .07, .01), rot=(0, 0, 20))], (246, 236, 210), 8)])
    return k


def whatley_dds() -> Kit:
    """CA-47: Whatley fused with the dentist's chair: the chair lamp on its arm overhead,
    the dazzling smile."""
    k = auto("whatley-dds")
    c, lo, hi = region(k, 4)
    o = lambda *q: at(k, 4, *q)
    base, elbow, lamp = (c[0] - .4, hi[1] - .1, c[2] - .5), (c[0] - .6, hi[1] + 2.1, c[2] - .3), (c[0] + .2, hi[1] + 2.4, c[2] + .9)
    k.sculpt(4, [Group("lamp arm", [C(o(*base), o(*elbow), .1, k=0), C(o(*elbow), o(*lamp), .08, k=0)], (200, 204, 212), 24),
                 Group("lamp", [E(o(*lamp), (.45, .16, .3), rot=(20, 0, 0))], (150, 220, 200), 16),
                 Group("lamp light", [E(o(lamp[0], lamp[1] - .12, lamp[2] + .05), (.36, .06, .22), rot=(20, 0, 0))], (255, 250, 220), 12)])
    c11, lo11, hi11 = region(k, 11)
    o11 = lambda *q: at(k, 11, *q)
    k.sculpt(11, [Group("smile", [E(o11(c11[0], c11[1] - .1, hi11[2] - .05), (.22, .06, .06))], (252, 252, 252), 16)])
    return k


# -- T219: Bizarro Newman rebuilt bone by bone ---------------------------------------------------
# Mikola: "bizarro newman also needs to be totally redone, its just sephiroth with a palette swap".
# Nothing of Bizarro Sephiroth's geometry is kept: only its skeleton and clips. Every part is a
# loft (rings of corners, FF7's own way of building a body) coloured row by row; faces, buttons
# and emblems are cut into a loft's quad (`_panel`, `_bands`) instead of floating over it, so the
# PS1's ordering table cannot draw the skin over them.

BZ_SKY, BZ_PLACKET, BZ_WHITE, BZ_GOLD = (77, 109, 156), (121, 148, 177), (227, 219, 197), (209, 165, 94)
BZ_SKIN, BZ_BLUSH, BZ_HAIR, BZ_NAVY = (262, 204, 164), (268, 172, 150), (78, 46, 30), (40, 52, 110)
BZ_CANVAS, BZ_CANVAS2, BZ_STRIPE, BZ_RED = (250, 238, 206), (214, 200, 168), (96, 150, 232), (236, 56, 64)
BZ_PAPER, BZ_PAPER2, BZ_FLAP, BZ_BOX, BZ_TAPE = (300, 300, 292), (262, 262, 252), (176, 212, 255), (196, 140, 84), (250, 232, 180)
BZ_DARK = (34, 30, 40)


def _cols(front: float, n: int) -> np.ndarray:
    """n column edges round a loft (degrees; 90 faces the front): one column of 2 x `front`
    degrees centred on the front, the rest even."""
    step = (360 - 2 * front) / (n - 1)
    return np.array([90 - front] + [90 + front + i * step for i in range(n - 1)])


def _orient(tris: np.ndarray, inside) -> np.ndarray:
    """Wind each triangle to face away from `inside`; drop the empty ones."""
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = (n * (tris.mean(1) - np.asarray(inside, float))).sum(1) < 0
    tris = np.where(flip[:, None, None], tris[:, [0, 2, 1]], tris)
    return tris, np.linalg.norm(n, axis=1) > 1e-7


def _loft(rings, angles, colour, panels=None, lump=None):
    """A lofted skin. rings: [(centre, ru, rv[, U, V])], each ring's corners at
    centre + ru cos(a) U + rv sin(a) V for the column edges `angles` (U, V default x, z; a ring
    of radius 0 closes an end); colour(row, col) is a quad's colour; panels {(row, col): f}
    replace a quad by f(bottom-left, bottom-right, top-right, top-left) -> (triangles, colours).
    Returns (triangles, colours, corner grid)."""
    a = np.radians(np.asarray(angles, float))
    n = len(a)
    V, cen, rad = [], [], []
    for i, ring in enumerate(rings):
        c = np.asarray(ring[0], float)
        U = np.asarray(ring[3], float) if len(ring) > 3 else np.array([1.0, 0, 0])
        W = np.asarray(ring[4], float) if len(ring) > 4 else np.array([0, 0, 1.0])
        m = np.ones(n) if lump is None else lump[i]
        V.append(c + (ring[1] * np.cos(a) * m)[:, None] * U + (ring[2] * np.sin(a) * m)[:, None] * W)
        cen.append(c)
        rad.append(max(ring[1], ring[2]))
    V, cen = np.array(V), np.array(cen)
    core = cen[np.array(rad) > 0].mean(0)
    tris, cols = [], []
    for i in range(len(rings) - 1):
        inside = core if min(rad[i], rad[i + 1]) == 0 else (cen[i] + cen[i + 1]) / 2
        lo, hi = (i, i + 1) if cen[i][1] <= cen[i + 1][1] else (i + 1, i)
        for j in range(n):
            j1 = (j + 1) % n
            quad = (V[lo, j1], V[lo, j], V[hi, j], V[hi, j1])
            if panels and (i, j) in panels:
                t, c = panels[(i, j)](quad)
            else:
                t = np.array([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]])
                c = np.tile(np.asarray(colour(i, j), float), (2, 1))
            t, ok = _orient(t, inside)
            tris.append(t[ok])
            cols.append(np.asarray(c, float)[ok])
    return np.concatenate(tris), np.concatenate(cols), V


def _zip(a: list, b: list) -> list:
    """Triangles between two loops round the origin (2D corners in rising angle), outer `a`, inner
    `b`: from their closest pair of corners, step along whichever loop gives a triangle the right
    way round, the shorter new edge when both do."""
    a, b = [np.asarray(p, float) for p in a], [np.asarray(p, float) for p in b]
    i0, j0 = min(((i, j) for i in range(len(a)) for j in range(len(b))), key=lambda ij: np.linalg.norm(a[ij[0]] - b[ij[1]]))
    a, b = a[i0:] + a[:i0], b[j0:] + b[:j0]
    na, nb = len(a), len(b)
    up = lambda t: (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] > 1e-12
    i = j = 0
    out = []
    while i < na or j < nb:
        ta = (a[i % na], a[(i + 1) % na], b[j % nb]) if i < na else None
        tb = (a[i % na], b[(j + 1) % nb], b[j % nb]) if j < nb else None
        if ta is not None and tb is not None and up(ta) == up(tb):
            step_a = np.linalg.norm(ta[1] - ta[2]) <= np.linalg.norm(tb[0] - tb[1])
        else:
            step_a = tb is None or (ta is not None and up(ta))
        out.append(ta if step_a else tb)
        i, j = i + step_a, j + (not step_a)
    return out


def _circ(r: float, n: int, ry: float | None = None, at=(0.0, 0.0)) -> list:
    return [(at[0] + r * np.cos(t), at[1] + (r if ry is None else ry) * np.sin(t))
            for t in np.radians(-180 + (np.arange(n) + .5) * 360 / n)]


def _rect(w: float, h: float) -> list:
    return [(-w, -h), (w, -h), (w, h), (-w, h)]


def _heart(r: float, n: int = 12) -> list:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.c_[16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t) + 2.5] * r / 16
    return [tuple(q) for q in p[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]]


def _panel(loops: list, base):
    """An emblem cut into a loft quad: nested loops [(corners in metres from the quad's middle,
    x right, y up, in rising angle; the colour inside it)], outermost first; `base` fills the
    rest of the quad. The innermost loop is a fan (one colour, or one per wedge)."""
    def f(quad):
        A, B, C, D = quad
        w = (np.linalg.norm(B - A) + np.linalg.norm(C - D)) / 2
        h = (np.linalg.norm(D - A) + np.linalg.norm(C - B)) / 2

        def to3(p):
            u, v = .5 + p[0] / w, .5 + p[1] / h
            return A * (1 - u) * (1 - v) + B * u * (1 - v) + C * u * v + D * (1 - u) * v
        tris, cols = [], []
        prev, pc = _rect(w / 2, h / 2), base
        if np.abs(np.array(loops[0][0])).max(0)[0] >= w / 2 or np.abs(np.array(loops[0][0])).max(0)[1] >= h / 2:
            raise ValueError(f"panel loop does not fit its {w:.2f} x {h:.2f} quad")
        for pts, col in loops:
            for t in _zip(prev, pts):
                tris.append([to3(p) for p in t])
                cols.append(pc)
            prev, pc = pts, col
        for i in range(len(prev)):
            tris.append([to3((0, 0)), to3(prev[i]), to3(prev[(i + 1) % len(prev)])])
            cols.append(pc[i] if isinstance(pc, list) else pc)
        return np.array(tris), np.array(cols, float)
    return f


def _bands(left: list, right: list, colours: list):
    """A loft quad cut into bands across it: `left` and `right` are the cuts down its two sides
    (0 top to 1 bottom, starting 0 and ending 1), `colours` one per band (a mouth: skin, teeth, lip, skin)."""
    def f(quad):
        A, B, C, D = quad
        L = [D + (A - D) * t for t in left]
        R = [C + (B - C) * t for t in right]
        tris, cols = [], []
        for i, col in enumerate(colours):
            tris += [[L[i], R[i], R[i + 1]], [L[i], R[i + 1], L[i + 1]]]
            cols += [col, col]
        return np.array(tris), np.array(cols, float)
    return f


def _orb(c, r, n: int = 6, lats=(-45.0, 45.0), colour=BZ_WHITE, axes=None):
    """A low-poly ball (an octahedron with lats=(0,), n=4)."""
    c, r = np.asarray(c, float), np.broadcast_to(np.asarray(r, float), (3,))
    X, Y, Z = np.eye(3) if axes is None else np.asarray(axes, float)
    rings = [(c - Y * r[1], 0, 0, X, Z)] + \
            [(c + Y * r[1] * np.sin(np.radians(t)), r[0] * np.cos(np.radians(t)), r[2] * np.cos(np.radians(t)), X, Z) for t in lats] + \
            [(c + Y * r[1], 0, 0, X, Z)]
    t, col, _ = _loft(rings, np.arange(n) * 360 / n + 180 / n, lambda i, j: colour)
    return t, col


def _slab(c, half, colours, rot=(0, 0, 0), front=None):
    """A box as a loft along its x: `colours` are bands along x (a parcel: box, tape, box), each
    (width share, colour); the two ends take the first and last colour. `front`: a `_panel` for
    the first band's +z face (its x is the box's y, its y the box's x)."""
    c, half = np.asarray(c, float), np.asarray(half, float)
    X, Y, Z = S._rot(rot).T
    edges = np.cumsum([0] + [w for w, _ in colours])
    edges = edges / edges[-1] * 2 - 1
    rings = [(c + X * half[0] * edges[0], 0, 0, Y, Z)] + \
            [(c + X * half[0] * e, half[1] * 2 ** .5, half[2] * 2 ** .5, Y, Z) for e in edges] + \
            [(c + X * half[0] * edges[-1], 0, 0, Y, Z)]
    cs = [colours[0][1]] + [col for _, col in colours] + [colours[-1][1]]
    t, col, _ = _loft(rings, (45, 135, 225, 315), lambda i, j: cs[i], {(1, 0): front} if front else None)
    return t, col


def _tube(path, radii, n: int, colours):
    """A bent tube (an arm): rings square to the path, one colour per row."""
    path = np.asarray(path, float)
    d = np.gradient(path, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    U = np.cross(d[0], [0, 0, 1.0] if abs(d[0][2]) < .9 else [1.0, 0, 0])
    rings = []
    for p, t, r in zip(path, d, radii):
        U = U - (U @ t) * t
        U /= np.linalg.norm(U)
        rings.append((p, r, r, U, np.cross(t, U)))
    t, col, _ = _loft(rings, np.arange(n) * 360 / n, lambda i, j: colours[i])
    return t, col


def _envelope(c, u, v, flap=BZ_FLAP, paper=BZ_PAPER, fold=BZ_PAPER2):
    """A letter, seen from both sides: the rectangle c +- u +- v as four triangles meeting in the
    middle, the one along +v the flap."""
    c, u, v = (np.asarray(x, float) for x in (c, u, v))
    q = [c - u - v, c + u - v, c + u + v, c - u + v]
    t = np.array([[q[i], q[(i + 1) % 4], c] for i in range(4)])
    col = np.array([fold, paper, flap, paper], float)
    return np.concatenate([t, t[:, [0, 2, 1]]]), np.concatenate([col, col])


BZ_FORMS = {"bizarro-newman": "polite", "bizarro-newman-2": "kind", "bizarro-newman-3": "punctual"}


def postal_kit(asset):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
    from newman_native import PostalKit
    return kit(asset, PostalKit)


def flight_feather(root, tip, half_width, colours, sweep=0.):
    """A closed, ridged flight feather. Its long facets read from both sides on PS1."""
    root, tip, w = (np.asarray(v, float) for v in (root, tip, half_width))
    span = tip-root
    normal = np.cross(w, span)
    normal *= np.linalg.norm(w) * .28 / np.linalg.norm(normal)
    shoulder = root + .36*span
    ridge = shoulder + normal
    underside = shoulder - normal
    left = shoulder - w + sweep*span
    right = shoulder + w
    t = np.array([(root, left, ridge), (left, tip, ridge), (tip, right, ridge), (right, root, ridge),
                  (left, root, underside), (tip, left, underside), (right, tip, underside), (root, right, underside)])
    t, keep = _orient(t, shoulder)
    return t[keep], np.array([colours[i] for i in (0,1,2,0,2,0,1,2)])[keep]


def collection_carapace(add):
    """The collection slot is the maw of an armoured, second body under the clerk."""
    steel, shadow, violet = (110, 130, 161), (39, 45, 75), (86, 66, 111)
    ivory, edge, ruby = (218, 203, 166), (163, 131, 83), (184, 47, 66)
    rings = [(-3.69,.12,.18),(-3.10,1.05,1.02),(-2.00,1.76,1.34),(-.58,2.57,1.80),
             (.62,2.84,2.01),(1.40,2.72,1.87),(2.29,2.19,1.47),(2.96,1.30,1.0),(3.22,.32,.34)]
    add(1, _loft([((0,y,-.14),w,d) for y,w,d in rings], _cols(20,12),
                 lambda i,j: steel if i in (2,5) and j in (1,2,10,11) else violet if i%3==0 else shadow)[:2])
    add(1, _slab((0,.84,1.72), (1.37,.37,.16), [(1,(31,21,41))]))
    for sign in (-1,1):
        for i in range(3):
            add(1, flight_feather((sign*(.65+.24*i),.72-.64*i,1.54-.14*i),
                                  (sign*(2.87-.17*i),2.53-1.23*i,.83),
                                  (sign*.34,.30,.14), (steel,shadow,violet), .15))
        add(1, _tube([(sign*1.56,.13,1.70),(sign*1.62,1.08,2.07),(sign*1.28,1.71,2.24)],
                      [.30,.19,.018],6,[edge,ivory]))
        add(1, _orb((sign*.97,1.56,1.48),(.33,.14,.27),6,(0,),ruby))
    add(1, _orb((0,-.30,1.70),(.52,.62,.26),6,(-38,38),edge))
    add(1, _orb((0,-.29,1.88),(.35,.44,.17),6,(0,),ruby))
    add(1, _envelope((0,.61,2.05),(.60,.10,0),(0,.25,.14), BZ_FLAP,ivory,BZ_PAPER2))


def bizarro_newman(name: str = "bizarro-newman") -> Kit:
    """A terrifyingly helpful postal clerk rising from a plated, letter-eating carapace."""
    form = BZ_FORMS[name]
    k = postal_kit(AUTO[name][0])
    k.remove(k.keep)                                   # none of Bizarro Sephiroth's surface stays
    x = k.ref.joint(25) - k.ref.joint(29)              # ENEMY326/327 are ENEMY325 turned about y:
    yaw = np.arctan2(-x[2], x[0])                      # build in ENEMY325's frame (z the front), turn at the end
    R = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    J = lambda b: R.T @ k.ref.joint(b)
    parts: dict[int, list] = {}

    def add(bone, tc):
        parts.setdefault(bone, []).append((np.asarray(tc[0], float), np.asarray(tc[1], float)))

    A12 = _cols(20, 12)
    collection_carapace(add)

    # -- bone 8: the courier: coat, head, cap -----------------------------------------------------
    torso = [(1.3, 0, 0, .3), (1.7, 1.9, 1.7, .3), (2.6, 2.75, 2.5, .38), (3.5, 2.92, 2.72, .5), (3.95, 2.92, 2.72, .5),
             (5.0, 2.8, 2.45, .4), (5.6, 2.5, 2.0, .2), (6.1, 1.7, 1.45, .12), (6.4, .95, .9, .15), (6.45, 0, 0, .15)]
    button = lambda: _panel([(_circ(.2, 6), BZ_GOLD)], BZ_PLACKET)
    letter = [(_rect(.5, .32), [BZ_PAPER2, BZ_PAPER, BZ_GOLD, BZ_PAPER])]

    def coat(i, j):
        if i == 3:
            return BZ_WHITE                                           # the belt
        if i >= 7 or (i == 6 and j == 0):
            return BZ_WHITE                                           # shirt front and neck
        return BZ_PLACKET if j == 0 and i >= 2 else BZ_SKY
    add(8, _loft([((0, y, z), rx, rz) for y, rx, rz, z in torso], A12, coat,
                 {(3, 0): _panel([(_rect(.42, .2), BZ_GOLD), (_rect(.26, .09), BZ_WHITE)], BZ_WHITE),
                  (4, 0): button(), (5, 0): button(), (4, 6): _panel(letter, BZ_SKY)})[:2])
    ca = np.radians(np.linspace(128, 412, 9))                          # the coat's big standing collar, open at the front
    lo = np.c_[1.5 * np.cos(ca), np.full(9, 6.2), .1 + 1.4 * np.sin(ca)]
    hi = np.c_[2.25 * np.cos(ca), 6.95 + .12 * np.abs(np.sin(ca / 2 - np.pi / 4)), .1 + 2.0 * np.sin(ca)]
    outer = np.array([[[lo[i], hi[i], hi[i + 1]], [lo[i], hi[i + 1], lo[i + 1]]] for i in range(8)]).reshape(-1, 3, 3)
    outer, _ = _orient(outer, (0, 6.5, .1))
    add(8, (np.concatenate([outer, outer[:, [0, 2, 1]]]), np.concatenate([np.tile(BZ_SKY, (16, 1)), np.tile(BZ_WHITE, (16, 1))])))
    for s_ in (-1, 1):                                                # a red bow tie
        t, ok = _orient([[(0, 6.26, 1.84), (s_ * .78, 6.26 + a, 1.78 + c), (s_ * .78, 6.26 + b, 1.78 + d)]
                         for a, c, b, d in ((.36, 0, 0, .16), (0, .16, -.36, 0), (-.36, 0, 0, -.1), (0, -.1, .36, 0))] +
                        [[(s_ * .78, 6.26 + .36, 1.78), (s_ * .78, 6.26, 1.94), (s_ * .78, 6.26 - .36, 1.78)]], (s_ * .5, 6.26, 1.8))
        add(8, (t, np.tile(BZ_RED, (len(t), 1))))
    add(8, _orb((0, 6.26, 1.88), (.2, .2, .16), 4, (0,), BZ_RED))

    H = np.array([0, 7.72, .5])                                        # the head: a big round face cut in rings
    k.add_face(8, np.array([0, 6.91, -.48]), [8.8, 8.3, 8.5], R, cheerful=True)
    hd = []
    CA = _cols(20, 12)                                                # the peaked cap
    tip = np.array([0, .12, 1.0])
    cap = [(.64, 1.58, 1.54, 0, 0), (1.04, 1.6, 1.56, 0, 0), (1.45, 2.06, 2.0, .12, 1), (1.66, 1.2, 1.15, .1, 1), (1.72, 0, 0, .1, 1)]
    hd.append(_loft([(H + (0, y, z), rx, rz, (1, 0, 0), tip if t else (0, 0, 1)) for y, rx, rz, z, t in cap], CA,
                    lambda i, j: BZ_GOLD if i == 0 else BZ_SKY,
                    {(1, 0): _panel([([(-.3, -.06), (0, -.19), (.3, -.06), (.3, .16), (-.3, .16)], BZ_GOLD)], BZ_SKY)})[:2])
    va = np.radians(np.linspace(24, 156, 7))                          # its dark peak
    w = .73 * np.sin(np.linspace(0, np.pi, 7)) ** .7
    vi = H + np.c_[1.58 * np.cos(va), np.full(7, .79), 1.54 * np.sin(va)]
    vo = vi + np.c_[np.cos(va) * w, -.18 * w, np.sin(va) * w]
    peak = np.array([[[vi[i], vo[i], vo[i + 1]], [vi[i], vo[i + 1], vi[i + 1]]] for i in range(6)]).reshape(-1, 3, 3)
    peak, ok = _orient(peak, H + (0, -3, 0))
    peak = peak[ok]
    hd.append((np.concatenate([peak, peak[:, [0, 2, 1]]]), np.tile(BZ_NAVY, (2 * len(peak), 1))))
    neck = np.array([0, 6.2, .45])
    for t, c in hd:                                                   # the head a size up: the face is the joke
        add(8, (neck + (t - neck) * [.91,.99,.83] + [0,0,-.30], c))

    # -- bones 10, 12: the arms and what they hold out ----------------------------------------------
    for bone, s_ in ((10, 1), (12, -1)):
        m = np.array([s_, 1, 1])
        p = np.array([(2.55, 6.27, .1), (2.55, 6.15, .1), (2.85, 5.5, .2), (3.4, 4.3, 1.0), (2.55, 4.3, 2.9)]) * m
        d = (p[4] - p[3]) / np.linalg.norm(p[4] - p[3])
        path = list(p) + [p[4] + d * .04, p[4] + d * .3, p[4] + d * .32]
        add(bone, _tube(path, [0, .5, .88, .7, .5, .6, .6, 0], 7, [BZ_GOLD, BZ_GOLD, BZ_SKY, BZ_SKY, BZ_WHITE, BZ_GOLD, BZ_GOLD]))
        plate = np.array([2.78, 5.90, .14]) * m
        add(bone, _orb(plate, (.91, .53, .85), 8, (-32, 22), (107, 118, 148)))
        add(bone, flight_feather(plate + [0, .23, .22], plate + m * [1.37, .48, -.72],
                                m * [.15, .29, .23], (BZ_GOLD, (145, 149, 167), (71, 56, 90))))
        add(bone, _orb(p[4] + d * .62, (.5, .42, .52), 6, (-45, 45), BZ_WHITE))
    hr, hl = np.array([2.3, 4.4, 3.45]), np.array([-2.3, 4.4, 3.45])    # the palms
    if form == "polite":
        add(10, _slab(hr + (0, .62, .15), (.82, .56, .66), [(5, BZ_BOX), (2, BZ_TAPE), (5, BZ_BOX)]))       # a parcel to sign for
        # The "polite" clerk offers a deli number dispenser to the only customer.
        add(12, _orb(hl + (0, .82, .26), (.94, .91, .65), 8, (-40, 15, 53), BZ_RED))
        add(12, _slab(hl + (0, .58, .82), (.62, .13, .12), [(1, BZ_DARK)]))
        for y, z, angle in ((.37, 1.08, -44), (-.04, 1.23, 10), (-.48, 1.15, 25)):
            add(12, _slab(hl + (0, y, z), (.34, .25, .035), [(1, BZ_PAPER)], (angle, 0, 0)))
        add(12, _slab(hl + (0, -.43, 1.24), (.19, .055, .04), [(1, BZ_RED)]))
    elif form == "kind":
        wrap = (255, 206, 92)
        add(10, _slab(hr + (0, .62, .15), (.8, .56, .66), [(5, wrap), (2, BZ_RED), (5, wrap)]))              # a gift, with a bow
        for s_ in (-1, 1):
            add(10, _orb(hr + (s_ * .34, 1.36, .15), (.36, .22, .24), 4, (0,), BZ_RED))
        add(12, _loft([(hl + (0, -.3, .2), 0, 0), (hl + (0, -.25, .2), .16, .16), (hl + (0, 1.3, .5), .8, .8),
                       (hl + (0, 1.3, .5), 0, 0)], np.arange(6) * 60, lambda i, j: BZ_PAPER if i < 2 else (70, 150, 80))[:2])   # flowers
        for (fx, fy, fz), col in zip(((-.46, 1.5, .4), (.46, 1.52, .44), (0, 1.56, .86), (.02, 1.6, .12), (-.02, 1.92, .5)),
                                     (BZ_RED, (255, 214, 80), (255, 150, 190), BZ_WHITE, BZ_RED)):
            add(12, _orb(hl + (fx, fy, fz), .4, 4, (0,), col))
    else:                                       # ENEMY327 shows its other flank: the watch in the near hand
        wc = hl + (0, .98, .25)                                        # a pocket watch, on time
        ta = (-170, -130, -90, -60, -39, -21, 10, 45, 85, 95, 130, 170)
        rim = [((0, 0, -.14), 0), ((0, 0, -.14), .9), ((0, 0, .14), .9), ((0, 0, .17), .72), ((0, 0, .17), 0)]
        dial = lambda i, j: (BZ_DARK if j in (4, 8) else BZ_WHITE) if i == 3 else BZ_GOLD
        add(12, _loft([(wc + c, r, r, (1, 0, 0), (0, 1, 0)) for c, r in rim], ta, dial)[:2])
        add(12, _orb(wc + (0, 1.02, 0), (.16, .18, .12), 4, (0,), BZ_GOLD))
        for side in (-1, 1):  # twin alarm bells, already ringing
            add(12, _orb(wc + (side*.70, .84, 0), (.44, .28, .30), 6, (0,), BZ_RED))
        add(10, _slab(hr + (0, .7, .2), (.78, .56, .3), [(1, BZ_PAPER2)], (-10, 0, 90),                      # the day's letters, bundled
                      _panel([(_rect(.5, .72), [BZ_PAPER2, BZ_PAPER, BZ_STRIPE, BZ_PAPER])], BZ_PAPER2)))

    # -- bones 25/26, 29/30: wings of letters, fanned from each joint in one plane; a fan's letters
    # only touch at their inner corners (overlapping sheets would fight in the ordering table) ------
    for (b0, b1), s_ in (((25, 26), 1), ((29, 30), -1)):
        m = np.array([s_, 1, 1])
        ja, jb = J(b0), J(b1)                                          # a sleeve from the shoulder joint to the wrist joint,
        add(b0, _tube([ja + (ja - jb) * .12, ja, jb, jb + (jb - ja) * .1], [0, .46, .36, 0], 6, [BZ_SKY, BZ_SKY, BZ_GOLD]))   # so the far fan stays joined when the wing unfolds
        for bone, fan, r0, ln, wd in ((b0, (72, 32, -8), 1.95, 2.6, 1.4), (b1, (-38, -76, -114), 2.0, 2.5, 1.34)):
            j = J(bone) * m                                            # as on the +x side, mirrored at the end
            for i, t in enumerate(np.radians(fan)):
                u = np.array([np.cos(t), np.sin(t), 0])
                c = np.array([j[0], j[1], -2.3]) + u * (r0 + ln / 2)
                wing_root = np.array([j[0], j[1], -2.3])
                side = np.array([-u[1], u[0], .10])
                add(bone, flight_feather((wing_root+.10*u)*m, (wing_root+u*(r0+ln))*m,
                                         side*m*wd*.54, ((113,125,162),(164,163,180),(62,57,95)), .16))
                if i == 1:
                    add(bone, _envelope(c*m+[0,0,.17], side*m*.44, u*m*.58,
                                        BZ_FLAP, BZ_PAPER, BZ_PAPER2))
                hub = np.array([j[0], j[1], -2.3])                     # a web of uniform cloth from the joint to the letter
                web = np.array([[hub, hub + u * r0 + s2 * np.array([-u[1], u[0], 0]) * wd / 2] for s2 in (1, -1)]).reshape(4, 3)[[0, 1, 3]] * m
                add(bone, (np.array([web, web[[0, 2, 1]]]), np.tile(BZ_SKY, (2, 1))))

    # The crown's two long horns move on the feeler chains during the revival.
    for base, end, sign in ((14,15,1),(17,18,-1)):
        a, b = J(base), J(end)
        add(base, _tube([a,b], [.22,.16],6,[BZ_GOLD]))
        add(end, _tube([b,b+[sign*.59,.94,-.63],b+[sign*1.24,1.44,-1.32]],
                       [.23,.14,.012],6,[BZ_GOLD,(220,208,185)]))

    for bone, items in parts.items():
        P = np.concatenate([t for t, _ in items]) @ R.T
        C = np.concatenate([c for _, c in items])
        G = np.concatenate([np.full(len(t), i) for i, (t, _) in enumerate(items)])
        k.add(bone, P, shade(P, C, G, ambient=.62))
    return k


def safer_newman() -> Kit:
    """The last postal inspector: a postmark halo, rubber seal and one dark pinion above six ivory wings."""
    k = postal_kit("newman/battle/ENEMY331")
    k.remove(k.keep)
    J = k.ref.joint
    navy, lapel, ink = (48, 55, 88), (88, 100, 146), (162, 42, 55)
    paper, margin, gold = (249, 235, 196), (122, 145, 160), (232, 175, 73)

    def add(bone, shape):
        t, col = shape[:2]
        k.add(bone, t, shade(t, col, np.zeros(len(t), int), ambient=.70))

    def box(bone, center, half, col, rot=(0, 0, 0)):
        add(bone, _slab(center, half, [(1, col)], rot))

    # A buttoned greatcoat swelling above the fan of mail, with a high gold belt.
    # One tailored coat from its shaded underside through the belt to the neck.
    # The alternating hem folds meet at shared edges and ease out before the waist.
    rings = [(2.34, 0, 0), (2.25, 1.49, 1.04), (2.82, 1.36, .96),
             (3.32, 1.15, .84), (3.59, 1.215, .88), (3.66, 1.215, .88),
             (4.18, 1.13, .595), (4.50, 1.05, .47), (4.64, .53, .31),
             (4.68, .236, .143), (4.68, 0, 0)]
    angles = _cols(23, 10)
    folds = np.ones((len(rings), len(angles)))
    folds[1, 1::2], folds[2, 1::2], folds[3, 1::2] = .87, .92, .98

    def uniform(i, j):
        if i == 0:
            return (38, 43, 65)
        if 1 <= i <= 3 and j in (1, 4, 6, 9):
            return (75, 85, 123)  # turned-out folds catch the light below the belt
        if i == 4:
            return gold
        if j == 0 and i >= 7:
            return (160, 158, 166)
        if i == 7 and j in (2, 3, 7, 8):
            return (112, 127, 157)  # the epaulettes are panels of the shoulders
        return lapel if j in (1, 9) and i >= 6 else navy

    add(1, _loft([((0, y, -.03), w, d) for y, w, d in rings], angles, uniform,
                 {(5, 0): _panel([(_circ(.19, 6), gold)], navy),
                  (4, 0): _panel([(_rect(.19, .023), ink)], gold)}, lump=folds))
    add(2, _loft([((-.017, y, -.19), w, d) for y, w, d in
                  ((4.54, .19, .15), (4.68, .154, .14), (4.83, .141, .128))],
                 angles, lambda i, j: BZ_SKIN))
    # The chin overlaps the neck through Super Nova's close-up.
    k.add_face(3, np.array([-.017, 4.785, -.24]), [1.70, 1.85, 1.74], np.eye(3), crown_cut=5.107)
    # One continuous peaked postal cap. Its brim extends only over the forehead.
    # The narrow underside, band and crown share their edges even in the close-up.
    cap_rings = [(5.085, 0, 0, -.18), (5.088, .290, .244, -.18), (5.095, .310, .260, -.17),
                 (5.110, .311, .261, -.17), (5.135, .296, .252, -.18),
                 (5.156, .299, .255, -.18), (5.205, .324, .285, -.18),
                 (5.287, .265, .224, -.20), (5.315, 0, 0, -.20)]
    brim = np.ones((len(cap_rings), len(angles)))
    brim[2:4] += .42 * np.maximum(np.sin(np.radians(angles)), 0)**3
    cap_colour = [(39, 42, 56), (45, 48, 65), (53, 57, 78), (49, 56, 80), (193, 151, 87),
                  (72, 86, 119), (91, 105, 138), (100, 114, 144)]
    add(3, _loft([((-.017, y, z), w, d) for y, w, d, z in cap_rings], angles,
                 lambda i, j: cap_colour[i], lump=brim,
                 panels={(6, 0): _panel([(_rect(.065, .026), gold)], cap_colour[6])}))
    add(1,_orb((0,4.31,.47),(.13,.17,.09),6,(0,), (150,35,62)))

    # The postmark cancellation halo is hollow. Three wavy ink strokes trail off one side.
    center = np.array([0, 5.99, -.89])
    for rx, ry, width in ((1.00, .92, .085), (.78, .72, .043)):
        t = S.rim(center, rx, ry, width, 20, depth=.06)
        add(36, (t, np.tile(gold, (len(t), 1))))
    for dy in (-.23, 0, .23):
        line = center + np.array([(.83, dy, 0), (1.20, dy+.13, 0),
                                  (1.62, dy-.02, 0), (1.98, dy+.10, 0)])
        add(36, _tube(line, [.055]*4, 4, [gold]*3))

    # The inspector brings his own rubber stamp to judgment.
    add(15, _tube([J(15), J(16)], [.28, .20], 8, [navy]))
    add(16, _tube([J(16), J(17)], [.20, .17], 8, [lapel]))
    palm = J(17) + [.12, .10, .05]
    add(17, _orb(palm, (.23, .22, .23), 8, (-36, 36), BZ_WHITE))
    add(17, _tube([palm+[0, -.17, .02], palm+[0, .53, .02]], [.13, .11], 8, [BZ_BOX]))
    add(17, _orb(palm+[0, .58, .02], (.24, .19, .22), 8, (-36, 36), BZ_BOX))
    box(17, palm+[0, -.33, .02], (.44, .10, .31), gold)
    box(17, palm+[0, -.477, .02], (.41, .047, .29), ink)

    # A single folded pinion. Its leading edge carries brass mail clasps;
    # the primaries trail below the spar and separate when bone 22 unfurls.
    add(21, _tube([J(21), J(22)], [.26,.21],7,[(74,54,92)]))
    root = J(22)
    rot = S._rot((0,0,-22))
    def on_wing(x,y,z):
        return root + rot @ [x,y,z]
    wingtip = on_wing(-6.07,1.08,-.20)
    add(22,_tube([root,on_wing(-2.8,.73,-.05),wingtip],[.31,.21,.025],7,
                 [(101,82,123),(183,146,93)]))
    for i in range(8):
        f = i/7
        quill = on_wing(-.10-4.80*f,.18+.83*f,-.02)
        tip = on_wing(-1.00-5.12*f,-1.63+2.68*f,-.30+.10*f)
        add(22,flight_feather(quill,tip,rot@[.27+.08*f,-.16,.14],
                              ((99,81,126),(144,115,154),(52,49,80)),.12))
        if i < 6:
            add(22,flight_feather(quill+[0,0,.13],(quill+tip)*.5+[0,0,.19],
                                  rot@[.23,-.14,.06],((163,148,170),(108,107,142),(77,68,107))))
    for f in (.20,.49,.74):
        add(22,_orb(on_wing(-4.8*f,.24+.83*f,.17),(.13,.12,.09),6,(0,),gold))

    # Follow all six articulated wing chains, including their moving tips.
    for chain in ((24,25,26), (28,29,30), (32,33,34), (38,39,40), (42,43,44), (46,47,48)):
        last = chain[-1]
        native = k.pos[k.bone == last].reshape(-1,3)
        tip = native[np.linalg.norm(native-J(last), axis=1).argmax()]
        for j, bone in enumerate(chain):
            a = J(bone)
            b = J(chain[j+1]) if j < 2 else tip
            along = b-a
            u = np.cross(along, [0,0,1.])
            u *= (.39+.14*j)/np.linalg.norm(u)
            z = np.cross(u, along)
            z /= np.linalg.norm(z)
            # Overlapping ivory coverts and primaries follow each feather chain.
            # Warm shafts and lilac shadows make the vanes read against the sky.
            palette = ((210,206,187),(244,229,192),(143,138,165))
            add(bone,flight_feather(a,b+.12*along,u*.82,palette,.10))
            for side in (-1,1):
                start=a+.08*along+side*.12*u
                end=b+side*(1.12+.13*j)*u-.10*along
                add(bone,flight_feather(start,end,u*.48+z*.08,
                                        (margin,paper,(128,119,151)),side*.09))

    # The flowing locks are tiny gold fasteners; the original mesh slots must stay represented.
    for bone in (4,5,6,7,8,10,11,12):
        add(bone, _orb(J(bone), .035, 4, (0,), gold))
    return k


RECIPES.update({"seven": seven, "smog-strangler": smog_strangler, "armoire": armoire, "bookmobile": bookmobile,
                "regifted-whatley": regifted_whatley, "whatley-dds": whatley_dds, "bizarro-newman": bizarro_newman,
                "safer-newman": safer_newman})



SKIN = (232, 186, 150)


def head(k: Kit, b: int, c, r: float, hair: str, hair_col, skin=SKIN, eyes: str = "open", extra=()) -> None:
    """A FF7-style person's head sculpted at c (model space) on bone b: face, nose, ears, eyes,
    one of a few hair styles (short, mop, bob, fluffy, fringe)."""
    c = np.asarray(c, float)
    o = lambda *d: at(k, b, *(c + np.asarray(d, float) * r))
    face = [E(o(0, 0, 0), (.82 * r, r, .9 * r)), E(o(0, -.55, .25), (.6 * r, .45 * r, .62 * r))]
    nose = [S.ball(o(0, -.12, .9), .14 * r)]
    ears = [E(o(s_ * .82, -.05, 0), (.12 * r, .22 * r, .14 * r)) for s_ in (-1, 1)]
    big = hair == "fringe"
    if big:
        ears = [E(o(s_ * .86, -.05, 0), (.18 * r, .32 * r, .14 * r)) for s_ in (-1, 1)]
    if eyes == "open":
        ey = [S.ball(o(s_ * .32, .1, .8), .11 * r) for s_ in (-1, 1)]
    else:
        ey = [C(o(s_ * .2, .08, .84), o(s_ * .45, .08, .74), .04 * r, k=0) for s_ in (-1, 1)]
    if hair == "short":
        hr = [E(o(0, .35, -.12), (.9 * r, .72 * r, .92 * r)), E(o(.15, .62, .55), (.6 * r, .22 * r, .4 * r), rot=(0, 0, -10))]
    elif hair == "mop":
        hr = [E(o(0, .3, -.1), (r, .85 * r, r)), E(o(0, .45, .62), (.85 * r, .3 * r, .4 * r))]
    elif hair == "bob":
        hr = [E(o(0, .25, -.15), (1.0 * r, .85 * r, .95 * r)), E(o(0, -.3, -.2), (1.05 * r, .55 * r, .85 * r)),
              E(o(0, .48, .6), (.8 * r, .26 * r, .38 * r))]
    elif hair == "fluffy":
        hr = [S.ball(o(x, y, z), .42 * r) for x, y, z in ((-.6, .5, -.2), (.6, .5, -.2), (0, .85, -.1), (-.3, .7, .3), (.3, .7, .3), (0, .4, -.6))]
    else:  # fringe: bald on top, a short fringe round the back and sides
        hr = [E(o(0, -.05, -.45), (.85 * r, .35 * r, .55 * r)), E(o(-.6, .0, -.15), (.3 * r, .3 * r, .5 * r)),
              E(o(.6, .0, -.15), (.3 * r, .3 * r, .5 * r))]
    k.sculpt(b, [Group("face", face + nose, skin, 60), Group("ears", ears, skin, 16), Group("eyes", ey, (30, 26, 30), 16),
                 Group("hair", hr, hair_col, 80)] + [Group(n, [e(o) for e in els], col, t) for n, els, col, t in extra])


def jimmy() -> Kit:
    """CA-46: Jimmy on Gorky's frame: an eager young man's head (short dark side-parted hair,
    a sweatband) in place of the monster's, a sports bag at the hip."""
    k = auto("jimmy")
    c, lo, hi = region(k, 2)
    k.remove(k.bones(2))
    head(k, 2, (c[0], c[1] + .05, c[2] - .1), .27, "short", (50, 36, 30),
         extra=[("sweatband", [lambda o: E(o(0, .42, 0), (.86 * .27, .1 * .27 + .02, .93 * .27))], (240, 240, 240), 24)])
    c1 = region(k, 1)[0]
    o = lambda *q: at(k, 1, *q)
    k.sculpt(1, [Group("bag", [C(o(c1[0] + .5, c1[1] - .25, c1[2] + .1), o(c1[0] + .5, c1[1] - .25, c1[2] - .35), .17, k=.02)], (200, 40, 50), 24),
                 Group("strap", [C(o(c1[0] + .5, c1[1] - .15, c1[2] - .1), o(c1[0] - .2, c1[1] + .35, c1[2] + .3), .03, k=0)], (40, 60, 160), 8)])
    return k


def ping() -> Kit:
    """CA-46: Ping on Shake's body: a young man's head with a thick black mop and fringe in
    place of the spiked crest, a stack of takeout boxes on his back."""
    k = auto("ping")
    c, lo, hi = region(k, 2)
    k.remove(k.bones(2, *range(10, 24)))
    head(k, 2, (c[0], c[1] + .03, c[2]), .17, "mop", (20, 18, 22))
    c1, lo1, hi1 = region(k, 1)
    o = lambda *q: at(k, 1, *q)
    boxes = [S.box(o(c1[0], c1[1] + y, lo1[2] - .12), (.13, .07, .1), round_=.01) for y in (-.05, .1, .25)]
    k.sculpt(1, [Group("takeout", boxes, (244, 240, 230), 36),
                 Group("takeout handles", [S.box(o(c1[0], c1[1] + .34, lo1[2] - .12), (.06, .02, .01))], (200, 40, 40), 8)])
    return k


def sid_fields() -> Kit:
    """CA-46: Sid on Chekhov's frame: a cranky old man's jowly head with a cloud of white hair
    and a walrus moustache, a cane, vinyl records in the other hand."""
    k = auto("sid-fields")
    c, lo, hi = region(k, 3)
    k.remove(k.bones(3, 5, 6, 8, 9))
    r = .22
    head(k, 3, (c[0], c[1] + .05, c[2] + .02), r, "fluffy", (240, 240, 240), skin=(226, 176, 150),
         extra=[("moustache", [lambda o: E(o(-.25, -.35, .85), (.3 * r, .1 * r, .12 * r), rot=(0, 0, 15)),
                               lambda o: E(o(.25, -.35, .85), (.3 * r, .1 * r, .12 * r), rot=(0, 0, -15))], (244, 244, 244), 24)])
    h = region(k, 19)[0]
    o = lambda *q: at(k, 19, *q)
    k.sculpt(19, [Group("cane", [C(o(h[0], h[1], h[2] + .05), o(h[0] - .05, .05, h[2] + .1), .025, k=0),
                                 C(o(h[0], h[1], h[2] + .05), o(h[0] + .1, h[1] + .05, h[2] + .05), .025, k=0)], (100, 64, 40), 16)])
    h2 = region(k, 24)[0]
    o2 = lambda *q: at(k, 24, *q)
    k.sculpt(24, [Group("records", [E(o2(h2[0] + .05, h2[1] + .1 + i * .02, h2[2] + .05 * i), (.16, .16, .012), rot=(0, 90, 0)) for i in range(2)],
                        (24, 22, 24), 32),
                  Group("labels", [E(o2(h2[0] + .07, h2[1] + .1, h2[2]), (.05, .05, .006), rot=(0, 90, 0))], (230, 220, 200), 8)])
    return k


def mr_wilhelm() -> Kit:
    """CA-46: Mr. Wilhelm on Staniv's bulk: a puzzled older executive's head, bald on top with a
    white fringe and big ears, a navy tie, a memo pad in hand."""
    k = auto("mr-wilhelm")
    k.paint(k.bones(1, 2, 5, 6, 22, 23, 30, 31, 32), (150, 140, 124), floor=.5)
    c, lo, hi = region(k, 2)
    zf = front(k, 2, c[0], hi[1] - .15, .2)
    head(k, 2, (c[0], hi[1] + .08, zf - .12), .2, "fringe", (236, 236, 236), skin=(236, 170, 140))
    o = lambda *q: at(k, 2, *q)
    k.sculpt(2, [Group("shirt", [S.box(o(c[0], hi[1] - .2, zf - .02), (.09, .14, .03))], (244, 244, 244), 8),
                 Group("tie", [C(o(c[0], hi[1] - .12, zf + .01), o(c[0], hi[1] - .45, zf - .02), .045, .06, k=0)], (40, 44, 90), 12)])
    h = region(k, 6)[0]
    o6 = lambda *q: at(k, 6, *q)
    k.sculpt(6, [Group("memo", [S.box(o6(h[0], h[1] - .1, h[2] + .15), (.08, .11, .015))], (248, 246, 236), 8)])
    return k


DOUGH_SKIN, DOUGH_HAIR = (236, 222, 196), (214, 196, 150)


def babs() -> Kit:
    """CA-45: Babs·LIFE: the pale dough woman rising at the front of the culture: her face with a
    risen-dough bob and heavy bangs, a dough torso, a faint blue-green glow."""
    k = auto("babs")
    _babs_figure(k, DOUGH_SKIN, DOUGH_HAIR, "open")
    return k


def babs_death() -> Kit:
    """CA-45: Babs·DEATH: the same figure over-baked: dark crust skin, the bob burnt black."""
    k = auto("babs-death")
    _babs_figure(k, (150, 80, 46), (40, 30, 26), "open")
    return k


def babs_birth() -> Kit:
    """CA-45: Babs·BIRTH: a half-formed Babs face buried at the front of the dough heap, eyes
    closed, a dough bob with bangs."""
    k = auto("babs-birth")
    _babs_figure(k, DOUGH_SKIN, DOUGH_HAIR, "closed", torso=False)
    return k


def _babs_figure(k: Kit, skin, hair, eyes, torso: bool = True) -> None:
    c, lo, hi = region(k, 4)
    k.reduce(.86)                  # under FF7's enemy budget with the figure (no decimation in intake)
    hc = (c[0], c[1] + .6, hi[2] + .25)
    head(k, 4, hc, .8, "bob", hair, skin=skin, eyes=eyes)
    if torso:
        o = lambda *q: at(k, 4, *q)
        k.sculpt(4, [Group("torso", [E(o(hc[0], hc[1] - 1.95, hc[2] - .4), (.95, 1.2, .6)),
                                     C(o(hc[0], hc[1] - .85, hc[2] - .3), o(hc[0], hc[1] - 1.25, hc[2] - .3), .32, k=.05)], skin, 60),
                     Group("glow", [E(o(hc[0], hc[1] - 2.0, hc[2] + .15), (.45, .7, .12))], (150, 226, 200), 16)])


def babs_synthesis() -> Kit:
    """CA-45: Babs·SYNTHESIS: her serene, enormous face looking out from the front of the dome."""
    k = auto("babs-synthesis")
    c, lo, hi = region(k, 2)
    head(k, 2, (c[0], hi[1] - .9, hi[2] + .2), 1.1, "bob", DOUGH_HAIR, skin=DOUGH_SKIN, eyes="closed")
    return k


RECIPES.update({"jimmy": jimmy, "ping": ping, "sid-fields": sid_fields, "mr-wilhelm": mr_wilhelm, "babs": babs,
                "babs-death": babs_death, "babs-birth": babs_birth, "babs-synthesis": babs_synthesis})


def _tip(k: Kit, bone: int) -> np.ndarray:
    """The bone's vertex farthest from its joint."""
    p = k.pos[(k.bone == bone) & k.keep].reshape(-1, 3)
    return p[np.argmax(np.linalg.norm(p - k.ref.joint(bone), axis=1))]


def whatley_drill() -> Kit:
    """CA-47: Whatley's drill arm: the blade becomes a giant chrome dental drill bit."""
    k = auto("whatley-dds-2")
    j, t = k.ref.joint(4), _tip(k, 4)
    c = region(k, 4)[0]
    base = c + (t - c) * .1
    d = t - base
    k.reduce(.8)                   # room in the arm's small enemy slot for the drill
    o = lambda p: at(k, 4, *p)
    k.paint(k.bones(4), (120, 124, 132), floor=.5)                 # the arm darker, the drill bright
    rings = [S.ball(o(base + d * f), .34 - .26 * f) for f in np.linspace(.12, .8, 6)]
    k.sculpt(4, [Group("drill head", [C(o(base - d * .2), o(base + d * .05), .45, .45, k=.02)], (240, 240, 244), 24),
                 Group("bit", [C(o(base), o(t + d * .1), .3, .03, k=0)], (250, 250, 252), 24),
                 Group("flutes", rings, (230, 190, 60), 6 * 4)])
    return k


def whatley_hose() -> Kit:
    """CA-47: Whatley's suction arm: a ribbed dental suction hose with a nozzle."""
    k = auto("whatley-dds-3")
    a, b = region(k, 3)[0], _tip(k, 4)
    mid = (a + b) / 2 + np.array([.5, .9, 1.2])
    pts = [(1 - f) ** 2 * a + 2 * (1 - f) * f * mid + f ** 2 * b for f in np.linspace(0, 1, 10)]
    k.reduce(.8)                   # room in the arm's small enemy slot for the hose
    hose = [C(at(k, 4, *p), at(k, 4, *q), .17, k=.03) for p, q in zip(pts[:-1], pts[1:])]
    ribs = [S.ball(at(k, 4, *p), .21) for p in pts[1:-1]]
    k.sculpt(4, [Group("hose", hose, (60, 150, 130), 48), Group("ribs", ribs, (240, 240, 240), 8 * 4),
                 Group("nozzle", [C(at(k, 4, *b), at(k, 4, *(b + (b - pts[-2]) * 1.5)), .1, .07, k=0)], (230, 232, 236), 12)])
    return k


RECIPES.update({"whatley-dds-2": whatley_drill, "whatley-dds-3": whatley_hose,
                "seven-2": lambda: seven("seven-2", 1), "seven-3": lambda: seven("seven-3", 1),
                "bizarro-newman-2": lambda: bizarro_newman("bizarro-newman-2"),
                "bizarro-newman-3": lambda: bizarro_newman("bizarro-newman-3")})



def pig_drone() -> Kit:
    """CA-43: the pig man's little drone: a pink snout and ears on its dome."""
    k = auto("pig-man-2")
    c, lo, hi = region(k, 1)
    k.reduce(.50)                  # reserve native triangles for the dome silhouette and ears
    o = lambda *q: at(k, 1, *q)
    k.sculpt(1, [Group("snout", [C(o(c[0], c[1] + .05, hi[2] - .05), o(c[0], c[1] + .05, hi[2] + .1), .1, k=0)], (240, 160, 170), 8),
                 Group("ears", [E(o(c[0] + s_ * .22, hi[1] - .035, c[2]), (.08, .17, .04), rot=(0, 0, s_ * 30)) for s_ in (-1, 1)],
                       (236, 150, 160), 8)])
    return k


def high_talker_head() -> Kit:
    """CA-46: the High Talker's head on its own: hot pink, the shrieking open mouth."""
    k = auto("low-high-talker-2")
    k.paint(k.keep, (236, 70, 150), floor=.5)
    c2, lo2, hi2 = region(k, 13)
    o2 = lambda *q: at(k, 13, *q)
    k.sculpt(13, [Group("mouth", [E(o2(c2[0], c2[1] - .05, hi2[2] - .02), (.17, .2, .08))], (70, 10, 30), 16),
                  Group("teeth", [E(o2(c2[0], c2[1] + .14, hi2[2] + .02), (.14, .035, .04)),
                                  E(o2(c2[0], c2[1] - .24, hi2[2] + .02), (.12, .03, .04))], (250, 250, 244), 16)])
    return k


def rubber_ball() -> Kit:
    """CA-46: the oil bladder's trap: a smaller rubber bladder ball, patched, with a valve."""
    k = auto("oil-bladder-2")
    k.paint(k.keep, (90, 60, 40), floor=.5)
    c, lo, hi = region(k, 1)
    # Frustum cells are planar, so the two halves always pass FF7's cull test together.
    # Seat the ochre repair in the front cell and keep the original painted light on the rubber.
    body = (90, 60, 40)
    gold = (226, 180, 60)
    half = (hi - lo) / 2
    rings = [(c + [0, half[1] * y, 0], half[0] * r, half[2] * r)
             for y, r in ((-1, 0), (-.76, .76), (-.24, 1.06), (.24, 1.06), (.76, .76), (1, 0))]
    angles = (15, 60, 120, 165, 210, 255, 300, 345)
    patch = _panel([(_rect(.50, .105), gold)], body)
    tris, colours, _ = _loft(rings, angles, lambda row, col: body, {(2, 1): patch})
    original = k.pos[k.bones(1)].reshape(-1, 3)
    paint = k.col[k.bones(1)].reshape(-1, 3)
    distances = np.linalg.norm(tris[:, :, None] - original, axis=-1)
    weights = 1 / np.maximum(distances, .02) ** 4
    rubber = (weights @ paint) / weights.sum(axis=-1, keepdims=True)
    corner = np.where((colours[:, 0] == gold[0])[:, None, None],
                      shade(tris, colours), rubber)
    k.remove(k.bones(1))
    k.add(1, tris, corner)
    o = lambda *q: at(k, 1, *q)
    k.sculpt(1, [Group("valve", [C(o(c[0], hi[1] - .09, c[2]), o(c[0], hi[1] + .25, c[2]), .08, k=0)],
                       (150, 150, 156), 8)])
    return k


def returns_bin() -> Kit:
    """CA-47: the bookmobile's core as a reinforced library returns bin: a slot and a label."""
    k = auto("bookmobile-2")
    c, lo, hi = region(k, 0)
    o = lambda *q: at(k, 0, *q)
    k.sculpt(0, [Group("slot", [S.box(o(c[0], c[1] + .25, hi[2] + .02), (.55, .07, .04))], (20, 20, 22), 12),
                 Group("label", [S.box(o(c[0], c[1] - .25, hi[2] + .02), (.4, .14, .02))], (236, 226, 196), 12)])
    return k


RECIPES.update({"pig-man-2": pig_drone, "lobby-photo-board-2": lambda: photo_board("lobby-photo-board-2"),
                "low-high-talker-2": high_talker_head, "oil-bladder-2": rubber_ball, "bookmobile-2": returns_bin})


def kramers_father() -> Kit:
    """CA-29: Kramer's father, never seen clearly: a man-shaped darkness backlit in a doorway, a
    broadsheet newspaper where his face would be (Godo's blades rolled papers)."""
    k = auto("kramers-father")
    k.remove(k.native_material != "")                                 # Godo's textured apron and cuffs: darkness
    k.paint(k.keep, (26, 24, 28), floor=.6)
    k.paint(k.bones(12, 24), (226, 218, 196), floor=.55)              # the blades: rolled newspapers
    c, lo, hi = region(k, 8)
    zf = front(k, 8, c[0], hi[1] - .35, .3)
    o = lambda *q: at(k, 8, *q)
    y0 = hi[1] - .4
    cols = [S.box(o(c[0] + x, y0 + .02, zf + .17), (.07, .2, .005)) for x in (-.22, -.07, .08, .23)]
    k.sculpt(8, [Group("newspaper", [S.box(o(c[0], y0, zf + .15), (.36, .3, .015), rot=(-6, 0, 0))], (232, 226, 206), 12),
                 Group("columns", cols, (110, 108, 104), 4 * 12),
                 Group("headline", [S.box(o(c[0], y0 + .24, zf + .17), (.3, .035, .005))], (40, 40, 44), 12)])
    o1 = lambda *q: at(k, 1, *q)
    zb = -.95
    k.sculpt(1, [Group("doorway", [S.box(o1(x, 2.2, zb), (.1, 2.25, .12)) for x in (-1.45, 1.45)] +
                       [S.box(o1(0, 4.5, zb), (1.55, .12, .12))], (60, 40, 30), 36),
                 Group("backlight", [S.box(o1(0, 2.2, zb - .05), (1.35, 2.25, .02))], (255, 196, 110), 12)])
    return k


def armoire_arm(name: str) -> Kit:
    """CA-47: the armoire's grabbing arms as carved walnut, brass hinges at the joints and a
    brass drawer pull for a hand."""
    k = auto(name)
    t = _tip(k, 14)
    k.reduce(.78)                  # room in the arm's enemy slot for the brass
    k.paint(k.keep, (96, 58, 36), floor=.5)
    for b in (12, 14):
        k.sculpt(b, [Group("hinge", [S.ball(tuple(np.zeros(3)), .32)], (226, 186, 80), 12)])
    k.sculpt(14, [Group("pull", [C(at(k, 14, *(t + (0, .25, 0))), at(k, 14, *(t - (0, .25, 0))), .12, k=0)], (226, 186, 80), 8)])
    return k


RECIPES.update({"kramers-father": kramers_father, "armoire-2": lambda: armoire_arm("armoire-2"),
                "armoire-3": lambda: armoire_arm("armoire-3")})


LEO_SKIN, SCARF = (230, 180, 150), (190, 30, 34)
AUTO.update({   # Leo's limit forms (CA-17) and Farfel (CA-25)
    "leo-ignored": ("uncle-leo/battle/GALL", [(70, 68, 72), (140, 140, 146), (120, 90, 60), (190, 186, 180)]),
    "leo-proud-father": ("uncle-leo/battle/DEATHGIG", [(40, 36, 34), (110, 80, 56), (160, 160, 170), (200, 190, 150)]),
    "leo-carving": ("uncle-leo/battle/HELLMASK", [(60, 44, 34), (110, 80, 56), (190, 30, 34), (236, 232, 220)]),
    "leo-unacknowledged": ("uncle-leo/battle/CHAOS", [(30, 28, 36), (60, 56, 70), (190, 30, 34), (220, 210, 200)]),
    "farfel": ("farfel/battle/ENEMY069", [(120, 90, 60), (196, 160, 110), (236, 230, 220)]),
})


GREY_HAIR, TACHE = (170, 168, 166), (60, 56, 54)


def _scarf(k: Kit, bone: int, c, r: float, tail=(0, -.5, -.3)):
    """Leo's red scarf: a loop round the neck at c (model space), a tail hanging off it."""
    o = lambda *q: at(k, bone, *q)
    loop = [E(o(*p), (r * .45, r * .3, r * .45)) for p in ring(c, r, 8, None)]
    end = np.asarray(c) + np.array([r * .4, 0, r * .6])
    k.sculpt(bone, [Group("scarf", loop + [C(o(*end), o(*(end + np.array(tail) * r * 3)), r * .3, r * .22, k=.02)], SCARF, 60)])


def leo_ignored() -> Kit:
    """CA-17 Leo, Ignored: the hunched beast in stretched grey cardigan fur, Leo's moustache and
    wiry grey side hair on its snout, the red scarf at the throat."""
    k = auto("leo-ignored")
    c, lo, hi = region(k, 16)
    o = lambda *q: at(k, 16, *q)
    w = hi[0] - lo[0]
    k.sculpt(16, [Group("moustache", [E(o(c[0] + s_ * w * .14, c[1] - .02, hi[2] - .1), (w * .16, .035, .05), rot=(0, 0, s_ * 12))
                                      for s_ in (-1, 1)], TACHE, 24),
                  Group("side hair", [E(o(c[0] + s_ * w * .45, hi[1] - .05, lo[2] + .15), (.07, .09, .12)) for s_ in (-1, 1)],
                        GREY_HAIR, 24),
                  Group("brows", [E(o(c[0] + s_ * w * .2, hi[1] - .01, c[2] + .1), (.06, .025, .04)) for s_ in (-1, 1)], GREY_HAIR, 12)])
    c2, lo2, hi2 = region(k, 2)
    _scarf(k, 2, (c2[0], c2[1] - .05, hi2[2] - .12), .16, tail=(0, -.6, .2))      # at the throat, under the snout
    return k


def leo_proud_father() -> Kit:
    """CA-17 Leo, Proud Father: the bolted giant with Leo's own head (bald crown, grey fringe,
    moustache, brows), neck bolts, the scarf, Jeffrey's plaque held to his chest."""
    k = auto("leo-proud-father")
    c, lo, hi = region(k, 3)
    k.remove(k.bones(3))
    r = .2
    head(k, 3, (c[0], c[1] + .02, c[2]), r, "fringe", GREY_HAIR, skin=(200, 196, 160),
         extra=[("moustache", [lambda o: E(o(0, -.42, .86), (.42 * r, .12 * r, .14 * r))], TACHE, 16),
                ("brows", [lambda o, s_=s_: E(o(s_ * .32, .28, .82), (.22 * r, .07 * r, .08 * r)) for s_ in (-1, 1)], GREY_HAIR, 12),
                ("bolts", [lambda o, s_=s_: C(o(s_ * .7, -.85, 0), o(s_ * 1.05, -.85, 0), .1 * r, k=0) for s_ in (-1, 1)],
                 (160, 160, 170), 12)])
    c2, lo2, hi2 = region(k, 2)
    _scarf(k, 2, (c2[0], hi2[1] - .05, c2[2] + .1), .2)
    o = lambda *q: at(k, 2, *q)
    zf = front(k, 2, c2[0], c2[1], .2)
    k.sculpt(2, [Group("plaque", [S.box(o(c2[0], c2[1] + .02, zf + .06), (.16, .12, .025), round_=.01)], (130, 86, 50), 12),
                 Group("brass plate", [S.box(o(c2[0], c2[1] + .02, zf + .09), (.09, .035, .005))], (226, 186, 80), 8)])
    return k


def leo_carving() -> Kit:
    """CA-17 Leo, Carving: a paper party hat pulled down over his head like a mask, the moustache
    bristling below, the red scarf, the white apron; the chainsaw becomes a steel carving knife."""
    k = auto("leo-carving")
    k.paint(k.bones(24), (200, 204, 212), floor=.5)
    c, lo, hi = region(k, 4)
    o = lambda *q: at(k, 4, *q)
    cone = [C(o(c[0], hi[1] - .12, c[2]), o(c[0], hi[1] + .28, c[2]), .17, .015, k=0)]
    stripes = [E(o(c[0], hi[1] - .02 + i * .1, c[2]), (.15 - i * .04, .025, .15 - i * .04)) for i in range(3)]
    k.sculpt(4, [Group("party hat", cone, (240, 200, 60), 24), Group("hat stripes", stripes, (60, 140, 220), 24),
                 Group("pompom", [S.ball(o(c[0], hi[1] + .3, c[2]), .04)], (230, 60, 140), 8),
                 Group("moustache", [E(o(c[0], lo[1] + .06, hi[2] - .02), (.11, .03, .04))], TACHE, 12)])
    c2, lo2, hi2 = region(k, 2)
    _scarf(k, 2, (c2[0], hi2[1] - .08, c2[2] + .1), .2)
    return k


def leo_unacknowledged() -> Kit:
    """CA-17 Leo, Unacknowledged: the wings become the dark overcoat flaring from his back, the
    red scarf streams behind, eyes glowing white under grey brows, the moustache."""
    k = auto("leo-unacknowledged")
    k.paint(k.bones(*range(10, 20)), (44, 40, 50), floor=.5)
    c, lo, hi = region(k, 4)
    o = lambda *q: at(k, 4, *q)
    w = hi[0] - lo[0]
    zf = hi[2]
    k.sculpt(4, [Group("eyes", [S.ball(o(c[0] + s_ * w * .15, hi[1] - .1, zf + .01), .03) for s_ in (-1, 1)], (255, 255, 250), 12),
                 Group("brows", [E(o(c[0] + s_ * w * .15, hi[1] - .06, zf + .01), (.05, .018, .02)) for s_ in (-1, 1)], GREY_HAIR, 12),
                 Group("moustache", [E(o(c[0], hi[1] - .19, zf), (.07, .02, .025))], TACHE, 12)])
    c2, lo2, hi2 = region(k, 2)
    _scarf(k, 2, (c2[0], hi2[1] - .05, c2[2]), .2, tail=(.2, -.2, -1.2))
    return k


def farfel() -> Kit:
    """CA-25 Farfel: Pitt's shaggy yapping dog: tan and white, a red jewelled collar, floppy ears,
    the mouth always open mid-bark."""
    k = auto("farfel")
    c, lo, hi = region(k, 5)
    o = lambda *q: at(k, 5, *q)
    w = hi[0] - lo[0]
    k.sculpt(5, [Group("ears", [E(o(c[0] + s_ * w * .5, c[1] + .02, c[2] - .1), (.04, .14, .08), rot=(0, 0, s_ * 15)) for s_ in (-1, 1)],
                       (120, 90, 60), 16),
                 Group("mouth", [E(o(c[0], lo[1] + .06, hi[2] - .06), (.07, .05, .06))], (110, 20, 30), 12),
                 Group("nose", [S.ball(o(c[0], c[1] + .04, hi[2] + .01), .035)], (20, 18, 20), 8)])
    c4, lo4, hi4 = region(k, 4)
    o4 = lambda *q: at(k, 4, *q)
    collar = [E(o4(*p), (.06, .05, .06)) for p in ring(c4, max(hi4[0] - c4[0], .1) + .02, 8, None)]
    k.sculpt(4, [Group("collar", collar, (190, 30, 34), 40),
                 Group("jewels", [S.ball(o4(c4[0], c4[1] - .02, hi4[2] + .03), .035)], (120, 220, 240), 8)])
    return k


RECIPES.update({"leo-ignored": leo_ignored, "leo-proud-father": leo_proud_father, "leo-carving": leo_carving,
                "leo-unacknowledged": leo_unacknowledged, "farfel": farfel})


AUTO["babs-jenova-field"] = ("babs/field/JENOVA", DOUGH)


def babs_field() -> Kit:
    """CA-45: Babs in her tank on the field (Jenova's LAS4_4 model): the dough culture with her
    face, risen-dough bob and bangs at the top of the figure."""
    k = auto("babs-jenova-field")
    k.paint(k.bones(1), (226, 204, 160), floor=.5)                    # the shell: risen dough, not glow
    c, lo, hi = region(k, 2)
    head(k, 2, (c[0], hi[1] - .35, hi[2] - .2), .6, "bob", DOUGH_HAIR, skin=DOUGH_SKIN, eyes="closed")
    return k


RECIPES["babs-jenova-field"] = babs_field

if __name__ == "__main__":
    for name in sys.argv[1:] or RECIPES:
        k = RECIPES[name]()
        glb = config.OUT / tasks.channel() / "kit" / f"{name}-{k.target.name}.glb"
        info = k.write(glb, {"recipe": "mod/graphics/source/kit/creatures.py", "subject": name})
        print(name, glb, info["triangles"])
        preview.sheet(glb, k.kind, glb.with_suffix(".png"), title=f"{name} (kit)")

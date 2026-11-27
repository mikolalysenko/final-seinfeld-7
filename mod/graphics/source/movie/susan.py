"""Susan, movie grade (T191, FMV plan B): CA-13-susan as a smooth, continuous, adult-
proportioned figure on Aerith's field skeleton, so FF7's own field animations (the altar's
kneeling prayer in EARITHDD) play on her in Blender.

    uv run python mod/graphics/source/movie/susan.py [TEMPLATE]   # default field:ANCNT2-02
"""
import sys
from pathlib import Path

import numpy as np

from fs7 import config, moviecast as mc, tasks
from fs7.modelkit import sculpt as S
from fs7.previs.render import model_file

E, C, B = S.ellipsoid, S.capsule, S.ball

SKIN = (242, 196, 164)
HAIR = (204, 156, 92)
TOP = (232, 122, 98)
CARDIGAN = (112, 142, 82)
TROUSERS = (236, 226, 202)
LOAFERS = (112, 70, 42)
EYE_WHITE, IRIS, BROW, LIPS = (244, 240, 236), (70, 96, 60), (150, 104, 60), (196, 104, 96)

# Aerith's field skeleton at adult proportions: each bone's offset from its parent times this
LENGTHS = {"bone00": 1.22, "bone02": 1.56, "bone03": 1.08, "bone04": .35,
           "bone06": 1.56, "bone07": 1.1, "bone09": 1.25, "bone10": 1.0,
           "bone11": 1.56, "bone12": 1.1, "bone14": 1.25, "bone15": 1.0,
           "bone18": 1.3, "bone19": 1.25, "bone22": 1.3, "bone23": 1.25}
TORSO, HEAD = ["bone01", "bone02", "bone03"], ["bone03"]
ARM = {s: [f"bone{a:02d}" for a in (b, b + 1, b + 2, b + 3)] for s, b in (("L", 7), ("R", 12))}
LEG = {s: [f"bone{a:02d}" for a in (b, b + 1, b + 2)] for s, b in (("L", 17), ("R", 21))}


def build(template: str = "field:ANCNT2-02") -> mc.Model:
    path = model_file(template, 1, config.WORK / "cache" / "previs" / "models", config.ROOT)
    m = mc.Model(path)
    m.lengths(LENGTHS)
    j = m.joint
    neck, chest, hips = j("bone03"), j("bone02"), j("bone01")
    hy = neck[1] + .13                                      # head centre
    hz = neck[2] + .02
    head = lambda x, y, z: (x, hy + y, hz + z)
    # -- the head ------------------------------------------------------------------------------
    m.part("skin", [E(head(0, 0, 0), (.078, .1, .088)),                        # cranium
                    E(head(0, -.055, .02), (.062, .06, .07), k=.04),           # cheeks and jaw
                    E(head(0, -.095, .036), (.028, .024, .026), k=.03),        # chin
                    C(head(0, -.005, .08), head(0, -.035, .094), .009, .013, k=.012),   # nose
                    E(head(-.077, -.01, -.005), (.012, .024, .016), k=.008), E(head(.077, -.01, -.005), (.012, .024, .016), k=.008),
                    C((0, neck[1] - .05, neck[2]), head(0, -.08, -.01), .038, .034, k=.03),   # neck
                    E((0, neck[1] - .06, neck[2] - .005), (.06, .03, .045), k=.03)],         # collar line
           SKIN, HEAD, step=.004)
    for s in (-1, 1):
        m.part(f"eye white {s}", [E(head(s * .031, .002, .072), (.017, .011, .01))], EYE_WHITE, HEAD, step=.002)
        m.part(f"iris {s}", [B(head(s * .031, .002, .081), .0075)], IRIS, HEAD, step=.0015)
        m.part(f"brow {s}", [C(head(s * .012, .026, .082), head(s * .05, .028, .072), .004)], BROW, HEAD, step=.002)
    m.part("lips", [E(head(0, -.058, .078), (.019, .006, .009))], LIPS, HEAD, step=.002)
    m.part("hair", [E(head(0, .028, -.01), (.088, .086, .096)),                 # crown
                    E(head(0, -.1, -.05), (.1, .16, .055), k=.03),              # curtain down the back
                    E(head(-.075, -.06, -.01), (.03, .12, .055), k=.03), E(head(.075, -.06, -.01), (.03, .12, .055), k=.03),
                    E(head(0, .06, .055), (.07, .028, .04), k=.02)],            # soft fringe line
           HAIR, HEAD, step=.004)
    # -- the body ------------------------------------------------------------------------------
    sh = {s: j(ARM[s][1]) for s in "LR"}                                   # shoulder pivots
    m.part("top", [E((0, chest[1] + .12, chest[2]), (.135, .14, .085)),      # chest
                   E((0, chest[1] - .06, chest[2] - .005), (.105, .1, .072), k=.05),   # waist
                   E((0, hips[1] + .02, hips[2]), (.135, .08, .085), k=.05)],
           TOP, TORSO, step=.006)
    cardigan = [E((0, chest[1] + .14, chest[2] - .012), (.15, .15, .092)),
                E((0, chest[1] - .02, chest[2] - .015), (.125, .12, .082), k=.05),
                S.box((0, chest[1] + .05, chest[2] + .09), (.035, .2, .04), cut=True)]   # open at the front
    m.part("cardigan", cardigan, CARDIGAN, TORSO, step=.006)
    for s in "LR":                                                         # sleeves follow the arm alone
        a, e, w = sh[s], j(ARM[s][2]), j(ARM[s][3])
        m.part(f"sleeve {s}", [B(a, .05), C(a, e, .046, .04, k=.03), C(e, w + (w - e) * -.06, .04, .036, k=.02)],
               CARDIGAN, ARM[s][1:3], step=.005)
    for s in "LR":
        w = j(ARM[s][3])
        d = (w - j(ARM[s][2]))
        d /= np.linalg.norm(d)
        m.part(f"hand {s}", [C(w, w + d * .09, .03, .026, k=.02), E(w + d * .1, (.022, .03, .014), k=.02)],
               SKIN, ARM[s][2:], step=.004)
    legs = [E((0, hips[1] - .02, hips[2]), (.14, .09, .09))]
    for s in "LR":
        h, k_, a = j(LEG[s][0]), j(LEG[s][1]), j(LEG[s][2])
        h = h + np.array([np.sign(h[0]) * .03, 0, 0])
        legs += [C(h, k_, .078, .066, k=.04), C(k_, a + np.array([0, .03, 0]), .066, .075, k=.03)]   # wide trousers
    m.part("trousers", legs, TROUSERS, ["bone01"] + LEG["L"] + LEG["R"], step=.006)
    for s in "LR":
        a = j(LEG[s][2])
        m.part(f"loafer {s}", [E(a + np.array([0, -.05, .045]), (.045, .035, .11), k=.02)], LOAFERS, [LEG[s][2]], step=.004)
    return m


if __name__ == "__main__":
    template = sys.argv[1] if len(sys.argv) > 1 else "field:ANCNT2-02"
    m = build(template)
    out = config.OUT / tasks.channel() / "movie" / f"susan-{template.split(':')[-1]}.glb"
    print(m.write(out, {"concept": "CA-13-susan", "recipe": "mod/graphics/source/movie/susan.py"}))

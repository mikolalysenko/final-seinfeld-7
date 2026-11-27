"""Kramer (CA-14-kramer) on Yuffie's body (T168): the tallest of the cast.

Yuffie's skeleton lengthened (spine, arms, legs ~1.3x; the build refits her animations,
T141/T145), her forms dressed as Kramer's: a brown sport coat over an orange patterned
shirt, cream slacks, brown shoes. The head is sculpted: a long face, a big nose and the
tall wild hair.

    uv run python mod/graphics/source/kit/kramer.py battle|field
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402
from kit_stretch import stretch  # noqa: E402

from fs7 import config, tasks  # noqa: E402
from fs7.modelkit import Group, Kit, preview  # noqa: E402
from fs7.modelkit import sculpt as S  # noqa: E402

COAT = (118, 70, 44)
SHIRT = (222, 126, 54)
SLACKS = (224, 208, 172)
SHOES = (90, 56, 34)
SKIN = (238, 184, 142)
HAIR = (84, 52, 34)

# battle: a bone's length places its children; field: its own joint (T145)
LENGTHS = {"battle": {1: 1.35, 2: 1.3, 9: 1.35, 10: 1.35, 17: 1.35, 18: 1.35, 21: 1.5, 22: 1.5, 27: 1.5, 28: 1.5},
           "field": {2: 1.3, 3: 1.2, 10: 1.3, 15: 1.3, 19: 1.35, 20: 1.35, 23: 1.35, 24: 1.35}}
EXTRA = {"battle": [5, 6], "field": [5, 6]}                      # Yuffie's sash tails
TARGETS = {"battle": dict(skin=120, hair=200, brows=10, mouth=10), "field": dict(skin=70, hair=80, brows=4, mouth=4)}


def head(kind: str) -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind == "battle"
    return [
        Group("skin", [E((0, .17, 0), (.082, .13, .098)), E((0, .085, .03), (.066, .07, .08), k=.035),   # long face
                       E((0, .035, .05), (.038, .035, .036), k=.025),                                     # long chin
                       C((0, .165, .1), (0, .12, .14), .014, .024, k=.012),                               # big nose
                       E((-.086, .15, -.004), (.016, .032, .024), k=.01), E((.086, .15, -.004), (.016, .032, .024), k=.01),
                       C((0, -.04, -.01), (0, .07, -.01), .042, k=.03)], SKIN, t["skin"]),
        Group("hair", S.curl_cap((0, .24, -.02), (.1, .13, .1), .05 if battle else .06, n=90 if battle else 40, seed=9,
                                 lift=.08, face=50, low=-15, k=.01 if battle else .03)
              + [S.ball((x, .36 + .03 * abs(x) / .06, z), .055, k=.02) for x, z in ((-.05, 0), (.05, 0), (0, .04), (0, -.05))],
              HAIR, t["hair"]),
        Group("eyes", np.concatenate([S.disc((-.035, .17, .096), .018, .013, 6), S.disc((.035, .17, .096), .018, .013, 6)]),
              (50, 36, 28), 0),
        Group("brows", [C((-.016, .2, .098), (-.06, .206, .086), .007), C((.016, .2, .098), (.06, .206, .086), .007)],
              HAIR, t["brows"], .002),
        Group("mouth", [E((0, .075, .105), (.026, .006, .01))], (150, 70, 60), t["mouth"], .0015),
    ]


def build(kind: str) -> Kit:
    battle = kind == "battle"
    k = Kit(f"kramer/{kind}/YUFI")
    print("lengths", stretch(k, LENGTHS[kind]))
    native = kit_face.native(k, "head")
    k.remove(k.bones("head", *EXTRA[kind]) & ~native)
    for up, low in (("upperarm.L", "forearm.L"), ("upperarm.R", "forearm.R")):
        a = k.ref.joint(k.roles[up])                                      # Yuffie's shuriken and guards:
        d = k.ref.joint(k.roles[low]) - a                                 # anything well off the arm's axis
        d /= np.linalg.norm(d)
        v = k.pos.mean(1) - a
        off = np.linalg.norm(v - (v @ d)[:, None] * d, axis=1)
        k.remove(k.bones(up, low) & (off > (.09 if battle else .13)))
    arms = k.bones("upperarm.L", "forearm.L", "upperarm.R", "forearm.R")
    k.paint(k.bones("chest") | arms, COAT, floor=.5)
    loc = k.local("chest")
    k.paint(k.bones("chest") & (loc[:, 2] > 0) & (np.abs(loc[:, 0]) < .03 + .2 * np.clip(loc[:, 1] - .1, 0, None)),
            SHIRT, floor=.55)
    hands = [x for x in ("hand.L", "hand.R") if k.roles.get(x) not in (k.roles.get("forearm.L"), k.roles.get("forearm.R"))]
    k.paint(k.bones(*hands), SKIN, floor=.5)
    k.paint(k.bones("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R"), SLACKS, floor=.55 if battle else .8)
    for a, b in (("thigh.L", "shin.L"), ("shin.L", "foot.L"), ("thigh.R", "shin.R"), ("shin.R", "foot.R")):
        k.slim(a, b, 1.2)                                                 # slacks over Yuffie's bare legs
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), SHOES, floor=.5)
    if not battle:
        # Yuffie's field left forearm is mostly her shuriken (forearm and hand share bone 10):
        # a sleeve and a hand like the right arm's instead
        fl = k.roles["forearm.L"]
        k.remove(k.bones(fl))
        d = k.ref.joint(k.roles["hand.R"]) - k.ref.joint(k.roles["forearm.R"])
        d[0] = -d[0]
        k.sculpt(fl, [Group("sleeve", [S.capsule((0, 0, 0), d * .95, .06, .05)], COAT, 16),
                      Group("hand", [S.ellipsoid(d * 1.15, (.045, .06, .045))], SKIN, 12)])
    print(kind, "head", kit_face.sculpt_head(k, head(kind), 1.2 if battle else 1.65, (0, -.02, 0),
                                            eyes=(.17, .1, .115), mouth=(.075, .108, .05), native_sel=native))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    out = config.OUT / tasks.channel() / "kit"
    k = build(kind)
    glb = out / f"kramer-{kind}-YUFI.glb"
    donor = config.ROOT / "mod/models/battle/YUFI/YUFI.glb" if kind == "battle" else None
    info = k.write(glb, {"concept": "CA-14-kramer", "recipe": "mod/graphics/source/kit/kramer.py"},
                   weapons_from=donor if donor and donor.exists() else None)
    print(glb, info["triangles"], "height", round(k.ref.height, 2))
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"kramer {kind} (kit)"))

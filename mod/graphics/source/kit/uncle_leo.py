"""Uncle Leo (CA-17-uncle-leo) on Vincent's body (T168).

Vincent's long red-collared cloak is already most of Leo: the collar becomes his red
scarf, the cape strips and the coat his long brown overcoat; the trousers are brown,
the shoes black. Vincent is the tallest FF7 body; Leo is short, so the legs and spine
shrink (the build refits the animations). The head is sculpted: bald on top, grey curls
round the sides, a thick moustache.

    uv run python mod/graphics/source/kit/uncle_leo.py battle|field [VINSENT2|VINSENT3]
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

COAT = (92, 58, 44)
SCARF = (176, 40, 38)
TROUSERS = (110, 72, 46)
SHOES = (34, 30, 30)
SKIN = (236, 180, 140)
HAIR = (120, 116, 110)

# Vincent's battle skeleton (FF7's roles can't be found automatically): chest 1, head 2, hips 27
BATTLE_ROLES = {"chest": 1, "head": 2, "pelvis": 27, "upperarm.L": 40, "forearm.L": 41, "hand.L": 42,
                "upperarm.R": 45, "forearm.R": 46, "hand.R": 47, "thigh.L": 29, "shin.L": 30, "foot.L": 31,
                "toe.L": 32, "thigh.R": 34, "shin.R": 35, "foot.R": 36, "toe.R": 37}
CAPE = {"battle": list(range(4, 27)), "field": [5]}
LENGTHS = {"battle": {1: .8, 29: .72, 30: .72, 34: .72, 35: .72, 40: .85, 41: .85, 45: .85, 46: .85},
           "field": {20: .75, 21: .75, 24: .75, 25: .75}}
TARGETS = {"battle": dict(skin=130, hair=150, brows=12, tache=24, mouth=8), "field": dict(skin=70, hair=50, brows=4, tache=8, mouth=2)}


def head(kind: str) -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind == "battle"
    curls = []
    rng = np.random.default_rng(17)
    for y, span in ((.17, 105), (.125, 110)):
        for a in np.radians(np.linspace(-span, span, 9 if battle else 5)):
            curls.append(S.ball((np.sin(a) * .108, y + rng.normal(0, .006), -np.cos(a) * .105), .036 if battle else .045,
                                k=.008 if battle else .03))
    return [
        Group("skin", [E((0, .17, 0), (.1, .118, .104)), E((0, .09, .03), (.086, .072, .088), k=.04),
                       E((0, .048, .05), (.05, .036, .045), k=.03),
                       C((0, .15, .104), (0, .118, .134), .016, .024, k=.012),
                       E((-.1, .14, -.004), (.017, .032, .024), k=.01), E((.1, .14, -.004), (.017, .032, .024), k=.01),
                       C((0, -.03, -.01), (0, .07, -.01), .055, k=.03)], SKIN, t["skin"]),
        Group("hair", curls, HAIR, t["hair"]),
        Group("eyes", np.concatenate([S.disc((-.038, .17, .1), .017, .013, 6), S.disc((.038, .17, .1), .017, .013, 6)]),
              (40, 30, 24), 0),
        Group("brows", [C((-.016, .196, .101), (-.06, .2, .09), .009), C((.016, .196, .101), (.06, .2, .09), .009)],
              (70, 66, 62), t["brows"], .002),
        Group("moustache", [E((0, .1, .132 if battle else .136), (.05, .018, .02))], (80, 76, 72), t["tache"], .002),
        Group("mouth", [E((0, .072, .118), (.026, .007, .01))], (140, 66, 56), t["mouth"], .0015),
    ]


def build(kind: str, name: str | None = None) -> Kit:
    """`name`: the battle file (VINSENT, or VINSENT2/VINSENT3: the same body with the other
    camera families and their attacks, T208)."""
    battle = kind == "battle"
    name = name or ("VINSENT" if battle else "VINCENT")
    k = Kit(f"uncle-leo/{kind}/{name}", roles=BATTLE_ROLES if battle else None)
    print("lengths", stretch(k, LENGTHS[kind]))
    rgb = k.orig.mean(1)
    red = (rgb[:, 0] > rgb[:, 1] * 2.2) & (rgb[:, 0] > 18)                # Vincent's red cloak and collar
    head = k.bones("head")
    native = kit_face.native(k, "head")
    k.remove(head & ~native & ~(red & (k.pos.mean(1)[:, 1] < k.ref.joint(k.roles["head"])[1] + .12)))
    k.paint(head & ~native, SCARF, floor=.5)                                      # the high collar: the scarf
    coat = k.bones("chest", "upperarm.L", "forearm.L", "upperarm.R", "forearm.R", *CAPE[kind])
    k.paint(coat, COAT, floor=.55)
    k.paint(coat & red & (k.pos.mean(1)[:, 1] > k.ref.joint(k.roles["chest"])[1]), SCARF, floor=.5)
    k.paint(k.bones("hand.L", "hand.R"), SKIN, floor=.5)
    k.paint(k.bones("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R"), TROUSERS, floor=.5)
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), SHOES, floor=.6)
    if not battle:
        k.remove(k.bones(7))                                              # a lone cape strip down to the floor
    print(kind, "head", kit_face.sculpt_head(k, HEAD(kind), 1.15 if battle else 2.0, (0, -.05, .02),
                                            eyes=(.17, .104, .12), mouth=(.072, .12, .05), native_sel=native))
    return k


HEAD = head


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    name = sys.argv[2] if len(sys.argv) > 2 else ("VINSENT" if kind == "battle" else "VINCENT")
    out = config.OUT / tasks.channel() / "kit"
    k = build(kind, name)
    glb = out / f"uncle-leo-{kind}-{name}.glb"
    donor = config.ROOT / f"mod/models/battle/{name}/{name}.glb" if kind == "battle" else None
    info = k.write(glb, {"concept": "CA-17-uncle-leo", "recipe": "mod/graphics/source/kit/uncle_leo.py"},
                   weapons_from=donor if donor and donor.exists() else None)
    print(glb, info["triangles"], "height", round(k.ref.height, 2))
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"uncle leo {kind} (kit)"))

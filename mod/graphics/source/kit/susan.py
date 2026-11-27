"""Susan (CA-13-susan) on Aerith's body (T168).

Aerith's forms: her jacket becomes Susan's green cardigan, the dress bodice her coral
top, the long dress over the legs wide cream trousers, the boots brown loafers. The
braid goes for a sculpted curtain of long honey-blonde hair down the back.

    uv run python mod/graphics/source/kit/susan.py battle|field
"""
import sys
from pathlib import Path

import numpy as np

from fs7 import config, tasks
from fs7.modelkit import Group, Kit, preview
from fs7.modelkit import sculpt as S

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402

CARDIGAN = (112, 142, 82)
TOP = (232, 122, 98)
TROUSERS = (236, 226, 202)
LOAFERS = (112, 70, 42)
SKIN = (242, 192, 156)
HAIR = (200, 150, 84)

# Aerith's battle skeleton: the braid is 5-8, the right arm 16-18, dress back panels 25-26
BATTLE_ROLES = {"upperarm.R": 16, "forearm.R": 17, "hand.R": 18}
BATTLE = dict(braid=[5, 6, 7, 8], panels=[25, 26])
FIELD = dict(braid=[5], panels=[])
TARGETS = {"battle": dict(skin=120, hair=200, eyes=14, brows=10, mouth=10),
           "field": dict(skin=70, hair=90, eyes=8, brows=4, mouth=4)}


def head(kind: str) -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind == "battle"
    hair = [E((0, .19, -.012), (.1, .108, .108)),                                  # the crown
            E((0, .04, -.075), (.11, .21, .055), k=.03),                           # the curtain down the back
            E((-.088, .09, -.035), (.028, .14, .05), k=.03), E((.088, .09, -.035), (.028, .14, .05), k=.03),  # sides
            E((0, .245, .055), (.075, .03, .05), k=.03)]                           # a soft fringe line
    return [
        Group("skin", [E((0, .165, 0), (.085, .112, .095)), E((0, .1, .028), (.066, .064, .074), k=.035),
                       E((0, .058, .048), (.034, .03, .034), k=.025),
                       C((0, .15, .094), (0, .126, .112), .01, .013, k=.012),
                       C((0, -.03, -.01), (0, .07, -.01), .043, k=.03)], SKIN, t["skin"]),
        Group("hair", hair, HAIR, t["hair"]),
        Group("eyes", np.concatenate([S.disc((-.034, .16, .094), .017, .012, 6), S.disc((.034, .16, .094), .017, .012, 6)]),
              (60, 44, 34), 0),
        Group("brows", [C((-.016, .19, .095), (-.055, .192, .086), .006), C((.016, .19, .095), (.055, .192, .086), .006)],
              (140, 96, 56), t["brows"], .002),
        Group("mouth", [E((0, .085, .1), (.024, .006, .01))], (190, 86, 80), t["mouth"], .0015),
    ]


def build(kind: str) -> Kit:
    battle = kind == "battle"
    k = Kit(f"susan/{kind}/EARITH", roles=BATTLE_ROLES if battle else None)
    m = BATTLE if battle else FIELD
    native = kit_face.native(k, "head")
    k.remove(k.bones("head", *m["braid"]) & ~native)
    rgb = k.orig.mean(1)
    jacket = rgb[:, 1] < rgb[:, 0] * .4                                    # Aerith's red jacket (her dress is pink)
    arms = k.bones("upperarm.L", "forearm.L", "upperarm.R", "forearm.R")
    k.paint(k.bones("chest") | arms, TOP, floor=.5)
    k.paint((k.bones("chest") | arms) & jacket, CARDIGAN, floor=.5)
    k.paint(arms, CARDIGAN, floor=.5)                                      # long cardigan sleeves
    k.paint(k.bones("hand.L", "hand.R"), SKIN, floor=.5)
    legs = k.bones("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R", *m["panels"])
    k.paint(legs, TROUSERS, floor=.55)
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R") | (legs & k.dark(30) & ~k.bones("pelvis")), LOAFERS, floor=.5)
    print(kind, "head", kit_face.sculpt_head(k, head(kind), 1.08 if battle else 2.0, (0, -.02, 0),
                                            eyes=(.16, .096, .11), mouth=(.085, .1, .045), native_sel=native))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    out = config.OUT / tasks.channel() / "kit"
    k = build(kind)
    glb = out / f"susan-{kind}-EARITH.glb"
    info = k.write(glb, {"concept": "CA-13-susan", "recipe": "mod/graphics/source/kit/susan.py"})
    print(glb, info["triangles"])
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"susan {kind} (kit)"))

"""Frank Costanza (CA-18-frank) on Cid's body (T168).

Cid's forms, a little shorter: a maroon button cardigan over a white collar, khaki
trousers, brown shoes; a sculpted head with Frank's grey-brown curls, heavy brows and a
scowl. Cid's head, goggles and cigarette go with his head bone.

    uv run python mod/graphics/source/kit/frank.py battle|field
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

CARDIGAN = (128, 34, 40)
COLLAR = (238, 236, 228)
KHAKI = (182, 158, 118)
SHOES = (110, 64, 36)
SKIN = (236, 178, 140)
HAIR = (150, 126, 96)
BUTTONS = (210, 200, 180)

LENGTHS = {"battle": {19: .9, 20: .9, 25: .9, 26: .9}, "field": {16: .9, 17: .9, 20: .9, 21: .9}}
TARGETS = {"battle": dict(skin=130, hair=170, brows=12, mouth=10), "field": dict(skin=70, hair=60, brows=4, mouth=4)}


def head(kind: str) -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind == "battle"
    return [
        Group("skin", [E((0, .165, 0), (.09, .118, .1)), E((0, .09, .03), (.078, .07, .085), k=.035),
                       E((0, .05, .05), (.046, .036, .04), k=.025),
                       C((0, .155, .1), (0, .12, .135), .014, .022, k=.012),
                       E((-.092, .15, -.004), (.017, .032, .024), k=.01), E((.092, .15, -.004), (.017, .032, .024), k=.01),
                       C((0, -.03, -.01), (0, .07, -.01), .05, k=.03)], SKIN, t["skin"]),
        Group("hair", S.curl_cap((0, .2, -.015), (.1, .1, .105), .042 if battle else .055, n=100 if battle else 40,
                                 seed=12, lift=.02, face=62, low=-30, k=.008 if battle else .03), HAIR, t["hair"]),
        Group("eyes", np.concatenate([S.disc((-.036, .165, .1), .017, .013, 6), S.disc((.036, .165, .1), .017, .013, 6)]),
              (40, 30, 24), 0),
        Group("brows", [C((-.014, .19, .102), (-.06, .2, .09), .009), C((.014, .19, .102), (.06, .2, .09), .009)],
              (110, 92, 72), t["brows"], .002),
        Group("mouth", [E((0, .08, .11), (.028, .007, .01))], (140, 70, 60), t["mouth"], .0015),
    ]


def build(kind: str) -> Kit:
    battle = kind == "battle"
    k = Kit(f"frank/{kind}/CID")
    print("lengths", stretch(k, LENGTHS[kind]))
    native = kit_face.native(k, "head")
    k.remove(k.bones("head") & ~native)
    arms = k.bones("upperarm.L", "forearm.L", "upperarm.R", "forearm.R")
    torso = k.bones("chest") | (k.bones("pelvis") & (k.pos.mean(1)[:, 1] > k.ref.joint(k.roles["pelvis"])[1] - .02))
    torso |= np.isin(k.bone, [b for b in set(k.bone.tolist()) if b not in set(k.roles.values())
                              and k.ref.joint(b)[1] > .9])                # Cid's belt pieces
    k.paint(torso | arms, CARDIGAN, floor=.55)
    loc = k.local("chest")
    neck_y = k.ref.joint(k.roles["head"])[1]
    k.paint(k.bones("chest") & (loc[:, 2] > 0) & (np.abs(loc[:, 0]) < .1) & (k.pos.mean(1)[:, 1] > neck_y - .08), COLLAR, floor=.6)
    k.paint(k.bones("hand.L", "hand.R"), SKIN, floor=.5)
    k.paint(k.bones("thigh.L", "shin.L", "thigh.R", "shin.R") | (k.bones("pelvis") & ~torso), KHAKI, floor=.55)
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), SHOES, floor=.5)
    print(kind, "head", kit_face.sculpt_head(k, head(kind), 1.15 if battle else 2.0, (0, -.03, 0),
                                            eyes=(.165, .104, .115), mouth=(.08, .112, .05), native_sel=native))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    out = config.OUT / tasks.channel() / "kit"
    k = build(kind)
    glb = out / f"frank-{kind}-CID.glb"
    donor = config.ROOT / "mod/models/battle/CID/CID.glb" if kind == "battle" else None
    info = k.write(glb, {"concept": "CA-18-frank", "recipe": "mod/graphics/source/kit/frank.py"},
                   weapons_from=donor if donor and donor.exists() else None)
    print(glb, info["triangles"], "height", round(k.ref.height, 2))
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"frank {kind} (kit)"))

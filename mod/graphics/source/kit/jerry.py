"""Jerry (CA-10-jerry) on Cloud's body: the model kit's first recipe (T163).

FF7's Cloud gives the body its forms and shading; the trousers become slimmer light jeans,
the boots white sneakers, the sleeveless top and bare arms a plum sport coat over a light
blue shirt, the gloves bare hands, and the pauldron goes. The head is sculpted: a long
oval face, a big nose, heavy brows and the curly pompadour.

    uv run python mod/graphics/source/kit/jerry.py battle      # -> out/<branch>/kit/jerry-battle-CLOUD.glb + sheet
    uv run fs7 model intake out/<branch>/kit/jerry-battle-CLOUD.glb --as jerry/battle/CLOUD
"""
import sys
from pathlib import Path

import numpy as np

from fs7 import config, tasks
from fs7.modelkit import Group, Kit, preview
from fs7.modelkit import sculpt as S

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402

COAT = (120, 80, 92)
SHIRT = (176, 200, 236)
JEANS = (112, 138, 182)
SNEAKERS = (240, 238, 230)
SKIN = (236, 176, 128)
HAIR = (66, 40, 28)
BELT = (60, 40, 30)


# triangle targets per head part: battle (about 450 in all), field (about 110)
TARGETS = {"hi": dict(skin=110, hair=124, eyes=24, pupils=12, brows=12, mouth=10),
           "battle": dict(skin=170, hair=184, eyes=24, pupils=12, brows=16, mouth=12),
           "field": dict(skin=84, hair=76, eyes=8, pupils=4, brows=6, mouth=4)}


def head(kind: str = "battle") -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind != "field"
    return [
        Group("skin", [E((0, .165, 0), (.092, .125, .104)),                      # long oval skull
                       E((0, .095, .03), (.074, .075, .085), k=.035),             # jaw and cheeks
                       E((0, .05, .062), (.04, .034, .038), k=.025),              # chin
                       C((0, .152, .1), (0, .118, .132), .013, .021, k=.012),     # the nose
                       ] + ([E((-.096, .15, -.004), (.016, .031, .024), k=.01),  # ears (battle only: at
                             E((.096, .15, -.004), (.016, .031, .024), k=.01)]     # field size they spike)
                            if battle else []) + [
                       C((0, -.03, -.012), (0, .08, -.012), .052, k=.03)],        # neck
              SKIN, t["skin"]),
        Group("hair", S.curl_cap((0, .19, -.005), (.1, .12, .112), .042, n=110, lift=.05, face=58, low=-40)
              if battle else
              [E((0, .2, -.02), (.108, .1, .112)),                              # field: a few big lobes
               E((0, .27, .05), (.085, .06, .07), k=.03),                         # the pompadour
               E((-.075, .23, -.01), (.05, .07, .08), k=.03), E((.075, .23, -.01), (.05, .07, .08), k=.03),
               E((0, .17, -.085), (.095, .09, .05), k=.03)],                      # back, down to the nape
              HAIR if battle else (98, 62, 42), t["hair"]),
        # field heads are a few dozen pixels: dark eyes read, whites and pupils don't
        Group("eyes", [E((-.037, .163, .094), (.02, .012, .012)), E((.037, .163, .094), (.02, .012, .012))],
              (244, 240, 230) if battle else (40, 26, 20), t["eyes"], .0015),
    ] + ([
        Group("pupils", [E((-.035, .163, .105), (.008, .009, .005)), E((.035, .163, .105), (.008, .009, .005))],
              (36, 24, 18), t["pupils"], .0015)] if battle else []) + [
        Group("brows", [C((-.018, .186, .104), (-.062, .191, .092), .0075),
                        C((.018, .186, .104), (.062, .191, .092), .0075)], (52, 32, 24), t["brows"], .002),
        Group("mouth", [E((0, .077, .112), (.028, .006, .01))], (128, 58, 48), t["mouth"], .0015),
    ]


def build(kind: str, model: str = "CLOUD") -> Kit:
    k = Kit(f"jerry/{kind}/{model}")
    battle = kind == "battle"
    native = kit_face.native(k, "head")
    k.remove(k.bones("head") & ~native)                                   # Cloud's head and hair; his eyes stay
    k.remove(k.bones("upperarm.L") & (k.grey() | k.dark(28)))             # the pauldron
    if model == "HICLOUD":                                                # its finer pauldron: off the arm's axis
        a = k.ref.joint(k.roles["upperarm.L"])
        d = k.ref.joint(k.roles["forearm.L"]) - a
        d /= np.linalg.norm(d)
        v = k.pos.mean(1) - a
        off = np.linalg.norm(v - (v @ d)[:, None] * d, axis=1)
        k.remove(k.bones("upperarm.L") & (off > .075))
        k.remove(k.bones("chest") & (k.pos.mean(1)[:, 0] > .1) & (k.pos.mean(1)[:, 1] > a[1] - .02) & k.dark(40))
    k.paint(k.bones("chest", "upperarm.L", "forearm.L", "upperarm.R", "forearm.R"), COAT, floor=.45)
    loc = k.local("chest")
    w = .02 if battle else .04
    vee = k.bones("chest") & (loc[:, 2] > 0) & (np.abs(loc[:, 0]) < w + .16 * np.clip(loc[:, 1] + .05, 0, None)) \
        & (loc[:, 1] > -.05)
    k.paint(vee, SHIRT)
    k.paint(k.bones("hand.L", "hand.R"), SKIN, floor=.45)
    k.paint(k.bones("thigh.L", "shin.L", "thigh.R", "shin.R", "pelvis"), JEANS)   # Cloud's boot tops too: low sneakers
    k.paint(k.bones("pelvis") & k.dark(18), BELT)
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), SNEAKERS, floor=.4)
    for a, b in (("thigh.L", "shin.L"), ("shin.L", "foot.L"), ("thigh.R", "shin.R"), ("shin.R", "foot.R")):
        k.slim(a, b, .8)                                                  # jeans, not Cloud's baggy trousers
    if kind == "field":
        for arm, fore in (("upperarm.L", "forearm.L"), ("upperarm.R", "forearm.R")):
            # Cloud's pointed shoulder puffs read as spikes in a coat: a sculpted sleeve instead
            k.remove(k.bones(arm))
            d = k.ref.joint(k.roles[fore]) - k.ref.joint(k.roles[arm])
            k.sculpt(arm, [Group("sleeve", [S.capsule((0, .02, 0), d * 1.02, .085, .07)], COAT, 14)])
    if model == "HICLOUD":
        face = k.keep & native                        # the native face is not decimated (it would lose its texture)
        k.keep &= ~face
        k.reduce(.7)                                  # the body must fit the 61,440-byte party slot with the head
        k.keep |= face
    look = "hi" if model == "HICLOUD" else kind
    print("head", kit_face.sculpt_head(k, head(look), 1.1 if battle else 2.0, eyes=(.163, .105, .11),
                                       mouth=(.077, .115, .05), native_sel=native))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    model = sys.argv[2] if len(sys.argv) > 2 else "CLOUD"
    k = build(kind, model)
    out = config.OUT / tasks.channel() / "kit"
    glb = out / f"jerry-{kind}-{model}.glb"
    donor = config.ROOT / f"mod/models/battle/{model}/{model}.glb" if kind == "battle" else None
    info = k.write(glb, {"concept": "CA-10-jerry", "recipe": "mod/graphics/source/kit/jerry.py"},
                   weapons_from=donor if donor and donor.exists() else None)
    print(glb, info)
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"jerry {kind} {model} (kit)"))

"""Newman (CA-20-newman) on Sephiroth's battle model (T168): the villain.

Sephiroth's long coat is already Newman's navy greatcoat (with its tails); his hair chains
and head go. Newman is short and rotund: legs and spine shrink, the torso, hips and
thighs widen. A grey-blue mail shirt in the opening, black gloves and boots, a brown
mailbag on the hip with its strap; the head is sculpted round and chubby, with tight dark
curls and glasses.

    uv run python mod/graphics/source/kit/newman.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kit_stretch import stretch  # noqa: E402
import kit_face  # noqa: E402

from fs7 import config, intake, tasks  # noqa: E402
from fs7.modelkit import Group, Kit, preview  # noqa: E402
from fs7.modelkit import sculpt as S  # noqa: E402

COAT = (58, 58, 98)
SHIRT = (156, 164, 186)
TROUSERS = (50, 50, 84)
BLACK = (30, 28, 32)
BAG = (122, 74, 40)
SKIN = (238, 178, 136)
HAIR = (44, 30, 24)
RIMS = (70, 60, 56)

ROLES = {"chest": 1, "head": 2, "pelvis": 21, "upperarm.L": 40, "forearm.L": 41, "hand.L": 42,
         "upperarm.R": 45, "forearm.R": 46, "hand.R": 47, "thigh.L": 23, "shin.L": 24, "foot.L": 25, "toe.L": 26,
         "thigh.R": 34, "shin.R": 35, "foot.R": 36, "toe.R": 37}
HAIR_CHAINS = list(range(3, 21))
TAILS = [28, 30, 32]
LENGTHS = {1: .85, 23: .75, 24: .75, 34: .75, 35: .75}


def head(field: bool = False) -> list[Group]:
    t = (50, 60, 4) if field else (120, 150, 8)
    E, C = S.ellipsoid, S.capsule
    rim = lambda x: S.rim((x, .165, .118), .03, .024, .006, 8)
    return [
        Group("skin", [E((0, .16, 0), (.105, .115, .105)), E((0, .085, .03), (.1, .075, .095), k=.04),     # round, chubby
                       E((0, .04, .045), (.07, .04, .06), k=.03),                                          # double chin
                       C((0, .145, .105), (0, .125, .125), .015, .02, k=.012),
                       E((-.104, .15, 0), (.017, .03, .024), k=.01), E((.104, .15, 0), (.017, .03, .024), k=.01),
                       C((0, -.03, -.01), (0, .07, -.01), .07, k=.035)], SKIN, t[0]),
        Group("hair", S.curl_cap((0, .19, -.015), (.105, .1, .108), .036, n=110 if not field else 40, seed=21, face=60, low=-25, k=.006),
              HAIR, t[1]),
        Group("glasses", np.concatenate([rim(-.043), rim(.043), S.strip([(-.013, .167, .119), (.013, .167, .119)], .005),
                                         S.strip([(-.073, .167, .113), (-.104, .162, .03)], .005),
                                         S.strip([(.073, .167, .113), (.104, .162, .03)], .005)]), RIMS, 0),
        Group("eyes", np.concatenate([S.disc((-.042, .163, .109), .014, .011, 6), S.disc((.042, .163, .109), .014, .011, 6)]),
              (40, 30, 26), 0),
        Group("mouth", [E((0, .078, .118), (.03, .007, .01))], (150, 70, 60), t[2], .0015),
    ]


def build() -> Kit:
    roles = intake.ff7_roles

    def safe(ref):
        try:
            return roles(ref)
        except ValueError:
            return {}
    intake.ff7_roles = safe
    try:
        k = Kit("newman/battle/SEFIROS", roles=ROLES)
    finally:
        intake.ff7_roles = roles
    print("lengths", stretch(k, LENGTHS))
    native = kit_face.native(k, "head")
    k.remove(k.bones("head", *HAIR_CHAINS) & ~native)                    # Sephiroth's eyes stay
    for b, f in (("chest", (1.45, 1, 1.4)), ("pelvis", (1.45, 1, 1.45))):
        k.scale(k.bones(b), f, about=k.ref.joint(k.roles[b]))           # rotund
    for b, c in (("thigh.L", "shin.L"), ("thigh.R", "shin.R")):
        k.slim(b, c, 1.35)
    c = k.pos.mean(1)
    k.paint(k.bones("chest", "upperarm.L", "forearm.L", "upperarm.R", "forearm.R", *TAILS), COAT, floor=.55)
    loc = k.local("chest")
    neck_y = k.ref.joint(k.roles["head"])[1]
    k.paint(k.bones("chest") & (loc[:, 2] > .02) & (np.abs(loc[:, 0]) < .03 + .25 * np.clip(c[:, 1] - neck_y + .45, 0, None)),
            SHIRT, floor=.6)
    k.paint(k.bones("hand.L", "hand.R"), BLACK, floor=.6)                # gloves
    k.paint(k.bones("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R"), TROUSERS, floor=.55)
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), BLACK, floor=.6)
    # the mailbag on the left hip, its strap across the chest
    k.sculpt("pelvis", [Group("bag", [S.box((.24, -.02, .04), (.05, .1, .12), round_=.02)], BAG, 30)])
    k.sculpt("chest", [Group("strap", [S.capsule((-.2, .35, .1), (.22, -.05, .12), .018, k=0)], BAG, 16)])
    print("head", kit_face.sculpt_head(k, head(), 1.2, (0, -.04, .02), eyes=(.163, .112, .12),
                                       mouth=(.078, .118, .05), native_sel=native))
    return k


FIELD_ROLES = {"pelvis": 1, "chest": 2, "head": 3, "upperarm.L": 8, "forearm.L": 9, "hand.L": 10,
               "upperarm.R": 13, "forearm.R": 14, "hand.R": 15, "thigh.L": 17, "shin.L": 18, "foot.L": 19,
               "thigh.R": 21, "shin.R": 22, "foot.R": 23}
FIELD_LENGTHS = {17: .75, 18: .75, 21: .75, 22: .75}
FIELD = {"SEPHIROTH": "NIVL-03", "SEPHIROTH-MASAMUNE": "KURO_8-11", "SEPHIROTH-FIRE": "NVMKIN22-06",
         "SEPHIROTH-BOOK": "SININB31-01"}


def build_field(variant: str = "SEPHIROTH") -> Kit:
    """Newman on Sephiroth's field rigs (T190): the same tailoring as the battle model at field
    scale; the variant's prop (the Masamune, the flames, the book) stays FF7's."""
    k = Kit(f"newman/field/{variant}", roles=FIELD_ROLES)
    print("lengths", stretch(k, FIELD_LENGTHS))
    native = kit_face.native(k, "head")
    k.remove(k.bones("head") & ~native)                                   # Sephiroth's head and long hair
    for b, f in (("chest", (1.4, 1, 1.35)), ("pelvis", (1.4, 1, 1.4))):
        k.scale(k.bones(b), f, about=k.ref.joint(k.roles[b]))
    c = k.pos.mean(1)
    k.paint(k.bones("chest", "upperarm.L", "forearm.L", "upperarm.R", "forearm.R", 5), COAT, floor=.55)
    loc = k.local("chest")
    k.paint(k.bones("chest") & (loc[:, 2] > .02) & (np.abs(loc[:, 0]) < .07), SHIRT, floor=.6)
    hands = k.bones("hand.L", "hand.R") & (k.pos.mean(1)[:, 1] > .55) & (np.abs(c[:, 2]) < .2)
    k.paint(hands, BLACK, floor=.6)
    k.paint(k.bones("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R"), TROUSERS, floor=.55)
    k.paint(k.bones("foot.L", "foot.R"), BLACK, floor=.6)
    k.sculpt("pelvis", [Group("bag", [S.box((.22, -.03, .04), (.05, .09, .11), round_=.02)], BAG, 12)])
    print("head", kit_face.sculpt_head(k, head(field=True), 2.0, (0, -.05, .02), eyes=(.163, .112, .12),
                                       mouth=(.078, .118, .05), native_sel=native))
    return k


if __name__ == "__main__":
    out = config.OUT / tasks.channel() / "kit"
    if len(sys.argv) > 1 and sys.argv[1] == "field":
        for v in sys.argv[2:] or FIELD:
            k = build_field(v)
            glb = out / f"newman-field-{v}.glb"
            info = k.write(glb, {"concept": "CA-20-newman", "recipe": "mod/graphics/source/kit/newman.py"})
            print(glb, info["triangles"], "height", round(k.ref.height, 2))
            preview.sheet(glb, "field", glb.with_suffix(".png"), head=FIELD_ROLES["head"], title=f"newman field {v} (kit)")
        sys.exit()
    k = build()
    glb = out / "newman-battle-SEFIROS.glb"
    info = k.write(glb, {"concept": "CA-20-newman", "recipe": "mod/graphics/source/kit/newman.py"})
    print(glb, info["triangles"], "height", round(k.ref.height, 2))
    print(preview.sheet(glb, "battle", glb.with_suffix(".png"), head=ROLES["head"], title="newman battle (kit)"))

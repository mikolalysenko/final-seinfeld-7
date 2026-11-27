"""Peterman (CA-16-peterman) on Cait Sith (T168): a toy-sized Peterman on a stuffed tiger.

docs/RIGS.md "Peterman on a stuffed tiger": the cat rider's bones are Peterman (safari
jacket, silk neckerchief, jodhpurs, riding boots, a sculpted head with swept silver hair
and a square jaw), the moogle's the stuffed tiger rearing on wheeled plinths (orange with
black stripes, a cream belly, glass eyes). Cait's cape and tail go.

    uv run python mod/graphics/source/kit/peterman.py battle
"""
import sys
from pathlib import Path

import numpy as np

from fs7 import config, intake, tasks
from fs7.modelkit import Group, Kit, preview
from fs7.modelkit import sculpt as S

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402

TIGER = (204, 118, 34)
STRIPE = (42, 32, 24)
CREAM = (232, 216, 176)
PLINTH = (90, 58, 32)
WHEEL = (28, 28, 28)
JACKET = (176, 150, 96)
SILK = (160, 40, 48)
JODHPUR = (203, 187, 140)
BOOT = (74, 42, 24)
SKIN = (232, 184, 150)
HAIR = (212, 212, 220)

# docs/RIGS.md bone mapping (battle, KETCY)
B = dict(tiger_body=[7], tiger_face=[40], tiger_mouth=[42], forelegs=[10, 11, 45, 46], hindlegs=[2, 3, 5, 6],
         feet=[3, 6], torso=14, head=15, arms=[18, 19, 23, 24], hands=[20, 25], legs=[29, 30, 37, 38],
         boots=[31, 39], hidden=[27, 33, 34, 35])


def peterman_head(field: bool = False) -> list[Group]:
    n = (lambda b, f: f if field else b)
    E, C = S.ellipsoid, S.capsule
    return [
        Group("skin", [E((0, .16, 0), (.085, .115, .095)), E((0, .085, .03), (.078, .07, .085), k=.03),   # square jaw
                       E((0, .045, .05), (.06, .03, .045), k=.02),
                       C((0, .15, .095), (0, .118, .12), .012, .018, k=.012),
                       C((0, -.03, -.01), (0, .07, -.01), .045, k=.03)], SKIN, n(110, 50)),
        Group("hair", [E((0, .21, -.02), (.098, .085, .11)), E((0, .245, .03), (.085, .05, .08), k=.03),
                       E((-.08, .17, -.03), (.03, .07, .07), k=.02), E((.08, .17, -.03), (.03, .07, .07), k=.02)],
              HAIR, n(90, 30)),
        Group("eyes", np.concatenate([S.disc((-.033, .16, .092), .015, .011, 6), S.disc((.033, .16, .092), .015, .011, 6)]),
              (40, 32, 28), 0),
        Group("brows", [C((-.014, .185, .094), (-.055, .19, .084), .007), C((.014, .185, .094), (.055, .19, .084), .007)],
              (150, 150, 160), n(10, 4), .002),
        Group("mouth", [E((0, .08, .1), (.026, .006, .01))], (150, 76, 66), n(8, 2), .0015),
    ]


def build() -> Kit:
    roles = intake.ff7_roles

    def safe(ref):                       # Cait Sith's two bodies defeat FF7's role finder: the map is B
        try:
            return roles(ref)
        except ValueError:
            return {}
    intake.ff7_roles = safe
    try:
        k = Kit("peterman/battle/KETCY")
    finally:
        intake.ff7_roles = roles
    native = kit_face.native(k, B["head"])
    k.remove(k.bones(B["head"], *B["hidden"]) & ~native)
    c = k.pos.mean(1)
    # the stuffed tiger is sculpted: the moogle's round body and face go, its limbs stay as the legs
    k.remove(k.bones(*B["tiger_body"], *B["tiger_face"], *B["tiger_mouth"]))
    limbs = k.bones(*B["forelegs"], *B["hindlegs"])
    k.paint(limbs, TIGER, floor=.6)
    k.paint(k.bones(B["torso"], *B["arms"]), JACKET, floor=.55)              # Peterman: safari jacket,
    k.paint(k.bones(*B["hands"]), SKIN, floor=.55)                           # jodhpurs, riding boots
    k.paint(k.bones(*B["legs"]), JODHPUR, floor=.55)
    k.paint(k.bones(*B["boots"]), BOOT, floor=.55)
    E, Cp = S.ellipsoid, S.capsule
    stripes = []
    for y in (.15, .32, .5, .66):                      # dark bands round the barrel, front left open for the belly
        for side in (-1, 1):
            stripes.append(E((side * .37, y, -.05), (.05, .035, .26), rot=(0, 0, side * 12)))
        stripes.append(E((0, y + .04, -.33), (.22, .03, .05)))
    k.sculpt(B["tiger_body"][0], [
        Group("body", [E((0, .4, -.04), (.4, .5, .36))], TIGER, 120),
        Group("belly", [E((0, .36, .2), (.27, .38, .2))], CREAM, 50),
        Group("stripes", stripes, STRIPE, 90),
        Group("tail", [Cp((0, .05, -.35), (0, -.25, -.6), .05, .04, k=0), Cp((0, -.25, -.6), (.05, -.45, -.5), .04, .035, k=0)],
              TIGER, 30)])
    k.sculpt(B["tiger_face"][0], [
        Group("head", [E((0, .16, .1), (.25, .22, .22))], TIGER, 90),
        Group("muzzle", [E((0, .06, .29), (.14, .09, .09)), E((0, -.01, .25), (.1, .05, .07), k=.02)], CREAM, 40),
        Group("nose", [E((0, .11, .37), (.045, .028, .02))], STRIPE, 12),
        Group("ears", [E((-.19, .36, .04), (.07, .08, .035)), E((.19, .36, .04), (.07, .08, .035))], TIGER, 24),
        Group("head stripes", [E((-.12, .3, .2), (.03, .06, .02), rot=(0, 0, 20)), E((.12, .3, .2), (.03, .06, .02), rot=(0, 0, -20)),
                               E((0, .34, .18), (.025, .05, .02))], STRIPE, 24),
        Group("glass", [S.ball((-.1, .2, .29), .035), S.ball((.1, .2, .29), .035)], (232, 192, 64), 24),
        Group("pupils", np.concatenate([S.disc((-.1, .2, .327), .012, .022, 5), S.disc((.1, .2, .327), .012, .022, 5)]),
              STRIPE, 0)])
    # wheeled plinths under the hind paws
    for f in B["feet"]:
        o = k.ref.joint(f)
        p = c[k.bones(f)]
        bottom = p[:, 1].min() - o[1] if len(p) else -.05
        k.sculpt(f, [Group("plinth", [S.box((0, bottom - .03, 0), (.09, .025, .12), round_=.01)], PLINTH, 24),
                     Group("wheels", [S.capsule((-.1, bottom - .06, z), (.1, bottom - .06, z), .035, k=0) for z in (-.08, .08)],
                           WHEEL, 32)])
    # Peterman's neckerchief and head on the rider
    k.sculpt(B["torso"], [Group("silk", [S.ellipsoid((0, .12, .05), (.05, .03, .04))], SILK, 16)])
    print("head", kit_face.sculpt_head(k, peterman_head(), 1.0, eyes=(.16, .095, .1), mouth=(.08, .1, .045),
                                       native_sel=native, bone=B["head"]))
    return k


# field (KETCY): the moogle is one body bone (1) with arms 4 and 7 and haunches 24-25 / 27-28; the
# rider has a body (9), a head (10) and arms 13-15 / 20-22 (docs/RIGS.md): the tiger sits up
FIELD = dict(moogle=1, cat_tail=[17], forelegs=[4, 7], haunches=[24, 25, 27, 28], torso=9, head=10,
             arms=[13, 14, 20, 21], hands=[15, 22])


def build_field() -> Kit:
    real = intake.ff7_roles
    intake.ff7_roles = lambda ref: {}
    try:
        k = Kit("peterman/field/KETCY", roles={"head": FIELD["head"], "chest": FIELD["torso"]})
    finally:
        intake.ff7_roles = real
    native = kit_face.native(k, FIELD["head"])
    k.remove(k.bones(FIELD["moogle"], *FIELD["cat_tail"]) | (k.bones(FIELD["head"]) & ~native))
    k.paint(k.bones(*FIELD["forelegs"], *FIELD["haunches"]), TIGER, floor=.6)
    k.paint(k.bones(FIELD["torso"], *FIELD["arms"]), JACKET, floor=.55)
    k.paint(k.bones(*FIELD["hands"]), SKIN, floor=.55)
    o = k.ref.joint(FIELD["moogle"])
    at = lambda *p: tuple(np.array(p) - o)              # world (model) positions -> the body bone's frame
    E = S.ellipsoid
    stripes = [E(at(side * .5, y, -.1), (.05, .04, .3), rot=(0, 0, side * 12)) for y in (.45, .7, .95) for side in (-1, 1)]
    k.sculpt(FIELD["moogle"], [
        Group("body", [E(at(0, .62, -.12), (.5, .55, .5))], TIGER, 60),
        Group("belly", [E(at(0, .6, .25), (.33, .4, .2))], CREAM, 24),
        Group("stripes", stripes, STRIPE, 30),
        Group("head", [E(at(0, 1.1, .3), (.3, .26, .26))], TIGER, 40),
        Group("muzzle", [E(at(0, 1.0, .53), (.17, .1, .1))], CREAM, 16),
        Group("ears", [E(at(-.22, 1.33, .25), (.08, .09, .04)), E(at(.22, 1.33, .25), (.08, .09, .04))], TIGER, 12),
        Group("glass", [S.ball(at(-.12, 1.15, .53), .045), S.ball(at(.12, 1.15, .53), .045)], (232, 192, 64), 12),
        Group("nose", [E(at(0, 1.06, .62), (.05, .03, .02))], STRIPE, 6),
        Group("tail", [S.capsule(at(0, .2, -.6), at(.3, .05, -.8), .06, .05, k=0)], TIGER, 12)])
    print("field head", kit_face.sculpt_head(k, peterman_head(True), 2.0, (0, -.08, 0), eyes=(.16, .095, .1),
                                             mouth=(.08, .1, .045), native_sel=native, bone=FIELD["head"]))
    return k


if __name__ == "__main__":
    out = config.OUT / tasks.channel() / "kit"
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    k = build() if kind == "battle" else build_field()
    glb = out / f"peterman-{kind}-KETCY.glb"
    info = k.write(glb, {"concept": "CA-16-peterman", "recipe": "mod/graphics/source/kit/peterman.py"})
    print(glb, info["triangles"])
    print(preview.sheet(glb, kind, glb.with_suffix(".png"), head=B["head"] if kind == "battle" else FIELD["head"],
                        title=f"peterman {kind} (kit)"))

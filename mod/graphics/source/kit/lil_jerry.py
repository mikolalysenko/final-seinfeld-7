"""Lil Jerry (CA-15-lil-jerry), the fighting rooster, on Red XIII's body (T166).

Red XIII's forms and shading, re-read as a rooster (docs/RIGS.md option a): chestnut body
and gold hackles, the front legs are the wings (dark primaries at the "paws"), the hind
legs slim yellow shanks, Red's head, mane and tail go for a sculpted rooster head (comb,
wattles, beak) and a black sickle tail. The battle file keeps the installed comb weapons.

    uv run python mod/graphics/source/kit/lil_jerry.py battle|field
"""
import sys

import numpy as np

from fs7 import config, tasks
from fs7.modelkit import Group, Kit, preview
from fs7.modelkit import sculpt as S

BODY = (176, 76, 34)
HACKLE = (214, 140, 52)
WING = (140, 58, 30)
PRIMARY = (66, 44, 34)
SHANK = (226, 178, 64)
COMB = (214, 34, 34)
BEAK = (232, 188, 70)
TAIL = (30, 34, 30)

# Red XIII's battle bones (the rig spec mod/rigs/lil-jerry-battle.toml)
BATTLE = dict(rump=1, chest=3, neck=4, head=15, comb_bone=5, mane=[5, 7, 11], tail=[35, 36, 37, 38, 39, 40],
              wings=[[17, 18, 19, 20, 21], [23, 24, 25, 26, 27]], legs=[[29, 30, 31, 32, 33], [42, 43, 44, 45, 46]])
# Red XIII's field bones: the head (bone 3) carries the mane too
FIELD = dict(rump=1, chest=2, neck=None, head=3, comb_bone=3, mane=[], tail=[22, 24],
             wings=[[6, 7, 8, 9], [12, 13, 14, 15]], legs=[[17, 18, 19, 20], [26, 27, 28, 29]])


def head(battle: bool) -> list[Group]:
    """The rooster's head in bone 5's frame, where the equipped combs sit on it (battle: the
    comb is the weapon, T157; the field model, which has none, gets a sculpted one)."""
    E, C = S.ellipsoid, S.capsule
    g = [
        Group("head", [E((0, .17, .15), (.07, .075, .085))], BODY, 70 if battle else 24),
        Group("hackles", [C((0, .12, -.2), (0, .15, .08), .1, .068, k=0)], HACKLE, 60 if battle else 20),
        Group("wattles", [E((-.02, .07, .23), (.02, .04, .022)), E((.02, .07, .23), (.02, .04, .022))],
              COMB, 24 if battle else 8),
        Group("beak", [C((0, .16, .22), (0, .13, .3), .028, .006, k=0)], BEAK, 16 if battle else 6),
    ]
    if not battle:
        g.append(Group("comb", [S.ball((0, .25 + .012 * np.sin(i), .2 - .03 * i), .03 + .006 * (i % 2), k=.01)
                                for i in range(5)], COMB, 16))
    if battle:
        side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T
        eye = np.concatenate([(S.disc((0, 0, 0), .016, .016, 6) @ side) * np.array([s, 1, 1])
                              + np.array([s * .068, .185, .175]) for s in (-1, 1)])
        g.append(Group("eyes", eye, (240, 200, 70), 0))
    return g


def tail(battle: bool) -> list[Group]:
    feathers = []
    for i, (x, lift, back) in enumerate(((-.05, .32, .2), (0, .42, .26), (.05, .32, .2), (-.025, .24, .3), (.025, .24, .3))):
        pts = [(x, 0, 0), (x * 1.2, lift * .7, -back * .5), (x * 1.3, lift, -back), (x * 1.3, lift * .85, -back * 1.4)]
        feathers += [S.capsule(a, b, .03, .022, k=.01) for a, b in zip(pts[:-1], pts[1:])]
    return [Group("tail", feathers, TAIL, 90 if battle else 24)]


def build(kind: str) -> Kit:
    battle = kind == "battle"
    k = Kit(f"lil-jerry/{kind}/{'RED13' if battle else 'RED'}")
    m = BATTLE if battle else FIELD
    k.remove(k.bones(m["head"], *m["mane"], *m["tail"]))
    k.paint(k.bones(m["rump"], m["chest"]), BODY, floor=.5)
    if m["neck"] is not None:
        k.paint(k.bones(m["neck"]), HACKLE, floor=.5)
    for wing in m["wings"]:
        k.paint(k.bones(*wing[:3]), WING, floor=.5)
        k.paint(k.bones(*wing[3:]), PRIMARY, floor=.5)
    for leg in m["legs"]:
        k.paint(k.bones(leg[0]), BODY, floor=.5)
        k.paint(k.bones(*leg[1:]), SHANK, floor=.55)
        for a, b in zip(leg[1:3], leg[2:4]):
            k.slim(a, b, .5)                                              # bird shanks, not a lion's legs
    # on bone 5, which the equipped combs ride (T157 weapon_attachment), placed as from the neck
    print(kind, "head", k.sculpt(m["comb_bone"], head(battle), scale=1.0 if battle else 1.35,
                                 offset=(0, 0, 0) if battle else (0, -.2, -.05)))
    print(kind, "tail", k.sculpt(m["tail"][0], tail(battle), scale=1.0 if battle else 1.3))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    name = "RED13" if kind == "battle" else "RED"
    out = config.OUT / tasks.channel() / "kit"
    k = build(kind)
    glb = out / f"lil-jerry-{kind}-{name}.glb"
    donor = config.ROOT / f"mod/models/battle/{name}/{name}.glb" if kind == "battle" else None
    info = k.write(glb, {"concept": "CA-15-lil-jerry", "recipe": "mod/graphics/source/kit/lil_jerry.py"},
                   weapons_from=donor if donor and donor.exists() else None)
    print(glb, info["triangles"])
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=(BATTLE if kind == "battle" else FIELD)["comb_bone"], title=f"lil jerry {kind} (kit)"))

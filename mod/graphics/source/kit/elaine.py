"""Elaine (CA-12-elaine) on Tifa's body (T165).

Tifa's forms with Elaine's clothes: a black blazer over a cream blouse, a long red skirt with
a mustard flower print (Tifa's miniskirt, hips, thighs and the tops of the shins), dark
tights, chunky black boots. Tifa's head and braid go; the head is sculpted, with Elaine's
big dark curly mane over the shoulders and small gold earrings. The battle file keeps the
installed purse weapons.

    uv run python mod/graphics/source/kit/elaine.py battle|field
"""
import sys
from pathlib import Path

import numpy as np

from fs7 import config, tasks
from fs7.modelkit import Group, Kit, preview
from fs7.modelkit import sculpt as S

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402

BLAZER = (58, 50, 56)
BLOUSE = (236, 226, 204)
SKIRT = (160, 54, 44)
FLOWERS = (210, 160, 80)
TIGHTS = (60, 46, 50)
BOOTS = (44, 36, 34)
SKIN = (240, 186, 146)
HAIR = (70, 38, 26)
GOLD = (220, 176, 70)

# Tifa's battle skeleton: the chest is the root, the pelvis its sibling, a braid chain 4-8
BATTLE_ROLES = {"chest": 1, "head": 2, "pelvis": 9, "upperarm.L": 26, "forearm.L": 27, "hand.L": 28,
                "upperarm.R": 31, "forearm.R": 32, "hip.L": 11, "thigh.L": 12, "shin.L": 13, "foot.L": 15,
                "toe.L": 16, "hip.R": 18, "thigh.R": 19, "shin.R": 20, "foot.R": 22, "toe.R": 23}
BATTLE_BRAID = [4, 5, 6, 7, 8]

TARGETS = {"battle": dict(skin=112, hair=124, eyes=14, brows=10, mouth=10, earrings=0),
           "field": dict(skin=70, hair=110, eyes=8, brows=4, mouth=4, earrings=0)}


def mane(battle: bool) -> list:
    """Big curls over the head and down the back and sides to the shoulders."""
    cap = S.curl_cap((0, .18, -.01), (.115, .12, .118), .05, n=90, seed=3, lift=.02, face=56, low=-35, temples=90,
                     k=.012) if battle else \
        S.curl_cap((0, .18, -.02), (.1, .11, .1), .05, n=40, seed=3, lift=.01, face=62, low=-25, temples=90, k=.03)
    rng = np.random.default_rng(5)
    fall = []
    for a in np.radians(np.linspace(-100, 100, 8) if battle else np.linspace(-70, 70, 4)):          # 0 = straight back
        for y in (.06, -.02):
            r = .055 if battle else .05
            fall.append(S.ball((np.sin(a) * .115, y + rng.normal(0, .01), -np.cos(a) * .1 - .01), r,
                               k=.012 if battle else .03))
    return cap + fall


def head(kind: str) -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind == "battle"
    g = [
        Group("skin", [E((0, .165, 0), (.088, .115, .098)),                       # oval face
                       E((0, .1, .028), (.07, .065, .078), k=.035),
                       E((0, .058, .05), (.036, .03, .034), k=.025),              # small chin
                       C((0, .148, .096), (0, .126, .114), .01, .014, k=.012),    # small nose
                       C((0, -.03, -.01), (0, .07, -.01), .045, k=.03)],          # slim neck
              SKIN, t["skin"]),
        Group("hair", mane(battle), HAIR, t["hair"]),
        Group("eyes", np.concatenate([S.disc((-.036, .162, .097), .018, .011, 6), S.disc((.036, .162, .097), .018, .011, 6)])
              if battle else np.concatenate([S.disc((-.036, .158, .097), .017, .014, 5), S.disc((.036, .158, .097), .017, .014, 5)]),
              (244, 240, 230) if battle else (40, 26, 22), t["eyes"], .0015),
    ]
    if battle:
        g.append(Group("pupils", np.concatenate([S.disc((-.035, .161, .0985), .009, .01, 5),
                                                 S.disc((.035, .161, .0985), .008, .009, 5)]), (40, 26, 20), 0))
        g.append(Group("earrings", np.concatenate([S.rim((-.092, .1, .0), .012, .014, .004, 5),
                                                   S.rim((.092, .1, .0), .012, .014, .004, 5)]) @
                       np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T, GOLD, 0))
    g += [
        Group("brows", [C((-.016, .19, .098), (-.058, .193, .088), .0065), C((.016, .19, .098), (.058, .193, .088), .0065)],
              (50, 30, 22), t["brows"], .002),
        Group("mouth", [E((0, .084, .103), (.024, .006, .01))], (170, 70, 66), t["mouth"], .0015),
    ]
    return g


def build(kind: str) -> Kit:
    battle = kind == "battle"
    k = Kit(f"elaine/{kind}/TIFA", roles=BATTLE_ROLES if battle else None)
    r = k.roles
    native = kit_face.native(k, "head")
    k.remove(k.bones("head") & ~native)                                   # its textured eyes stay
    if battle:
        k.remove(k.bones(*BATTLE_BRAID))
    else:
        hb = r["head"]                                                    # field: the braid hangs off the head

        def under_head(b):
            while b in k.ref.parent and b != hb:
                b = k.ref.parent[b]
            return b == hb
        mapped = set(r.values())
        k.remove(np.isin(k.bone, [b for b in set(k.bone.tolist()) if b not in mapped and under_head(b)]))
    c = k.pos.mean(1)
    k.paint(k.bones("chest", "upperarm.L", "forearm.L", "upperarm.R", "forearm.R"), BLAZER, floor=.5)
    loc = k.local("chest")
    neck_y = k.ref.joint(r["head"])[1]
    vee = k.bones("chest") & (loc[:, 2] > 0) & (np.abs(loc[:, 0]) < .025 + .3 * np.clip(c[:, 1] - neck_y + .25, 0, None))
    k.paint(vee, BLOUSE, floor=.6)
    if "hand.L" in r:
        k.paint(k.bones("hand.L"), SKIN, floor=.5)
    if not battle:
        k.paint(k.bones("hand.R"), SKIN, floor=.5)
    legs = [x for x in ("pelvis", "hip.L", "hip.R", "thigh.L", "thigh.R") if x in r]
    skirt = k.bones(*legs)
    knee = {s: k.ref.joint(r["shin." + s])[1] for s in "LR"}
    for s in "LR":
        shin = k.bones("shin." + s)
        top = shin & (c[:, 1] > knee[s] - .35 * (knee[s] - k.ref.joint(r["foot." + s])[1]))
        skirt |= top
        k.paint(shin & ~top, TIGHTS, floor=.5)
    k.paint(skirt, SKIRT, floor=.5)                                    # under the skirt, for kicks
    # the skirt itself: an A-line cone on the pelvis, from the waist to below the knees
    pel = k.ref.joint(r["pelvis"])
    knees = (k.ref.joint(r["shin.L"]) + k.ref.joint(r["shin.R"])) / 2
    hips = (k.ref.joint(r["thigh.L"]) + k.ref.joint(r["thigh.R"])) / 2 - pel
    hem = knees - pel + np.array([0, -.04, 0])
    top, half = hips + np.array([0, .06, 0]), max(abs(k.ref.joint(r["shin.L"])[0] - k.ref.joint(r["shin.R"])[0]) / 2, .08)
    R0, R1 = (.12, half + .06) if battle else (.17, half + .1)
    cone = [S.capsule(top, hem, R0, R1, k=0)]
    k.sculpt("pelvis", [Group("skirt", cone, SKIRT, 50 if battle else 30)])
    # a scatter of mustard flowers on its surface, facing out
    rng = np.random.default_rng(2)
    fl = []
    for _ in range(10 if battle else 6):
        t, a = rng.uniform(.25, .95), rng.uniform(0, 2 * np.pi)
        ctr = top + (hem - top) * t
        rad = R0 + (R1 - R0) * t + .003
        nrm = np.array([np.cos(a), 0, np.sin(a)])
        d = S.disc((0, 0, 0), .022 if battle else .035, .022 if battle else .035, 5)
        side = np.cross([0, 1, 0], nrm)
        fl.append(ctr + nrm * rad + d[..., :1] * side + d[..., 1:2] * np.array([0, 1, 0]))
    k.sculpt("pelvis", [Group("flowers", np.concatenate(fl), FLOWERS, 0)])
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), BOOTS, floor=.6)
    print(kind, "head", kit_face.sculpt_head(k, head(kind), 1.12 if battle else 2.05,
                                            (0, -.02, 0) if battle else (0, -.04, 0), eyes=(.16, .1, .11),
                                            mouth=(.084, .1, .045), native_sel=native))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    out = config.OUT / tasks.channel() / "kit"
    k = build(kind)
    glb = out / f"elaine-{kind}-TIFA.glb"
    donor = config.ROOT / "mod/models/battle/TIFA/TIFA.glb" if kind == "battle" else None
    info = k.write(glb, {"concept": "CA-12-elaine", "recipe": "mod/graphics/source/kit/elaine.py"},
                   weapons_from=donor if donor and donor.exists() else None)
    print(glb, info["triangles"])
    print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"elaine {kind} (kit)"))

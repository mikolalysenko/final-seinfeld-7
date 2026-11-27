"""Recipe-side helper (T169): a person as a short spec on the model kit.

A spec names the slot's FF7 model, the costume colours by body region, the head (face shape,
hair style and colour, beard, moustache, glasses) and optionally bone lengths. The body keeps
FF7's forms and shading; the head is sculpted with FF7's native textured eyes and mouth
(kit_face). npcs.py lists the cast.

    spec = dict(asset="mickey/field/BIGGS", torso=OLIVE, legs=DARK, feet=BLACK, shirt=BLUE,
                head=dict(face="square", hair="slick", hair_colour=BROWN, beard="short"),
                stretch={16: .6, 17: .6, 20: .6, 21: .6})
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402
from kit_stretch import stretch  # noqa: E402

from fs7 import intake  # noqa: E402
from fs7.modelkit import Group, Kit  # noqa: E402
from fs7.modelkit import sculpt as S  # noqa: E402

SKIN = (236, 182, 144)
E, C = S.ellipsoid, S.capsule

FACES = {   # skull, jaw, chin: (centre, radii) in head-local metres (x right, y up, z front)
    "oval": [((0, .165, 0), (.088, .118, .1)), ((0, .095, .03), (.072, .072, .082)), ((0, .052, .055), (.04, .034, .036))],
    "round": [((0, .16, 0), (.1, .112, .104)), ((0, .09, .03), (.09, .074, .09)), ((0, .045, .045), (.06, .04, .055))],
    "long": [((0, .17, 0), (.082, .13, .097)), ((0, .085, .03), (.066, .072, .08)), ((0, .035, .05), (.038, .035, .036))],
    "square": [((0, .165, 0), (.09, .115, .098)), ((0, .088, .03), (.082, .074, .086)), ((0, .045, .05), (.062, .032, .045))],
    "lean": [((0, .168, 0), (.08, .122, .094)), ((0, .09, .03), (.062, .07, .076)), ((0, .045, .05), (.034, .034, .034))],
}


def hair_elements(style: str, battle: bool) -> list:
    k = .01 if battle else .03
    if style == "short":
        return [E((0, .2, -.025), (.096, .088, .1)), E((0, .255, .03), (.075, .03, .05), k=.02)]
    if style == "slick":                                  # combed straight back, close to the head
        return [E((0, .2, -.03), (.094, .088, .1)), E((0, .16, -.075), (.09, .08, .05), k=.02)]
    if style == "wavy":                                   # combed back with volume
        return [E((0, .21, -.03), (.1, .095, .104)), E((0, .265, .01), (.08, .04, .07), k=.03),
                E((0, .17, -.08), (.095, .08, .05), k=.02)]
    if style == "receding":
        return S.curl_cap((0, .18, -.02), (.098, .11, .106), .04, n=60 if battle else 30, face=85, low=-25, high=55,
                          temples=30, k=k) if battle else \
            [E((0, .19, -.055), (.095, .09, .07)), E((-.088, .14, -.03), (.022, .05, .05), k=.02),
             E((.088, .14, -.03), (.022, .05, .05), k=.02)]
    if style == "bald_fringe":
        out = []
        for a in np.radians(np.linspace(-115, 115, 9 if battle else 7)):
            for y in ((.17, .125) if battle else (.15,)):
                out.append(S.ball((np.sin(a) * .105, y, -np.cos(a) * .104), .035 if battle else .032, k=k))
        return out
    if style == "curly":
        return S.curl_cap((0, .19, -.01), (.102, .105, .11), .04 if battle else .055, n=100 if battle else 40,
                          face=58, low=-30, k=.008 if battle else .03)
    if style == "bouffant":
        return S.curl_cap((0, .21, -.01), (.115, .12, .12), .05 if battle else .06, n=90 if battle else 40,
                          lift=.04, face=55, low=-25, temples=90, k=.01 if battle else .03)
    if style == "long":
        return [E((0, .195, -.025), (.1, .108, .1)), E((0, .04, -.075), (.11, .21, .055), k=.03),
                E((-.09, .09, -.045), (.028, .14, .045), k=.03), E((.09, .09, -.045), (.028, .14, .045), k=.03)]
    if style == "shoulder":                               # shoulder-length waves
        return [E((0, .195, -.025), (.102, .108, .1)), E((0, .08, -.065), (.115, .13, .06), k=.03),
                E((-.096, .1, -.035), (.03, .1, .05), k=.03), E((.096, .1, -.035), (.03, .1, .05), k=.03)]
    if style == "ponytail":
        return [E((0, .195, -.02), (.094, .088, .108)), C((0, .17, -.11), (0, .06, -.14), .03, .02, k=.02)]
    if style == "bald":
        return []
    raise ValueError(style)


def head_groups(kind: str, face="oval", hair="short", hair_colour=(60, 40, 28), skin=SKIN, beard=None,
                moustache=False, glasses=None, brows=None, lips=(150, 72, 62), ears=True) -> list[Group]:
    battle = kind == "battle"
    f = FACES[face]
    skin_el = [E(f[0][0], f[0][1]), E(f[1][0], f[1][1], k=.035), E(f[2][0], f[2][1], k=.025),
               C((0, .15, .096), (0, .122, .12), .012, .018, k=.012),                       # nose
               C((0, -.03, -.01), (0, .07, -.01), .05, k=.03)]                             # neck
    if ears and battle:
        skin_el += [E((-f[0][1][0] - .004, .15, -.004), (.016, .031, .024), k=.01),
                    E((f[0][1][0] + .004, .15, -.004), (.016, .031, .024), k=.01)]
    g = [Group("skin", skin_el, skin, 120 if battle else 70)]
    h = hair_elements(hair, battle)
    if h:
        g.append(Group("hair", h, hair_colour, 150 if battle else 60))
    if beard and battle:                     # at field size a beard decimates into a streak
        r = (.085, .07, .085) if beard == "full" else (.075, .05, .07)
        g.append(Group("beard", [E((0, .07, .035), r), E((0, .1, .095), (.04, .012, .02), k=.01)],
                       hair_colour, 60 if battle else 20))
    elif moustache:
        g.append(Group("moustache", [E((0, .1, .118), (.048, .016, .02))], hair_colour, 24 if battle else 8, .002))
    g.append(Group("brows", [C((-.016, .19, .1), (-.058, .195, .09), .008), C((.016, .19, .1), (.058, .195, .09), .008)],
                   brows or hair_colour, 12 if battle else 4, .002))
    g.append(Group("mouth", [E((0, .08, .104), (.026, .006, .01))], lips, 8 if battle else 2, .0015))
    if glasses:
        rim = lambda x: S.rim((x, .162, .114), .03, .024, .006, 8 if battle else 6)
        g.append(Group("glasses", np.concatenate([rim(-.042), rim(.042), S.strip([(-.012, .165, .116), (.012, .165, .116)], .005),
                                                  S.strip([(-.072, .165, .11), (-.1, .16, .03)], .005),
                                                  S.strip([(.072, .165, .11), (.1, .16, .03)], .005)]), glasses, 0))
    return g


def _kit(asset: str, roles=None, file=None) -> Kit:
    real = intake.ff7_roles

    def safe(ref):                 # some FF7 bodies defeat the role finder; the spec's roles then say
        try:
            return real(ref)
        except ValueError:
            return {}
    intake.ff7_roles = safe
    try:
        return Kit(asset, roles=roles, file=file)
    finally:
        intake.ff7_roles = real


def infer_roles(k: Kit) -> dict:
    """Roles from geometry for a skeleton FF7's role finder can't read (enemy models): the head is
    the highest bone with real geometry, the chest its parent; limbs by height and side."""
    c = k.pos.mean(1)
    lo, hi = c[:, 1].min(), c[:, 1].max()
    h = max(hi - lo, 1e-6)
    stats = {}
    for b in set(k.bone.tolist()):
        s = k.bone == b
        stats[b] = (int(s.sum()), c[s].mean(0))
    mid = np.median(c[:, 0])
    big = [b for b, (n, m) in stats.items() if n >= 12 and abs(m[0] - mid) < .12 * h] or \
        [b for b, (n, _) in stats.items() if n >= 12]
    head = max(big, key=lambda b: stats[b][1][1])     # the highest on the centre line (not a raised hand)
    roles = {"head": head}
    p = k.ref.parent.get(head, -1)
    while p >= 0 and p not in stats:
        p = k.ref.parent.get(p, -1)
    if p >= 0:
        roles["chest"] = p
    rel = lambda b: (stats[b][1][1] - lo) / h
    side = lambda b: abs(stats[b][1][0])
    legs = [b for b in stats if rel(b) < .45 and b not in roles.values()]
    feet = [b for b in legs if rel(b) < .12]
    arms = [b for b in stats if rel(b) >= .4 and side(b) > .12 * h and b not in roles.values()]
    leaves = [b for b in arms if not any(k.ref.parent.get(o) == b for o in arms)]
    k._inferred = dict(legs=[b for b in legs if b not in feet], feet=feet, arms=[b for b in arms if b not in leaves],
                       hands=leaves)
    return roles


def person(spec: dict) -> Kit:
    k = _kit(spec["asset"], spec.get("roles"), spec.get("file"))
    if "head" not in k.roles:
        k.roles.update(infer_roles(k))
    battle = k.kind == "battle"
    if spec.get("stretch"):
        stretch(k, spec["stretch"])
    native = kit_face.native(k, "head")
    k.remove(k.bones("head", *spec.get("remove", [])) & ~native)
    for b, radius in spec.get("trim", {}).items():                   # props on a bone (Zack's sword on his back)
        j = k.ref.joint(k.roles[b] if isinstance(b, str) else b)
        k.remove(k.bones(b) & (np.linalg.norm(k.pos.mean(1) - j, axis=1) > radius))
    r = k.roles
    has = lambda x: x in r
    c = k.pos.mean(1)
    inf = getattr(k, "_inferred", None)
    if inf:
        arms, hands, legs, feet = (k.bones(*inf[x]) for x in ("arms", "hands", "legs", "feet"))
        torso = ~(arms | hands | legs | feet | k.bones("head"))
    else:
        arms = k.bones(*[x for x in ("upperarm.L", "forearm.L", "upperarm.R", "forearm.R") if has(x)])
        hands = k.bones(*[x for x in ("hand.L", "hand.R") if has(x) and r[x] not in
                          (r.get("forearm.L"), r.get("forearm.R"))])
        legs = k.bones(*[x for x in ("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R") if has(x)])
        feet = k.bones(*[x for x in ("foot.L", "toe.L", "foot.R", "toe.R") if has(x)])
        torso = k.bones("chest") | k.bones(*spec.get("torso_extra", []))
    k.paint(torso | (arms if spec.get("sleeves", True) else False), spec["torso"], floor=spec.get("floor", .55))
    if not spec.get("sleeves", True):
        k.paint(arms, spec.get("skin", SKIN), floor=.5)
    if spec.get("shirt"):
        loc = k.local("chest")
        neck_y = k.ref.joint(r["head"])[1]
        w = spec.get("shirt_width", .03)
        vee = k.bones("chest") & (loc[:, 2] > 0) & (np.abs(loc[:, 0]) < w + .25 * np.clip(c[:, 1] - neck_y + .3, 0, None))
        k.paint(vee, spec["shirt"], floor=.6)
    if spec.get("paint_hands", True):        # knights carry their weapons on the hand bones
        k.paint(hands, spec.get("hands", spec.get("skin", SKIN)), floor=.5)
    k.paint(legs | k.bones(*spec.get("legs_extra", [])), spec["legs"], floor=spec.get("floor", .55))
    k.paint(feet, spec["feet"], floor=.55)
    for extra in spec.get("extras", []):
        extra(k)
    hd = dict(spec["head"])
    scale = hd.pop("scale", 1.1 if battle else 2.0)
    offset = hd.pop("offset", (0, -.02, 0))
    hd.setdefault("skin", spec.get("skin", SKIN))
    groups = head_groups(k.kind, **hd)
    if not native.any():                     # a slot without textured eyes (Rude's sunglasses): sculpted ones
        groups.append(Group("own eyes", np.concatenate([S.disc((-.036, .162, .1), .016, .012, 6),
                                                        S.disc((.036, .162, .1), .016, .012, 6)]), (40, 30, 26), 0))
    print(spec["asset"], kit_face.sculpt_head(k, groups, scale, offset, eyes=(.162, .102, .11),
                                              mouth=(.08, .104, .045), native_sel=native)["native face"])
    if spec.get("silhouette"):               # never seen, only a shape against the light (Kramer's father)
        k.remove(native)
    return k

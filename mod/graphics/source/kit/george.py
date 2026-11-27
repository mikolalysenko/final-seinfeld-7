"""George (CA-11-george) on Barrett's body (T165).

Barrett's bulk makes the puffy jacket: tan, navy across the yoke and the tops of the
sleeves, a rust plaid shirt in the opening; khakis, white sneakers. The head is sculpted:
round and bald on top with a dark curly fringe round the sides and back, round glasses,
a bulbous nose. Battle covers all four BARRETT files (the weapon families keep the
installed props).

    uv run python mod/graphics/source/kit/george.py battle    # BARRETT, BARRETT2..4
"""
import sys
from pathlib import Path
from pathlib import Path

import numpy as np

from fs7 import config, tasks
from fs7.modelkit import Group, Kit, preview
from fs7.modelkit import sculpt as S

sys.path.insert(0, str(Path(__file__).parent))
import kit_face  # noqa: E402

TAN = (200, 152, 92)
NAVY = (54, 64, 112)
PLAID = (156, 72, 52)
KHAKI = (178, 152, 106)
SNEAKERS = (240, 238, 230)
SKIN = (238, 182, 140)
HAIR = (54, 36, 28)
BELT = (70, 48, 32)
RIMS = (70, 50, 38)
HOOD = (150, 108, 66)

TARGETS = {"battle": dict(skin=100, hair=106, glasses=0, eyes=14, pupils=0, brows=10, mouth=8),
           "field": dict(skin=80, hair=60, glasses=0, eyes=8, pupils=0, brows=4, mouth=4)}


def ring(cx, cy, z, rx, ry, r, n=8):
    pts = [(cx + rx * np.cos(a), cy + ry * np.sin(a), z) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    return [S.capsule(pts[i], pts[(i + 1) % n], r, k=0) for i in range(n)]


def horseshoe(battle: bool) -> list:
    """George's fringe: curls round the back and sides, bald on top and in front."""
    rng = np.random.default_rng(11)
    out = []
    rows = ((.2, .038, 64), (.15, .042, 116)) if battle else ((.18, .04, 80), (.13, .04, 112))
    for y, r, span in rows:
        n = int(span / (22 if battle else 30)) + 1
        for a in np.radians(np.linspace(-span, span, n) + rng.normal(0, 4, n)):   # 0 = straight back
            x, z = np.sin(a) * .103, -np.cos(a) * .103
            out.append(S.ball((x * 1.12, y + rng.normal(0, .006), z * 1.12), r * rng.uniform(.9, 1.15),
                              k=.01 if battle else .035))
    return out


def head(kind: str = "battle") -> list[Group]:
    E, C = S.ellipsoid, S.capsule
    t = TARGETS[kind]
    battle = kind == "battle"
    g = [
        Group("skin", [E((0, .165, 0), (.104, .118, .108)),                      # round skull, bald crown
                       E((0, .095, .03), (.09, .072, .086), k=.04),               # full cheeks
                       E((0, .052, .045), (.06, .04, .058), k=.03),               # soft chin
                       C((0, .145, .104), (0, .118, .128), .016, .022, k=.012)]   # bulbous nose
                      + ([E((-.104, .15, 0), (.017, .03, .024), k=.01), E((.104, .15, 0), (.017, .03, .024), k=.01)]
                         if battle else [])
                      + [C((0, -.03, -.01), (0, .07, -.01), .072, k=.035)],       # thick short neck
              SKIN, t["skin"]),
        Group("hair", horseshoe(battle), HAIR, t["hair"]),
        Group("glasses", np.concatenate([S.rim((-.043, .162, .116), .031, .025, .006, 8 if battle else 6),
                                         S.rim((.043, .162, .116), .031, .025, .006, 8 if battle else 6),
                                         S.strip([(-.012, .166, .117), (.012, .166, .117)], .005),
                                         S.strip([(-.074, .166, .112), (-.104, .162, .03)], .005),
                                         S.strip([(.074, .166, .112), (.104, .162, .03)], .005)]),
              RIMS, 0),
        Group("eyes", [E((-.042, .162, .1), (.017, .012, .01)), E((.042, .162, .1), (.017, .012, .01))],
              (244, 240, 230) if battle else (40, 28, 22), t["eyes"], .0015),
    ]
    if battle:
        g.append(Group("pupils", np.concatenate([S.disc((-.041, .161, .1105), .008, .009, 5),
                                                 S.disc((.041, .161, .1105), .008, .009, 5)]), (36, 24, 18), 0))
    g += [
        Group("brows", [C((-.022, .19, .108), (-.062, .192, .098), .0065), C((.022, .19, .108), (.062, .192, .098), .0065)],
              HAIR, t["brows"], .002),
        Group("mouth", [E((0, .078, .113), (.024, .006, .01))], (126, 60, 50), t["mouth"], .0015),
    ]
    return g


def build(kind: str, name: str) -> Kit:
    k = Kit(f"george/{kind}/{name}")
    native = kit_face.native(k, "head")
    k.remove(k.bones("head") & ~native)                                   # FF7's head goes, its textured eyes stay
    c = k.pos.mean(1)
    chest_y = k.ref.joint(k.roles["chest"])[1]
    neck_y = k.ref.joint(k.roles["head"])[1]
    arms = k.bones("upperarm.L", "forearm.L", "upperarm.R", "forearm.R") & ~k.bones("hand.L")
    k.paint(k.bones("chest") | arms, TAN, floor=.5)
    sides = np.abs(c[:, 0]) > .17
    yoke = (k.bones("chest") & sides & (c[:, 1] > chest_y + .5 * (neck_y - chest_y))) | \
        (k.bones("upperarm.L", "upperarm.R") & (c[:, 1] > chest_y + .55 * (neck_y - chest_y)))
    k.paint(yoke, NAVY, floor=.45)
    collar = k.bones("chest") & ~sides & (c[:, 1] > chest_y + .62 * (neck_y - chest_y))
    k.paint(collar, HOOD, floor=.45)                                      # Barrett's fur collar: the hood
    k.squash(k.bones("chest", "upperarm.L", "upperarm.R"), chest_y + .72 * (neck_y - chest_y), .35)  # its fur spikes
    loc = k.local("chest")
    m = k.orig.mean(1)
    skin = (m[:, 0] > m[:, 2] * 1.4) & (k.lum < 80)                     # Barrett's bare chest in the vest's V
    shirt = k.bones("chest") & (loc[:, 2] > .02) & (np.abs(loc[:, 0]) < .2) & skin & \
        (c[:, 1] < chest_y + .7 * (neck_y - chest_y))
    k.paint(shirt, PLAID, floor=.45)                                    # the plaid shirt in the open jacket
    if "hand.L" in k.roles and k.roles["hand.L"] != k.roles["forearm.L"]:
        k.paint(k.bones("hand.L"), SKIN, floor=.45)
    if kind == "field":
        # Barrett's field gun arm: a fist like the other hand
        k.remove(k.bones("hand.R"))
        k.sculpt("hand.R", [Group("fist", [S.ellipsoid((0, -.12, .01), (.1, .12, .1))], SKIN, 20)])
    k.paint(k.bones("pelvis", "thigh.L", "shin.L", "thigh.R", "shin.R"), KHAKI, floor=.55)
    k.paint(k.bones("pelvis") & (c[:, 1] > k.ref.joint(k.roles["pelvis"])[1] + .03) & k.grey(), BELT)
    k.paint(k.bones("foot.L", "toe.L", "foot.R", "toe.R"), SNEAKERS, floor=.45 if kind == "battle" else .7)
    scale, off = (1.38, (0, -.07, .01)) if kind == "battle" else (2.2, (0, -.1, .02))
    # Barrett's battle lower-face panel is his beard: George keeps the native eyes, a sculpted mouth
    print(name, "head", kit_face.sculpt_head(k, head(kind), scale, off, eyes=(.162, .11, .13),
                                            mouth=None if kind == "battle" else (.078, .11, .05), native_sel=native))
    return k


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "battle"
    names = ["BARRETT", "BARRETT2", "BARRETT3", "BARRETT4"] if kind == "battle" else ["BALLET"]
    out = config.OUT / tasks.channel() / "kit"
    for name in (sys.argv[2:] or names):
        k = build(kind, name)
        glb = out / f"george-{kind}-{name}.glb"
        donor = config.ROOT / f"mod/models/battle/{name}/{name}.glb" if kind == "battle" else None
        info = k.write(glb, {"concept": "CA-11-george", "recipe": "mod/graphics/source/kit/george.py"},
                       weapons_from=donor if donor and donor.exists() else None)
        print(glb, info["triangles"])
        print(preview.sheet(glb, k.kind, glb.with_suffix(".png"), head=k.roles["head"], title=f"george {kind} {name} (kit)"))

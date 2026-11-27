"""What Air Bud carries in his mouth: the sixteen RED13 weapon models (T562).

    uv run python mod/graphics/source/models/air_bud_mouth.py              # RED13.glb in place
    uv run python mod/graphics/source/models/air_bud_mouth.py IN.glb OUT.glb

Run after air_bud_ff7.py. docs/AIR_BUD.md "Weapons": Red XIII's sixteen head pieces (Lil Jerry's
combs) become what a dog carries in his mouth, sports first, held at the jaw on the head bone
(`extras.fs7.weapon_attachment = "bone05"`, T157). Each is built in the head bone's frame where the
mouth is at rest (the jaw is built open round it, air_bud_ff7.JAW_RINGS) and stored in its weapon
node's frame, as lil_jerry_combs.py did; the weapon nodes, their clips and the attachment are left
as they are, so the six limit overlays' retargeted clips come out as before. The prop rides the
head, not the jaw: when he bites, the jaw opens under it.

The battle engine copies only the first 4,096 bytes of the equipped weapon (docs/MODELS.md
"Memory"), so each prop is 40 to ~180 triangles, flat colours with the shading baked in, a third
larger than life (at the battle camera's range a tennis ball is three pixels).

`SLOTS` maps KERNEL weapons 48..63 (model 0..15, FF7's order: Mythril Clip .. Limited Moon, then
two slots no item uses) to a prop, from docs/AIR_BUD.md's list in FF7's order; the list has twelve
names for fourteen weapons, so Behemoth Horn and Spring Gun Clip take a basketball and a soccer ball
(the movies' other sports). T561's kernel names (mod/text/kernel/20-weapon-names.txt: Tennis Ball ..
Game Ball) follow this table: change both together.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import air_bud_ff7 as ab  # noqa: E402
import face_pass as fp  # noqa: E402

SLOTS = [  # (FF7 weapon, KERNEL id, prop)
    ("Mythril Clip", 48, "tennis_ball"), ("Diamond Pin", 49, "baseball"), ("Silver Barrette", 50, "frisbee"),
    ("Gold Barrette", 51, "hockey_puck"), ("Adaman Clip", 52, "football"), ("Crystal Comb", 53, "squeaky_toy"),
    ("Magic Comb", 54, "rubber_chicken"), ("Plus Barrette", 55, "chew_toy"), ("Centclip", 56, "rawhide"),
    ("Hairpin", 57, "ham_bone"), ("Seraph Comb", 58, "shuttlecock"), ("Behemoth Horn", 59, "basketball"),
    ("Spring Gun Clip", 60, "soccer_ball"), ("Limited Moon", 61, "game_ball"),
    ("unused 62", 62, "tennis_ball"), ("unused 63", 63, "game_ball"),
]
LIMIT = 4096                                     # bytes of a weapon the engine copies
MOUTH = np.array([0.0, -0.030, 0.300])           # the middle of the open mouth, head frame (m): the props are built round it
GROW, AHEAD = 1.62, 0.022                        # T579: clearly readable at battle camera range (was 1.30 -> 3-5 px),
#                                                 pushed slightly forward so the muzzle hides less of them

WHITE, RED, BLACK = (226, 222, 208), (176, 30, 28), (26, 24, 26)


class Prop:
    """Triangles in the head's frame (metres) with a flat sRGB colour each."""

    def __init__(self):
        self.tris: list[np.ndarray] = []
        self.cols: list[tuple] = []

    def add(self, tris, colour, centre=None):
        t = np.asarray(tris, float).reshape(-1, 3, 3)
        good = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-9
        t = t[good]
        if centre is not None:                         # face away from `centre`
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            flip = (n * (t.mean(1) - centre)).sum(1) < 0
            t[flip] = t[flip][:, [0, 2, 1]]
        colours = colour(t) if callable(colour) else [colour] * len(t)
        self.tris += list(t)
        self.cols += list(colours)
        return self

    def __len__(self):
        return len(self.tris)


# -- shapes (head frame) -----------------------------------------------------------------------

def frame(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(axis, float)
    w = w / np.linalg.norm(w)
    u = np.cross(w, [0, 1.0, 0] if abs(w[1]) < .9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


def lathe(c, axis, profile, n=8, phase=.5) -> list:
    """A surface of revolution: `profile` = [(along, radius)], caps where the radius is 0."""
    u, v, w = frame(axis)
    c = np.asarray(c, float)
    rings = [[c + w * a + r * (np.cos(2 * np.pi * (k + phase) / n) * u + np.sin(2 * np.pi * (k + phase) / n) * v) for k in range(n)]
             for a, r in profile]
    tris = []
    for (a0, r0), (a1, r1), A, B in zip(profile, profile[1:], rings, rings[1:]):
        for k in range(n):
            j = (k + 1) % n
            if r0 > 1e-9 and r1 > 1e-9:
                tris += [(A[k], A[j], B[j]), (A[k], B[j], B[k])]
            elif r1 > 1e-9:
                tris.append((A[k], B[j], B[k]))
            elif r0 > 1e-9:
                tris.append((A[k], A[j], B[k]))
    if profile[0][1] > 1e-9:
        tris += [(c + w * profile[0][0], rings[0][(k + 1) % n], rings[0][k]) for k in range(n)]
    if profile[-1][1] > 1e-9:
        tris += [(c + w * profile[-1][0], rings[-1][k], rings[-1][(k + 1) % n]) for k in range(n)]
    return tris


def sphere(c, r, n=8, rings=5, axis=(0, 1, 0), squash=(1, 1, 1)) -> list:
    prof = [(-r * np.cos(np.pi * i / (rings + 1)), r * np.sin(np.pi * i / (rings + 1))) for i in range(rings + 2)]
    tris = lathe(np.zeros(3), axis, prof, n)
    return [np.asarray(t) * squash + c for t in tris]


def icosphere(c, r) -> tuple[list, np.ndarray]:
    """80 faces; returns them and each face's nearest original vertex (for the soccer ball's patches)."""
    t = (1 + 5 ** .5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    out, near = [], []
    for a, b, d in f:
        A, B, D = v[a], v[b], v[d]
        ab_, bd, da = [(x + y) / np.linalg.norm(x + y) for x, y in ((A, B), (B, D), (D, A))]
        for tri, k in (((A, ab_, da), a), ((ab_, B, bd), b), ((da, bd, D), d), ((ab_, bd, da), -1)):
            out.append(np.array(tri) * r + c)
            near.append(k)
    return out, np.array(near)


def seam_colour(base, line, r, c, width=.16, tilt=1.0):
    """Facets near a tennis-ball/baseball seam (a saddle curve round the ball) take `line`."""
    def colour(t):
        out = []
        for tri in t:
            p = (tri.mean(0) - c) / r
            th = np.arctan2(p[2], p[0])
            y = p[1] / max(np.linalg.norm(p), 1e-9)
            out.append(line if abs(y - .55 * tilt * np.cos(2 * th)) < width else base)
        return out
    return colour


# -- the props ---------------------------------------------------------------------------------

def tennis_ball() -> Prop:
    c, r = MOUTH + [0, -.002, .012], .040
    return Prop().add(sphere(c, r, 8, 5), seam_colour((196, 212, 64), (236, 236, 220), r, c), c)


def baseball() -> Prop:
    c, r = MOUTH + [0, -.002, .010], .038
    return Prop().add(sphere(c, r, 8, 5), seam_colour(WHITE, (186, 36, 36), r, c, .13), c)


def frisbee() -> Prop:
    """Held by its rim, the disc out in front of the nose, tipped a little down."""
    c = MOUTH + [0, -.010, .085]
    axis = np.array([0, 1, -.30])
    prof = [(.006, 0.0), (.008, .060), (.004, .080), (-.006, .082), (-.008, .074)]
    p = Prop()
    p.add(lathe(c, axis, prof, 12), lambda t: [(222, 56, 30) if np.linalg.norm(x.mean(0) - c) < .055 else (238, 120, 40) for x in t], c)
    return p


def hockey_puck() -> Prop:
    c = MOUTH + [0, -.004, .012]
    prof = [(-.013, 0.0), (-.013, .036), (.013, .036), (.013, 0.0)]
    return Prop().add(lathe(c, (1, 0, 0), prof, 10), lambda t: [(54, 54, 58) if abs((x.mean(0) - c)[0]) < .012 else BLACK for x in t], c)


def football() -> Prop:
    """Across the mouth like a bone: brown leather, the white laces on top."""
    c = MOUTH + [0, -.004, .008]
    a, b = .088, .048
    prof = [(a * np.cos(np.pi * i / 6) * -1, b * np.sin(np.pi * i / 6)) for i in range(7)]

    def colour(t):
        out = []
        for x in t:
            m = x.mean(0) - c
            out.append((238, 232, 216) if m[1] > .030 and abs(m[0]) < .032 and abs(m[2]) < .022 else (116, 56, 26))
        return out
    return Prop().add(lathe(c, (1, 0, 0), prof, 8), colour, c)


def squeaky_toy() -> Prop:
    """A rubber hamburger: bun, lettuce, patty, bun, bitten at the near edge, tipped to show its top."""
    c = MOUTH + [0, .000, .040]
    axis = np.array([0, 1, .55])
    p = Prop()
    p.add(lathe(c, axis, [(.010, .044), (.024, .040), (.036, .026), (.042, 0.0)], 8), (206, 146, 62), c)       # top bun
    p.add(lathe(c, axis, [(.002, .048), (.010, .048)], 8), (74, 156, 44), c)                                  # lettuce
    p.add(lathe(c, axis, [(-.010, .045), (.002, .045)], 8), (92, 46, 24), c)                                  # patty
    p.add(lathe(c, axis, [(-.026, .030), (-.020, .042), (-.010, .043)], 8), (196, 136, 56), c)                # bottom bun
    return p


def rubber_chicken() -> Prop:
    """Limp, yellow, held by the middle: the head and neck hang on one side, the legs on the other."""
    p = Prop()
    c = MOUTH + [0, -.004, .006]
    yellow, orange = (232, 204, 56), (232, 128, 30)
    body = [c + [-.040, .000, 0], c + [.000, .004, 0], c + [.045, -.006, 0]]
    for a, b, (r0, r1) in zip(body, body[1:], ((.024, .028), (.028, .022))):
        p.add(lathe(a, b - a, [(0, r0), (np.linalg.norm(b - a), r1)], 6), yellow, (a + b) / 2)
    p.add(sphere(body[0], .024, 6, 3), yellow, body[0])
    neck0, neck1 = body[-1], body[-1] + [.040, -.055, .010]
    p.add(lathe(neck0, neck1 - neck0, [(0, .012), (np.linalg.norm(neck1 - neck0), .010)], 5), yellow, (neck0 + neck1) / 2)
    head = neck1 + [.008, -.012, .004]
    p.add(sphere(head, .018, 6, 3), yellow, head)
    p.add(lathe(head + [.010, -.006, .012], (.4, -.3, 1), [(0, .007), (.022, 0.0)], 4), orange, head)        # beak
    comb = head + [0, .016, 0]
    p.add([[comb + [-.010, 0, -.008], comb + [.012, 0, -.006], comb + [0, .018, 0]],
           [comb + [.012, 0, -.006], comb + [-.010, 0, -.008], comb + [0, .018, 0]]], RED)
    for dx in (-.008, .010):                                                                                  # the legs
        hip = body[0] + [dx * .3, -.016, dx]
        foot = hip + [-.020, -.055, dx * 1.5]
        p.add(lathe(hip, foot - hip, [(0, .006), (np.linalg.norm(foot - hip), .004)], 4), orange, (hip + foot) / 2)
    return p


def chew_toy() -> Prop:
    """A blue rubber ring, the near side in his teeth."""
    c = MOUTH + [0, -.006, .040]
    R, r, n, m = .042, .014, 10, 5
    u, v, w = np.array([0, 0, 1.0]), np.array([0, 1.0, .25]) / np.hypot(1, .25), np.array([1.0, 0, 0])
    pts = [[c + (R + r * np.cos(2 * np.pi * j / m)) * (np.cos(2 * np.pi * i / n) * u + np.sin(2 * np.pi * i / n) * v)
            + r * np.sin(2 * np.pi * j / m) * w for j in range(m)] for i in range(n)]
    tris = []
    for i in range(n):
        for j in range(m):
            a, b = pts[i][j], pts[(i + 1) % n][j]
            d, e = pts[i][(j + 1) % m], pts[(i + 1) % n][(j + 1) % m]
            tris += [(a, b, e), (a, e, d)]
    p = Prop()
    for t in tris:                                     # orient each facet out of its tube
        t = np.array(t)
        mid = t.mean(0) - c
        core = c + (mid - w * (mid @ w))
        core = c + (core - c) / max(np.linalg.norm(core - c), 1e-9) * R
        p.add([t], (44, 112, 206), core)
    return p


def rawhide() -> Prop:
    """A knotted rawhide bone across the mouth: a pale shaft and two knots at each end."""
    c = MOUTH + [0, -.004, .006]
    p = Prop()
    tan = (222, 196, 146)
    p.add(lathe(c + [-.055, 0, 0], (1, 0, 0), [(0, .014), (.110, .014)], 6), tan, c)
    for s in (-1, 1):
        for dz in (-.014, .014):
            k = c + [s * .066, 0, dz]
            p.add(sphere(k, .019, 6, 3), (208, 180, 128), k)
    return p


def ham_bone() -> Prop:
    """A ham hock: the meat end out on one side, the white bone and its knob on the other."""
    c = MOUTH + [0, -.004, .006]
    p = Prop()
    meat = c + [.050, -.004, 0]
    p.add(lathe(meat, (1, -.1, 0), [(-.030, 0.0), (-.024, .030), (0, .040), (.024, .034), (.034, 0.0)], 8),
          lambda t: [(150, 76, 40) if (x.mean(0) - meat)[1] > .012 else (196, 92, 84) for x in t], meat)
    p.add(lathe(c + [-.050, 0, 0], (1, 0, 0), [(0, .011), (.072, .011)], 6), (236, 228, 204), c)
    for dz in (-.010, .010):
        k = c + [-.058, 0, dz]
        p.add(sphere(k, .016, 6, 3), (240, 232, 210), k)
    return p


def shuttlecock() -> Prop:
    """The cork in his teeth, the white skirt flaring out to his left."""
    c = MOUTH + [.012, -.004, .006]
    axis = np.array([1.0, -.25, .20])
    p = Prop()
    p.add(lathe(c, axis, [(-.020, 0.0), (-.016, .012), (-.006, .016), (0, .016)], 6), (214, 170, 110), c)       # cork
    p.add(lathe(c, axis, [(0, .013), (.020, .018)], 6), (60, 60, 64), c)                                     # band
    skirt = [(.020, .016), (.070, .042), (.082, .046)]
    p.add(lathe(c, axis, skirt, 10, 0), (244, 244, 238), c + axis * .2)
    inside = lathe(c, axis, skirt, 10, 0)
    p.add([np.asarray(t)[[0, 2, 1]] for t in inside], (200, 200, 196))
    return p


def basketball() -> Prop:
    c, r = MOUTH + [0, -.004, .016], .046
    def colour(t):
        out = []
        for x in t:
            q = (x.mean(0) - c) / r
            out.append(BLACK if abs(q[0]) < .14 or abs(q[2]) < .12 else (214, 104, 36))
        return out
    return Prop().add(sphere(c, r, 8, 5), colour, c)


def soccer_ball() -> Prop:
    c, r = MOUTH + [0, -.004, .014], .044
    tris, near = icosphere(c, r)
    dark = {0, 3, 4, 7, 8, 10}
    cols = [BLACK if k in dark else WHITE for k in near]
    p = Prop()
    for t, col in zip(tris, cols):
        p.add([t], col, c)
    return p


def game_ball() -> Prop:
    """His father's game ball: a ball painted gold, its seams dark, as a trophy ball is."""
    c, r = MOUTH + [0, -.004, .016], .046
    def colour(t):
        out = []
        for x in t:
            q = (x.mean(0) - c) / r
            out.append((70, 40, 16) if abs(q[0]) < .14 or abs(q[1] - .5 * np.cos(2 * np.arctan2(q[2], q[0]))) < .10 else (222, 170, 52))
        return out
    return Prop().add(sphere(c, r, 8, 5), colour, c)


PROPS = {f.__name__: f for f in (tennis_ball, baseball, frisbee, hockey_puck, football, squeaky_toy, rubber_chicken, chew_toy,
                                  rawhide, ham_bone, shuttlecock, basketball, soccer_ball, game_ball)}


# -- into the container ------------------------------------------------------------------------

def shade(prop: Prop, turn: np.ndarray) -> np.ndarray:
    """Per-corner sRGB: each facet's colour lit as it stands at rest (the body's light)."""
    out = []
    for t, col in zip(prop.tris, prop.cols):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        c = ab.lit(col, turn @ n, .62, 1.18)
        out.append([c, c, c])
    return np.clip(np.array(out), 0, 255)


def attach(src: Path, out: Path) -> dict:
    g = fp.Glb(src)
    st = ab.Stance(g)
    turn = st.turn("bone05")
    from fs7.preview.sources import load_battle
    from fs7.preview import rigs
    inv = np.linalg.inv(load_battle("RED13").model.poses(0)[0][-1])
    if g.doc.get("extras", {}).get("fs7", {}).get("weapon_attachment") != "bone05":
        raise ValueError("RED13 must carry extras.fs7.weapon_attachment = bone05 (T157)")
    weapons = {n["name"]: n for n in g.doc["nodes"] if n.get("name", "").startswith("weapon") and n["name"].endswith("_mesh")}
    if len(weapons) != 16:
        raise ValueError(f"expected 16 weapon meshes, found {len(weapons)}")
    material = next(i for i, m in enumerate(g.doc["materials"]) if m["name"] == "ff7_color")
    old = sorted({n["mesh"] for n in weapons.values()})
    report, meshes = {}, {}
    for name, make in PROPS.items():
        prop = make()
        tris = (np.array(prop.tris) - MOUTH) * GROW + MOUTH + [0, 0, AHEAD]
        model = st.world("bone05", tris.reshape(-1, 3))                 # metres, model frame (y up, z forward)
        ff7 = model * 512 @ rigs.C.T                                     # FF7 units (y down, front -z)
        local = (ff7 @ inv[:3, :3].T + inv[:3, 3]) @ rigs.C.T / 512      # the weapon node's frame (glTF)
        col = shade(prop, turn).reshape(-1, 3)
        rows = np.concatenate([local, col], 1)
        keys = np.round(rows * [1e5, 1e5, 1e5, 1, 1, 1]).astype(np.int64)
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        verts = rows[first]
        idx = inverse.reshape(-1).astype(np.uint16)
        at = {"POSITION": g._new(verts[:, :3], "VEC3", 5126, minmax=True),
              "COLOR_0": g._new(ab.jf.linear(verts[:, 3:]), "VEC3", 5126)}
        prim = {"attributes": at, "indices": g._new(idx.reshape(-1, 1), "SCALAR", 5123, 34963), "material": material, "mode": 4}
        meshes[name] = {"name": f"air_bud_{name}", "primitives": [prim]}
        report[name] = {"triangles": len(prop), "vertices": len(verts)}
    order = list(PROPS)
    for i, name in enumerate(order):                     # the comb meshes are replaced first, then appended
        if i < len(old):
            g.doc["meshes"][old[i]] = meshes[name]
        else:
            g.doc["meshes"].append(meshes[name])
    index = {name: (old[i] if i < len(old) else len(g.doc["meshes"]) - len(order) + i) for i, name in enumerate(order)}
    slots = []
    for k, (weapon, kernel, prop) in enumerate(SLOTS):
        weapons[f"weapon{k:02}_mesh"]["mesh"] = index[prop]
        slots.append({"slot": k, "kernel": kernel, "ff7": weapon, "prop": prop})
    g.doc["extras"]["fs7_air_bud_mouth"] = {"recipe": "mod/graphics/source/models/air_bud_mouth.py", "slots": slots, "props": report}
    g.doc["extras"].pop("fs7_lil_jerry_combs", None)
    g.save(out)
    return {"slots": slots, "props": report}


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", nargs="?", type=Path)
    ap.add_argument("output", nargs="?", type=Path)
    a = ap.parse_args()
    src = ab.BATTLE / ab.MODEL / f"{ab.MODEL}.glb"
    r = attach(a.input or src, a.output or a.input or src)
    print(json.dumps(r["props"]))


if __name__ == "__main__":
    main()

"""Rusty and the Beef-a-reeno: Choco/Mog's two creatures re-shot (T265).

    uv run python mod/graphics/source/models/rusty_beefareeno.py            # both: mod/summons/rusty/CHOCO0.glb, DEBUCHO.glb
    uv run python mod/graphics/source/models/rusty_beefareeno.py --out DIR --sheet
    uv run python mod/graphics/source/models/rusty_beefareeno.py --cards    # and the review cards

Mikola, 2026-11-11, on the rewrite pitched for the last summon: "do the beef areno rewrite.
other than reality tour the summons are really good. you hit it out of the park with junior
mint".

The gag (docs/CAMEO_PITCHES.md): Rusty is Kramer's carriage horse, and he has been fed a
giant can of Beef-a-reeno. The show played it straight: a horse, and a smell. So does this.
FF7's Choco/Mog is a runner with a rider who comes in under a cloud of dust, hits the enemy
(BOOM!) and leaves the rider sitting dazed in the smoke. Here the runner is a chestnut cab
horse in blinkers and harness, his tail up; what rides where the moogle rides is the empty
can, as big as he is; and the cloud FF7 hangs behind the runner is green. FF7's one big
close-up of the run is taken from beside the rider, looking back along the animal: it is a
shot of the can, his raised tail, and the cloud arriving behind it. After the BOOM the dazed
thing in the cloud is the can, its lid going up and down; behind it stands the horse, his
back to us, looking round.

The rare outcome (FF7's Fat-Chocobo, DEBUCHO): Rusty afterwards, blown up as round as a
balloon, his legs sticking out of the ball, dropped on them; the ring of smoke where he lands
is green too.

References: the show stills in $FS7_WORK/art-ref/rusty (NAS, never in git): two, of the one scene, his head
and neck only: a dark chestnut horse with a darker mane, a black bridle with blinkers and brass fittings,
eating out of a red can held up to him. So the coat, the tack and the can's red are the show's; the blaze
down his face is not in the stills (his face is in shadow there) and is this recipe's, so the face reads
when it turns to the camera; his body, the harness and the round form are the recipe's too.

Built with cameo_kit.py on Odin's horse's proportions (MAGIC/ODIN2.BIN on the base disc).
Closed profiles carry the coat, harness, blaze and blinkers as vertex colours. The can's label
is tiled into its wall so its letters keep their place through the close-up.

* CHOCO0 (48 bones, clips of 8 and 40 frames): the chocobo's body bone carries his barrel and
  quarters (tail welded on, up), its neck and head his; its wings are his forelegs (one bone
  each: they swing from the shoulder and do not bend); its legs his hind legs; the moogle's
  two long bare bones reach the can wherever it is, the moogle's body is the can and its head
  the can's lid.
* DEBUCHO (30 bones, clips of 5 and 10 frames): the body bone carries the ball; the upper
  body his neck and head; wings and legs his four legs; the tail bone his tail.
* clips: FF7's frame counts and FF7's roots. Clip 0 of each loops (the gallop, eight frames;
  the fall, five).

This replaces the produced models of T156 (`rusty.py`: a horse with the moogle as his
nosebag, on FF7's own chocobo clips) in mod/summons/rusty/, by Mikola's choice of the
rewrite. rusty.py stays in the repository as the record of those models; T211 (paused) holds
unlanded work on them and is not to be landed over these (docs/SUMMONS.md).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
from cameo_kit import BACK, DOWN, FWD, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FOLDER = ROOT / "mod" / "summons" / "rusty"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "choco-mog"
HORSE = "ODIN2.BIN"                              # FF7's horse: Odin's
FILES = {"run": "CHOCO0.BIN", "fat": "DEBUCHO.BIN"}
FRAMES = {"run": {0: 8, 1: 40}, "fat": {0: 5, 1: 10}}

# stored colours, sRGB (the battle engine's light lifts them)
COAT, COAT_DARK, BELLY, MANE, BLAZE, HOOF = (128, 62, 28), (96, 45, 20), (152, 86, 46), (58, 28, 16), (214, 198, 170), (34, 26, 22)
TACK, BRASS, EYE = (30, 28, 30), (206, 168, 60), (14, 10, 8)
TIN, TIN_DARK, TIN_LIGHT, LABEL, LETTER, SAUCE = (150, 154, 160), (96, 100, 108), (206, 208, 212), (190, 40, 30), (238, 214, 96), (150, 58, 22)


def _len(v: float) -> int:
    return -int(round(v))


# -- FF7's horse ---------------------------------------------------------------------------------

class Sleipnir:
    """Measure the source horse's long bones for both variants."""
    def __init__(self):
        model, _ = kit.creature(HORSE)
        self.src = kit.Source(model)

    def length(self, bone: int) -> float:
        return self.src.length(bone)


# -- Rusty at a gallop (CHOCO0) ------------------------------------------------------------------

K = 0.62                                         # Odin's horse to the chocobo's size
SPINE = 600.0                                    # the croup (the root) to the withers: the body's bone
NECK, HEAD_AT = 250.0, 110.0                     # the neck's bone; the bare bone between it and the head
HIP = (120.0, -120.0, -40.0)                     # the left stifle from the croup
SHOULDER = (120.0, -190.0, -70.0)                # the left shoulder from the withers
CAN_R, CAN_H = 215.0, 500.0                      # the can: as big as he is
CAN_ON = (0.0, 96.0, 250.0)                      # where it rides, from the croup: the middle of his back
HINGE = (0.0, CAN_H, -CAN_R)                     # the lid's hinge from the can's foot: the back of the rim


def loft(rows, sides, colour, tips=None) -> Soup:
    """Closed cross sections normal to +Z. Each panel owns its paint as well as its surface.
    A strip winds about its local centre even when the profile bends or tapers sharply."""
    angles = np.arange(sides) * math.tau / sides
    rings = [np.column_stack((width * np.sin(angles), y + depth * np.cos(angles), np.full(sides, z)))
             for z, y, width, depth in rows]
    # Smooth vertex light follows the changing profile at the nose, belly and ends of the barrel.
    # Adjacent panels therefore agree even on the PS1's integer coordinates.
    profile = np.asarray(rows, float)
    slope = np.gradient(profile[:, 1:], profile[:, 0], axis=0)
    lighting = []
    for dy, dw, dd in slope:
        normals = np.column_stack((np.sin(angles), np.cos(angles),
                                   -dw * np.sin(angles)**2 - dd * np.cos(angles)**2 - dy * np.cos(angles)))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        lighting.append(1 + normals @ np.array([.065, .13, .085]))
    parts = []
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        faces, colours = [], []
        for j in range(sides):
            k = (j + 1) % sides
            base = np.asarray(colour(i, min(j, sides - 1 - j)), float)
            ca, cb, cc, cd = (np.clip(base * lighting[row][corner], 0, 255)
                              for row, corner in ((i, j), (i, k), (i + 1, k), (i + 1, j)))
            faces.extend(kit.quad(a[j], a[k], b[k], b[j]))
            colours.extend([[ca, cb, cc], [ca, cc, cd]])
        parts.append(kit.facets(faces, colours, (a.mean(0) + b.mean(0)) / 2))
    for end, neighbour, row, sign in ((0, 1, 0, -1), (-1, -2, len(rows) - 2, 1)):
        ring = rings[end]
        centre = ring.mean(0)
        if tips is not None:
            centre[2] = tips[end]
        colours = []
        for j in range(sides):
            base = np.asarray(colour(row, min(j, sides - 1 - j)))
            colours.append([base * (1 + .085 * sign), base * lighting[end][j],
                            base * lighting[end][(j + 1) % sides]])
        parts.append(kit.facets([(centre, ring[j], ring[(j + 1) % sides]) for j in range(sides)],
                                colours, rings[neighbour].mean(0)))
    return Soup.join(parts)


def tail() -> Soup:
    """A raised, tapered brush from the dock, in the horse's resting -Z direction."""
    return loft([(0, 0, 33, 35), (78, 15, 47, 48), (210, 20, 63, 67), (380, -8, 51, 48),
                 (510, -53, 22, 28), (566, -92, 5, 7)], 7,
                lambda row, side: MANE if side < 3 else (43, 23, 18)).turned(kit.ry(180))


def neck(length, scale) -> Soup:
    # The dark crest is part of the neck all the way from the withers to the poll.
    rows = [(-.22, -12, 92, 105), (0, 0, 116, 147), (.33, 20, 103, 146),
            (.68, 29, 81, 124), (.91, 22, 67, 98), (1.10, 12, 54, 64)]
    return loft([(z * length, y * scale, w * scale, d * scale) for z, y, w, d in rows], 10,
                lambda row, side: MANE if side == 0 else COAT_DARK if side == 4 else COAT)


def leg(rows, sides=6) -> Soup:
    """Sections down a leg: distance below its joint, forward offset, width and depth, coat below this row."""
    return loft([row[:4] for row in rows], sides, lambda i, side: rows[i][4]).turned(kit.rx(90))


def shod_leg(length, hoof, upper=0.0) -> Soup:
    """One continuous cannon, fetlock, sloped pastern and hoof. The galloper also carries its upper arm here."""
    rows = [(-.24 * length, 0, 43, 50, COAT), (0, 0, 52, 57, COAT_DARK)]
    if upper:
        rows = [(-74, -8, 62, 72, COAT), (18, 0, 75, 83, COAT), (upper * .56, -12, 51, 60, COAT),
                (upper, 12, 40, 49, COAT_DARK)]
    rows += [(upper + length * .44, 10, 29, 34, COAT_DARK), (upper + length * .85, 0, 29, 33, COAT_DARK),
             (upper + length, -9, 38, 46, COAT_DARK), (upper + length + hoof * .42, 10, 31, 37, COAT_DARK),
             (upper + length + hoof * .61, 22, 40, 47, HOOF), (upper + length + hoof, 38, 51, 65, HOOF)]
    return leg(rows)


class Horse:
    """Rusty's parts on the cab horse's rig, with the long bones measured from Sleipnir."""

    def __init__(self, k: float = K):
        self.k = k
        h = self.h = Sleipnir()
        self.thigh, self.gaskin, self.cannon = h.length(39) * k, h.length(40) * k, h.length(41) * k

    def body(self) -> Soup:
        rows = [(-305, -60, 57, 68), (-240, -45, 157, 153), (-85, -35, 191, 191),
                (80, -51, 181, 184), (220, -68, 184, 181), (330, -77, 199, 187),
                (392, -77, 203, 194), (440, -73, 202, 201), (510, -64, 193, 212),
                (550, -56, 182, 208), (587, -47, 160, 186), (655, -26, 111, 135), (685, -14, 71, 83)]

        def coat(row, side):
            if row == 6 or row == 9:
                return BRASS if row == 6 and side == 2 else TACK
            if 5 <= row <= 7 and side == 0:
                return TACK
            return BELLY if side == 5 else COAT
        barrel = loft(rows, 12, coat)
        brush = tail().turned(kit.rx(57)).moved((0, 47, -244))
        return Soup.join([barrel, brush])

    def neck(self) -> Soup:
        return neck(NECK + HEAD_AT, 1)

    def head(self) -> Soup:
        """Broad cheeks, a long nasal bridge and a soft muzzle. Bridle, blinkers and eyes share the face panels."""
        rows = [(-84, 16, 49, 53), (-40, 8, 70, 90), (-2, 5, 86, 99), (24, 0, 90, 102),
                (49, -2, 90, 97), (84, -6, 83, 86), (115, -12, 73, 75), (183, -25, 54, 58),
                (204, -29, 53, 55), (241, -35, 57, 54), (273, -39, 54, 48), (298, -41, 39, 35)]

        def face(row, side):
            if row in (2, 7):
                return BRASS if row == 2 and side == 3 else TACK
            if row in (3, 4) and side in (2, 3):
                return TACK
            if row == 5 and side == 2:
                return EYE
            if row == 9 and side == 2:
                return (48, 29, 25)
            if row >= 4 and side == 0:
                return BLAZE
            if row >= 9:
                return (146, 94, 69)
            return COAT_DARK if side == 5 else COAT
        cheek = loft(rows, 12, face)
        # Solid cupped ears, sloped slightly out from the poll; rear and front have distinct colour.
        ear = loft([(0, 0, 23, 26), (35, 0, 25, 22), (78, -5, 18, 14), (112, -10, 4, 5)], 6,
                   lambda row, side: (152, 87, 62) if side >= 2 and row else COAT_DARK)
        ear = ear.turned(kit.rz(-13) @ kit.rx(-90)).moved((43, 68, -30))
        return Soup.join([cheek, ear, ear.mirrored()]).scaled(self.k / K)

    def hind(self) -> tuple[Soup, Soup, Soup, Soup]:
        t, g, c, hoof = self.thigh, self.gaskin, self.cannon, self.h.length(42) * self.k
        return (leg([(-80, -16, 71, 95, COAT), (10, -16, 87, 114, COAT), (.52 * t, 0, 62, 82, COAT),
                     (.90 * t, 6, 45, 56, COAT), (t + 29, 0, 31, 38, COAT)]),
                leg([(-37, 0, 36, 40, COAT), (.12 * g, 0, 46, 58, COAT), (.68 * g, -13, 38, 49, COAT_DARK),
                     (g, -17, 37, 45, COAT_DARK), (g + 28, -3, 24, 30, COAT_DARK)]),
                leg([(-32, -4, 31, 37, COAT_DARK), (.14 * c, 0, 34, 41, COAT_DARK), (.72 * c, 0, 24, 29, COAT_DARK),
                     (.95 * c, -6, 33, 40, COAT_DARK), (c + 21, 1, 24, 29, COAT_DARK)]),
                leg([(-29, -3, 27, 31, COAT_DARK), (.28 * hoof, 9, 32, 38, COAT_DARK),
                     (.59 * hoof, 19, 39, 48, HOOF), (hoof, 35, 52, 65, HOOF)]))

    def foreleg(self) -> Soup:
        return shod_leg(self.h.length(25) * self.k, self.h.length(26) * self.k, self.h.length(24) * self.k)


def label(a, b, c, d) -> Soup:
    """Tile the word into the two wide panels; triangulate the red margin up to the same four shell corners."""
    glyphs = {"B": ("1110", "1001", "1110", "1001", "1110"), "E": ("1111", "1000", "1110", "1000", "1111"),
              "F": ("1111", "1000", "1110", "1000", "1000")}
    pixels = ["0".join(glyphs[ch][row] for ch in "BEEF") for row in reversed(range(5))]
    # A to B travels +X on the front panel, -X on the back. The two words both read from outside.
    us = np.linspace(.06, .94, len(pixels[0]) + 1)
    vs = (.23, .30, .455, .525, .69, .76)
    grid = [[(1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * c) for u in us] for v in vs]
    # Split a row only at a colour change. The row above and below share every boundary vertex,
    # so a wide yellow stroke has no hidden red backing or T-junction after integer rounding.
    ends = [{0, len(row)} | {j for j in range(1, len(row)) if row[j] != row[j - 1]} for row in pixels]
    seams = [ends[0], *(a | b for a, b in zip(ends, ends[1:])), ends[-1]]
    tris, cols = [], []
    for i, stops in enumerate(ends):
        ordered = sorted(stops)
        for left, right in zip(ordered, ordered[1:]):
            lo, hi = left, left
            for j in sorted((seams[i] | seams[i + 1]) & set(range(left + 1, right + 1))):
                if j in seams[i]:
                    tris.append((grid[i][lo], grid[i][j], grid[i + 1][hi]))
                    lo = j
                if j in seams[i + 1]:
                    tris.append((grid[i][lo], grid[i + 1][j], grid[i + 1][hi]))
                    hi = j
            cols.extend([LETTER if pixels[i][left] == "1" else LABEL] * (len(tris) - len(cols)))
    for start, end, edge in [(a, b, [grid[0][j] for j in sorted(seams[0])]), (b, c, [row[-1] for row in grid]),
                             (c, d, [grid[-1][j] for j in sorted(seams[-1], reverse=True)]), (d, a, [row[0] for row in reversed(grid)])]:
        tris.append((start, end, edge[-1]))
        tris.extend((start, right, left) for left, right in zip(edge, edge[1:]))
    cols.extend([LABEL] * (len(tris) - len(cols)))
    return kit.facets(tris, cols, (0, CAN_H / 2, 0))


def can(r: float = CAN_R, height: float = CAN_H) -> tuple[Soup, Soup]:
    angles = np.radians([-36, 36, 64, 90, 116, 144, 216, 244, 270, 296])
    n = len(angles)

    def ring(y, scale, dent=0):
        radii = np.full(n, r * scale)
        radii[8] *= 1 - dent
        return np.column_stack((radii * np.sin(angles), np.full(n, y * height), radii * np.cos(angles)))
    rings = [ring(0, .96), ring(.035, 1), ring(.14, .98, .04), ring(.82, .98, .13),
             ring(.955, 1), ring(1, 1), ring(1, .91), ring(.32, .84)]
    strips = [TIN_DARK, TIN, LABEL, TIN, TIN_LIGHT, TIN_LIGHT, (81, 71, 66)]
    parts = []
    for i, (lower, upper) in enumerate(zip(rings, rings[1:])):
        for j in range(n):
            k = (j + 1) % n
            corners = (lower[j], lower[k], upper[k], upper[j])
            if i == 2 and j in (0, 5):
                parts.append(label(*corners))
                continue
            centre = (0, .5 * height, 0)
            if i == 6:  # the inner wall faces the hollow, away from a point outside the tin
                centre = (lower[j] + lower[k]) * .75
            colours = strips[i]
            if i == 6:
                dark = (44, 29, 22)
                colours = [[colours, colours, dark], [colours, dark, dark]]
            parts.append(kit.facets(kit.quad(*corners), colours, centre, lit=(.16, .08)))
    for rim, y, col, below in [(rings[0], 0, TIN_DARK, False), (rings[-1], .18 * height, (61, 33, 23), True)]:
        parts.append(kit.facets([((0, y, 0), rim[j], rim[(j + 1) % n]) for j in range(n)], col,
                                (0, -height if below else height, 0)))
    # Round the lid to the same profile as the rim. It hinges above the lip and has two distinct sides.
    centre = np.array([0, 7, r])
    edge = ring(0, .96) + centre

    def lid_face(dy, colour, mid):
        return kit.facets([(centre + [0, dy, 0], edge[j], edge[(j + 1) % n]) for j in range(n)],
                          [[mid, colour, colour]] * n, centre - [0, dy * 3, 0])
    return Soup.join(parts), Soup.join([lid_face(9, TIN, TIN_LIGHT), lid_face(-6, TIN_DARK, SAUCE)])


def run_figure(horse: Horse) -> tuple[kit.Human, kit.Binding, dict[str, Soup]]:
    hind = horse.hind()
    fore = horse.foreleg()
    tin, lid = can()
    mirror = lambda s: s.mirrored()                           # noqa: E731
    meshes = {"body": horse.body(), "neck": horse.neck(), "head": horse.head(),
              "fore_l": fore, "fore_r": mirror(fore),
              "thigh_l": hind[0], "gaskin_l": hind[1], "cannon_l": hind[2], "hoof_l": hind[3],
              "thigh_r": mirror(hind[0]), "gaskin_r": mirror(hind[1]), "cannon_r": mirror(hind[2]), "hoof_r": mirror(hind[3]),
              "can": tin, "lid": lid}
    sh_l = (SHOULDER[0], SHOULDER[1], SPINE + SHOULDER[2])
    sh_r = (-SHOULDER[0], SHOULDER[1], SPINE + SHOULDER[2])
    human = Roaming({
        "body": Part(None, (0, 0, 0)),                        # the croup: he faces +Z
        "neck": Part("body", (0, 0, SPINE)),
        "head": Part("neck", (0, 0, NECK + HEAD_AT)),
        "fore_l": Part("body", sh_l), "fore_r": Part("body", sh_r),
        "thigh_l": Part("body", HIP), "gaskin_l": Part("thigh_l", (0, -horse.thigh, 0)), "cannon_l": Part("gaskin_l", (0, -horse.gaskin, 0)),
        "hoof_l": Part("cannon_l", (0, -horse.cannon, 0)),
        "thigh_r": Part("body", (-HIP[0], HIP[1], HIP[2])), "gaskin_r": Part("thigh_r", (0, -horse.thigh, 0)), "cannon_r": Part("gaskin_r", (0, -horse.gaskin, 0)),
        "hoof_r": Part("cannon_r", (0, -horse.cannon, 0)),
        "can": Part("body", CAN_ON),
        "lid": Part("can", HINGE),
    })
    reach = float(np.linalg.norm(SHOULDER))
    bind = kit.Binding(
        carry={1: ("body", FWD), 2: ("neck", FWD), 4: ("head", FWD),
               7: ("fore_l", DOWN), 9: ("fore_r", DOWN),
               37: ("thigh_l", DOWN), 38: ("gaskin_l", DOWN), 39: ("cannon_l", DOWN), 40: ("hoof_l", DOWN),
               43: ("thigh_r", DOWN), 44: ("gaskin_r", DOWN), 45: ("cannon_r", DOWN), 46: ("hoof_r", DOWN),
               12: ("can", kit.unit(HINGE)), 13: ("lid", FWD)},
        aim={6: ("body", sh_l), 8: ("body", sh_r), 36: ("body", HIP), 42: ("body", (-HIP[0], HIP[1], HIP[2]))},
        ik=[((10,), (11,), "can", (0, 0, 0), (0, 1, 0))],                  # the moogle's two long bare bones: to the can, wherever it is
        lengths={1: _len(SPINE), 2: _len(NECK), 3: _len(HEAD_AT), 6: _len(reach), 8: _len(reach),
                 36: _len(float(np.linalg.norm(HIP))), 42: _len(float(np.linalg.norm(HIP))),
                 37: _len(horse.thigh), 38: _len(horse.gaskin), 39: _len(horse.cannon), 43: _len(horse.thigh), 44: _len(horse.gaskin), 45: _len(horse.cannon),
                 10: -1300, 11: -1300, 12: _len(float(np.linalg.norm(HINGE)))},
    )
    return human, bind, meshes


class Roaming(kit.Human):
    """A part's place may be the clip's, not the tree's (the can off his back; the horse's place beside it): `put`
    moves a part's joint in its parent's frame before a frame is solved."""

    def __init__(self, parts):
        super().__init__(parts)
        self.base = dict(parts)

    def put(self, **at) -> None:
        self.parts = dict(self.base)
        for name, v in at.items():
            self.parts[name] = Part(self.base[name].parent, tuple(float(x) for x in v))


def ff7_roots(file: str, clip: int) -> list[np.ndarray]:
    model, _ = kit.creature(file)
    return [kit.FLIP @ np.asarray(pos, float) for pos, _ in model.clips()[0][clip][1].frames]


def gallop(horse: Horse, human: Roaming):
    """Clip 0, eight frames that loop while the effect runs him in: a gallop, the can rattling on his back."""
    roots = ff7_roots(FILES["run"], 0)

    def at(f: int):
        t = math.tau * f / 8
        pose = {"body": turn(4 * math.sin(t), 0, 0),
                "neck": turn(-34 + 8 * math.sin(t + .6), 0, 0), "head": turn(40 - 6 * math.sin(t + .9), 0, 0),
                "fore_l": turn(-34 * math.sin(t), 0, 0), "fore_r": turn(-34 * math.sin(t + .9), 0, 0)}
        for side, ph in (("l", math.pi), ("r", math.pi + .9)):                 # the hind pair half a stride behind the fore
            s = math.sin(t + ph)
            pose["thigh_" + side] = turn(-20 - 30 * s, 0, 0)
            pose["gaskin_" + side] = turn(44 + 24 * math.cos(t + ph), 0, 0)
            pose["cannon_" + side] = turn(-40 - 20 * math.cos(t + ph), 0, 0)
            pose["hoof_" + side] = turn(14, 0, 0)
        hop = max(0.0, math.sin(t + 1.2))
        human.put(can=np.asarray(CAN_ON) + [0, 46 * hop, 0])                 # it leaves his back a little every stride
        pose["can"] = turn(-6 + 10 * math.sin(t + 1.2), 0, 7 * math.sin(t))
        pose["lid"] = turn(-(8 + 34 * hop), 0, 0)                            # and its lid jumps
        return pose, roots[f % len(roots)]
    return at


# After the BOOM FF7's camera holds for 2.6 s on where its moogle sits. Found in the engine: it is a fixed camera (the
# can lifted 350 units went out of the top of the frame), close on the creature's right and looking along +X (the horse
# walked round the can, the can turned once), with a long lens: the frame is the floor and some 640 units above it
# whatever the distance, so a standing horse is cut off at the belly. What the frame holds is the can and, if he bows
# right down to it (forelegs out in front, quarters in the air), his head and neck.
# Where things are then, from the root FF7's clip has (left, up, forward): the can a little to the picture's left of
# where the moogle sits, on the floor; the horse side on behind it, his croup off the picture's right
CAN_DOWN = (0.0, -1121.0, 1236.0 - 170.0)
STAND = (330.0, 0.0, 1250.0)                     # his croup from the can's foot (the height is his own: hooves on the floor)
BOW = 31.0                                       # how far his body tips down in front
CAN_FACES = -90.0                                # the can's turn: the word to the camera
# his neck and head by frame: (neck pitch, neck yaw, head pitch, head yaw) degrees. Down to the can; a sniff; the lid
# jumps and he starts back; round to the lens; and held there
NOSE = [(0, (-34, 0, 30, 0)), (7, (-6, 0, 22, 0)), (10, (0, 0, 28, 0)), (12, (-6, 0, 20, 0)), (15, (-30, 0, 30, 0)),
        (21, (-12, 34, 22, 50)), (36, (-12, 34, 22, 50)), (39, (-12, 26, 22, 40))]


def aftermath(horse: Horse, human: Roaming):
    """Clip 1, forty frames once: the can sits dazed where FF7's moogle does, rocking, its lid going up and down; the
    horse's head comes down into the picture beside it, sniffs, starts back when the lid jumps, and turns to look at us."""
    roots = ff7_roots(FILES["run"], 1)
    base = roots[4]                                                         # FF7's root once the moogle is down
    spot = base + np.asarray(CAN_DOWN, float)

    def stance(f: int) -> dict:
        n = kit.keyed(NOSE, f)
        pose = {"body": kit.ry(180) @ turn(BOW, 0, 0),                       # side on, facing the picture's left, bowed
                "neck": turn(n[0], n[1], 0), "head": turn(n[2], n[3], 0),
                "fore_l": turn(-BOW - 47, 0, 0), "fore_r": turn(-BOW - 41, 0, 0)}      # forelegs out along the floor in front of him
        for side, lean in (("l", 0.0), ("r", 10.0)):
            pose["thigh_" + side] = turn(-BOW - 34 - lean, 0, 0)
            pose["gaskin_" + side] = turn(62 + lean, 0, 0)
            pose["cannon_" + side] = turn(-44, 0, 0)
            pose["hoof_" + side] = turn(14, 0, 0)
        return pose

    def floor(pose: dict) -> float:
        """How high his croup is with his lowest hind hoof on the floor."""
        human.put()
        fig = human.fk(pose)
        low = min(float((fig["hoof_" + side][1] + fig["hoof_" + side][0] @ np.array([0.0, -horse.h.length(42) * horse.k, 0.0]))[1]) for side in ("l", "r"))
        return -low

    def at(f: int):
        t = math.tau * f / 40
        pose = stance(f)
        croup = spot + np.asarray(STAND, float) + [0.0, floor(pose), 0.0]
        r_body = np.asarray(pose["body"], float)
        human.put(can=r_body.T @ (spot - croup))
        jump = max(0.0, 1 - abs(f - 12) / 3.0)                               # the lid jumps under his nose
        rock = math.sin(3 * t)
        pose["world:can"] = kit.ry(CAN_FACES) @ turn(5 * math.sin(6 * t), 0, 11 * rock)      # rocking on its rim, dazed
        pose["lid"] = turn(-(24 + 22 * math.sin(4 * t) + 60 * jump), 0, 0)   # the lid: up and down, slowly
        return pose, croup
    return at


# -- Rusty blown up round (DEBUCHO) --------------------------------------------------------------

BALL = 2350.0                                    # the round of him
FAT_K = 2.3                                      # Odin's horse's parts on the ball: legs, neck, head, tail
FAT_NECK = 900.0


def ball() -> Soup:
    """Longitudinal rings let the stretched girth and saddle pad follow the inflated skin exactly."""
    stations = [-.992, -.91, -.72, -.46, -.15, .02, .16, .26, .44, .65, .83, .95, .993]
    rows = [(z * BALL * 1.05, 0, BALL * math.sqrt(1 - z * z), .99 * BALL * math.sqrt(1 - z * z)) for z in stations]

    def coat(i, side):
        if i == 6:
            return (142, 116, 54) if side == 3 else TACK
        if 5 <= i <= 7 and side == 0:
            return TACK
        return COAT
    return loft(rows, 16, coat, tips=(-1.05 * BALL, 1.05 * BALL))


def fat_figure(horse: Horse):
    """The ball, and sticking out of it a short neck and his head, the ends of four legs and his tail, at the horse's
    own size times FAT_K: small things on a very round horse."""
    h, k = horse.h, FAT_K
    big = Horse(k * 1.45)                                     # his head: not as shrunken as the rest
    short_neck = neck(FAT_NECK, k / K * 1.25)
    # Stocky legs disappear into the belly at the root; each shin, pastern and hoof is one closed surface.
    fore = shod_leg(h.length(25) * K, h.length(26) * K).scaled(1.27 * k / K, k / K, 1.23 * k / K)
    hind = shod_leg(h.length(41) * K, h.length(42) * K).scaled(1.27 * k / K, k / K, 1.23 * k / K)
    brush = tail().scaled(k / K * 1.15, k / K * 1.15, k / K * .85)
    out = lambda v, r=BALL * .94: tuple(float(x) for x in kit.unit(v) * r)       # noqa: E731
    at = {"neck": out((0, .50, .87)), "tail": out((0, .45, -.9)),
          "fore_l": out((.50, -.66, .56)), "fore_r": out((-.50, -.66, .56)), "hind_l": out((.54, -.68, -.5)), "hind_r": out((-.54, -.68, -.5))}
    human = kit.Human({
        "ball": Part(None, (0, 0, 0)),
        "neck": Part("ball", at["neck"]), "head": Part("neck", (0, 0, FAT_NECK)),
        "tail": Part("ball", at["tail"]),
        "fore_l": Part("ball", at["fore_l"]), "fore_r": Part("ball", at["fore_r"]),
        "hind_l": Part("ball", at["hind_l"]), "hind_r": Part("ball", at["hind_r"]),
    })
    mirror = lambda s_: s_.mirrored()                         # noqa: E731
    meshes = {"ball": ball(), "neck": short_neck, "head": big.head(), "tail": brush, "fore_l": fore, "fore_r": mirror(fore),
              "hind_l": hind, "hind_r": mirror(hind)}
    far = BALL * .94
    gap = lambda a_, b_: float(np.linalg.norm(np.subtract(at[a_], at[b_])))      # noqa: E731
    bind = kit.Binding(
        # the fat bird's body bone runs from the middle of the ball to where his neck comes out; its wings' bare bones
        # reach the forelegs from there; from the middle, bare bones reach the tail and the hind legs
        carry={1: ("ball", kit.unit(at["neck"])), 2: ("neck", FWD), 3: ("head", FWD), 11: ("tail", BACK),
               7: ("fore_l", DOWN), 9: ("fore_r", DOWN), 13: ("hind_l", DOWN), 22: ("hind_r", DOWN)},
        aim={6: ("ball", at["fore_l"]), 8: ("ball", at["fore_r"]), 10: ("ball", at["tail"]), 12: ("ball", at["hind_l"]), 21: ("ball", at["hind_r"])},
        lengths={1: _len(far), 2: _len(FAT_NECK), 6: _len(gap("neck", "fore_l")), 8: _len(gap("neck", "fore_r")),
                 10: _len(far), 12: _len(far), 21: _len(far)},
    )
    return human, bind, meshes, at


def _out(at: dict, name: str, swing=(0.0, 0.0)) -> np.ndarray:
    """A leg's turn so it sticks straight out of the ball where it joins it, swung a little (fore and aft, sideways)."""
    d = kit.unit(at[name])
    return kit.hang(kit.unit(d + np.array([swing[1], 0.0, swing[0]])), FWD)


def falling(at: dict):
    """Clip 0, five frames that loop while he comes down: the ball rolling a little, the legs paddling, the tail up."""
    roots = ff7_roots(FILES["fat"], 0)

    def frame(f: int):
        t = math.tau * f / 5
        pose = {"ball": turn(6 * math.sin(t), 0, 5 * math.cos(t)),
                "neck": turn(-20, 0, 0), "head": turn(58 + 6 * math.sin(t), 0, 0),          # looking down at where he is going
                "tail": turn(62 + 8 * math.sin(t), 0, 0)}                                   # up
        for i, name in enumerate(("fore_l", "fore_r", "hind_l", "hind_r")):
            pose["world:" + name] = _out(at, name, (.34 * math.sin(t + i * 1.6), 0.0))
        return pose, roots[f % len(roots)]
    return frame


def landed(at: dict):
    """Clip 1, ten frames once, the last held: he lands, the legs fly out sideways, the tail shoots up, the head comes
    up and round."""
    roots = ff7_roots(FILES["fat"], 1)

    def frame(f: int):
        hit = kit.ease(f / 3.0)
        settle = kit.ease((f - 4) / 5.0)
        pose = {"ball": turn(8 * (1 - settle) * math.sin(f * 1.9), 0, 0),
                "neck": turn(-20 - 30 * hit, 40 * settle, 0), "head": turn(58 - 36 * hit, 44 * settle, 0),
                "tail": turn(62 + 46 * hit - 14 * settle, 0, 0)}                           # bolt upright
        for i, name in enumerate(("fore_l", "fore_r", "hind_l", "hind_r")):
            side = 1.0 if name.endswith("_l") else -1.0
            pose["world:" + name] = _out(at, name, (0.0, side * .9 * hit))                # splayed
        return pose, roots[min(f, len(roots) - 1)]
    return frame


def build(out: Path = FOLDER) -> dict:
    horse = Horse()
    note = {"recipe": "mod/graphics/source/models/rusty_beefareeno.py", "cameo": "Rusty", "ff7_source": HORSE}
    human, bind, meshes = run_figure(horse)
    rep = {"run": kit.build(FILES["run"], human, bind, meshes, {0: (gallop(horse, human), 8), 1: (aftermath(horse, human), 40)},
                            Path(out) / "CHOCO0.glb", {**note, "scale": K, "parts": {k: len(v) for k, v in meshes.items()}})}
    human, bind, meshes, at = fat_figure(horse)
    rep["fat"] = kit.build(FILES["fat"], human, bind, meshes, {0: (falling(at), 5), 1: (landed(at), 10)},
                           Path(out) / "DEBUCHO.glb", {**note, "scale": FAT_K, "parts": {k: len(v) for k, v in meshes.items()}})
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the results (default: mod/summons/rusty)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to them")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/choco-mog/)")
    a = ap.parse_args()
    out = a.out or FOLDER
    rep = build(out)
    for key, r in rep.items():
        print(kit.report_json(r))
        print(kit.report_json(kit.check(FILES[key], Path(out) / (FILES[key].split(".")[0] + ".glb"))))
    if a.cards:
        g = Path(out) / "CHOCO0.glb"
        kit.cards(g, CARDS, "rusty", "Rusty and the Beef-a-reeno (Choco/Mog's summon, CHOCO0)", "anim00", 0, [0, 2, 4, 6], (4,), [0],
                  more={"anim01": [10, 28]})
        g = Path(out) / "DEBUCHO.glb"
        kit.cards(g, CARDS, "rusty-round", "Rusty blown up round (the rare outcome, DEBUCHO)", "anim01", 9, [2, 9], (3,), [9],
                  more={"anim00": [0, 2]})
    if a.sheet:
        g = Path(out) / "CHOCO0.glb"
        kit.preview(g, g.with_name("CHOCO0-run.png"), "anim00", [0, 2, 4, 6], yaws=(0, 60, 90, 180), size=(300, 300), close=True, title="Rusty: the gallop")
        kit.preview(g, g.with_name("CHOCO0-after.png"), "anim01", [10, 28], yaws=(0, 60, 90, 180), size=(300, 300), close=True, title="Rusty: after the BOOM")
        g = Path(out) / "DEBUCHO.glb"
        kit.preview(g, g.with_name("DEBUCHO-fall.png"), "anim00", [0, 2], yaws=(0, 60, 90, 180), size=(300, 300), close=True, title="Rusty blown up round: the fall")
        kit.preview(g, g.with_name("DEBUCHO-land.png"), "anim01", [2, 9], yaws=(0, 60, 90, 180), size=(300, 300), close=True, title="Rusty blown up round: the landing")


if __name__ == "__main__":
    main()

"""Cookware on the original battle rigs. Run with uv run python and this file."""

from math import cos, pi, sin

import cameo_kit as k
from fs7 import battlemodel, config
from fs7.disc import Disc
from midgar_neighbors import write_parts

join = k.Soup.join
steel = (182, 189, 195)
iron = (47, 44, 43)
wood = (169, 93, 45)
paper = (246, 234, 195)


def rod(a, b, width, colour, sides=5):
    return k.tube([a, b], [width, width], colour, sides=sides)


def kernel(x, y, z):
    """Three pale popped lobes around a toasted centre, large enough to read at 320 px."""
    lobes = []
    for dx, dy, dz, radius, colour in [
        (0, 0, 0, 31, (187, 113, 38)),
        (-19, 18, 2, 29, paper),
        (14, 24, -10, 32, (250, 223, 145)),
        (12, 10, 24, 28, (253, 244, 203)),
    ]:
        lobes.append(
            k.tube(
                [(dx, dy - radius, dz), (dx, dy, dz), (dx, dy + radius, dz)],
                [5, radius, 6],
                colour,
                sides=5,
            )
        )
    return join(lobes).moved((x, y, z))


def popcorn():
    pan = k.tube(
        [(0, 215, 40), (0, 251, 40), (0, 383, 40)],
        [223, 254, 337],
        [(114, 36, 30), (174, 46, 32), (231, 77, 39)],
        sides=14,
    )
    rim = rod((0, 371, 40), (0, 405, 40), 347, steel, 14)
    shank = rod((0, 352, -230), (8, 399, -528), 30, steel)
    grip = k.tube(
        [(8, 399, -500), (11, 410, -558), (17, 446, -811)], [42, 58, 52], iron
    )
    # Pleats with alternating ridges catch the light as FF7 swells the Bomb.
    rings = []
    for y, radius, pleat in [
        (403, 330, 0),
        (541, 278, 24),
        (639, 177, 17),
        (686, 36, 4),
    ]:
        rings.append(
            [
                (
                    (radius - (i % 2) * pleat) * cos(pi * i / 8),
                    y + (i % 2) * pleat,
                    40 + (radius - (i % 2) * pleat) * sin(pi * i / 8),
                )
                for i in range(16)
            ]
        )
    foil = []
    for low, high in zip(rings, rings[1:]):
        for i in range(16):
            j = (i + 1) % 16
            shade = [
                (140, 151, 160),
                (225, 228, 222),
                (178, 185, 194),
                (203, 208, 208),
            ][i % 4]
            foil.append(
                k.facets(
                    k.quad(low[i], low[j], high[j], high[i]),
                    shade,
                    centre=(0, 377, 40),
                    lit=(0.2, 0.12),
                )
            )
    for i in range(16):
        foil.append(
            k.facets(
                [(rings[-1][i], rings[-1][(i + 1) % 16], (0, 692, 40))],
                steel,
                centre=(0, 377, 40),
            )
        )
    parts = {1: join([pan, rim, shank, grip]), 2: join(foil)}
    # The old flames and fists become individual pieces shaken loose by the pan.
    for bone, centre in {
        9: (130, 712, 0),
        13: (-90, 728, 23),
        17: (-25, 662, -122),
        21: (22, 684, 171),
        23: (348, 480, 72),
        25: (-348, 477, 32),
    }.items():
        parts[bone] = kernel(*centre)
    return parts


def rotisserie():
    torso = k.tube(
        [(0, 846, -300), (0, 846, -172), (0, 846, 95), (0, 851, 260)],
        [70, 199, 211, 101],
        (189, 114, 55),
        sides=9,
    )
    spit = rod((0, 851, -700), (0, 851, 594), 27, steel)
    crank = rod((0, 851, -688), (0, 1120, -688), 26, steel)
    grip = rod((0, 1120, -666), (0, 1120, -941), 53, wood)
    parts = {1: join([torso, spit, crank, grip])}
    # Folded paper frills bob on the two wing tips on the original running cycle.
    for bone, x, z in [(6, 244, 354), (20, -234, 298)]:
        wing = k.tube(
            [(x, 682, z - 125), (x, 610, z - 40), (x, 568, z + 92)],
            [53, 100, 39],
            (173, 95, 50),
            sides=6,
        )
        cuff = k.tube(
            [(x, 568, z + 62), (x, 553, z + 135), (x, 543, z + 173)],
            [49, 52, 82],
            paper,
            sides=6,
        )
        parts[bone] = join([wing, cuff])
    return parts


def crossing_guard():
    """One wing carries an octagonal paddle with a raised white hand on both faces."""
    x, y, z = 333, 1300, -483
    handle = rod((x, 624, z), (x, y, z), 35, wood, 4)
    sign = k.tube(
        [(x - 23, y, z), (x + 23, y, z)], [252, 252], paper, sides=8, twist=pi / 8
    )
    parts = [sign, handle]
    for side in (-1, 1):
        face = x + side * 28
        ring = [
            (face, y + 225 * cos((i + 0.5) * pi / 4), z + 225 * sin((i + 0.5) * pi / 4))
            for i in range(8)
        ]
        parts.append(
            k.facets(
                [(ring[0], ring[i], ring[i + 1]) for i in range(1, 7)],
                (199, 39, 34),
                centre=(x, y, z),
            )
        )
        face += side * 5

        def rectangle(lo, hi, left, right):
            return k.quad(
                (face, y + lo, z + left),
                (face, y + hi, z + left),
                (face, y + hi, z + right),
                (face, y + lo, z + right),
            )

        hand = rectangle(-106, 27, -57, 61)
        for j, height in enumerate((76, 111, 126, 94)):
            finger = -57 + 30 * j
            hand += rectangle(27, height, finger, finger + 22)
        hand += [
            ((face, y - 65, z - 57), (face, y + 26, z - 107), (face, y + 9, z - 55))
        ]
        parts.append(k.facets(hand, paper, centre=(x, y, z)))
    wingtip = k.tube(
        [(339, 840, -170), (331, 760, -408), (x, 653, z)],
        [74, 92, 42],
        (141, 95, 54),
        sides=5,
    )
    vest = k.tube(
        [(91, 918, 238), (209, 925, 106), (271, 874, -93)],
        [69, 128, 95],
        (233, 119, 36),
        sides=5,
    )
    sleeve = k.tube(
        [(271, 874, -92), (339, 840, -170)],
        [95, 66],
        [(230, 116, 37), paper],
        sides=5,
    )
    return {7: vest, 8: sleeve, 9: wingtip, 10: join(parts)}


if __name__ == "__main__":
    disc = Disc.open(config.base_bin(1))
    try:
        for eid, model in [
            (80, rotisserie()),
            (104, crossing_guard()),
            (105, popcorn()),
        ]:
            write_parts(battlemodel.load(disc, f"ENEMY{eid:03}"), model)
    finally:
        disc.close()

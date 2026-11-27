"""Props for the nested takeout order, rye ladies, late cacti and movers (T474).

Run with uv run python mod/graphics/source/models/bestiary_props.py.
The figures use the game's own idle, attack, release and death animations.
"""

import numpy as np

import cameo_kit as k
from midgar_neighbors import write_parts
from fs7 import battlemodel as bm, config
from fs7.disc import Disc

paper = (234, 212, 166)
red = (171, 49, 39)
ink = (61, 48, 39)
brass = (201, 149, 61)
join = k.Soup.join


def pail(bottom, top, y0, y1):
    """The tapered sides, the inside walls and the bottom of an open takeout carton."""
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    rings = [
        [(x * w, y, z * w) for x, z in corners]
        for y, w in [(y0, bottom), (y1, top), (y1, top - 15), (y0 + 26, bottom - 15)]
    ]
    parts = []
    for j, color in enumerate([paper, (249, 232, 186), (174, 151, 108)]):
        for i in range(4):
            a, b = rings[j : j + 2]
            n = (i + 1) % 4
            face = k.quad(a[i], a[n], b[n], b[i])
            centre = (
                np.mean(face[0], axis=0) * (1.7, 0, 1.7) if j == 2 else (0, y0 + 45, 0)
            )
            parts.append(k.facets(face, color, centre=centre, lit=(0.25, 0.28)))
    for ring, cy, color in [(rings[0], y0 + 20, paper), (rings[3], y0, ink)]:
        parts.append(k.facets(k.quad(*ring), color, centre=(0, cy, 0)))
    # The red diamond is printed on each sloping wall. The chopsticks and wire
    # stay on the moving lid, so the smaller order is visible when it opens.
    for i in range(4):

        def point(x, y):
            z = bottom + (top - bottom) * (y - y0) / (y1 - y0) + 5
            return ((x, y, z), (z, y, -x), (-x, y, -z), (-z, y, x))[i]

        h = (y0 + y1) * 0.5
        parts.append(
            k.facets(
                k.quad(
                    point(-105, h), point(0, h + 104), point(105, h), point(0, h - 104)
                ),
                red,
                centre=(0, h, 0),
            )
        )
    return join(parts)


def takeout(eid):
    if eid == 98:
        cup = k.tube([(0, 60, 0), (0, 295, 0)], [117, 174], (101, 66, 46), sides=10)
        lip = k.tube([(0, 275, 0), (0, 307, 0)], [180, 180], paper, sides=10)
        cap = k.tube([(0, 304, 0), (0, 368, 0)], [184, 172], red, sides=10)
        tab = k.box((68, 305, -44), (223, 333, 44), red)
        return {1: join([cup, lip]), 4: join([cap, tab])}
    scale = 1 if eid == 96 else 0.68

    def flap(y, depth, tip):
        pts = [
            (-393, y, -depth),
            (393, y, -depth),
            (320, y + 57, tip),
            (-320, y + 57, tip),
        ]
        top = k.facets(k.quad(*pts), paper, centre=(0, 300, 0), lit=(0.23, 0.15))
        return join([top, k.Soup(top.pos[:, ::-1], top.col[:, ::-1] * 0.72)])

    wire = k.tube(
        [
            (-405, 618, 0),
            (-425, 917, 0),
            (-270, 1138, 0),
            (270, 1138, 0),
            (425, 917, 0),
            (405, 618, 0),
        ],
        [15] * 6,
        (80, 78, 73),
        sides=5,
        follow_path=True,
    )
    sticks = [
        k.tube([(x, 640, 210), (x - 128, 1260, 246)], [12, 22], brass, sides=5)
        for x in (-235, -169)
    ]
    lid = join([flap(633, 409, 25), flap(642, 409, 0).scaled(1, 1, -1), wire, *sticks])
    return {1: pail(304, 408, 47, 647).scaled(scale), 4: lid.scaled(scale)}


def rye():
    loaf = k.tube(
        [(-149, 0, 0), (-120, 0, 0), (134, 0, 0), (150, 0, 0)],
        [34, 69, 64, 36],
        (168, 98, 45),
        sides=7,
    ).scaled(1, 0.9, 1)
    crumbs = []
    for x in (-54, 38):
        crumbs.append(
            k.tube(
                [(x - 12, 54, -31), (x + 11, 60, 22)],
                [8, 7],
                paper,
                sides=4,
            )
        )
    handle = k.tube(
        [(-98, 33, 0), (-67, 109, 0), (67, 109, 0), (98, 33, 0)],
        [7] * 4,
        (102, 76, 44),
        sides=4,
        follow_path=True,
    )
    wrap = k.box((-99, -63, -64), (91, -19, 64), (213, 177, 120))
    return (
        join([loaf, wrap, handle, *crumbs])
        .scaled(1.45, 1.2, 1.4)
        .moved((-101, 140, 231))
    )


def commute():
    # The retail arm whips back on the run. Give the briefcase air under the elbow.
    leather = (106, 58, 35)
    green = (75, 128, 73)
    case = k.box((-94, 90, -139), (-48, 191, 32), leather)
    # A punched leather handle, seen from either side of the case.
    handle_faces = []
    for z0, z1, y0, y1 in [
        (-97, -87, 188, 229),
        (-38, -28, 188, 229),
        (-87, -38, 219, 229),
    ]:
        pts = [(-72, y0, z0), (-72, y1, z0), (-72, y1, z1), (-72, y0, z1)]
        panel = k.facets(k.quad(*pts), brass, centre=(-80, 200, -60))
        handle_faces.extend([panel, k.Soup(panel.pos[:, ::-1], panel.col[:, ::-1])])
    handle = join(handle_faces)
    clasp = k.facets(
        k.quad((-98, 145, -64), (-98, 169, -64), (-98, 169, -42), (-98, 145, -42)),
        brass,
        centre=(0, 150, -50),
    )
    fist = k.tube([(-32, 261, -42), (-63, 225, -61)], [18, 16], green, sides=4)
    forearm = k.tube([(28, 213, 100), (28, 261, 134)], [17, 15], green, sides=4)
    watch = k.tube([(28, 220, 109), (28, 240, 127)], [25, 25], brass, sides=4)
    face = k.facets(
        k.quad((54, 216, 103), (54, 247, 103), (54, 247, 134), (54, 216, 134)),
        paper,
        centre=(0, 230, 110),
    )
    hand = k.facets(
        [[(57, 225, 113), (57, 241, 122), (57, 224, 122)]], ink, centre=(0, 230, 110)
    )
    # Silhouette first: at the desert camera distance the retail hand is a pixel.
    grip = (72, -224, 61)
    luggage = (
        join([case, handle, clasp])
        .moved(grip)
        .scaled(1.7, 1.5, 1.8)
        .moved((-72, 224, -61))
    )
    dial = (
        join([watch, face, hand])
        .moved((-28, -231, -118))
        .scaled(1.65)
        .moved((28, 231, 118))
    )
    return {9: join([luggage, fist]), 5: join([forearm, dial])}


def moving_box():
    c = (184, 135, 82)
    tape = (222, 180, 113)
    parts = [
        k.box((-130, -69, -90), (130, 93, 90), c),
        k.box((-18, 92, -91), (18, 96, 91), tape),
    ]
    for side in (-1, 1):
        parts.append(k.box((side * 78 - 27, -95, -11), (side * 78 + 27, -66, 98), ink))
        parts.append(
            k.box((side * 132 - 10, -24, -28), (side * 132 + 10, 12, 25), paper)
        )
        face = [
            (-28, -24, side * 103),
            (28, -24, side * 103),
            (28, 17, side * 103),
            (-28, 17, side * 103),
        ]
        tip = [(-63, 14, side * 103), (63, 14, side * 103), (0, 58, side * 103)]
        parts.append(k.facets(k.quad(*face) + [tip], ink, centre=(0, 0, 0)))
    return join(parts).scaled(2.15).moved((0, 612, 1134))


if __name__ == "__main__":
    disc = Disc.open(config.base_bin(1))
    try:
        for eid in (96, 97, 98, 233, 317, 337, 364, 319):
            if eid in (96, 97, 98):
                parts = takeout(eid)
            elif eid in (233, 317):
                parts = {11 if eid == 233 else 13: rye()}
            elif eid == 319:
                parts = {5: moving_box()}
            else:
                parts = commute()
            write_parts(bm.load(disc, f"ENEMY{eid:03d}"), parts)
    finally:
        disc.close()

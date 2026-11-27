"""The Reality Tour's thirteen stops: Knights of the Round, a different thing in every knight's file (T264).

    uv run python mod/graphics/source/models/reality_tour.py            # mod/summons/reality-tour/KNIGHT2..14.glb
    uv run python mod/graphics/source/models/reality_tour.py --out DIR --only 3 6 --sheet
    uv run python mod/graphics/source/models/reality_tour.py --cards    # and the review cards

Mikola, 2026-11-11, after the bus at all thirteen stops (T250): "reality tour needs more work,
each stop should be some random bullshit encounter from kramers stories. bus can be maybe the
first stop but need the other weirdos and odd encounters".

So the bus (reality_bus.py) is stop 1, where the tour begins, and each of the other twelve
knights is something else out of Kramer's stories: a prop, an animal or a person, with one
action as its knight's blow lands on the enemy (which is the stop). The list, what of it was
checked against the stills and references on the NAS and what is from memory, and which of the
old storyboard's guests stay: docs/CAMEO_PITCHES.md "The thirteen stops". A stop with no
builder here yet is still the bus.

Each stop uses the original knight's scale and camera. A standing performer stays at the
hit position while the limbs play their gesture. Traveling props follow the knight's box.
The skeleton carries the body and hinged parts (reality_bus.hang). RoboCop also carries transient shot effects. The game draws
vertex colours, including lettering painted into the surfaces of props.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
import reality_bus as rb  # noqa: E402
from cameo_kit import DOWN, UP, Part, Soup, turn  # noqa: E402
from reality_bus import accent, battle_paint  # noqa: E402

tube = partial(kit.tube, follow_path=True, lit=None)
ROOT = kit.ROOT
OUT = rb.OUT
CARDS = rb.CARDS
FILES = rb.FILES


@dataclass
class Stop:
    """One stop: `make()` gives its body (from its own middle) and its hinged parts {name: (polygons from the hinge,
    the hinge from the body's middle)}; `act(out, after)` the parts' turns (and "body": a turn of the whole thing;
    "shift": how far it moves, in its own largest sides, in its own frame) for `out` going 0 to 1 as the blow lands
    and `after` going 0 to 1 over the second that follows; `rest`: how it is turned to begin with (pitch, yaw, roll); `fill`: its
    largest side against its knight's; `enter`: how it arrives ("roll" along its own length, "drop" from above,
    "stand": it is just there); `when`: where in the clip its action comes, if not at the knight's blow; `stays`:
    it does not undo its action afterwards; `offset`:
    where it stands from the middle of its knight's box, for a camera that is not looking there."""
    name: str
    what: str
    make: object
    act: object
    rest: tuple = (0.0, 0.0, 0.0)
    fill: float = 1.0
    enter: str = "roll"
    when: float | None = None
    stays: bool = True
    offset: tuple = (0.0, 0.0, 0.0)                  # where it stands from the middle of its knight's box, in its own largest sides
    timed: bool = False  # act takes the authored clip frame for a multi-beat performance
    planted: bool = False  # hold the hit position through the clip instead of following the knight's sliding bounds
    focus: tuple = (0.0, 0.0, 0.0)  # camera aim point relative to the middle, in body widths
    camera_pivot_x: float = 0.0  # in body widths, on the common X axis of the club and ball hinges


# -- the stops' polygons (each in its own units; they are scaled to their knights) ---------------

def clapton_gundam():
    """A guitar-playing mobile suit. The orange flight suit is inside the rear of its pelvis."""
    ivory, blue, red = (224, 226, 218), (46, 88, 159), (185, 51, 40)
    joint, steel, gold = (45, 53, 69), (133, 152, 170), (239, 181, 57)
    skin, beard = (210, 160, 124), (99, 81, 69)
    box = partial(kit.box, lit=None)
    rod = partial(tube, lit=None)

    def armour(x, z, rings, colour, bevel=True):
        # Four chamfered corners on each ring catch the light when the suit turns.
        outline = [(-.72, -1), (.72, -1), (1, -.66), (1, .66),
                   (.72, 1), (-.72, 1), (-1, .66), (-1, -.66)]
        if not bevel:
            outline = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        faces = []
        bands = [[(x + u * w, y, z + v * d) for u, v in outline] for y, w, d in rings]
        for low, high in zip(bands, bands[1:]):
            faces.extend(t for i in range(len(outline)) for t in kit.quad(low[i - 1], low[i], high[i], high[i - 1]))
        for ring in (bands[0], bands[-1]):
            faces.extend((ring[0], ring[i], ring[i + 1]) for i in range(1, len(outline) - 1))
        return kit.facets(faces, colour, (x, (rings[0][0] + rings[-1][0]) / 2, z))

    hips = np.array([0, 1.14, -.25])
    hinge = np.array([0, .96, -.51])
    body = [armour(0, .04, [(1.04, .43, .26), (1.12, .55, .28), (1.48, .54, .30)], red, bevel=False),
            armour(0, 0, [(1.44, .39, .27), (1.61, .55, .32), (1.88, .69, .36), (2.08, .53, .27)], blue),
            armour(0, 0, [(2.04, .23, .20), (2.19, .21, .19)], joint, bevel=False)]
    legs = []
    for side in (-1, 1):
        x = side * .36
        legs += [armour(x, 0, [(.65, .15, .15), (.72, .20, .19), (1.03, .19, .17), (1.10, .15, .13)], ivory),
                 armour(x, .02, [(.48, .16, .16), (.63, .19, .22), (.72, .15, .14)], joint, bevel=False),
                 armour(x, .15, [(.51, .12, .10), (.63, .158, .13), (.68, .11, .08)], blue, bevel=False),
                 armour(x, -.02, [(.14, .19, .18), (.27, .235, .22), (.54, .15, .15)], ivory),
                 armour(x, .106, [(.025, .22, .32), (.12, .235, .34), (.22, .17, .21)], red)]
        body += [armour(side * .70, 0, [(1.77, .21, .23), (1.89, .285, .295), (2.09, .26, .25),
                                      (2.16, .14, .17)], ivory),
                 box((side * .38 - .12, 1.815, .32), (side * .38 + .12, 1.968, .37), gold),
                 box((side * .38 - .102, 1.868, .37), (side * .38 + .102, 1.905, .39), joint)]
        shoulder = (side * .71, 1.80, .02)
        elbow = (side * .77, 1.45 + side * .11, .18)
        fist = (side * .40, 1.56 + side * .22, .48)
        body += [rod([shoulder, elbow], [.156, .144], joint, sides=6),
                 rod([elbow, fist], [.186, .138], ivory, sides=6),
                 armour(fist[0], fist[2], [(fist[1] - .083, .112, .11), (fist[1] + .085, .105, .11)], steel, bevel=False)]

    # Stage glasses, greying beard and a centre part framed by the helmet's gold V-fin.
    body += [armour(0, .045, [(2.10, .15, .14), (2.17, .218, .178), (2.40, .235, .19), (2.49, .17, .14)], skin),
             armour(0, -.067, [(2.32, .233, .173), (2.45, .25, .214), (2.53, .166, .142)], beard),
             armour(0, .146, [(2.095, .10, .076), (2.15, .165, .102), (2.21, .185, .091)], beard),
             box((-.135, 2.192, .219), (.135, 2.216, .245), (105, 68, 55)),
             box((-.036, 2.32, .22), (.036, 2.339, .25), gold)]
    for side in (-1, 1):
        x = side * .111
        body += [rod([(x, 2.315, .202), (x, 2.315, .248)], [.097, .088], gold, sides=8),
                 rod([(x, 2.315, .248), (x, 2.315, .258)], [.077, .078], (44, 50, 57), sides=8),
                 rod([(side * .12, 2.44, -.09), (side * .27, 2.54, -.07), (side * .51, 2.78, -.06)],
                     [.064, .053, .012], gold, sides=4)]
    # Black Strat, cream pickguard and maple neck, slung across the armour.
    def guitar_face(outline, z, colour, back=False):
        return kit.facets([((0, 0, z), (x, y, z), (*outline[i - 1], z)) for i, (x, y) in enumerate(outline)],
                          colour, (0, 0, z + .2 if back else z - .2))

    rim = [(-.09, .194), (-.19, .275), (-.235, .209), (-.192, .064), (-.251, -.075), (-.243, -.226),
           (-.14, -.31), (.087, -.321), (.207, -.247), (.23, -.106), (.16, .035), (.175, .145), (.132, .195), (.069, .13)]
    walls = [kit.facets(kit.quad((*rim[i - 1], 0), (*v, 0), (*v, .09), (*rim[i - 1], .09)), joint,
                        (0, 0, .045)) for i, v in enumerate(rim)]
    pickguard = [(-.11, .12), (-.13, .042), (-.145, -.14), (.051, -.206), (.14, -.138), (.075, -.03), (.07, .12)]
    guitar = Soup.join([*walls, guitar_face(rim, 0, joint, back=True),
                        guitar_face(rim, .09, (39, 39, 42)), guitar_face(pickguard, .104, ivory),
                        box((-.046, .104, .017), (.046, .90, .102), (181, 131, 75)),
                        box((-.053, .893, .019), (.101, 1.05, .097), (226, 178, 102)),
                        box((-.083, -.10, .103), (.082, -.055, .13), steel)])
    body.append(guitar.turned(kit.rz(-57)).moved((-.31, 1.42, .484)))

    # The cavity is open to the rear. Its side walls carry the two flared exhaust bells.
    body += [box((-.44, .94, -.34), (.44, 1.529, -.264), joint),
             box((-.49, .89, -.50), (.49, .966, -.267), steel),
             box((-.49, 1.54, -.49), (.49, 1.605, -.267), steel)]
    for side in (-1, 1):
        x = side * .466
        body.append(box((x - .042, .966, -.493), (x + .042, 1.54, -.27), ivory))
        body.append(rod([(side * .56, 1.27, -.16), (side * .59, 1.18, -.34), (side * .60, 1.09, -.51)],
                        [.096, .12, .145], joint, sides=8))
    # A helmet, tinted visor, two mitts on controls and orange knees fill the doorway.
    orange = (232, 99, 31)
    body += [armour(0, -.375, [(1.01, .12, .081), (1.09, .155, .092), (1.295, .167, .083)], orange),
             armour(0, -.40, [(1.287, .11, .082), (1.35, .15, .105), (1.46, .15, .102), (1.51, .092, .074)], ivory),
             box((-.123, 1.355, -.512), (.123, 1.411, -.500), (32, 56, 77)),
             box((-.097, 1.322, -.506), (.097, 1.354, -.493), (225, 166, 113))]
    for side in (-1, 1):
        x = side * .174
        # The controls drive the legs. They tip first, with the mitts attached.
        # Once the hatch shuts the larger hip rotation stows both inside the suit.
        legs += [rod([(side * .131, 1.247, -.346), (x * 1.39, 1.174, -.433), (x * 1.51, 1.304, -.477)],
                     [.049, .062, .047], orange, sides=5),
                 rod([(x * 1.28, 1.053, -.395), (x * 1.51, 1.307, -.486)], [.033, .054], gold, sides=5)]
        body.append(box((side * .086 - .057, .996, -.476), (side * .086 + .057, 1.08, -.374), orange))
    door = [armour(0, -.54, [(.952, .414, .027), (1.01, .463, .044), (1.46, .463, .044), (1.545, .393, .025)], ivory),
            box((-.25, 1.155, -.60), (.25, 1.225, -.58), red)]
    return Soup.join(body), {
        "hatch": (Soup.join(door).moved(-hinge), hinge),
        "legs": (Soup.join(legs).moved(-hips), hips)}


def cockpit_drop(frame):
    turn_around = kit.ease((frame - 8) / 8)
    open_hatch = kit.ease((frame - 15) / 5) - kit.ease((frame - 33) / 4)
    pull = kit.ease((frame - 23) / 5)
    back_up = kit.ease((frame - 32) / 8)
    sit = kit.ease((frame - 37) / 6)
    rebound = kit.ease((frame - 43) / 3) - kit.ease((frame - 46) / 5)
    brace = accent(frame, 30, 36, 43)
    wind = accent(frame, 2, 8, 16)
    latch = accent(frame, 18, 21, 25)
    return {"body": turn(7 * brace - 12 * sit + 6 * rebound, 82 - 12 * wind + 172 * turn_around - 85 * back_up,
                         -7 * turn_around + 5 * sit + 2 * rebound),
            "hatch": turn(-98 * open_hatch - 9 * latch), "legs": turn(-20 * pull + 11 * brace - 69 * sit + 12 * rebound),
            "shift": (0, -.12 * sit + .026 * rebound, -.20 + .38 * sit)}


PLATE, PLATE_INK, PLATE_RIM, PLATE_BACK = (222, 220, 208), (28, 40, 110), (40, 44, 60), (120, 122, 128)
LETTERS = {"A": ("01110", "10001", "11111", "10001", "10001"), "S": ("01111", "10000", "01110", "00001", "11110"),
           "M": ("10001", "11011", "10101", "10001", "10001"), "N": ("10001", "11001", "10101", "10011", "10001")}
PLATE_WORD = "ASSMAN"                                # the plate the motor-vehicle office gave Kramer by mistake
PLATE_LETTERED = True                                # the one switch: False leaves the plate blank (a word from the show on a prop is Mikola's call)


def panel_edges(outline, depth, colour):
    """Wall between front and back faces, following the panel outline counterclockwise."""
    edges = []
    for i, (x, y) in enumerate(outline):
        u, v = outline[(i + 1) % len(outline)]
        wall = kit.quad((x, y, depth), (u, v, depth), (u, v, -depth), (x, y, -depth))
        inside = ((x + u) / 2 - (v - y), (y + v) / 2 + (u - x), 0)
        edges.append(kit.facets(wall, colour, inside, lit=(.3, .2)))
    return Soup.join(edges)


def plate():
    """A vanity licence plate standing on its long edge, facing +Z: the word in cells of its face, a rim, four bolt
    heads, a plain back."""
    cols = 6 * len(PLATE_WORD) - 1
    c = .10
    w, h = cols * c / 2, 2.5 * c
    us = [-w - 3 * c, -w - c] + [-w + i * c for i in range(cols + 1)] + [w + c, w + 3 * c]
    vs = [-h - 2.4 * c, -h - c] + [-h + j * c for j in range(6)] + [h + c, h + 2.4 * c]

    def cell(i, j):
        if i in (0, len(us) - 2) or j in (0, len(vs) - 2):
            return PLATE_RIM
        if i in (1, len(us)-3) and j in (1, len(vs)-3):
            return (113, 123, 128)
        a, b = i - 2, j - 2
        if 0 <= a < cols and 0 <= b < 5:
            k, col = divmod(a, 6)
            if PLATE_LETTERED and col < 5 and LETTERS[PLATE_WORD[k]][4 - b][col] == "1":
                return PLATE_INK
        return PLATE
    def pressed(u, v):
        outer = u in (us[0], us[-1]) or v in (vs[0], vs[-1])
        bead = u in (us[1], us[-2]) or v in (vs[1], vs[-2])
        return u, v, .03 if outer else .075 if bead else .042

    front = kit.tiles(us, vs, pressed, cell, (0, 0, -1), lit=None)
    back = kit.tiles([us[0], us[-1]], [vs[0], vs[-1]], lambda u, v: (u, v, -.03), lambda i, j: PLATE_BACK, (0, 0, 1))
    outline = [(us[0], vs[0]), (us[-1], vs[0]), (us[-1], vs[-1]), (us[0], vs[-1])]
    return battle_paint(Soup.join([front, back, panel_edges(outline, .03, PLATE_RIM)]), .085, .72), {}


BEAR_NECK = np.array([0, 1.61, -.03])
BEAR_ELBOW = np.array([-.41, 1.26, .36])
BEAR_MOUTH = np.array([-.007, .013, .200])
# The forearm swings diagonally inward so the camera sees his face beside the cup.
BEAR_PLANE = kit.ry(-37)
BEAR_TILT = 79


def bear_arm(angle):
    return BEAR_PLANE @ kit.rx(-angle) @ BEAR_PLANE.T


def specimen_cup():
    """An open graduated specimen pot. The label replaces a strip of the front face."""
    plastic, edge = (176, 214, 216), (226, 245, 237)
    amber, gold = (236, 158, 25), (255, 209, 62)
    paper, ink = (248, 245, 221), (39, 36, 40)
    # A broad flat front keeps the lab label legible even as the camera rolls.
    outline = [(-.199, .154), (.199, .154), (.249, .089), (.249, -.070),
               (.173, -.158), (-.173, -.158), (-.249, -.070), (-.249, .089)]
    def ring(y, scale):
        return [(x * scale, y, z * scale) for x, z in outline]

    bands = [(.00, .86), (.035, .99), (.112, 1), (.255, 1), (.302, 1), (.367, 1), (.383, 1.04)]
    walls = []
    for i, ((y, size), (top, width)) in enumerate(zip(bands, bands[1:])):
        low, high = ring(y, size), ring(top, width)
        for k in range(8):
            if k == 0 and i == 2:
                continue
            col = [plastic, amber, amber, gold, plastic, edge][i]
            walls.append(kit.facets(kit.quad(low[k], low[(k+1)%8], high[(k+1)%8], high[k]),
                                    col, (0, .18, 0)))
    upper, inner, liquid = ring(.383, 1.04), ring(.383, .94), ring(.302, .94)
    for i in range(8):
        j = (i+1) % 8
        walls.extend([kit.facets(kit.quad(upper[i], upper[j], inner[j], inner[i]), edge, (0, .2, 0)),
                      kit.facets(kit.quad(inner[i], inner[j], liquid[j], liquid[i]), plastic,
                                 (2 * upper[i][0], .34, 2 * upper[i][2])),
                      kit.facets([((0, .302, 0), liquid[i], liquid[j])], gold, (0, .1, 0))])
    base = ring(0, .86)
    walls.append(kit.facets([(base[0], base[i], base[i+1]) for i in range(1, 7)], plastic, (0, .2, 0)))
    rows = [(.018, "0"), *[(.021, "0" + row + "0") for row in print_rows("URINE")], (.020, "0")]
    walls.append(printed_face(-.199, .199, .255, .154, rows, {"0": paper, "1": ink}))
    # Graduations on the side are still visible when the rim touches his lips.
    for y, width in ((.13, .070), (.19, .046), (.25, .070)):
        walls.append(kit.facets(kit.quad((.251,y,-.032), (.251,y,width), (.251,y+.012,width), (.251,y+.012,-.032)),
                                ink, (0, y, 0)))
    return Soup.join(walls)


def bear_grylls():
    """A trail presenter in a charcoal expedition shirt, muddy cargo pants and an orange-trimmed pack."""
    rod = partial(tube, lit=None)
    box = partial(kit.box, lit=None)
    skin = (213, 161, 126)
    shirt, panels, seam = (66, 86, 97), (48, 68, 76), (38, 43, 44)
    khaki, mud, boot = (142, 131, 95), (102, 92, 67), (68, 58, 48)
    orange = (232, 119, 46)
    chest = rod([(0,.77,-.03),(0,1.03,-.04),(0,1.38,-.03),(0,1.53,-.04),(0,1.60,-.04)],
                [(.246,.174),(.249,.168),(.366,.193),(.322,.173),(.157,.125)], shirt, sides=8)
    body = [chest, rod([(0,.74,-.035),(0,.86,-.035)], [(.252,.181),(.255,.181)], seam, sides=8),
            box((-.05,.771,.138),(.05,.831,.172),(146,143,126)),
            rod([(0,1.23,.151),(0,1.40,.173),(0,1.575,.103)], [.018,.023,.017], seam, sides=4),
            box((-.017,1.398,.181),(.013,1.458,.202),orange),
            rod([(0,1.04,-.24),(0,1.14,-.29),(0,1.51,-.27),(0,1.62,-.22)],
                [(.239,.098),(.286,.158),(.257,.141),(.177,.077)], panels, sides=6),
            rod([(0,1.52,-.03),(0,1.62,-.028)], [.115,.12], skin, sides=8)]
    for side in (-1, 1):
        x = side * .16
        knee = (x * 1.22, .44, .045 + side * .055)
        ankle = (x * 1.48, .135, -.036 + side * .065)
        body.extend([rod([(x,.83,-.045), (x*1.08,.67,-.029), knee, ankle],
                         [.152,.148,.123,.094],[khaki,khaki,mud,khaki],sides=6),
                     box((x*1.50-.052,.55,-.083),(x*1.50+.052,.70,.055),mud),
                     rod([ankle,(ankle[0],.081,ankle[2]+.051),(ankle[0],.072,ankle[2]+.195)],
                         [.115,.132,.080],boot,sides=6),
                     rod([(side*.14,1.52,-.28),(side*.215,1.571,-.09),(side*.242,1.47,.112),
                          (side*.205,1.21,.133)], [.041,.050,.048,.041],seam,sides=4, caps=False),
                     box((side*.205-.027,1.28,.160),(side*.205+.026,1.37,.178),orange)])
    # One hand rests on a pack strap while the other elbow supports the specimen.
    right = np.array([.39,1.035,.06])
    for side, elbow in [(-1, BEAR_ELBOW),(1,right)]:
        shoulder = np.array([side*.30,1.46,-.028])
        cuff = .55*shoulder + .45*elbow
        body.extend([rod([shoulder,cuff,cuff + .14*(elbow-shoulder)], [.15,.139,.132],
                         [shirt,shirt,panels],sides=6),
                     rod([cuff+.1*(elbow-shoulder),elbow], [.109,.096],skin,sides=6)])
    body.extend([rod([right,(.346,1.18,.19),(.226,1.33,.163)], [.10,.096,.068],skin,sides=6),
                 rod([(.235,1.31,.178),(.21,1.39,.171)], [.079,.072],skin,sides=6)])

    head = face((67, 49, 37), skin, jaw=.15, brows=(8,17,52,12),
                brow_colour=(62,44,34), mouth="open", iris=(78,84,70)).scaled(.0021)
    # Broken stubble darkens just the skin under the lower lip and along the jaw.
    rgb, y = head.col, head.pos[:,:,1]
    beard = (y < .048) & (rgb[:,:,0] > 1.18*rgb[:,:,2]) & (rgb[:,:,0] > 110)
    head.col[beard] *= [.76,.78,.80]

    mouth = BEAR_NECK + kit.rx(-13) @ BEAR_MOUTH
    lip = BEAR_ELBOW + bear_arm(BEAR_TILT).T @ (mouth - BEAR_ELBOW)
    base = lip - np.array([0,.383,-.158*1.04])
    grip = base + [-.195,.13,-.03]
    forearm = [rod([BEAR_ELBOW, BEAR_ELBOW*.55 + grip*.45, grip], [.096,.108,.067],skin,sides=6),
               rod([grip+[-.04,-.037,0],grip+[.005,.062,0]], [.081,.091],skin,sides=6),
               rod([grip+[-.040,-.014,.006],grip+[-.070,-.032,-.049]], [.082,.084],seam,sides=5),
               specimen_cup().moved(base)]
    for i in range(3):
        start = grip + [-.011 + .009*i,-.051 + i*.051,.022 - .006*i]
        forearm.append(rod([start,start+[.017,0,.070],start+[.076,.007,.103]],
                           [.028,.031,.024],skin,sides=5))
    return Soup.join(body), {
        "drink": (Soup.join(forearm).moved(-BEAR_ELBOW), BEAR_ELBOW),
        "head": (head, BEAR_NECK)}


def drink_sample(frame):
    # Match the knight's camera roll during the cut from the wide to the close-up.
    frames = [22, 25, 27, 28, 30, 33, 37, 39, 42, 45, 49, 53, 58]
    pitch = np.interp(frame, frames, [-2, -3, 19, -52, -75, -83, -84, -84, -77, -66, -43, -22, -6])
    yaw = np.interp(frame, frames, [116, 120, 115, 8, -3, -25, -27, 8, 56, 68, 80, 87, 88])
    roll = np.interp(frame, frames, [58, 51, 10, -5, 8, 29, 31, 25, 7, 10, 5, 3, 0])
    lift = kit.ease((frame - 34) / 7)
    lower = kit.ease((frame - 48) / 8)
    nod = kit.ease((frame - 52) / 4) - kit.ease((frame - 56) / 5)
    body = turn(pitch, yaw, roll) @ kit.ry(78 - 47 * lift)
    # The knight rises sharply midway through the close-up. Keep his lips under the top edge.
    drop = np.interp(frame, [35, 37, 39, 40, 42, 43, 45, 47], [0, 0, .13, .32, .34, .25, .11, 0])
    ready = accent(frame, 29, 34, 39)
    wrist = accent(frame, 54, 57, 62)
    return {"body": body, "shift": body @ [0, -drop, 0],
            "drink": bear_arm(BEAR_TILT * (lift - lower) - 9 * ready - 5 * wrist),
            "head": kit.rx(6 - 19 * lift + 13 * lower + 12 * nod + 4 * ready)}


SHELL, SHELL_DARK, SHELL_LIGHT = (176, 40, 28), (120, 24, 18), (214, 96, 60)


def lobster():
    """A lobster, head forward (+Z): a carapace, a tail of four plates and a fan, eight legs, two feelers, eyes on
    stalks; its two claws are its hinged parts, each from its shoulder."""
    carapace = tube([(0, 0, -.25), (0, .04, .15), (0, .02, .55), (0, -.02, .82)], [(.30, .20), (.34, .24), (.28, .20), (.12, .08)],
                        [SHELL_DARK, SHELL, SHELL, SHELL_LIGHT], sides=7, lit=None)
    tail = []
    for i in range(4):
        z0, w = -.25 - .22 * i, .27 - .035 * i
        tail.append(tube([(0, -.02 * i, z0), (0, -.03 * (i + 1), z0 - .24)], [(w, .15), (w - .03, .13)], SHELL if i % 2 else SHELL_DARK, sides=6,
                             lit=None))
    # A single scalloped fan with a raised spine and a continuous thin edge.
    outline = [(-.075, -1.06), (-.27, -1.28), (-.32, -1.42), (-.20, -1.45),
               (-.15, -1.40), (-.10, -1.51), (0, -1.55), (.10, -1.51),
               (.15, -1.40), (.20, -1.45), (.32, -1.42), (.27, -1.28), (.075, -1.06)]
    centre = (0, -.145, -1.23)
    fan = []
    for i, (x, z) in enumerate(outline):
        u, v = outline[i-1]
        top, last = (x, -.133, z), (u, -.133, v)
        bottom, prev = (x, -.166, z), (u, -.166, v)
        fan.extend([kit.facets([((0, -.082, -1.18), last, top)], SHELL_LIGHT if i in (4, 6, 8, 10) else SHELL, centre),
                    kit.facets([((0, -.18, -1.18), prev, bottom)], SHELL_DARK, centre),
                    kit.facets(kit.quad(top, last, prev, bottom), SHELL_DARK, centre)])
    legs = []
    for s in (1, -1):
        for i in range(4):
            z = .40 - .16 * i
            legs.append(tube([(s * .24, -.06, z), (s * .52, .02, z + .03), (s * .66, -.30, z + .05)], [.035, .03, .02], SHELL_DARK, sides=4))
        legs.append(tube([(s * .08, .06, .80), (s * .30, .34, 1.30), (s * .52, .40, 1.86)], [.02, .015, .008], SHELL_LIGHT, sides=4))
        eye_x = s * .20
        legs.append(tube([(s * .09, .08, .74), (eye_x, .25, .86)], [.043, .035], SHELL_DARK, sides=5))
        legs.append(tube([(eye_x, .22, .86), (eye_x, .30, .86)], [.073, .068], (237, 199, 119), sides=7))
        legs.append(kit.box((eye_x-.045, .235, .885), (eye_x+.045, .305, .94), (27, 19, 18), lit=None))

    def claw(s: int) -> Soup:
        arm = tube([(0, 0, 0), (s * .20, .02, .26), (s * .22, .04, .52)], [.07, .08, .09], [SHELL_DARK, SHELL, SHELL], sides=5, lit=None)
        palm = tube([(s * .22, .04, .50), (s * .24, .06, .78), (s * .16, .06, 1.20)], [(.17, .12), (.26, .17), (.045, .042)],
                        [SHELL, SHELL, SHELL_LIGHT], sides=6, lit=None)
        thumb = tube([(s * .06, .04, .72), (s * -.10, .05, .96), (s * .08, .05, 1.16)], [.096, .085, .034], [SHELL, SHELL_DARK, SHELL_LIGHT], sides=5,
                         lit=None)
        silver = (176, 192, 204)
        handle_end = 1.36 if s == 1 else 1.39
        handle = kit.box((s * .12 - .048, .055, .80), (s * .12 + .048, .15, handle_end), (91, 61, 42), lit=None)
        if s == 1:
            tool = [kit.box((-.12, .055, 1.36), (.36, .15, 1.49), silver, lit=None)]
            for x in (-.085, .12, .325):
                tool.append(kit.box((x - .032, .065, 1.49), (x + .032, .14, 1.88), silver, lit=None))
        else:
            # The fork lies flat. The rounded knife stands on its cutting edge.
            tool = [tube([(-.12, y, z) for y, z in ((.12, 1.32), (.16, 1.42), (.17, 1.81), (.15, 1.91), (.13, 1.94))],
                         [(.035, .056), (.048, .13), (.05, .14), (.043, .10), (.034, .053)], silver, sides=6)]
        return Soup.join([arm, palm, thumb, handle, *tool])
    # Both utensils meet the butter at their actual reach from the shoulder hinges.
    platter = tube([(0, y, 2.40) for y in (-.28, -.24, -.15)],
                   [(.65, .47), (.80, .59), (.86, .64)], [(76, 96, 110), (142, 170, 184), (174, 187, 189)], sides=14)
    butter = tube([(0, y, 2.43) for y in (-.15, -.10, .12, .16)],
                  [(.48, .29), (.56, .34), (.56, .34), (.47, .28)],
                  [(213, 152, 33), (237, 173, 38), (250, 199, 54), (255, 217, 83)], sides=4, twist=math.pi/4)
    toque = tube([(0, y, .20) for y in (.20, .52, .60, .78, .88)],
                     [.18, .19, .34, .35, .24], [(151, 166, 163), (205, 206, 188), (232, 222, 190), (238, 235, 214), (210, 213, 202)], sides=10)
    body = Soup.join([platter, butter, toque, *legs, *fan, *tail, carapace])
    return body, {"claw_l": (claw(1), np.array([.22, 0, .66])), "claw_r": (claw(-1), np.array([-.22, 0, .66]))}


def carve_butter(frame):
    plant = kit.ease((frame - 17) / 7)
    wind = accent(frame, 22, 29, 34)
    slice = kit.ease((frame - 29) / 7)
    free = kit.ease((frame - 40) / 8)
    # KNIGHT8 circles the enemy halfway through the shot. Keep the hat, fork and butter
    # in three-quarter view through that turn, until the ice covers the table.
    keys = [30, 35, 40, 45, 48]
    pitch = np.interp(frame, keys, [39, 19, -2, 10, 16])
    yaw = np.interp(frame, keys, [-87, -26, 19, 53, 66])
    roll = np.interp(frame, keys, [43, 53, 25, -22, -37])
    return {"body": turn(pitch, yaw, roll),
            "claw_l": turn(-18 * (1 - plant) - 14 * accent(frame, 12, 17, 23), 35 - 42 * plant, 0),
            "claw_r": turn(-54 * (1 - slice) - 15 * wind - 9 * free, -70 + 77 * slice + 6 * free, 9 * wind)}


def golf_ball():
    # A small mesh must also fit the ninth strike's original projectile slot.
    ball = tube([(0, y, 0) for y in (-.98, -.68, -.10, .10, .68, .98)],
                [.18, .74, .995, .995, .74, .18], (234, 236, 224), sides=7)
    # A red alignment stripe identifies the same ball in all three camera setups.
    ball.col[28:42] = (172, 43, 42)
    return rb.paint_figure(ball.turned(kit.rz(18)), {}, {})[0]


def trousers(colour, stance=.20, stagger=.085):
    legs = []
    for side in (-1, 1):
        x = side * stance
        z = side * stagger
        legs.append(tube([(x, .12, z), (x, .23, z), (x, .53, z + .045), (side * .14, .88, 0),
                          (side * .13, 1.04, 0)], [.124, .132, .119, .15, .14], colour, sides=8))
        legs.append(tube([(x, .067, z - .085), (x, .092, z + .04), (x, .062, z + .20)],
                         [(.125, .055), (.142, .092), (.12, .052)], (39, 34, 38), sides=8))
    return Soup.join(legs)


def golfer():
    shirt, khaki = (29, 120, 92), (161, 142, 99)
    body = [trousers(khaki, .30), diner_shirt(0, shirt).scaled(.84, .67, .88).moved((0, .82, .03))]
    head = face((78, 48, 28), DINER_SKIN, jaw=.12).scaled(.00176).turned(kit.rx(12)).moved((0, 1.61, 0))
    cap = tube([(0, y, -.012) for y in (1.85, 1.93, 2.04, 2.09)],
               [(.216, .19), (.226, .205), (.18, .166), (.085, .09)], (239, 226, 198), sides=10)
    brim = tube([(0, 1.90, z) for z in (.10, .22, .36)], [(.22, .031), (.21, .029), (.14, .023)], shirt, sides=8)
    shoulder = np.array([0, 1.50, .02])
    hands = np.array([0, 1.02, .33])
    arms = []
    for side in (-1, 1):
        wrist = hands + [side * .041, side * .035, 0]
        arms.append(tube([(side * .27, 1.54, .013), (side * .27, 1.37, .097), (side * .20, 1.25, .18), wrist],
                         [.116, .109, .085, .067], [shirt, shirt, DINER_SKIN, DINER_SKIN], sides=7))
        arms.append(tube([wrist, wrist + [0, -.085, .04]], [.081, .079], CREAM, sides=7))
    clubhead = np.array([0, .15, .72])
    shaft = tube([hands, hands + [0, -.17, .073], clubhead], [.044, .032, .020], [(56, 40, 37), STEEL, STEEL], sides=7)
    driver = tube([clubhead + [-.05, 0, 0], clubhead + [.08, -.01, 0], clubhead + [.20, -.009, .014]],
                  [.072, .104, .078], (60, 85, 103), sides=8)
    # Feet, tee and ball keep the same ground plane through the swing.
    tee = tube([(.10, y, .85) for y in (.01, .105, .13)], [.022, .025, .061], (203, 58, 37), sides=7)
    ball = golf_ball().scaled(.103).moved((.10, .225, .85))
    body.extend([head, cap, brim, tee])
    hinge = np.array([0, -.82, 1.12])
    return Soup.join(body), {"club": (Soup.join([*arms, shaft, driver]).moved(-shoulder), shoulder),
                             "ball": (ball.moved(-hinge), hinge)}


def drive(frame):
    waggle = 7 * accent(frame, 26, 31, 36) - 4 * accent(frame, 32, 35, 39)
    back = kit.ease((frame - 39) / 12)
    # The club passes through the tee with speed. One continuous turn through
    # contact avoids the old one-frame stop between downswing and follow-through.
    travel = float(np.clip((frame - 52) / 12, 0, 1))
    swing = 1 - math.cos(math.pi * travel)
    settle = kit.ease((frame - 66) / 12)
    plane = 11 * back * (1 - kit.ease((frame - 52) / 6)) - 13 * kit.ease((frame - 58) / 7)
    angle = waggle + 110 * back - 110 * swing + 14 * settle
    return {"club": turn(angle, plane, .4 * plane),
            "ball": turn(126 * kit.ease((frame - 58) / 8))}


def seagal():
    """A seated action star in a black mandarin-collar jacket. Both sleeves follow the prop."""
    metal, canvas, stripe = (174, 190, 187), (27, 152, 146), (237, 219, 165)
    navy, silk, pants = (42, 47, 62), (61, 66, 81), (58, 62, 69)
    skin, lip, hair = (212, 157, 120), (155, 91, 72), (34, 28, 32)
    rod = partial(tube, lit=None)
    block = partial(kit.box, lit=None)
    body = []
    # Alternating wide webbing strips follow the seat and sloped back in one piece.
    for i in range(7):
        x = (i - 3) * .18
        back = block((x - .086, .02, -.037), (x + .086, 1.32, .037), stripe if i % 2 else canvas)
        body.append(back.turned(kit.rx(-16)).moved((0, .57, -.29)))
        body.append(block((x - .09, .54, -.26), (x + .09, .60, .51), stripe if i % 2 else canvas))
    for s in (-1, 1):
        x = s * .69
        for points in [[(x, .03, .61), (x, .61, -.29), (x, 1.86, -.65)],
                       [(x, .03, -.55), (x, .57, .51), (x, .92, .48), (x, .92, -.38)]]:
            # The chair frame is bent in the YZ plane. Keep the tube seam along X through both elbows.
            rails = []
            for i, p in enumerate(points):
                tangent = kit.unit(np.subtract(points[min(i+1, len(points)-1)], points[max(i-1, 0)]))
                across = np.cross(tangent, [1, 0, 0])
                rails.append([p + .046 * (np.cos(a) * np.array([1, 0, 0]) + np.sin(a) * across)
                              for a in np.arange(6) * math.tau / 6])
            for i, (low, high) in enumerate(zip(rails, rails[1:])):
                tris = [tri for k in range(6) for tri in kit.quad(low[k-1], low[k], high[k], high[k-1])]
                body.append(kit.facets(tris, metal, np.mean(points[i:i+2], axis=0)))
            for ring, inside in [(rails[0], points[1]), (rails[-1], points[-2])]:
                body.append(kit.facets([(ring[0], ring[k], ring[k+1]) for k in range(1, 5)], metal, inside))
        body.append(block((x - .065, .90, -.33), (x + .065, .97, .48), canvas))
        hip, knee, ankle = (s * .29, .73, .01), (s * .47, .64, .67), (s * .52, .15, .79)
        body.append(rod([hip, knee, ankle], [.245, .221, .141], pants, sides=7))
        body.append(rod([(s * .52, .13, .70), (s * .52, .135, .87), (s * .52, .09, 1.11)],
                        [(.14, .10), (.18, .13), (.15, .07)], (38, 31, 32), sides=7))

    def shell(rings, colour, sides=10):
        # Cross sections stay horizontal as the belly projects forward. Tilting
        # wide rings normal to the spine made the lower back fold through itself.
        heights, offsets, widths, depths = np.array(rings).T
        mesh = rod([(0, y, 0) for y in heights], list(zip(widths, depths)), colour, sides=sides)
        mesh.pos[:, :, 2] += np.interp(mesh.pos[:, :, 1], heights, offsets)
        return mesh
    body += [shell([(.63, .03, .41, .34), (.70, .09, .62, .43), (.92, .14, .70, .52),
                    (1.20, .12, .65, .46), (1.43, -.01, .61, .35), (1.53, -.055, .40, .28)],
                   [navy, navy, silk, navy, silk, navy]),
             shell([(1.44, -.045, .30, .25), (1.60, -.07, .247, .22)], (71, 76, 86)),
             rod([(0, 1.98, -.27), (.11, 1.86, -.41), (.20, 1.79, -.44), (.31, 1.69, -.47),
                  (.43, 1.49, -.44), (.46, 1.30, -.41)],
                 [.15, .14, .075, .134, .108, .032],
                 [hair, (55, 48, 52), (85, 85, 87), (54, 47, 50), (48, 43, 48), hair], sides=8),
             shell([(1.775, .285, .047, .046), (1.80, .303, .076, .083), (1.90, .238, .053, .060)], skin, sides=6),
             ]
    for side in (-1, 1):
        body.append(rod([(side*.326, 1.77, -.018), (side*.351, 1.82, -.04), (side*.344, 1.906, -.056)],
                        [(.030, .038), (.048, .065), (.037, .052)], skin, sides=6))
    # Silk frog closures across the black jacket.
    for y, z in [(1.03, .63), (1.17, .58), (1.31, .45)]:
        body.append(rod([(-.11, y+.01, z-.014), (0, y, z), (.12, y+.012, z-.014)],
                        [.012, .022, .015], (100, 92, 84), sides=4))
    # Paint the beard and swept-back hair into the skin mesh. Sharing the
    # hairline vertices keeps the close-up stable under FF7's depth sorting.
    degrees = [-180, -135, -95, -72, -59, -36, -14, -5, 5, 14, 36, 59, 72, 95, 135]
    angles = np.radians(degrees)
    rings = []
    for y, z, w, d in [(1.50, -.03, .15, .16), (1.59, 0, .27, .25), (1.665, .012, .32, .289),
                        (1.685, .014, .327, .293), (1.715, .012, .33, .296), (1.755, .005, .344, .30),
                        (1.81, 0, .35, .305), (1.823, 0, .353, .311), (1.934, -.005, .356, .314),
                        (1.95, -.008, .35, .309), (2.04, -.045, .335, .272), (2.14, -.07, .30, .25),
                        (2.23, -.09, .21, .18), (2.25, -.10, .05, .05)]:
        ring = []
        for deg, t in zip(degrees, angles):
            height = y
            if y in (1.59, 1.665, 1.685, 1.715, 1.755) and abs(deg) <= 59:
                # Let the moustache follow the lip and taper both corners of the beard.
                height += (.014 * abs(deg) / 59 if y <= 1.685 else -.009 * abs(deg) / 59)
            if y == 2.04:
                height -= .071 * (1 - math.cos(t)) / 2
                if abs(deg) < 14:
                    height -= .045
            if 1.81 <= y <= 1.95:
                # Aviators dip into the cheeks and narrow to temples at the ears.
                lower = {5: .075, 14: .030, 36: .000, 59: .023, 72: .082}.get(abs(deg), .103)
                height += lower * (1.95 - y) / .14
            ring.append((w * math.sin(t), height, z + d * math.cos(t)))
        rings.append(ring)
    for band, (low, high) in enumerate(zip(rings, rings[1:])):
        for i, deg in enumerate(degrees):
            j = (i + 1) % len(degrees)
            angle = abs((deg + (degrees[j] if j else 180)) / 2)
            beard = (band <= 1 and angle < 37) or (band in (2, 3) and 15 < angle < 37) or (band == 4 and angle < 25)
            colour = hair if band >= 10 or (band == 9 and angle > 83) or beard else lip if band == 2 and angle < 15 else skin
            if band in (6, 7, 8):
                if 5 < angle < 72:
                    colour = (31, 49, 63) if band == 7 else metal
                elif band == 8 and angle < 95:
                    colour = metal if angle < 5 else hair
            panel = kit.facets(kit.quad(low[i], low[j], high[j], high[i]), colour, (0, low[i][1], -.04))
            if band == 7 and 5 < angle < 72:
                # The two lenses reflect one cool sky. Keep the lower edge dark so
                # the white eye-flash has somewhere to go during the close-up.
                upper = np.isin(panel.pos[:, :, 1], [high[i][1], high[j][1]])
                panel.col += upper[:, :, None] * np.array([21, 32, 43])
            body.append(panel)
    body.append(kit.facets([(rings[-1][0], rings[-1][i], rings[-1][i + 1]) for i in range(1, len(angles) - 1)],
                           hair, (0, 2.0, -.1)))
    shoulder = np.array([0, 1.40, -.008])
    arms = []
    for s, elbow, hand in [(1, (.61, 1.03, .17), (.25, 1.18, .45)), (-1, (-.59, 1.06, .32), (.19, 1.18, .81))]:
        arms.append(rod([(s * .49, 1.39, -.005), elbow, hand], [.21, .17, .117], silk, sides=7))
        arms.append(rod([hand, np.array(hand) + [.025, .06, .09]], [.121, .113], skin, sides=7))
    # An exaggerated wood stock, a long blue-steel barrel and a separate scope read in silhouette.
    arms.extend([rod([(.25, 1.31, z) for z in (-.03, .12, .44, .89)],
                     [(.10, .145), (.085, .118), (.07, .078), (.073, .085)], (131, 78, 49), sides=6),
                 block((.176, 1.298, .34), (.32, 1.447, .95), (78, 89, 102)),
                 rod([(.25, 1.39, z) for z in (.85, 1.07, 1.68, 1.81)],
                     [.072, .049, .049, .075], (105, 119, 133), sides=7),
                 block((.216, 1.43, .59), (.286, 1.52, .74), (72, 78, 83)),
                 rod([(.25, 1.54, z) for z in (.36, .44, .72, .85)],
                     [.092, .057, .057, .103], (46, 53, 62), sides=7)])
    muzzle = np.array([.25, 1.39, 1.81])
    flare = rod([muzzle + [0, 0, z] for z in (0, .12, .25, .63)],
              [.035, .175, .095, .007], [(255, 245, 189), (255, 245, 127), (255, 177, 50), (255, 93, 22)], sides=5)
    # Half a turn stows the muzzle flash inside the jacket between poses.
    flash_pivot = (muzzle + np.array([.25, 1.08, -.07])) / 2
    return Soup.join(body), {
        "rifle": (Soup.join(arms).moved(-shoulder), shoulder),
        "flash": (flare.moved(-flash_pivot), flash_pivot)}


def last_shot(frame):
    approach = 1 - kit.ease((frame - 38) / 9)
    aim = kit.ease((frame - 55) / 19)
    kick = kit.ease((frame - 90) / 2) - kit.ease((frame - 92) / 7)
    breath = 3 * accent(frame, 70, 77, 83)
    recover = 6 * accent(frame, 94, 97, 101)
    # The hand and stock rise together from the lap, then kick back once.
    return {"body": kit.rx(-75 * approach) @ kit.ry(-9 - 56 * aim),
            "shift": (-.044 * (1 - approach) * (1 - aim) + .58 * aim, 0, 0),
            "rifle": turn(25 * (1 - aim) + breath - 23 * kick + recover, -4 * kick, 3 * kick),
            "flash": turn(0 if 89 <= frame <= 90 else 180)}


def sale_card(word, width, height, paper):
    """Letter both faces without layering coplanar text over the paper."""
    ink = (41, 35, 43)
    rows = [(.15 * height, "0"), *[(height * .14, "0" + row + "0") for row in print_rows(word)],
            (.15 * height, "0")]
    face = printed_face(-width / 2, width / 2, height / 2, .009, rows, {"0": paper, "1": ink})
    outline = [(-width / 2, -height / 2), (width / 2, -height / 2), (width / 2, height / 2), (-width / 2, height / 2)]
    return Soup.join([face, face.turned(kit.ry(180)), panel_edges(outline, .009, paper)])


def used_toyota():
    """A beige three-box sedan, roof down, with one live wheel and a dealer holding the tag."""
    paint, trim, glass = (224, 192, 143), (50, 52, 58), (85, 125, 153)
    chrome, tire = (180, 188, 190), (43, 43, 48)
    box = partial(kit.box, lit=None)
    rod = partial(tube, lit=None)
    car = []

    def section(rings, colours):
        bands = [[(x, low, -w), (x, low, w), (x, high, v), (x, high, -v)]
                 for x, low, high, w, v in rings]
        centre = np.mean(bands, axis=(0, 1))
        for k, (a, b) in enumerate(zip(bands, bands[1:])):
            for i in range(4):
                j = (i + 1) % 4
                car.append(kit.facets(kit.quad(a[i], a[j], b[j], b[i]), colours[k][i], centre))
        for band, colour in ((bands[0], colours[0][2]), (bands[-1], colours[-1][2])):
            car.append(kit.facets(kit.quad(*band), colour, centre))

    section([(-1.5, .29, .535, .418, .452), (-1.38, .22, .635, .51, .50),
             (.99, .22, .652, .51, .50), (1.48, .285, .589, .46, .474)],
            [(trim, paint, paint, paint)] * 3)
    # Windscreens slope into the roof. The roof pillars split the side glazing.
    section([(-.92, .643, .665, .465, .457), (-.55, .645, 1.004, .47, .377),
             (.425, .65, 1.016, .47, .381), (.839, .652, .67, .463, .456)],
            [(trim, glass, glass, glass), (trim, glass, paint, glass), (trim, glass, glass, glass)])
    for s in (-1, 1):
        for x0, x1, w in [(-.85, -.53, .055), (-.09, -.09, .064), (.79, .409, .05)]:
            lo, hi = .66, 1.007
            car.append(kit.facets(kit.quad((x0 - w, lo, s * .476), (x0 + w, lo, s * .476),
                                           (x1 + w, hi, s * .385), (x1 - w, hi, s * .385)), paint, (0, .8, 0)))
        car += [box((-1.34, .40, s * .51 - .014), (1.32, .446, s * .51 + .014), trim),
                box((-.47, .537, s * .505 - .019), (-.32, .568, s * .505 + .019), chrome),
                box((.16, .54, s * .508 - .019), (.32, .571, s * .508 + .019), chrome),
                box((.50, .675, s * .515 - .052), (.68, .752, s * .515 + .052), paint)]
        for x, lens in [(-1.507, (188, 47, 37)), (1.486, (246, 229, 175))]:
            car.append(box((x - .012, .417, s * .32 - .093), (x + .012, .526, s * .32 + .093), lens))
    car += [box((1.468, .402, -.22), (1.5, .526, .22), trim),
            box((-1.532, .296, -.437), (-1.436, .373, .437), trim),
            box((1.452, .294, -.445), (1.52, .371, .445), trim),
            box((-1.24, .176, -.29), (1.20, .245, .29), trim)]
    axle = np.array([-.96, .285, -.508])

    def wheel(s):
        # Black sidewall, hubcap, and a dark asymmetric vent to show the spin.
        hub = rod([(0, 0, s * z) for z in (-.083, .045, .08)], [.264, .271, .239], tire, sides=12)
        cap = rod([(0, 0, s * .083), (0, 0, s * .102)], [.157, .143], chrome, sides=10)
        vent = box((-.031, .048, s * .108 - .006), (.031, .127, s * .108 + .006), trim)
        return Soup.join([hub, cap, vent])
    flip = kit.rx(180)
    for x in (-.96, .975):
        for s in (-1, 1):
            if x == axle[0] and s == -1:
                continue
            car.append(wheel(s).moved((x, .285, s * .508)))
    shell = Soup.join(car).turned(flip)
    # The salesman leans around the hood. His cuff and hand lead the tag.
    waist = np.array([1.26, -.70, .48])
    shirt, tie, skin = (224, 231, 208), (139, 52, 49), (218, 162, 121)
    dealer = [rod([(0, 0, 0), (.015, .29, 0), (.04, .49, .018)],
                  [(.132, .098), (.196, .111), (.146, .097)], shirt, sides=8),
              face((80, 58, 42), skin, jaw=.14, mouth="smile", brows=(9, 17, 51, 11))
                  .scaled(.00136).turned(kit.ry(18)).moved((.043, .455, .012)),
              rod([(.052, .468, .119), (.035, .311, .121), (.026, .205, .113)], [.022, .036, .02], tie, sides=4),
              rod([(.114, .415, .011), (.27, .388, .125), (.40, .453, .302)], [.089, .065, .051],
                  [shirt, skin, skin], sides=7),
              rod([(-.173, .423, .015), (-.204, .232, .001), (-.162, .092, .09)], [.079, .06, .047], [shirt, skin, skin], sides=7)]
    placard = sale_card("AS IS", 1.23, .50, (255, 224, 108))
    dealer.append(placard.moved((.68, .203, .345)))
    return shell, {"wheel": (wheel(-1).turned(flip), flip @ axle),
                   "dealer": (Soup.join(dealer).scaled(1.14), waist)}


def toyota_drop(frame):
    fall = float(np.clip((frame - 39) / 9, 0, 1)) ** 2
    t = float(np.clip((frame - 48) / 7, 0, 1))
    u = float(np.clip((frame - 55) / 4, 0, 1))
    bounce = 4 * t * (1 - t) + .22 * 4 * u * (1 - u)
    show = kit.ease((frame - 49) / 7)
    coast = min(max(frame - 48, 0), 19)
    wheel = 13 * min(frame, 48) + 13 * (coast - coast**2 / 38)
    sign = accent(frame, 53, 57, 62)
    return {"body": turn(-14 + 17 * fall - 9 * bounce, 3, 22 - 53 * fall + 10 * bounce),
            "shift": (0, .59 * (1 - fall) + .094 * bounce, 0),
            "wheel": turn(0, 0, wheel),
            "dealer": turn(-121 * (1 - show) + 8 * sign, -12 * show, -9 * show - 6 * sign)}


# -- people: Cid's polygons from the base disc, stood up, repainted, with a head of their own -----

PS = 1.2                                             # Cid's polygons at a man's size
THIGH, SHIN, ANKLE, TORSO, NECK = 254.0, 273.0, 89.0, 320.0, 30.0
SHOULDER, HIP, UPPER, FORE, HAND = (172.0, 262.0, -12.0), (58.0, 0.0, 0.0), 128.0, 164.0, 60.0
HEAD_K = 512 * 1.10 * PS


def person(look: dict, pose: dict, loose: dict):
    """A figure standing on the ground: (its rigid body, its hinged parts). `look`: colours (coat, trousers, shoes,
    hands), `legs` and `width` (proportions), `head` (a Soup at the neck joint), `extra` {part: Soup added in that
    part's frame}; `pose`: {part: turn} of the pose it holds; `loose`: {name: (the part it starts at, its parts)}:
    limbs that are hinged parts, each from its first part's joint, in the pose given."""
    cid = kit.Source.party("CID")
    legs, wide = look.get("legs", 1.0), look.get("width", 1.0)
    th, sh, an = THIGH * legs, SHIN * legs, ANKLE
    human = kit.Human({
        "torso": Part(None, (0, th + sh + an, 0)), "head": Part("torso", (0, TORSO + NECK, 0)),
        "upper_l": Part("torso", (SHOULDER[0] * wide, SHOULDER[1], SHOULDER[2])), "fore_l": Part("upper_l", (0, -UPPER, 0)), "hand_l": Part("fore_l", (0, -FORE, 0)),
        "upper_r": Part("torso", (-SHOULDER[0] * wide, SHOULDER[1], SHOULDER[2])), "fore_r": Part("upper_r", (0, -UPPER, 0)), "hand_r": Part("fore_r", (0, -FORE, 0)),
        "thigh_l": Part("torso", (HIP[0] * wide, 0, 0)), "shin_l": Part("thigh_l", (0, -th, 0)), "foot_l": Part("shin_l", (0, -sh, 0)),
        "thigh_r": Part("torso", (-HIP[0] * wide, 0, 0)), "shin_r": Part("thigh_r", (0, -th, 0)), "foot_r": Part("shin_r", (0, -sh, 0)),
    })
    coat, trousers = look["coat"], look.get("trousers", look["coat"])
    hips = cid.part(1, UP).scaled(PS * 1.02 * wide, PS, PS * 1.05).paint(trousers, keep=.5)
    chest = cid.part(2, UP).scaled(PS * .95 * wide, PS, PS).paint(coat, keep=.35, hi=1.2).moved((0, 80 * PS, 0))
    soups = {"torso": Soup.join([chest, hips]), "head": look["head"]}
    ua, fa, hand = cid.limb(7, 8, 9, folds=kit.FWD)
    soups["upper_l"] = ua.scaled(PS * .98, UPPER / cid.length(7), PS * .98).paint(look.get("sleeve", coat), keep=.4, hi=1.2)
    soups["fore_l"] = fa.scaled(PS * .92, FORE / cid.length(8), PS * .92).paint(look.get("sleeve", coat), keep=.4, hi=1.2)
    soups["hand_l"] = hand.scaled(PS).paint(look["hands"], keep=.55)
    t, s2, _ = cid.limb(19, 20, 21, folds=kit.BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=kit.FWD, more=(23,))
    soups["thigh_l"] = t.scaled(PS * look.get("leg_width", 1.0), th / cid.length(19), PS * look.get("leg_width", 1.0)).paint(trousers, keep=.5)
    soups["shin_l"] = s2.scaled(PS * .94 * look.get("leg_width", 1.0), sh / cid.length(20), PS * .94 * look.get("leg_width", 1.0)).paint(trousers, keep=.5)
    soups["foot_l"] = foot.scaled(PS * .95, an / 82.0, PS * .9).paint(look.get("shoes", (26, 22, 22)), keep=.4)
    for n in ("upper", "fore", "hand", "thigh", "shin", "foot"):
        soups[n + "_r"] = soups[n + "_l"].mirrored()
    for n, extra in look.get("extra", {}).items():
        soups[n] = Soup.join([extra, soups[n]])
    fig = human.fk({k: turn(*v) for k, v in pose.items()})
    world = {n: soups[n].turned(fig[n][0]).moved(fig[n][1]) for n in soups}
    taken, parts = set(), {}
    for name, (first, members) in loose.items():
        hinge = fig[first][1]
        parts[name] = (Soup.join([world[m] for m in members]).moved(-hinge), hinge)
        taken |= set(members)
    return Soup.join([world[n] for n in soups if n not in taken]), parts


def face(hair, complexion, jaw=.10, brows=(8, 13, 53, 14), brow_colour=(30, 18, 12), mouth="flat", iris=(60, 44, 30),
         extras=(), pierrot=False) -> Soup:
    """Cid's face with the eyes, brows and lips cut into its native skin facets.
    Brow heights and mouth shapes are in the original 64-pixel face cells.
    Extras such as Davola's hat use the donor head's metres.
    """
    import jerry_ff7 as jf
    from elaine_nibel import cut_polys
    from npc_native_faces import conform_edges

    f = kit.Face(jaw=jaw, nose=(.005, .003), strap=tuple(int(v * .7) for v in hair))
    base = np.array(complexion, float)
    skin = f.skin.without_backing(f.patch())
    # Cid's source already has light baked into the cheeks. Retain the local
    # modelling, then light the face with the same skin swatch as the arms.
    strap = skin.col.mean((1, 2)) < 40
    value = np.clip((skin.col.mean(2) / f.base.mean() - 1) * .26 + 1, .78, 1.14)
    skin.col[~strap] = base * value[~strap, :, None]
    forehead = kit.from_fp(jf.forehead(base))

    # Cut each opaque mark into its parent colour on Cid's original UV triangles.
    # The engine can then draw the entire cheek without sorting stacked decals.
    paper, white, dark = (-1, -1, -1), (221, 214, 193), (33, 21, 19)
    def painted_cell(name, marks):
        tris, colours = [], []
        for xyz, uv in zip(*f.cells[name]):
            inv = np.linalg.inv(uv[1:] - uv[0])
            polys = [np.column_stack([uv, np.zeros(3), np.tile(paper, (3, 1))])]
            for parent, ink, outline in marks:
                points = np.column_stack([outline, np.zeros(len(outline))])
                edges = np.roll(points, -1, axis=0) - points
                planes = list(zip(points, np.column_stack([edges[:, 1], -edges[:, 0], np.zeros(len(edges))])))
                polys, _ = cut_polys(polys, planes, ink, [np.array_equal(p[0, 3:], parent) for p in polys])
            for poly in polys:
                weights = (poly[:, :2] - uv[0]) @ inv
                points = xyz[0] + weights @ (xyz[1:] - xyz[0])
                shades = (base * (1 + jf.SIDE_LIGHT * points[:, 0:1])
                          if np.array_equal(poly[0, 3:], paper) else poly[:, 3:])
                for k in range(1, len(poly)-1):
                    ix = [0, k+1, k]  # donor triangles wind counterclockwise
                    if abs(np.linalg.det(weights[ix[1:]] - weights[0])) > 1e-7:
                        tris.append(points[ix])
                        colours.append(shades[ix])
        return Soup(np.round(tris, 12), np.array(colours))

    a, b, c, d = brows
    liner = ([(10, 30), (31, 18), (51, 30), (31, 43)] if pierrot else
             [(11, 30), (21, 23), (34, 21), (44, 24), (51, 30), (38, 36), (26, 38), (17, 34)])
    eye = painted_cell("eye", [
        (paper, brow_colour, [(a, b), (26, (b+d)/2-5), (c, d-2), (c-2, d+2), (25, (b+d)/2), (a+1, b+3)]),
        (paper, dark, liner),
        (dark, white, [(13, 30), (23, 26), (35, 24), (48, 30), (36, 35), (26, 36)]),
        (white, iris, [(23, 21), (38, 21), (37, 37), (24, 37)]),
        (iris, (20, 15, 16), [(27, 24), (34, 24), (34, 33), (28, 34)])])
    gape = (50, 12, 12)
    if mouth == "open":
        marks = [(paper, gape, [(12, 20), (23, 12), (39, 12), (52, 20), (42, 36), (32, 41), (22, 36)]),
                 (gape, (215, 205, 185), [(14, 10), (50, 10), (47, 21), (18, 21)])]
    else:
        v = 28 if mouth == "smile" else 23
        edge = 19 if mouth == "smile" else 25
        marks = [(paper, base*.55, [(12, edge), (30, v-1), (30, v+2), (13, edge+2)]),
                 (paper, base*.55, [(30, v-1), (52, edge), (51, edge+2), (30, v+2)])]
    lips = painted_cell("mouth", marks)

    # Sweep from the temples to the crown in three rows. A dipped hairline and
    # an off-centre forelock give the head a silhouette even at battle resolution.
    edge = list(jf.HAIRLINE) + [(-x, y, z) for x, y, z in jf.HAIRLINE[-2:0:-1]]
    rings = [edge]
    angles = np.arange(len(edge)) * math.tau / len(edge)
    for y, width, depth in [(.197, .136, .147), (.263, .114, .122), (.295, .063, .067)]:
        rings.append([(width*math.sin(a), y+.015*max(0, math.cos(a-.40)),
                       .018+depth*math.cos(a)) for a in angles])
    strands, shades = [], []
    tint = np.array(hair)
    for band, (low, high) in enumerate(zip(rings, rings[1:])):
        for k in range(len(edge)):
            j = (k+1) % len(edge)
            strands.extend(kit.quad(low[k], high[k], high[j], low[j]))
            shades.extend([tint * (.79 + .08*band + .12*(k % 3 == 1))]*2)
    for k in range(len(edge)):
        strands.append(((.008, .309, .015), rings[-1][(k+1)%len(edge)], rings[-1][k]))
        shades.append(tint*1.05)
    scalp = Soup(np.array(strands), np.repeat(np.array(shades)[:, None, :], 3, axis=1))
    head = Soup.join([skin, forehead, kit.from_fp(jf.sideburns()).paint(hair, keep=.5), scalp, eye, lips])
    conform_edges(head)
    parts = [head, *extras]
    at = np.asarray(jf.HEAD_AT, float) * 512 * PS
    return Soup.join(parts).scaled(HEAD_K).moved(at)


def _m(soup: Soup) -> Soup:
    """A Soup made in the person's units, for the face's `extras` (which are in the face's metres)."""
    return soup.scaled(1 / HEAD_K)


# Calibrated in the fourth knight's battle camera, in RoboCop's local frame.
COP_SHOULDER = np.array([-.387, 1.444, .045])
COP_TARGET = np.array([2.57, .62, 2.27])
COP_FIRE = 51
_cop_line = COP_TARGET - COP_SHOULDER
COP_YAW = math.degrees(math.atan2(_cop_line[0], _cop_line[2]))
COP_PITCH = math.degrees(math.atan2(-_cop_line[1], np.hypot(_cop_line[0], _cop_line[2])))
COP_AIM = turn(COP_PITCH, COP_YAW)
COP_MUZZLE = COP_SHOULDER + COP_AIM @ (np.array([-.427, 1.456, 1.293]) - COP_SHOULDER)
COP_HIDDEN = np.array([-.19, 1.33, -.10])
_flash_axes = kit.frame_of(COP_MUZZLE - COP_HIDDEN, [0, 1, 0])
COP_FLASH_STOW = _flash_axes @ kit.rz(177) @ _flash_axes.T
_spark_axes = kit.frame_of(COP_TARGET - COP_HIDDEN, [0, 1, 0])
COP_SPARK_OUT = _spark_axes @ kit.rz(178.5) @ _spark_axes.T


def robocop():
    """Blue-steel armour, a bare chin and a blocky Auto-9 at the thigh."""
    steel, bright, rubber = (140, 167, 195), (186, 202, 218), (36, 42, 52)
    skin, slit = (218, 157, 119), (19, 23, 30)
    rod = partial(tube, lit=None)
    box = partial(kit.box, lit=None)

    def shell(x, z, rings, colour, sides=10):
        return rod([(x, y, z) for y, w, d in rings], [(w, d) for y, w, d in rings], colour, sides=sides)

    body = [shell(0, 0, [(.83, .22, .175), (.98, .32, .22), (1.21, .245, .17)], rubber),
            shell(0, .01, [(1.16, .24, .18), (1.28, .345, .24), (1.49, .436, .266),
                           (1.596, .354, .207), (1.632, .153, .149)], steel),
            shell(0, 0, [(1.59, .14, .13), (1.695, .15, .146)], rubber)]
    # One helmet surface. The dark visor ends at the temples; the exposed jaw
    # narrows under it and the crown overhangs the slit.
    profile = [(1.64, .112, .127), (1.70, .158, .182), (1.738, .185, .192),
               (1.76, .19, .197), (1.828, .214, .222), (1.853, .226, .226),
               (1.908, .23, .234), (1.932, .24, .245), (2.018, .222, .221),
               (2.086, .155, .167), (2.112, .068, .076)]
    ring = [[(w * math.sin(a), y, d * math.cos(a) + .018)
             for a in np.arange(16) * math.tau / 16] for y, w, d in profile]
    for j, (low, high) in enumerate(zip(ring, ring[1:])):
        for i in range(16):
            k = (i + 1) % 16
            front = min(i, 15 - i)
            colour = steel
            if j < 5 and front < 3:
                colour = (139, 73, 66) if j == 2 and front == 0 else skin
            elif j == 5 and front <= 4:
                colour = slit
            elif j == 6:
                colour = bright
            body.append(kit.facets(kit.quad(low[i], low[k], high[k], high[i]), colour, (0, low[i][1], .018)))
    body.append(kit.facets([(ring[-1][0], ring[-1][i], ring[-1][i + 1]) for i in range(1, 15)], steel, (0, 2, 0)))
    # The breastplate splits at the sternum above three black abdominal ribs.
    for y in (1.035, 1.091, 1.147):
        body.append(shell(0, .018, [(y, .246, .180), (y + .027, .249, .185)],
                          (75, 79, 90), 10))
    for s in (-1, 1):
        corners = [(s * .028, 1.319, .236), (s * .26, 1.31, .206), (s * .382, 1.46, .137),
                   (s * .297, 1.538, .18), (s * .052, 1.53, .262)]
        ridge = (s * .184, 1.43, .282)
        body.append(kit.facets([(ridge, c, corners[i - 1]) for i, c in enumerate(corners)],
                               (154, 181, 207), (0, 1.39, 0)))
        body.append(rod([(s * .208, 1.88, .008), (s * .247, 1.88, .008)],
                        [.064, .054], bright, sides=8))
    for s in (-1, 1):
        x, z = .215 * s, -.063 * s
        body += [shell(x, z, [(.08, .143, .121), (.20, .143, .146), (.47, .12, .11),
                              (.58, .146, .13)], steel, 8),
                 shell(x, z, [(.52, .129, .12), (.66, .139, .137)], rubber, 8),
                 shell(x, z, [(.62, .13, .137), (.74, .166, .168), (.94, .164, .158),
                              (1.035, .115, .107)], steel, 8),
                 box((x - .112, .028, z - .13), (x + .112, .143, z + .204), rubber),
                 shell(x, z + .10, [(.54, .112, .061), (.607, .142, .093), (.676, .106, .057)], bright, 8),
                 shell(.383 * s, 0, [(1.398, .121, .133), (1.505, .177, .18), (1.591, .134, .138)], steel, 8)]
    body += [rod([(.39, 1.43, -.01), (.44, 1.19, -.015), (.405, 1.01, .105)],
                 [.116, .097, .083], rubber, sides=8),
             rod([(.436, 1.205, -.004), (.424, 1.13, .042), (.41, 1.067, .078)],
                 [.099, .109, .081], steel, sides=8),
             box((.341, .953, .059), (.468, 1.048, .168), rubber)]
    # The back of the dark thigh recess stays visible when the pistol clears it.
    body.append(box((-.34, .655, .17), (-.15, .897, .212), rubber))
    shoulder = COP_SHOULDER
    elbow, wrist = (-.43, 1.28, .33), (-.43, 1.34, .666)
    arm = [rod([shoulder, elbow], [.12, .10], rubber, sides=8),
           rod([elbow, (-.43, 1.29, .405), wrist], [.096, .128, .083], steel, sides=8),
           box((-.504, 1.27, .63), (-.353, 1.392, .775), rubber)]
    # Oversized squared slide and vented compensator read in silhouette.
    gunmetal = (99, 113, 132)
    arm += [box((-.484, 1.252, .692), (-.362, 1.451, .793), rubber),
            box((-.505, 1.394, .638), (-.35, 1.509, 1.097), gunmetal),
            box((-.513, 1.384, 1.067), (-.342, 1.525, 1.274), (146, 159, 174)),
            box((-.49, 1.474, .687), (-.368, 1.523, .746), rubber),
            rod([(-.427, 1.456, 1.269), (-.427, 1.456, 1.293)], [.058, .054], rubber, sides=8)]
    for z in (1.115, 1.20):
        arm.append(box((-.515, 1.482, z), (-.339, 1.527, z + .031), rubber))
    bore = COP_AIM @ np.array([0., 0., 1.])
    flare = rod([COP_MUZZLE + bore * d for d in (0, .07, .19, .42)],
                [.035, .135, .075, .004], [(255, 250, 187), (255, 239, 95), (255, 146, 34), (255, 96, 16)], sides=5)
    flash_hinge = (COP_MUZZLE + COP_HIDDEN) / 2
    # A white-hot star between the two bearings marks the precise point of impact.
    # Store it in the torso with its long rays vertical until the shot.
    spark_hinge = (COP_TARGET + COP_HIDDEN) / 2
    normal = kit.unit([.93, .16, .34])
    plane = kit.frame_of(normal, [0, 1, 0])
    spikes = []
    for i in range(12):
        theta = i * math.tau / 12
        radius = .285 if i % 2 == 0 else .068
        v = plane @ [0, math.cos(theta) * radius, math.sin(theta) * radius]
        spikes.append(COP_SPARK_OUT.T @ v)
    tip = COP_SPARK_OUT.T @ (normal * .035)
    burst = []
    for i, edge in enumerate(spikes):
        for apex in (tip, -tip):
            burst.append(kit.facets([(apex, edge, spikes[i-1])],
                                    [[(255, 255, 219), (255, 159, 32), (255, 209, 55)]], (0, 0, 0)))
    parts = {"arm": (Soup.join(arm).moved(-shoulder), shoulder),
             "flash": (flare.moved(-flash_hinge), flash_hinge),
             "spark": (Soup.join(burst).moved(COP_HIDDEN - spark_hinge), spark_hinge)}
    for sign, name in [(-1, "nut_l"), (1, "nut_r")]:
        start, impact, _ = bearing_path(sign)
        hinge = (start + impact) / 2
        # Hard chrome bands keep each little ball distinct against the dark floor.
        nut = rod([start + [0, d, 0] for d in (-.12, -.078, 0, .082, .12)],
                  [.044, .105, .125, .096, .040],
                  [(73, 83, 106), (129, 148, 168), (209, 217, 223), (246, 238, 208), (255, 255, 242)],
                  sides=7)
        parts[name] = (nut.moved(-hinge), hinge)
    return Soup.join(body), parts


def bearing_path(sign):
    """Swing each bearing from inside the breastplate onto its own exit arc."""
    hidden = np.array([sign * .105, 1.408, .015])
    target = COP_TARGET + [-sign * .042, 0, sign * .101]
    tangent = [-.55, .05, .84] if sign < 0 else [.76, -.27, -.60]
    return hidden, target, kit.frame_of(target - hidden, tangent)


def low_shot(frame):
    draw = kit.ease((frame - 17) / 12)
    aim = kit.ease((frame - 31) / 10)
    kick = kit.ease((frame - COP_FIRE - 1) / 2) - kit.ease((frame - COP_FIRE - 3) / 6)
    lower = kit.ease((frame - 61) / 4)
    holster = accent(frame, 10, 17, 24)
    lock = accent(frame, 26, 30, 36)
    arm = kit.rz(12 * (1 - draw) + 5 * holster) @ turn(78 + 9 * holster - 6 * lock - 82 * draw + (COP_PITCH + 4) * aim - 26 * kick + 19 * lower,
                                         COP_YAW * aim)
    firing = COP_FIRE <= frame <= COP_FIRE + 1
    pose = {"body": turn(1 - 3 * draw + 2 * aim - 3 * kick, 6 * holster - 17 * draw, 2 * lock), "arm": arm,
            "flash": np.eye(3) if firing else COP_FLASH_STOW,
            "spark": COP_SPARK_OUT if firing else np.eye(3)}
    for sign, name in [(-1, "nut_l"), (1, "nut_r")]:
        _, _, basis = bearing_path(sign)
        travel = max(0, frame - COP_FIRE - 1)
        angle = 178.5 * kit.ease((frame - 24) / 3) + min(105, travel * (7 if sign < 0 else 9))
        pose[name] = basis @ kit.rz(angle) @ basis.T
    return pose


CLOWN, CLOWN_DARK, POM = (222, 220, 210), (170, 168, 160), (26, 24, 28)


def davola():
    """Crazy Joe Davola as the clown (work/art-ref/davola, The Opera: white face paint, red cheek dots, the white
    clown suit): a pointed hat and a ruff of this recipe's own, black pom-poms down his front. One leg is a hinged
    part (the kick), one arm another."""
    hat = tube([(0, 150, 8), (0, 250, 0), (0, 420, -30)], [(98, 98), (70, 70), (6, 6)], [CLOWN, CLOWN, CLOWN_DARK], sides=7)
    def pompom(x, y, z, r):
        angles = np.arange(5) * math.tau / 5
        low, high = [[(x+r*w*math.cos(a), y+h*r, z+r*w*math.sin(a)) for a in angles]
                     for h, w in [(-.34, .89), (.33, .96)]]
        triangles = []
        for k in range(5):
            triangles.extend(kit.quad(low[k-1], low[k], high[k], high[k-1]))
            triangles.extend([((x, y-r, z), low[k-1], low[k]), ((x, y+r, z), high[k], high[k-1])])
        return kit.facets(triangles, POM, (x, y, z))
    pom = pompom(0, 420, -30, 24)
    head = face((200, 186, 150), (226, 224, 216), jaw=.09, brows=(8, 9, 53, 20), brow_colour=(20, 16, 16), mouth="flat", iris=(90, 110, 120),
                extras=[_m(hat), _m(pom)], pierrot=True)
    cheeks = [kit.box((s * 52 - 16, TORSO + NECK + 96, 96), (s * 52 + 16, TORSO + NECK + 124, 102), (200, 40, 36), lit=(0, 0)) for s in (1, -1)]
    ruff = tube([(0, TORSO - 24, 0), (0, TORSO + 14, 0)], [(150, 120), (80, 70)], [CLOWN_DARK, CLOWN], sides=10, caps=False)
    poms = [pompom(0, y, 90, 20) for y in (TORSO - 90, TORSO - 190, TORSO - 290)]
    shoe = tube([(0, -54, z) for z in (-50, 45, 270, 425, 470)], [57, 84, 91, 115, 48],
                   (208, 33, 30), sides=8, squash=.63)
    look = {"coat": CLOWN, "trousers": CLOWN, "shoes": (30, 26, 30), "hands": (226, 224, 216), "head": head, "leg_width": 1.3, "width": 1.08,
            "extra": {"torso": Soup.join([*poms, *cheeks, ruff]), "foot_r": shoe}}
    pose = {"torso": (-6, 0, 0), "head": (4, 0, 0), "upper_l": (8, 0, 36), "fore_l": (-40, 0, 0), "upper_r": (8, 0, -36), "fore_r": (-40, 0, 0)}
    return person(look, pose, {"leg": ("thigh_r", ("thigh_r", "shin_r", "foot_r")), "arm": ("upper_l", ("upper_l", "fore_l", "hand_l"))})


def kool_aid_man():
    """A cherry-red glass pitcher and a running-bond brick wall. His bind pose is the landing."""
    cherry, ink = (248, 38, 49), (37, 18, 36)
    glass, rim = (153, 218, 228), (224, 250, 245)
    rod = partial(tube, lit=None)
    actor = []
    # Shape the smile and oval eyes into the jug's surface. Shared edges survive the PS1 depth sort.
    angles = np.radians([-180, -150, -120, -96, -75, -60, -48, -38, -32, -24, -17, -12,
                         0, 12, 17, 24, 32, 38, 48, 60, 75, 96, 120, 150, 180])
    profile_y = [.47, .58, .82, 1.12, 1.40, 1.65, 1.86, 2.04]
    profile_r = [.42, .58, .70, .75, .74, .68, .57, .60]
    def section(a):
        deg = abs(math.degrees(a))
        smile = min(deg / 59, 1) ** 2
        eye = max(0, 1 - ((deg - 25) / 14) ** 2)
        return [.47, .58, .80 + .35 * smile, .94 + .28 * smile,
                1.47 - .105 * eye, 1.52 + .15 * eye, 1.86, 2.04]

    def vertex(a, y):
        radius = np.interp(y, profile_y, profile_r)
        return (radius * math.sin(a), y, .85 * radius * math.cos(a))

    shell, colours = [], []
    for a, b in zip(angles, angles[1:]):
        az = abs(math.degrees((a + b) / 2))
        left, right = section(a), section(b)
        for band in range(len(left) - 1):
            colour = cherry
            if (band == 2 and az < 60) or (band == 4 and 12 < az < 38):
                colour = ink
            elif band == 6:
                colour = glass
            elif band == 0:
                colour = (234, 91, 94)
            shell += kit.quad(vertex(a, left[band]), vertex(b, right[band]),
                              vertex(b, right[band + 1]), vertex(a, left[band + 1]))
            colours.extend([colour, colour])
        shell.append(((0, .47, 0), vertex(b, .47), vertex(a, .47)))
        colours.append((205, 56, 67))
    jug = kit.facets(shell, colours, (0, 1.3, 0))
    # A curved reflection follows the glass shoulder without crossing the inked face.
    x, y, z = jug.pos.transpose(2, 0, 1)
    cherry_glass = np.all(jug.col == cherry, axis=2)
    gleam = np.exp(-((x-.48-.12*(y-1.4))/.115)**2 - ((y-1.58)/.52)**2)
    jug.col += (gleam * cherry_glass * (z > .15))[:, :, None] * [3, 68, 81]
    actor.append(jug)
    # Small arched brows and the round button nose keep the whole face legible in the close shot.
    for side in (-1, 1):
        brow = []
        for az, y in [(10, 1.73), (23, 1.79), (38, 1.75)]:
            x, _, z = vertex(math.radians(side * az), y)
            brow.append((x, y, z + .025))
        actor.append(rod(brow, [.022, .043, .018], ink, sides=5))
    actor.append(rod([(0, 1.32, .605), (0, 1.32, .657), (0, 1.33, .692)],
                     [.060, .088, .046], (119, 18, 34), sides=8, squash=.87))
    # Fold an actual pouring lip out of the rim opposite the open handle.
    def lip(a, inner):
        spout = max(0, -math.sin(a)) ** 13
        radius = (.53 if inner else .64) + .22 * spout
        return (radius * math.sin(a), 2.105 + .13 * spout, .85 * radius * math.cos(a))

    for a, b in zip(angles, angles[1:]):
        outer_a, outer_b = lip(a, False), lip(b, False)
        inner_a, inner_b = lip(a, True), lip(b, True)
        drink_a, drink_b = vertex(a, 1.91), vertex(b, 1.91)
        actor.extend([kit.facets(kit.quad(vertex(a, 2.04), vertex(b, 2.04), outer_b, outer_a), glass, (0, 1.8, 0)),
                      kit.facets(kit.quad(outer_a, outer_b, inner_b, inner_a), rim, (0, 1.8, 0)),
                      kit.facets(kit.quad(inner_a, inner_b, drink_b, drink_a), glass, (2 * outer_a[0], 2.1, 2 * outer_a[2])),
                      kit.facets([((0, 1.91, 0), drink_a, drink_b)], (208, 14, 38), (0, 1.7, 0))])
    actor.append(rod([(.53, 1.95, -.05), (.91, 2.05, -.09), (1.09, 1.88, -.09),
                      (1.02, 1.53, -.08), (.69, 1.32, -.05)], [.08, .10, .105, .10, .084], glass, sides=6))
    for x, z, spin in [(-.20, .12, 18), (.19, -.03, -25)]:
        actor.append(kit.box((-.12, -.08, -.105), (.12, .08, .105), rim, lit=None)
                     .turned(turn(12, spin, 9)).moved((x, 1.98, z)))
    for side in (-1, 1):
        fist = np.array([side * 1.00, 1.46 - side * .18, .38 + side * .10])
        actor += [rod([(side * .57, 1.30, .02), (side * .89, 1.05, .12), fist],
                      [.15, .136, .12], cherry, sides=7),
                  rod([fist + [0, -.12, 0], fist, fist + [0, .14, .02]],
                      [.13, .20, .12], cherry, sides=8)]
        knee = (side * .41, .31, side * .16)
        ankle = (side * .45, .15 + side * .04, side * .22)
        actor += [rod([(side * .29, .57, -.04), knee, ankle], [.15, .14, .12], cherry, sides=7),
                  rod([ankle, (ankle[0], ankle[1] - .02, ankle[2] + .19),
                       (ankle[0], ankle[1], ankle[2] + .34)], [.13, .18, .10], (228, 37, 48), sides=8, squash=.74)]
    pitcher = Soup.join(actor).moved((0, 0, .90))

    # Every brick has its own back and broken edges. Four groups of loose bricks
    # scatter along different arcs from the same running bond.
    bricks = {name: [] for name in ("wall", "left", "right", "header_l", "header_r")}
    clay = [(174, 105, 73), (197, 124, 79), (157, 94, 71), (187, 111, 76)]
    for row in range(6):
        joints = [(k + .5 * (row % 2)) * .72 for k in range(-3, 4)]
        edges = [-1.80, *(x for x in joints if -1.79 < x < 1.79), 1.80]
        for col, (x0, x1) in enumerate(zip(edges, edges[1:])):
            x = (x0 + x1) / 2
            group = "wall"
            if abs(x) <= 1.19:
                group = "left" if x < -.01 else "right"
                if (row + col) % 3 == 1 or (row == 5 and abs(x) < .75):
                    group = "header_l" if x < -.01 else "header_r"
            base, top = row * .40, (row + 1) * .40
            brick = kit.box((x0 + .009, base + .009, -.10), (x1 - .009, top - .009, .10),
                            (144, 128, 108), lit=None)
            # A sloped mortar shoulder meets the front exactly, without a second face beneath it.
            brick = brick.take(brick.centres[:, 2] < .099)
            corners = [(x0 + .009, base + .009), (x1 - .009, base + .009),
                       (x1 - .009, top - .009), (x0 + .009, top - .009)]
            face = [(x0 + .032, base + .031), (x1 - .032, base + .031),
                    (x1 - .032, top - .031), (x0 + .032, top - .031)]
            shoulder = [tri for i in range(4) for tri in
                        kit.quad((*corners[i - 1], .10), (*corners[i], .10), (*face[i], .128), (*face[i - 1], .128))]
            bricks[group].extend([brick, kit.facets(shoulder, (208, 186, 151), (x, base + .2, -.1)),
                                  kit.facets(kit.quad(*[(*p, .128) for p in face]), clay[(3 * row + col) % 4],
                                             (x, base + .2, -.1))])
    pivots = {"pitcher": (-1.80, 1.30, .18), "left": (-1.30, .31, .27), "right": (1.30, .29, .28),
              "header_l": (-.12, 1.48, .72), "header_r": (1.46, .73, .42)}
    parts = {}
    for name, pivot in pivots.items():
        mesh = pitcher if name == "pitcher" else Soup.join(bricks[name])
        hinge = np.array(pivot)
        parts[name] = (mesh.moved(-hinge), hinge)
    return Soup.join(bricks["wall"]), parts


# -- the two diner stops ------------------------------------------------------------------------

DINER_SKIN = (203, 146, 110)
CREAM = (240, 227, 196)
MINT = (44, 139, 132)
STEEL = (189, 207, 218)
TYPE = {
    "U": ("101", "101", "101", "101", "111"),
    "A": ("010", "101", "111", "101", "101"), " ": ("0",) * 5,
    "F": ("111", "100", "110", "100", "100"),
    "C": ("111", "100", "100", "100", "111"), "E": ("111", "100", "110", "100", "111"),
    "I": ("111", "010", "010", "010", "111"), "K": ("101", "101", "110", "101", "101"),
    "N": ("1001", "1101", "1101", "1011", "1001"), "P": ("110", "101", "110", "100", "100"),
    "R": ("110", "101", "110", "101", "101"), "S": ("111", "100", "111", "001", "111"),
    "T": ("111", "010", "010", "010", "010"), "O": ("111", "101", "101", "101", "111"),
}


def print_rows(word):
    return ["0".join(TYPE[c][row] for c in word) for row in range(5)]


def printed_face(x0, x1, top, z, rows, inks):
    """Merge a run of ink into one quad. The ink and the paper share edges in the battle renderer."""
    pieces = []
    for height, pixels in rows:
        bottom = top - height
        start = 0
        while start < len(pixels):
            end = start + 1
            while end < len(pixels) and pixels[end] == pixels[start]:
                end += 1
            a, b = [x0 + (x1 - x0) * k / len(pixels) for k in (start, end)]
            quad = kit.quad((a, bottom, z), (b, bottom, z), (b, top, z), (a, top, z))
            pieces.append(kit.facets(quad, inks[pixels[start]], (a, top, z - 1)))
            start = end
        top = bottom
    return Soup.join(pieces)


def diner_shirt(x, shade):
    return tube([(x, .16, -.09), (x, .63, -.09), (x, 1.08, -.10), (x, 1.21, -.10)],
                [(.30, .20), (.34, .22), (.48, .22), (.21, .16)], shade, sides=8)


def waitress():
    hair = (94, 46, 28)
    head = face(hair, DINER_SKIN, jaw=.05, mouth="flat", brow_colour=hair).scaled(.00235).moved((-.33, 1.19, -.09))
    bun = tube([(-.33, y, -.24) for y in (1.60, 1.73, 1.86, 1.91)], [.12, .21, .17, .07], hair, sides=9)
    apron = tube([(-.33, y, -.07) for y in (.10, .14, .32, .44, .49)],
                 [(.39, .24), (.386, .246), (.35, .225), (.36, .25), (.35, .24)],
                 [(187, 174, 144), CREAM, CREAM, (185, 173, 147), CREAM], sides=10, lit=None)
    collar = [kit.facets([((-.33, .94, .14), (-.33+s*.25, 1.15, .06), (-.33+s*.10, 1.18, .11))],
                         CREAM, (-.33, 1, -.4)) for s in (-1, 1)]
    receipt_x = (.12, .90)
    receipt_top, z = 1.70, .40
    rows = [(.09, "0"), (.05, "00111111100"), (.06, "0"), (.022, "01111111111110"), (.07, "0")]
    for line in ("011110000110", "011111000110", "011000000110"):
        rows.extend([(.034, line), (.055, "0")])
    rows.extend([(.025, "01111111111110"), (.09, "0")])
    rows.extend((.044, "00"+row+"000") for row in print_rows("TIP"))
    rows.extend([(.045, "0"), (.03, "001111111110"), (.095, "0")])
    y0 = receipt_top - sum(h for h, _ in rows)
    left, right = receipt_x
    stock = kit.box((left, y0, z-.035), (right, receipt_top, z), CREAM, lit=None)
    stock = stock.take(stock.centres[:, 2] < z-1e-6)
    bill = printed_face(left, right, receipt_top, z, rows, {"0": CREAM, "1": (39, 42, 42)})
    # Her other hand pinches the bottom edge of the bill.
    grip = tube([(.08, 1.07, -.10), (.31, .70, .10), (.70, y0+.02, .36)],
                [.13, .10, .085], [MINT, DINER_SKIN, DINER_SKIN], sides=7)
    thumb = tube([(.70, y0-.035, .37), (.72, y0+.05, .42), (.68, y0+.11, .43)],
                 [.089, .077, .043], DINER_SKIN, sides=7)
    pivot = np.array([-.72, .56, .17])
    sleeve = tube([(-.69, 1.06, -.06), (-.76, .87, .02), pivot], [.15, .14, .10],
                  [MINT, MINT, DINER_SKIN], sides=8)
    forearm = tube([pivot, (-.45, .53, .34), (-.16, .60, .49)], [.10, .10, .082], DINER_SKIN, sides=8)
    palm = tube([(-.13, .57, .52), (-.095, .66, .54), (-.07, .80, .54)],
                [(.12, .074), (.207, .091), (.20, .083)], DINER_SKIN, sides=8)
    fingers = []
    # The three curled fingers have separate knuckles. Only the middle one reaches the tip line.
    for x, y in ((-.225, .80), (-.135, .85), (.055, .84)):
        fingers.append(tube([(x, .72, .56), (x, y, .59), (x+.012, y+.015, .63)],
                            [.054, .055, .037], DINER_SKIN, sides=6))
    middle = tube([(-.037, .77, .54), (-.008, .95, .52), (.049, 1.14, .48), (.10, 1.19, .44)],
                  [.064, .060, .054, .034], DINER_SKIN, sides=8)
    nail = tube([(.052, 1.12, .526), (.081, 1.17, .493)], [.039, .029], (151, 51, 47), sides=6)
    folded_thumb = tube([(-.23, .66, .54), (-.27, .73, .61), (-.15, .77, .65)],
                        [.067, .069, .045], DINER_SKIN, sides=7)
    body = Soup.join([head, bun, diner_shirt(-.33, MINT), apron, *collar, stock, bill, grip, thumb, sleeve])
    hand = Soup.join([forearm, palm, middle, nail, folded_thumb, *fingers])
    return body, {"point": (hand.moved(-pivot), pivot)}


def thousand_island_stare():
    """A banquet for one. The neck and the eyeballs move independently above the serving tray."""
    skin, cheek, hair = (232, 171, 136), (212, 137, 110), (72, 48, 40)
    shirt, bib = (28, 114, 108), (246, 239, 216)
    dressing, relish = (251, 151, 112), (116, 108, 52)
    lettuce, cheddar, beef, bun = (116, 161, 61), (255, 185, 55), (106, 53, 35), (224, 148, 69)
    rod = partial(tube, lit=None)
    block = partial(kit.box, lit=None)

    def stack(x, z, rings, colours, sides):
        # Assign a colour to each band: lettuce, cheese and patties keep separate edges at battle size.
        angles = (np.arange(sides) + .5) * (math.tau / sides)
        circles = [[(x + rx * math.sin(a), y, z + rz * math.cos(a)) for a in angles] for y, rx, rz in rings]
        faces, inks = [], []
        for low, high, colour in zip(circles, circles[1:], colours):
            for i in range(sides):
                faces.extend(kit.quad(low[i - 1], low[i], high[i], high[i - 1]))
                inks.extend([colour, colour])
        for ring, colour in ((circles[0], colours[0]), (circles[-1], colours[-1])):
            for i in range(1, sides - 1):
                faces.append((ring[0], ring[i], ring[i + 1]))
                inks.append(colour)
        return kit.facets(faces, inks, (x, (rings[0][0] + rings[-1][0]) / 2, z))

    body = [stack(0, -.18, [(.02, .65, .39), (.22, .98, .63), (.63, 1.11, .71),
                             (1.03, 1.07, .65), (1.32, .86, .48), (1.46, .39, .29)],
                  [shirt] * 5, 10)]
    # A white lobster bib pulls tight over the belly; the pink dressing has already run down it.
    top = [(-.33, 1.43, .16), (0, 1.36, .30), (.33, 1.43, .16)]
    bottom = [(-.39, .72, .46), (0, .60, .57), (.39, .72, .46)]
    for i in range(2):
        body.append(kit.facets(kit.quad(top[i], top[i + 1], bottom[i + 1], bottom[i]), bib, (0, 1, -1)))
    body.append(kit.facets([((-.09, 1.26, .34), (.11, 1.25, .34), (.056, .87, .49))],
                           dressing, (0, 1, -1)))
    # Bare forearms bracket the meal. One fist plants a dinner fork in the table.
    for side in (-1, 1):
        elbow = (side * 1.05, .68, -.03)
        fist = (side * .86, .64, .33)
        body.extend([rod([(side * .64, 1.23, -.22), (side * .92, 1.12, -.13), elbow],
                         [.25, .29, .20], shirt, sides=7),
                     rod([elbow, (side * 1.10, .55, .16), fist], [.19, .18, .13], skin, sides=7)])
    body.append(rod([(-.87, .49, .32), (-.85, .95, .36)], [.035, .036], STEEL, sides=5))
    for i in (-1, 0, 1):
        body.append(rod([(-.85 + i * .036, .92, .36), (-.85 + i * .052, 1.07, .37)],
                        [.022, .012], STEEL, sides=4))

    neck = np.array([0, 1.41, -.22])
    head = [stack(0, -.16, [(1.29, .22, .26), (1.39, .43, .36), (1.52, .52, .41),
                            (1.68, .57, .42), (1.91, .55, .40), (2.12, .48, .35), (2.22, .31, .26)],
                  [cheek, skin, cheek, skin, skin, skin], 10)]
    head.append(stack(0, -.18, [(2.145, .46, .329), (2.22, .37, .28), (2.255, .24, .18)], [hair, hair], 10))
    for side in (-1, 1):
        head.append(rod([(side * .48, 1.77, -.17), (side * .56, 1.80, -.14), (side * .59, 1.86, -.15)],
                        [.10, .11, .069], cheek, sides=6))
        head.append(rod([(side * .046, 2.015, .19), (side * .21, 2.09, .20), (side * .37, 2.05, .129)],
                        [.040, .061, .029], hair, sides=5))
    head.extend([rod([(0, 1.79, .186), (0, 1.74, .30), (0, 1.73, .37)], [.086, .116, .073], skin, sides=8),
                 rod([(0, 1.56, .235), (0, 1.56, .277)], [(.14, .046), (.118, .037)],
                     (81, 41, 38), sides=8)])

    eyes = []
    for side in (-1, 1):
        x = side * .227
        # One continuous eyeball from the back of the socket to the tiny pupils, without floating decals.
        eyes.append(rod([(x, 1.895, z) for z in (.092, .19, .265, .384, .424, .45)],
                        [.125, .193, .203, .147, .083, .055],
                        [cheek, (252, 215, 188), (255, 250, 226), (255, 250, 226), (120, 157, 153), (25, 25, 34)], sides=10))
    # The food sits on a broad stainless-steel tray. The centre stays low enough to see his chin.
    body.append(stack(0, .60, [(.27, 1.19, .41), (.32, 1.32, .47), (.39, 1.31, .47)],
                      [(112, 127, 137), STEEL], 10))
    for x, z, height in ((-.70, .57, 1.13), (.56, .71, .68)):
        levels = [(0, .23), (.09, .29), (.16, .31), (.24, .285), (.31, .30),
                  (.40, .28), (.49, .31), (.56, .29), (.65, .255), (.71, .15)]
        body.append(stack(x, z, [(.39 + y * height / .71, r, .88 * r) for y, r in levels],
                          [bun, lettuce, beef, cheddar, beef, lettuce, dressing, bun, bun], 7))
    # Fries stick out at different angles from a red carton.
    body.append(stack(.98, .48, [(.39, .14, .12), (.68, .195, .145), (.73, .20, .15)],
                      [(208, 46, 43), (240, 68, 46)], 6))
    for i, (dx, dz, tilt) in enumerate([(-.10, 0, 17), (.02, -.06, -8), (.10, .03, -19),
                                        (-.04, .075, 9), (.08, -.065, -12)]):
        body.append(block((-.034, 0, -.034), (.034, .30 + .048 * (i % 3), .034), (255, 205, 88))
                    .turned(turn(tilt / 2, 0, tilt)).moved((.98 + dx, .68, .48 + dz)))
    # A family-size squeeze bottle at the front, with its contents and cap visible in profile.
    x, z = -.03, .84
    bottle = block((x - .226, .39, z - .12), (x + .226, .89, z + .12), dressing)
    bottle = bottle.take(bottle.centres[:, 2] < z + .119)
    label = [(.056, "0"), (.032, "1"), (.025, "0")]
    digits = ["01011101110111", "11010101010101", "01010101010101", "01010101010101", "11111101110111"]
    label += [(.049, "0" + row + "0") for row in digits]
    label += [(.040, "0"), (.030, "1"), (.072, "0")]
    body.extend([bottle, printed_face(x-.226, x+.226, .89, z+.12, label, {"0": bib, "1": (120, 43, 40)}),
                 stack(x, z, [(.89, .22, .12), (.98, .126, .088), (1.01, .119, .084),
                              (1.10, .123, .090)], [dressing, relish, (170, 46, 44)], 8)])
    # Drumsticks spill over the front lip of the tray.
    for side in (-1, 1):
        a = np.array([side * .64, .46, .91])
        body.extend([rod([a, a + [side * .15, .05, 0], a + [side * .29, .07, -.01]],
                         [.085, .137, .068], (153, 77, 39), sides=6),
                     rod([a + [side * .25, .07, -.01], a + [side * .41, .12, .01]],
                         [.039, .054], bib, sides=5)])
    # Two overlapping slices hang over the rim, cheese and pepperoni facing the low camera.
    for dx, dy in ((.18, 0), (.41, .055)):
        tip = (dx, .28 + dy, 1.16)
        back_l, back_r = (dx - .15, .52 + dy, .79), (dx + .14, .54 + dy, .80)
        top = np.array([tip, back_l, back_r])
        centre = top.mean(0)
        pepperoni = centre + .34 * (top - centre)
        for i in range(3):
            body.append(kit.facets(kit.quad(top[i-1], top[i], pepperoni[i], pepperoni[i-1]),
                                   cheddar, centre - [0, .1, .1]))
        body.extend([kit.facets([pepperoni], (178, 56, 38), centre - [0, .1, .1]),
                     kit.facets([top - [0, .025, 0]], bun, centre + [0, .1, .1])])
        base = top - [0, .025, 0]
        for i in range(3):
            body.append(kit.facets(kit.quad(top[i-1], top[i], base[i], base[i-1]), bun, centre - [0, .012, 0]))
    return Soup.join(body), {
        "head": (Soup.join(head).moved(-neck), neck),
        "eyes": (Soup.join(eyes).moved(-neck), neck)}


def stare(frame):
    look = kit.ease((frame - 20) / 9)
    pop = kit.ease((frame - 24) / 5)
    # Chin off the plate, then eyes thrust out of their sockets and stay fixed through the damage flash.
    track = kit.ease((frame - 23) / 14)
    chew = 6 * accent(frame, 3, 7, 10) + 4 * accent(frame, 12, 16, 19)
    chin = 5 * accent(frame, 24, 29, 34)
    head = turn(33 + chew - 38 * look - chin, 50 - 112 * track, -3 * chin / 5)
    return {"head": head, "eyes": head @ turn(-22 * (1 - pop))}


def point_to_tip(frame):
    show = kit.ease((frame - 14) / 13)
    tap = kit.ease((frame - 43) / 5)
    release = kit.ease((frame - 52) / 7)
    second_tap = kit.ease((frame - 61) / 5)
    pull = accent(frame, 35, 42, 48)
    stop = accent(frame, 47, 49, 52)
    return {"body": turn(0, -3 * pull, 2 * pull),
            "point": turn(-7 * pull, 9 * pull, 50 - 32 * show + 15 * pull - 34 * tap
                          - 4 * stop + 22 * release - 21 * second_tap)}


def clown_kick(frame):
    gather = accent(frame, 0, 3, 7)
    strike = kit.ease((frame - 3) / 4)
    sleeve = kit.ease((frame - 5) / 5)
    recoil = kit.ease((frame - 12) / 10)
    bow = kit.ease((frame - 25) / 8) - kit.ease((frame - 37) / 8)
    return {"leg": turn(18 + 23 * gather - 126 * strike + 108 * recoil),
            "arm": turn(-13 * recoil, 0, -17 - 17 * gather + 82 * sleeve - 50 * recoil),
            "body": turn(9 * gather - 11 * strike + 10 * recoil + 22 * bow, 0, 4 * gather - 4 * strike + 4 * recoil)}


def wall_burst(frame):
    charge = kit.ease((frame - 32) / 9)
    settle = kit.ease((frame - 41) / 8)
    split = kit.ease((frame - 34) / 9)
    fall = kit.ease((frame - 41) / 11)
    wind = accent(frame, 25, 32, 36)
    skid = accent(frame, 41, 44, 50)
    top_left = kit.ease((frame - 35) / 7)
    top_right = kit.ease((frame - 33) / 9)
    return {"pitcher": turn(8 * wind - 9 * charge + 9 * settle,
                            78 * (1 - charge) + 9 * wind - 6 * skid, 9 * charge - 9 * settle),
            "left": turn(12 * split, -63 * split, 67 * split + 28 * fall),
            "right": turn(16 * split, 55 * split, -74 * split - 25 * fall),
            "header_l": turn(-82 * top_left - 43 * fall, -110 * top_left, 74 * top_left),
            "header_r": turn(-108 * top_right - 54 * fall, 89 * top_right, -62 * top_right)}


# -- the thirteen ------------------------------------------------------------------------------

STOPS: dict[int, Stop] = {
    3: Stop("tip-line", "The waitress uses her middle finger to show you where to tip.", waitress,
            point_to_tip, rest=(-72, -17, 12), fill=.88, enter="stand", when=.62, offset=(0, .18, -.12), timed=True, planted=True),
    4: Stop("clapton-gundam", "Eric Clapton’s rear cockpit opens before the mobile suit sits on the target.",
            clapton_gundam, cockpit_drop, fill=1.02, enter="stand", when=.66, timed=True, planted=True),
    5: Stop("robocop", "RoboCop draws from the thigh, aims low and shoots two ball bearings loose.", robocop,
            low_shot, rest=(0, -50, 0), fill=1.18, enter="stand", when=.78,
            offset=(.945, .045, .1485), focus=(.048, 0, .005), timed=True, planted=True),
    6: Stop("thousand-island-stare", "The Thousand Island Stare. He looks up from a banquet for one.",
            thousand_island_stare, stare, rest=(0, 82, 0), fill=1.22, enter="stand", when=.52,
            offset=(.14, -.09, 0), timed=True, planted=True),
    7: Stop("davola", "Davola delivers the entire opera on the toe of one red shoe", davola,
            clown_kick, rest=(0, 150, 0), fill=1.35, enter="stand", when=.14, timed=True, planted=True),
    8: Stop("lobster", "The lobster in a chef's hat carves a single pat of butter.", lobster,
            carve_butter, fill=1.70, enter="stand", when=.52, timed=True, planted=True),
    9: Stop("plate", "The motor vehicle office presents Kramer with his official vanity plate.", plate,
            lambda out, after: {"body": turn(0, 148 * (1 - out), 0)}, rest=(-58, 0, 0), fill=1.4, enter="stand", when=.40, offset=(0, .13, 0)),
    10: Stop("driving-range", "One golfer drives a ball straight at the enemy.", golfer,
             drive, rest=(69, 180, 0), fill=.78, enter="stand", when=.62, offset=(0, 0, -.20), camera_pivot_x=-2.5, timed=True, planted=True),
    11: Stop("bear-grylls", "Bear Grylls raises a specimen cup marked URINE and takes one drink.",
             bear_grylls, drink_sample, fill=.63, enter="stand", when=.66, timed=True, focus=(0, .41, -.14)),
    12: Stop("kool-aid-man", "Kool-Aid Man bursts through a brick wall.", kool_aid_man,
             wall_burst, fill=1.38, enter="stand", when=.55, offset=(.22, .065, 0), timed=True, planted=True),
    13: Stop("delorean-toyota", "The used Corolla lands roof-first and the dealer offers it AS IS.", used_toyota,
             toyota_drop, rest=(0, 18, 0), fill=1.76, enter="stand", when=.69, offset=(.16, .12, .05), timed=True, planted=True),
    14: Stop("seagal", "Steven Seagal takes the last shot from a folding lawn chair.", seagal,
             last_shot, fill=.80, enter="stand", when=.89, offset=(0, .07, 0), timed=True, planted=True),
}


# -- one stop on its knight ----------------------------------------------------------------------

# Frames with the defining prop in view, away from moving costume surfaces.
PAINT_FRAMES = {3: 48, 4: 23, 5: COP_FIRE, 6: 29, 7: 8, 8: 36, 10: 58, 11: 32, 12: 45, 13: 60, 14: 89}
POLISHED = {
    4: ((224, 226, 218), (133, 152, 170), (239, 181, 57)),
    5: ((140, 167, 195), (186, 202, 218), (99, 113, 132)),
    6: ((251, 151, 112), (255, 185, 55)),
    8: (SHELL, SHELL_LIGHT, (176, 192, 204)),
    11: ((176, 214, 216), (226, 245, 237), (255, 209, 62)),
    12: ((248, 38, 49), (153, 218, 228), (224, 250, 245)),
    13: ((85, 125, 153), (180, 188, 190), (224, 192, 143)),
    14: ((31, 49, 63), (174, 190, 187), (105, 119, 133)),
}


def plan(knight: int) -> dict:
    stop = STOPS[knight]
    file = f"KNIGHT{knight}.LZS"
    ff7, _ = kit.creature(file)
    st = rb.stance(ff7)
    body, parts = stop.make()
    if knight != 9:
        # Part rotations are relative to the performer's chest. Root rotations here
        # compensate for the knight camera roll and do not describe the studio light.
        pose = dict(stop.act(PAINT_FRAMES[knight]))
        pose.pop("body", None)
        rb.paint_figure(body, parts, pose, polished=POLISHED.get(knight, ()), unlit=("flash", "spark", "ball"))

    lo, hi = body.pos.reshape(-1, 3).min(0), body.pos.reshape(-1, 3).max(0)
    for soup, hinge in parts.values():
        p = soup.pos.reshape(-1, 3) + hinge
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
    mid = (lo + hi) / 2 + np.array(stop.focus) * (hi - lo).max()
    k = st["side"] * stop.fill / float((hi - lo).max())
    carrier = next(i for i, b in enumerate(ff7.skeleton.bones) if i and b.parent == 0)
    joints = {name: (hinge - mid) * k for name, (_, hinge) in parts.items()}
    if joints:
        hung = rb.hang(ff7, carrier, joints)
    else:                                              # nothing hinged: the carrying bone keeps FF7's length, straight up
        hung = {"end": np.array([0.0, abs(ff7.skeleton.bones[carrier].length), 0.0]), "parts": {}}
    missing = set(joints) - set(hung["parts"])
    if missing:
        raise ValueError(f"{file}: no bone reaches {sorted(missing)} of the {stop.name}")
    end = hung["end"]
    human = {"body": Part(None, (0, 0, 0))}
    carry = {carrier: ("body", tuple(end / np.linalg.norm(end)))}
    aim, lengths = {}, {carrier: -int(round(float(np.linalg.norm(end))))}
    for name, (a, kid, ln) in hung["parts"].items():
        human[name] = Part("body", tuple(joints[name]))
        aim[a] = ("body", tuple(joints[name]))
        lengths[a] = ln
        carry[kid] = (name, DOWN)
    meshes = {"body": body.moved(-mid).scaled(k), **{name: soup.scaled(k) for name, (soup, _) in parts.items()}}
    # The close camera follows the knight's origin. Sliding every mesh along the common
    # hinge axis moves the camera pivot without separating the club from the golfer.
    pivot = np.array([stop.camera_pivot_x * st["side"] * stop.fill, 0.0, 0.0])
    if stop.camera_pivot_x:
        meshes = {name: mesh.moved(pivot) for name, mesh in meshes.items()}
    return {"file": file, "knight": knight, "stop": stop, "ff7": ff7, "scale": k, "stance": st, "human": kit.Human(human), "meshes": meshes,
            "size": (hi - lo) * k, "bind": kit.Binding(carry=carry, aim=aim, lengths=lengths),
            "hung": {n: [a, kid] for n, (a, kid, _) in hung["parts"].items()}}


def beats(p: dict) -> dict:
    return rb.beats(p["stance"]["frames"], p["stop"].when or rb.STOPS[p["knight"]])


def performance(p: dict):
    stop, mid, frames = p["stop"], p["stance"]["middle"], p["stance"]["frames"]
    bt = beats(p)
    brake, hit, shut = bt["brake"], bt["hit"], bt["shut"]
    far = float(max(p["size"])) * .9
    rest = turn(*stop.rest)

    def at(f: int):
        t_in = min(f / brake, 1.0)
        coming = (1 - t_in) ** 2
        out = kit.ease((f - brake) / max(hit - brake, 1))
        if not stop.stays and shut is not None:
            out *= 1 - kit.ease((f - shut) / 5)
        acts = stop.act(f) if stop.timed else stop.act(out, kit.ease((f - hit) / 14))
        pose = {"body": rest @ acts.get("body", np.eye(3))}
        for name in p["human"].parts:
            if name == "body":
                continue
            pose[name] = acts.get(name, np.eye(3))
        move = np.zeros(3)
        if stop.enter == "roll":
            move = rest @ np.array([0.0, 0.0, -far * coming])
        elif stop.enter == "drop":
            move = np.array([0.0, far * coming, 0.0])
        bump = math.exp(-((f - hit) / 2.5) ** 2) * .04 * float(max(p["size"]))                 # the blow: a jolt
        move = move + rest @ ((np.asarray(acts.get("shift", (0, 0, 0)), float) + stop.offset) * float(max(p["size"])))
        if stop.planted:
            return pose, mid[hit] + move
        return pose, mid[f] + move + [0.0, -bump, 0.0]
    return at


def build_one(knight: int, out: Path) -> dict:
    if knight not in STOPS:
        return rb.build_one(f"KNIGHT{knight}.LZS", out)                  # not rebuilt yet (or stop 1): the bus
    p = plan(knight)
    frames = p["stance"]["frames"]
    return kit.build(p["file"], p["human"], p["bind"], p["meshes"], {0: (performance(p), frames)}, out,
                     {"recipe": "mod/graphics/source/models/reality_tour.py", "cameo": "Reality Tour", "stop": knight - 1, "what": p["stop"].name,
                      "scale": round(p["scale"], 3), "hung": p["hung"], "beats": beats(p)})


def build(out: Path = OUT, knights=range(2, 15)) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if 10 in knights:
        (out / "golf-ball.mesh").write_bytes(kit.to_mesh(golf_ball().scaled(870), kit.FLIP).encode())
    return {n: build_one(n, out / f"KNIGHT{n}.glb") for n in knights}


REVIEW_POSES = {
    3: ([28, 42, 48, 57], "present, draw back, point, release"),
    4: ([7, 24, 36, 44], "guitar, cockpit, brace, impact"),
    5: ([17, 39, COP_FIRE, 58], "draw, aim low, fire, bearings fly"),
    6: ([16, 24, 29, 40], "chew, look up, eyes pop, hold"),
    7: ([3, 7, 17, 33], "gather, kick, recover, bow"),
    8: ([17, 24, 29, 36], "lift, pin, wind up, slice"),
    10: ([36, 51, 58, 66], "address, backswing, contact, finish"),
    11: ([32, 39, 46, 57], "cup, lift, drink, lower"),
    12: ([32, 37, 41, 50], "brace, break through, skid, settle"),
    13: ([39, 48, 51, 60], "drop, impact, bounce, AS IS"),
    14: ([47, 77, 90, 93], "glint, settle the aim, shot, recoil"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the results (default: mod/summons/reality-tour)")
    ap.add_argument("--only", nargs="*", type=int, help="knight numbers (2-14; default all)")
    ap.add_argument("--sheet", action="store_true", help="also write a preview sheet of each one built")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/knights/)")
    a = ap.parse_args()
    out = a.out or OUT
    knights = a.only or list(range(2, 15))
    for n, rep in build(out, knights).items():
        glb = out / f"KNIGHT{n}.glb"
        chk = kit.check(f"KNIGHT{n}.LZS", glb)
        print(f"stop {n - 1:2d} KNIGHT{n}", rep.get("what", "bus"), "scale", rep["scale"], "triangles", rep["triangles"], "bytes", rep["bytes"],
              "hung", rep["hung"], "beats", rep["beats"], "miss", rep["clips"]["anim00"].get("worst_miss"), "budget", chk["budget"][:1],
              "problems", chk["problems"])
        bt = rep["beats"]
        usual = [max(bt["brake"] - 8, 0), bt["hit"], min(bt["hit"] + 8, rep["clips"]["anim00"]["frames"] - 1)]
        shown, sequence = REVIEW_POSES.get(n, (usual, "before, at the blow, after"))
        if a.sheet:
            kit.preview(glb, glb.with_name(f"KNIGHT{n}-sheet.png"), "anim00", shown, yaws=(0, 45, 90, 180, 270), size=(280, 250), close=True,
                        title=f"stop {n - 1}: {rep.get('what', 'bus')} (KNIGHT{n})")
        if a.cards and n in STOPS:                     # at most 1600 px
            kit.preview(glb, CARDS / f"stop-{n - 1:02d}-{STOPS[n].name}.png", "anim00", shown, yaws=(0, 45, 90, 180, 270), size=(300, 240), close=True,
                        title=f"Reality Tour, stop {n - 1}: {STOPS[n].what} ({sequence})")


if __name__ == "__main__":
    main()

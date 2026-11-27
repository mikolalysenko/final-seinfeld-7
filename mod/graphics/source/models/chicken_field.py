"""The giant chicken on FF7's field chocobos (T564): docs/AIR_BUD.md "The chickens".

    uv run python mod/graphics/source/models/chicken_field.py            # out/<branch>/models/chicken-field-CHOCOBO-<rev>.glb
    uv run fs7 model intake <that glb> --as chicken/field/CHOCOBO          # into all 18 map copies
    uv run python mod/graphics/source/models/chicken_field.py --model CHOCOBO-FAT        # the Gold Saucer's mascot suit
    uv run python mod/graphics/source/models/chicken_field.py --model CHOCOBO-CARRIAGE   # the bird in the carriage's harness

The bird (CHOCOBO: FRCYO-05 and its 17 copies) is described here; the mascot and the carriage bird at
their functions below.

Every polygon is original geometry from geometry.py's helpers, authored in FF7's frame at the chocobo's
rest pose (512 units per metre, Y down, the bird faces -Z) and put on the bone that carries the same
part of the chocobo, so FF7's clips (stand, walk, run, the stable's head bobs) play unchanged on FF7's
bone lengths:

* bone01 (body): a deep round barrel with a full breast; it swallows the chocobo's long thighs;
* bone04 (neck): a thick hackle cape from the shoulders up to the head, so the long neck reads short;
* bone05 (head): a small head, short yellow beak, red face, wattles and the eyes as geometry
  (face 0x21: the model has no FIELD.TDB eye polygons to keep);
* bone05 also carries the red single comb: the chocobo's crest bone (06) flops in the pecking clips;
* bone03/bone08 (wings): folded wings against the flanks with their primaries crossing under the tail;
* bone10 (tail): an upright fan with two arched sickles;
* legs: feathered drumsticks (12/21), yellow scaly shanks (13-14 / 22-23), three front toes and a short
  hind toe on the foot bones (15-19 / 24-28).

The body is white. The farm's pens light it buff (FARM's yellow header light on shared meshes, as they lit
FF7's chocobos one yellow); the stable's per-breed colour offsets were not seen on white (T574).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fs7 import config, intake  # noqa: E402
from fs7.preview import rigs  # noqa: E402
from fs7.tasks import channel  # noqa: E402
from geometry import crest, feather, loft, oval, taper  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--revision', default='r01')
parser.add_argument('--model', choices=('CHOCOBO', 'CHOCOBO-FAT', 'CHOCOBO-CARRIAGE'), default='CHOCOBO')
parser.add_argument('--out', help='the glb to write (default out/<branch>/models/chicken-field-<model>-<rev>.glb)')
args = parser.parse_args()

ref = intake.load_reference(intake.resolve(f'chicken/field/{args.model}'), log=lambda *a: None)
mats = ref.original.poses(0)[0]
j = mats[:, :3, 3]
parts, used, tally = [], set(), {}

WHITE = (238, 236, 228)
SHADE = (214, 210, 200)        # under the breast and the wing coverts
CREAM = (246, 243, 232)        # hackles catch the light
RED = (212, 34, 30)
GOLD = (236, 182, 52)
HORN = (205, 150, 44)          # beak ridge, toenails
DARK = (26, 22, 18)
IRIS = (224, 118, 24)


def emit(b, tris, rgb):
    t = np.asarray(tris, float)
    if not len(t):
        return
    t = t[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-7]
    inv = np.linalg.inv(mats[b])
    local = (t @ inv[:3, :3].T + inv[:3, 3]) @ rigs.C.T / 512
    world = local @ ref.bones[b][:3, :3].T + ref.bones[b][:3, 3]
    norm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1e-12)
    light = np.array([.35, -.8, -.5])
    light /= np.linalg.norm(light)
    colour = np.repeat(((.86 + .14 * np.maximum(0, norm @ light))[:, None] * rgb)[:, None, :], 3, axis=1)
    parts.append(intake.Part(b, world, np.clip(colour, 0, 255), None, 'vertex colour'))
    used.add(b)
    tally[b] = tally.get(b, 0) + len(t)


def bird():
    """FRCYO-05: the stable, pen and riding bird (29 bones)."""
    # Body: a round barrel, rump up, a full breast pushed forward; its belly swallows the chocobo's thighs.
    emit(1, oval([0, -700, 100], [500, 490, 700], (10, 0, 0), n=8, rings=6), WHITE)
    emit(1, oval([0, -660, -160], [420, 410, 320], n=6, rings=4), SHADE)

    # Neck (bone04): a hackle mantle, as wide as the shoulders, tapering into the head; long hackles over it.
    emit(4, loft([[0, -820, -150], [0, -1060, -140]], [(190, 170), (80, 84)], [1, 0, 0], [0, 0, 1], 6), CREAM)
    for side in (-1, 1):
        for k in range(2):
            emit(4, feather([side * (45 + 35 * k), -1020 + 45 * k, -95 + 20 * k],
                            [side * (130 + 40 * k), -800 + 20 * k, -40 + 70 * k], 55, normal=(side, 0, .3)), CREAM)

    # Head (bone05): small and round, a short hooked beak, the red face, wattles, a white earlobe, and the
    # single comb (on the head, not on the chocobo's crest bone: the crest flops in the pecking clips).
    emit(5, oval([0, -1135, -170], [138, 150, 190], n=6, rings=4), WHITE)
    emit(5, taper([0, -1128, -248], [0, -1100, -326], [24, 2], 4), GOLD)
    for side in (-1, 1):
        emit(5, oval([side * 56, -1138, -205], [14, 70, 80], n=4, rings=3), RED)          # bare red face
        emit(5, oval([side * 64, -1150, -210], [8, 26, 26], n=4, rings=3), IRIS)
        emit(5, oval([side * 69, -1150, -212], [5, 12, 12], n=4, rings=3), DARK)
        emit(5, oval([side * 15, -1045, -240], [24, 90, 46], n=4, rings=3), RED)          # wattle
    emit(5, crest([[0, -1195, -165], [0, -1200, -262], [0, -1282, -258], [0, -1252, -222], [0, -1330, -180],
                   [0, -1262, -140], [0, -1310, -95], [0, -1200, -70]], 18), RED)
    emit(6, taper(j[6] + [0, 40, 0], j[6] + [0, 30, 0], [3, 0], 3), RED)                 # hidden in the head

    # Wings: folded high on the flanks, the primaries crossing back under the tail.
    for b, side in ((3, 1), (8, -1)):
        emit(b, oval([side * 248, -790, 70], [72, 240, 400], (-10, 0, 0), n=5, rings=4), SHADE)
        emit(b, feather([side * 240, -760, 220], [side * 190, -820, 440], 55, normal=(side, 0, 0)), WHITE)

    # Tail (bone10): a broad upright fan tipped back, two arched sickles over it.
    emit(10, oval([0, -960, 440], [130, 340, 260], (35, 0, 0), n=6, rings=4), WHITE)
    for side in (-1, 1):
        a = np.array([side * 30, -930, 420])
        mid = np.array([side * 38, -1190, 570])
        tip = np.array([side * 42, -1010, 740])
        emit(10, feather(a, mid, 46, normal=(side, 0, 0)), CREAM)
        emit(10, feather(mid, tip, 40, normal=(side, 0, 0)), CREAM)

    # Legs: feathered drumsticks, yellow scaly shanks, three front toes and a short hind toe.
    for thigh, hock, shank, hind, outer, otip, inner, itip, side in (
            (12, 13, 14, 15, 16, 17, 18, 19, 1), (21, 22, 23, 24, 25, 26, 27, 28, -1)):
        emit(thigh, oval((j[thigh] + j[hock]) / 2 + [side * 15, 20, 0], [160, 250, 180], n=5, rings=4), WHITE)
        emit(hock, taper(j[hock] + [0, -30, 0], j[shank], [34, 30], 3), GOLD)
        emit(shank, taper(j[shank], j[outer] + [0, -12, 0], [30, 22], 4), GOLD)
        ankle = j[outer]
        emit(hind, taper(ankle + [0, 20, 10], ankle + [side * -10, 72, 120], [13, 0], 3), GOLD)
        emit(outer, taper(ankle + [0, 25, 0], j[otip] + [0, 30, 0], [14, 10], 3), GOLD)
        emit(otip, taper(j[otip] + [0, 30, 0], j[otip] + [side * 40, 80, -95], [10, 0], 3), HORN)
        emit(inner, taper(ankle + [0, 25, 0], ankle + [0, 72, -190], [15, 9], 3), GOLD)     # middle toe
        emit(itip, taper(j[itip] + [0, 25, 10], j[itip] + [side * -30, 108, -150], [11, 0], 3), GOLD)


def mascot():
    """GLDST-13, GAMES-12/13, JET-12: the Gold Saucer's fat mascot suit (16 bones), a fat hen now.

    bone07 the round body and the tail, bone08 the cream bib, bone09 the big head (cartoon eyes as
    geometry, the beak, comb and wattles), bone12/15 the wings, bone03/06 the feet. Kept near FF7's
    299 polygons: GAMES has two of them and little RAM to spare."""
    emit(7, oval([0, -390, 40], [690, 760, 630], n=8, rings=6), WHITE)
    for x in (-60, 0, 60):
        emit(7, feather([x * .5, -380, 290], [x * 1.4, -640, 470], 60, normal=(1, 0, 0)), CREAM)
    emit(8, oval([0, -540, -210], [420, 340, 160], n=6, rings=4), CREAM)               # the bib
    emit(9, oval([0, -790, 0], [440, 420, 420], n=8, rings=5), WHITE)
    emit(9, taper([0, -770, -180], [0, -742, -320], [56, 0], 4), GOLD)
    for side in (-1, 1):
        emit(9, oval([side * 100, -850, -168], [26, 86, 56], n=4, rings=3), DARK)         # cartoon eye
        emit(9, oval([side * 26, -682, -172], [40, 110, 60], n=4, rings=3), RED)          # wattle
    emit(9, crest([[0, -975, 0], [0, -975, -150], [0, -1080, -140], [0, -1050, -80], [0, -1150, -20],
                   [0, -1060, 40], [0, -1110, 110], [0, -975, 120]], 26), RED)
    for b, side in ((12, 1), (15, -1)):
        emit(b, oval([side * 320, -450, 30], [100, 330, 320], (0, 0, side * 15), n=6, rings=4), WHITE)
    for b, x in ((3, 98), (6, -98)):
        ankle = np.array([x, -36, 32])
        emit(b, taper(ankle + [0, -110, 0], ankle, [30, 26], 4), GOLD)
        for d in ((-90, -190), (0, -230), (90, -190), (0, 130)):
            emit(b, taper(ankle + [0, 10, 0], ankle + [d[0], 30, d[1]], [16, 0], 3), GOLD)


def carriage():
    """MDS6_2-02, DESERT1-03, JAIL3-04: the bird in the carriage's harness (bones 2-16; the wagon, its
    wheels and the driver on bones 17-19 keep FF7's polygons: intake leaves a bone it gets nothing for).

    bone02 the body with the folded wings and the tail (the chocobo had no wing or tail bones here),
    bone15 the neck, bone16 the head and comb, 04-08 / 10-14 the legs. Kept inside FF7's 244-polygon
    bird budget so intake doesn't need to decimate the body."""
    emit(2, oval([0, -930, -2690], [640, 600, 900], (10, 0, 0), n=7, rings=5), WHITE)
    emit(2, oval([0, -880, -3010], [520, 520, 420], n=5, rings=3), SHADE)
    for side in (-1, 1):
        emit(2, oval([side * 320, -1000, -2650], [90, 360, 560], (-10, 0, 0), n=5, rings=3), SHADE)
    emit(2, oval([0, -1240, -2230], [180, 480, 340], (35, 0, 0), n=5, rings=3), WHITE)
    for side in (-1, 1):
        a, mid, tip = (np.array(v) for v in ([side * 40, -1200, -2260], [side * 50, -1560, -2050],
                                             [side * 56, -1300, -1820]))
        emit(2, feather(a, mid, 64, normal=(side, 0, 0)), CREAM)
        emit(2, feather(mid, tip, 56, normal=(side, 0, 0)), CREAM)
    emit(15, loft([[0, -1080, -3080], [0, -1500, -3060]], [(260, 230), (115, 120)], [1, 0, 0], [0, 0, 1], 5), CREAM)
    for side in (-1, 1):
        emit(15, feather([side * 70, -1450, -3020], [side * 200, -1110, -2960], 80, normal=(side, 0, .3)), CREAM)
    emit(16, oval([0, -1600, -3110], [220, 240, 300], n=6, rings=4), WHITE)
    emit(16, taper([0, -1590, -3245], [0, -1548, -3370], [38, 0], 4), GOLD)
    for side in (-1, 1):
        emit(16, oval([side * 90, -1605, -3160], [20, 110, 125], n=4, rings=3), RED)
        emit(16, oval([side * 103, -1625, -3168], [12, 40, 40], n=4, rings=3), IRIS)
        emit(16, oval([side * 110, -1625, -3172], [8, 19, 19], n=4, rings=3), DARK)
        emit(16, oval([side * 24, -1455, -3225], [38, 145, 72], n=4, rings=3), RED)
    emit(16, crest([[0, -1700, -3110], [0, -1708, -3255], [0, -1835, -3245], [0, -1790, -3190], [0, -1910, -3125],
                    [0, -1805, -3065], [0, -1880, -2995], [0, -1708, -2960]], 28), RED)
    for thigh, knee, shank, foot, hind, side in ((4, 5, 6, 7, 8, 1), (10, 11, 12, 13, 14, -1)):
        emit(thigh, oval((j[thigh] + j[knee]) / 2 + [side * 10, 30, 40], [220, 330, 260], n=5, rings=3), WHITE)
        emit(knee, taper(j[knee], j[shank], [46, 40], 3), GOLD)
        emit(shank, taper(j[shank], j[foot] + [0, -20, 0], [40, 32], 3), GOLD)
        ankle = j[foot]
        for dx in (-90, 0, 90):
            emit(foot, taper(ankle + [0, 30, 0], [ankle[0] + dx * side, -8, ankle[2] - 330 + abs(dx)], [22, 0], 3), GOLD)
        emit(hind, taper(j[hind] + [0, 30, 0], [j[hind][0], -8, j[hind][2] + 170], [18, 0], 3), GOLD)


KEPT = {'CHOCOBO-CARRIAGE': {17, 18, 19}}     # bones whose FF7 geometry stays (the carriage's wagon)
MODELS = {'CHOCOBO': bird, 'CHOCOBO-FAT': mascot, 'CHOCOBO-CARRIAGE': carriage}
MODELS[args.model]()
missing = sorted(ref.meshed - used - KEPT.get(args.model, set()))
assert not missing, f'bones FF7 meshes that got no geometry: {missing}'
out = Path(args.out) if args.out else config.OUT / channel() / 'models' / f'chicken-field-{args.model}-{args.revision}.glb'
out.parent.mkdir(parents=True, exist_ok=True)
intake.write_gltf(ref, parts, out, None, {'author': 'claude-airbud-chickens3d', 'status': 'WIP', 'concept': 'CA-29-chicken',
                                         'source': f'original chicken surfaces on the field chocobo {args.model} (T564)'},
                  keep_bones=KEPT.get(args.model))
print('triangles', sum(len(p.pos) for p in parts), 'parts', len(used), 'file', out)
print('per bone', dict(sorted(tally.items())))

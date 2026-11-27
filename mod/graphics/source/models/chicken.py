"""The giant chicken on FF7's battle chocobo (ENEMY339 and its 13 copies, T564): docs/AIR_BUD.md "The chickens".

    uv run python mod/graphics/source/models/chicken.py            # out/<branch>/models/chicken-battle-ENEMY339-<rev>.glb
    uv run fs7 model intake <that glb> --as chicken/battle/ENEMY339

The wild chicken of the world map's tracks: the catchable Chocobo, nine enemy ids whose fourteen model files
(ENEMY339-352) are byte for byte the same; the build reads mod/models/battle/ENEMY339 and the other
thirteen are links to it. Every polygon is original geometry from geometry.py's helpers, authored in FF7's
frame at the chocobo's rest pose (512 units per metre, Y down, the bird faces -Z), on the bone that carries
the same part of the chocobo, so its 26 clips play unchanged on FF7's bone lengths:

* bone01 / bone03 (rump / breast): one round barrel in two halves, as the chocobo's body bends;
* bone06 (neck): a thick hackle mantle; bone07 (head): a small head, short beak, red face, the eyes as
  geometry (the model has no texture page: no engine eye polygons to keep), wattles and the single comb;
  bone08 (the chocobo's crest) keeps a small rear point of the comb;
* bone05 / bone10 (wings): folded against the flanks, the primaries crossing under the tail;
* bone02 (tail): an upright fan with two arched sickles;
* legs: feathered drumsticks (12/22), yellow scaly shanks (13/23), the foot with the middle toe (14/24),
  the inner and outer toes (16, 18 / 26, 28) and a short hind toe (20/30).

Colours are flat base colours: intake bakes FF7's battle shading into the corners (intake.bake_light).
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
parser.add_argument('--out', help='the glb to write (default out/<branch>/models/chicken-battle-ENEMY339-<rev>.glb)')
args = parser.parse_args()

ref = intake.load_reference(intake.resolve('chicken/battle/ENEMY339'), log=lambda *a: None)
mats = ref.original.poses(0)[0]
j = mats[:, :3, 3]
parts, used, tally = [], set(), {}

WHITE = (240, 238, 230)
SHADE = (220, 216, 206)
CREAM = (248, 245, 234)
RED = (214, 32, 28)
GOLD = (238, 184, 50)
HORN = (206, 148, 42)
DARK = (24, 20, 16)
IRIS = (228, 120, 22)


def emit(b, tris, rgb):
    t = np.asarray(tris, float)
    if not len(t):
        return
    t = t[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-7]
    inv = np.linalg.inv(mats[b])
    local = (t @ inv[:3, :3].T + inv[:3, 3]) @ rigs.C.T / 512
    world = local @ ref.bones[b][:3, :3].T + ref.bones[b][:3, 3]
    colour = np.broadcast_to(np.asarray(rgb, float), (len(t), 3, 3)).copy()
    parts.append(intake.Part(b, world, colour, None, 'ff7_color'))
    used.add(b)
    tally[b] = tally.get(b, 0) + len(t)


# Body: rump (bone01) and breast (bone03), one round barrel when they meet; the belly hides the thighs.
emit(1, oval([0, -585, 110], [450, 430, 540], (12, 0, 0), n=8, rings=5), WHITE)
emit(3, oval([0, -560, -150], [440, 430, 440], (-8, 0, 0), n=8, rings=5), WHITE)
emit(3, oval([0, -505, -255], [330, 300, 230], n=6, rings=4), SHADE)

# Neck (bone06): a hackle mantle, as wide as the shoulders, tapering into the head; long hackles over it.
emit(6, loft([[0, -650, -200], [0, -915, -120]], [(180, 160), (78, 82)], [1, 0, 0], [0, 0, 1], 6), CREAM)
for side in (-1, 1):
    for k in range(2):
        emit(6, feather([side * (40 + 40 * k), -880 + 50 * k, -70 + 20 * k],
                        [side * (120 + 50 * k), -650 + 30 * k, -40 + 80 * k], 56, normal=(side, 0, .3)), CREAM)

# Head (bone07): small and round, a short hooked beak, the red face, the eye, wattles and the comb.
emit(7, oval([0, -995, -150], [134, 144, 180], n=8, rings=5), WHITE)
emit(7, taper([0, -990, -228], [0, -962, -306], [24, 0], 4), GOLD)
emit(7, feather([0, -1005, -226], [0, -972, -298], 10, normal=(0, -1, -.4)), HORN)
for side in (-1, 1):
    emit(7, oval([side * 54, -998, -185], [14, 70, 78], n=4, rings=3), RED)          # bare red face
    emit(7, oval([side * 62, -1010, -190], [8, 28, 28], n=4, rings=3), IRIS)
    emit(7, oval([side * 67, -1010, -193], [5, 13, 13], n=4, rings=3), DARK)
    emit(7, oval([side * 14, -905, -222], [24, 90, 46], n=5, rings=3), RED)           # wattle
emit(7, crest([[0, -1057, -150], [0, -1062, -246], [0, -1146, -240], [0, -1114, -205], [0, -1190, -170],
               [0, -1118, -132], [0, -1164, -86], [0, -1062, -66]], 18), RED)
emit(8, crest([[0, -1050, -40], [0, -1060, -66], [0, -1112, -36], [0, -1060, 0]], 14), RED)   # the comb's blade

# Wings: folded high on the flanks, the primaries crossing back under the tail.
for b, side in ((5, 1), (10, -1)):
    emit(b, oval([side * 232, -615, 70], [74, 230, 390], (-10, 0, 0), n=6, rings=4), SHADE)
    for k in range(2):
        emit(b, feather([side * (224 - 10 * k), -585 + 30 * k, 200], [side * (180 - 12 * k), -640 + 40 * k, 410],
                        48, normal=(side, 0, 0)), WHITE)

# Tail (bone02): a broad upright fan tipped back, two arched sickles over it.
emit(2, oval([0, -800, 320], [130, 340, 250], (35, 0, 0), n=6, rings=4), WHITE)
for x in (-30, 30):
    emit(2, feather([x * .5, -760, 300], [x * 1.3, -1010, 440], 40, normal=(1, 0, 0)), WHITE)
for side in (-1, 1):
    a = np.array([side * 28, -780, 300])
    mid = np.array([side * 36, -1050, 460])
    tip = np.array([side * 40, -860, 640])
    emit(2, feather(a, mid, 44, normal=(side, 0, 0)), CREAM)
    emit(2, feather(mid, tip, 38, normal=(side, 0, 0)), CREAM)

# Legs: feathered drumsticks, yellow scaly shanks, three front toes and a short hind toe.
for thigh, shank, foot, inner, outer, hind, side in ((12, 13, 14, 16, 18, 20, 1), (22, 23, 24, 26, 28, 30, -1)):
    emit(thigh, oval((j[thigh] + j[shank]) / 2 + [side * 12, 10, 0], [150, 260, 170], n=6, rings=4), WHITE)
    emit(shank, taper(j[shank] + [0, -40, 0], j[foot] + [0, -10, 0], [30, 22], 5), GOLD)
    ankle = j[foot]
    toe = j[inner] - ankle
    fwd = np.array([toe[0] * .25, 0, toe[2]]) / max(np.hypot(toe[0] * .25, toe[2]), 1)
    emit(foot, oval(ankle + [0, 40, 0], [52, 40, 52], n=5, rings=3), GOLD)
    emit(foot, taper(ankle + [0, 55, 0], ankle + [0, 70, 0] + fwd * 200, [13, 0], 4), GOLD)       # middle toe
    for b in (inner, outer):
        tip = j[b] + (j[b] - ankle) * .9
        emit(b, taper(j[b] + [0, 10, 0], [tip[0], -6, tip[2]], [12, 0], 4), GOLD)
    emit(hind, taper(j[hind] + [0, 10, 0], j[hind] + (j[hind] - ankle) * .4 + [0, 25, 0], [11, 0], 4), GOLD)

missing = sorted(ref.meshed - used)
assert not missing, f'bones FF7 meshes that got no geometry: {missing}'
out = Path(args.out) if args.out else config.OUT / channel() / 'models' / f'chicken-battle-ENEMY339-{args.revision}.glb'
out.parent.mkdir(parents=True, exist_ok=True)
intake.write_gltf(ref, parts, out, None, {'author': 'claude-airbud-chickens3d', 'status': 'WIP', 'concept': 'CA-29-chicken',
                                         'source': 'original chicken surfaces on the battle chocobo (T564)'})
print('triangles', sum(len(p.pos) for p in parts), 'parts', len(used), 'file', out)
print('per bone', dict(sorted(tally.items())))

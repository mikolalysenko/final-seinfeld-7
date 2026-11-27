"""The Reality Tour bus for Knights of the Round (T250).

    uv run python mod/graphics/source/models/reality_bus.py            # mod/summons/reality-tour/: KNIGHT2..14.glb
    uv run python mod/graphics/source/models/reality_bus.py --out DIR --sheet
    uv run python mod/graphics/source/models/reality_bus.py --cards    # and the review cards

Mikola, 2026-11-11: "reality tour needs a bus and then the enemies should be stops"; "so the
aura background should be a scrolling tunnel not a cylinder and there should be a big bus".

FF7's Knights of the Round is thirteen knights, one file each (KNIGHT2-14.LZS: a skeleton
and one clip), who arrive one after another and strike. Here every one of the thirteen is
the same thing: Kramer's tour bus, an old yellow school bus, big in frame. Each knight's
strike is the next stop on the tour and the enemy is the stop: the bus comes in where the
knight was, brakes hard (the nose dips, the tail comes up), and as the knight's blow lands
its red stop arm snaps out and its door folds open at the enemy. Nobody gets off. The door
shuts and it pulls away. The thirteenth knight is a giant; so is the thirteenth bus.

The current tour installs this bus at the first stop and uses FF7's original backgrounds.

Built by cameo_kit.py on each knight's skeleton. Nothing here comes from the disc but the
skeletons the bus is hung on (their trees, bone counts and clip lengths stay FF7's: the
overlay's code reads them): the bus is facets. There are no show stills of the bus on the NAS
($FS7_WORK/art-ref has no folder for it), so it is the brief's bus (CA-61-reality-tour: cream with red stripes, a megaphone horn on the roof) on the
basics of an old school bus.

* the bus: a cabin, a hood, wheels, a windscreen and a row of windows each side, the dark
  bands a school bus has, lamps, a destination board; as long as the knight it replaces is
  big (LENGTH times the knight's largest side), its middle where the knight's middle is, frame
  by frame (the effect's cameras are aimed at the knight), facing the way the knight faced.
* the stop arm: a red octagon with a white rim on the driver's side, on a bone of its own
  reached from the body by one bare bone; flat against the bus until it stops, then out square.
* the door: two dark leaves on the kerb side over a dark doorway, on a bone of its own the same
  way; it folds open at the stop.
* clip (one per knight, FF7's length): STOPS is where in its clip each knight's blow lands
  (measured in game, docs/SUMMONS.md). The bus runs in from behind and has braked just before
  it; the arm and the door are out as it lands; they close again and the bus pulls out forward
  if the clip has the time left.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
from cameo_kit import DOWN, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FILES = [f"KNIGHT{i}.LZS" for i in range(2, 15)]
OUT = ROOT / "mod" / "summons" / "reality-tour"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "knights"

# stored colours, sRGB (the battle engine's light lifts them). The livery is the brief's (CA-61-reality-tour):
# cream with red stripes
CREAM, CREAM_DARK, STRIPE, BAND = (216, 198, 148), (171, 154, 115), (215, 39, 32), (26, 24, 24)
GLASS, GLASS_LIGHT, TYRE, HUB = (38, 52, 72), (74, 96, 124), (22, 22, 24), (120, 122, 128)
LAMP, TAIL, RED, RIM = (236, 226, 180), (176, 28, 24), (190, 26, 26), (224, 220, 208)
RIDER, HORN = (16, 18, 26), (132, 134, 140)
# the bus at scale 1 (units; X its left, Y up from the road, Z forward; the origin under the middle of the front axle line)
L0, L1, HOOD = -2300.0, 420.0, 940.0             # the cabin's back and front, the hood's front
HALF, FLOOR, ROOF, HOOD_TOP = 520.0, 250.0, 1330.0, 880.0
WHEEL_R, AXLES = 250.0, (560.0, -1550.0)
ARM_HINGE = (HALF + 4, 760.0, 230.0)             # the stop arm's hinge on the driver's side (the bus's left)
DOOR_Z = (80.0, 380.0)                           # the doorway on the kerb side
DOOR_HINGE = (-HALF - 4, FLOOR + 40, DOOR_Z[1])  # the door's hinge, at its front edge
MIDDLE = np.array([0.0, ROOF / 2, (L0 + HOOD) / 2])
LENGTH = 1.3                                     # the bus's length against the knight's largest side
RUN = 0.9                                        # how far behind its stop the bus starts, and how far on it pulls out (bus lengths)
DARK = (14, 14, 18)
# where in its clip each knight's blow lands (0-1): the damage's time between the clip's start and end, FF7's disc
STOPS = {2: .58, 3: .49, 4: .39, 5: .80, 6: .63, 7: .32, 8: .70, 9: .53, 10: .81, 11: .69, 12: .80, 13: .80, 14: .94}


def battle_paint(mesh: Soup, radius: float, strength: float = 1.0) -> Soup:
    """Paint a rigid part in its bind pose. Radius is in the sculpt's units."""
    from fs7.intake import LIGHT
    from surface_finish import corner_normals
    from vertex_ambient import obscurance

    # Give the occlusion rays the same bias on a human-sized prop and a 3,000-unit bus.
    points = mesh.pos.reshape(-1, 3)
    points = (points - points.min(0)) * (.10 / radius)
    normals = kit.OUTWARD * corner_normals(points, crease=52)
    key = np.maximum(0, normals @ kit.unit(LIGHT))
    bounce = np.maximum(0, normals @ kit.unit([-.8, .1, -.5]))
    contact = obscurance(points, normals, points.reshape(-1, 3, 3), radius=.10, samples=24)
    height = points[:, 1] / max(1e-6, points[:, 1].max())
    shade = (np.array([.58, .61, .68]) + key[:, None] * [.55, .49, .37]
             + bounce[:, None] * [.035, .055, .095] + (height[:, None] - .45) * .13)
    shade *= 1 - .40 * contact[:, None]
    colours = mesh.col * (1 + strength * (shade - 1)).reshape(mesh.col.shape)
    return Soup(mesh.pos, np.clip(colours, 0, 255))


def paint_figure(body, parts, pose, *, polished=(), unlit=()):
    """Bake one shared key and bounce across a performer in its readable pose.

    Positions and normals are measured in the same frame at every hinge. Contact
    shadows use only the part that carries them so a moving prop cannot leave a
    dark impression on a face. Geometry stays in its original bone space.
    """
    from fs7.intake import LIGHT
    from surface_finish import corner_normals
    from vertex_ambient import obscurance

    meshes = {"body": (body, np.zeros(3)), **parts}
    positions = {name: mesh.pos @ pose.get(name, np.eye(3)).T + pivot
                 for name, (mesh, pivot) in meshes.items() if name not in unlit}
    points = np.concatenate(list(positions.values())).reshape(-1, 3)
    lo, hi = points.min(0), points.max(0)
    scale = 2 / np.ptp(points, axis=0).max()
    key = kit.unit(LIGHT)
    half = kit.unit(key + kit.unit([.12, .18, 1.]))
    for name, xyz in positions.items():
        mesh, _ = meshes[name]
        local = (mesh.pos - mesh.pos.min((0, 1))) * scale
        local_normals = kit.OUTWARD * corner_normals(local.reshape(-1, 3), crease=51)
        occlusion = obscurance(local.reshape(-1, 3), local_normals, local, radius=.095, samples=24)
        normals = local_normals @ pose.get(name, np.eye(3)).T
        # Soft front fill keeps the eyes and the actor's hands clear at 320 x 240.
        diffuse = np.maximum(0, normals @ key)
        fill = np.maximum(0, normals @ kit.unit([-.72, .20, .65]))
        height = (xyz.reshape(-1, 3)[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-8)
        factor = ([.58, .62, .71] + diffuse[:, None] * [.56, .49, .38]
                  + fill[:, None] * [.105, .10, .085] + (height[:, None] - .39) * .17)
        rgb = mesh.col.reshape(-1, 3)
        lit = rgb * factor * (1 - .43 * occlusion[:, None])
        if polished:
            # Painted reflection on the designated lacquer, steel and glass swatches.
            shiny = np.zeros(len(rgb), bool)
            for swatch in polished:
                shiny |= np.max(abs(rgb - swatch), axis=1) < 1
            gloss = shiny * np.maximum(0, normals @ half)**10 * (1 - occlusion)
            lit += gloss[:, None] * [39, 43, 48]
        mesh.col = np.clip(lit.reshape(mesh.col.shape), 0, 255)
    return body, parts


def accent(frame, start, peak, end):
    """A posed anticipation or overshoot, eased in and out on the supplied frames."""
    return kit.ease((frame - start) / (peak - start)) - kit.ease((frame - peak) / (end - peak))


def pane(a, b, c, d, low, high, centre) -> Soup:
    """A quad a, b (its lower edge), c, d (its upper edge) shaded from `low` to `high`."""
    return kit.facets(kit.quad(a, b, c, d), [[low, low, high], [low, high, high]], centre)


def grid(us, vs, place, colour, centre) -> Soup:
    """A wall tiled from the cells of a grid: `place(u, v)` is a corner, `colour(i, j)` a cell's colour (or (low, high),
    shaded bottom to top; None: no polygon). Nothing lies on anything else, so the engine's depth sort has nothing to
    get wrong (a pane laid over one long side panel comes and goes as the camera turns)."""
    parts = []
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            c = colour(i, j)
            if c is None:
                continue
            low, high = c if isinstance(c[0], tuple) else (c, c)
            parts.append(pane(place(us[i], vs[j]), place(us[i + 1], vs[j]), place(us[i + 1], vs[j + 1]), place(us[i], vs[j + 1]),
                              low, high, centre))
    return Soup.join(parts)


def bus() -> Soup:
    """The cream tour bus with its roof horn, windows and twin red stripes."""
    parts = []
    glass, side_lit, top = (GLASS, GLASS_LIGHT), tuple(int(v * .92) for v in CREAM), CREAM
    ys = [FLOOR, 560, 600, 700, 740, 860, 1210, ROOF]
    rows = {1: STRIPE, 3: STRIPE}                                   # the two red stripes; row 5 is the windows
    mid = (0, 800, -900)
    for sx in (1, -1):
        zs = [L0, L0 + 110]
        while zs[-1] + 310 <= L1 - (440 if sx < 0 else 60):         # a pane and a pillar at a time; the kerb side keeps room for the door
            zs += [zs[-1] + 250, zs[-1] + 310]
        panes = len(zs) - 1
        zs += list(DOOR_Z) + [L1] if sx < 0 else [L1]
        riders = {i for i in range(1, panes, 2) if (i // 2 + (sx > 0)) % 3 != 1}      # which panes have somebody sitting behind them

        def cell(i, j, zs=zs, panes=panes, sx=sx, riders=riders):
            if sx < 0 and i == panes + 1 and j < 6:
                return DARK                                         # the doorway: the door's leaves stand in front of it
            if j in rows:
                return rows[j]
            if j == 5 and i % 2 == 1 and i < panes:
                return None if i in riders else glass
            return side_lit
        at = lambda z, y, sx=sx: (sx * HALF, y, z)                  # noqa: E731
        parts.append(grid(zs, ys, at, cell, mid))
        for i in riders:                                            # a passenger: head and shoulders, dark against the glass
            z0 = zs[i]
            parts.append(grid([z0, z0 + 45, z0 + 85, z0 + 165, z0 + 205, z0 + 250], [860, 925, 1075, 1210], at,
                              lambda a, b: RIDER if (b == 0 and 1 <= a <= 3) or (b == 1 and a == 2) else glass, mid))
    # the cabin's front above the hood: two windscreen panes beneath a cream brow
    front = lambda x, y: (x, y, L1)                                 # noqa: E731
    parts.append(grid([-HALF, -470, -20, 20, 470, HALF], [HOOD_TOP, 900, 1130, 1150], front,
                      lambda i, j: glass if j == 1 and i in (1, 3) else CREAM, mid))
    parts.append(grid([-HALF, HALF], [1150, ROOF], front, lambda i, j: CREAM, mid))
    for x0, x1 in ((-HALF, -HALF * .86), (HALF * .86, HALF)):
        parts.append(grid([x0, x1], [FLOOR, HOOD_TOP], front, lambda i, j: CREAM, (0, 600, -900)))
    # Rear window and two tail lamps.
    back = lambda x, y: (-x, y, L0)                                 # noqa: E731
    xs = [-HALF, -470, -330, 330, 470, HALF]
    parts.append(grid(xs, [FLOOR, 520, 600], back, lambda i, j: TAIL if j == 1 and i in (1, 3) else CREAM_DARK, mid))
    parts.append(grid([-HALF, HALF], [600, 880], back, lambda i, j: CREAM_DARK, mid))
    parts.append(grid(xs, [880, 920, 1200, ROOF], back, lambda i, j: GLASS if j == 1 and i in (1, 2, 3) else CREAM_DARK, mid))
    roof = lambda x, z: (-x, ROOF, z)                               # noqa: E731
    parts.append(grid([-HALF, HALF], [L0, L1], roof, lambda i, j: top, mid))
    parts.append(grid([-HALF, HALF], [L0, L1], lambda x, z: (x, FLOOR, z), lambda i, j: BAND, mid))
    # the megaphone horn on the roof, its bell forward
    # The bell has a rolled lip and a dark throat visible from the front camera.
    angles = np.arange(8) * math.tau / 8
    def horn_ring(z, r):
        y = ROOF + 95 + (z+260) * 15/320
        return np.column_stack([r*np.cos(angles), y+r*np.sin(angles), np.full(8, z)])

    back, mouth = horn_ring(-260, 29), horn_ring(60, 128)
    rim, throat = horn_ring(60, 106), horn_ring(-96, 30)
    for k in range(8):
        prev = k - 1
        parts.append(kit.facets(kit.quad(back[prev], back[k], mouth[k], mouth[prev]), HORN, (0, ROOF+100, -50)))
        parts.append(kit.facets(kit.quad(mouth[prev], mouth[k], rim[k], rim[prev]), HUB, (0, ROOF+100, -50)))
        outer = (mouth[k]+mouth[prev])/2
        parts.append(kit.facets(kit.quad(rim[prev], rim[k], throat[k], throat[prev]),
                                (79, 87, 100), (outer[0]*1.6, ROOF+110 + (outer[1]-ROOF-110)*1.6, -20)))
    for ring, z, colour in [(back, -100, BAND), (throat, -150, DARK)]:
        parts.append(kit.facets([(ring[0], ring[k], ring[k+1]) for k in range(1, 7)], colour, (0, ROOF+100, z)))
    parts.append(kit.box((-30, ROOF - 8, -200), (30, ROOF + 60, -120), BAND, lit=None))
    # the hood: sides, top, a front with the grille and the lamps in it
    hx = HALF * .86
    parts.append(grid([-hx, hx], [L1, HOOD], lambda x, z: (x, FLOOR, z), lambda i, j: BAND, (0, 600, 700)))
    for sx in (1, -1):
        parts.append(grid([L1, HOOD], [FLOOR, HOOD_TOP], lambda z, y, sx=sx: (sx * hx, y, z), lambda i, j: side_lit, (0, 600, 700)))
    parts.append(grid([-hx, hx], [L1, HOOD], lambda x, z: (x, HOOD_TOP, z), lambda i, j: top, (0, 600, 700)))
    parts.append(grid([-hx, -400, -280, 280, 400, hx], [FLOOR, 420, 520, 640, 720, HOOD_TOP], lambda x, y: (x, y, HOOD),
                      lambda i, j: BAND if i == 2 and j in (1, 2, 3) else (LAMP if i in (1, 3) and j == 2 else (STRIPE if j == 4 else CREAM)),
                      (0, 600, 700)))
    parts.append(kit.box((-HALF, FLOOR - 60, HOOD), (HALF, FLOOR + 60, HOOD + 70), BAND, lit=None))
    parts.append(kit.box((-HALF, FLOOR - 60, L0 - 60), (HALF, FLOOR + 60, L0), BAND, lit=None))
    # wheels: a tyre and a hub each
    for z in AXLES:
        for sx in (1, -1):
            x0, x1 = sx * (HALF - 150), sx * (HALF + 30)
            parts.append(kit.tube([(x0, WHEEL_R, z), (x1, WHEEL_R, z)], [WHEEL_R, WHEEL_R], TYRE, sides=8, lit=None))
            parts.append(kit.tube([(x1, WHEEL_R, z), (x1 + sx * 8, WHEEL_R, z)], [WHEEL_R * .45, WHEEL_R * .45], HUB, sides=6, lit=None))
    # Passenger silhouettes meet the pillars partway along a triangle edge.
    # Share those vertices before the bus rotates into integer bone space.
    from npc_native_faces import conform_edges
    shell = Soup.join(parts).scaled(1 / (HOOD - L0))
    conform_edges(shell)
    return shell.scaled(HOOD - L0)


def stop_arm() -> Soup:
    """The stop arm, from its hinge: folded, it lies back along the bus's side (-Z), the octagon's face outward (+X).
    Red with a white rim on both faces: the effect's cameras see either."""
    r, c = 300.0, np.array([10.0, 0.0, -350.0])
    ring = [np.array([0, r * math.sin(math.tau * (k + .5) / 8), r * math.cos(math.tau * (k + .5) / 8)]) for k in range(8)]
    parts = []
    for side in (1, -1):
        x = np.array([6.0 * side, 0, 0])
        pts = [c + p + x for p in ring]
        inner = [c + p * .78 + x for p in ring]
        tris, cols = [], []
        for k in range(1, 7):
            tris.append((inner[0], inner[k], inner[k + 1]))
            cols.append(RED)
        for k in range(8):
            j = (k + 1) % 8
            tris += kit.quad(pts[k], pts[j], inner[j], inner[k])
            cols += [RIM, RIM]
        parts.append(kit.facets(tris, cols, c - x * 40))
    width = np.array([6, 0, 0])
    for i, p in enumerate(ring):
        q = ring[i - 1]
        parts.append(kit.facets(kit.quad(c+p-width, c+q-width, c+q+width, c+p+width), CREAM_DARK, c))
    parts.append(kit.box((0, -20, -70), (14, 20, 0), BAND, lit=None))
    return Soup.join(parts)


def door() -> Soup:
    """The door, from the hinge at its front edge: shut, it lies back along the kerb side (-Z), facing out (-X)."""
    w, h = 300.0, 860.0
    centre = (0, h / 2, -w / 2)
    zs = [-w, -w + 24, -w / 2 - 9, -w / 2 + 9, -24, 0]
    ys = [0, h * .42, h * .94, h]
    leaves = []
    for x, frame in [(-7, BAND), (2, CREAM_DARK)]:
        leaves.append(grid(zs, ys, lambda z, y: (x, y, z),
                           lambda i, j: (GLASS, GLASS_LIGHT) if i in (1, 3) and j == 1 else frame, centre))
    edge = kit.box((-7, 0, -w), (2, h, 0), BAND, lit=None)
    leaves.append(edge.take(np.ptp(edge.pos[:, :, 0], axis=1) > 0))
    return Soup.join(leaves)


# -- where each knight is, and which of its bones reach ------------------------------------------

def stance(ff7) -> dict:
    """Where FF7's knight is through its clip (the figure's frame, from the model's origin): the middle of its box
    frame by frame, smoothed (a knight's swing throws its box about; a bus does not jump sideways), and its largest
    side (the median over the clip)."""
    from fs7 import battlemodel as bm
    clip = ff7.clips()[0][0][1]
    mid, side = [], []
    for pos, rots in clip.frames:
        pts = bm._posed_points(ff7.skeleton, pos, rots) @ kit.FLIP.T
        lo, hi = np.percentile(pts, 3, axis=0), np.percentile(pts, 97, axis=0)
        mid.append((lo + hi) / 2)
        side.append(float((hi - lo).max()))
    mid = np.array(mid)
    n = len(mid)
    w = np.exp(-.5 * ((np.arange(n)[:, None] - np.arange(n)[None, :]) / 6.0) ** 2)
    return {"middle": (w / w.sum(axis=1, keepdims=True)) @ mid, "side": float(np.median(side)), "frames": n}


BOUNDS = 2.9                                     # the importer takes a bone a third to three times FF7's length


def hang(ff7, carrier: int, joints: dict) -> dict:
    """Which bones hold the bus and its hinged parts. The bone that carries the bus runs from the bus's middle to a
    point of the bus that is ours to choose (`end`); a hinged part hangs on the child of one bare bone that starts
    at the middle (a child of the root) or at that point (a child of the carrier) and ends on the part's hinge:
    both ends stay put on the bus, so the bare bone reaches all through the clip. Every length stays inside the
    importer's bounds; of the choices that hang the most parts, the one that changes FF7's lengths least.
    Returns {"end": the point, "parts": {name: (bone, its child, the length)}}."""
    bones = ff7.skeleton.bones
    kids = {a: [k for k, c in enumerate(bones) if c.parent == a] for a in range(len(bones))}

    def fits(bone: int, dist: float) -> float | None:
        ln = max(abs(bones[bone].length), 1)
        return abs(math.log(dist / ln)) if ln / BOUNDS <= dist <= ln * BOUNDS else None

    def assign(end):
        """The cheapest bones for the parts with the carrier ending at `end`."""
        starts = {0: np.zeros(3), carrier: np.asarray(end, float)}
        best = (0, 0.0, {})
        names = list(joints)

        def go(i: int, taken: frozenset, cost: float, got: dict):
            nonlocal best
            if i == len(names):
                if (len(got), -cost) > (best[0], -best[1]) or not best[2] and got:
                    best = (len(got), cost, dict(got))
                return
            go(i + 1, taken, cost, got)                                  # this part stays on the body
            for parent, start in starts.items():
                for a in kids[parent]:
                    if a in (0, carrier) or a in taken:
                        continue
                    kid = next((k for k in kids[a] if k not in taken), None)
                    c = fits(a, float(np.linalg.norm(joints[names[i]] - start)))
                    if kid is None or c is None:
                        continue
                    go(i + 1, taken | {a, kid}, cost + c, {**got, names[i]: (a, kid, -int(round(float(np.linalg.norm(joints[names[i]] - start)))))})
        go(0, frozenset(), 0.0, {})
        return best

    pts = np.array(list(joints.values()))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ends = [np.array([lo[0] + (hi[0] - lo[0]) * fx, lo[1] + (hi[1] - lo[1]) * fy, hi[2] * fz])
            for fx in (0, .5, 1, .25, .75) for fy in (.5, 0, 1) for fz in (1.0, .8, .6, .4, 1.2)]
    best = None

    def search(candidates):
        nonlocal best
        for end in candidates:
            c = fits(carrier, float(np.linalg.norm(end)))
            if c is None:
                continue
            n, cost, got = assign(end)
            if best is None or (n, -(cost + c)) > (best[0], -best[1]):
                best = (n, cost + c, end, got)
    search(ends)
    if best is None or best[0] < len(joints):          # a thing with one hinge, or hinges in a plane through its middle: look wider
        reach = max(abs(bones[carrier].length), 1)
        more = [j * t for j in pts for t in (.25, .5, .75)]
        more += [j + np.array(d, float) * r for j in pts for r in (reach * .5, reach, reach * 2)
                 for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
        search(more)
    if best is None:
        raise ValueError("no place for the carrying bone's end")
    return {"end": best[2], "parts": best[3]}


def plan(file: str) -> dict:
    """The bus for one knight: its scale and place, the figure, the binding."""
    ff7, _ = kit.creature(file)
    st = stance(ff7)
    k = st["side"] * LENGTH / (HOOD - L0)
    carrier = next(i for i, b in enumerate(ff7.skeleton.bones) if i and b.parent == 0)
    joints = {name: (np.asarray(hinge) - MIDDLE) * k for name, hinge in (("arm", ARM_HINGE), ("door", DOOR_HINGE))}
    hung = hang(ff7, carrier, joints)
    end = hung["end"]
    human = {"bus": Part(None, (0, 0, 0))}                 # the bus's joint is its middle
    carry = {carrier: ("bus", tuple(end / np.linalg.norm(end)))}
    aim, lengths = {}, {carrier: -int(round(float(np.linalg.norm(end))))}
    for name, (a, kid, ln) in hung["parts"].items():
        human[name] = Part("bus", tuple(joints[name]))
        aim[a] = ("bus", tuple(joints[name]))
        lengths[a] = ln
        carry[kid] = (name, DOWN)
    knight = int(file[6:].split(".")[0])
    return {"file": file, "ff7": ff7, "scale": k, "stance": st, "human": kit.Human(human), "stop": STOPS[knight], "number": knight - 1,
            "bind": kit.Binding(carry=carry, aim=aim, lengths=lengths), "hung": {n: [a, kid] for n, (a, kid, _) in hung["parts"].items()}}


# -- the performance ---------------------------------------------------------------------------

def beats(frames: int, stop: float) -> dict:
    """The clip's frames: `brake` (the bus stands), `hit` (the knight's blow: arm out, door open), `shut` and `go`
    (None: the clip ends with the bus still at its stop)."""
    hit = int(round(stop * (frames - 1)))
    brake = max(5, hit - 4)
    shut = hit + max(8, frames // 5)
    go = shut + 4
    if go > frames - 8:
        shut = go = None
    return {"brake": brake, "hit": hit, "shut": shut, "go": go}


def performance(p: dict, frames: int):
    k, mid = p["scale"], p["stance"]["middle"]
    bt = beats(frames, p["stop"])
    brake_at, hit, shut, go = bt["brake"], bt["hit"], bt["shut"], bt["go"]
    run = RUN * (HOOD - L0) * k

    def at(f: int):
        t_in = min(f / brake_at, 1.0)
        t_out = 0.0 if go is None else min(max((f - go) / max(frames - 1 - go, 1), 0.0), 1.0)
        drive = -run * (1 - t_in) ** 2 + run * t_out ** 2                               # from behind, to the stop, on forward
        # braking: the nose dips as it arrives and comes back up with a rock; pulling out, the tail squats
        dip = math.exp(-((f - brake_at) / 3.0) ** 2) * 8.0 - math.exp(-((f - brake_at - 6) / 3.5) ** 2) * 3.0
        squat = -4.0 * math.sin(math.pi * min(t_out * 2, 1.0)) if t_out > 0 else 0.0
        arm = kit.ease((f - brake_at + 2) / (hit - brake_at + 2))
        door = kit.ease((f - brake_at - 1) / (hit - brake_at - 1))
        if shut is not None:
            arm *= 1 - kit.ease((f - shut) / 4)
            door *= 1 - kit.ease((f - shut - 1) / 3)
        # The door hits its stop first. The spring-loaded blade continues past square.
        arm_angle = -92 * arm - 9 * accent(f, hit, hit+2, hit+6)
        door_angle = 84 * door + 4 * accent(f, hit, hit+1, hit+4)
        pose = {"bus": turn(dip + squat, 0, 1.8 * accent(f, brake_at-7, brake_at, hit+2)),
                "arm": turn(0, arm_angle), "door": turn(0, door_angle)}
        pose = {n: r for n, r in pose.items() if n in p["human"].parts}
        return pose, mid[min(f, len(mid) - 1)] + np.array([0.0, 0.0, drive])
    return at


def meshes(p: dict) -> dict[str, Soup]:
    k = p["scale"]
    body, parts = paint_figure(bus(), {"arm": (stop_arm(), ARM_HINGE), "door": (door(), DOOR_HINGE)},
                               {"arm": kit.ry(-90), "door": kit.ry(82)}, polished=(GLASS_LIGHT, HUB, HORN))
    out = {"bus": body.moved(-MIDDLE).scaled(k)}
    for name, (mesh, hinge) in parts.items():
        if name in p["human"].parts:
            out[name] = mesh.scaled(k)
        else:
            out["bus"] = Soup.join([out["bus"], mesh.moved(np.asarray(hinge) - MIDDLE).scaled(k)])
    return out


def build_one(file: str, out: Path) -> dict:
    p = plan(file)
    frames = p["stance"]["frames"]
    rep = kit.build(file, p["human"], p["bind"], meshes(p), {0: (performance(p, frames), frames)}, out,
                    {"recipe": "mod/graphics/source/models/reality_bus.py", "cameo": "Reality Tour", "scale": round(p["scale"], 3),
                     "stop": p["number"], "hung": p["hung"], "beats": beats(frames, p["stop"])})
    return rep


def build(out: Path = OUT, files=FILES) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    return {f: build_one(f, out / (f.split(".")[0] + ".glb")) for f in files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the results (default: mod/summons/reality-tour)")
    ap.add_argument("--only", nargs="*", help="knight numbers (2-14; default all)")
    ap.add_argument("--sheet", action="store_true", help="also write a preview sheet of the first one")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/knights/)")
    a = ap.parse_args()
    out = a.out or OUT
    files = [f"KNIGHT{n}.LZS" for n in a.only] if a.only else FILES
    for f, rep in build(out, files).items():
        chk = kit.check(f, out / (f.split(".")[0] + ".glb"))
        print(f, "scale", rep["scale"], "triangles", rep["triangles"], "bytes", rep["bytes"], "of", rep["slot"], "hung", rep["hung"],
              "clip", rep["clips"]["anim00"]["frames"], "beats", rep["beats"], "miss", rep["clips"]["anim00"].get("worst_miss"),
              "imports", chk["imported_clips"], "budget", chk["budget"][:1])
    first, last = out / (files[0].split(".")[0] + ".glb"), out / (files[-1].split(".")[0] + ".glb")
    frames = [4, 30, 50, 80]
    if a.cards:                                        # at most 1600 px each
        title = "Reality Tour's bus (Knights of the Round)"
        kit.preview(first, CARDS / "reality-bus-turnaround.png", "anim00", [50], yaws=(0, 45, 90, 135, 180, 225, 270, 315), size=(196, 200),
                    close=True, title=f"{title}: all round, at its stop (frame 50 of {files[0]})")
        kit.preview(first, CARDS / "reality-bus-clip.png", "anim00", frames, yaws=(0, 40, 90, 180), size=(300, 210), close=True,
                    title=f"{title}: in, the brake, the stop (arm out, door open), away ({files[0]})")
        kit.preview(last, CARDS / "reality-bus-above.png", "anim00", [60], yaws=(0, 140, 180, 220), size=(360, 280), close=True, pitch=55.0,
                    title=f"{title}: roof horn from above ({files[-1]})")
    if a.sheet:
        kit.preview(first, first.with_name("bus-close.png"), "anim00", frames, yaws=(0, 45, 90, 135, 180, 270), size=(300, 260),
                    close=True, title="Reality Tour's bus on " + files[0])


if __name__ == "__main__":
    main()

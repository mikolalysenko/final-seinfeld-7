"""Bad Lighting: Typhon's summon re-shot as Gwen, the two-face (T254).

    uv run python mod/graphics/source/models/two_face.py            # mod/summons/bad-lighting/TUPON.glb
    uv run python mod/graphics/source/models/two_face.py --out DIR --sheet
    uv run python mod/graphics/source/models/two_face.py --cards    # and the review cards

Mikola, 2026-11-11: "the summons are great. can you go do the rest of them?"; earlier the same
day: "the current summons are just palette swaps, they need actual models", "for each of them
we will need a custom animation and model … the redone cameos need to be really funny". The
roster's guest for Typhon was already Bad Lighting; what was on screen was FF7's Typhon in tan.

The gag (docs/CAMEO_PITCHES.md): FF7's Typhon has a face on each side of him, and his effect
cycles the colour of the light: green, blue, purple, pink. The show has a woman who looks
lovely in one light and awful in another; Jerry calls her a two-face. So the creature is her:
a giant floating head and shoulders, hands up beside her face, lovely, smiling; and when FF7's
creature turns round, the back of her head is the same woman in bad light: sallow, every
shadow hard, bags under the eyes, mouth turned down; and she does the same coy routine again,
pose for pose. The banner reads "Two-Face".

References: the show stills in $FS7_WORK/art-ref/gwen (NAS, never in git): 01 the good light
(a warm, soft face, red lipstick, a closed smile, a drop earring), 02 the bad (hard light,
hollow eyes, strands of hair across), 03 the date dress (thin straps, a pendant). What they
say makes her Gwen: straight brown hair with caramel lights in a jaw-length bob with a side
part, dark eyes, red lips. A caricature of the situation, not of anyone's likeness: the face
is FF7's own.

Built by cameo_kit.py on Typhon's skeleton (48 bones, seven clips):

* the faces: Tifa's from the base disc, the face FF7 gives a young woman: the left half of her
  skin polygons mirrored (her own right half is under her hair), with the polygons that carry
  her eye and mouth pictures as plain skin, all cut into quarters. Twice, back to back. The
  good side keeps FF7's soft gradients in a warm tone; the bad side is the same polygons
  flat-shaded under a light straight overhead, sallow. Eyes, brows, lashes and lips are
  polygons laid where Tifa's texels were (her eye and mouth cells), well proud of the skin
  (the PS1 draws by polygon depth: docs/SUMMONS.md, T252). The bad side has two mouths on
  two of Typhon's horn bones, one shown at a time: turned down, and a crooked try at the
  good side's smile.
* hair: a faceted bob over both faces, parted on one side, with a fringe across each brow;
  drop earrings. Neck and shoulders as a lofted bust in the date dress: a neckline across the
  collar bones, the shoulders and chest in its red with black trim, short sleeves, a pendant.
  The arms taper from the sleeves into rounded elbows, with Tifa's hands at the wrists.
* skeleton: Typhon's tree and bone count. Bone 1 (his body) carries the bust, 2 (his front
  face) her head; the bare bones off his root reach her shoulders; his arms carry hers.
* clips: FF7's Typhon turns himself round (clip 4) and tips and rocks (clips 2, 3, 6), and the
  camera's shots are aimed at where his body is. So in every frame her head is put where his
  body is and turned as he turns; what she does on top of that (her hands, the tilt of her
  head, which mouth the bad side shows) is keyed per clip against the cast
  (tools/summon_clip_times.py: clips 0-6 start 14.4, 15.4, 17.4, 22.1, 24.1, 26.1, 28.4 s
  after the confirm): 0 she arrives, hands coming up; 1 a hand either side of her face, the
  head tilting; 2 a kiss blown at the enemy, FF7's fire leaving from her lips; 3 chin on her
  hands (FF7's close shot); 4 FF7 turns her, ta-da; 5 the bad side under FF7's lights: the
  same routine; 6 far off, arms wide.

Nothing is stored from the disc but the model this writes.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
from cameo_kit import DOWN, FWD, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FILE = "TUPON.BIN"
OUT = ROOT / "mod" / "summons" / "bad-lighting" / "TUPON.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "typhon"
FRAMES = {0: 15, 1: 30, 2: 70, 3: 30, 4: 30, 5: 35, 6: 14}

K = 9000.0                                       # the face's metres to units: a head as big as Typhon's body
BACK = np.diag([-1., 1., -1.])                    # exact half turn, including at native half-unit rounding ties
D = .030                                         # each face stands this far in front of the head's middle (metres)
# stored colours, sRGB (the battle engine's light lifts them)
GOOD_SKIN, BAD_SKIN = (206, 160, 128), (172, 168, 136)
ARM_SKIN = (196, 150, 120)
HAIR, HAIR_LIGHT = (92, 58, 36), (160, 112, 64)
LIP, LIP_DARK, LIP_BAD = (172, 24, 34), (96, 14, 22), (104, 76, 66)
WHITE, IRIS, PUPIL, LASH, BROW = (220, 214, 204), (74, 46, 28), (14, 8, 6), (24, 14, 10), (70, 44, 28)
BAD_WHITE, BAD_LINE, BAG = (170, 172, 146), (40, 44, 30), (72, 80, 56)
SHADOW = (150, 96, 104)                          # eye shadow, the good side
DRESS, DRESS_DARK = (150, 20, 32), (26, 20, 24)
GOLD = (214, 168, 42)

# -- the figure's measures (units; the root is the base of her neck) -------------------------------
NECK = .074 * K                                  # the root to the head's joint (Tifa's neck joint, under the chin)
HEAD_MID = np.array([0.0, .155, 0.0]) * K        # the middle of her head from the head's joint
SHOULDER = (.205 * K, -.070 * K, 0.0)            # the left shoulder from the root
ARM = .72                                        # her arms against her head: smaller than life, as Typhon's are
UPPER, FORE, HAND = 141 * K / 512 * ARM, 104 * K / 512 * ARM, 61 * K / 512 * ARM
PIVOT_BAD = (0.0, .085 * K, -(D + .060) * K)     # inside the bad side's face, behind its mouth: where its two mouths turn
LIPS = 560.0                                     # the two mouth bones' length

HUMAN = kit.Human({
    "bust": Part(None, (0, 0, 0)),
    "head": Part("bust", (0, NECK, 0)),
    "bad_shut": Part("head", PIVOT_BAD),
    "bad_smile": Part("head", PIVOT_BAD),
    "upper_l": Part("bust", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "hand_l": Part("fore_l", (0, -FORE, 0)),
    "upper_r": Part("bust", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
    "hand_r": Part("fore_r", (0, -FORE, 0)),
})

# Typhon's bones (docs/RIGS.md "Bad Lighting on Typhon")
BIND = kit.Binding(
    carry={
        1: ("bust", UP), 2: ("head", UP), 4: ("bad_shut", UP), 6: ("bad_smile", UP),
        21: ("upper_l", DOWN), 22: ("fore_l", DOWN), 23: ("hand_l", DOWN),
        35: ("upper_r", DOWN), 36: ("fore_r", DOWN), 37: ("hand_r", DOWN),
    },
    aim={3: ("head", PIVOT_BAD), 5: ("head", PIVOT_BAD),               # his horns' bare bones: to where her mouths turn
         20: ("bust", SHOULDER), 34: ("bust", (-SHOULDER[0], SHOULDER[1], SHOULDER[2]))},
    lengths={1: -round(NECK), 2: -600, 3: -round(float(np.linalg.norm(PIVOT_BAD))), 5: -round(float(np.linalg.norm(PIVOT_BAD))),
             4: -round(LIPS), 6: -round(LIPS),
             20: -round(float(np.linalg.norm(SHOULDER))), 34: -round(float(np.linalg.norm(SHOULDER))),
             21: -round(UPPER), 22: -round(FORE), 35: -round(UPPER), 36: -round(FORE)},
)


# -- Tifa's face -------------------------------------------------------------------------------

class TifaFace(kit.Face):
    """Tifa's face from the base disc, for the kit's `at`, `shape` and `stroke`: the left half of her skin mirrored,
    and her eye and mouth cells (the pixels of her 176 x 64 face picture: the eye in the first 64 columns with the
    nose at u = 0, the mouth's middle at (120, 14)). The face's frame: x across, y up, z out of the face, metres."""

    def __init__(self):
        import elaine_ff7 as ef
        import jerry_ff7 as jf
        with tempfile.TemporaryDirectory() as tmp:
            tifa = jf.ff7_model(Path(tmp), "TIFA")
            s = jf.read(tifa, "bone02_mesh", jf.AX)
            size = np.array(tifa.image("ff7_tex_pal0").size, float)
        skin = kit.from_fp(s.take(ef.is_skin(s)))
        half = skin.pos[..., 0].min(1) > -.004
        self.base = np.median(skin.col[half].reshape(-1, 3), axis=0)
        # The donor has coloured backings in exactly the same place as its eye
        # and mouth cells. Replace those once, before mirroring the clear cheek.
        donor = skin
        cells = {tuple(sorted(map(tuple, tri))) for tri in s.pos[np.isin(s.mat, ["ff7_tex_pal0", "ff7_tex_pal1"])]}
        skin = skin.take([tuple(sorted(map(tuple, tri))) not in cells for tri in skin.pos])
        left = skin.take(skin.pos[..., 0].min(1) > -.004)
        bridge = skin.take((skin.pos[..., 0].min(1) < -.004) & (skin.pos[..., 0].max(1) > .004))
        # Tifa's two cheeks differ by a native unit at the jaw. Sew the
        # centre triangles to the half the bust actually uses.
        seam = left.pos.reshape(-1, 3) * [-1, 1, 1]
        for tri in bridge.pos:
            for i in np.flatnonzero(tri[:, 0] < 0):
                tri[i] = seam[np.argmin(np.linalg.norm(seam - tri[i], axis=1))]
        self.skin = Soup.join([left, left.mirrored(), bridge])
        self.cells = {}
        for name, mat in (("eye", "ff7_tex_pal0"), ("mouth", "ff7_tex_pal1")):
            part = s.take(s.mat == mat)
            self.cells[name] = (np.asarray(part.pos, float), np.rint((np.asarray(part.uv, float) % 1.0) * size))
        # Native corner shading from the coloured polygons under the cells.
        faces = np.concatenate([points for points, _ in self.cells.values()])
        corner_colours = {tuple(point): rgb for tri, colours in zip(donor.pos, donor.col) for point, rgb in zip(tri, colours)}
        self.backing = np.array([[corner_colours[tuple(point)] for point in tri] for tri in faces])
        self.jf = jf

    def patch(self, shade: float = 1.0) -> Soup:
        """Her eye and mouth polygons as plain skin."""
        pos = np.concatenate([self.cells["eye"][0], self.cells["mouth"][0]])
        # The right mouth corner follows the mirrored cheek, a native unit
        # wider than Tifa's other cheek. Keep the cell closed on that edge.
        pos = pos.copy()
        mouth = self.cells["mouth"][0].reshape(-1, 3)
        pos[(pos == mouth[mouth[:, 0].argmin()]).all(2)] = mouth[mouth[:, 0].argmax()] * [-1, 1, 1]
        return kit.facets(pos, np.clip(self.backing * shade, 0, 255), self.jf.SKULL)


def split(s: Soup, times: int = 1) -> Soup:
    """Every triangle into four, its corners' colours going with them (frank_titan.split: on the PS1 a small polygon
    laid on a large one is lost when the part tips, so what lies under the eyes and lips is cut small)."""
    for _ in range(times):
        pos, col = [], []
        for p, c in zip(s.pos, s.col):
            mp, mc = [(p[i] + p[(i + 1) % 3]) / 2 for i in range(3)], [(c[i] + c[(i + 1) % 3]) / 2 for i in range(3)]
            for a, b, d in ((0, 0, 2), (1, 1, 0), (2, 2, 1)):
                pos.append([p[a], mp[b], mp[d]])
                col.append([c[a], mc[b], mc[d]])
            pos.append(mp)
            col.append(mc)
        s = Soup(np.array(pos, float), np.array(col, float))
    return s


def hard_light(s: Soup, colour, light=(0.0, .80, .60), floor: float = .50) -> Soup:
    """Every triangle one flat tone by how squarely it faces a light straight overhead: what faces down (under the
    brow, the nose, the lip, the jaw) goes dark. In place."""
    n = np.cross(s.pos[:, 1] - s.pos[:, 0], s.pos[:, 2] - s.pos[:, 0]) * kit.OUTWARD
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    lit = np.clip(n @ kit.unit(light), 0, 1)
    shade = floor + (1.18 - floor) * lit ** .8
    s.col = np.clip(np.asarray(colour, float)[None, None, :] * shade[:, None, None], 0, 255) * np.ones((1, 3, 1))
    return s


def mask_rim(face: TifaFace):
    """Directed edges around the forehead, temples and jaw of one mask."""
    from collections import Counter

    edges = Counter()
    for tri in Soup.join([face.skin, face.patch()]).pos:
        corners = [tuple(p) for p in tri]
        edges.update(zip(corners, corners[1:] + corners[:1]))
    return [(a, b) for (a, b), count in edges.items() if count == 1 and (b, a) not in edges]


def temples(face: TifaFace) -> Soup:
    """Join the two masks under the bob, using their own hairline and jaw edges."""
    tris = []
    for a, b in mask_rim(face):
        front_a, front_b = np.array(a) + (0, 0, D), np.array(b) + (0, 0, D)
        # Reverse the shared edge. At z=0 the other mask meets this strip.
        middle = (front_a + front_b) / 2   # split() bisects this edge on the mask
        back_a, back_b = front_a * (1, 1, 0), front_b * (1, 1, 0)
        tris.extend([(front_b, middle, back_b), (middle, front_a, back_a), (middle, back_a, back_b)])
    pos = np.array(tris)
    half = Soup(pos, np.broadcast_to(GOOD_SKIN, pos.shape).copy())
    other = hard_light(half.copy(), BAD_SKIN).turned(BACK)
    return Soup.join([half, other])


def eye_regions(outlines):
    """Tile nested outlines with coloured triangles in Tifa's native eye cell."""
    from player_battle_finish import triangulate_outline

    def anchors(loop):
        # Use the left and right corners to divide each annulus into two simple polygons.
        return [int(np.argmin(loop[:, 0])), int(np.argmax(loop[:, 0]))]

    def arc(loop, a, b):
        return [loop[i % len(loop)] for i in range(a, b + (len(loop) if b < a else 0) + 1)]

    loops = []
    for outline, colour in outlines:
        points = np.asarray(outline)
        centre = points.mean(0)
        angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
        loops.append((points[np.argsort(angles)], colour))
    for (outer, colour), (inner, _) in zip(loops, loops[1:]):
        a, b = anchors(outer)
        c, d = anchors(inner)
        for region in (arc(outer, a, b) + arc(inner, c, d)[::-1],
                       arc(outer, b, a) + arc(inner, d, c)[::-1]):
            for tri in triangulate_outline(region):
                yield tri, colour
    inner, colour = loops[-1]
    for tri in triangulate_outline(inner):
        yield tri, colour


def clip_uv(points, cell):
    """Intersect a painted polygon with a clockwise or counterclockwise UV triangle."""
    order = np.linalg.det(cell[1:] - cell[0])
    for a, b in zip(cell, np.roll(cell, -1, axis=0)):
        edge = b - a
        normal = np.sign(order) * np.array([-edge[1], edge[0]])
        polygon = []
        for p, q in zip(points, points[1:] + points[:1]):
            dp, dq = (p - a) @ normal, (q - a) @ normal
            if dp >= -1e-8:
                polygon.append(p)
            if min(dp, dq) < -1e-8 and max(dp, dq) > 1e-8:
                polygon.append(p + dp / (dp - dq) * (q - p))
        points = polygon
    return points


def paint_eyes(face, skin, layers):
    """Replace the two opaque eye backings with vertex paint on the same planes.

    Clip at each donor facet so the bridge of the nose, the cheeks and their
    painted light interpolate exactly as before. The PS1 now culls and sorts
    the iris, pupil and sclera as a single surface at every angle.
    """
    positions, uvs = face.cells["eye"]
    left = positions[:, :, 0].mean(1) > 0
    cells = [(positions[mask], uvs[mask]) for mask in (left, ~left)]
    rest, art = paint_cells(skin, cells, lambda border: eye_regions([(border, None), *layers]))
    return Soup.join([rest, art])


def paint_cells(skin, cells_to_paint, stencil):
    keep = np.ones(len(skin), bool)
    tris, colours = [], []
    for source, uv in cells_to_paint:
        # Both skin and UV cells use split()'s native edge midpoints.
        cells = split(Soup(source, uv))
        occupied = {frozenset(map(tuple, tri)) for tri in cells.pos}
        cut = [i for i, tri in enumerate(skin.pos) if frozenset(map(tuple, tri)) in occupied]
        if len(cut) != len(cells.pos):
            raise ValueError("the painted cell must replace each skin facet exactly once")
        keep[cut] = False
        shading = {frozenset(map(tuple, skin.pos[i])): dict(zip(map(tuple, skin.pos[i]), skin.col[i])) for i in cut}
        border = np.unique(uv.reshape(-1, 2), axis=0)
        regions = list(stencil(border))
        for k, (p, cell) in enumerate(zip(source, uv)):
            # Adjacent donor faces have distinct corner lights on the sallow side.
            c = np.array([shading[frozenset(map(tuple, cells.pos[4*k + j]))][tuple(point)]
                          for j, point in enumerate(p)])
            inv = np.linalg.inv(cell[1:] - cell[0])
            for tri, colour in regions:
                clipped = clip_uv(list(tri), cell)
                for j in range(1, len(clipped) - 1):
                    fragment = np.array([clipped[0], clipped[j], clipped[j + 1]])
                    if abs(np.linalg.det(fragment[1:] - fragment[0])) < 1e-6:
                        continue
                    weights = (fragment - cell[0]) @ inv
                    weights = np.column_stack([1 - weights.sum(1), weights])
                    corners = weights @ p
                    shades = weights @ c if colour is None else np.broadcast_to(colour, (3, 3))
                    # The donor cells are counterclockwise glTF, the painted mask winds clockwise.
                    if np.linalg.det(weights) > 0:
                        corners, shades = corners[::-1], shades[::-1]
                    tris.append(corners)
                    colours.append(shades)
    # Subdividing the skin put one midpoint on each outside edge of the
    # cells. Include those same vertices at the edge of the painted region.
    rim = np.unique(skin.pos[keep].reshape(-1, 3), axis=0)
    fitted, lights = [], []
    pending = list(zip(tris, colours))
    while pending:
        p, c = pending.pop()
        native = np.rint(p * K).astype(int)
        if not np.cross(native[1] - native[0], native[2] - native[0]).any():
            continue
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            edge = p[j] - p[i]
            t = (rim - p[i]) @ edge / (edge @ edge)
            on_edge = (t > 1e-7) & (t < 1 - 1e-7) & (np.linalg.norm(rim - p[i] - t[:, None] * edge, axis=1) < 1e-9)
            if on_edge.any():
                n = np.flatnonzero(on_edge)[0]
                mid, light = rim[n], c[i] + t[n] * (c[j] - c[i])
                pending.extend([(np.array([p[i], mid, p[k]]), np.array([c[i], light, c[k]])),
                                (np.array([mid, p[j], p[k]]), np.array([light, c[j], c[k]]))])
                break
        else:
            fitted.append(p)
            lights.append(c)
    painted = Soup(np.round(fitted, 12), np.array(lights))
    return skin.take(keep), painted


def mouth_regions(border, expression):
    """Colour bands of a single lip outline in Tifa's mouth UVs."""
    if expression == "smile":
        line = np.array([10.5, 13.5, 14.8, 13.5, 10.5])
        upper, lower, seam = LIP, np.asarray(LIP)*1.12, LIP_DARK
    else:
        line = (np.array([17.5, 14, 13, 14, 17.5]) if expression == "frown"
                else np.array([16.5, 15.5, 14.6, 12.7, 9.6]))
        upper, lower, seam = LIP_BAD, np.asarray(LIP_BAD)*.9, BAD_LINE
    x = np.array([101, 110.5, 120, 129.5, 139])
    tip = np.array([0, 1, 1, 1, 0])
    rows = [np.column_stack([x, y]) for y in (line - tip * [0, 4, 3.6, 4, 0],
            line - .65*tip, line + .65*tip, line + tip*[0, 3.5, 5, 3.5, 0])]
    outline = np.concatenate([rows[0], rows[-1][-2:0:-1]])
    for tri, colour in eye_regions([(border, None), (outline, False)]):
        if colour is None:
            yield tri, None
    for top, bottom, tone in zip(rows, rows[1:], (upper, seam, lower)):
        for j in range(len(x)-1):
            for tri in kit.quad(top[j], top[j+1], bottom[j+1], bottom[j]):
                tri = np.asarray(tri)
                if abs(np.linalg.det(tri[1:] - tri[0])) > 1e-8:
                    yield tri, tone


def mouth_parts(face, skin, expression):
    pos, uv = face.cells["mouth"]
    # Use the same mirrored cheek corner as the backing in TifaFace.patch().
    pos = pos.copy()
    flat = pos.reshape(-1, 3)
    pos[(pos == flat[flat[:, 0].argmin()]).all(2)] = flat[flat[:, 0].argmax()] * [-1, 1, 1]
    return paint_cells(skin, [(pos, uv)], lambda border: mouth_regions(border, expression))


def good_face(face: TifaFace) -> Soup:
    """The lovely side: FF7's soft skin in a warm tone, big dark eyes with lashes, a fine arched brow, a little eye
    shadow, red lips in a closed smile. Face metres."""
    skin = split(Soup.join([face.skin.copy(), face.patch()]), 1).paint(GOOD_SKIN, keep=.42, lo=.72, hi=1.22)

    skin = paint_eyes(face, skin, [
        ([(15, 43.5), (20, 36), (29, 32), (40, 33), (50, 38.5), (49, 46), (42, 53), (30, 55), (20, 51)], WHITE),
        ([(31, 33.5), (37.5, 36), (40, 43), (37.5, 50), (31, 52.5), (24.5, 50), (22, 43), (24.5, 36)], IRIS),
        ([(31, 39), (35, 41), (35, 45.5), (31, 47.5), (27, 45.5), (27, 41)], PUPIL),
        ([(29.5, 40.8), (32, 40.8), (32.5, 43.0), (29.5, 43.0)], (240, 236, 228)),
    ])

    def eye(side: int) -> Soup:
        # Follow the two edges of the crescent. A fan from its tip crosses the hollow.
        arc = [(13, 41), (19, 31), (29, 26.5), (42, 27.5), (54, 34),
               (50, 38), (40, 32.5), (29, 31.5), (20, 35.5)]
        strip = [(0, 1, 8), (1, 2, 8), (2, 7, 8), (2, 3, 7), (3, 6, 7), (3, 4, 6), (4, 5, 6)]
        shadow = Soup.join([face.shape([arc[j] for j in tri], SHADOW, .0070, side) for tri in strip])
        lash = face.stroke([(12, 45), (19, 35), (29, 30.5), (41, 31.5), (51, 37.5), (56, 34)], [2.0, 3.2, 3.8, 3.8, 3.2, 1.4], LASH, .0124, side)
        brow = face.stroke([(9, 26), (22, 21.5), (38, 19.5), (55, 22.5)], [2.6, 3.4, 3.0, 1.6], BROW, .0110, side)
        return Soup.join([brow, lash, shadow])

    skin, lips = mouth_parts(face, skin, "smile")
    return Soup.join([face.both(eye), lips, skin])


def bad_face(face: TifaFace) -> tuple[Soup, Soup, Soup]:
    """The same face in bad light: every polygon one flat tone under a light straight overhead, grey-green; the lids
    half down, bags and lines under the eyes, the brows flat and low, lines from the nose to the mouth's corners.
    Returns the face, and her two mouths: turned down, and a crooked try at the other side's smile. Face metres."""
    skin = hard_light(split(Soup.join([face.skin.copy(), face.patch()]), 1), BAD_SKIN)

    skin = paint_eyes(face, skin, [
        ([(11, 44), (18, 33), (29, 28.5), (43, 29.5), (53, 37), (51.5, 50), (43, 57.5), (29, 58), (18, 55)], np.asarray(BAD_SKIN) * .64),
        ([(16, 45), (21, 40.5), (30, 38.5), (41, 39.5), (50, 42.5), (48, 48), (41, 52.5), (30, 53.5), (21, 50.5)], BAD_WHITE),
        ([(31, 39.3), (36.5, 40.3), (38.5, 44), (36.5, 49.5), (31, 51.5), (25.5, 49.5), (23.5, 44), (25.5, 40.6)], np.asarray(IRIS) * .8),
        ([(31, 41), (34.5, 43), (34, 46.5), (31, 48.5), (28, 46.5), (27.5, 43)], PUPIL),
    ])

    def eye(side: int) -> Soup:
        lid = face.stroke([(13, 46), (20, 40), (30, 37.5), (41, 38.5), (51, 42), (56, 46)], [2.0, 3.0, 3.6, 3.6, 3.0, 1.6], BAD_LINE, .0124, side)
        bag = face.stroke([(17, 55), (27, 60), (40, 59.5), (51, 53)], [1.6, 2.6, 2.6, 1.6], BAG, .0096, side)
        bag2 = face.stroke([(21, 61), (31, 64.5), (43, 63)], [1.4, 2.0, 1.4], BAG, .0096, side)
        brow = face.stroke([(7, 31), (21, 27), (39, 25.5), (56, 29.5)], [3.4, 4.0, 3.6, 2.2], np.asarray(BROW) * .7, .0110, side)
        return Soup.join([brow, lid, bag, bag2])

    lines = Soup.join([face.stroke([(120 + sx * 15, 2), (120 + sx * 21, 9), (120 + sx * 23, 18)], [1.4, 2.2, 1.4], BAG, .0096, cell="mouth") for sx in (-1, 1)])
    _, smile = mouth_parts(face, skin, "crooked")
    skin, frown = mouth_parts(face, skin, "frown")
    return Soup.join([face.both(eye), lines, skin]), frown, smile


# -- hair, bust, arms --------------------------------------------------------------------------

ARCH = [(.146, -.022), (.158, .085), (.154, .165), (.136, .235), (.100, .290), (.052, .322), (.0, .334)]     # the bob's outline, her left jaw to the crown
RIM = D + .078                                   # how far forward of the head's middle the hair comes, either side
PART = 5                                         # the parting: at this point of the outline, on her left


def _arch() -> list[tuple[float, float]]:
    return ARCH + [(-x, y) for x, y in ARCH[-2::-1]]


def _lock(y: float, streak: bool) -> np.ndarray:
    """The hair's colour at a height: darker towards the ends, caramel where a streak runs."""
    base = np.asarray(HAIR, float) * (.84 + .5 * y)
    return base * .45 + np.asarray(HAIR_LIGHT, float) * .55 if streak else base


def fit_fringe(s: Soup, borders) -> Soup:
    """Match the half-edges of the subdivided masks without changing the hair surface."""
    edges = {frozenset((tuple(a), tuple(b))) for row in borders for a, b in zip(row, row[1:])}
    pts, cols = [], []
    for p, c in zip(s.pos, s.col):
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            if frozenset((tuple(p[i]), tuple(p[j]))) in edges:
                mid, colour = (p[i] + p[j]) / 2, (c[i] + c[j]) / 2
                pts.extend(((p[i], mid, p[k]), (mid, p[j], p[k])))
                cols.extend(((c[i], colour, c[k]), (colour, c[j], c[k])))
                break
        else:
            pts.append(p)
            cols.append(c)
    return Soup(np.array(pts), np.array(cols))


def hair(face: TifaFace) -> Soup:
    """A jaw-length bob over both faces: a faceted arch from her left jaw over the crown to her right, as deep as the
    head and rounded off towards each face, parted on her left with a caramel streak either side of the crown; at
    each face a rim that turns in to the cheeks, and a fringe swept across the brow from the parting. Head metres; the
    middle of the head is z = 0."""
    arch = _arch()
    n = len(arch)
    mid = np.array([0.0, .165])
    rings = [(RIM, .955), (.055, 1.0), (0.0, 1.02), (-.055, 1.0), (-RIM, .955)]

    def at(i: int, z: float, k: float):
        x, y = mid + (np.asarray(arch[i]) - mid) * k
        if arch[i][1] < .05:
            x *= 1.07                                                        # the ends turn out at the jaw
        return (float(x), float(y), z)

    tris, cols = [], []
    for (za, ka), (zb, kb) in zip(rings, rings[1:]):
        for i in range(n - 1):
            q = [at(i, za, ka), at(i + 1, za, ka), at(i + 1, zb, kb), at(i, zb, kb)]
            tris += kit.quad(*q)
            streak = i in (3, n - 5)
            c = [_lock(v[1], streak) * (.8 if i == PART else 1.0) for v in q]
            cols += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    shell = kit.facets(tris, np.array(cols), (0, .16, 0), lit=(.4, .2))
    # Seat the fringe on the actual forehead. A floating brim lets the
    # ordering table alternately draw the forehead and the hair over each other.
    forehead = sorted((a for a, _ in mask_rim(face) if a[1] > .18), reverse=True)
    cheeks = [(math.copysign(.100, x), y, D + .060) for x, y in arch]
    inner = [*cheeks[:2], *(np.array(p) + (0, 0, D) for p in forehead), *cheeks[-2:]]
    if len(inner) != n:
        raise ValueError("the fringe must meet each corner of the forehead")

    tris, cols = [], []
    for i in range(n - 1):
        q = [at(i, RIM, .955), at(i + 1, RIM, .955), inner[i + 1], inner[i]]
        tris += kit.quad(*q)
        c = [_lock(v[1], i == 3) * .94 for v in q]
        cols += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    rim = kit.facets(tris, np.array(cols), (0, .16, -.3), lit=(.3, .3))
    rims = [rim, rim.turned(BACK)]

    # Both masks have a swept part. Follow the actual mirrored rim on the far
    # side, then close the ends of the locks at the jaw. The inner surface
    # tucks behind the cheeks and arches above the skull between the two fringes.
    front = np.array(inner)
    back = front[::-1] @ BACK
    lining = []
    for z, _ in rings:
        f = (1 - z / RIM) / 2
        row = (1 - f) * front + f * back
        tuck = 1 - abs(2 * f - 1)
        row[:, 0] *= 1 - .22 * tuck
        row[:, 1] += .036 * tuck * np.clip(row[:, 1] / .20, 0, 1)
        lining.append(row)

    tris = []
    for j, (near, far) in enumerate(zip(lining, lining[1:])):
        for i in range(n - 1):
            tris += kit.quad(near[i + 1], near[i], far[i], far[i + 1])
        for i in (0, n - 1):
            ends = [near[i], at(i, *rings[j]), at(i, *rings[j + 1]), far[i]]
            tris += kit.quad(*(ends if i == 0 else ends[::-1]))
    pos = np.array(tris)
    underside = Soup(pos, np.array([[_lock(y, False) * .70 for _, y, _ in t] for t in pos]))
    ear = []
    for sx in (1, -1):                                                       # a drop earring under the bob, either side
        c = np.array([sx * .152, -.010, 0.0])
        ear.append(kit.tube([c + [0, .020, 0], c + [0, .006, 0], c + [0, -.016, 0], c + [0, -.026, 0]], [.002, .008, .011, .002], GOLD, sides=4, lit=(.3, .3)))
    return fit_fringe(Soup.join([*ear, *rims, shell, underside]), (front[2:-2], back[2:-2]))


def bust() -> Soup:
    """Her neck and shoulders, cut off below the bust as a statue's are, in the date dress: a neckline across the collar
    bones with a black edge, the shoulders and chest in the dress's red, a black band at the cut; a pendant at her
    throat. (T262: with the dress only at the cut and thin straps, she read as unclothed in every one of FF7's shots.)
    Units, from the base of her neck."""
    k = K
    rings = [(.080, .034, .036), (.0, .039, .041), (-.022, .085, .060), (-.040, .150, .078), (-.062, .212, .090), (-.105, .226, .104),
             (-.150, .206, .108), (-.172, .186, .102)]
    skin = np.asarray(ARM_SKIN, float)
    cols = [skin * .92, skin, skin, DRESS_DARK, DRESS, DRESS, np.asarray(DRESS, float) * .85, DRESS_DARK]
    body = kit.tube([(0, y * k, 0) for y, _, _ in rings], [(rx * k, rz * k) for _, rx, rz in rings], cols, sides=12, caps=True, lit=(.35, .25))
    parts = []
    z = .074 * k
    for sx in (-1, 1):                                                       # the pendant's chain, either side of her throat
        parts.append(kit.tube([(sx * .034 * k, -.004 * k, .036 * k), (0, -.030 * k, z)], [.0026 * k] * 2, GOLD, sides=3, caps=False, lit=(.2, .2)))
    c = np.array([0, -.036 * k, z + 24])
    r = .014 * k
    parts.append(kit.facets([(c + [0, r, 0], c + [r * .7, 0, 0], c + [0, -r * 1.3, 0]), (c + [0, r, 0], c + [0, -r * 1.3, 0], c + [-r * .7, 0, 0])], GOLD, c - [0, 0, 100]))
    return Soup.join([*parts, body])


SLEEVE = .46                                     # the dress's short sleeves: this much of each upper arm, from the shoulder


def arms(tifa: kit.Source) -> dict[str, Soup]:
    """Short sleeves and bare arms around the gesture's pivots, with Tifa's posed hands."""
    # The cuff is a colour boundary on one surface. The forearm starts inside the
    # rounded end of the upper arm so no hollow cylinder shows when she bends.
    def limb(length, rings, bands):
        shape = kit.tube([(0, -y * length, 0) for y, _, _ in rings],
                         [(rx * UPPER, rz * UPPER) for _, rx, rz in rings],
                         ARM_SKIN, sides=6, lit=None, follow_path=True)
        # Keep the cuff sharp and the shading continuous around each six-sided ring.
        y = -shape.centres[:, 1] / length
        rgb = np.array([bands[np.searchsorted([r[0] for r in rings[1:-1]], h)] for h in y])
        x, z = shape.pos[:, :, 0] / UPPER, shape.pos[:, :, 2] / UPPER
        shade = .96 + .085 * z / np.maximum(np.hypot(x, z), .01)
        shape.col = rgb[:, None, :] * shade[..., None]
        return shape

    upper = limb(UPPER, [(-.10, .10, .10), (.10, .205, .20),
                         (SLEEVE - .04, .171, .168), (SLEEVE, .165, .159),
                         (.81, .142, .14), (1., .123, .125), (1.10, .060, .062)],
                 [DRESS, DRESS, (95, 24, 34), ARM_SKIN, ARM_SKIN, ARM_SKIN])
    fore = limb(FORE, [(-.05, .069, .070), (.18, .141, .145),
                       (.48, .132, .13), (1.01, .083, .087)], [ARM_SKIN] * 3)
    _, _, hand = tifa.limb(26, 27, 28, folds=FWD)
    out = {"upper_l": upper, "fore_l": fore,
           "hand_l": hand.scaled(K / 512 * ARM * .92).paint(ARM_SKIN, keep=.45, lo=.75, hi=1.2)}
    for part in ("upper", "fore", "hand"):
        out[part + "_r"] = out[part + "_l"].mirrored()
    return out


def parts() -> tuple[dict[str, Soup], dict]:
    face = TifaFace()
    good = good_face(face).moved((0, 0, D))
    bad, shut, wide = (p.moved((0, 0, D)).turned(BACK) for p in bad_face(face))
    out = {"head": Soup.join([good, bad, temples(face), hair(face)]).scaled(K)}
    pivot = np.asarray(PIVOT_BAD, float)
    out["bad_shut"], out["bad_smile"] = shut.scaled(K).moved(-pivot), wide.scaled(K).moved(-pivot)
    out["bust"] = bust()
    out |= arms(kit.Source.party("TIFA"))
    return out, {"ff7_source": "TIFA", "scale": K / 512, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------
#
# The arena's frame: X to her left, Y up, Z forward. FF7's Typhon is turned by his root (clip 4 takes him half round
# and he stays there) and tipped by his body's bone, so her bust takes his body's turn in every frame and her head's
# middle sits where his body's is.

SHOWN, HIDDEN = np.eye(3), kit.ry(180)
REF = (1, 29)                                    # FF7's Typhon at rest: the last frame of clip 1


def ff7_body(clip: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """How FF7's Typhon is turned from his rest (a rotation in the arena's frame) and where the middle of his body is,
    in each frame of his clip."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[1].mesh.vertices, float)
    mid = (v.min(0) + v.max(0)) / 2
    clips = model.clips()[0]

    def world(c, f):
        pos, rots = clips[c][1].frames[f]
        m = model.skeleton.rest(rots, pos)[1]
        return kit.FLIP @ m[:3, :3] @ kit.FLIP, kit.FLIP @ (m[:3, :3] @ mid + m[:3, 3])
    rest, _ = world(*REF)
    out = []
    for f in range(len(clips[clip][1].frames)):
        r, at = world(clip, f)
        out.append((r @ rest.T, at))
    return out


def P(x, y, z):
    """A wrist's place in the bust's frame, in head units (metres of the face) from the base of her neck."""
    return np.array([x, y, z], float) * K


# her hands, the wrists in her bust's frame
_FRAME_L, _FRAME_R = P(.200, .215, .150), P(-.200, .215, .150)      # framing her face, either side of it
_CHIN_L, _CHIN_R = P(.075, .050, .215), P(-.075, .050, .215)        # under her chin, together
_WIDE_L, _WIDE_R = P(.470, .130, .060), P(-.470, .130, .060)        # out wide, as Typhon's are: ta-da
_UP_L, _UP_R = P(.330, .400, .080), P(-.330, .400, .080)
_HIP_L = P(.250, -.130, .110)                                       # down by her side
_LIPS_R = P(-.045, .150, .270)                                      # her right hand at her lips
_BLOWN_R = P(-.120, -.040, .640)                                    # ... and out, palm up, at the enemy: a kiss blown

# per clip: turn = her own turn on top of Typhon's, degrees about her neck (0 = the good side where his front face is);
# tilt = the head's (nod, roll) on the bust; hl / hr = the wrists; smile = the frames the bad side tries the good side's smile
_COY = [(0, (0, 0)), (8, (4, 9)), (16, (4, -9)), (24, (2, 7)), (29, (0, 0))]
CLIPS = {
    # she arrives in the flash, the good side to FF7's close camera, her hands coming up to her face
    0: {"turn": [(0, 0)], "tilt": [(0, (0, 0)), (7, (-5, 0)), (14, (0, 0))],
        "hl": [(0, _UP_L), (14, _FRAME_L)], "hr": [(0, _UP_R), (14, _FRAME_R)], "smile": []},
    # lovely: hands either side of her face, the head tilting one way and the other
    1: {"turn": [(0, 0)], "tilt": _COY,
        "hl": [(0, _FRAME_L), (29, _FRAME_L)], "hr": [(0, _FRAME_R), (20, _FRAME_R), (29, _LIPS_R)], "smile": []},
    # a kiss blown at the enemy: FF7's fire leaves from in front of her lips
    2: {"turn": [(0, 0)], "tilt": [(0, (0, 0)), (8, (6, 0)), (16, (-4, 0)), (60, (-4, 0)), (69, (0, 0))],
        "hl": [(0, _FRAME_L), (14, _HIP_L), (60, _HIP_L), (69, _CHIN_L)],
        "hr": [(0, _LIPS_R), (9, _LIPS_R), (16, _BLOWN_R), (58, _BLOWN_R), (69, _CHIN_R)], "smile": []},
    # chin on her hands, pleased (FF7's close shot of her from 23.1 s)
    3: {"turn": [(0, 0)], "tilt": [(0, (0, 0)), (10, (3, 8)), (20, (3, -8)), (29, (0, 0))],
        "hl": [(0, _CHIN_L)], "hr": [(0, _CHIN_R)], "smile": []},
    # FF7 turns her round: the other side comes into the light, and she presents it: ta-da
    4: {"turn": [(0, 0)], "tilt": [(0, (0, 0))],
        "hl": [(0, _CHIN_L), (12, _CHIN_L), (22, _WIDE_L), (29, _WIDE_L)], "hr": [(0, _CHIN_R), (12, _CHIN_R), (22, _WIDE_R), (29, _WIDE_R)], "smile": []},
    # under FF7's cycling lights, the bad side to the camera: the same routine as before, hands by her face, the tilts, the smile
    5: {"turn": [(0, 0)], "tilt": [(0, (0, 0)), (8, (0, 0)), (15, (4, 9)), (22, (4, -9)), (29, (2, 7)), (34, (0, 0))],
        "hl": [(0, _WIDE_L), (5, _WIDE_L), (12, _FRAME_L), (34, _FRAME_L)], "hr": [(0, _WIDE_R), (5, _WIDE_R), (12, _FRAME_R), (34, _FRAME_R)],
        "smile": [(13, 34)]},
    6: {"turn": [(0, 0)], "tilt": [(0, (0, 0))], "hl": [(0, _FRAME_L), (6, _WIDE_L), (13, _WIDE_L)], "hr": [(0, _FRAME_R), (6, _WIDE_R), (13, _WIDE_R)],
        "smile": [(0, 13)]},
}


def performance(clip: int):
    his = ff7_body(clip)
    keys = CLIPS[clip]

    def at(f: int):
        k = min(f, len(his) - 1)
        spin, mid = his[k]
        own = float(kit.keyed(keys["turn"], f))
        nod, roll = kit.keyed(keys["tilt"], f)
        bust_r = spin @ kit.ry(own)
        pose = {"bust": bust_r, "head": turn(nod, 0, roll)}
        smiling = any(a <= f <= b for a, b in keys["smile"])
        pose["bad_shut"], pose["bad_smile"] = (HIDDEN, SHOWN) if smiling else (SHOWN, HIDDEN)
        fig = HUMAN.fk(pose)
        r, j = fig["head"]
        place = mid - (j + r @ HEAD_MID)
        fig = HUMAN.fk(pose, place)
        root = fig["bust"][1]
        for side, sx in (("l", 1.0), ("r", -1.0)):
            target = root + bust_r @ kit.keyed(keys["h" + side], f)
            elbow = bust_r @ np.array([.9 * sx, -.45, -.1])
            upper, fore = kit.reach(fig["upper_" + side][1], target, UPPER, FORE, elbow, bust_r @ FWD)
            pose["world:upper_" + side], pose["world:fore_" + side], pose["world:hand_" + side] = upper, fore, fore
        return pose, place
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "bust")
    return kit.build(FILE, HUMAN, BIND, meshes, {c: (performance(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/two_face.py", "cameo": "Bad Lighting", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/bad-lighting)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/typhon/)")
    a = ap.parse_args()
    out = (a.out / "TUPON.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    if a.cards:
        kit.cards(out, CARDS, "two-face", "Bad Lighting (Typhon's summon, TUPON)", "anim01", 12, [0, 12, 24], (2, 4, 6), [12],
                  more={"anim02": [10, 30, 50], "anim04": [0, 14, 29], "anim05": [5, 17, 30]})
    if a.sheet:
        kit.preview(out, out.with_name("TUPON-turn.png"), "anim01", [12], yaws=(0, 45, 90, 135, 180, 225, 270, 315), size=(190, 240), close=True,
                    title="Bad Lighting (TUPON): all round")
        kit.preview(out, out.with_name("TUPON-faces.png"), "anim01", [12], yaws=(0, 30, 180, 210), size=(380, 380), only=(2, 4, 6),
                    title="Bad Lighting (TUPON): the good side, the bad side")


if __name__ == "__main__":
    main()

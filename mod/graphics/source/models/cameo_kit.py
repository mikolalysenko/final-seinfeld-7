"""A person on a summon creature's skeleton: the kit the re-shot cameos are built with (T243).

Mikola, 2026-11-11: "the current summons are just palette swaps, they need actual models";
"for each of them we will need a custom animation and model". And on how models get made:
"i think making the models by hand or adjusting the old assets is more reliable".

A summon creature is a battle-model container inside its effect overlay (docs/SUMMONS.md): a
skeleton whose bones each carry one rigid mesh, and one or more clips (a root position and a
rotation per bone, 15 frames a second) that the effect plays. FF7's Shiva, Ifrit and Ramuh
are not people in clothes, and their clips are their own performances, so a cameo needs
both made new: a figure on the creature's bones, and clips written for that figure.

This module is the shared part of that; each cameo's recipe (pool_george.py, ...) says who.

* **The figure** (`Human`): rigid parts in a tree (a pelvis, a chest, a head, arms, legs, and
  whatever else the cameo needs: a mouth that can be hidden, coat tails), each with a joint in
  its parent's frame. Its measures are the recipe's.
* **The parts' polygons** (`Source`): FF7's own, read from the base disc when the recipe runs:
  a party member's torso, arms, legs and hands (`Source.part` stands each one up straight,
  whatever stance its model is stored in), scaled to the figure and repainted with FF7's
  light-to-dark gradients kept (`Soup.paint`). What FF7 has no polygons for (hair, a towel, a
  baton, the eyes and mouth) is a few flat-shaded facets (`facets`, `tube`, `eye`, `mouth`).
* **The skeleton** (`Binding`): which creature bone carries which part, and how the creature's
  spare joints reach from one part to the next (`aim`: one bone pointing at a joint; `ik`: two
  runs of bones bending like an elbow). The creature's bone tree, bone count and clip count
  stay FF7's (the overlay's code reads them); bone lengths change within what the importer
  allows (a third to three times FF7's).
* **The performance**: a function from the frame number to a pose (degrees per part, the
  root's place), solved into the creature's own rotations (`solve`) and written as its clips.
* **The file** (`build`): the creature's container exported as a .glb with the new meshes,
  lengths and clips, `extras.fs7_animation_import` naming the clips, and an empty mesh on
  every bone that carries nothing now (the importer keeps FF7's polygons on a bone the file
  does not mention). `check` imports it back onto FF7's creature, as the build does, and
  compares.

Frames. The recipes work in the figure's frame: X to its left, Y up, Z forward, FF7 units
(512 to the metre). FF7's model space is (X, -Y, -Z): creatures face -z and y is down.

Nothing from the disc is stored but the model a recipe writes.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("FS7_ROOT") or Path(__file__).resolve().parents[4])
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "mod" / "graphics" / "source" / "models"))

FLIP = np.diag([1.0, -1.0, -1.0])            # the figure's frame <-> FF7 model space (a half turn about X)
UP, DOWN = np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])
FWD, BACK = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
LEFT, RIGHT = np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])
FPS = 15


# -- rotations -------------------------------------------------------------------------------

def rx(deg: float) -> np.ndarray:
    """About X (the figure's left): positive tips the top of an upright part forward."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(deg: float) -> np.ndarray:
    """About Y (up): positive turns the front towards the figure's left."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(deg: float) -> np.ndarray:
    """About Z (forward): positive leans the top of an upright part to the figure's right."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def turn(pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """A part's rotation from degrees: yaw, then pitch, then roll about its own axes."""
    return ry(yaw) @ rx(pitch) @ rz(roll)


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def frame_of(axis, hint) -> np.ndarray:
    """An orthonormal basis (columns): `axis`, `hint` made square to it, their cross product."""
    a = unit(axis)
    h = np.asarray(hint, float) - np.dot(hint, a) * a
    if np.linalg.norm(h) < 1e-6:
        h = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < .9 else np.cross(a, [0, 1.0, 0])
    h = unit(h)
    return np.column_stack([a, h, np.cross(a, h)])


def align(axis, hint, to_axis, to_hint) -> np.ndarray:
    """The rotation that takes `axis` to `to_axis` exactly and `hint` as near `to_hint` as that allows."""
    return frame_of(to_axis, to_hint) @ frame_of(axis, hint).T


# -- triangles -------------------------------------------------------------------------------

@dataclass
class Soup:
    """Triangles of one part: corners (T, 3, 3) in the figure's frame, relative to the part's
    joint, and their stored colours (T, 3, 3), sRGB 0-255 as FF7 keeps them."""
    pos: np.ndarray
    col: np.ndarray

    def __len__(self) -> int:
        return len(self.pos)

    def copy(self) -> "Soup":
        return Soup(self.pos.copy(), self.col.copy())

    @staticmethod
    def join(parts: list["Soup"]) -> "Soup":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Soup(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))
        return Soup(np.concatenate([p.pos for p in parts]), np.concatenate([p.col for p in parts]))

    def take(self, sel) -> "Soup":
        return Soup(self.pos[sel].copy(), self.col[sel].copy())

    def without_backing(self, patch: "Soup") -> "Soup":
        """Remove a skin triangle that an opaque face patch will replace, before subdivision."""
        covered = {tuple(sorted(map(tuple, tri))) for tri in patch.pos}
        return self.take([tuple(sorted(map(tuple, tri))) not in covered for tri in self.pos])

    def moved(self, by) -> "Soup":
        return Soup(self.pos + np.asarray(by, float), self.col.copy())

    def turned(self, r: np.ndarray) -> "Soup":
        return Soup(self.pos @ np.asarray(r, float).T, self.col.copy())

    def scaled(self, x: float, y: float | None = None, z: float | None = None) -> "Soup":
        k = np.array([x, x if y is None else y, x if z is None else z], float)
        s = Soup(self.pos * k, self.col.copy())
        if k.prod() < 0:
            s.pos = s.pos[:, [0, 2, 1]]
            s.col = s.col[:, [0, 2, 1]]
        return s

    def mirrored(self) -> "Soup":
        """The part for the other side of the body."""
        return self.scaled(-1, 1, 1)

    @property
    def centres(self) -> np.ndarray:
        return self.pos.mean(1)

    def paint(self, colour, sel=None, keep: float = .6, lo: float = .55, hi: float = 1.45) -> "Soup":
        """Triangles `sel` (all) in `colour`, each corner as much lighter or darker than the
        part's middle as FF7 shaded it (`keep`: how much of that gradient stays). In place."""
        sel = np.ones(len(self), bool) if sel is None else np.asarray(sel, bool)
        if sel.any():
            lum = self.col[sel].mean(-1)
            mid = max(float(np.median(lum)), 1.0)
            f = np.clip((np.maximum(lum, 1) / mid) ** keep, lo, hi)
            self.col[sel] = np.clip(np.asarray(colour, float) * f[..., None], 0, 255)
        return self

    def bulge(self, fn) -> "Soup":
        """Every corner moved by `fn(points (N, 3)) -> points`. In place."""
        self.pos = fn(self.pos.reshape(-1, 3)).reshape(self.pos.shape)
        return self


OUTWARD = -1.0      # sign of (normal . outward) for a front face in the figure's frame; FF7 winds front faces clockwise


def facets(tris, cols, centre=None, lit: tuple[float, float] | None = None) -> Soup:
    """Flat triangles with a colour per triangle or per corner, wound to face away from `centre`
    (the middle of the points if none). `lit`: (from above, from the front) shading, 0-1."""
    pos = np.array(tris, float).reshape(-1, 3, 3)
    col = np.array(cols, float)
    if col.ndim == 1:
        col = np.tile(col, (len(pos), 3, 1))
    elif col.ndim == 2:
        col = np.repeat(col[:, None], 3, 1)
    centre = pos.reshape(-1, 3).mean(0) if centre is None else np.asarray(centre, float)
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    flip = (n * (pos.mean(1) - centre)).sum(1) * OUTWARD < 0
    pos[flip], col[flip] = pos[flip][:, [0, 2, 1]], col[flip][:, [0, 2, 1]]
    if lit is not None:
        n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]) * OUTWARD
        n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
        shade = 1 + lit[0] * n[:, 1] * .5 + lit[1] * n[:, 2] * .5
        col = np.clip(col * shade[:, None, None], 0, 255)
    return Soup(pos, col)


def quad(a, b, c, d) -> list:
    """Two triangles for the corners a, b, c, d in order round the quad."""
    return [(a, b, c), (a, c, d)]


def tube(points, radii, colour, sides: int = 6, caps: bool = True, lit=(.5, .3), twist: float = 0.0,
         squash: float = 1.0, follow_path: bool = False) -> Soup:
    """A faceted tube along `points` with a radius (or (rx, rz)) at each; `colour`: one, or one per ring."""
    pts = np.array(points, float)
    rad = np.array(radii, float)
    if rad.ndim == 1:
        rad = np.column_stack([rad, rad * squash])
    cols = np.array(colour, float)
    if cols.ndim == 1:
        cols = np.tile(cols, (len(pts), 1))
    rings = []
    previous = None
    for i, p in enumerate(pts):
        d = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)])
        hint = FWD if abs(d[2]) < .9 else UP
        # Transport the previous ring axis around bends to keep adjacent rings in phase.
        f = frame_of(d, previous if follow_path and previous is not None else hint)
        previous = f[:, 1]
        ring = [p + f[:, 1] * rad[i][1] * math.cos(a) + f[:, 2] * rad[i][0] * math.sin(a)
                for a in (twist + math.tau * k / sides for k in range(sides))]
        rings.append(ring)
    tris, tc = [], []
    for i in range(len(rings) - 1):
        for k in range(sides):
            a, b, c, d = rings[i][k], rings[i][(k + 1) % sides], rings[i + 1][(k + 1) % sides], rings[i + 1][k]
            tris += quad(a, b, c, d)
            tc += [[cols[i], cols[i], cols[i + 1]], [cols[i], cols[i + 1], cols[i + 1]]]
    if caps:
        for i in (0, len(rings) - 1):
            for k in range(1, sides - 1):
                tris.append((rings[i][0], rings[i][k], rings[i][k + 1]))
                tc.append([cols[i]] * 3)
    centre = pts.mean(0)
    if follow_path:
        # A single point can lie outside a bent tube. Wind each strip away from its own axis.
        centre = np.repeat((pts[:-1] + pts[1:]) / 2, 2 * sides, axis=0)
        if caps:
            centre = np.vstack([centre, np.repeat([pts[1], pts[-2]], sides - 2, axis=0)])
    return facets(tris, tc, centre, lit)


def box(lo, hi, colour, lit=(.5, .3)) -> Soup:
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]
    tris = [t for f in faces for t in quad(*(c[i] for i in f))]
    return facets(tris, colour, None, lit)


def tiles(us, vs, place, colour, centre, lit: tuple[float, float] | None = None) -> Soup:
    """A wall tiled from the cells of a grid: `place(u, v)` is a corner, `colour(i, j)` the colour of cell i, j (or
    (low, high), shaded along v; None: no polygon). A marking drawn as cells of the wall it is on lies on nothing,
    so the engine's depth sort has nothing to get wrong (a patch laid over a larger polygon comes and goes as the
    camera turns: the two are sorted by their own middles)."""
    parts = []
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            c = colour(i, j)
            if c is None:
                continue
            low, high = c if isinstance(c[0], (tuple, list, np.ndarray)) else (c, c)
            a, b, c2, d = place(us[i], vs[j]), place(us[i + 1], vs[j]), place(us[i + 1], vs[j + 1]), place(us[i], vs[j + 1])
            parts.append(facets(quad(a, b, c2, d), [[low, low, high], [low, high, high]], centre, lit))
    return Soup.join(parts)


# -- FF7's own polygons ----------------------------------------------------------------------

class Source:
    """One of FF7's battle models at the first frame of a clip: its bones' polygons and joints
    in the figure's frame (X left, Y up, Z forward)."""

    def __init__(self, model, clip: int | None = None, frame: int = 0):
        self.model = model
        body, _, _ = model.clips()
        pos, rots = body[min(body) if clip is None else clip][1].frames[frame]
        self.mats = model.skeleton.rest(rots, pos)

    @classmethod
    def party(cls, name: str, **kw) -> "Source":
        from fs7 import battlemodel as bm, config
        from fs7.disc import Disc
        disc = Disc.open(config.base_bin(1))
        try:
            return cls(bm.load(disc, name), **kw)
        finally:
            disc.close()

    def joint(self, bone: int) -> np.ndarray:
        return FLIP @ self.mats[bone][:3, 3]

    def direction(self, bone: int) -> np.ndarray:
        """Where the bone runs (towards its children)."""
        ln = self.model.skeleton.bones[bone].length
        return unit(FLIP @ self.mats[bone][:3, :3] @ np.array([0.0, 0, ln]))

    def local(self, bone: int, axis) -> np.ndarray:
        """One of the bone's own axes, in the figure's frame."""
        return FLIP @ self.mats[bone][:3, :3] @ np.asarray(axis, float)

    def soup(self, bone: int) -> Soup:
        """The bone's untextured polygons where the model holds them."""
        mesh = self.model.skeleton.bones[bone].mesh
        tris = [c for group, _, c in (mesh.triangles() if mesh is not None else []) if group != "tex"]
        if not tris:
            return Soup(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))
        pos = np.array([[p for p, _ in t] for t in tris], float)
        col = np.array([[c for _, c in t] for t in tris], float)
        m = FLIP @ self.mats[bone][:3, :3]
        return Soup(pos @ m.T + self.joint(bone), col)

    def part(self, bone: int, axis=DOWN, hint=None, to=FWD, joint: int | None = None, more: tuple[int, ...] = ()) -> Soup:
        """The bone's polygons (and `more` bones' with them) stood up straight: the bone runs along
        `axis` from the origin, and `hint` (a direction in the stored pose; default the bone's own
        +y, the front of FF7's spine bones) faces `to`."""
        d = self.direction(bone)
        h = self.local(bone, (0, 1, 0)) if hint is None else np.asarray(hint, float)
        c = align(d, h, axis, to)
        s = Soup.join([self.soup(b) for b in (bone, *more)])
        return s.moved(-self.joint(bone if joint is None else joint)).turned(c)

    def hinge(self, upper: int, lower: int) -> np.ndarray:
        """The way a limb's lower bone folds on its upper one, square to the upper bone: forward for
        an elbow, backward for a knee."""
        a, b = self.direction(upper), self.direction(lower)
        return unit(b - np.dot(b, a) * a)

    def limb(self, upper: int, lower: int, end: int, folds=FWD, more: tuple[int, ...] = ()) -> tuple[Soup, Soup, Soup]:
        """An arm or a leg hanging straight down: upper part, lower part, hand or foot (each from its own
        joint), the side it folds towards facing `folds`."""
        h = np.cross(self.direction(upper), self.direction(lower))
        out = []
        for b in (upper, lower):
            d = self.direction(b)
            out.append(self.part(b, DOWN, np.cross(h, d), folds))
        d = self.direction(lower)
        c = align(d, np.cross(h, d), DOWN, folds)                  # the end keeps its place on the lower part
        s = Soup.join([self.soup(b) for b in (end, *more)])
        out.append(s.moved(-self.joint(end)).turned(c))
        return tuple(out)

    def length(self, bone: int) -> float:
        return abs(self.model.skeleton.bones[bone].length)


def from_fp(s) -> Soup:
    """A face_pass Soup (glTF winding, linear colours) as one of these (FF7's winding, stored colours)."""
    return Soup(np.asarray(s.pos, float)[:, [0, 2, 1]].copy(), np.asarray(s.srgb, float)[:, [0, 2, 1]].copy())


class Face:
    """Cid's head as jerry_ff7.cid_face leaves it (goggles, cigarette, pack, stubble and hair off): the
    face FF7 gives an adult, for a cameo's head. In the face's frame (x across, y up, z out of the face,
    from the neck joint), metres; `scaled` gives figure units.

    FF7 draws Cid's eyes and mouth as textured polygons; a summon creature has no such texture (Shiva's
    is 244 x 42 of her own face), so here those polygons become plain skin and the eyes, brows and mouth
    are small polygons laid on them: `shape` and `stroke` take points in the pixels of FF7's 64 x 64 eye
    or mouth cell (the nose at the cell's left edge, so one drawing serves both eyes) and put them on the
    face where those texels were."""

    CELL = 64

    def __init__(self, jaw: float = .14, nose=(.006, .003), strap=(12, 8, 8), tone=(1.0, 1.0, 1.0)):
        import jerry_ff7 as jf
        with tempfile.TemporaryDirectory() as tmp:
            cid = jf.ff7_model(Path(tmp), "CID")
            skin, eyes, mouth, base, _ = jf.cid_face(cid, jaw=jaw, nose=nose, strap=strap)
            size = np.array(cid.image("ff7_tex_pal1").size, float)
        dark = skin.srgb.mean((1, 2)) < 40                  # the strap round the back: under the hair
        self.base = np.clip(np.asarray(base, float) * tone, 0, 255)
        self.skin = from_fp(skin)
        self.skin.col = np.where(dark[:, None, None], self.skin.col, np.clip(self.skin.col * np.asarray(tone, float), 0, 255))
        self.cells = {}
        for name, s, u0 in (("eye", eyes, 0.0), ("mouth", mouth, 64.0)):
            uv = (np.asarray(s.uv, float) % 1.0) * size - [u0, 0.0]
            self.cells[name] = (np.asarray(s.pos, float), uv)
        self.jf = jf

    def patch(self, shade: float = 1.0) -> Soup:
        """The eye and mouth polygons as plain skin, lit from the figure's left as FF7 lights the face."""
        pos = np.concatenate([self.cells["eye"][0], self.cells["mouth"][0]])
        col = np.clip(self.base * shade * (1 + self.jf.SIDE_LIGHT * pos[..., 0:1]) * np.where(pos[..., 1:2] > .12, .94, 1.0), 0, 255)
        return facets(pos, col, self.jf.SKULL)

    def at(self, u: float, v: float, side: int = 1, cell: str = "eye") -> tuple[np.ndarray, np.ndarray]:
        """Where texel (u, v) of FF7's cell lies on the face, and the face's normal there. `side`: +1 the
        figure's left eye, -1 its right (the mouth cell has one side)."""
        pos, uv = self.cells[cell]
        best = None
        for p, t in zip(pos, uv):
            if cell == "eye" and np.sign(p[:, 0].mean()) != side:
                continue
            m = np.array([[t[1][0] - t[0][0], t[2][0] - t[0][0]], [t[1][1] - t[0][1], t[2][1] - t[0][1]]])
            if abs(np.linalg.det(m)) < 1e-9:
                continue
            b1, b2 = np.linalg.solve(m, [u - t[0][0], v - t[0][1]])
            b = np.array([1 - b1 - b2, b1, b2])
            out = float(np.clip(-b, 0, None).sum())            # 0 inside the triangle
            if best is None or out < best[0]:
                n = np.cross(p[1] - p[0], p[2] - p[0])
                n = unit(n * np.sign(n[2] if abs(n[2]) > 1e-12 else 1))
                best = (out, b @ p, n)
        return best[1], best[2]

    def shape(self, points, colour, off: float = .004, side: int = 1, cell: str = "eye") -> Soup:
        """A filled outline (cell pixels, in order round it) `off` metres proud of the face."""
        pts = [self.at(u, v, side, cell) for u, v in points]
        p = [q + n * off for q, n in pts]
        tris = [(p[0], p[k], p[k + 1]) for k in range(1, len(p) - 1)]
        cols = np.array(colour, float)
        if cols.ndim == 2:
            cols = np.array([[cols[0], cols[k], cols[k + 1]] for k in range(1, len(p) - 1)])
        return facets(tris, cols, self.jf.SKULL)

    def stroke(self, line, width, colour, off: float = .005, side: int = 1, cell: str = "eye") -> Soup:
        """A line (cell pixels) `width` pixels thick (one width, or one per point)."""
        line = np.array(line, float)
        w = np.broadcast_to(np.asarray(width, float), (len(line),))
        tris = []
        edge = []
        for i, q in enumerate(line):
            d = unit(line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)])
            nrm = np.array([-d[1], d[0]])
            edge.append((q + nrm * w[i] / 2, q - nrm * w[i] / 2))
        for (a0, a1), (b0, b1) in zip(edge, edge[1:]):
            q = [self.at(u, v, side, cell) for u, v in (a0, b0, b1, a1)]
            p = [x + n * off for x, n in q]
            tris += quad(*p)
        return facets(tris, colour, self.jf.SKULL)

    def both(self, fn) -> Soup:
        """`fn(side)` for the left eye and the right."""
        return Soup.join([fn(1), fn(-1)])


# -- the figure ------------------------------------------------------------------------------

@dataclass
class Part:
    parent: str | None
    at: tuple[float, float, float]        # its joint, in the parent's frame


class Human:
    """Rigid parts in a tree. A pose is {part: rotation relative to its parent} (missing: none);
    the root part also takes the figure's place."""

    def __init__(self, parts: dict[str, Part]):
        self.parts = parts

    def fk(self, pose: dict[str, np.ndarray], place=(0, 0, 0)) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{part: (world rotation, world joint)} in the figure's frame."""
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, p in self.parts.items():
            r = np.asarray(pose.get(name, np.eye(3)), float)
            if p.parent is None:
                out[name] = (r, np.asarray(place, float) + np.asarray(p.at, float))
            else:
                pr, pj = out[p.parent]
                world = pose.get("world:" + name)
                out[name] = (np.asarray(world, float) if world is not None else pr @ r, pj + pr @ np.asarray(p.at, float))
        return out


def two_link(start, target, la: float, lb: float, pole) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directions of two links of lengths la, lb from `start` reaching `target` (as near as they
    can), the joint between them pushed towards `pole`; and that joint."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    d = target - start
    dist = float(np.clip(np.linalg.norm(d), abs(la - lb) + 1e-3, la + lb - 1e-3))
    dh = unit(d) if np.linalg.norm(d) > 1e-9 else DOWN
    cos_a = (la * la + dist * dist - lb * lb) / (2 * la * dist)
    a = math.acos(float(np.clip(cos_a, -1, 1)))
    p = np.asarray(pole, float) - np.dot(pole, dh) * dh
    p = unit(p) if np.linalg.norm(p) > 1e-6 else frame_of(dh, FWD)[:, 1]
    da = math.cos(a) * dh + math.sin(a) * p
    mid = start + la * da
    return da, unit(start + dist * dh - mid), mid


def hang(d, front=FWD) -> np.ndarray:
    """The world rotation of a part that hangs down at rest (an arm, a leg) when it runs along `d`,
    its front turned as near `front` as that allows."""
    y = -unit(d)
    z = np.asarray(front, float) - np.dot(front, y) * y
    z = unit(z) if np.linalg.norm(z) > 1e-6 else frame_of(y, UP)[:, 1]
    return np.column_stack([np.cross(y, z), y, z])


def reach(start, target, upper: float, lower: float, bend, front=FWD) -> tuple[np.ndarray, np.ndarray]:
    """World rotations of a limb's upper and lower part (lengths `upper`, `lower`) from `start` so its
    end is at `target`, the elbow or knee pushed towards `bend`."""
    da, db, _ = two_link(start, target, upper, lower, bend)
    return hang(da, front), hang(db, front)


@dataclass
class Binding:
    """How a creature's skeleton carries the figure.

    carry: {bone: (part, axis)}: the bone holds that part's polygons and runs along `axis` (a
        direction in the part's frame) from the part's joint.
    aim:   {bone: (part, point)}: a bare bone pointing at `point` of that part's frame.
    ik:    [(bones a, bones b, part, point, pole)]: two straight runs of bare bones, a then b,
        reaching `point` of that part, the bend pushed towards `pole` (a direction in the frame of
        the part the run starts on, or in the figure's root frame).
    Every other bone lies straight along its parent and carries nothing."""
    carry: dict[int, tuple[str, np.ndarray]]
    aim: dict[int, tuple[str, tuple[float, float, float]]] = field(default_factory=dict)
    ik: list[tuple[tuple[int, ...], tuple[int, ...], str, tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=list)
    lengths: dict[int, int] = field(default_factory=dict)      # bone -> new length (negative, as FF7's)

    def basis(self, bone: int) -> np.ndarray:
        """Columns: the bone's own x, y, z in its part's frame (its length runs along -z)."""
        axis = unit(self.carry[bone][1])
        y = FWD if abs(axis[2]) < .9 else UP
        y = unit(y - np.dot(y, axis) * axis)
        z = -axis
        return np.column_stack([np.cross(y, z), y, z])


def _with_z(z) -> np.ndarray:
    """A rotation (FF7 space) whose third column is `z`."""
    z = unit(z)
    y = np.array([0.0, 1, 0]) if abs(z[1]) < .9 else np.array([1.0, 0, 0])
    y = unit(y - np.dot(y, z) * z)
    return np.column_stack([np.cross(y, z), y, z])


def solve(parents: list[int], lengths: list[int], bind: Binding, fig: dict[str, tuple[np.ndarray, np.ndarray]],
          root_place) -> tuple[list[np.ndarray], list[np.ndarray], dict[int, float]]:
    """World rotations and origins (FF7 space) of every creature bone for one posed figure, and how
    far (units) each carrying or aiming bone is from where its part needs it."""
    n = len(parents)
    rot: list = [None] * n
    org: list = [None] * n
    miss: dict[int, float] = {}
    rot[0], org[0] = np.eye(3), FLIP @ np.asarray(root_place, float)
    chains = {}
    for a, b, part, point, pole in bind.ik:
        chains[a[0]] = (a, b, part, point, pole)
    for i in range(1, n):
        p = parents[i]
        org[i] = org[p] + rot[p] @ np.array([0.0, 0, lengths[p]])
        if rot[i] is not None:                       # set by an ik run
            continue
        if i in bind.carry:
            part, _ = bind.carry[i]
            r, j = fig[part]
            rot[i] = FLIP @ r @ bind.basis(i)
            miss[i] = float(np.linalg.norm(org[i] - FLIP @ j))
        elif i in bind.aim:
            part, point = bind.aim[i]
            r, j = fig[part]
            d = FLIP @ (j + r @ np.asarray(point, float)) - org[i]
            rot[i] = _with_z(-d)
            miss[i] = abs(float(np.linalg.norm(d)) - abs(lengths[i]))
        elif i in chains:
            a, b, part, point, pole = chains[i]
            r, j = fig[part]
            target = FLIP @ (j + r @ np.asarray(point, float))
            la, lb = sum(abs(lengths[k]) for k in a), sum(abs(lengths[k]) for k in b)
            da, db, _ = two_link(org[i], target, la, lb, FLIP @ np.asarray(pole, float))
            for k in a:
                rot[k] = _with_z(-da)
            for k in b:
                rot[k] = _with_z(-db)
            reach = float(np.linalg.norm(target - org[i]))
            miss[i] = max(0.0, reach - (la + lb), abs(la - lb) - reach)
        else:
            rot[i] = rot[p]
    return rot, org, miss


def _angles(m: np.ndarray, ref) -> tuple[int, int, int]:
    """FF7's (x, y, z) in 1/4096 turns for rotation `m` = Ry Rx Rz, on the branch nearest `ref`."""
    x = math.asin(float(np.clip(-m[1, 2], -1, 1)))
    if abs(math.cos(x)) > 1e-6:
        y, z = math.atan2(m[0, 2], m[2, 2]), math.atan2(m[1, 0], m[1, 1])
    else:
        y, z = math.atan2(-m[2, 0], m[0, 0]), 0.0
    ref = np.asarray(ref, float)
    best = None
    for cand in ((x, y, z), (math.pi - x, y + math.pi, z + math.pi)):
        v = np.array(cand) * 4096 / math.tau
        v = ref + (v - ref + 2048) % 4096 - 2048
        if best is None or np.square(v - ref).sum() < np.square(best - ref).sum():
            best = v
    return tuple(int(round(float(a))) for a in best)


def clip_frames(parents, lengths, bind: Binding, human: Human, performance, frames: int) -> tuple[list, dict]:
    """The clip: [(root position, [(x, y, z) per bone])] for `performance(frame) -> (pose, place)`,
    and a report (the worst misses)."""
    out = []
    prev = [(0, 0, 0)] * len(parents)
    worst: dict[int, float] = {}
    for f in range(frames):
        pose, place = performance(f)
        fig = human.fk(pose, (0, 0, 0))
        rot, org, miss = solve(parents, lengths, bind, fig, (0, 0, 0))
        for k, v in miss.items():
            worst[k] = max(worst.get(k, 0.0), v)
        rots = []
        for i in range(len(parents)):
            local = rot[i] if i == 0 else rot[parents[i]].T @ rot[i]
            a = _angles(local, prev[i])
            if f == 0:
                a = tuple((v + 2048) % 4096 - 2048 for v in a)
            rots.append(a)
        prev = rots
        root = FLIP @ np.asarray(place, float)
        out.append((tuple(int(round(float(v))) for v in root), rots))
    return out, {"worst_miss": {f"bone{k:02d}": round(v, 1) for k, v in sorted(worst.items()) if v > 2.0}}


# -- performances ----------------------------------------------------------------------------

def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def keyed(keys: list[tuple[float, object]], f: float) -> np.ndarray:
    """A value at frame `f` from (frame, value) keys, eased from each key to the next."""
    if f <= keys[0][0]:
        return np.asarray(keys[0][1], float)
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f <= f1:
            t = ease((f - f0) / max(f1 - f0, 1e-9))
            return np.asarray(v0, float) * (1 - t) + np.asarray(v1, float) * t
    return np.asarray(keys[-1][1], float)


def wobble(f: float, speed: float, phase: float = 0.0) -> float:
    """A restless value in -1..1: three sines that never line up, `speed` cycles a second."""
    t = f / FPS * speed * math.tau
    return (math.sin(t + phase) + .6 * math.sin(2.31 * t + 1.7 * phase + 1.3) + .4 * math.sin(3.73 * t + 2.9 * phase + .4)) / 2.0


# -- writing the creature --------------------------------------------------------------------

def shade_clothing(meshes: dict[str, Soup], *names: str) -> None:
    """Bake short-range contact shadows into clothing, one rigid part at a time."""
    from surface_finish import corner_normals
    from vertex_ambient import obscurance

    for name in names:
        part = meshes[name]
        # Normalize the ray radius to the garment, since each summon has its own scale.
        span = np.ptp(part.pos.reshape(-1, 3), axis=0).max()
        triangles = part.pos / span
        area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        valid = np.linalg.norm(area, axis=1) > 1e-9
        pos = triangles[valid].reshape(-1, 3)
        normals = OUTWARD * corner_normals(pos)
        contact = obscurance(pos, normals, triangles[valid], radius=.19, samples=32)
        part.col[valid] *= (1 - .16 * np.minimum(contact, .75)).reshape(-1, 3, 1)


def to_mesh(s: Soup, basis: np.ndarray, like=None):
    """The part's triangles as an FF7 mesh in its bone's own space (`basis`: Binding.basis, the bone's
    axes in the part's frame)."""
    from fs7 import battlemodel as bm
    local = np.rint(s.pos @ basis).astype(int)                # (T, 3, 3): figure-frame part coordinates -> bone space
    col = np.clip(np.rint(s.col), 0, 255).astype(int)
    tris = []
    for t in range(len(local)):
        c = tuple((tuple(int(v) for v in local[t, k]), tuple(int(v) for v in col[t, k])) for k in range(3))
        if len({p for p, _ in c}) == 3:                       # a triangle that rounds to a line draws nothing
            tris.append(("color", 0, c))
    return bm.build_mesh(tris, like) if tris else None


def creature(file: str):
    """FF7's creature model in MAGIC/<file>, from the base disc (an overlay's, or a knight's: KNIGHT2-14.LZS; "FROG": the
    party's frog in BATTLE.X, T248)."""
    from fs7 import config, lzss, summons
    if file == "FROG":
        from types import SimpleNamespace
        from fs7 import partyfrog
        return partyfrog.base(), SimpleNamespace(file=file, offset=partyfrog.OFFSET, end=partyfrog.END)
    from fs7.disc import Disc
    disc = Disc.open(config.base_bin(1))
    try:
        blob = disc.read(f"MAGIC/{file}")
    finally:
        disc.close()
    if file.endswith(".LZS"):
        blob = lzss.decompress(blob)
    return summons.load_model(summons.model_slot(file, blob), blob), summons.model_slot(file, blob)


def build(file: str, human: Human, bind: Binding, meshes: dict[str, Soup], performances: dict[int, tuple],
          out: Path, report: dict | None = None, keys: bool = False) -> dict:
    """Write the creature of MAGIC/<file> to `out` (.glb): FF7's container with the figure's parts on
    the bones `bind` gives them, its lengths, and one clip per slot from `performances`
    {slot: (function, frames)}. Returns the report (also in the file's extras). `keys`: round every
    rotation to the step of FF7's clip in that slot (its key: 1, 4 or 16 of 4096 a turn), as the importer
    will, so the bytes reported are the bytes the game gets (the party's frog has to fit to the byte)."""
    from dataclasses import replace

    from fs7 import battlemodel as bm
    import face_pass as fp
    ff7, slot = creature(file)
    bones = [replace(b) for b in ff7.skeleton.bones]
    parents = [b.parent for b in bones]
    for i, ln in bind.lengths.items():
        bones[i].length = int(ln)
    lengths = [b.length for b in bones]
    carried = {}
    for i, (part, _) in bind.carry.items():
        carried[i] = to_mesh(meshes[part], bind.basis(i), ff7.skeleton.bones[i].mesh)
    emptied = []
    for i, b in enumerate(bones):
        had = b.mesh is not None
        b.mesh = carried.get(i)
        if had and b.mesh is None:
            emptied.append(i)
    new = replace(ff7, sections=list(ff7.sections), skeleton=bm.Skeleton(bones, []))
    body, _, problems = ff7.clips()
    if problems:
        raise ValueError("; ".join(problems))
    rep = {"file": file, "clips": {}, "emptied": len(emptied), **(report or {})}
    retime = []
    for s, (sec, old) in sorted(body.items()):
        if s not in performances:
            raise ValueError(f"{file}: no performance for clip {s} ({len(old.frames)} frames)")
        fn, count = performances[s]
        frames, miss = clip_frames(parents, lengths, bind, human, fn, count)
        key = old.key if keys else 0
        if key:
            step = 1 << key
            frames = [(pos, [tuple(int(round(v / step)) * step for v in r) for r in rots]) for pos, rots in frames]
            # the first frame is stored whole in 12 - key bits: a value rounded up to half a turn goes round, and
            # the frames after it with it
            wrap = [tuple((v + 2048) % 4096 - 2048 - v for v in r) for r in frames[0][1]]
            frames = [(pos, [tuple(v + w for v, w in zip(r, ww)) for r, ww in zip(rots, wrap)]) for pos, rots in frames]
        new.sections[sec] = bm.Animation(key, frames, len(frames)).encode()
        rep["clips"][f"anim{s:02d}"] = {"frames": count, "ff7_frames": len(old.frames), "bytes": len(new.sections[sec]),
                                        "ff7_bytes": len(ff7.sections[sec]), **miss}
        if count != len(old.frames):
            retime.append(f"anim{s:02d}")
    raw = new.encode()
    room = slot.end - slot.offset
    tris = sum(len(b.mesh.triangles()) for b in bones if b.mesh is not None)
    rep |= {"bytes": len(raw), "slot": room, "triangles": tris,
            "ff7_triangles": sum(len(b.mesh.triangles()) for b in ff7.skeleton.bones if b.mesh is not None),
            "lengths": {f"bone{i:02d}": [ff7.skeleton.bones[i].length, ln] for i, ln in sorted(bind.lengths.items())}}
    if len(raw) > room and not getattr(slot, "knight", False):       # a knight's file is repacked and moves; an overlay's creature cannot grow
        raise ValueError(f"{file}: the creature is {len(raw)} bytes, its slot holds {room}")
    with tempfile.TemporaryDirectory() as tmp:
        g = fp.Glb(bm.export(new, Path(tmp), weapon=None, glb=True))
    nodes = g.doc["nodes"]
    for i in emptied:                              # the importer keeps FF7's mesh on a bone the file says nothing about
        name = f"bone{i:02d}"
        g.doc["meshes"].append({"name": name + "_empty", "primitives": []})
        nodes.append({"name": name + "_mesh", "mesh": len(g.doc["meshes"]) - 1})
        next(n for n in nodes if n.get("name") == name).setdefault("children", []).append(len(nodes) - 1)
    extras = g.doc.setdefault("extras", {})
    extras["fs7_animation_import"] = {"version": 1, "clips": sorted(rep["clips"]), **({"retime": retime} if retime else {})}
    extras["fs7_cameo"] = rep
    g.save(out)
    return rep


def check(file: str, glb: Path) -> dict:
    """Import `glb` onto FF7's creature as the build does; what the game gets."""
    from fs7 import battlemodel as bm, summons
    ff7, slot = creature(file)
    model, rep = bm.import_gltf(ff7, glb)
    raw = model.encode()
    body, _, problems = model.clips()
    return {"bytes": len(raw), "slot": slot.end - slot.offset, "fits": getattr(slot, "knight", False) or len(raw) <= slot.end - slot.offset,
            "changed_bones": len(rep.changed), "clips": {f"anim{s:02d}": len(a.frames) for s, (_, a) in body.items()},
            "imported_clips": list(rep.animations), "warnings": list(rep.warnings), "problems": problems,
            "budget": bm.budget_problems(ff7, model), "model": model}


# -- looking at it ---------------------------------------------------------------------------

def preview(glb: Path, out: Path, clip: str = "anim00", frames: list[int] | None = None, yaws=(0, 40, 90, 180),
            size=(240, 300), scale: int = 1, title: str = "", close: bool = False, pitch: float = 6.0,
            only: tuple[int, ...] | None = None) -> Path:
    """A sheet: each of `frames` of the clip (a row) from each of `yaws` (0 = the front). `close`: frame
    each pose on its own (the root's travel is not shown); `only`: just these bones' polygons, framed."""
    from PIL import Image
    from fs7.preview import gltfmodel, sheets
    from fs7.preview.raster import Camera, fit_camera
    from fs7.preview.render import all_points, draw
    g = gltfmodel.load(Path(glb), "battle")
    m = g.model
    a = m.anim_index(clip)
    poses = m.poses(a)
    frames = frames if frames is not None else list(range(0, len(poses), max(1, len(poses) // 6)))
    from fs7.preview.render import posed
    base = fit_camera(all_points(m, a), 0.0, pitch, size)
    rows = []
    for f in frames:
        f = min(f, len(poses) - 1)
        if close or only:
            pts = posed(m, poses[f])
            if only:
                pts = pts[np.isin(m.tris.bone, list(only))]
            base = fit_camera(pts.reshape(-1, 3), 0.0, pitch, size)
        ims = [draw(m, poses[f], Camera(base.target, base.distance, m.front + yaw, pitch, base.fov, size)) for yaw in yaws]
        rows.append(sheets.label(sheets.grid(ims, len(yaws)), f"{clip} frame {f} ({f / FPS:.1f} s)", 11))
    sheet = sheets.stack(*rows, pad=3)
    if title:
        sheet = sheets.label(sheet, title, 13)
    if scale != 1:
        sheet = sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def cards(glb: Path, folder: Path, name: str, title: str, clip: str, turn: int, poses: list[int], head: tuple[int, ...],
          faces: list[int], more: dict[str, list[int]] | None = None) -> list[Path]:
    """The review cards of a cameo creature (mod/graphics/wip/summon/<key>/, each at most 1600 px): the figure all
    round at frame `turn`, the clip's key `poses` (and `more` clips' {clip: frames}), the head at `faces`."""
    out = [preview(glb, folder / f"{name}-turnaround.png", clip, [turn], yaws=(0, 45, 90, 135, 180, 225, 270, 315),
                   size=(180, 300), close=True, title=f"{title}: all round (frame {turn} of {clip})"),
           preview(glb, folder / f"{name}-clip.png", clip, poses, yaws=(0, 40, 90, 180), size=(240, 270), close=True,
                   title=f"{title}: the clip's key poses ({clip})"),
           preview(glb, folder / f"{name}-head.png", clip, faces, yaws=(0, 35, 90, 180), size=(300, 300), only=head,
                   title=f"{title}: the head")]
    for other, frames in (more or {}).items():
        out.append(preview(glb, folder / f"{name}-{other}.png", other, frames, yaws=(0, 40, 90, 180), size=(240, 270), close=True,
                           title=f"{title}: the clip's key poses ({other})"))
    return out


def report_json(rep: dict) -> str:
    return json.dumps({k: v for k, v in rep.items() if k != "model"}, indent=1)

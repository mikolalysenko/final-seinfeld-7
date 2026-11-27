"""Faces the engine draws, on the installed field heads (T217).

    uv run python mod/graphics/source/models/face_pass.py jerry            # mod/models/field/CLOUD.glb in place
    uv run python mod/graphics/source/models/face_pass.py jerry --out X.glb --source OLD.glb

Mikola: "eyes, faces and other features use the game engine rendering pathway …
not be baked into the model but should be rendered in engine as an overlay".
The cast's field heads had FF7's eyes in a narrow band and everything else
sculpted or painted on: brows, a grin with teeth. This takes those off and
gives the head what an FF7 head has:

* eye panels that take in the forehead, so the brow comes from the FIELD.TDB
  eye image too (face_sheets.py draws them; the engine blinks them);
* a mouth panel (`mouth` material) for the face's mouth image, which the
  build shows at rest (fs7.fieldmodel.faces, `mouth = true`).

Only the head part changes. It is surgery on the installed .glb: every other
mesh, the skeleton, the clips and the extras stay byte for byte, so it runs
last in a character's chain (a head that already has `fs7_face_pass` is
refused: give --source the model from before it).

A panel is the skin polygons under the image again, textured, on the same
vertices: nothing is cut and nothing floats in front of the face. That is how
FF7's own heads carry their eyes (every textured polygon of CLOUD.BCX's head
has an untextured twin on its vertices, and the engine draws the textured one
over it), and it is the only way it fits: a part holds 255 vertices and
Jerry's, Elaine's and Kramer's heads used 243 to 253. The image keeps the
place the model's own eye polygons gave it (their x, y -> pixel map is read
back and extended), so the sheets line up with the cast's other models, which
keep their eye bands. A sculpted mouth is taken out and the hole closed
between the vertices around it. Taking the old lifted eye band and the brow
decals off frees vertices; `fit_vertices` is there for a head that still ends
up over.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fs7 import intake  # noqa: E402
from fs7.fieldmodel.gltf import Writer  # noqa: E402
from fs7.fieldmodel.scene import FACE_FLAG  # noqa: E402

FIELD = ROOT / "mod" / "models" / "field"
SHEETS = FIELD / "faces"
PX = 32
PLAIN = ("vertex colour", "ff7_color")      # untextured materials: field, battle


# -- a .glb as editable triangles ---------------------------------------------------------

@dataclass
class Soup:
    """Triangles of one part: (T, 3, n) arrays, a material name per triangle."""
    pos: np.ndarray
    nrm: np.ndarray
    col: np.ndarray            # linear, as COLOR_0 stores it
    uv: np.ndarray
    mat: np.ndarray            # (T,) object

    def take(self, sel) -> "Soup":
        return Soup(self.pos[sel], self.nrm[sel], self.col[sel], self.uv[sel], self.mat[sel])

    @staticmethod
    def join(parts: list["Soup"]) -> "Soup":
        return Soup(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("pos", "nrm", "col", "uv", "mat")))

    def __len__(self) -> int:
        return len(self.pos)

    @property
    def srgb(self) -> np.ndarray:
        return intake.linear_to_srgb(self.col) * 255

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.pos[:, 1] - self.pos[:, 0], self.pos[:, 2] - self.pos[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Glb:
    def __init__(self, path: Path):
        raw = Path(path).read_bytes()
        magic, _, _ = struct.unpack_from("<III", raw, 0)
        if magic != 0x46546C67:
            raise ValueError(f"{path}: not a .glb")
        n, _ = struct.unpack_from("<II", raw, 12)
        self.doc = json.loads(raw[20:20 + n])
        m, _ = struct.unpack_from("<II", raw, 20 + n)
        self.bin = bytearray(raw[28 + n:28 + n + m])
        self.sha = hashlib.sha256(raw).hexdigest()

    # reading
    def _acc(self, i: int) -> np.ndarray:
        a = self.doc["accessors"][i]
        bv = self.doc["bufferViews"][a["bufferView"]]
        dt = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        if bv.get("byteStride"):
            raise ValueError("interleaved buffer views are not supported")
        return np.frombuffer(bytes(self.bin[o:o + a["count"] * nc * np.dtype(dt).itemsize]), dt).reshape(a["count"], nc)

    def node(self, name: str) -> dict:
        return next(n for n in self.doc["nodes"] if n.get("name") == name and "mesh" in n)

    def soup(self, name: str, axes: np.ndarray | None = None) -> Soup:
        """A mesh node's triangles. `axes` (3 x 3, orthonormal) turns the node's own space into
        the face's (x across, y up, z out of the face): a battle model's meshes are stored in
        their bone's frame, not at rest in model space as a field model's are."""
        parts = []
        for p in self.doc["meshes"][self.node(name)["mesh"]]["primitives"]:
            at = p["attributes"]
            idx = self._acc(p["indices"]).reshape(-1, 3).astype(int)
            pos = self._acc(at["POSITION"]).astype(float)
            nrm = self._acc(at["NORMAL"]).astype(float) if "NORMAL" in at else np.zeros_like(pos)   # some kit files have none
            if axes is not None:
                pos, nrm = pos @ axes.T, nrm @ axes.T
            col = self._acc(at["COLOR_0"])[:, :3].astype(float)
            uv = self._acc(at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else np.zeros((len(pos), 2))
            mat = np.full(len(idx), self.doc["materials"][p["material"]]["name"], object)
            parts.append(Soup(pos[idx], nrm[idx], col[idx], uv[idx], mat))
        return Soup.join(parts)

    # writing
    def _view(self, data: bytes, target: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        bv = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            bv["target"] = target
        self.bin += data
        self.doc["bufferViews"].append(bv)
        return len(self.doc["bufferViews"]) - 1

    def _new(self, arr: np.ndarray, kind: str, ctype: int, target: int = 34962, minmax: bool = False) -> int:
        dt = {5123: "<u2", 5126: "<f4"}[ctype]
        arr = np.ascontiguousarray(arr, dtype=dt)
        a = {"bufferView": self._view(arr.tobytes(), target), "componentType": ctype, "count": int(arr.shape[0]),
             "type": kind}
        if minmax:
            a["min"] = [float(v) for v in arr.reshape(len(arr), -1).min(0)]
            a["max"] = [float(v) for v in arr.reshape(len(arr), -1).max(0)]
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def material(self, name: str, flag: int | None = None, png: bytes | None = None) -> int:
        """The material's index; made (textured, bound to an engine face flag) if the file has none."""
        mats = self.doc["materials"]
        for i, m in enumerate(mats):
            if m["name"] == name:
                if png is not None:
                    tex = self.doc["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
                    self.doc["images"][tex["source"]]["bufferView"] = self._view(png)
                return i
        if flag is None or png is None:
            raise KeyError(f"no material {name!r}")
        self.doc.setdefault("samplers", [{"magFilter": 9728, "minFilter": 9728}])
        self.doc.setdefault("images", []).append({"name": name, "mimeType": "image/png", "bufferView": self._view(png)})
        self.doc.setdefault("textures", []).append({"sampler": 0, "source": len(self.doc["images"]) - 1})
        mats.append({"name": name, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0,
                                                           "baseColorTexture": {"index": len(self.doc["textures"]) - 1}},
                     "extras": {"fs7_flag": flag}, "alphaMode": "MASK"})
        return len(mats) - 1

    def set_soup(self, name: str, s: Soup, axes: np.ndarray | None = None, plain: tuple[str, ...] = ("vertex colour",)) -> None:
        """Replace a mesh node's triangles (`axes` as in `soup`; `plain`: the untextured materials)."""
        node = self.node(name)
        mesh = self.doc["meshes"][node["mesh"]]
        first = mesh["primitives"][0]["attributes"]
        skinned = "JOINTS_0" in first
        if skinned:
            joints, weights = self._acc(first["JOINTS_0"])[0], self._acc(first["WEIGHTS_0"])[0]
        alpha = self.doc["accessors"][first["COLOR_0"]]["type"] == "VEC4"
        normals = "NORMAL" in first
        prims = []
        for mname in sorted(set(s.mat), key=lambda m: (m in plain, m)):
            t = s.take(s.mat == mname)
            textured = mname not in plain
            pos, nrm = t.pos.reshape(-1, 3), t.nrm.reshape(-1, 3)
            if axes is not None:
                pos, nrm = pos @ axes, nrm @ axes
            rows = np.concatenate([pos, nrm, t.col.reshape(-1, 3),
                                   t.uv.reshape(-1, 2) if textured else np.zeros((len(t) * 3, 2))], axis=1)
            keys = np.round(rows * np.array([1e6] * 3 + [1e4] * 3 + [1e5] * 3 + [1e5] * 2)).astype(np.int64)
            _, firsts, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            order = np.argsort(firsts)                     # keep the vertices in first-use order
            rank = np.empty(len(order), int)
            rank[order] = np.arange(len(order))
            v = rows[firsts[order]]
            idx = rank[inverse.reshape(-1)]
            colour = np.column_stack([v[:, 6:9], np.ones(len(v))]) if alpha else v[:, 6:9]
            at = {"POSITION": self._new(v[:, 0:3], "VEC3", 5126, minmax=True),
                  "COLOR_0": self._new(colour, "VEC4" if alpha else "VEC3", 5126)}
            if normals:
                at["NORMAL"] = self._new(v[:, 3:6], "VEC3", 5126)
            if skinned:
                at["JOINTS_0"] = self._new(np.tile(joints, (len(v), 1)), "VEC4", 5123)
                at["WEIGHTS_0"] = self._new(np.tile(weights, (len(v), 1)), "VEC4", 5126)
            if textured:
                at["TEXCOORD_0"] = self._new(v[:, 9:11], "VEC2", 5126)
            prims.append({"attributes": at, "indices": self._new(idx.reshape(-1, 1), "SCALAR", 5123, 34963),
                          "material": self.material(mname), "mode": 4})
        mesh["primitives"] = prims

    def image(self, material: str) -> Image.Image:
        """The material's texture image as stored (a battle model's is palette-indexed)."""
        m = next(m for m in self.doc["materials"] if m["name"] == material)
        tex = self.doc["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        bv = self.doc["bufferViews"][self.doc["images"][tex["source"]]["bufferView"]]
        o = bv.get("byteOffset", 0)
        return Image.open(io.BytesIO(bytes(self.bin[o:o + bv["byteLength"]])))

    def save(self, path: Path) -> Path:
        doc = copy.deepcopy(self.doc)
        w = Writer()
        intake._compact(doc, bytes(self.bin), w)
        for k, v in doc.items():
            if k not in ("buffers", "bufferViews", "accessors"):
                w.doc[k] = v
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        w.save(path)
        return path


# -- vertices ----------------------------------------------------------------------------------

UNIT = 512                       # model units per metre: positions that round together are one vertex in the game
LIMIT = 255                      # vertices a part may use


def vertices(s: Soup) -> int:
    return len(np.unique(np.round(s.pos.reshape(-1, 3) * UNIT).astype(int), axis=0))


def fit_vertices(s: Soup, hair: np.ndarray, limit: int = LIMIT) -> tuple[Soup, int]:
    """Collapse the shortest edges inside the triangles `hair` until the part has `limit`
    vertices. Only edges whose ends belong to hair alone and are not on an open border
    move, so the face, the hairline and the silhouette's rim stay where they are."""
    pos, nrm, col = s.pos.copy(), s.nrm.copy(), s.col.copy()
    alive = np.ones(len(s), bool)
    done = 0
    while True:
        q = np.round(pos.reshape(-1, 3) * UNIT).astype(int)
        uniq, ids = np.unique(q, axis=0, return_inverse=True)
        ids = ids.reshape(-1, 3)
        ids_alive = ids[alive]
        if len(np.unique(ids_alive)) <= limit:
            break
        hair_alive = hair[alive]
        other = set(np.unique(ids_alive[~hair_alive]).tolist())
        edges: dict[tuple[int, int], int] = {}
        for t in ids_alive[hair_alive]:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                if a != b:
                    k = (min(a, b), max(a, b))
                    edges[k] = edges.get(k, 0) + 1
        border = {v for (a, b), n in edges.items() if n == 1 for v in (a, b)}
        best = None
        for (a, b), n in edges.items():
            if n != 2 or a in other or b in other or a in border or b in border:
                continue
            d = float(np.linalg.norm(uniq[a] - uniq[b]))
            if best is None or d < best[0]:
                best = (d, a, b)
        if best is None:
            raise ValueError(f"{len(np.unique(ids_alive))} vertices and no hair edge left to collapse (limit {limit})")
        _, a, b = best
        hit = (ids == a) | (ids == b)                      # (T, 3)
        hit &= alive[:, None]
        mid = pos[hit].mean(0)
        pos[hit] = mid
        nrm[hit] = nrm[hit].mean(0)
        col[hit] = col[hit].mean(0)
        both = ((ids == a).any(1) & (ids == b).any(1))
        alive &= ~both                                      # triangles on the collapsed edge are now lines
        done += 1
    out = Soup(pos[alive], nrm[alive], col[alive], s.uv[alive], s.mat[alive])
    return out, done


# -- the pass ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    model: str                              # mod/models/field/<model>.glb
    sheet: str                              # mod/models/field/faces/<sheet>.png
    part: str = "part03"
    # painted or sculpted features: (name, colour, tolerance, (x0, x1, y0, y1, z0), "drop" | "fill").
    # "drop" deletes a decal lying on the skin; "fill" deletes polygons that are the surface itself
    # and closes the hole with skin between the vertices around it
    remove: tuple = ()
    eyes: bool = True                       # False: the eye polygons stay as they are (FF7's own layout shows the brow)
    brow: bool = True                       # the eye panels take the forehead polygons too (the sheet's brow)
    eye_rows: tuple[float, float] | None = None   # image rows of the eye band's (top, bottom) edge, else as found
    mouth: tuple[float, float, float, float] | None = None   # x0, y0, x1, y1: the mouth image's 32 x 15 pixels
    cuts: tuple = ()                        # (axis, value, (x0, x1, y0, y1)): split the skin there first
    frame: tuple[float, float, float, float] | None = None   # eye image pixels (x0, y0, x1, y1) to cut the skin to
    mouth_cut: bool = False                 # cut the skin to the mouth image's edges too (sculpted kit heads)
    slack: float = 6.0                      # pixels a polygon's corner may lie outside the image (it is clamped)
    hair: tuple[tuple[int, int, int], float] = ((56, 34, 23), 45)    # hair colour and tolerance (fit_vertices)


def _near(c: np.ndarray, colour, tol: float) -> np.ndarray:
    """Triangles of a colour (sRGB, every corner within `tol`), or by hue: "lips" (red) and "teeth"
    (grey-white), which hold whatever shading a recipe baked on top (the costume models' differs)."""
    if isinstance(colour, str):
        m = c.mean(1)
        rg = m[:, 0] / np.maximum(m[:, 1], 1)
        if colour == "lips":
            return (rg >= 1.5) & (m.max(1) > 45) & (m[:, 0] > m[:, 2] * 1.6)
        if colour == "teeth":
            return (rg <= 1.18) & (m.max(1) > 110)
        raise ValueError(f"unknown colour {colour!r}")
    return np.abs(c - np.asarray(colour, float)).max(axis=(1, 2)) <= tol


def _skin(s: Soup) -> np.ndarray:
    c = s.srgb.mean(1)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    return (s.mat == "vertex colour") & (r > 120) & (r > g * 1.12) & (g > b * 1.05) & (s.normal[:, 2] > .2)


def _key(p: np.ndarray) -> tuple:
    return tuple(np.round(np.asarray(p) * UNIT * 8).astype(int).tolist())


def fill_holes(head: Soup, gone: np.ndarray, skin_of=None, open_rim: bool = False) -> tuple[Soup, int]:
    """`head` without the triangles `gone`, the holes they leave closed with skin: the loops of
    edges they shared with what stays are triangulated between their own vertices (no new ones)."""
    kept = head.take(~gone)
    corner: dict[tuple, tuple] = {}                 # position -> (pos, normal, colour) of a kept corner there
    skin = (skin_of or _skin)(kept)
    skin_keys: set[tuple] = set()
    for order in (np.flatnonzero(~skin), np.flatnonzero(skin)):        # skin corners win
        for k in order:
            if kept.mat[k] not in PLAIN:
                continue
            for c in range(3):
                corner[_key(kept.pos[k, c])] = (kept.pos[k, c], kept.nrm[k, c], kept.col[k, c])
                if skin[k]:
                    skin_keys.add(_key(kept.pos[k, c]))
    kept_edges = set()
    for t in kept.pos:
        ks = [_key(v) for v in t]
        kept_edges |= {frozenset((ks[i], ks[(i + 1) % 3])) for i in range(3)}
    count: dict[frozenset, int] = {}
    for t in head.pos[gone]:
        ks = [_key(v) for v in t]
        for i in range(3):
            e = frozenset((ks[i], ks[(i + 1) % 3]))
            if len(e) == 2:
                count[e] = count.get(e, 0) + 1
    rim = [e for e, n in count.items() if n == 1 and e in kept_edges]
    if open_rim:
        # a head whose mouth was not stitched edge to edge with the skin around it (the battle
        # heads): the rim is whatever edge of the remaining front surface is now open, near the gap
        lo, hi = head.pos[gone].reshape(-1, 3).min(0) - .006, head.pos[gone].reshape(-1, 3).max(0) + .006
        uses: dict[frozenset, int] = {}
        where: dict[tuple, np.ndarray] = {}
        front = kept.normal[:, 2] > .2
        for t, plain in zip(kept.pos, np.isin(kept.mat, PLAIN) & front):
            if not plain:
                continue
            ks = [_key(v) for v in t]
            for i in range(3):
                e = frozenset((ks[i], ks[(i + 1) % 3]))
                if len(e) == 2:
                    uses[e] = uses.get(e, 0) + 1
                where[ks[i]] = t[i]
        rim = [e for e, n in uses.items() if n == 1 and all(((where[k] >= lo) & (where[k] <= hi)).all() for k in e)]
        ends: dict[tuple, int] = {}
        for e in rim:
            for k in e:
                ends[k] = ends.get(k, 0) + 1
        loose = [k for k, n in ends.items() if n == 1]
        if len(loose) == 2:                    # a chain open at one corner of the gap: close it
            rim.append(frozenset(loose))
        for k, v in where.items():
            corner.setdefault(k, (v, np.array([0.0, 0.0, 1.0]), kept.col[0, 0]))
    nxt: dict[tuple, list] = {}
    for e in rim:
        a, b = tuple(e)
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in nxt:
        if start in seen or len(nxt[start]) != 2:
            continue
        loop, prev, cur = [start], None, start
        while True:
            seen.add(cur)
            step = [v for v in nxt[cur] if v != prev]
            if not step or len(nxt[cur]) != 2:
                loop = []
                break
            prev, cur = cur, step[0]
            if cur == start:
                break
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(loop)
    new = []
    for loop in loops:
        pts = np.array([corner[k][0] for k in loop])
        xy = pts[:, :2]
        area = .5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
        idx = list(range(len(loop))) if area > 0 else list(range(len(loop)))[::-1]     # counter-clockwise from the front

        def cross(a, b, c):
            return (xy[b, 0] - xy[a, 0]) * (xy[c, 1] - xy[a, 1]) - (xy[b, 1] - xy[a, 1]) * (xy[c, 0] - xy[a, 0])

        guard = 0
        while len(idx) > 3 and guard < 1000:
            guard += 1
            best = None
            for i in range(len(idx)):
                a, b, c = idx[i - 1], idx[i], idx[(i + 1) % len(idx)]
                if cross(a, b, c) <= 1e-12:
                    continue
                if any(min(cross(a, b, q), cross(b, c, q), cross(c, a, q)) > 1e-12 for q in idx if q not in (a, b, c)):
                    continue
                # the ear with the best shape first: the least stretched triangle
                e = sorted([np.linalg.norm(xy[a] - xy[b]), np.linalg.norm(xy[b] - xy[c]), np.linalg.norm(xy[c] - xy[a])])
                score = cross(a, b, c) / (e[2] ** 2)
                if best is None or score > best[0]:
                    best = (score, i, (a, b, c))
            if best is None:
                break
            new.append(best[2])
            idx.pop(best[1])
        if len(idx) == 3:
            new.append(tuple(idx))
        # a rim vertex that no skin polygon uses (a lip's, the hairline's) would bring its own colour
        # into the fill: it takes the mean of the rim's skin corners instead
        have = [corner[k][2] for k in loop if k in skin_keys]
        mean = np.mean(have, axis=0) if have else None
        look = {k: (corner[k] if k in skin_keys or mean is None else (corner[k][0], corner[k][1], mean)) for k in loop}
        tris = [[look[loop[v]] for v in t] for t in new]
        new = []
        if tris:
            pos = np.array([[c[0] for c in t] for t in tris])
            nrm = np.array([[c[1] for c in t] for t in tris])
            col = np.array([[c[2] for c in t] for t in tris])
            plain = next((m for m in kept.mat if m in PLAIN), "vertex colour")
            kept = Soup.join([kept, Soup(pos, nrm, col, np.zeros(pos.shape[:2] + (2,)),
                                         np.full(len(pos), plain, object))])
    return kept, len(kept) - int((~gone).sum())


def cut(head: Soup, where: np.ndarray, axis: int, value: float) -> tuple[Soup, int]:
    """Split the triangles `where` that cross the line x = value (axis 0) or y = value (axis 1).
    Each crossed edge gets one vertex, shared by the pieces on both sides."""
    rows = np.concatenate([head.pos, head.nrm, head.col], axis=2)
    out, done = [], 0
    hit = where & (head.pos[..., axis].min(1) < value - 1e-6) & (head.pos[..., axis].max(1) > value + 1e-6)
    for k in np.flatnonzero(hit):
        poly = list(rows[k])
        sides = ([], [])
        for a, b in zip(poly, poly[1:] + poly[:1]):
            da, db = a[axis] - value, b[axis] - value
            sides[0 if da >= 0 else 1].append(a)
            if (da >= 0) != (db >= 0):
                at = a + (b - a) * da / (da - db)
                at[axis] = value
                sides[0].append(at)
                sides[1].append(at)
        for side in sides:
            for i in range(1, len(side) - 1):
                t = np.array([side[0], side[i], side[i + 1]])
                if np.linalg.norm(np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3])) > 2e-9:
                    out.append(t)
        done += 1
    if not out:
        return head, 0
    new = np.array(out)
    pieces = Soup(new[..., 0:3], new[..., 3:6], new[..., 6:9], np.zeros(new.shape[:2] + (2,)),
                  np.full(len(new), head.mat[np.flatnonzero(hit)[0]], object))
    return Soup.join([head.take(~hit), pieces]), done


def smooth_seams(head: Soup, under: np.ndarray) -> int:
    """The skin triangles `under` (those a panel sits on) take, at each corner, the colour the
    surrounding skin has at that vertex: the old eye band was painted flat and lighter than
    the face around it, hidden while a lifted panel covered it."""
    skin = _skin(head)
    around: dict[tuple, list] = {}
    for k in np.flatnonzero(skin & ~under):
        for c in range(3):
            around.setdefault(_key(head.pos[k, c]), []).append(head.col[k, c])
    n = 0
    for k in np.flatnonzero(under):
        for c in range(3):
            got = around.get(_key(head.pos[k, c]))
            if got:
                head.col[k, c] = np.mean(got, axis=0)
                n += 1
    return n


def twins(head: Soup, where: np.ndarray, to_px, box: tuple[float, float, float, float], roi, slack: float,
          material: str, base: tuple[float, float]) -> tuple[Soup, float, np.ndarray]:
    """The triangles `where` whose corners fall inside the image (`box`, pixels; `to_px` maps
    model x, y to pixels) again as textured polygons on the same vertices, and how much of
    `roi` (the pixels the art uses) they cover."""
    px = to_px(head.pos[..., 0], head.pos[..., 1])              # (T, 3, 2)
    x0, y0, x1, y1 = box
    ok = where & (px[..., 0] >= x0 - slack).all(1) & (px[..., 0] <= x1 + slack).all(1) & \
        (px[..., 1] >= y0 - slack).all(1) & (px[..., 1] <= y1 + slack).all(1)
    # and it must show some of the art
    rx0, ry0, rx1, ry1 = roi
    ok &= (px[..., 0].max(1) > rx0) & (px[..., 0].min(1) < rx1) & (px[..., 1].max(1) > ry0) & (px[..., 1].min(1) < ry1)
    t = head.take(ok)
    uv = px[ok].copy()
    uv[..., 0] = np.clip(uv[..., 0], x0 + .25, x1 - .25)
    uv[..., 1] = np.clip(uv[..., 1], y0 + .25, y1 - .25)
    # coverage of the art's rectangle, by rasterising the twins at 4 samples a pixel
    n = 4
    gx, gy = np.meshgrid(np.arange(rx0 * n, rx1 * n) / n + .5 / n, np.arange(ry0 * n, ry1 * n) / n + .5 / n)
    hit = np.zeros(gx.shape, bool)
    for tri in uv:
        a, b, c = tri
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / d
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / d
        hit |= (w0 >= 0) & (w1 >= 0) & (w0 + w1 <= 1)
    out = Soup(t.pos.copy(), t.nrm.copy(), np.ones_like(t.pos), uv / PX + np.asarray(base, float),
               np.full(len(t), material, object))
    return out, float(hit.mean()) if hit.size else 0.0, ok


def face_pass(src: Path, out: Path, spec: Spec) -> dict:
    g = Glb(src)
    if "fs7_face_pass" in g.doc.get("extras", {}):
        raise ValueError(f"{src.name} already has its face pass: give the model from before it (--source)")
    head = g.soup(spec.part)
    report: dict = {"recipe": "mod/graphics/source/models/face_pass.py", "source_sha256": g.sha, "part": spec.part,
                    "triangles_before": len(head), "vertices_before": vertices(head), "removed": {}}
    # 1. where the model's own eye polygons put the image: x, y -> pixel, per eye slot
    old = head.take(head.mat == "eye")
    if not len(old):
        raise ValueError(f"{src.name}: no eye polygons on {spec.part}")
    maps = {}
    for slot in (0, 1) if spec.eyes else ():
        sel = (old.uv[..., 0].mean(1) >= 1) == bool(slot)
        if not sel.any():
            raise ValueError(f"{src.name}: no eye polygons in slot {slot}")
        xy = old.pos[sel].reshape(-1, 3)[:, :2]
        uv = (old.uv[sel].reshape(-1, 2) - [slot, 0]) * PX
        a = np.column_stack([xy, np.ones(len(xy))])
        coef, *_ = np.linalg.lstsq(a, uv, rcond=None)
        resid = float(np.abs(a @ coef - uv).max())
        if spec.eye_rows is not None:              # the same columns, other rows for the band's edges
            y_top, y_bot = xy[:, 1].max(), xy[:, 1].min()
            r_top, r_bot = spec.eye_rows
            coef[:, 1] = [0, (r_bot - r_top) / (y_bot - y_top), r_top - y_top * (r_bot - r_top) / (y_bot - y_top)]
        maps[slot] = (coef, float(np.sign(xy[:, 0].mean())), float(uv[:, 1].min()))
        report.setdefault("eye_map", []).append({"slot": slot, "side": maps[slot][1], "fit_error_px": round(resid, 3),
                                                 "px_per_m": [round(float(np.linalg.norm(coef[:2, 0])), 1),
                                                              round(float(np.linalg.norm(coef[:2, 1])), 1)]})
    # 2. off: the lifted eye band, sculpted brows, the grin
    drop = np.isin(head.mat, ("eye", "mouth") if spec.eyes else ("mouth",))
    report["removed"]["native panels"] = int(drop.sum())
    kept_eyes = head.take(head.mat == "eye") if not spec.eyes else None
    fill = np.zeros(len(head), bool)
    cen, srgb, front = head.pos.mean(1), head.srgb, head.normal[:, 2]
    for name, colour, tol, (x0, x1, y0, y1, z0), mode in spec.remove:
        sel = (head.mat == "vertex colour") & _near(srgb, colour, tol) & (cen[:, 0] >= x0) & (cen[:, 0] <= x1) & \
              (cen[:, 1] >= y0) & (cen[:, 1] <= y1) & (cen[:, 2] >= z0) & (front > 0)
        report["removed"][name] = {"triangles": int(sel.sum()), "how": mode}
        if mode == "drop":
            drop |= sel
        else:
            fill |= sel
    if kept_eyes is not None:
        drop |= head.mat == "eye"                  # set aside: put back untouched after the mouth
    base, gap = head.take(~drop), fill[~drop]
    head, n = fill_holes(base, gap)
    if gap.any() and n == 0:                    # a mouth that was not stitched to the skin edge to edge
        head, n = fill_holes(base, gap, open_rim=True)
    report["hole_fill_triangles"] = n
    for axis, value, (x0, x1, y0, y1) in spec.cuts:
        c = head.pos.mean(1)
        where = _skin(head) & (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
        head, n = cut(head, where, axis, value)
        report.setdefault("cuts", []).append({"axis": "xy"[axis], "at": value, "triangles_split": n})
    if spec.frame is not None:
        # a head whose polygons are larger than the image (George): split the skin along the
        # frame's edges, so whole polygons lie inside it and none drags the picture outwards
        fx0, fy0, fx1, fy1 = spec.frame
        for slot, (coef, side, _) in maps.items():
            xs = sorted(((fx0 - coef[2, 0]) / coef[0, 0], (fx1 - coef[2, 0]) / coef[0, 0]))
            ys = sorted(((fy0 - coef[2, 1]) / coef[1, 1], (fy1 - coef[2, 1]) / coef[1, 1]))
            split = 0
            for axis, value in ((0, xs[0]), (0, xs[1]), (1, ys[0]), (1, ys[1])):
                near = _skin(head) & ((head.pos[..., 0] * side) >= -1e-6).all(1) & \
                    (head.pos[..., 0].max(1) > xs[0]) & (head.pos[..., 0].min(1) < xs[1]) & \
                    (head.pos[..., 1].max(1) > ys[0]) & (head.pos[..., 1].min(1) < ys[1])
                head, n = cut(head, near, axis, value)
                split += n
            report.setdefault("frame_cuts", []).append({"slot": slot, "x": [round(v, 4) for v in xs],
                                                        "y": [round(v, 4) for v in ys], "triangles_split": split})
    if spec.mouth is not None and spec.mouth_cut:
        x0, y0, x1, y1 = spec.mouth
        split = 0
        for axis, value in ((0, x0), (0, x1), (1, y0), (1, y1)):
            near = _skin(head) & (head.pos[..., 0].max(1) > x0) & (head.pos[..., 0].min(1) < x1) & \
                (head.pos[..., 1].max(1) > y0) & (head.pos[..., 1].min(1) < y1)
            head, n = cut(head, near, axis, value)
            split += n
        report["mouth_cuts"] = {"triangles_split": split}
    # 3. the panels: textured twins of the skin under the image
    decals = []
    under = np.zeros(len(head), bool)
    for slot, (coef, side, v_top) in maps.items():
        def to_px(x, y, coef=coef):
            return np.stack([x * coef[0, 0] + y * coef[1, 0] + coef[2, 0], x * coef[0, 1] + y * coef[1, 1] + coef[2, 1]], -1)

        where = _skin(head) & ((head.pos[..., 0] * side) >= -1e-6).all(1)
        top = 0.0 if spec.brow else v_top
        slack = spec.slack
        if spec.frame is not None:
            px = to_px(head.pos[..., 0], head.pos[..., 1])
            fx0, fy0, fx1, fy1 = spec.frame
            where &= (px[..., 0] >= fx0 - .05).all(1) & (px[..., 0] <= fx1 + .05).all(1) & \
                (px[..., 1] >= fy0 - .05).all(1) & (px[..., 1] <= fy1 + .05).all(1)
            slack = .1
        d, cover, used = twins(head, where, to_px, (0, top, PX, PX), (4, max(top, 3), 28, 30), slack, "eye", (slot, 0))
        decals.append(d)
        under |= used
        report.setdefault("eye_panels", []).append({"slot": slot, "triangles": len(d), "art_covered": round(cover, 3)})
    if spec.mouth is not None:
        x0, y0, x1, y1 = spec.mouth

        def to_px_m(x, y):
            return np.stack([(x - x0) / (x1 - x0) * PX, (y1 - y) / (y1 - y0) * 15], -1)

        where, slack = _skin(head), spec.slack
        if spec.mouth_cut:
            px = to_px_m(head.pos[..., 0], head.pos[..., 1])
            where &= (px[..., 0] >= -.05).all(1) & (px[..., 0] <= PX + .05).all(1) & (px[..., 1] >= -.05).all(1) & \
                (px[..., 1] <= 15.05).all(1)
            slack = .1
        d, cover, used = twins(head, where, to_px_m, (0, 0, PX, 16), (5, 2, 27, 13), slack, "mouth", (0, 5))
        decals.append(d)
        under |= used
        report["mouth_panel"] = {"triangles": len(d), "art_covered": round(cover, 3)}
    report["seam_corners_recoloured"] = smooth_seams(head, under)
    # 4. the images the previews show: the open eye and the closed mouth
    sheet = Image.open(SHEETS / f"{spec.sheet}.png").convert("RGBA")

    def png(frame: int) -> bytes:
        buf = io.BytesIO()
        sheet.crop((frame * PX, 0, (frame + 1) * PX, PX)).save(buf, "PNG")
        return buf.getvalue()

    g.material("eye", FACE_FLAG, png(0))
    if spec.mouth is not None:
        g.material("mouth", FACE_FLAG | 1, png(5))
    out_soup = Soup.join([head] + decals + ([kept_eyes] if kept_eyes is not None else []))
    report["vertices"] = vertices(out_soup)
    if report["vertices"] > LIMIT:
        hair = (out_soup.mat == "vertex colour") & _near(out_soup.srgb, spec.hair[0], spec.hair[1])
        out_soup, n = fit_vertices(out_soup, hair)
        report["hair_edges_collapsed"] = n
        report["vertices"] = vertices(out_soup)
    g.set_soup(spec.part, out_soup)
    report["triangles_after"] = len(out_soup)
    report["sheet"] = spec.sheet
    g.doc.setdefault("extras", {})["fs7_face_pass"] = report
    g.save(out)
    return report


SPECS: dict[str, Spec] = {
    "jerry": Spec("CLOUD", "jerry", mouth=(-.125, 1.325, .125, 1.42),
                  remove=(("brows", (56, 34, 23), 40, (-.16, .16, 1.535, 1.61, .085), "drop"),
                          ("grin", "lips", 0, (-.12, .12, 1.33, 1.41, .09), "fill"),
                          ("teeth", "teeth", 0, (-.12, .12, 1.33, 1.41, .09), "fill"))),
    "elaine": Spec("TIFA", "elaine", mouth=(-.11, 1.25, .11, 1.345), cuts=((0, 0.0, (-.1, .1, 1.47, 1.62)), (1, 1.5535, (0, .13, 1.47, 1.62))),
                   remove=(("brows", (61, 33, 22), 30, (-.13, .13, 1.485, 1.535, .09), "drop"),
                           ("lips", (136, 57, 51), 30, (-.1, .1, 1.26, 1.33, .085), "fill"))),
    "kramer": Spec("YUFI", "kramer", mouth=(-.1, 1.32, .1, 1.415), hair=((76, 47, 31), 45),
                   cuts=((0, 0.0, (-.12, .12, 1.53, 1.66)),),
                   remove=(("brows", (77, 47, 31), 30, (-.1, .1, 1.57, 1.61, .06), "drop"),
                           ("lips", (132, 65, 48), 30, (-.08, .08, 1.34, 1.39, .055), "fill"))),
    # George's lenses: the old panels were cut to the rims over an uncut skull; the skull is split
    # down the middle instead and its own polygons carry the image. The wire rims stay.
    "george": Spec("BALLET", "george", mouth=(-.1, 1.42, .1, 1.515), frame=(1.5, 2, 30.5, 31.5),
                   remove=(("brow", (65, 40, 28), 12, (-.2, .2, 1.70, 1.75, .2), "drop"),
                           ("lips", (132, 64, 49), 30, (-.08, .08, 1.44, 1.5, .25), "fill"))),
    # the kit heads: FF7's own eye and mouth polygons, lifted onto a sculpted face
    "susan": Spec("EARITH", "susan", mouth=(-.09, 1.298, .09, 1.382), eyes=False, mouth_cut=True),
    "frank": Spec("CID", "frank", mouth=(-.09, 1.356, .09, 1.44), eyes=False, mouth_cut=True),
    "uncle_leo": Spec("VINCENT", "uncle_leo", mouth=(-.09, 1.391, .09, 1.475), eyes=False, mouth_cut=True),
}


def family_spec(src: Path, like: Spec, of: Path) -> Spec:
    """`like` (a main model's spec, written for the model `of`) for another model with the same head
    at another size and place: every box and rectangle is re-expressed from `of`'s eye band to `src`'s."""
    def band(path: Path):
        g = Glb(path)
        for n in g.doc["nodes"]:
            if "mesh" in n:
                s = g.soup(n["name"])
                eye = s.take(s.mat == "eye")
                if len(eye):
                    p = eye.pos.reshape(-1, 3)
                    return n["name"], float(np.abs(p[:, 0]).max()), float((p[:, 1].min() + p[:, 1].max()) / 2), float(p[:, 2].mean())
        raise ValueError(f"{path.name}: no eye polygons")

    _, u0, y0, z0 = band(of)
    part, u1, y1, z1 = band(src)
    k = u1 / u0

    def box(b):
        x_lo, x_hi, y_lo, y_hi, z_lo = b
        # some costume models' heads lean forward at rest: the depth limit is loosened, and the
        # pass only ever takes polygons that face the front
        return (x_lo * k, x_hi * k, y1 + (y_lo - y0) * k, y1 + (y_hi - y0) * k, z1 + (z_lo - z0) * k - .07 * k)

    remove = tuple((name, colour, tol, box(b), mode) for name, colour, tol, b, mode in like.remove)
    mx0, my0, mx1, my1 = like.mouth
    mouth = (mx0 * k, y1 + (my0 - y0) * k, mx1 * k, y1 + (my1 - y0) * k)
    cuts = tuple((axis, value * k if axis == 0 else y1 + (value - y0) * k,
                  (b[0] * k, b[1] * k, y1 + (b[2] - y0) * k, y1 + (b[3] - y0) * k)) for axis, value, b in like.cuts)
    return Spec(src.stem, like.sheet, part=part, remove=remove, brow=like.brow, mouth=mouth, cuts=cuts,
                slack=like.slack, hair=like.hair)


def family(name: str, like: Spec, of: Path, log=print) -> dict:
    """The face pass on every installed costume and story model of a cast member that has the main
    model's head (fs7.fieldmodel.cast.COSTUMES). A model where the pass finds no sculpted mouth or
    brow, or that fails, is left as it was and listed."""
    import shutil
    import tempfile
    from fs7.fieldmodel import cast
    done, skipped = [], {}
    for c in cast.of_subject(name):
        for inst in c.instances:
            src = FIELD / f"{inst}.glb"
            if not src.exists():
                continue
            try:
                spec = family_spec(src, like, of)
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / src.name
                    report = face_pass(src, out, spec)
                    took = sum(v["triangles"] for k, v in report["removed"].items()
                               if isinstance(v, dict) and v["how"] == "fill")
                    cover = min(p["art_covered"] for p in report["eye_panels"])
                    if took == 0 or cover < .6 or report["mouth_panel"]["triangles"] == 0 or \
                            report["hole_fill_triangles"] == 0:
                        raise ValueError(f"not this head (sculpted mouth polygons removed {took}, hole filled with "
                                         f"{report['hole_fill_triangles']}, eye art covered {cover}, "
                                         f"mouth polygons {report['mouth_panel']['triangles']})")
                    shutil.copyfile(out, src)
                done.append(inst)
            except (ValueError, KeyError, StopIteration, np.linalg.LinAlgError) as e:
                skipped[inst] = f"{c.key}: {e}"
    log(f"{name}: face pass on {len(done)} models; left alone: {len(skipped)}")
    return {"done": done, "skipped": skipped}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", choices=sorted(SPECS))
    ap.add_argument("--source", type=Path, help="the model before its face pass (default: the installed one)")
    ap.add_argument("--out", type=Path, help="default: over mod/models/field/<MODEL>.glb")
    ap.add_argument("--family", type=Path, metavar="MAIN_BEFORE",
                    help="run on the cast member's costume and story models instead; MAIN_BEFORE is the main "
                         "model from before its own pass (the spec's numbers are measured on it)")
    a = ap.parse_args()
    spec = SPECS[a.name]
    installed = FIELD / f"{spec.model}.glb"
    if a.family:
        print(json.dumps(family(a.name, spec, a.family), indent=1))
        return
    print(json.dumps(face_pass(a.source or installed, a.out or installed, spec), indent=1))


if __name__ == "__main__":
    main()

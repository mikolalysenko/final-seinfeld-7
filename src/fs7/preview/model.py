"""What the renderer and the skin check work on: one model as rigid parts on
a skeleton, its triangles flattened into numpy arrays, and its animations as
bone matrices.

FF7 skins rigidly: every polygon belongs to one bone and its vertices are in
that bone's frame (PS1 units, y down). Field and battle models differ only
in how a bone's matrix is built (`field_globals`, `battle_globals`) and in
the polygon records, so both become a `PreviewModel`:

* `tris`: every triangle (quads split along the PS1 strip, 0 1 2 / 1 3 2),
  in the file's winding, with its bone, corner positions and colours,
  texture pixel coordinates, polygon and vertex ids;
* `poses(anim)`: (frames, bones, 4, 4) bone-to-model matrices;
* `anims`: name, frame count and playback rate of each animation.

Battle models get one extra bone after the skeleton for the weapon, posed in
model space by the weapon animation of the same slot, its accumulated angles
used as they are: the game does the same (its GPU packets agree within
0.3 px, also in big animations; docs/FORMATS.md, T086).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

FIELD_FPS = 30.0       # field animations: one frame per 30 Hz field frame (fieldmodel.rig)
BATTLE_FPS = 15.0      # battle animations: checked against the emulator (docs/FORMATS.md, T079)


@dataclass
class Tris:
    bone: np.ndarray            # (T,) int: the bone the triangle rides on
    pos: np.ndarray             # (T, 3, 3) float: corners in the bone's frame
    rgb: np.ndarray             # (T, 3, 3) uint8: corner colours
    uv: np.ndarray              # (T, 3, 2) float: texture pixel coordinates (textured only)
    tex: np.ndarray             # (T,) int: index into PreviewModel.textures, -1 = untextured
    semi: np.ndarray            # (T,) bool: semi-transparent (50/50 blend)
    poly: np.ndarray            # (T,) int: polygon id (a quad's two triangles share it)
    vid: np.ndarray             # (T, 3) int: vertex ids (unique per part/bone vertex)
    normal: np.ndarray | None = None   # (T, 3, 3) float: corner normals in the bone frame (field)

    def __len__(self) -> int:
        return len(self.bone)

    @classmethod
    def empty(cls) -> "Tris":
        return cls(np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3, 3), np.uint8), np.zeros((0, 3, 2)),
                   np.zeros(0, int), np.zeros(0, bool), np.zeros(0, int), np.zeros((0, 3), int))


@dataclass
class AnimInfo:
    name: str
    frames: int
    fps: float


@dataclass
class PreviewModel:
    name: str
    kind: str                         # field, battle, summon
    source: str                       # what it was read from, for labels
    parents: list[int]                # per bone (-1 = root); battle: + the weapon bone
    tris: Tris
    textures: list[np.ndarray]        # RGBA uint8 (h, w, 4); alpha 0 = the PS1's transparent 0x0000
    anims: list[AnimInfo]
    poser: Callable[[int], np.ndarray]
    stats: dict = field(default_factory=dict)
    textured_scale: float = 1 / 128   # PS1 modulation: texel * colour / 128
    lights: dict | None = None        # field: the map's light setup (BSX model header)
    weapon_bone: int | None = None
    front: float = 0.0                # yaw (degrees) that faces the model's front
    lit: bool = True                  # shade with lights by default (field: yes; battle: the stored
                                      # colours already match the emulator better, docs/ART.md)
    texture_wrap: list[tuple[int, int]] | None = None  # glTF wrapS/wrapT; native images clamp after page offsets

    def poses(self, anim: int | None) -> np.ndarray:
        """(frames, bones, 4, 4) matrices; anim None = the rest pose (one frame)."""
        if anim is None or not self.anims:
            p = self.poser(0) if self.anims else np.tile(np.eye(4), (1, len(self.parents), 1, 1))
            return p[:1]
        return self.poser(anim)

    @property
    def polygons(self) -> int:
        return int(len(np.unique(self.tris.poly)))

    def anim_index(self, name_or_index) -> int:
        if isinstance(name_or_index, int):
            return name_or_index
        s = str(name_or_index)
        for i, a in enumerate(self.anims):
            if a.name == s:
                return i
        if s.isdigit():
            return int(s)
        raise KeyError(f"{self.name}: no animation {s!r}")


# -- rotations ---------------------------------------------------------------

def rotations(angles: np.ndarray, turn: float) -> np.ndarray:
    """(..., 3) angles (x, y, z in 1/turn of a circle) -> (..., 3, 3) Ry . Rx . Rz."""
    a = np.asarray(angles, float) * (2 * math.pi / turn)
    cx, sx = np.cos(a[..., 0]), np.sin(a[..., 0])
    cy, sy = np.cos(a[..., 1]), np.sin(a[..., 1])
    cz, sz = np.cos(a[..., 2]), np.sin(a[..., 2])
    one, zero = np.ones_like(cx), np.zeros_like(cx)
    rx = np.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(a.shape[:-1] + (3, 3))
    ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(a.shape[:-1] + (3, 3))
    rz = np.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(a.shape[:-1] + (3, 3))
    return ry @ rx @ rz


def field_globals(bones: list[tuple[int, int, int]], rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Field rig (fieldmodel.rig.globals_), vectorised over frames: bone b =
    parent . T(trans + (0, 0, length)) . R. rot/trans are (F, B, 3)."""
    f = rot.shape[0]
    out = np.zeros((f, len(bones), 4, 4))
    r = rotations(rot, 256)
    for b, (length, parent, _) in enumerate(bones):
        m = np.zeros((f, 4, 4))
        m[:, :3, :3] = r[:, b]
        m[:, :3, 3] = trans[:, b] + (0, 0, length)
        m[:, 3, 3] = 1
        out[:, b] = m if parent < 0 else out[:, parent] @ m
    return out


def battle_globals(parents: list[int], lengths: list[int], pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Battle rig (battlemodel.Skeleton.rest), vectorised: the root takes the
    frame's position; bone i = parent . T(0, 0, parent length) . R."""
    f = rot.shape[0]
    n = len(parents)
    out = np.zeros((f, n, 4, 4))
    r = rotations(rot[:, :n], 4096)
    for i in range(n):
        m = np.zeros((f, 4, 4))
        m[:, :3, :3] = r[:, i]
        m[:, 3, 3] = 1
        if i == 0:
            m[:, :3, 3] = pos
            out[:, 0] = m
        else:
            p = parents[i]
            t = np.eye(4)
            t[2, 3] = lengths[p]
            out[:, i] = out[:, p] @ t @ m
    return out


# -- field models -----------------------------------------------------------

def field_tracks(anim, nbones: int) -> tuple[np.ndarray, np.ndarray]:
    """(F, B, 3) rotations (1/256 turns) and translations of a field Animation."""
    f = max(1, anim.frames)
    rot = np.zeros((f, nbones, 3))
    tr = np.zeros((f, nbones, 3))
    for b, (flag, *vals) in enumerate(anim.channels[:nbones]):
        for axis in range(3):
            v = vals[axis]
            if flag & (1 << axis):
                track = np.frombuffer(anim.rotations[v], np.uint8).astype(float)
                rot[:, b, axis] = track[:f] if len(track) >= f else np.resize(track, f)
            else:
                rot[:, b, axis] = v
            v = vals[3 + axis]
            if flag & (0x10 << axis):
                track = np.asarray(anim.translations[v], float)
                tr[:, b, axis] = track[:f] if len(track) >= f else np.resize(track, f)
            elif v != 0xFF:
                tr[:, b, axis] = anim.statics[v]
    return rot, tr


def from_field(view, normals: np.ndarray | None, source: str = "") -> PreviewModel:
    """A fieldmodel.scene.View (party BCX, or a map's model)."""
    from ..fieldmodel.psx import KINDS
    bones = list(view.bones)
    textures: list[np.ndarray] = []
    tex_of: dict[int, int] = {}
    cols = {k: [] for k in ("bone", "pos", "rgb", "uv", "tex", "semi", "poly", "vid", "normal")}
    poly_id = 0
    vbase = 0
    for pi, part, mesh in view.parts():
        verts = np.array([v[:3] for v in mesh.vertices], float).reshape(-1, 3)
        for poly in mesh.polys:
            kd = KINDS[poly.kind]
            cc = poly.corner_colors()
            flag = mesh.flags[poly.control & 0xF] if kd.textured and mesh.flags else None
            tm = view.texmaps.get(flag) if flag is not None else None
            t = -1
            uvs = [(0.0, 0.0)] * kd.corners
            if tm is not None and tm.image is not None:
                if flag not in tex_of:
                    tex_of[flag] = len(textures)
                    textures.append(np.asarray(tm.image.convert("RGBA"), np.uint8))
                t = tex_of[flag]
                raw = [mesh.texcoords[i] if i < len(mesh.texcoords) else (0, 0) for i in poly.uv]
                if tm.wrap:
                    bu = min(u for u, _ in raw) // tm.wrap * tm.wrap
                    bv = min(v for _, v in raw) // tm.wrap * tm.wrap
                    uvs = [(u - bu, v - bv) for u, v in raw]
                else:
                    uvs = [(u - tm.ox, v - tm.oy) for u, v in raw]
            elif kd.textured:
                t = -2          # textured, but the texture is not known: drawn as a checker
            order = [(0, 1, 2)] if kd.corners == 3 else [(0, 1, 2), (1, 3, 2)]
            for tri in order:
                cols["bone"].append(part.bone)
                cols["pos"].append(verts[[poly.v[k] for k in tri]])
                cols["rgb"].append([cc[k][:3] for k in tri])
                cols["uv"].append([uvs[k] for k in tri])
                cols["tex"].append(t)
                cols["semi"].append(False)     # the control byte's high nibble is not decoded yet
                cols["poly"].append(poly_id)
                cols["vid"].append([vbase + poly.v[k] for k in tri])
                if normals is not None:
                    cols["normal"].append([normals[cc[k][3]] if cc[k][3] < len(normals) else (0, -1, 0)
                                           for k in tri])
            poly_id += 1
        vbase += len(mesh.vertices)
    tris = _tris(cols, normals is not None)

    def poser(i: int) -> np.ndarray:
        rot, tr = field_tracks(view.animations[i], len(bones))
        return field_globals(bones, rot, tr)

    anims = [AnimInfo(n, max(1, a.frames), FIELD_FPS) for a, n in zip(view.animations, view.anim_names)]
    lights = view.model.light if view.file.kind == "bsx" else view.map_light
    m = PreviewModel(view.name, "field", source or view.source, [p for _, p, _ in bones], tris, textures, anims,
                     poser, lights=lights or None, front=0.0, textured_scale=1 / 256)
    m.stats = {"bones": len(bones), "parts": len(view.model.parts), "polygons": poly_id,
               "triangles": len(tris), "vertices": vbase, "textures": len(textures),
               "animations": len(anims)}
    return m


def _tris(cols: dict, with_normals: bool) -> Tris:
    if not cols["bone"]:
        return Tris.empty()
    t = Tris(np.array(cols["bone"], int), np.array(cols["pos"], float), np.array(cols["rgb"], np.uint8),
             np.array(cols["uv"], float), np.array(cols["tex"], int), np.array(cols["semi"], bool),
             np.array(cols["poly"], int), np.array(cols["vid"], int))
    if with_normals and cols["normal"]:
        t.normal = np.array(cols["normal"], float)
    return t


# -- battle models (and summon creatures) ------------------------------------

def battle_tracks(anim) -> tuple[np.ndarray, np.ndarray]:
    """(F, 3) root positions and (F, tracks, 3) rotations of a battlemodel.Animation."""
    pos = np.array([f[0] for f in anim.frames], float).reshape(-1, 3)
    rot = np.array([f[1] for f in anim.frames], float)
    return pos, rot.reshape(len(anim.frames), -1, 3)


def from_battle(model, source: str = "", weapon: int | None = 0, kind: str = "battle") -> PreviewModel:
    """A battlemodel.BattleModel; `weapon` picks the weapon model (party
    files have 16; None = no weapon)."""
    bones = model.skeleton.bones
    tex = model.texture()
    image_offset = model.texture_image_offset()
    textures: list[np.ndarray] = []
    tex_of: dict[int, int] = {}
    cols = {k: [] for k in ("bone", "pos", "rgb", "uv", "tex", "semi", "poly", "vid", "normal")}
    poly_id = 0
    vbase = 0
    unknown_tex = 0

    def texture_for(clut: int) -> int:
        nonlocal unknown_tex
        if clut in tex_of:
            return tex_of[clut]
        idx = -2
        if tex is not None:
            row = ((clut >> 6) & 0x1FF) - tex[4]
            if (clut & 0x3F) * 16 == tex[3] and 0 <= row < max(1, tex[0].clut_h):
                idx = len(textures)
                textures.append(np.asarray(tex[0].to_image(row).convert("RGBA"), np.uint8))
        if idx == -2:
            unknown_tex += 1
        tex_of[clut] = idx
        return idx

    def add_mesh(mesh, bone: int) -> None:
        nonlocal poly_id, vbase
        verts = np.array(mesh.vertices, float).reshape(-1, 3)
        du, dv = image_offset
        for p in mesh.polys:
            n = len(p.v)
            textured = p.kind[0] == "t"
            t = texture_for(p.clut) if textured else -1
            order = [(0, 1, 2)] if n == 3 else [(0, 1, 2), (1, 3, 2)]
            for tri in order:
                cols["bone"].append(bone)
                cols["pos"].append(verts[[p.v[k] for k in tri]])
                if textured:
                    cols["rgb"].append([(128, 128, 128)] * 3)
                    cols["uv"].append([(p.uv[k][0] - du, p.uv[k][1] - dv) for k in tri])
                else:
                    cols["rgb"].append([p.rgb[k] for k in tri])
                    cols["uv"].append([(0.0, 0.0)] * 3)
                cols["tex"].append(t)
                cols["semi"].append(not textured and p.code in (0x32, 0x3A))
                cols["poly"].append(poly_id)
                cols["vid"].append([vbase + p.v[k] for k in tri])
            poly_id += 1
        vbase += len(mesh.vertices)

    for i, b in enumerate(bones):
        if b.mesh is not None:
            add_mesh(b.mesh, i)
    body_polys = poly_id
    parents = [b.parent if i else -1 for i, b in enumerate(bones)]
    lengths = [b.length for b in bones]
    wl = model.weapon_list()
    wbone = None
    if weapon is not None and wl and 0 <= weapon < len(wl):
        w = model.weapons[wl[weapon]]
        if w.bones[0].mesh is not None:
            wbone = len(bones)
            parents.append(-1)
            add_mesh(w.bones[0].mesh, wbone)
    tris = _tris(cols, False)
    body, wanims, problems = model.animations()
    slots = sorted(body)
    rest_w = wanims.get(0) or (wanims[min(wanims)] if wanims else None)

    def poser(i: int) -> np.ndarray:
        anim = body[slots[i]]
        pos, rot = battle_tracks(anim)
        g = battle_globals(parents[:len(bones)], lengths, pos, rot)
        if wbone is None:
            return g
        wa = wanims.get(slots[i]) or rest_w
        f = g.shape[0]
        wm = np.tile(np.eye(4), (f, 1, 1))
        if wa is not None:
            wp, wr = battle_tracks(wa)
            k = np.minimum(np.arange(f), len(wa.frames) - 1)
            if wa is rest_w and wanims.get(slots[i]) is None:
                k = np.zeros(f, int)
            wm[:, :3, :3] = rotations(wr[k, 0], 4096)
            wm[:, :3, 3] = wp[k]
        return np.concatenate([g, wm[:, None]], axis=1)

    anims = [AnimInfo(f"anim{s:02d}", len(body[s].frames), BATTLE_FPS) for s in slots]
    m = PreviewModel(model.name, kind, source or model.name, parents, tris, textures, anims, poser,
                     weapon_bone=wbone, front=0.0, lit=False)
    m.stats = {"bones": len(bones) - 1, "polygons": body_polys, "weapon_polygons": poly_id - body_polys,
               "triangles": len(tris), "vertices": vbase, "textures": len(textures),
               "animations": len(anims), "weapon_animations": len(wanims), "weapons": len(wl),
               "unknown_texture_polygons": unknown_tex, "problems": problems,
               "slots": slots}
    return m

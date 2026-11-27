"""A mod glTF as its author sees it in Blender: the file's own skeleton,
its own animations and its meshes, posed without the build's importer.

The importers (fieldmodel.importer, battlemodel.import_gltf) keep FF7's
skeleton and animations and take only meshes and textures, so the preview
of a glTF through the importer always moves like FF7. This module reads
what the file itself says, for the animation template check
(`animcheck`) and its ghost overlay:

    from fs7.preview.gltfmodel import load
    g = load("mod/models/battle/CLOUD/CLOUD.glb", "battle")
    g.bones, g.parents          # boneNN numbers in the file, parent bone numbers (-1 root)
    g.joint_positions(3)        # (frames, joints, 3) of animation 3, PS1 frame and units
    g.model                     # a PreviewModel posed by the file's animations

Joints are the nodes named `boneNN` (Blender's `.001` suffixes ignored) plus
`weaponNN` (battle); a joint's parent is its nearest `boneNN` ancestor.
Animations are sampled at the kind's frame rate (field 30, battle 15 fps)
over their duration, so a re-timed export from Blender (24 fps keys) still
gives FF7's frame count when its length in seconds is the same. Mesh nodes
named `ref_…` (the template's reference layer) are left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import BATTLE_FPS, FIELD_FPS, AnimInfo, PreviewModel, Tris

SCALE = 512.0                       # FF7 units per glTF unit (both exporters)
C = np.diag([1.0, -1.0, -1.0])      # glTF (y up) <-> PS1 (y down)
BONE = re.compile(r"^bone(\d+)$")
WEAPON = re.compile(r"^weapon(\d+)$")
REFERENCE = "ref_"                  # mesh nodes the importers skip (the template's reference layer)


def base_name(s: str | None) -> str:
    return re.sub(r"\.\d{3}$", "", s or "")


def is_reference(name: str | None) -> bool:
    return base_name(name).lower().startswith(REFERENCE)


def fps_for(kind: str) -> float:
    return FIELD_FPS if kind == "field" else BATTLE_FPS


# -- maths ------------------------------------------------------------------------

def quat_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) glTF quaternions (x, y, z, w) -> (..., 3, 3)."""
    q = np.asarray(q, float)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.where(n > 0, n, 1.0)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def trs(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(F, 3), (F, 4), (F, 3) -> (F, 4, 4)."""
    f = len(t)
    m = np.zeros((f, 4, 4))
    m[:, :3, :3] = quat_matrix(r) * s[:, None, :]
    m[:, :3, 3] = t
    m[:, 3, 3] = 1
    return m


def to_ps1(m: np.ndarray) -> np.ndarray:
    """(..., 4, 4) glTF-space transforms -> the same transforms in the PS1 frame and units."""
    out = np.zeros_like(m)
    out[..., :3, :3] = C @ m[..., :3, :3] @ C
    out[..., :3, 3] = (m[..., :3, 3] @ C) * SCALE
    out[..., 3, 3] = 1
    return out


def sample(times: np.ndarray, values: np.ndarray, at: np.ndarray, interp: str, rotation: bool) -> np.ndarray:
    """A glTF sampler at times `at`: (len(at), components)."""
    times = np.asarray(times, float).reshape(-1)
    values = np.asarray(values, float).reshape(len(values), -1)
    if interp == "CUBICSPLINE":            # (in-tangent, value, out-tangent) per key: use the values
        values = values[1::3]
    n = len(times)
    if n == 1 or not len(at):
        return np.repeat(values[:1], len(at), 0)
    i = np.clip(np.searchsorted(times, at, side="right") - 1, 0, n - 1)
    j = np.minimum(i + 1, n - 1)
    span = times[j] - times[i]
    a = np.where(span > 0, (at - times[i]) / np.where(span > 0, span, 1), 0.0)
    a = np.clip(a, 0, 1)[:, None]
    v0, v1 = values[i], values[j]
    if interp == "STEP":
        return v0
    if not rotation:
        return v0 + (v1 - v0) * a
    d = (v0 * v1).sum(-1, keepdims=True)
    v1 = np.where(d < 0, -v1, v1)
    d = np.abs(d).clip(0, 1)
    theta = np.arccos(d)
    s = np.sin(theta)
    small = s < 1e-6
    w0 = np.where(small, 1 - a, np.sin((1 - a) * theta) / np.where(small, 1, s))
    w1 = np.where(small, a, np.sin(a * theta) / np.where(small, 1, s))
    q = w0 * v0 + w1 * v1
    return q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-12)


# -- the file ---------------------------------------------------------------------------

@dataclass
class GltfAnim:
    name: str
    frames: int
    seconds: float
    channels: list[tuple[int, str, np.ndarray, np.ndarray, str]]   # node, path, times, values, interpolation


@dataclass
class GltfRig:
    """The skeleton and animations a glTF file holds."""
    path: Path
    kind: str
    fps: float
    doc: dict
    nodes: list[dict]
    parent_node: dict[int, int]
    order: list[int]                     # node indices, parents first
    bones: list[int]                     # boneNN numbers, sorted
    bone_node: dict[int, int]            # bone number -> node
    parents: list[int]                   # per bone: parent bone number (-1 = none)
    weapons: list[int]                   # weaponNN nodes (battle)
    anims: list[GltfAnim]
    notes: list[str] = field(default_factory=list)
    model: PreviewModel | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def joint_nodes(self) -> list[int]:
        """Bones in number order, then weapons: the PreviewModel's bone order."""
        return [self.bone_node[b] for b in self.bones] + self.weapons

    def node_matrices(self, anim: int | None) -> np.ndarray:
        """(frames, nodes, 4, 4) node-to-scene matrices in glTF space."""
        if anim in self._cache:
            return self._cache[anim]
        a = self.anims[anim] if anim is not None else None
        f = a.frames if a is not None else 1
        at = np.arange(f) / self.fps
        local = {}
        animated: dict[int, dict[str, np.ndarray]] = {}
        if a is not None:
            for node, path, times, values, interp in a.channels:
                animated.setdefault(node, {})[path] = sample(times, values, at, interp, path == "rotation")
        world = np.zeros((f, len(self.nodes), 4, 4))
        for n in self.order:
            node = self.nodes[n]
            if "matrix" in node and n not in animated:
                m = np.tile(np.array(node["matrix"], float).reshape(4, 4).T, (f, 1, 1))
            else:
                ch = animated.get(n, {})
                t = ch.get("translation", np.tile(np.array(node.get("translation", [0, 0, 0]), float), (f, 1)))
                r = ch.get("rotation", np.tile(np.array(node.get("rotation", [0, 0, 0, 1]), float), (f, 1)))
                s = ch.get("scale", np.tile(np.array(node.get("scale", [1, 1, 1]), float), (f, 1)))
                m = trs(t[:, :3], r[:, :4], s[:, :3])
            local[n] = m
            p = self.parent_node.get(n)
            world[:, n] = m if p is None else world[:, p] @ m
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[anim] = world
        return world

    def joint_matrices(self, anim: int | None) -> np.ndarray:
        """(frames, joints, 4, 4) joint-to-model matrices, PS1 frame and units."""
        return to_ps1(self.node_matrices(anim)[:, self.joint_nodes])

    def joint_positions(self, anim: int | None) -> np.ndarray:
        """(frames, bones, 3): boneNN origins only (no weapons), PS1 frame."""
        return self.joint_matrices(anim)[:, :len(self.bones), :3, 3]


def _channels(doc: dict, a: dict, read) -> list:
    out = []
    for ch in a.get("channels", []):
        tgt = ch.get("target", {})
        if "node" not in tgt or tgt.get("path") not in ("translation", "rotation", "scale"):
            continue
        smp = a["samplers"][ch["sampler"]]
        times = read(smp["input"]).reshape(-1).astype(float)
        values = read(smp["output"]).astype(float)
        out.append((tgt["node"], tgt["path"], times, values, smp.get("interpolation", "LINEAR")))
    return out


def load_rig(path: Path, kind: str) -> GltfRig:
    """The skeleton and animations of a .gltf/.glb (no meshes)."""
    from ..fieldmodel.gltf import Gltf
    g = Gltf(Path(path))
    doc = g.doc
    nodes = doc.get("nodes", [])
    parent_node = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    order: list[int] = []
    seen = set()

    def visit(n):
        if n in seen:
            return
        p = parent_node.get(n)
        if p is not None:
            visit(p)
        seen.add(n)
        order.append(n)
    for n in range(len(nodes)):
        visit(n)
    notes = []
    bone_node: dict[int, int] = {}
    weapons = []
    for n, node in enumerate(nodes):
        nm = base_name(node.get("name"))
        m = BONE.match(nm)
        if m:
            b = int(m.group(1))
            if b in bone_node:
                notes.append(f"two nodes are called bone{b:02d} ({nodes[bone_node[b]].get('name')!r}, "
                             f"{node.get('name')!r}); the first is used")
                continue
            bone_node[b] = n
        elif WEAPON.match(nm):
            weapons.append(n)
    bones = sorted(bone_node)
    parents = []
    for b in bones:
        p = parent_node.get(bone_node[b])
        while p is not None and not BONE.match(base_name(nodes[p].get("name"))):
            p = parent_node.get(p)
        parents.append(int(BONE.match(base_name(nodes[p].get("name"))).group(1)) if p is not None else -1)
    fps = float(((doc.get("extras") or {}).get("fs7") or {}).get("fps") or fps_for(kind))
    anims = []
    for k, a in enumerate(doc.get("animations", [])):
        chans = _channels(doc, a, g.accessor)
        end = max((float(t[-1]) for _, _, t, _, _ in chans if len(t)), default=0.0)
        start = min((float(t[0]) for _, _, t, _, _ in chans if len(t)), default=0.0)
        if start > 1e-4:
            notes.append(f"animation {a.get('name', k)!r} starts at {start:.3f} s; sampled from 0")
        anims.append(GltfAnim(a.get("name") or f"animation{k}", int(round(end * fps)) + 1, end, chans))
    return GltfRig(Path(path), kind, fps, doc, nodes, parent_node, order, bones, bone_node, parents, weapons,
                   anims, notes)


# -- meshes -------------------------------------------------------------------------

def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def load(path: Path, kind: str, name: str | None = None) -> GltfRig:
    """The rig plus `.model`: a PreviewModel of the file's meshes posed by
    its own animations (`model.poses(i)` = the file's animation i)."""
    from PIL import Image

    from ..fieldmodel.gltf import Gltf
    rig = load_rig(path, kind)
    g = Gltf(Path(path))
    doc = rig.doc
    nodes = rig.nodes
    joints = rig.joint_nodes
    jindex = {n: i for i, n in enumerate(joints)}
    rest = rig.node_matrices(None)[0]                     # glTF space, node defaults
    rest_ps1 = to_ps1(rest[joints]) if joints else np.zeros((0, 4, 4))
    textures: list[np.ndarray] = []
    wraps: list[tuple[int, int]] = []
    tex_of: dict[tuple[int, int, int], int] = {}

    def texture(mat: dict) -> int:
        t = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if t is None:
            return -1
        binding = doc["textures"][t["index"]]
        src = binding.get("source")
        if src is None:
            return -2
        sampler = doc.get("samplers", [])[binding["sampler"]] if "sampler" in binding else {}
        wrap = (sampler.get("wrapS", 10497), sampler.get("wrapT", 10497))
        key = (src, *wrap)
        if key not in tex_of:
            import io
            try:
                img = Image.open(io.BytesIO(g.image_bytes(src))).convert("RGBA")
                tex_of[key] = len(textures)
                textures.append(np.asarray(img, np.uint8))
                wraps.append(wrap)
            except (OSError, ValueError, KeyError):
                tex_of[key] = -2
        return tex_of[key]

    cols = {k: [] for k in ("bone", "pos", "rgb", "uv", "tex", "semi", "poly", "vid", "normal")}
    with_normals = True
    poly = 0
    vbase = 0
    for n, node in enumerate(nodes):
        if "mesh" not in node or is_reference(node.get("name")):
            continue
        mesh = doc["meshes"][node["mesh"]]
        if is_reference(mesh.get("name")):
            continue
        if "skin" in node:
            skin = doc["skins"][node["skin"]]
            sj = [jindex.get(j, -1) for j in skin["joints"]]
            ibm = (g.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                   if "inverseBindMatrices" in skin else np.tile(np.eye(4), (len(sj), 1, 1)))
            chain = None
        else:
            j = n
            m = np.eye(4)
            while j is not None and j not in jindex:
                m = _local(nodes[j]) @ m
                j = rig.parent_node.get(j)
            if j is None:
                rig.notes.append(f"mesh {node.get('name')!r} is not under a bone; not drawn")
                continue
            chain = (jindex[j], m)
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            a = {k: g.accessor(v) for k, v in prim["attributes"].items()}
            pos = a["POSITION"][:, :3].astype(float)
            nv = len(pos)
            idx = g.accessor(prim["indices"])[:, 0].astype(int) if "indices" in prim else np.arange(nv)
            idx = idx[:len(idx) - len(idx) % 3].reshape(-1, 3)
            if not len(idx):
                continue
            if chain is None:
                jw = a.get("WEIGHTS_0", np.tile([1.0, 0, 0, 0], (nv, 1)))
                jj = a.get("JOINTS_0", np.zeros((nv, 4))).astype(int)
                best = jj[np.arange(nv), np.argmax(jw, axis=1)]
                vj = np.array([sj[b] if 0 <= b < len(sj) else -1 for b in best])
                jm = ibm[np.clip(best, 0, len(ibm) - 1)]
                loc = np.einsum("nij,nj->ni", jm, np.c_[pos, np.ones(nv)])[:, :3]
                nrm = np.einsum("nij,nj->ni", jm[:, :3, :3], a["NORMAL"][:, :3]) if "NORMAL" in a else None
                flip = np.zeros(len(idx), bool)
            else:
                vj = np.full(nv, chain[0])
                loc = (np.c_[pos, np.ones(nv)] @ chain[1].T)[:, :3]
                nrm = a["NORMAL"][:, :3] @ chain[1][:3, :3].T if "NORMAL" in a else None
                flip = np.full(len(idx), np.linalg.det(chain[1][:3, :3]) < 0)
            loc_ps1 = (loc @ C) * SCALE                         # joint frame, PS1 axes and units
            nrm_ps1 = None if nrm is None else nrm @ C
            with_normals &= nrm_ps1 is not None
            mat = doc["materials"][prim["material"]] if "material" in prim else {}
            t = texture(mat)
            if "COLOR_0" in a:
                rgb = _linear_to_srgb(a["COLOR_0"][:, :3].astype(float))
            else:
                f = (mat.get("pbrMetallicRoughness") or {}).get("baseColorFactor", [0.5, 0.5, 0.5, 1])
                rgb = np.tile(_linear_to_srgb(np.array(f[:3], float)), (nv, 1))
            if t != -1:
                rgb = np.full((nv, 3), 128.0)
            uv = a.get("TEXCOORD_0", np.zeros((nv, 2))).astype(float)
            if t >= 0:
                h, w = textures[t].shape[:2]
                uv = uv * (w, h)
            semi = mat.get("alphaMode") == "BLEND"
            ids = a.get("TEXCOORD_1")          # the field export's (part, polygon * 4 + corner)
            for k, tri in enumerate(idx):
                if (vj[tri] < 0).any():
                    continue
                # glTF winds front faces counter-clockwise, FF7 clockwise (y down)
                order = tri[[0, 1, 2]] if flip[k] else tri[[0, 2, 1]]
                b = int(vj[order[0]])
                corners, normals = [], []
                for v in order:
                    p = np.r_[loc_ps1[v], 1.0]
                    nv_ = nrm_ps1[v] if nrm_ps1 is not None else np.zeros(3)
                    if vj[v] != b:              # a corner on another joint: into b's frame at rest
                        p = np.linalg.solve(rest_ps1[b], rest_ps1[vj[v]] @ p)
                        nv_ = rest_ps1[b][:3, :3].T @ rest_ps1[vj[v]][:3, :3] @ nv_
                    corners.append(p[:3])
                    normals.append(nv_)
                cols["normal"].append(normals)
                cols["bone"].append(b)
                cols["pos"].append(corners)
                cols["rgb"].append(np.clip(rgb[order], 0, 255))
                cols["uv"].append(uv[order])
                cols["tex"].append(t)
                cols["semi"].append(semi)
                # painter order inside an ordering-table step follows the file's polygon
                # order (decals such as eyes come first); keep it where the ids survive
                key = 1e9 + poly
                if ids is not None and ids[tri[0], 1] >= 0:
                    key = float(round(ids[tri[0], 0])) * 1e5 + float(round(ids[tri[0], 1]) // 4)
                cols["poly"].append(key)
                cols["vid"].append(vbase + order)
                poly += 1
            vbase += nv
    if cols["bone"]:
        tris = Tris(np.array(cols["bone"], int), np.array(cols["pos"], float),
                    np.array(cols["rgb"]).astype(np.uint8), np.array(cols["uv"], float),
                    np.array(cols["tex"], int), np.array(cols["semi"], bool),
                    np.unique(np.array(cols["poly"], float), return_inverse=True)[1].reshape(-1),
                    np.array(cols["vid"], int))
        if with_normals and kind == "field":
            tris.normal = np.array(cols["normal"], float)
    else:
        tris = Tris.empty()
    parents = [(rig.bones.index(p) if p >= 0 else -1) for p in rig.parents] + [-1] * len(rig.weapons)
    if rig.anims:
        infos = [AnimInfo(a.name, a.frames, rig.fps) for a in rig.anims]

        def poser(i: int) -> np.ndarray:
            return rig.joint_matrices(i)
    else:
        infos = [AnimInfo("rest", 1, rig.fps)]

        def poser(i: int) -> np.ndarray:
            return rig.joint_matrices(None)
    m = PreviewModel(name or Path(path).stem.upper(), kind, f"{Path(path).name} (as authored)", parents, tris,
                     textures, infos, poser, weapon_bone=len(rig.bones) if rig.weapons else None,
                     lit=kind == "field", texture_wrap=wraps)
    m.stats = {"bones": len(rig.bones), "polygons": m.polygons if len(tris) else 0, "triangles": len(tris), "animations": len(rig.anims),
               "textures": len(textures)}
    rig.model = m
    return rig


def _local(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    return trs(np.array([node.get("translation", [0, 0, 0])], float),
               np.array([node.get("rotation", [0, 0, 0, 1])], float),
               np.array([node.get("scale", [1, 1, 1])], float))[0]

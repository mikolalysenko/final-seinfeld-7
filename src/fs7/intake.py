"""`fs7 model intake FILE --as ASSET`: a model made outside (Codex/Astra, Blender,
any DCC) into the game in one command (docs/MODELS.md).

    uv run fs7 model intake ~/Downloads/jerry.glb --as jerry/battle/CLOUD
    uv run fs7 model intake rusty.fbx --as summon/choco-mog --no-try
    uv run fs7 model intake jerry.obj --as field-CLOUD --yaw 180

The steps, each one able to refuse with its reason (nothing is installed then):

1. **read**: GLB/glTF directly, FBX/OBJ through Blender's importers
   (tools/blender/intake.py `convert`), at their rest pose: world-space
   triangles, UVs, vertex colours, materials and textures, and the
   skeleton if there is one.
2. **fit** onto the asset's FF7 skeleton (the T094 starter.glb, at FF7's
   rest pose, glTF space; for battle and summon models with the file's bone
   lengths when it has a starter skeleton, `--proportions`, T141):
   * *starter skeleton*: joints named `boneNN` (the file was made from the
     starter): a similarity transform from its joints onto the starter's
     (any unit scale), each triangle on the bone its corners are weighted
     or parented to;
   * *own skeleton*: humanoid bone names (Mixamo, Rigify, VRM, Unreal, ...)
     or `--bones map.toml` mapped onto FF7's bones (roles found on FF7's
     skeleton), then every part re-posed rigidly onto FF7's joints (a T-pose
     arm swings down into FF7's stance);
   * *no skeleton*: scaled to the starter's height, up axis and facing
     searched, then each triangle goes to the bone of the nearest geometry of
     the reference: FF7's own mesh, or the chosen rig proxy of a re-mapped
     body plan (mod/rigs/, docs/RIGS.md). A model that doesn't overlap the
     reference is refused (wrong pose or not this character).
3. **budget**: decimated per bone (Blender's Decimate) to the PS1 budget:
   field 424 polygons (party models) and 255 vertices / polygons per part;
   battle about FF7's own count (at most the game's largest, 2,809); summon
   creatures until the container fits its overlay slot. Textures: battle and
   summon models with a texture page get an atlas of the detailed parts
   (faces, logos) packed into FF7's TIM (its size, 4/8 bpp, one 16/256
   colour palette row); everything else becomes gouraud vertex colours
   sampled from the textures (field bodies are untextured in FF7).
4. **write** a glTF on the starter: FF7's skeleton and every animation (the
   build plays FF7's), the new meshes on the bones, the weapons kept.
5. **check**: the build's own importer, the skin check, the animation
   template check, the art lint, the preview (turntable, clips).
6. **install** into mod/ where the build reads it, **try** it in the
   emulator (field walk, battle 300, the summon cast), **submit** to the
   review board's WIP stage (non-blocking: review never gates the build),
   and write a report: out/<branch>/intake/<asset>/report.txt, .json, .html.
"""

from __future__ import annotations

import fnmatch
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

FORMATS = (".glb", ".gltf", ".fbx", ".obj")
SCALE = 512.0                 # FF7 units per glTF metre
FIELD_BUDGET = 424            # polygons: the largest party BCX (skin.FIELD_PARTY_MAX)
PART_LIMIT = 250              # field: polygons per part (the format allows 255 of each kind)
FIELD_PAIRING = 1.6           # field: triangles per polygon budgeted (the importer pairs triangles into quads)
PART_VERTICES = 255
BATTLE_MIN = 600              # battle budget: max(FF7's x 1.25, this), at most battlemodel.BIGGEST
MERGE_SHARE = 0.85          # a closed piece with this share of its area on one bone goes wholly onto it
DETAIL = 18.0                 # colour spread (0-255) that makes a textured triangle worth the atlas
LIGHT = np.array([0.35, 0.8, 0.5])      # baked shading for battle models (glTF space: above, in front)
CREASE = 70.0                 # degrees: corners average the faces within this of their own (smooth shading)
JOINT_RE = re.compile(r"^(bone|weapon)(\d+)$")


class Refused(RuntimeError):
    """Intake can't take this model; the message says why and what to do."""


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, float), 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _base(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name or "")


# -- the target: which FF7 model the file replaces ------------------------------------------

@dataclass
class Target:
    asset_id: str
    kind: str                 # field | battle | summon
    name: str                 # CLOUD, ENEMY048, CHOCO0 (a summon's creature file stem)
    template: str             # battle-CLOUD (fs7 template key)
    title: str = ""
    file: str | None = None   # summon: MAGIC/ file, CHOCO0.BIN
    summon: object = None     # summons.Summon
    instances: list[str] = field(default_factory=list)   # field: every MAP-NN (T089); else [name]
    asset: object = None      # review.Asset


def resolve(spec: str, file: str | None = None) -> Target:
    """A board asset id (jerry/battle/CLOUD, summon/choco-mog), a glob or word that
    names one, or a template key (battle-CLOUD, field-CLOUD, summon-CHOCO0)."""
    from . import review, summons
    assets = [a for a in review.inventory() if a.kind in ("field-model", "battle-model", "summon")]
    s = spec.strip()
    hits = [a for a in assets if a.id.lower() == s.lower()]
    if not hits:
        m = re.fullmatch(r"(field|battle|summon)-(.+)", s, re.I)
        if m:
            k, n = m.group(1).lower(), m.group(2).upper()
            for a in assets:
                mv = (a.view or {}).get("model") or {}
                if (a.kind.startswith(k) and str(mv.get("name", "")).upper() == n) or \
                        (k == "summon" and n in [x.upper() for x in mv.get("files", [])]):
                    hits.append(a)
                    if k == "summon":
                        file = file or n
            if not hits and k != "summon":
                return Target(s, k, n, f"{k}-{n}", s, instances=[n])
    if not hits:
        hits = [a for a in assets if fnmatch.fnmatch(a.id.lower(), s.lower())]
    if not hits:
        hits = [a for a in assets if s.lower() in a.id.lower().split("/")]
    if len(hits) != 1:
        names = ", ".join(a.id for a in hits[:8]) if hits else "nothing"
        raise Refused(f"{spec!r} matches {names}; name one model asset (`fs7 review list --group characters`, "
                      "e.g. jerry/battle/CLOUD, summon/choco-mog, or a template key like battle-CLOUD)")
    a = hits[0]
    mv = (a.view or {}).get("model") or {}
    if a.kind == "summon":
        sm = summons.find(a.id.split("/", 1)[1])
        files = [f for f in sm.files if f in summons.MODEL_AT]
        if not files:
            raise Refused(f"{a.id}: {sm.ff7} has no creature model to replace")
        f = (file or files[0]).upper()
        if "." not in f:
            f = next((x for x in files if x.split(".")[0] == f), f)
        if f not in files:
            raise Refused(f"{a.id}: --file {file}: its creature files are {', '.join(files)}")
        stem = f.split(".")[0]
        return Target(a.id, "summon", stem, f"summon-{stem}", a.title, f, sm, [stem], a)
    kind = "field" if a.kind == "field-model" else "battle"
    name = str(mv["name"]).upper()
    return Target(a.id, kind, name, f"{kind}-{name}", a.title, instances=list(mv.get("instances") or [name]), asset=a)


# -- reading a glTF scene: world-space triangles at the rest pose ----------------------------

def _local(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, :3] = m[:3, :3] * np.array(node.get("scale", [1, 1, 1]), float)
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def node_worlds(doc: dict) -> tuple[list[np.ndarray], dict[int, int]]:
    nodes = doc.get("nodes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    worlds: list[np.ndarray | None] = [None] * len(nodes)

    def world(i: int) -> np.ndarray:
        if worlds[i] is None:
            worlds[i] = (world(parent[i]) if i in parent else np.eye(4)) @ _local(nodes[i])
        return worlds[i]
    return [world(i) for i in range(len(nodes))], parent


@dataclass
class Material:
    name: str
    factor: np.ndarray                    # linear RGBA
    image: Image.Image | None = None      # base colour texture (RGBA)
    texcoord: int = 0


@dataclass
class Tris:
    pos: np.ndarray            # (T, 3, 3) world, glTF space
    uv: np.ndarray             # (T, 3, 2)
    col: np.ndarray            # (T, 3, 3) linear vertex colour x material factor
    mat: np.ndarray            # (T,) material index, -1 = none
    joint: np.ndarray          # (T, 3) joint index per corner (Skeleton), -1 = none
    node: np.ndarray           # (T,) mesh node
    skinned: np.ndarray        # (T,) bool: from a skinned mesh (pos is its bind pose)
    local: np.ndarray          # (T, 3, 3) parented meshes: position in the owning joint's frame

    FIELDS = ("pos", "uv", "col", "mat", "joint", "node", "skinned", "local")

    def __len__(self) -> int:
        return len(self.pos)

    def take(self, idx) -> "Tris":
        return Tris(*[getattr(self, k)[idx] for k in self.FIELDS])

    @staticmethod
    def concat(parts: list["Tris"]) -> "Tris":
        if not parts:
            return Tris(np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), np.zeros((0, 3, 3)), np.zeros(0, int),
                        np.zeros((0, 3), int), np.zeros(0, int), np.zeros(0, bool), np.zeros((0, 3, 3)))
        return Tris(*[np.concatenate([getattr(p, k) for p in parts]) for k in Tris.FIELDS])


@dataclass
class Skeleton:
    names: list[str]
    nodes: list[int]
    parent: list[int]          # joint index, -1 = none
    world: np.ndarray          # (J, 4, 4) rest pose

    @property
    def pos(self) -> np.ndarray:
        return self.world[:, :3, 3] if len(self.world) else np.zeros((0, 3))

    def bone_numbers(self) -> dict[int, int]:
        """FF7 bone number -> joint index, for joints named boneNN."""
        out = {}
        for j, n in enumerate(self.names):
            m = JOINT_RE.match(_base(n))
            if m and m.group(1) == "bone":
                out[int(m.group(2))] = j
        return out


@dataclass
class Scene:
    tris: Tris
    skeleton: Skeleton
    materials: list[Material]
    doc: dict
    notes: list[str] = field(default_factory=list)
    node_world: list = field(default_factory=list)     # every node's world at the stored pose


def read_scene(path: Path, refs: str = "skip") -> Scene:
    """Triangles of every mesh node (refs="skip": not the ref_* reference layer;
    "only": just it), at the rest pose the file stores."""
    from .fieldmodel.gltf import Gltf
    g = Gltf(path)
    doc = g.doc
    nodes = doc.get("nodes", [])
    worlds, parent = node_worlds(doc)
    notes = []
    # joints: skin joints, nodes named boneNN/weaponNN, and the non-mesh ancestors of mesh nodes
    jset: list[int] = []
    for sk in doc.get("skins", []):
        jset += sk["joints"]
    for i, n in enumerate(nodes):
        if JOINT_RE.match(_base(n.get("name", ""))):
            jset.append(i)
        if "mesh" in n:
            k = i
            while k in parent:
                k = parent[k]
                if "mesh" not in nodes[k]:
                    jset.append(k)
    jset = sorted(set(jset))
    jindex = {n: j for j, n in enumerate(jset)}
    # skin joints sit at their bind pose (inverse bind matrices): a file saved in another pose still reads
    # at the pose it was modelled in
    bind_world: dict[int, np.ndarray] = {}
    for sk in doc.get("skins", []):
        if "inverseBindMatrices" in sk:
            ibm = g.accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
            for k, n in enumerate(sk["joints"]):
                if n not in bind_world:
                    try:
                        bind_world[n] = np.linalg.inv(ibm[k])
                    except np.linalg.LinAlgError:
                        pass
    jparent = []
    for n in jset:
        k = n
        p = -1
        while k in parent:
            k = parent[k]
            if k in jindex:
                p = jindex[k]
                break
        jparent.append(p)
    skel = Skeleton([nodes[n].get("name", f"node{n}") for n in jset], jset, jparent,
                    np.array([bind_world.get(n, worlds[n]) for n in jset]) if jset else np.zeros((0, 4, 4)))
    # materials
    images: dict[int, Image.Image] = {}
    mats = []
    for m in doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness") or {}
        factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), float)
        img = None
        tc = 0
        t = pbr.get("baseColorTexture")
        if t is not None:
            src = doc["textures"][t["index"]].get("source")
            tc = int(t.get("texCoord", 0))
            if src is not None:
                if src not in images:
                    try:
                        images[src] = Image.open(io.BytesIO(g.image_bytes(src))).convert("RGBA")
                    except (OSError, KeyError, ValueError) as e:
                        notes.append(f"texture {src} unreadable ({e}); using the material colour")
                        images[src] = None
                img = images[src]
        mats.append(Material(m.get("name", ""), factor, img, tc))
    parts = []
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        is_ref = _base(node.get("name", "")).lower().startswith("ref_")
        if (refs == "skip" and is_ref) or (refs == "only" and not is_ref):
            continue
        skin = doc["skins"][node["skin"]] if "skin" in node else None
        if skin is not None:
            ibm = g.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) \
                if "inverseBindMatrices" in skin else np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
            jm = np.array([worlds[j] for j in skin["joints"]]) @ ibm
        owner = -1
        k = ni
        while owner < 0 and k in parent:
            k = parent[k]
            owner = jindex.get(k, -1)
        for pr in doc["meshes"][node["mesh"]]["primitives"]:
            if pr.get("mode", 4) != 4:
                notes.append(f"mesh {node.get('name')}: a primitive that is not triangles was skipped")
                continue
            a = pr["attributes"]
            p = g.accessor(a["POSITION"]).astype(float)
            n = len(p)
            idx = g.accessor(pr["indices"])[:, 0].astype(int) if "indices" in pr else np.arange(n)
            idx = idx[:len(idx) // 3 * 3]
            local = np.zeros((n, 3))
            if skin is not None and "JOINTS_0" in a:
                js = g.accessor(a["JOINTS_0"]).astype(int)
                ws = g.accessor(a["WEIGHTS_0"]).astype(float) if "WEIGHTS_0" in a else np.tile([1.0, 0, 0, 0], (n, 1))
                ws = ws / np.maximum(ws.sum(1, keepdims=True), 1e-9)
                if all(j in bind_world for j in skin["joints"]):
                    world = p.copy()                     # bind space = the modelled pose
                else:
                    m = np.einsum("nk,nkij->nij", ws, jm[js])
                    world = np.einsum("nij,nj->ni", m, np.c_[p, np.ones(n)])[:, :3]
                best = js[np.arange(n), np.argmax(ws, 1)]
                cj = np.array([jindex.get(skin["joints"][b], -1) for b in best])
                skinned = True
            else:
                world = (np.c_[p, np.ones(n)] @ worlds[ni].T)[:, :3]
                cj = np.full(n, owner)
                skinned = False
                if owner >= 0:
                    rel = np.linalg.inv(worlds[jset[owner]]) @ worlds[ni]
                    local = (np.c_[p, np.ones(n)] @ rel.T)[:, :3]
            mi = pr.get("material", -1)
            mat = mats[mi] if 0 <= mi < len(mats) else None
            tc = mat.texcoord if mat else 0
            uv = g.accessor(a[f"TEXCOORD_{tc}"]).astype(float)[:, :2] if f"TEXCOORD_{tc}" in a else np.zeros((n, 2))
            if "COLOR_0" in a:
                c = g.accessor(a["COLOR_0"]).astype(float)[:, :3]
            else:
                c = np.ones((n, 3))
            if mat is not None:
                c = c * mat.factor[:3]
            if skin is None and np.linalg.det(worlds[ni][:3, :3]) < 0:
                idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)       # a mirrored node flips the winding
            t = idx.reshape(-1, 3)
            parts.append(Tris(world[t], uv[t], c[t], np.full(len(t), mi), cj[t], np.full(len(t), ni),
                              np.full(len(t), skinned), local[t]))
    return Scene(Tris.concat(parts), skel, mats, doc, notes, worlds)


def convert(src: Path, work: Path, log=print) -> Path:
    """FBX/OBJ (or a glTF Blender should normalise) -> a .glb in glTF's frame."""
    out = work / "converted.glb"
    job = work / "convert.json"
    job.write_text(json.dumps({"mode": "convert", "input": str(src), "out": str(out)}))
    _blender(job, "convert", log)
    return out


def _blender(job: Path, what: str, log=print) -> None:
    from .previs.render import find_blender
    exe = find_blender()
    if exe is None:
        raise Refused("no Blender (FBX/OBJ import and decimation need it): install /Applications/Blender.app or "
                      "set FS7_BLENDER")
    script = config.ROOT / "tools" / "blender" / "intake.py"
    r = subprocess.run([str(exe), "-b", "--factory-startup", "-P", str(script), "--", str(job)],
                       capture_output=True, text=True)
    if r.returncode:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
        raise Refused(f"Blender could not {what} the model:\n{tail}")


# -- the reference: the starter's skeleton and FF7's (or the rig proxy's) geometry -----------

@dataclass
class Reference:
    target: Target
    starter: Path
    bones: dict[int, np.ndarray]          # FF7 bone number -> rest world (glTF)
    parent: dict[int, int]                # bone number -> parent bone number (-1)
    tris: np.ndarray                      # (R, 3, 3) reference geometry, world
    tri_bone: np.ndarray                  # (R,)
    meshed: set[int]                      # bones with FF7 geometry (field: with a part)
    source: str                           # "FF7's mesh" or the rig proxy
    rig: str | None = None
    skin_joint: dict[int, int] = field(default_factory=dict)   # field: bone -> index in the starter skin
    bind: dict[int, np.ndarray] = field(default_factory=dict)  # field: bone -> world @ IBM (bind -> world)
    original: object = None               # preview.model.PreviewModel of FF7's model
    weapon_bones: set[int] = field(default_factory=set)
    room: int | None = None               # summon: bytes the creature's slot in its overlay holds
    lengths: dict[int, int] = field(default_factory=dict)   # bone -> the file's length, where not FF7's (T141)
    unit: float | None = None             # the file's unit scale against the starter, when its lengths are taken

    @property
    def height(self) -> float:
        p = self.tris.reshape(-1, 3)
        return float(p[:, 1].max() - p[:, 1].min())

    @property
    def floor(self) -> float:
        return float(self.tris.reshape(-1, 3)[:, 1].min())

    def joint(self, b: int) -> np.ndarray:
        return self.bones[b][:3, 3]


def starter_path(target: Target, log=print) -> Path:
    from . import templates
    p = templates.folder(target.template) / "starter.glb"
    if not p.exists():
        log(f"no template {target.template} yet: generating it (fs7 template {target.template})")
        try:
            templates.generate(target.template)
        except Exception as e:      # noqa: BLE001 - any failure is a refusal with its reason
            raise Refused(f"no Blender starter for {target.template} and `fs7 template {target.template}` failed: {e}")
    if not p.exists():
        raise Refused(f"{p} is missing: run `uv run fs7 template {target.template}`")
    return p


def chosen_rig(target: Target, case: str | None) -> str | None:
    """The rig spec whose proxy is the transfer reference: --rig, else the spec for
    this model marked `chosen = true` (docs/RIGS.md)."""
    from .preview import rigs
    if case:
        return case
    for c in rigs.cases():
        try:
            sp = rigs.Spec.load(c)
        except Exception:      # noqa: BLE001
            continue
        if sp.kind == target.kind and sp.model.upper() == target.name and sp.data.get("chosen"):
            return c
    return None


def load_reference(target: Target, rig: str | None = None, log=print) -> Reference:
    from .preview.sources import load
    starter = starter_path(target, log)
    sc = read_scene(starter, refs="only")
    nums = sc.skeleton.bone_numbers()
    bones = {b: sc.skeleton.world[j] for b, j in nums.items()}
    parent = {}
    for b, j in nums.items():
        p = sc.skeleton.parent[j]
        while p >= 0 and not JOINT_RE.match(_base(sc.skeleton.names[p])):
            p = sc.skeleton.parent[p]
        m = JOINT_RE.match(_base(sc.skeleton.names[p])) if p >= 0 else None
        parent[b] = int(m.group(2)) if m and m.group(1) == "bone" else -1
    jbone = np.array([int(m.group(2)) if (m := JOINT_RE.match(_base(n))) and m.group(1) == "bone" else -1
                      for n in sc.skeleton.names] + [-1])
    tb = jbone[sc.tris.joint[:, 0]]
    keep = tb >= 0
    weapon = set()
    for j, n in enumerate(sc.skeleton.names):
        m = JOINT_RE.match(_base(n))
        if m and m.group(1) == "weapon":
            weapon.add(j)
    ref = Reference(target, starter, bones, parent, sc.tris.pos[keep], tb[keep], set(int(b) for b in tb[keep]),
                    "FF7's mesh")
    if target.kind == "field":
        doc = sc.doc
        sk = doc["skins"][0]
        from .fieldmodel.gltf import Gltf
        g = Gltf(starter)
        ibm = g.accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        worlds, _ = node_worlds(doc)
        for k, n in enumerate(sk["joints"]):
            m = JOINT_RE.match(_base(doc["nodes"][n].get("name", "")))
            if m:
                ref.skin_joint[int(m.group(2))] = k
                ref.bind[int(m.group(2))] = worlds[n] @ ibm[k]
    kw = {"weapon": None} if target.kind == "battle" else ({"file": target.file} if target.kind == "summon" else {})
    ld = load(target.kind, target.name if target.kind != "summon" else target.summon.key, **kw)
    ref.original = ld.model
    ref.room = ld.extra.get("room")
    case = chosen_rig(target, rig)
    if case:
        from .preview import rigs
        glb = rigs.out_root() / case / "proxy.glb"
        if not glb.exists():
            log(f"building rig proxy {case} (docs/RIGS.md)")
            rigs.build(case, preview=False, log=log)
        px = read_scene(glb, refs="skip")
        pnums = {j: int(m.group(2)) for j, n in enumerate(px.skeleton.names)
                 if (m := JOINT_RE.match(_base(n))) and m.group(1) == "bone"}
        pb = np.array([pnums.get(int(j), -1) for j in px.tris.joint[:, 0]])
        area = _areas(px.tris.pos)
        ok = (pb >= 0) & (area > (0.01 * ref.height) ** 2)          # not the 2-unit tetrahedra of hidden bones
        if ok.any():
            ref.tris, ref.tri_bone = px.tris.pos[ok], pb[ok]
            ref.source = f"rig proxy {case} (mod/rigs/{case}.toml)"
            ref.rig = case
    return ref


# -- proportions: the file's bone lengths (T141) ------------------------------------------------

def target_model(target: Target):
    """The FF7 model the target replaces: a battlemodel.BattleModel (battle and summon) or a
    fieldmodel.scene.View (field, T145)."""
    from . import battlemodel as bm
    from .preview.sources import _DISCS
    d = _DISCS.get(None, 1)
    if target.kind == "field":
        from .fieldmodel import Library, views
        return views(Library(d), target.name)[0]
    if target.kind == "battle":
        return bm.load(d, target.name)
    from . import lzss, summons
    data = d.read(f"MAGIC/{target.file}")
    blob = lzss.decompress(data) if target.file.endswith(".LZS") else data
    return summons.load_model(summons.model_slot(target.file, blob), blob)


def input_lengths(scene: Scene, ref: Reference, mode: str = "auto") -> tuple[dict[int, int], float, list[str]]:
    """FF7 bone -> the length the file gives it (changed ones only), the file's unit scale
    against the starter, and notes. A bone's length is the distance from its joint to its
    children's (FF7 bones extend only along their axis, so the direction does not matter
    and the file may store its joints in any frame). `auto`: files with the starter's
    skeleton (boneNN joints); `file`: also humanoid skeletons, from the joints mapped to
    FF7's bones; `keep`: none. The unit scale is the median length ratio, taken as 1 when
    it is between 0.5 and 2 (a uniformly shorter or taller character, not other units).
    Field bones (T145) have a length each, the distance from their parent's joint to their
    own (battle bones: from their joint to their children's)."""
    if mode == "keep" or ref.target.kind not in ("battle", "summon", "field") or not scene.node_world:
        return {}, 1.0, []
    sk = scene.skeleton
    nums = sk.bone_numbers()
    axis: dict[int, np.ndarray] = {}
    if len([b for b in nums if b in ref.bones]) >= max(2, len(ref.bones) // 2):
        joint = {b: scene.node_world[sk.nodes[j]][:3, 3] for b, j in nums.items() if b in ref.bones}
        axis = {b: scene.node_world[sk.nodes[j]][:3, 2] for b, j in nums.items() if b in ref.bones}
        how = "the starter skeleton's joints"
    elif mode == "file":
        jmap, how = joint_map(scene, ref, None)
        if not jmap:
            return {}, 1.0, []
        joint = {b: sk.pos[j] for b, j in _group_roots(sk, jmap).items()}
        how = "the humanoid skeleton's joints mapped onto FF7's"
    else:
        return {}, 1.0, []
    kids: dict[int, list[float]] = {}
    along: dict[int, list[float]] = {}           # signed, along the parent's axis (FF7 +z = glTF -z)
    ratios = []
    for b, pos in joint.items():
        p = ref.parent.get(b, -1)
        if p < 0 or p not in joint:
            continue
        d_in = float(np.linalg.norm(pos - joint[p]))
        d_ref = float(np.linalg.norm(ref.joint(b) - ref.joint(p)))
        kids.setdefault(p, []).append(d_in)
        if p in axis:
            z = axis[p] / (np.linalg.norm(axis[p]) or 1.0)
            along.setdefault(p, []).append(-float(np.dot(pos - joint[p], z)))
        if d_ref * SCALE > 4:
            ratios.append(d_in / d_ref)
    unit = float(np.median(ratios)) if ratios else 1.0
    if 0.5 <= unit <= 2.0:
        unit = 1.0
    model = target_model(ref.target)
    out, notes = {}, []
    if ref.target.kind == "field":
        out, unit, notes = _field_lengths(joint, axis, ref, model.bones, unit, how)
        if not axis:
            for i, k in _between(joint, ref, unit, own=True).items():
                old = model.bones[i][0] if i < len(model.bones) else 0
                if old and abs(round(old * k) - old) > 1:
                    out[i] = int(round(old * k))
            if out and not notes:
                notes = [f"bone lengths from {how}" + (f" (unit scale {unit:g})" if unit != 1.0 else "")]
        return out, unit, notes
    for p, ds in sorted(kids.items()):
        if max(ds) - min(ds) > 4 / SCALE * unit:
            notes.append(f"bone{p:02d}'s children start {(max(ds) - min(ds)) / unit * SCALE:.0f} units apart: "
                         "FF7 bones all start at the end of their parent; their mean is used")
        old = model.skeleton.bones[p].length
        ln = int(round(float(np.mean(ds)) / unit * SCALE)) * (-1 if old < 0 else 1)
        if old == 0:              # FF7's joint sits at its parent: the file's direction says which way it went
            if ln <= 4 or p not in along:
                continue
            ln = int(round(float(np.mean(along[p])) / unit * SCALE))
        if abs(ln - old) > 1:
            out[p] = ln
    if not axis:
        for i, k in _between(joint, ref, unit, own=False).items():
            old = model.skeleton.bones[i].length
            if old and abs(round(old * k) - old) > 1:
                out[i] = int(round(old * k))
    if out:
        notes.insert(0, f"bone lengths from {how}" + (f" (unit scale {unit:g})" if unit != 1.0 else ""))
    return out, unit, notes


def _between(joint: dict, ref: Reference, unit: float, own: bool) -> dict[int, float]:
    """A humanoid file has no joints for FF7's in-between bones (the collars from the chest to
    the shoulders, the hip bones from the pelvis to the thighs), so those kept FF7's lengths: a
    narrow character's arms hung in the air beside it, at Cloud's shoulder width. {FF7 bone:
    factor} for those chains, so the joint at each chain's end sits where the file has it.

    Each mapped bone `a` with such chains below it: the file's joints round it (its mapped
    descendants) are turned onto FF7's (the file may store them in any frame), which says where
    each chain's end joint should be in FF7's rest pose; the chain's bones, whose directions are
    FF7's, are then lengthened or shortened to reach it (least squares, near one common factor).
    A chain starts at `a`'s end (battle: its mapped children's joints) or at its joint (field,
    `own`: there a joint sits its own length from its parent's, so the end bone is in the chain)."""
    below: dict[int, list[tuple[int, list[int]]]] = {}
    for b in sorted(joint):
        chain, a = [], ref.parent.get(b, -1)
        while a >= 0 and a not in joint:
            chain.append(a)
            a = ref.parent.get(a, -1)
        if a >= 0 and all(i in ref.bones for i in chain):
            below.setdefault(a, []).append((b, chain[::-1]))
    out: dict[int, float] = {}
    for a, kids in below.items():
        if not any(chain for _, chain in kids):
            continue
        if len(kids) < 3:
            # one chain and nothing to turn the file by (an ankle bone between Tifa's shin and
            # foot): the whole run from `a`'s joint to the end joint takes the file's length
            for b, chain in kids:
                d_ref = float(np.linalg.norm(ref.joint(b) - ref.joint(a)))
                d_in = float(np.linalg.norm(joint[b] - joint[a])) / unit
                if chain and d_ref * SCALE > 4 and d_in > 0:
                    for i in chain + ([b] if own else [a]):
                        out[i] = float(np.clip(d_in / d_ref, 0.4, 2.8))
            continue
        direct = [b for b, chain in kids if not chain]
        if own:
            start_in, start_ref = joint[a], ref.joint(a)
        elif direct:
            start_in = np.mean([joint[b] for b in direct], 0)
            start_ref = np.mean([ref.joint(b) for b in direct], 0)
        else:
            continue
        p_in = np.array([joint[b] - start_in for b, _ in kids]) / unit
        p_ref = np.array([ref.joint(b) - start_ref for b, _ in kids])
        try:
            _, r, _ = umeyama(np.vstack([[0, 0, 0], p_in]), np.vstack([[0, 0, 0], p_ref]), with_scale=False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        for (b, chain), want in zip(kids, p_in @ r.T):
            if not chain:
                continue
            path = [ref.joint(i) for i in chain] + [ref.joint(b)]
            if own:
                path, bones = [start_ref] + path, chain + [b]
            else:
                bones = chain                    # joint(chain[0]) is a's end; each bone's length places the next joint
                want = want - (path[0] - start_ref)
            seg = np.array([q - p_ for p_, q in zip(path, path[1:])])
            keep = np.linalg.norm(seg, axis=1) * SCALE > 2
            if not keep.any():
                continue
            v, bones = seg[keep], [i for i, k in zip(bones, keep) if k]
            want = want - seg[~keep].sum(0)
            even = float(np.linalg.norm(want) / max(np.linalg.norm(v.sum(0)), 1e-9))
            lam = 0.15 * float(np.mean(np.linalg.norm(v, axis=1)))
            lhs = np.vstack([v.T, lam * np.eye(len(v))])
            rhs = np.concatenate([want, lam * np.full(len(v), even)])
            f = np.clip(np.linalg.lstsq(lhs, rhs, rcond=None)[0], 0.4, 2.8)
            for i, k in zip(bones, f):
                out[i] = float(k)
    return out


def _field_lengths(joint: dict, axis: dict, ref: Reference, bones: list, unit: float,
                   how: str) -> tuple[dict[int, int], float, list[str]]:
    """input_lengths for a field skeleton: each bone's own length, its joint's distance
    from its parent's (FF7's sign); a joint FF7 keeps at its parent takes the file's
    offset along the parent's axis."""
    out = {}
    for b, pos in sorted(joint.items()):
        p = ref.parent.get(b, -1)
        if p < 0 or p not in joint or b >= len(bones):
            continue
        old = bones[b][0]
        d = float(np.linalg.norm(pos - joint[p])) / unit * SCALE
        ln = int(round(d)) * (-1 if old < 0 else 1)
        if old == 0:
            if d <= 4 or p not in axis:
                continue
            z = axis[p] / (np.linalg.norm(axis[p]) or 1.0)
            ln = int(round(-float(np.dot(pos - joint[p], z)) / unit * SCALE))
        if abs(ln - old) > 1:
            out[b] = ln
    notes = [f"bone lengths from {how}" + (f" (unit scale {unit:g})" if unit != 1.0 else "")] if out else []
    return out, unit, notes


def length_problems(target: Target, lengths: dict[int, int]) -> list[str]:
    """Why the build would refuse these bone lengths (empty: it takes them)."""
    if target.kind == "field":
        from .fieldmodel import proportions as fp
        v = target_model(target)
        return fp.length_problems(fp.Body.of(v.file, v.model), v.rest_pose(), lengths)
    from . import battlemodel as bm
    return bm.length_problems(target_model(target), lengths)


def reproportion(ref: Reference, lengths: dict[int, int]) -> None:
    """The reference with other bone lengths: every bone's rest frame moves with its new
    start (battle: its parent's new end; field: its own length, T145; the rotations are
    FF7's), and FF7's geometry rides along."""
    if not lengths:
        return
    from .battlemodel import SCALE as BSCALE
    order = sorted(ref.bones, key=lambda b: len(_chain(ref, b)))
    old = {b: m.copy() for b, m in ref.bones.items()}
    new: dict[int, np.ndarray] = {}
    for b in order:
        p = ref.parent.get(b, -1)
        if p < 0 or p not in old:
            new[b] = old[b]
            continue
        loc = np.linalg.inv(old[p]) @ old[b]
        own = b if ref.target.kind == "field" else p
        if own in lengths:
            loc[:3, 3] = [0.0, 0.0, -lengths[own] / BSCALE]
        new[b] = new[p] @ loc
    move = {b: new[b] @ np.linalg.inv(old[b]) for b in new}
    tris = ref.tris.copy()
    for b in np.unique(ref.tri_bone):
        sel = ref.tri_bone == b
        m = move.get(int(b), np.eye(4))
        flat = tris[sel].reshape(-1, 3)
        tris[sel] = (np.c_[flat, np.ones(len(flat))] @ m.T)[:, :3].reshape(-1, 3, 3)
    ref.bones, ref.tris = new, tris
    ref.lengths = dict(lengths)


# -- geometry helpers ---------------------------------------------------------------------------

def _areas(t: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def surface_samples(tris: np.ndarray, n: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """n points on the triangles (area-weighted) plus every centroid, and their triangle."""
    if not len(tris):
        return np.zeros((0, 3)), np.zeros(0, int)
    rng = np.random.default_rng(seed)
    a = _areas(tris)
    cen = tris.mean(1) if len(tris) <= 4 * n else np.zeros((0, 3))
    p = a / a.sum() if a.sum() > 0 else np.full(len(a), 1 / len(a))
    k = rng.choice(len(tris), size=n, p=p)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    pts = np.einsum("nk,nkd->nd", w, tris[k])
    return np.concatenate([pts, cen]), np.concatenate([k, np.arange(len(cen))])


def nearest(q: np.ndarray, pts: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Index of and distance to the nearest of `pts` for every query point."""
    idx = np.zeros(len(q), int)
    dist = np.zeros(len(q))
    p = pts.astype(np.float32)
    pp = (p * p).sum(1)
    for s in range(0, len(q), chunk):
        x = q[s:s + chunk].astype(np.float32)
        d = (x * x).sum(1)[:, None] - 2 * x @ p.T + pp[None]
        k = np.argmin(d, 1)
        idx[s:s + chunk] = k
        dist[s:s + chunk] = np.sqrt(np.maximum(d[np.arange(len(x)), k], 0))
    return idx, dist


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising |s R src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    e = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        e[2, 2] = -1
    r = u @ e @ vt
    var = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(d) @ e) / var) if with_scale and var > 0 else 1.0
    return s, r, mu_d - s * r @ mu_s


def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking direction a to direction b."""
    a = a / (np.linalg.norm(a) or 1)
    b = b / (np.linalg.norm(b) or 1)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def yaw_matrix(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


UPS = {"y": np.eye(3), "z": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),        # +Z up -> +Y up
       "-z": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), "-y": np.diag([1.0, -1.0, -1.0]),
       "x": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float), "-x": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)}


# -- skeleton roles: humanoid bones by name (input) and by shape (FF7) ------------------------

ROLE_WORDS = (       # checked in order on the lower-cased name with the side removed
    ("hand", ("thumb", "index", "middle", "ring", "pinky", "little", "finger", "palm", "hand", "wrist")),
    ("forearm", ("forearm", "lowerarm", "lower_arm", "elbow", "lowarm")),
    ("upperarm", ("upperarm", "upper_arm", "uparm", "arm")),
    ("shoulder", ("shoulder", "clavicle", "collar")),
    ("toe", ("toe", "ball")),
    ("foot", ("foot", "ankle", "heel")),
    ("thigh", ("upleg", "upperleg", "upper_leg", "thigh")),
    ("shin", ("lowerleg", "lower_leg", "calf", "shin", "knee", "leg")),
    ("head", ("head", "skull", "face", "jaw", "eye", "hair", "hat")),
    ("neck", ("neck",)),
    ("chest", ("upperchest", "chest", "spine", "torso", "abdomen", "belly", "ribcage", "breast", "body")),
    ("pelvis", ("hips", "hip", "pelvis", "waist")),
)
SIDED = {"hand", "forearm", "upperarm", "shoulder", "toe", "foot", "thigh", "shin"}


def name_role(name: str) -> str | None:
    """'mixamorig:LeftForeArm' -> 'forearm.L'; 'upper_arm.R' -> 'upperarm.R'; 'Hips' -> 'pelvis'."""
    n = _base(name).split(":")[-1].split("|")[-1].lower()
    n = re.sub(r"^(def|org|mch|j_bip|bip\d*|j)[-_. ]", "", n)
    side = None
    for pat, s in ((r"(^|[_. -])(l|left)($|[_. -])", "L"), (r"(^|[_. -])(r|right)($|[_. -])", "R"),
                   (r"^left", "L"), (r"^right", "R"), (r"left$", "L"), (r"right$", "R"),
                   (r"^l(?=[a-z])", "L"), (r"^r(?=[a-z])", "R")):
        if re.search(pat, n):
            side = s
            n = re.sub(pat, "_", n, count=1)
            break
    n = n.strip("_. -")
    for role, words in ROLE_WORDS:
        if any(w in n for w in words):
            if role in SIDED:
                return f"{role}.{side}" if side else None
            return role
    return None


def ff7_roles(ref: Reference) -> dict[str, int]:
    """Humanoid roles of FF7's meshed bones (pelvis, chest, head, upperarm.L ...),
    found from the skeleton's shape; {} when it isn't a humanoid. Read once, from FF7's own
    proportions: with a file's bone lengths the reference's geometry rides along, and a short
    neck under Barret's shoulders made his chest the highest part, so the head (T215)."""
    cached = getattr(ref, "_roles", None)
    if cached is not None:
        return dict(cached)
    ref._roles = roles = _ff7_roles(ref)
    return dict(roles)


def _ff7_roles(ref: Reference) -> dict[str, int]:
    meshed = ref.meshed
    if not meshed:
        return {}
    top = int(ref.tri_bone[np.argmax(ref.tris.reshape(-1, 3)[:, 1].reshape(-1, 3).max(1))])

    def chain(b: int) -> list[int]:
        out = []
        while b >= 0:
            out.append(b)
            b = ref.parent.get(b, -1)
        return out[::-1]
    spine = [b for b in chain(top) if b in meshed]
    if len(spine) < 2:
        return {}
    spine_set = set(spine)

    def meshed_parent(b: int) -> int:
        p = ref.parent.get(b, -1)
        while p >= 0 and p not in meshed:
            p = ref.parent.get(p, -1)
        return p
    starts = [b for b in sorted(meshed) if b not in spine_set and (meshed_parent(b) in spine_set
                                                                   or meshed_parent(b) < 0)]
    children: dict[int, list[int]] = {}
    for b in meshed:
        children.setdefault(meshed_parent(b), []).append(b)
    pts = ref.tris.reshape(-1, 3)
    ys = {b: pts[np.repeat(ref.tri_bone, 3) == b][:, 1] for b in meshed}
    limbs = []
    for s in starts:
        lim = [s]
        while children.get(lim[-1]):
            lim.append(max(children[lim[-1]], key=lambda c: len(ys[c])))
        filled = [ys[b] for b in lim if len(ys[b])]
        if not filled:            # a chain of empty bones (Cait Sith's): no limb to read
            continue
        low = min(y.min() for y in filled)
        limbs.append((lim, low, float(ref.joint(s)[0])))
    h = ref.height
    legs = [x for x in limbs if x[1] < ref.floor + 0.15 * h]
    roles = {"pelvis": spine[0], "head": spine[-1], "chest": spine[1] if len(spine) >= 3 else spine[0],
             "neck": spine[-2] if len(spine) >= 4 else spine[-1]}
    # Tifa's and Vincent's skeletons (T215): the root forks into the chest (and head), the hips
    # (and both legs) and each arm, so the pelvis is not under the head: it is the limb that
    # reaches the floor by two chains. The spine is then chest up.
    for lim, _, _ in list(legs):
        s0 = lim[0]

        def down(b: int) -> list[int]:
            out = [b]
            while children.get(out[-1]):
                out.append(max(children[out[-1]], key=lambda c: len(ys[c])))
            return out
        forks = [down(c) for c in children.get(s0, [])]
        forks = [f for f in forks if min((ys[b].min() for b in f if len(ys[b])), default=h) < ref.floor + 0.15 * h]
        if len(forks) >= 2:
            legs = [(f, 0.0, float(ref.joint(f[0])[0])) for f in forks]
            limbs = [x for x in limbs if x[0][0] != s0]
            roles.update({"pelvis": s0, "chest": spine[0], "neck": spine[-2] if len(spine) >= 3 else spine[-1]})
            break
    arms = [x for x in limbs if x not in legs and len(x[0]) >= 2 and x[1] >= ref.floor + 0.15 * h]
    size = {b: len(y) for b, y in ys.items()}
    for group, names in ((arms, ("upperarm", "forearm", "hand")), (legs, ("thigh", "shin", "foot", "toe"))):
        left = [x for x in group if x[2] > 0]
        right = [x for x in group if x[2] < 0]
        if not left or not right:
            return {}
        for side, xs in (("L", left), ("R", right)):
            # the longest chain; of equals (a cape's strips are as long as an arm) the one with most geometry
            lim = max(xs, key=lambda x: (len(x[0]), sum(size.get(b, 0) for b in x[0])))[0]
            if names[0] == "thigh" and len(lim) > 4:
                lim = lim[-4:]                 # a leg is named from the toes up: Tifa's starts with a piece of skirt
            for k, n in enumerate(names):
                roles[f"{n}.{side}"] = lim[min(k, len(lim) - 1)]
        if names[0] == "upperarm":
            for side in "LR":
                roles[f"shoulder.{side}"] = roles["chest"]
    return roles


# -- fitting -------------------------------------------------------------------------------------

@dataclass
class Fit:
    method: str
    pos: np.ndarray            # (T, 3, 3) in the starter's space
    bone: np.ndarray           # (T,) FF7 bone
    notes: list[str] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    transform: dict = field(default_factory=dict)
    tris: Tris | None = None   # the input triangles as fitted (subdivided by a surface transfer)


def subdivide(tris: Tris, maxlen: float, limit: int = 40000, levels: int = 3,
              straddles=None) -> tuple[Tris, int]:
    """Split every triangle of a piece 1 -> 4 (edge midpoints, attributes
    interpolated) while the piece has an edge longer than `maxlen`, so bone
    boundaries can fall between triangles. Whole pieces, so no T-junctions.
    `straddles(pos) -> bool per triangle` limits it to pieces that cross a bone
    boundary (a piece inside one bone needs no split)."""
    done = 0
    for _ in range(levels):
        if not len(tris):
            break
        e = np.linalg.norm(tris.pos - tris.pos[:, [1, 2, 0]], axis=2).max(1)
        comp, _ = components(tris.pos)
        hot = e > maxlen
        if straddles is not None:
            hot &= np.isin(comp, np.unique(comp[straddles(tris.pos)]))
        long_comps = np.unique(comp[hot])
        sel = np.isin(comp, long_comps)
        if not sel.any() or len(tris) + 3 * int(sel.sum()) > limit:
            break
        done += 1
        a = tris.take(sel)
        keep = tris.take(~sel)

        def mid(x, i, j):
            return (x[:, i] + x[:, j]) / 2
        out = []
        for corners in ((0, "01", "20"), ("01", 1, "12"), ("20", "12", 2), ("01", "12", "20")):
            def pick(x, c):
                return x[:, c] if isinstance(c, int) else mid(x, int(c[0]), int(c[1]))
            fields = {}
            for k in ("pos", "uv", "col", "local"):
                x = getattr(a, k)
                fields[k] = np.stack([pick(x, c) for c in corners], 1)
            j = a.joint
            fields["joint"] = np.stack([j[:, c] if isinstance(c, int) else j[:, int(c[0])] for c in corners], 1)
            out.append(Tris(fields["pos"], fields["uv"], fields["col"], a.mat.copy(), fields["joint"], a.node.copy(),
                            a.skinned.copy(), fields["local"]))
        tris = Tris.concat([keep] + out)
    return tris, done


def _apply(pos: np.ndarray, s: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return s * pos @ r.T + t


def _mappable(ref: Reference, b: int) -> int:
    """A bone that can carry geometry: itself if FF7 had geometry there, else
    the nearest meshed ancestor (field parts can't be added; battle geometry on
    an empty joint doesn't follow the body)."""
    k = b
    while k >= 0 and k not in ref.meshed:
        k = ref.parent.get(k, -1)
    return k if k >= 0 else b


def joint_map(scene: Scene, ref: Reference, bones_file: Path | None) -> tuple[dict[int, int], str]:
    """Input joint index -> FF7 bone, and how it was found."""
    sk = scene.skeleton
    if bones_file is not None:
        import tomllib
        data = tomllib.loads(Path(bones_file).read_text())
        table = data.get("bones", data)
        out = {}
        for j, n in enumerate(sk.names):
            v = table.get(_base(n)) if isinstance(table, dict) else None
            if v is not None:
                out[j] = _mappable(ref, int(v))
        if not out:
            raise Refused(f"{bones_file}: none of its bone names are in the model ({', '.join(sk.names[:12])} ...)")
        return out, f"bone map {Path(bones_file).name}"
    nums = sk.bone_numbers()
    used = {b: j for b, j in nums.items() if b in ref.bones}
    if len(used) >= max(2, len(ref.bones) // 2):
        return {j: _mappable(ref, b) for b, j in used.items()}, "starter skeleton (boneNN)"
    roles = ff7_roles(ref)
    if roles:
        out = {}
        for j, n in enumerate(sk.names):
            r = name_role(n)
            if r and r in roles:
                out[j] = _mappable(ref, roles[r])
        core = {name_role(sk.names[j]) for j in out}
        if {"pelvis", "head", "upperarm.L", "upperarm.R", "thigh.L", "thigh.R"} <= core:
            return out, "own skeleton (humanoid names)"
    return {}, ""


def _group_roots(sk: Skeleton, jmap: dict[int, int]) -> dict[int, int]:
    """FF7 bone -> the input joint at the top of the joints mapped to it."""
    roots: dict[int, int] = {}
    depth = {}

    def d(j):
        if j not in depth:
            depth[j] = 0 if sk.parent[j] < 0 else d(sk.parent[j]) + 1
        return depth[j]
    for j, b in jmap.items():
        if b not in roots or d(j) < d(roots[b]):
            roots[b] = j
    return roots


def fit_mapped(scene: Scene, ref: Reference, jmap: dict[int, int], how: str, repose: str = "auto") -> Fit:
    """Skeleton-driven fit: global similarity, then (when the pose differs) each
    FF7 bone's part re-posed rigidly onto FF7's joints."""
    sk, tris = scene.skeleton, scene.tris
    # every joint inherits the bone of its nearest mapped ancestor
    full = dict(jmap)
    for j in range(len(sk.names)):
        k = j
        while k >= 0 and k not in jmap:
            k = sk.parent[k]
        if k >= 0:
            full[j] = jmap[k]
    roots = _group_roots(sk, jmap)
    bones_sorted = sorted(roots)
    src = np.array([sk.pos[roots[b]] for b in bones_sorted])
    dst = np.array([ref.joint(b) for b in bones_sorted])
    notes = []
    upright = False               # the model stands upright facing +Z after the global fit (a humanoid's rest pose)
    if len(src) >= 3 and how.startswith("starter"):
        s, r, t = umeyama(src, dst)
    else:
        # humanoid: scale from pose-independent lengths, orientation from up and left
        roles = ff7_roles(ref)
        inv = {}
        for j, b in jmap.items():
            inv.setdefault(name_role(sk.names[j]), []).append(j)

        def top(role):
            js = inv.get(role) or []
            return min(js, key=lambda j: len(_ancestors(sk, j))) if js else None
        need = ["pelvis", "head", "upperarm.L", "upperarm.R", "thigh.L", "shin.L", "foot.L"]
        jj = {r: top(r) for r in need}
        if any(v is None for v in jj.values()) or not roles:
            s, r, t = umeyama(src, dst) if len(src) >= 3 else (1.0, np.eye(3), dst.mean(0) - src.mean(0))
        else:
            P = {k: sk.pos[v] for k, v in jj.items()}
            F = {k: ref.joint(roles[k]) for k in need}
            if roles["head"] in roots:
                # FF7's head joint is the base of the neck: measure to the file's joint that lands on
                # it (its neck), not to its head joint, or the model comes out a tenth small (T215)
                P["head"] = sk.pos[roots[roles["head"]]]
            spans = [("thigh.L", "shin.L"), ("shin.L", "foot.L")]
            if roles["pelvis"] in _chain(ref, roles["head"]):
                spans.append(("head", "pelvis"))
            # else the hips are a branch beside the chest (Tifa's, Vincent's skeletons): FF7's pelvis
            # joint is the chest's, and the trunk's length says nothing of the scale
            lin = sum(np.linalg.norm(P[a] - P[b]) for a, b in spans)
            lff = sum(np.linalg.norm(F[a] - F[b]) for a, b in spans)
            s = lff / lin if lin > 0 else 1.0
            up = P["head"] - P["pelvis"]
            left = P["upperarm.L"] - P["upperarm.R"]
            up /= np.linalg.norm(up)
            left = left - up * np.dot(left, up)
            left /= np.linalg.norm(left)
            fwd = np.cross(left, up)
            src_frame = np.stack([left, up, fwd], 1)          # columns: the character's left, up, front
            r = np.eye(3) @ src_frame.T                       # onto +X left, +Y up, +Z front
            t = F["pelvis"] - s * r @ P["pelvis"]
            upright = True
    pos = _apply(tris.pos, s, r, t)
    jpos = _apply(sk.pos, s, r, t)
    resid = np.linalg.norm(jpos[[roots[b] for b in bones_sorted]] - dst, axis=1)
    h = ref.height or 1.0
    tf = {"scale": round(float(s), 5), "rotation": np.round(r, 4).tolist(), "translation": np.round(t, 4).tolist(),
          "joint_residual_max": round(float(resid.max() / h), 4) if len(resid) else 0.0}
    # triangles -> bones: the majority of their corners' joints; unmapped ones by proximity later
    cb = np.vectorize(lambda j: full.get(int(j), -1))(tris.joint) if len(tris) else np.zeros((0, 3), int)
    bone = np.array([np.bincount(row[row >= 0]).argmax() if (row >= 0).any() else -1 for row in cb], int)
    method = how
    exact = np.zeros(len(tris), bool)
    if how.startswith("starter"):
        exact = _bone_local(scene, ref, pos, bone, tf)
        if exact.all():
            method += ", parts in their bones' frames"
    loose = ~exact
    if loose.any() and (repose == "always" or (repose == "auto" and len(resid) and resid.max() > 0.04 * h)):
        turns = _upright_turns(ref) if upright else {}
        moved = _repose(pos, bone, jpos, sk, jmap, roots, ref, cb, turns, _soles(ref) if upright else {})
        pos[loose] = moved[loose]
        method += ", parts re-posed onto FF7's joints"
        if turns:
            rl = {b: k for k, b in ff7_roles(ref).items() if k in ("head", "chest", "foot.L", "foot.R")}
            notes.append("turned as FF7 holds them, not as their neighbours swing: " +
                         ", ".join(f"{rl.get(b, 'toes')} (bone{b:02d})" for b in sorted(turns) if b in roots))
        notes.append(f"the model's pose differs from FF7's rest pose (joints up to {resid.max() / h:.0%} of the "
                     f"height off after scaling): each part was turned rigidly onto FF7's joints")
    return Fit(method, pos, bone, notes, transform=tf, tris=tris)


def _bone_local(scene: Scene, ref: Reference, pos: np.ndarray, bone: np.ndarray, tf: dict) -> np.ndarray:
    """Meshes parented to a boneNN node (a file made from the starter): placed exactly
    in that bone's frame at FF7's rest pose, whatever pose the file was saved in;
    only the unit scale (bone lengths against FF7's) is taken from the file."""
    sk, tris = scene.skeleton, scene.tris
    nums = sk.bone_numbers()
    jb = {j: b for b, j in nums.items() if b in ref.bones}
    ratios = []
    for b, j in nums.items():
        pb = ref.parent.get(b, -1)
        if pb in nums and b in ref.bones and pb in ref.bones and scene.node_world:
            d_ref = np.linalg.norm(ref.joint(b) - ref.joint(pb))
            d_in = np.linalg.norm(scene.node_world[sk.nodes[j]][:3, 3] - scene.node_world[sk.nodes[nums[pb]]][:3, 3])
            if d_ref > 1e-4 and d_in > 0:
                ratios.append(d_in / d_ref)
    su = float(np.median(ratios)) if ratios else 1.0
    if ref.unit is not None:
        su = ref.unit             # the file's lengths were taken (T141): its ratios are proportions, not units
    sel = (~tris.skinned) & (tris.joint[:, 0] >= 0) & np.all(tris.joint == tris.joint[:, :1], axis=1) & \
        np.isin(tris.joint[:, 0], list(jb))
    for j in np.unique(tris.joint[sel, 0]):
        b = jb[int(j)]
        k = sel & (tris.joint[:, 0] == j)
        loc = tris.local[k].reshape(-1, 3) / su
        pos[k] = (np.c_[loc, np.ones(len(loc))] @ ref.bones[b].T)[:, :3].reshape(-1, 3, 3)
        bone[k] = _mappable(ref, b)
    if sel.any():
        tf["unit_scale"] = round(su, 5)
        tf["bone_local_triangles"] = int(sel.sum())
    return sel


def _ancestors(sk: Skeleton, j: int) -> list[int]:
    out = []
    while sk.parent[j] >= 0:
        j = sk.parent[j]
        out.append(j)
    return out


def _bone_axis(ref: Reference) -> np.ndarray | None:
    """The axis FF7's bones run along in their own frames: where a child's joint sits, seen
    from its parent (one axis for the whole skeleton)."""
    ax = []
    for b, p in ref.parent.items():
        if p in ref.bones and b in ref.bones:
            loc = (np.linalg.inv(ref.bones[p]) @ np.append(ref.joint(b), 1.0))[:3]
            n = np.linalg.norm(loc)
            if n > 1e-5:
                ax.append(loc / n)
    if not ax:
        return None
    m = np.mean(ax, 0)
    return m / np.linalg.norm(m) if np.linalg.norm(m) > 0.9 else None


def _upright_turns(ref: Reference) -> dict[int, np.ndarray]:
    """Rotations for the parts a joint's direction can't turn, for a model that stands upright
    facing +Z (left +X, up +Y). A head has no child joint and a foot's bone says nothing of its
    sole, so both used to take a neighbour's swing: heads tipped with the chest, feet stood on
    their toes. FF7's own model says how it holds them:

    * the head: up along FF7's head bone, facing where its textured face polygons (the eyes) face;
    * a foot whose toes FF7 lays along the floor (and the toes): flat, pointing where they point.

    {} for what can't be read (no roles, no textured face, a foot off the floor): those parts
    keep the neighbour's swing."""
    roles = ff7_roles(ref)
    axis = _bone_axis(ref)
    if not roles or axis is None:
        return {}
    out: dict[int, np.ndarray] = {}
    h = ref.height or 1.0
    hb = roles.get("head")
    if hb in ref.bones:
        up = ref.bones[hb][:3, :3] @ axis
        up /= np.linalg.norm(up)
        n = _face_normal(ref, hb)
        if up[1] > 0.5 and n is not None:
            front = n - up * np.dot(n, up)
            if np.linalg.norm(front) > 0.3:
                front /= np.linalg.norm(front)
                out[hb] = np.stack([np.cross(up, front), up, front], 1)
    cb, al, ar = roles.get("chest"), roles.get("upperarm.L"), roles.get("upperarm.R")
    if cb in ref.bones and hb in ref.bones and al in ref.bones and ar in ref.bones and cb not in _chain(ref, al):
        # a chest the arms don't hang from (Tifa's, Vincent's: they hang from the root) has only
        # the head to point at, which leaves its twist open: it faces as the shoulders stand
        up = ref.joint(hb) - ref.joint(cb)
        across = ref.joint(al) - ref.joint(ar)
        if np.linalg.norm(up) > 1e-6:
            up /= np.linalg.norm(up)
            across = across - up * np.dot(across, up)
            if np.linalg.norm(across) > 1e-6:
                across /= np.linalg.norm(across)
                out[cb] = np.stack([across, up, np.cross(across, up)], 1)
    for side in "LR":
        fb, tb = roles.get(f"foot.{side}"), roles.get(f"toe.{side}")
        if fb not in ref.bones or tb not in ref.bones:
            continue
        pts = ref.tris[np.isin(ref.tri_bone, [fb, tb])].reshape(-1, 3)
        if not len(pts):
            continue
        toes = ref.bones[tb][:3, :3] @ axis
        # on the floor: the toes lie along it (the file's leg lengths may have lifted the whole
        # reference off the floor: only the foot's own bones are asked). A heel FF7 holds up
        # (Yuffie's back foot) comes down with the shoe, which is one rigid piece: on its toes
        # alone it hung in the air
        if abs(toes[1]) > 0.35 * np.linalg.norm(toes):
            continue                                   # toes pointing up or down: a foot off the floor
        toes[1] = 0.0
        if np.linalg.norm(toes) < 0.5:
            continue
        toes /= np.linalg.norm(toes)
        up = np.array([0.0, 1.0, 0.0])
        r = np.stack([np.cross(up, toes), up, toes], 1)
        out[fb] = r
        out[tb] = r
    return out


def _soles(ref: Reference) -> dict[int, float]:
    """FF7 foot bone -> the height of its sole (the lowest point of FF7's foot and toes), for the
    feet `_upright_turns` lays flat. A file's shoe is not as tall from ankle to sole as FF7's
    boot: laid on FF7's ankle joint it floats, or sinks, by the difference. The shoe is set down
    on FF7's sole level instead (the build keeps that level on the floor)."""
    roles = ff7_roles(ref)
    turns = _upright_turns(ref)
    out: dict[int, float] = {}
    for side in "LR":
        fb, tb = roles.get(f"foot.{side}"), roles.get(f"toe.{side}")
        if fb in turns and tb in ref.bones:
            pts = ref.tris[np.isin(ref.tri_bone, [fb, tb])].reshape(-1, 3)
            if len(pts):
                out[fb] = float(pts[:, 1].min())
    return out


def _face_normal(ref: Reference, head: int) -> np.ndarray | None:
    """Where FF7's textured head polygons (eyes, mouth, a whole face) face, from the starter."""
    cached = getattr(ref, "_face_normal", None)
    if cached is not None and cached[0] == head:
        return cached[1]
    n = None
    try:
        sc = read_scene(ref.starter)
        inv = {j: b for b, j in sc.skeleton.bone_numbers().items()}
        tb = np.array([inv.get(int(j), -1) for j in sc.tris.joint[:, 0]])
        tex = np.array([0 <= m < len(sc.materials) and sc.materials[m].image is not None for m in sc.tris.mat], bool)
        t = sc.tris.pos[(tb == head) & tex]
        if len(t):
            total = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0)
            if np.linalg.norm(total) > 1e-9:
                n = total / np.linalg.norm(total)
    except (ValueError, KeyError, OSError, IndexError):
        n = None
    ref._face_normal = (head, n)
    return n


def _repose(pos, bone, jpos, sk, jmap, roots, ref: Reference, cb, turns: dict | None = None,
            soles: dict | None = None) -> np.ndarray:
    """Rotate each FF7 bone's triangles about their input root joint so the root
    lands on FF7's joint and the direction to the child parts matches FF7's. `turns`
    (`_upright_turns`) are whole rotations for the parts that rule can't turn."""
    rot: dict[int, np.ndarray] = {}
    order = sorted(roots, key=lambda b: len(_chain(ref, b)))
    out = pos.copy()
    for b in order:
        rj = roots[b]
        kids = [c for c in roots if c != b and _ff7_parent_in(ref, c, roots) == b]
        src = [jpos[roots[c]] - jpos[rj] for c in kids]
        dst = [ref.joint(c) - ref.joint(b) for c in kids]
        if len(kids) >= 2:
            _, r, _ = umeyama(np.array([[0, 0, 0]] + src), np.array([[0, 0, 0]] + dst), with_scale=False)
        elif len(kids) == 1:
            r = min_rotation(src[0], dst[0])
        else:
            p = _ff7_parent_in(ref, b, roots)
            r = rot.get(p, np.eye(3))
        if turns and b in turns:
            r = turns[b]
        rot[b] = r
        sel = bone == b
        out[sel] = (pos[sel] - jpos[rj]) @ r.T + ref.joint(b)
        if soles and b in soles and sel.any():
            out[sel] += [0.0, soles[b] - float(out[sel][..., 1].min()), 0.0]
    return out


def _chain(ref: Reference, b: int) -> list[int]:
    out = []
    while b >= 0:
        out.append(b)
        b = ref.parent.get(b, -1)
    return out


def _ff7_parent_in(ref: Reference, b: int, roots: dict) -> int:
    p = ref.parent.get(b, -1)
    while p >= 0 and p not in roots:
        p = ref.parent.get(p, -1)
    return p


def surface_score(pts: np.ndarray, ref_pts: np.ndarray, h: float) -> dict:
    d1 = nearest(pts, ref_pts)[1] / h
    d2 = nearest(ref_pts, pts)[1] / h
    return {"model_on_reference": round(float((d1 < 0.06).mean()), 3),
            "reference_covered": round(float((d2 < 0.06).mean()), 3),
            "chamfer": round(float(d1.mean() + d2.mean()), 4)}


def fit_surface(scene: Scene, ref: Reference, up: str | None = None, yaw: float | None = None,
                scale: float | None = None) -> Fit:
    """No usable skeleton: search up axis and facing for the best overlap with the
    reference at the starter's height, then transfer bones by proximity."""
    tris = scene.tris
    h = ref.height
    ref_pts, _ = surface_samples(ref.tris, 3000, 1)
    src_pts, _ = surface_samples(tris.pos, 3000, 2)
    rc = ref.tris.reshape(-1, 3)
    rmid = (rc.min(0) + rc.max(0)) / 2
    trials = []
    for u in ([up] if up else ["y", "z", "-z", "x", "-x", "-y"]):
        for y in ([yaw] if yaw is not None else [0.0, 90.0, 180.0, 270.0]):
            r = yaw_matrix(y) @ UPS[u]
            p = src_pts @ r.T
            ext = p.max(0) - p.min(0)
            s = scale if scale else (h / ext[1] if ext[1] > 0 else 1.0)
            p = p * s
            mid = (p.min(0) + p.max(0)) / 2
            t = np.array([rmid[0] - mid[0], ref.floor - p[:, 1].min(), rmid[2] - mid[2]])
            sc = surface_score(p + t, ref_pts, h)
            trials.append((sc["chamfer"], u, y, s, r, t, sc))
    trials.sort(key=lambda x: x[0])
    best = trials[0]
    default = next((x for x in trials if x[1] == (up or "y") and x[2] == (yaw if yaw is not None else 0.0)), best)
    notes = []
    pick = best
    if default is not best and default[0] <= best[0] * 1.12:
        pick = default            # nearly as good: trust the file's own convention (glTF: Y up, front +Z)
        notes.append(f"facing kept as authored (up {pick[1]}, yaw {pick[2]:g}); the best other orientation "
                     f"(up {best[1]}, yaw {best[2]:g}) scored about the same")
    elif pick is not default:
        notes.append(f"orientation found by overlap with the reference: up axis {pick[1]}, turned {pick[2]:g} deg "
                     f"(pass --up/--yaw to override)")
    _, u, y, s, r, t, sc = pick
    fitted = Tris(*[getattr(tris, k) for k in Tris.FIELDS])
    fitted.pos = _apply(tris.pos, s, r, t)
    n0 = len(fitted)
    fitted, levels = subdivide(fitted, 0.06 * h, straddles=lambda pos: _straddles(pos, ref))
    if levels:
        notes.append(f"pieces that cross a joint split up to {4 ** levels}x ({n0} -> {len(fitted)} triangles) so "
                     f"bones can part between them; decimated back to the budget per bone")
    tf = {"scale": round(float(s), 5), "up": u, "yaw": y, "translation": np.round(t, 4).tolist()}
    bone = transfer_bones(fitted.pos, ref)
    return Fit("surface transfer (no skeleton)", fitted.pos, bone, notes, sc, tf, tris=fitted)


def _straddles(pos: np.ndarray, ref: Reference) -> np.ndarray:
    """Triangles whose corners and centroid are nearest to different bones' geometry."""
    pts, tri_of = _ref_samples(ref)
    q = np.concatenate([pos.mean(1), pos[:, 0], pos[:, 1], pos[:, 2]])
    k, _ = nearest(q, pts)
    votes = ref.tri_bone[tri_of][k].reshape(4, -1).T
    return (votes != votes[:, :1]).any(1)


def _ref_samples(ref: Reference) -> tuple[np.ndarray, np.ndarray]:
    if getattr(ref, "_samples", None) is None:
        ref._samples = surface_samples(ref.tris, 20000, 3)
    return ref._samples


def transfer_bones(pos: np.ndarray, ref: Reference, smooth: int = 2) -> np.ndarray:
    """Each triangle on the bone of the nearest reference geometry (centroid and
    corners vote), then a few rounds of neighbour majority to clean specks."""
    pts, tri_of = _ref_samples(ref)
    pbone = ref.tri_bone[tri_of]
    q = np.concatenate([pos.mean(1), pos[:, 0], pos[:, 1], pos[:, 2]])
    k, _ = nearest(q, pts)
    votes = pbone[k].reshape(4, -1).T
    bone = np.array([np.bincount(np.r_[v, v[0]]).argmax() for v in votes])
    if smooth and len(pos) > 3:
        key = np.round(pos.reshape(-1, 3) * 1e4).astype(np.int64)
        _, vid = np.unique(key, axis=0, return_inverse=True)
        vid = vid.reshape(-1, 3)
        by_v: dict[int, list[int]] = {}
        for t, row in enumerate(vid):
            for v in row:
                by_v.setdefault(int(v), []).append(t)
        nbrs = [set(x for v in row for x in by_v[int(v)]) - {t} for t, row in enumerate(vid)]
        for _ in range(smooth):
            new = bone.copy()
            for t, ns in enumerate(nbrs):
                if not ns:
                    continue
                nb = bone[list(ns)]
                if (nb == bone[t]).sum() == 0:
                    vals, cnt = np.unique(nb, return_counts=True)
                    if cnt.max() >= 2:
                        new[t] = vals[np.argmax(cnt)]
            bone = new
    return bone


def components(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connected pieces (triangles sharing a corner position) and whether each is
    closed (every edge used twice)."""
    key = np.round(pos.reshape(-1, 3) * 1e5).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    parent = np.arange(vid.max() + 1 if len(vid) else 0)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in vid:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    comp = np.array([find(a) for a in vid[:, 0]])
    _, comp = np.unique(comp, return_inverse=True)
    edges: dict[tuple, int] = {}
    for t, (a, b, c) in enumerate(vid):
        for e in ((a, b), (b, c), (c, a)):
            k = (min(e), max(e))
            edges[k] = edges.get(k, 0) + 1
    open_ = np.zeros(comp.max() + 1 if len(comp) else 0, bool)
    for t, (a, b, c) in enumerate(vid):
        if any(edges[(min(e), max(e))] != 2 for e in ((a, b), (b, c), (c, a))):
            open_[comp[t]] = True
    return comp, ~open_


def tidy(f: Fit) -> None:
    """Closed pieces turned inside out (a negative scale, flipped normals) get their
    winding back; after a surface transfer, a closed piece that is mostly on one
    bone goes wholly onto it (a rigid part, no seam to tear)."""
    if not len(f.pos):
        return
    comp, closed = components(f.pos)
    vol = np.einsum("ti,ti->t", f.pos[:, 0], np.cross(f.pos[:, 1], f.pos[:, 2])) / 6
    flipped = 0
    for c in np.nonzero(closed)[0]:
        sel = comp == c
        if vol[sel].sum() < 0:
            f.pos[sel] = f.pos[sel][:, [0, 2, 1]]
            flipped += 1
    if flipped:
        f.notes.append(f"{flipped} closed pieces were inside out (faces wound inward): turned right way out")
    if f.method.startswith("surface"):
        merged = 0
        area = _areas(f.pos)
        for c in np.nonzero(closed)[0]:
            sel = comp == c
            vals = np.unique(f.bone[sel])
            share = np.array([area[sel & (f.bone == v)].sum() for v in vals])
            if len(vals) > 1 and share.max() >= MERGE_SHARE * share.sum():
                f.bone[sel] = vals[np.argmax(share)]
                merged += 1
        if merged:
            f.notes.append(f"{merged} closed pieces mostly on one bone put wholly on it")


def fit_model(scene: Scene, ref: Reference, bones_file: Path | None = None, up: str | None = None,
              yaw: float | None = None, scale: float | None = None, repose: str = "auto") -> Fit:
    jmap, how = joint_map(scene, ref, bones_file)
    if jmap and up is None and yaw is None and scale is None:
        f = fit_mapped(scene, ref, jmap, how, repose)
        loose = f.bone < 0
        if loose.any():
            f.bone[loose] = transfer_bones(f.pos[loose], ref) if loose.sum() else f.bone[loose]
            f.notes.append(f"{int(loose.sum())} triangles not weighted to a mapped bone: put on the nearest "
                           f"reference geometry's bone")
    else:
        if scene.skeleton.names and not jmap and len(scene.skeleton.names) > 3:
            names = ", ".join(_base(n) for n in scene.skeleton.names[:10])
            note = (f"its skeleton ({names} ...) maps to no FF7 bones by name: fitted by surface instead "
                    f"(name the bones like the starter's boneNN, use humanoid names, or pass --bones map.toml)")
        else:
            note = ""
        f = fit_surface(scene, ref, up, yaw, scale)
        if note:
            f.notes.insert(0, note)
    ref_pts, _ = surface_samples(ref.tris, 3000, 1)
    f.quality = surface_score(surface_samples(f.pos, 3000, 2)[0], ref_pts, ref.height)
    f.bone = np.array([_mappable(ref, int(b)) for b in f.bone])
    tidy(f)
    if f.tris is None:
        f.tris = scene.tris
    f.tris = Tris(*[f.pos if k == "pos" else getattr(f.tris, k) for k in Tris.FIELDS])
    return f


def _tf_text(tf: dict) -> str:
    """The fit's transform in words: scale, turn, up axis, how far the joints were off."""
    bits = [f"scale {tf['scale']:g}"] if "scale" in tf else []
    if "unit_scale" in tf and abs(tf["unit_scale"] - 1) > 1e-3:
        bits.append(f"unit scale {tf['unit_scale']:g}")
    if "up" in tf:
        bits.append(f"up {tf['up']}, turned {tf['yaw']:g} deg")
    elif "rotation" in tf:
        r = np.array(tf["rotation"])
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))
        bits.append(f"turned {ang:.0f} deg")
    t = tf.get("translation")
    if t is not None:
        bits.append(f"moved {np.linalg.norm(t):.2f} m")
    if tf.get("joint_residual_max"):
        bits.append(f"joints off by up to {tf['joint_residual_max']:.0%} of the height after the global fit")
    if tf.get("bone_local_triangles"):
        bits.append(f"{tf['bone_local_triangles']} triangles placed in their bones' frames")
    return ", ".join(bits)


def judge_fit(f: Fit, ref: Reference) -> list[str]:
    """Refusal reasons for a fit that can't be right."""
    q = f.quality
    why = []
    if f.method.startswith("surface") and (q["model_on_reference"] < 0.45 or q["chamfer"] > 0.2):
        why.append(f"the model does not line up with {ref.target.name}'s {ref.source} at its rest pose (only "
                   f"{q['model_on_reference']:.0%} of its surface within 6% of the height; {q['reference_covered']:.0%} "
                   f"of the reference covered). Model it in the starter's rest pose (template turnaround.png), give "
                   f"it a skeleton named like the starter's or humanoid bone names, or pass --bones map.toml; "
                   f"--up/--yaw/--scale override the orientation search")
    if not len(f.pos):
        why.append("no triangles")
    return why


# -- colours and textures ------------------------------------------------------------------------

def _sample(img: Image.Image, uv: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape[:2]
    x = np.clip(np.floor((uv[..., 0] % 1.0) * w).astype(int), 0, w - 1)
    y = np.clip(np.floor((uv[..., 1] % 1.0) * h).astype(int), 0, h - 1)
    return a[y, x]


def corner_colours(tris: Tris, mats: list[Material]) -> tuple[np.ndarray, np.ndarray]:
    """sRGB 0-255 per corner (texture x vertex colour x material), and the colour
    spread inside each textured triangle (0 for untextured ones)."""
    col = linear_to_srgb(tris.col) * 255.0
    spread = np.zeros(len(tris))
    w = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2],
                  [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
    w /= w.sum(1, keepdims=True)
    for mi, m in enumerate(mats):
        if m.image is None:
            continue
        sel = tris.mat == mi
        if not sel.any():
            continue
        uv = tris.uv[sel]
        cen = uv.mean(1, keepdims=True)
        inner = uv + 0.25 * (cen - uv)                  # pulled inside: no bleed across UV islands
        tex = _sample(m.image, inner)[..., :3]
        col[sel] = col[sel] * tex / 255.0
        pts = np.einsum("kc,tcd->tkd", w, uv)
        s = _sample(m.image, pts)[..., :3]
        spread[sel] = s.std(1).mean(1)
    return np.clip(col, 0, 255), spread


def smooth_normals(pos: np.ndarray, group: np.ndarray | None = None, crease: float = CREASE) -> np.ndarray:
    """(T, 3, 3) corners -> (T, 3, 3) unit corner normals, Gouraud style as FF7's models
    have them: corners at the same place (and in the same `group`, e.g. the bone) average
    the normals of the faces around them, weighted by the corner angle, but only the faces
    within `crease` degrees of their own (a shoe's sole against its upper stays a hard edge)."""
    pos = np.asarray(pos, float)
    t = len(pos)
    if not t:
        return np.zeros((0, 3, 3))
    fn = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fu = np.where(fl > 1e-12, fn / np.maximum(fl, 1e-12), 0.0)
    ang = np.zeros((t, 3))
    for k in range(3):
        a = pos[:, (k + 1) % 3] - pos[:, k]
        b = pos[:, (k + 2) % 3] - pos[:, k]
        den = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
        ang[:, k] = np.arccos(np.clip((a * b).sum(1) / den, -1, 1))
    flat = pos.reshape(-1, 3)
    tol = max(float(np.abs(flat).max()), 1e-9) * 1e-5
    key = np.round(flat / tol).astype(np.int64)
    if group is not None:
        key = np.c_[key, np.repeat(np.asarray(group, np.int64), 3)]
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    cf = np.repeat(fu, 3, axis=0)                     # each corner's own face normal
    wf = cf * ang.reshape(-1, 1)
    out = cf.copy()
    cos = np.cos(np.radians(crease))
    order = np.argsort(vid, kind="stable")
    for grp in np.split(order, np.flatnonzero(np.diff(vid[order])) + 1):
        if len(grp) > 1:
            f = cf[grp]
            out[grp] = ((f @ f.T) >= cos).astype(float) @ wf[grp]
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(ln > 1e-12, out / np.maximum(ln, 1e-12), cf)
    return out.reshape(t, 3, 3)


def bake_light(pos: np.ndarray, col: np.ndarray, group: np.ndarray | None = None) -> np.ndarray:
    """Battle models carry their shading in the vertex colours, per corner (FF7's do: Gouraud,
    smooth across a part, not one shade per face): a key light from above in front."""
    n = smooth_normals(pos, group)
    k = 0.62 + 0.38 * np.clip(n @ (LIGHT / np.linalg.norm(LIGHT)), 0, 1)
    return np.clip(col * k[..., None], 0, 255)


# -- the atlas: detailed textured triangles packed into FF7's texture page -----------------------

@dataclass
class Atlas:
    image: Image.Image          # indexed, the TIM's size
    uv: dict[int, np.ndarray]   # triangle index -> (3, 2) uv in the atlas (0-1)
    row: int                    # palette row
    scale: float
    notes: list[str] = field(default_factory=list)


def _islands(uv_px: np.ndarray, mats: np.ndarray) -> list[list[int]]:
    """Triangles connected through shared UV corners (same image)."""
    key = {}
    parent = list(range(len(uv_px)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for t, (tri, m) in enumerate(zip(uv_px, mats)):
        for c in tri:
            k = (int(m), round(float(c[0]), 1), round(float(c[1]), 1))
            if k in key:
                parent[find(t)] = find(key[k])
            else:
                key[k] = t
    groups: dict[int, list[int]] = {}
    for t in range(len(uv_px)):
        groups.setdefault(find(t), []).append(t)
    return list(groups.values())


def _pack(sizes: list[tuple[int, int]], w: int, h: int) -> list[tuple[int, int]] | None:
    """Shelf packing, tallest first; None if it doesn't fit."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    out: list = [None] * len(sizes)
    x = y = shelf = 0
    for i in order:
        bw, bh = sizes[i]
        if bw > w or bh > h:
            return None
        if x + bw > w:
            x, y, shelf = 0, y + shelf, 0
        if y + bh > h:
            return None
        out[i] = (x, y)
        x += bw
        shelf = max(shelf, bh)
    return out


def make_atlas(tris: Tris, mats: list[Material], cand: np.ndarray, size: tuple[int, int], bpp: int,
               row: int) -> Atlas | None:
    """Pack the candidate triangles' texture islands into a size[0] x size[1] page at
    one common scale, quantised to 2^bpp colours (index 0 transparent)."""
    idx = np.nonzero(cand)[0]
    if not len(idx):
        return None
    W, H = size
    islands = []
    for t_list in _islands_by_mat(tris, mats, idx):
        mi = int(tris.mat[t_list[0]])
        img = mats[mi].image
        iw, ih = img.size
        px = tris.uv[t_list] * [iw, ih]
        lo = np.floor(px.reshape(-1, 2).min(0)).astype(int)
        hi = np.ceil(px.reshape(-1, 2).max(0)).astype(int)
        islands.append((t_list, mi, lo, np.maximum(hi - lo, 1)))
    notes = []
    while islands:
        best = None
        lo_s, hi_s = 0.02, 4.0
        for _ in range(24):
            s = (lo_s + hi_s) / 2
            sizes = [(int(math.ceil(e[0] * s)) + 2, int(math.ceil(e[1] * s)) + 2) for *_, e in islands]
            pl = _pack(sizes, W, H)
            if pl is not None:
                best = (s, pl, sizes)
                lo_s = s
            else:
                hi_s = s
        if best and best[0] >= 0.3:
            break
        # too small to read: drop the least detailed island (it becomes vertex colours)
        islands.sort(key=lambda isl: -len(isl[0]))
        notes.append(f"{len(islands[-1][0])} textured triangles left to vertex colours (no room in the "
                     f"{W}x{H} page)")
        islands.pop()
    if not islands or best is None:
        return None
    s, pl, sizes = best
    page = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    uvs = {}
    for (t_list, mi, lo, ext), (x, y), (bw, bh) in zip(islands, pl, sizes):
        img = mats[mi].image
        crop = img.crop((int(lo[0]), int(lo[1]), int(lo[0] + ext[0]), int(lo[1] + ext[1])))
        tw, th = max(1, bw - 2), max(1, bh - 2)
        crop = crop.resize((tw, th), Image.LANCZOS).convert("RGBA")
        arr = np.asarray(crop).copy()
        arr[..., 3] = np.where(arr[..., 3] >= 128, 255, 0)
        pad = Image.fromarray(arr).resize((tw + 2, th + 2), Image.NEAREST)   # 1 px bleed round the island
        page.alpha_composite(pad, (x, y))
        page.alpha_composite(Image.fromarray(arr), (x + 1, y + 1))
        iw, ih = img.size
        for t in t_list:
            px = tris.uv[t] * [iw, ih]
            q = (px - lo) * [tw / ext[0], th / ext[1]] + [x + 1, y + 1]
            uvs[int(t)] = q / [W, H]
    ncol = (1 << bpp) - 1
    rgba = np.asarray(page)
    opaque = rgba[..., 3] >= 128
    rgb = Image.fromarray(np.where(opaque[..., None], rgba[..., :3], 0).astype(np.uint8))
    q = rgb.quantize(colors=ncol, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    ind = np.asarray(q).astype(np.uint8) + 1
    ind[~opaque] = 0
    pal = q.getpalette()[:3 * ncol]
    out = Image.fromarray(ind, "P")
    out.putpalette([0, 0, 0] + pal + [0, 0, 0] * (256 - 1 - ncol))
    out.info["transparency"] = 0
    return Atlas(out, uvs, row, s, notes)


def _islands_by_mat(tris: Tris, mats: list[Material], idx: np.ndarray) -> list[list[int]]:
    out = []
    for mi in sorted(set(int(m) for m in tris.mat[idx])):
        sel = idx[tris.mat[idx] == mi]
        img = mats[mi].image
        px = tris.uv[sel] * img.size
        for isl in _islands(px, tris.mat[sel]):
            out.append([int(sel[k]) for k in isl])
    return out


# -- budget and decimation ------------------------------------------------------------------------

def budget(ref: Reference, max_polys: int | None = None) -> dict:
    from . import battlemodel as bm
    orig = int(ref.original.stats.get("polygons", 0)) if ref.original is not None else 0
    kind = ref.target.kind
    if max_polys:
        total = max_polys
    elif kind == "field":
        total = max(FIELD_BUDGET, orig) if orig > FIELD_BUDGET else FIELD_BUDGET
    elif kind == "battle":
        total = min(bm.BIGGEST, max(int(orig * 1.25), BATTLE_MIN))
    else:
        # the overlay slot is the limit: ~26 bytes a triangle (a 20-byte gouraud triangle and its share of
        # 8-byte vertices); the importer's encode decides, and intake shrinks until it fits
        total = max(200, int((ref.room or 0) / 26)) if ref.room else max(orig, 200)
    polygons = total
    if kind == "field":
        # the field importer pairs triangles into quads (T165): decimate to more triangles than the
        # polygon budget; the import check counts polygons and intake shrinks until they fit
        total = int(total * FIELD_PAIRING)
    out = {"triangles": total, "polygons": polygons, "per_part": PART_LIMIT if kind == "field" else None,
           "original": orig,
           **({"slot_bytes": ref.room} if ref.room else {})}
    if kind == "battle":
        out["memory"] = battle_memory(ref.target.name)
    elif kind == "field":
        out["disc"] = field_disc_room(ref.target.name)
    return out


def field_disc_room(name: str) -> dict:
    """A party model's BCX: the bytes (compressed) FF7's sectors hold. Past them the party models move
    beside FIELD/ (T488; to the end of the disc, ~0.37 s per map load, once that room is full; the build and
    make check warn)."""
    from .fieldmodel.mod import room
    from .fieldmodel.psx import PARTY_FILES
    from .preview.sources import _DISCS
    if name.upper() not in PARTY_FILES.values():
        return {}
    try:
        return {"file": f"{name.upper()}.BCX", "bytes": room(_DISCS.get(None, 1), f"FIELD/{name.upper()}.BCX")}
    except (KeyError, OSError, ValueError):
        return {}


def battle_memory(name: str) -> dict:
    """The RAM a battle model may take (battlemodel.budget_problems, T159): the build's importer
    refuses more, and intake shrinks the model until it fits."""
    from . import battlemodel as bm
    from .preview.sources import _DISCS
    try:
        fp = bm.footprint(bm.load(_DISCS.get(None, 1), name))
    except (KeyError, OSError, ValueError):
        return {}
    out = {"role": fp.role, "file_bytes": max(bm.LOAD_BUFFER, fp.file)}
    if fp.role == "party":
        out |= {"body_bytes": max(bm.PARTY_SLOT, fp.heap), "weapon_bytes": bm.WEAPON_COPY}
    elif fp.role == "enemy":
        out["enemy_bytes"] = fp.heap
    else:
        out["file_bytes"] = fp.file
    return out


def allocate(counts: dict, total: int, fixed: dict, per_part: int | None) -> dict:
    """Target triangles per group: textured groups fixed; the rest water-filled
    (one cap for all, the small groups kept whole: a 12-triangle box decimated
    to 6 is a spike, a 900-triangle sphere at 200 is still a sphere)."""
    free = max(0, total - sum(fixed.values()))
    flex = {k: n for k, n in counts.items() if k not in fixed}
    out = dict(fixed)
    if sum(flex.values()) <= free:
        cap = max(flex.values(), default=0)
    else:
        lo, hi = 0, max(flex.values())
        while lo < hi:                      # the largest cap whose total fits
            mid = (lo + hi + 1) // 2
            if sum(min(n, mid) for n in flex.values()) <= free:
                lo = mid
            else:
                hi = mid - 1
        cap = max(lo, 8)
    for k, n in flex.items():
        t = min(n, cap)
        if per_part:
            t = min(t, per_part)
        out[k] = t
    return out


def decimate(groups: list[dict], work: Path, log=print) -> dict:
    """Blender's Decimate on each group that is over its target."""
    todo = [g for g in groups if g["target"] < len(g["faces"])]
    if not todo:
        return {}
    job = work / "decimate.json"
    out = work / "decimated.json"
    job.write_text(json.dumps({"mode": "decimate", "groups": todo, "out": str(out)}))
    _blender(job, "decimate", log)
    return {g["id"]: g for g in json.loads(out.read_text())["groups"]}


def _weld(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    key = np.round(pos.reshape(-1, 3) * 1e5).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    verts = np.zeros((len(uniq), 3))
    verts[inv] = pos.reshape(-1, 3)
    return verts, inv.reshape(-1, 3)


# -- the output glTF: the starter with new meshes ---------------------------------------------------

def _drop_nodes(doc: dict, drop: set[int]) -> None:
    nodes = doc["nodes"]
    keep = [i for i in range(len(nodes)) if i not in drop]
    remap = {old: new for new, old in enumerate(keep)}
    doc["nodes"] = [nodes[i] for i in keep]
    for n in doc["nodes"]:
        if "children" in n:
            n["children"] = [remap[c] for c in n["children"] if c in remap]
            if not n["children"]:
                del n["children"]
    for s in doc.get("scenes", []):
        s["nodes"] = [remap[c] for c in s.get("nodes", []) if c in remap]
    for sk in doc.get("skins", []):
        sk["joints"] = [remap[j] for j in sk["joints"]]
        if "skeleton" in sk:
            sk["skeleton"] = remap[sk["skeleton"]]
    for a in doc.get("animations", []):
        a["channels"] = [c for c in a["channels"] if c["target"].get("node") in remap]
        for c in a["channels"]:
            c["target"]["node"] = remap[c["target"]["node"]]


def _compact(doc: dict, blob: bytes, writer) -> None:
    """Copy the buffer views the kept accessors and images use into `writer`."""
    used_acc: set[int] = set()
    for sk in doc.get("skins", []):
        if "inverseBindMatrices" in sk:
            used_acc.add(sk["inverseBindMatrices"])
    for a in doc.get("animations", []):
        for s in a["samplers"]:
            used_acc |= {s["input"], s["output"]}
    for m in doc.get("meshes", []):
        for p in m["primitives"]:
            used_acc |= set(p["attributes"].values())
            if "indices" in p:
                used_acc.add(p["indices"])
    accs = doc.get("accessors", [])
    views = doc.get("bufferViews", [])
    used_views = {accs[i]["bufferView"] for i in used_acc if "bufferView" in accs[i]}
    used_views |= {im["bufferView"] for im in doc.get("images", []) if "bufferView" in im}
    vmap = {}
    for v in sorted(used_views):
        bv = views[v]
        o = bv.get("byteOffset", 0)
        nv = writer.view(blob[o:o + bv["byteLength"]], bv.get("target"))
        if "byteStride" in bv:
            writer.doc["bufferViews"][nv]["byteStride"] = bv["byteStride"]
        vmap[v] = nv
    amap = {}
    for i in sorted(used_acc):
        a = dict(accs[i])
        if "bufferView" in a:
            a["bufferView"] = vmap[a["bufferView"]]
        writer.doc["accessors"].append(a)
        amap[i] = len(writer.doc["accessors"]) - 1
    for sk in doc.get("skins", []):
        if "inverseBindMatrices" in sk:
            sk["inverseBindMatrices"] = amap[sk["inverseBindMatrices"]]
    for a in doc.get("animations", []):
        for s in a["samplers"]:
            s["input"], s["output"] = amap[s["input"]], amap[s["output"]]
    for m in doc.get("meshes", []):
        for p in m["primitives"]:
            p["attributes"] = {k: amap[v] for k, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = amap[p["indices"]]
    for im in doc.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = vmap[im["bufferView"]]


@dataclass
class Part:
    bone: int
    pos: np.ndarray           # (T, 3, 3) starter space
    col: np.ndarray           # (T, 3, 3) sRGB 0-255
    uv: np.ndarray | None     # (T, 3, 2) for textured triangles
    material: str             # "ff7_color", "ff7_tex_pal0", "vertex colour", "eye"...


def _floats(doc: dict, blob: bytearray, acc: int) -> tuple[np.ndarray, int]:
    """An accessor's float data (count, components) and its byte offset in the blob (tightly packed)."""
    a = doc["accessors"][acc]
    bv = doc["bufferViews"][a["bufferView"]]
    if bv.get("byteStride") or a.get("componentType") != 5126:
        raise ValueError(f"accessor {acc}: not tightly packed floats")
    n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(bytes(blob[o:o + 4 * n * a["count"]]), "<f4").reshape(a["count"], n).astype(float), o


def _field_lengths_into(doc: dict, blob: bytes, lengths: dict[int, int]) -> bytes:
    """A field starter with other bone lengths (T145): each changed joint's own translation
    (0, 0, -length / 512), the skin's inverse bind matrices for the moved joints (the parts'
    bind-space positions stay what they are), and the joints' translation keys in every
    clip, as moving the joints in Blender's edit mode gives."""
    nodes = doc["nodes"]
    num = {i: int(m.group(2)) for i, n in enumerate(nodes)
           if (m := JOINT_RE.match(_base(n.get("name", "")))) and m.group(1) == "bone"}
    old_world, _ = node_worlds(doc)
    for i, b in num.items():
        if b in lengths:
            t = list(nodes[i].get("translation", [0.0, 0.0, 0.0]))
            nodes[i]["translation"] = [t[0], t[1], -lengths[b] / SCALE]
    new_world, _ = node_worlds(doc)
    out = bytearray(blob)
    for sk in doc.get("skins", []):
        if "inverseBindMatrices" not in sk:
            continue
        ibm, o = _floats(doc, out, sk["inverseBindMatrices"])
        m = ibm.reshape(-1, 4, 4).transpose(0, 2, 1)
        for k, j in enumerate(sk["joints"]):
            m[k] = np.linalg.inv(new_world[j]) @ old_world[j] @ m[k]      # the same bind -> world
        out[o:o + 4 * ibm.size] = m.transpose(0, 2, 1).reshape(-1).astype("<f4").tobytes()
    for a in doc.get("animations", []):
        for ch in a.get("channels", []):
            t = ch.get("target", {})
            b = num.get(t.get("node"))
            if b in lengths and t.get("path") == "translation":
                vals, o = _floats(doc, out, a["samplers"][ch["sampler"]]["output"])
                vals[:, 2] = -lengths[b] / SCALE
                out[o:o + 4 * vals.size] = vals.reshape(-1).astype("<f4").tobytes()
    return bytes(out)


def _starter_part_bones(doc: dict, starter: Path) -> dict[int, int]:
    """Starter node index -> bone index for non-reference field `partNN` nodes."""
    nodes = doc.get("nodes", [])
    skins = doc.get("skins") or []
    if not skins:
        return {}
    joint_to_bone: dict[int, int] = {}
    for ji, ni in enumerate(skins[0].get("joints", [])):
        jm = JOINT_RE.match(_base(nodes[ni].get("name", "")))
        if jm and jm.group(1) == "bone":
            joint_to_bone[ji] = int(jm.group(2))
    from .fieldmodel.gltf import Gltf
    g = Gltf(starter)
    out: dict[int, int] = {}
    for i, n in enumerate(nodes):
        nm = _base(n.get("name", ""))
        if "mesh" not in n or not re.fullmatch(r"part\d+", nm) or (n.get("extras") or {}).get("fs7_reference"):
            continue
        prims = doc["meshes"][n["mesh"]].get("primitives") or []
        if prims and "JOINTS_0" in prims[0].get("attributes", {}):
            js = g.accessor(prims[0]["attributes"]["JOINTS_0"])
            if len(js):
                b = joint_to_bone.get(int(js[0][0]))
                if b is not None:
                    out[i] = b
    return out


def write_gltf(ref: Reference, parts: list[Part], out: Path, atlas: Atlas | None, provenance: dict,
               keep_materials: dict[str, int] | None = None,
               keep_bones: set[int] | list[int] | tuple[int, ...] | None = None) -> dict:
    """The starter with its meshes replaced by `parts` (weapons kept; field parts on `keep_bones` kept)."""
    from . import templates
    from .fieldmodel.gltf import ELEMENT_ARRAY_BUFFER, FLOAT, UINT, USHORT, Writer
    doc, blob = templates._read_glb(ref.starter)
    nodes = doc["nodes"]
    kind = ref.target.kind
    keep_set = {int(b) for b in (keep_bones or ())}
    if ref.lengths and kind == "field":     # T145: each joint at its own new length; skin and clips follow
        blob = _field_lengths_into(doc, blob, ref.lengths)
    elif ref.lengths:             # the file's bone lengths (T141): each child joint at its parent's new end
        num = {i: int(m.group(2)) for i, n in enumerate(nodes)
               if (m := JOINT_RE.match(_base(n.get("name", "")))) and m.group(1) == "bone"}
        for i, b in num.items():
            for c in nodes[i].get("children", []):
                if c in num and b in ref.lengths:
                    t = list(nodes[c].get("translation", [0.0, 0.0, 0.0]))
                    nodes[c]["translation"] = [t[0], t[1], -ref.lengths[b] / SCALE]
    kept_part_nodes: set[int] = set()
    if kind == "field" and keep_set:
        part_bones = _starter_part_bones(doc, ref.starter)
        kept_part_nodes = {ni for ni, b in part_bones.items() if b in keep_set}
    drop = set()
    for i, n in enumerate(nodes):
        nm = _base(n.get("name", ""))
        if "mesh" in n and not re.fullmatch(r"weapon\d+(_mesh)?", nm) and i not in kept_part_nodes:
            drop.add(i)
    # the starter's textured materials the parts still use (field eyes/mouths, battle palette rows kept as is)
    old_mats = doc.get("materials", [])
    _drop_nodes(doc, drop)
    nodes = doc["nodes"]
    kept_meshes = sorted({n["mesh"] for n in nodes if "mesh" in n})
    mmap = {m: k for k, m in enumerate(kept_meshes)}
    doc["meshes"] = [doc["meshes"][m] for m in kept_meshes]
    for n in nodes:
        if "mesh" in n:
            n["mesh"] = mmap[n["mesh"]]
    w = Writer()
    w.doc["asset"] = doc.get("asset", {"version": "2.0"})
    w.doc["asset"]["generator"] = "fs7 intake"
    # materials: what the kept meshes use + ours
    used_old = sorted({p["material"] for m in doc["meshes"] for p in m["primitives"] if "material" in p})
    wanted = {p.material for p in parts}
    keep_named = [i for i, m in enumerate(old_mats) if m.get("name") in wanted and m.get("name") not in
                  ("ff7_color", "vertex colour") and not (atlas and m.get("name") == f"ff7_tex_pal{atlas.row}")]
    keep_idx = sorted(set(used_old) | set(keep_named))
    mat_out = []
    tex_src = []
    for i in keep_idx:
        m = json.loads(json.dumps(old_mats[i]))
        t = (m.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if t is not None:
            tex = doc["textures"][t["index"]]
            tex_src.append((len(mat_out), tex))
        mat_out.append(m)
    matmap = {i: k for k, i in enumerate(keep_idx)}
    for m in doc["meshes"]:
        for p in m["primitives"]:
            if "material" in p:
                p["material"] = matmap[p["material"]]
    by_name = {m.get("name"): k for k, m in enumerate(mat_out)}
    colour_name = "vertex colour" if kind == "field" else "ff7_color"
    if colour_name not in by_name:
        mat_out.append({"name": colour_name, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1],
                                                                       "metallicFactor": 0, "roughnessFactor": 1}})
        by_name[colour_name] = len(mat_out) - 1
    # images: keep the starter's for kept textured materials, add the atlas
    old_images = doc.get("images", [])
    images_out, textures_out, samplers = [], [], doc.get("samplers") or [{"magFilter": 9728, "minFilter": 9728}]
    for k, tex in tex_src:
        src = tex.get("source")
        im = old_images[src]
        images_out.append(im)
        textures_out.append({"sampler": 0, "source": len(images_out) - 1})
        mat_out[k]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = len(textures_out) - 1
    doc["images"] = images_out
    if atlas is not None:
        name = f"ff7_tex_pal{atlas.row}"
        buf = io.BytesIO()
        atlas.image.save(buf, "PNG", transparency=0)
        doc["images"].append({"name": name, "mimeType": "image/png", "_png": buf.getvalue()})
        textures_out.append({"sampler": 0, "source": len(doc["images"]) - 1})
        mat_out.append({"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": len(textures_out) - 1},
                                                               "metallicFactor": 0, "roughnessFactor": 1}})
        by_name[name] = len(mat_out) - 1
    doc["materials"] = mat_out
    doc["textures"] = textures_out
    doc["samplers"] = samplers
    pngs = [(k, im.pop("_png")) for k, im in enumerate(doc["images"]) if "_png" in im]
    _compact(doc, blob, w)
    for k, png in pngs:
        doc["images"][k]["bufferView"] = w.view(png)
    worlds, parent = node_worlds(doc)
    bone_node = {int(m.group(2)): i for i, n in enumerate(nodes)
                 if (m := JOINT_RE.match(_base(n.get("name", "")))) and m.group(1) == "bone"}
    root_scene = doc["scenes"][doc.get("scene", 0)]
    by_bone: dict[int, list[Part]] = {}
    for p in parts:
        by_bone.setdefault(p.bone, []).append(p)
    lin = srgb_to_linear(np.arange(256) / 255.0)
    for b, ps in sorted(by_bone.items()):
        prims = []
        # field: smooth corner normals over the whole part (the engine lights each corner by its
        # normal, as FF7's own models are shaded); without NORMAL the importer takes face normals
        normals = smooth_normals(np.concatenate([p.pos for p in ps])) if kind == "field" else None
        at = 0
        for p in ps:
            n = len(p.pos)
            flat = p.pos.reshape(-1, 3)
            if kind == "field":
                inv = np.linalg.inv(ref.bind[b])
            else:
                inv = np.linalg.inv(worlds[bone_node[b]])
            local = (np.c_[flat, np.ones(len(flat))] @ inv.T)[:, :3]
            attrs = {"POSITION": w.accessor(local.astype(np.float32), "VEC3", minmax=True)}
            c = lin[np.clip(np.round(p.col.reshape(-1, 3)), 0, 255).astype(int)]
            attrs["COLOR_0"] = w.accessor(c.astype(np.float32), "VEC3")
            if p.uv is not None:
                attrs["TEXCOORD_0"] = w.accessor(p.uv.reshape(-1, 2).astype(np.float32), "VEC2")
            if kind == "field":
                nrm = normals[at:at + n].reshape(-1, 3) @ inv[:3, :3].T
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                attrs["NORMAL"] = w.accessor(nrm.astype(np.float32), "VEC3")
                attrs["JOINTS_0"] = w.accessor(np.tile([ref.skin_joint[b], 0, 0, 0], (3 * n, 1)), "VEC4", USHORT)
                attrs["WEIGHTS_0"] = w.accessor(np.tile([1.0, 0, 0, 0], (3 * n, 1)), "VEC4", FLOAT)
            ind = w.accessor(np.arange(3 * n, dtype=np.uint32), "SCALAR", UINT, ELEMENT_ARRAY_BUFFER)
            prims.append({"attributes": attrs, "indices": ind, "material": by_name[p.material]})
            at += n
        existing_names = {n.get("name") for n in doc["nodes"]}
        mesh_name = f"part{b:02d}" if kind == "field" else f"bone{b:02d}_mesh"
        if kind == "field" and mesh_name in existing_names:
            mesh_name = f"bone{b:02d}_part"
        doc["meshes"].append({"name": mesh_name, "primitives": prims})
        if kind == "field":
            doc["nodes"].append({"name": mesh_name, "mesh": len(doc["meshes"]) - 1, "skin": 0})
            root_scene["nodes"].append(len(doc["nodes"]) - 1)
        else:
            doc["nodes"].append({"name": mesh_name, "mesh": len(doc["meshes"]) - 1})
            nodes[bone_node[b]].setdefault("children", []).append(len(doc["nodes"]) - 1)
    for k in ("nodes", "scenes", "scene", "skins", "animations", "meshes", "materials", "textures", "samplers",
              "images"):
        if k in doc:
            w.doc[k] = doc[k]
    ex = doc.get("extras", {})
    ex.pop("fs7_template", None)
    ex["fs7_intake"] = provenance
    if keep_set:
        ex["fs7_keep_bones"] = sorted(keep_set)
    else:
        ex.pop("fs7_keep_bones", None)
    w.doc["extras"] = ex
    out.parent.mkdir(parents=True, exist_ok=True)
    w.save(out)
    return {"bytes": out.stat().st_size, "meshes": len(by_bone)}


# -- the whole run ----------------------------------------------------------------------------------

@dataclass
class Options:
    file: str | None = None           # summon creature file
    rig: str | None = None
    bones: Path | None = None
    up: str | None = None
    yaw: float | None = None
    scale: float | None = None
    max_polys: int | None = None
    textures: str = "auto"            # auto | colours | atlas
    repose: str = "auto"              # auto | always | never
    proportions: str = "auto"         # auto (a starter skeleton's bone lengths) | file (also humanoid) | keep
    install: bool = True
    try_: bool = True
    submit: bool = True
    preview: bool = True
    who: str = "intake"
    note: str = ""
    out: Path | None = None
    compare: bool = True
    lit: bool = False                 # battle: the colours already carry FF7's shading (the model kit's files)
    keep_bones: tuple[int, ...] = ()  # field: bones whose FF7 starter partNN nodes stay verbatim (T571)


@dataclass
class Report:
    source: str
    target: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    def step(self, name: str, ok: bool, **info) -> dict:
        d = {"step": name, "ok": ok, **info}
        self.steps.append(d)
        return d

    def text(self) -> str:
        t = self.target
        lines = [f"fs7 model intake: {self.source}", f"  as {t.get('asset')} ({t.get('kind')} {t.get('name')}"
                 + (f", {t.get('file')}" if t.get("file") else "") + f"; {t.get('title', '')})"]
        if self.refused:
            lines.append("REFUSED:")
            lines += [f"  - {r}" for r in self.refused]
        for s in self.steps:
            mark = "ok  " if s["ok"] else "FAIL"
            info = {k: v for k, v in s.items() if k not in ("step", "ok", "lines")}
            lines.append(f"[{mark}] {s['step']}" + (f": {_brief(info)}" if info else ""))
            for line in s.get("lines", []):
                lines.append(f"       {line}")
        if self.warnings:
            lines.append("warnings:")
            lines += [f"  - {w}" for w in self.warnings]
        if self.files:
            lines.append("files:")
            lines += [f"  {k}: {v}" for k, v in self.files.items()]
        if self.timings:
            lines.append("timings: " + ", ".join(f"{k} {v:.1f}s" for k, v in self.timings.items()))
        return "\n".join(lines)


def _brief(d: dict) -> str:
    out = []
    for k, v in d.items():
        if isinstance(v, float):
            v = round(v, 3)
        if isinstance(v, (dict, list)) and len(json.dumps(v)) > 140:
            v = json.dumps(v)[:137] + "..."
        out.append(f"{k} {v}")
    return "; ".join(out)


def out_dir(target: Target, out: Path | None) -> Path:
    if out:
        return Path(out)
    from .tasks import channel
    return config.OUT / channel() / "intake" / target.asset_id.replace("/", "-")


def install_paths(target: Target) -> list[Path]:
    """Where the build reads the model (a named-cast field asset: every instance)."""
    mod = config.MOD
    if target.kind == "field":
        return [mod / "models" / "field" / f"{n.upper()}.glb" for n in (target.instances or [target.name])]
    if target.kind == "battle":
        return [mod / "models" / "battle" / target.name / f"{target.name}.glb"]
    return [mod / "summons" / _summon_toml(target).stem / f"{target.name}.glb"]


def _summon_toml(target: Target) -> Path:
    """mod/summons/<cameo>.toml of this summon (an existing one that names it, else a new one)."""
    import tomllib
    folder = config.MOD / "summons"
    from . import summons
    for p in sorted(folder.glob("*.toml")) if folder.exists() else []:
        try:
            data = tomllib.loads(p.read_text())
            if summons.find(data.get("summon", p.stem)).key == target.summon.key:
                return p
        except (tomllib.TOMLDecodeError, KeyError, OSError):
            continue
    slug = re.sub(r"[^a-z0-9]+", "-", target.summon.cameo.lower()).strip("-")
    return folder / f"{slug}.toml"


def set_summon_gltf(target: Target, glb: Path) -> Path:
    """Point the summon's toml [model] at the glTF (keeps its other tables)."""
    toml = _summon_toml(target)
    rel = glb.relative_to(toml.parent).as_posix()
    if not toml.exists():
        toml.parent.mkdir(parents=True, exist_ok=True)
        toml.write_text(f'# {target.summon.cameo} on {target.summon.ff7} (fs7 model intake)\n'
                        f'summon = "{target.summon.key}"\n\n[model]\ngltf = "{rel}"\n')
        return toml
    import tomllib
    from . import summons
    text = toml.read_text()
    files = [f for f in target.summon.files if f in summons.MODEL_AT]
    try:
        current = tomllib.loads(text).get("model", {}).get("gltf")
    except tomllib.TOMLDecodeError:
        current = None
    mapping = {files[0]: current} if isinstance(current, str) else {k.upper(): v for k, v in dict(current or {}).items()}
    mapping[target.file] = rel                     # a summon's other creature keeps its file (Odin: ODIN2 + ODIN1)
    if list(mapping) == [files[0]]:
        line = f'gltf = "{rel}"'
    else:
        line = "gltf = { " + ", ".join(f'"{k}" = "{v}"' for k, v in sorted(mapping.items())) + " }"
    m = re.search(r"^\[model\][^\[]*", text, re.M)
    if m:
        body = m.group(0)
        body2 = re.sub(r"^\s*(hide|gltf)\s*=.*\n?", "", body, flags=re.M)
        body2 = body2.rstrip("\n") + "\n" + line + "\n\n"
        text = text[:m.start()] + body2 + text[m.end():].lstrip("\n")
    else:
        text = text.rstrip("\n") + f"\n\n[model]\n{line}\n"
    toml.write_text(text)
    return toml


def _import_check(target: Target, glb: Path) -> tuple[list[str], dict]:
    """The build's own importer on the file: problems (empty = fine) and facts."""
    from .preview.sources import load
    kw = {"weapon": None} if target.kind == "battle" else ({"file": target.file} if target.kind == "summon" else {})
    name = target.summon.key if target.kind == "summon" else target.name
    ld = load(target.kind, name, glb, **kw)
    facts = dict(ld.extra)
    facts["notes"] = list(ld.notes)
    facts["polygons"] = ld.model.stats.get("polygons")
    facts["vertices"] = ld.model.stats.get("vertices")
    probs = list(ld.errors)
    if target.kind == "summon" and "bytes" in ld.extra and ld.extra["bytes"][1] > ld.extra["bytes"][0]:
        probs.append(f"creature container {ld.extra['bytes'][1]} bytes, its overlay slot holds {ld.extra['bytes'][0]}")
    return probs, facts


def build_parts(ref: Reference, tris: Tris, fit: Fit, mats: list[Material], opts: Options, work: Path,
                bud: dict, log=print, shrink: float = 1.0) -> tuple[list[Part], Atlas | None, dict]:
    """Colours, atlas, decimation: the meshes per bone."""
    kind = ref.target.kind
    col, spread = corner_colours(tris, mats)
    info = {}
    # textured triangles that keep a starter material by name (made from the starter: eye, mouth, ff7_tex_palN)
    starter_tex = np.zeros(len(tris), bool)
    tex_names = {"eye", "mouth"} if kind == "field" else set()
    keep_mat = np.full(len(tris), "", object)
    for mi, m in enumerate(mats):
        nm = _base(m.name)
        if nm in tex_names or (kind != "field" and re.fullmatch(r"ff7_tex_pal\d+", nm) and m.image is not None
                               and _starter_image_size(ref, nm) == m.image.size):
            sel = tris.mat == mi
            starter_tex |= sel
            keep_mat[sel] = nm
    # These pixels remain in the native texture page. Sampling them into
    # vertex colours too would multiply the texture twice, blackening eyes
    # and other retained textured surfaces (especially transparent borders).
    col[starter_tex] = linear_to_srgb(tris.col[starter_tex]) * 255.0
    atlas = None
    cand = np.zeros(len(tris), bool)
    tim = _tim_info(ref) if kind != "field" else None
    if kind != "field" and tim and opts.textures != "colours" and not starter_tex.any():
        has_img = np.array([0 <= m < len(mats) and mats[m].image is not None for m in tris.mat], bool)
        cand = has_img & ((spread > DETAIL) if opts.textures == "auto" else True)
        if cand.any():
            row = tim["free_row"]
            atlas = make_atlas(tris, mats, cand, (tim["width"], tim["height"]), tim["bpp"], row)
            if atlas is not None:
                cand = np.zeros(len(tris), bool)
                cand[list(atlas.uv)] = True
                info["atlas"] = {"triangles": int(cand.sum()), "scale": round(atlas.scale, 3),
                                 "size": f"{tim['width']}x{tim['height']}", "bpp": tim["bpp"], "palette_row": row,
                                 "notes": atlas.notes}
                if tim.get("weapon_rows"):
                    info["atlas"]["weapon_rows"] = tim["weapon_rows"]
            else:
                cand[:] = False
    elif kind != "field" and not tim and any(m.image is not None for m in mats):
        info["textures"] = f"{ref.target.name} has no texture page: textures baked into vertex colours"
    if kind == "field" and any(m.image is not None and _base(m.name) not in tex_names for m in mats):
        info["textures"] = ("field bodies are vertex-coloured in FF7: textures baked into corner colours (eyes and "
                            "mouths only from the starter's eye/mouth polygons, FIELD.TDB)")
    if kind != "field" and not opts.lit:
        col = bake_light(fit.pos, col, fit.bone)
    # groups: (bone, material)
    keys = []
    for t in range(len(tris)):
        if cand[t]:
            keys.append((int(fit.bone[t]), f"ff7_tex_pal{atlas.row}"))
        elif starter_tex[t]:
            keys.append((int(fit.bone[t]), keep_mat[t]))
        else:
            keys.append((int(fit.bone[t]), "vertex colour" if kind == "field" else "ff7_color"))
    groups: dict[tuple, list[int]] = {}
    for t, k in enumerate(keys):
        groups.setdefault(k, []).append(t)
    counts = {k: len(v) for k, v in groups.items()}
    fixed = {k: n for k, n in counts.items() if k[1] not in ("ff7_color", "vertex colour")}
    total = int(bud["triangles"] * shrink)
    per_part = bud.get("per_part")
    if per_part:
        per_part = int(per_part * min(1.0, shrink + 0.15))
    targets = allocate(counts, total, fixed, per_part)
    if per_part:                     # a field part holds every group on its bone
        by_bone: dict[int, int] = {}
        for k, n in targets.items():
            by_bone[k[0]] = by_bone.get(k[0], 0) + n
        for k in targets:
            over = by_bone[k[0]] / per_part
            if over > 1 and k not in fixed:
                targets[k] = max(4, int(targets[k] / over))
    jobs = []
    gid = {}
    for i, (k, ts) in enumerate(sorted(groups.items())):
        gid[k] = i
        if targets[k] < len(ts):
            verts, faces = _weld(fit.pos[ts])
            jobs.append({"id": i, "verts": verts.tolist(), "faces": faces.tolist(),
                         "col": (col[ts] / 255.0).tolist(), "uv": None, "target": int(targets[k])})
    done = decimate(jobs, work, log) if jobs else {}
    parts = []
    before = after = 0
    for k, ts in sorted(groups.items()):
        before += len(ts)
        i = gid[k]
        if i in done:
            d = done[i]
            pos = np.array(d["tris"], float).reshape(-1, 3, 3)
            c = np.array(d["col"], float).reshape(-1, 3, 3) * 255.0
            if not len(pos):
                continue
            parts.append(Part(k[0], pos, c, None, k[1]))
            after += len(pos)
        else:
            uv = None
            if k[1].startswith("ff7_tex_pal") and atlas is not None and k[1] == f"ff7_tex_pal{atlas.row}":
                uv = np.array([atlas.uv[t] for t in ts])
            elif k[1] not in ("ff7_color", "vertex colour"):
                uv = tris.uv[ts]
            parts.append(Part(k[0], fit.pos[ts], col[ts], uv, k[1]))
            after += len(ts)
    info.update({"triangles_in": before, "triangles_out": after, "target": total,
                 "decimated_groups": len(done), "bones": len({p.bone for p in parts})})
    return parts, atlas, info


def _starter_image_size(ref: Reference, mat_name: str):
    t = _tim_info(ref)
    return (t["width"], t["height"]) if t else None


def _tim_info(ref: Reference) -> dict | None:
    """The FF7 model's texture page: size, bpp, palette rows, the rows weapons use."""
    from . import battlemodel as bm, lzss, summons
    from .preview.sources import _DISCS
    if getattr(ref, "_tim", None) is not None:
        return ref._tim or None
    d = _DISCS.get(None, 1)
    t = ref.target
    if t.kind == "battle":
        model = bm.load(d, t.name)
    else:
        data = d.read(f"MAGIC/{t.file}")
        blob = lzss.decompress(data) if t.file.endswith(".LZS") else data
        model = summons.load_model(summons.model_slot(t.file, blob), blob)
    tex = model.texture()
    if tex is None:
        ref._tim = {}
        return None
    tim = tex[0]
    rows = set()
    for w in model.weapons.values():
        for b in w.bones:
            if b.mesh:
                for p in b.mesh.polys:
                    if p.kind in ("tt", "tq"):
                        rows.add((p.clut >> 6) - tex[4])
    free = next((r for r in range(max(1, tim.clut_h)) if r not in rows), 0)
    ref._tim = {"width": tim.width, "height": tim.height, "bpp": tim.bpp, "rows": max(1, tim.clut_h),
                "free_row": free, "weapon_rows": sorted(rows)}
    return ref._tim


def hide_unused(ref: Reference, parts: list[Part]) -> list[Part]:
    """Battle and summon bones that had FF7 geometry and get none: a 2-unit
    tetrahedron at the joint (the importer would keep FF7's mesh there)."""
    if ref.target.kind == "field":
        return parts
    from .preview.rigs import tetra
    from .preview.skin import _signed_volume
    have = {p.bone for p in parts}
    vol = _signed_volume(ref.original) if ref.original is not None else {}
    out = list(parts)
    for b in sorted(ref.meshed - have):
        ts = tetra(np.zeros(3))
        if vol.get(b, -1.0) > 0:
            ts = [x[[0, 2, 1]] for x in ts]
        # FF7 units (y down) in the bone frame -> glTF world at the bone
        loc = [np.array(x) @ np.diag([1.0, -1.0, -1.0]) / SCALE for x in ts]
        wm = ref.bones[b]
        pos = np.array([(np.c_[x, np.ones(3)] @ wm.T)[:, :3] for x in loc])
        out.append(Part(b, pos, np.full((len(pos), 3, 3), 96.0), None, "ff7_color"))
    return out


def run(path: Path, as_: str, opts: Options, log=print) -> Report:
    t0 = time.time()
    path = Path(path).expanduser()
    rep = Report(str(path))
    tick = [time.time()]

    def lap(name):
        now = time.time()
        rep.timings[name] = now - tick[0]
        tick[0] = now
    try:
        target = resolve(as_, opts.file)
    except Refused as e:
        rep.refused.append(str(e))
        return rep
    rep.target = {"asset": target.asset_id, "kind": target.kind, "name": target.name, "file": target.file,
                  "title": target.title, "template": target.template}
    out = out_dir(target, opts.out)
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    rep.files["report"] = str(out / "report.txt")
    try:
        _run(path, target, opts, rep, out, lap, log)
    except Refused as e:
        rep.refused.append(str(e))
    rep.timings["total"] = time.time() - t0
    (out / "report.json").write_text(json.dumps(rep.__dict__, indent=1, default=str))
    (out / "report.txt").write_text(rep.text() + "\n")
    _html(rep, out)
    return rep


def _run(path: Path, target: Target, opts: Options, rep: Report, out: Path, lap, log) -> None:
    if not path.exists():
        raise Refused(f"{path}: no such file")
    if path.suffix.lower() not in FORMATS:
        raise Refused(f"{path.name}: intake reads {', '.join(FORMATS)} (export one of those)")
    work = out / "work"
    work.mkdir(exist_ok=True)
    # 1. read
    src = path
    if path.suffix.lower() in (".fbx", ".obj"):
        src = convert(path, work, log)
    try:
        scene = read_scene(src)
    except (ValueError, KeyError, OSError, IndexError) as e:
        raise Refused(f"{path.name}: not a readable glTF ({e}); re-export it, or as FBX/OBJ")
    if not len(scene.tris):
        raise Refused(f"{path.name}: no triangles (only meshes count; the ref_* layer is skipped)")
    if ((scene.doc.get("extras") or {}).get("fs7_kit") or {}).get("lit"):
        opts.lit = True               # made by fs7.modelkit: shading is already in its corner colours
    weapon_j = [j for j, n in enumerate(scene.skeleton.names) if re.fullmatch(r"weapon\d+", _base(n))]
    if weapon_j:
        w = np.isin(scene.tris.joint, weapon_j).any(1)
        if w.any():
            scene.tris = scene.tris.take(~w)
            scene.notes.append(f"{int(w.sum())} triangles under weaponNN nodes skipped: weapons keep FF7's "
                               f"models (intake replaces the body)")
    keep_bones = set(opts.keep_bones) | {int(b) for b in ((scene.doc.get("extras") or {}).get("fs7_keep_bones") or ())}
    if keep_bones and target.kind == "field" and scene.skeleton.names:
        keep_j = [j for j, n in enumerate(scene.skeleton.names)
                  if (jm := JOINT_RE.match(_base(n))) and jm.group(1) == "bone" and int(jm.group(2)) in keep_bones]
        if keep_j:
            kb_mask = np.isin(scene.tris.joint, keep_j).any(1)
            if kb_mask.any():
                scene.tris = scene.tris.take(~kb_mask)
                scene.notes.append(f"{int(kb_mask.sum())} triangles on kept bone(s) {sorted(keep_bones)} skipped: "
                                   f"those bones keep FF7's original parts")
    textured = sum(1 for m in scene.materials if m.image is not None)
    rep.step("read", True, triangles=len(scene.tris), materials=len(scene.materials), textures=textured,
             joints=len(scene.skeleton.names), converted=src != path, lines=scene.notes)
    lap("read")
    # 2. fit
    ref = load_reference(target, opts.rig, log)
    lap("reference")
    lengths, unit, pnotes = input_lengths(scene, ref, opts.proportions)
    if lengths:
        bad = length_problems(target, lengths)
        if bad:
            rep.step("proportions", False, lines=pnotes + bad)
            raise Refused("the file's bone lengths are out of bounds (" + "; ".join(bad[:3]) + "); fix them, or "
                          "pass --proportions keep for FF7's")
        reproportion(ref, lengths)
        ref.unit = unit
        rep.step("proportions", True, bones=len(lengths), lines=pnotes + [
            ", ".join(f"bone{b:02d} {ln}" for b, ln in sorted(lengths.items()))])
    fit = fit_model(scene, ref, opts.bones, opts.up, opts.yaw, opts.scale, opts.repose)
    why = judge_fit(fit, ref)
    roles = ff7_roles(ref)
    used = sorted({int(b) for b in fit.bone})
    rep.step("fit", not why, method=fit.method, reference=ref.source, transform=_tf_text(fit.transform),
             overlap=fit.quality, bones_used=len(used), bones_meshed=len(ref.meshed),
             lines=fit.notes + ([f"FF7 roles: " + ", ".join(f"{k} {v}" for k, v in sorted(roles.items()))]
                                if roles else []))
    lap("fit")
    if why:
        raise Refused("; ".join(why))
    # 3. budget, textures, decimation; 4. write -- shrinking until the importer takes it
    bud = budget(ref, opts.max_polys)
    if keep_bones and target.kind == "field":
        # Kept starter parts keep their original polygons verbatim; reserve their exact polygon count
        # out of the replacement geometry's target so we don't over-decimate the replaced bones.
        kept_polys = 0
        try:
            from .fieldmodel.scene import Library
            from .preview.sources import _DISCS
            lib = Library(_DISCS.get(None, 1))
            n = ref.target.name
            v = lib.map_views(n.split("-")[0])[int(n.split("-")[1])] if "-" in n else lib.party(n)
            kept_polys = sum(len(v.file.meshes[p.mesh].polys) for p in v.model.parts if p.bone in keep_bones)
        except Exception:  # noqa: BLE001
            kept_tris = int(np.isin(ref.tri_bone, sorted(keep_bones)).sum())
            kept_polys = int(kept_tris / FIELD_PAIRING)
        avail_polys = max(64, bud.get("polygons", bud["triangles"]) - kept_polys)
        bud["triangles"] = max(64, int(avail_polys * FIELD_PAIRING))
    glb = out / f"{target.name}.glb"
    prov = {"source": path.name, "sha1": hashlib.sha1(path.read_bytes()).hexdigest()[:16],
            "asset": target.asset_id, "method": fit.method, "date": time.strftime("%Y-%m-%d %H:%M")}
    shrink = 1.0
    attempts: list[str] = []
    for attempt in range(6):
        parts, atlas, binfo = build_parts(ref, fit.tris, fit, scene.materials, opts, work, bud, log, shrink)
        parts = hide_unused(ref, parts)
        write_gltf(ref, parts, glb, atlas, prov, keep_bones=keep_bones)
        probs, facts = _import_check(target, glb)
        probs = [str(x).replace(f"{glb}: ", "") for x in probs]
        over = _over_budget(target, facts, bud)
        if not probs and not over:
            break
        why = probs or [over]
        ratio = _shrink_for(probs, facts, over)
        if ratio is None or attempt == 5:
            rep.step("budget", False, **binfo, lines=why)
            raise Refused("the build's importer refuses the fitted model: " + "; ".join(why))
        shrink *= ratio
        attempts.append(f"{binfo['triangles_out']} triangles: {why[0][:120]}; decimating to {shrink:.0%} of the "
                        f"budget")
        log(f"  {attempts[-1]}")
    lines = attempts + [f"{k}: {v}" for k, v in binfo.items() if k in ("atlas", "textures")]
    if (facts.get("polygons") or 0) > bud.get("polygons", bud["triangles"]) * 1.05:
        rep.warnings.append(f"{facts['polygons']} polygons, over the {bud.get('polygons', bud['triangles'])} target: the decimator could "
                            f"not reduce some pieces (two-sided or non-manifold geometry?); simplify them at the "
                            f"source, or set --max-polys")
    faces = sorted({m.group(0) for n in facts.get("notes", []) for m in [re.search(r"FIELD\.TDB face \d+", n)] if m})
    if faces:
        rep.warnings.append(f"the eyes/mouth were repainted into {', '.join(faces)}: FIELD.TDB images are shared by "
                            f"every model with that face id (docs/STUDIO.md, named cast): check the others, or put "
                            f"the new face in this model's own geometry and colours")
    rep.step("budget", True, triangles_in=binfo["triangles_in"], triangles_out=binfo["triangles_out"],
             polygons=facts.get("polygons"), budget=bud.get("polygons", bud["triangles"]), shrink=round(shrink, 3),
             **{k: v for k, v in facts.items() if k in ("bytes", "packed", "packets")}, lines=lines)
    rep.files["fitted"] = str(glb)
    if atlas is not None:
        atlas.image.save(out / "atlas.png", transparency=0)
        rep.files["atlas"] = str(out / "atlas.png")
    lap("budget and write")
    # 5. checks: skin, animation template, art lint; preview
    checks = run_checks(target, glb, out, opts, rep, log)
    lap("checks and preview")
    if checks.get("errors"):
        raise Refused("checks failed: " + "; ".join(checks["errors"][:6]))
    # 6. install, try, submit
    if opts.install:
        installed = install(target, glb, rep)
        lint = art_lint(target, installed)
        rep.step("art lint", not lint["problems"], **{k: len(v) for k, v in lint.items()},
                 lines=lint["problems"] + lint["warnings"])
        rep.warnings += lint["warnings"]
        lap("install and lint")
    if opts.try_:
        try_ingame(target, glb, out, opts, rep, log)
        lap("try")
    if opts.submit:
        submit(target, path, glb, out, opts, rep, log)
        lap("submit")
    shutil.rmtree(work, ignore_errors=True)


def _over_budget(target: Target, facts: dict, bud: dict) -> str:
    from . import battlemodel as bm
    p = facts.get("polygons") or 0
    if target.kind == "battle" and p >= bm.HANGS:
        return f"{p} polygons; {bm.HANGS} hung the battle"
    if target.kind == "field" and p > bud.get("polygons", bud["triangles"]) * 1.02:
        return f"{p} polygons, budget {bud.get('polygons', bud['triangles'])}"
    return ""


def _shrink_for(probs: list[str], facts: dict, over: str) -> float | None:
    text = " ".join(probs + [over])
    m = re.search(r"is (\d+) bytes, its slot holds (\d+)", text)
    if m:
        return max(0.4, min(0.95, 0.97 * int(m.group(2)) / int(m.group(1))))
    if "slot holds" in text or "bytes" in text and "slot" in text:
        b = facts.get("bytes")
        if b and b[1] > b[0]:
            return max(0.4, min(0.95, 0.97 * b[0] / b[1]))
        return 0.8
    if "over the format's limits" in text or "polygons" in text or "vertices" in text:
        return 0.8
    return None


def run_checks(target: Target, glb: Path, out: Path, opts: Options, rep: Report, log) -> dict:
    """fs7 preview on the fitted file: turntable, clips, skin check, animation template check."""
    from types import SimpleNamespace
    from .preview.cli import run as preview
    pdir = out / "preview"
    name = target.summon.key if target.kind == "summon" else target.name
    args = SimpleNamespace(kind=target.kind, name=name, gltf=str(glb), no_mod=False, image=None, disc=1,
                           out=str(pdir), anims="own", weapon=0, file=target.file, views=8, yaw=30.0, scale=2,
                           mp4=False, no_clips=not opts.preview, check_only=False, rig=opts.rig)
    buf = io.StringIO()
    import contextlib
    with contextlib.redirect_stdout(buf):
        rc = preview(args)
    res = {"errors": []}
    for nm in ("skin", "animcheck"):
        p = pdir / f"{nm}.json"
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        issues = doc.get("issues", [])
        errs = [f"{i.get('what', nm)}: {i.get('text', '')}" for i in issues if i.get("level") == "error"]
        warns = [f"{i.get('what', nm)}: {i.get('text', '')}" for i in issues if i.get("level") == "warn"]
        label = "skin check" if nm == "skin" else "animation template check"
        rep.step(label, not errs, errors=len(errs), warnings=len(warns),
                 info=sum(i.get("level") == "info" for i in issues), lines=errs + warns[:8])
        rep.warnings += [f"{label}: {w}" for w in warns]
        res["errors"] += errs
    rep.step("preview", rc in (0, 1), folder=str(pdir))
    rep.files["preview"] = str(pdir / "index.html")
    return res


def install(target: Target, glb: Path, rep: Report) -> list[Path]:
    paths = install_paths(target)
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(glb, p)
    lines = [str(p.relative_to(config.ROOT)) for p in paths]
    if target.kind == "battle":
        for f in (p for p in paths[0].parent.iterdir() if p.suffix.lower() in (".gltf", ".glb", ".bin", ".png")
                  and p != paths[0]):
            f.unlink()                       # the folder holds exactly one model (battlemodel.mod_models)
            lines.append(f"removed {f.relative_to(config.ROOT)} (the folder holds one model)")
    if target.kind == "summon":
        toml = set_summon_gltf(target, paths[0])
        lines.append(f"{toml.relative_to(config.ROOT)} [model] gltf")
    rep.step("install", True, files=len(paths), lines=lines)
    rep.files["installed"] = ", ".join(str(p.relative_to(config.ROOT)) for p in paths)
    return paths


def art_lint(target: Target, installed: list[Path]) -> dict:
    """fs7 check's art lint and animation template check, the lines about this model."""
    from . import check
    problems, warnings = [], []
    check.check_art_lint(config.MOD, problems, warnings)
    check.check_anim_templates(config.MOD, warnings)
    if hasattr(check, "check_wip_lint"):
        check.check_wip_lint(config.MOD, problems, warnings)
    keys = [p.relative_to(config.MOD).as_posix() for p in installed] + [target.asset_id]
    if target.kind == "battle":
        keys.append(f"models/battle/{target.name}")

    def mine(s: str) -> bool:
        return any(k in s for k in keys)
    return {"problems": [p for p in problems if mine(p)], "warnings": [w for w in warnings if mine(w)]}


def try_ingame(target: Target, glb: Path, out: Path, opts: Options, rep: Report, log) -> None:
    """The emulator: field walk, battle 300 / the enemy's fight, or the summon cast."""
    from .preview import ingame
    t = time.time()
    try:
        if target.kind == "summon":
            r = ingame.try_summon(target.summon.key, glb, target.file, compare=opts.compare, log=log)
        else:
            r = ingame.try_model(target.kind, target.instances[0] if target.kind == "field" else target.name, glb,
                                 compare=opts.compare, log=log)
    except Exception as e:      # noqa: BLE001 - a failed try is reported, the model stays installed
        rep.step("try in the emulator", False, error=str(e)[:300])
        rep.warnings.append(f"in-game try failed: {e}")
        return
    folder = Path(r.get("folder") or "")
    info = {"frames": r.get("frames"), "differ": r.get("frames_that_differ"), "seconds": round(time.time() - t, 1)}
    if r.get("map"):
        info["map"] = r["map"]
    if r.get("battle"):
        info["battle"] = r["battle"]
    lines = [r["warning"]] if r.get("warning") else []
    rep.step("try in the emulator", not r.get("warning"), **info, lines=lines + [f"{folder}/sheet.png"])
    if r.get("warning"):
        rep.warnings.append(f"in-game try: {r['warning']}")
    rep.files["try"] = str(folder / "sheet.png")


WIP_MAX = 1600


WIP_BYTES = 1_900_000         # under the art lint's 2 MB per committed export


def _wip_png(src: Path, dest: Path) -> Path | None:
    if not src.exists():
        return None
    im = Image.open(src).convert("RGB")
    if max(im.size) > WIP_MAX:
        k = WIP_MAX / max(im.size)
        im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, optimize=True)
    # the art lint's 2 MB per export (emulator sheets are photographic): shrink until it fits
    while dest.stat().st_size > WIP_BYTES and min(im.size) > 64:
        im = im.resize((im.size[0] * 3 // 4, im.size[1] * 3 // 4), Image.LANCZOS)
        im.save(dest, optimize=True)
    return dest


def submit(target: Target, src: Path, glb: Path, out: Path, opts: Options, rep: Report, log) -> None:
    """WIP exports into mod/graphics/wip/<asset>/, the sources onto the NAS, and a
    ready-for-review on the board's WIP stage. Never blocks: failures are warnings."""
    from . import review
    wip = config.MOD / review.WIP_DIR / target.asset_id
    made = []
    for name, p in (("intake-turntable.png", out / "preview" / "turntable.png"),
                    ("intake-anims.png", out / "preview" / "anims.png"),
                    ("intake-ingame.png", Path(rep.files.get("try", "")) if rep.files.get("try") else None)):
        if p is not None:
            d = _wip_png(p, wip / name)
            if d is not None:
                made.append(d)
    lines = [str(p.relative_to(config.ROOT)) for p in made]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # sources beside the board's other NAS sources; a scratch review store (FS7_REVIEW) keeps its own
    art_root = review.store_root() / review.ART_DIR if os.environ.get("FS7_REVIEW") else config.WORK / review.ART_DIR
    art = art_root / target.asset_id / "intake" / stamp
    try:
        art.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, art / src.name)
        if src.suffix.lower() == ".gltf":
            for f in src.parent.iterdir():
                if f.suffix.lower() in (".bin", ".png", ".jpg", ".jpeg") and f.stat().st_size < 64 << 20:
                    shutil.copyfile(f, art / f.name)
        shutil.copyfile(glb, art / f"{target.name}-fitted.glb")
        (art / "report.txt").write_text(rep.text() + "\n")
        lines.append(f"sources: {art}")
    except OSError as e:
        rep.warnings.append(f"could not copy the sources to the NAS ({e}); they are in {out}")
    ok = True
    if target.asset is not None:
        try:
            store = review.Store()
            if not store.available():
                raise review.ReviewError(f"review store {store.root} not reachable")
            text = opts.note or f"fs7 model intake {src.name}: {rep.steps[1].get('method', '')}"
            ev = review.set_status(store, target.asset, "ready", opts.who, text, stage="wip")
            lines.append(f"board: {target.asset_id} WIP stage ready for review (event {getattr(ev, 'id', '')})")
        except Exception as e:      # noqa: BLE001 - review never gates the build
            ok = False
            rep.warnings.append(f"board submission failed ({e}); the model is installed anyway: "
                                f"`fs7 review ready {target.asset_id} --stage wip` later")
    else:
        ok = False
        lines.append(f"{target.asset_id} is not on the review board: nothing submitted")
    rep.step("submit (WIP stage, non-blocking)", ok, lines=lines)


def _html(rep: Report, out: Path) -> None:
    e = html.escape
    parts = ["<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>",
             f"<title>intake {e(rep.target.get('asset', ''))}</title>",
             "<style>body{background:#12141a;color:#e1e4eb;font:14px system-ui;margin:16px}"
             "img{max-width:100%;image-rendering:pixelated}pre{white-space:pre-wrap}a{color:#9cf}</style>",
             f"<h1>intake: {e(rep.target.get('asset', '?'))}</h1><pre>{e(rep.text())}</pre>"]
    for label, rel in (("turntable", "preview/turntable.png"), ("animations", "preview/anims.png"),
                       ("skin check", "preview/skin.png"), ("atlas", "atlas.png")):
        if (out / rel).exists():
            parts.append(f"<h2>{label}</h2><img src='{rel}'>")
    if rep.files.get("try") and Path(rep.files["try"]).exists():
        parts.append(f"<h2>in game</h2><img src='{e(Path(rep.files['try']).as_uri())}'>")
    (out / "index.html").write_text("\n".join(parts))


# -- the brief for the outside tool (`fs7 model brief ASSET`) --------------------------------------

def brief(spec: str, file: str | None = None) -> dict:
    """What a modeller (or Codex/Astra) needs for one asset: the starter to build on,
    the skeleton and what each bone is, the budget, the texture page, the
    animations it will play, the rig decision and the concept sheets."""
    from . import review, templates
    t = resolve(spec, file)
    ref = load_reference(t, log=lambda *a: None)
    roles = ff7_roles(ref)
    by_bone: dict[int, list[str]] = {}
    for r, b in roles.items():
        by_bone.setdefault(b, []).append(r)
    bud = budget(ref)
    tim = _tim_info(ref) if t.kind != "field" else None
    o = ref.original
    own = o.stats.get("own_anims", len(o.anims)) if o is not None else 0
    anims = []
    for i, a in enumerate((o.anims if o is not None else [])[:own or None]):
        role = templates.anim_role(t.kind if t.kind != "summon" else "summon", a.name, i, own, t.name)
        anims.append({"index": i, "name": a.name, "frames": a.frames, "role": role})
    concept = []
    if t.asset is not None and t.asset.concept:
        for a in review.inventory():
            if a.id == t.asset.concept:
                concept = list(a.sources)
    rig = chosen_rig(t, None)
    h = ref.height
    bones = []
    for b in sorted(ref.bones):
        bones.append({"bone": f"bone{b:02d}", "parent": f"bone{ref.parent[b]:02d}" if ref.parent.get(b, -1) >= 0
                      else None, "joint": [round(float(x), 3) for x in ref.joint(b)], "geometry": b in ref.meshed,
                      "roles": by_bone.get(b, [])})
    tex = {"kind": "vertex colours (field bodies are untextured in FF7)", "eyes_mouth": "FIELD.TDB, 32x32 4 bpp, "
           "16 colours: keep the starter's eye/mouth polygons and their materials to keep a face"} \
        if t.kind == "field" else ({"kind": "texture page", "size": f"{tim['width']}x{tim['height']}",
                                    "bpp": tim["bpp"], "colours": (1 << tim["bpp"]) - 1, "palette_rows": tim["rows"],
                                    "row_used": tim["free_row"]} if tim else
                                   {"kind": "vertex colours (this model has no texture page)"})
    def work(path: Path) -> str:
        try:
            return "$FS7_WORK/" + path.resolve().relative_to(config.WORK.resolve()).as_posix()
        except ValueError:
            return str(path)
    title = f"{t.asset.subject_title}, {t.title}" if t.asset is not None else t.title
    return {"asset": t.asset_id, "title": title, "kind": t.kind, "ff7": t.name, "file": t.file,
            "template": t.template, "starter": work(ref.starter), "template_folder": work(ref.starter.parent),
            "height_m": round(h, 3), "units": "glTF: metres, Y up, the character faces +Z; FF7 512 units = 1 m",
            "bones": bones, "humanoid": bool(roles), "budget": bud, "textures": tex,
            "animations": anims, "fps": 30 if t.kind == "field" else 15,
            "rig": {"spec": f"mod/rigs/{rig}.toml", "doc": "docs/RIGS.md"} if rig else None,
            "concept": concept, "instances": t.instances,
            "intake": f"uv run fs7 model intake <file> --as {t.asset_id}"
                      + (f" --file {t.file}" if t.kind == "summon" else "")}


def brief_text(d: dict) -> str:
    lines = [f"# {d['asset']}: {d['title']} ({d['kind']} model {d['ff7']}" + (f", {d['file']}" if d["file"] else "")
             + ")", "",
             f"Start from: {d['starter']}",
             f"  (template {d['template']}: turnaround.png, keyposes.png, uv-*.png in {d['template_folder']})",
             f"Size: {d['height_m']} m tall at FF7's rest pose; {d['units']}",
             f"Budget: {d['budget']['triangles']} triangles"
             + (f", at most {d['budget']['per_part']} per part and 255 vertices per part" if d["budget"].get("per_part")
                else "") + (f"; the creature must fit {d['budget']['slot_bytes']:,} bytes in its overlay"
                            if d["budget"].get("slot_bytes") else "")
             + f" (FF7's has {d['budget']['original']} polygons)"]
    mem = d["budget"].get("memory") or {}
    if mem:
        lines.append("Memory (the build refuses more; docs/MODELS.md): "
                     + ", ".join(x for x in (
                         f"body {mem['body_bytes']:,} bytes (skeleton, meshes, animations)" if "body_bytes" in mem
                         else "",
                         f"each weapon {mem['weapon_bytes']:,} bytes (about 200 triangles if they pair into quads)"
                         if "weapon_bytes" in mem else "",
                         f"enemy data {mem['enemy_bytes']:,} bytes (FF7's own size)" if "enemy_bytes" in mem else "",
                         f"whole file {mem['file_bytes']:,} bytes") if x))
    room = d["budget"].get("disc") or {}
    if room:
        lines.append(f"Disc: {room['file']} keeps FF7's place up to {room['bytes']:,} bytes compressed; past it (the "
                     "build and make check warn) the party models move beside FIELD/ (T488: no load-time cost "
                     "while the room there lasts; docs/MODELS.md \"Disc\")")
    tx = d["textures"]
    lines.append("Textures: " + (f"one {tx['size']} page, {tx['bpp']} bpp ({tx['colours']} colours + transparent), "
                                 "detailed parts (face, logos) packed into it by intake; the rest becomes vertex "
                                 "colours" if tx["kind"] == "texture page" else tx["kind"]
                                 + (f"; eyes/mouth: {tx['eyes_mouth']}" if "eyes_mouth" in tx else "")))
    if d["rig"]:
        lines.append(f"Body plan: re-mapped, follow {d['rig']['spec']} ({d['rig']['doc']})")
    if d["instances"] and len(d["instances"]) > 1:
        lines.append(f"Instances: {len(d['instances'])} map models get the same file ({', '.join(d['instances'][:6])}"
                     + (" ..." if len(d["instances"]) > 6 else "") + ")")
    lines += ["", f"Skeleton ({len(d['bones'])} bones; keep the names; geometry only on bones marked *):"]
    for b in d["bones"]:
        lines.append(f"  {'*' if b['geometry'] else ' '} {b['bone']:7} parent {b['parent'] or '-':7} joint "
                     f"{b['joint']}" + (f"  {', '.join(b['roles'])}" if b["roles"] else ""))
    lines += ["", f"Animations it will play (FF7's, {d['fps']} fps; the file's own are ignored):"]
    for a in d["animations"][:40]:
        lines.append(f"  {a['index']:3} {a['name']:12} {a['frames']:4} frames" + (f"  {a['role']}" if a["role"] else ""))
    if len(d["animations"]) > 40:
        lines.append(f"  ... {len(d['animations']) - 40} more")
    if d["concept"]:
        lines += ["", "Concept sheets: " + ", ".join(f"mod/{c}" for c in d["concept"])]
    lines += ["", f"Hand back: {d['intake']}"]
    return "\n".join(lines)


def cli_brief(args) -> int:
    if not args.names:
        print("fs7 model brief ASSET [--json] (docs/MODELS.md)")
        return 2
    try:
        d = brief(args.names[0], args.file)
    except Refused as e:
        print(f"fs7 model brief: {e}")
        return 1
    print(json.dumps(d, indent=1) if getattr(args, "json", False) else brief_text(d))
    return 0


def cli(args) -> int:
    if not args.names:
        print("fs7 model intake FILE --as ASSET (docs/MODELS.md)")
        return 2
    if not args.as_:
        print("fs7 model intake: --as ASSET is required (jerry/battle/CLOUD, summon/choco-mog, battle-CLOUD ...)")
        return 2
    opts = Options(file=args.file, rig=args.rig, bones=Path(args.bones) if args.bones else None, up=args.up,
                   yaw=args.yaw, scale=args.scale, max_polys=args.max_polys, textures=args.textures,
                   repose=args.repose, proportions=getattr(args, "proportions", "auto"),
                   install=not args.no_install, try_=not args.no_try,
                   submit=not args.no_submit and not args.no_install, preview=not args.no_clips,
                   who=args.who, note=args.note or "", out=Path(args.out) if args.out else None,
                   compare=not args.no_compare)
    rep = run(Path(args.names[0]), args.as_, opts)
    print(rep.text())
    return 1 if rep.refused else 0

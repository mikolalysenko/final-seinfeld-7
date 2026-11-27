"""The model kit: a re-cast character built the way FF7's own were, from FF7's model.

FF7's look lives in its models' forms (chunky tapered limbs, big hands and boots, a big
head) and their shading (smooth Gouraud gradients painted into the corner colours). Built
from scratch out of rings and boxes, our models came out faceted stick figures (T163). The
kit starts from the slot's own FF7 model instead:

* **the body** keeps FF7's geometry and each corner's light and dark (its baked shading and
  painted folds); `paint` gives a region a new colour, `remove` drops FF7's signature parts
  (Cloud's pauldron), `slim` and `scale` reshape a limb around its bone;
* **the head, hair and props** are sculpted (`sculpt`: smooth blobs, surface, decimated in
  Blender) and shaded like FF7's, then added on their bones.

    from fs7 import modelkit
    k = modelkit.Kit("jerry/battle/CLOUD")
    k.paint(k.bones(15, 16, 20, 21), (150, 174, 208))       # Cloud's trousers -> jeans
    k.remove(k.bones(6) & (k.grey() | k.dark(28)))           # the pauldron
    k.remove(k.bones(3)); k.sculpt(3, head_groups)           # a new head on bone 3
    k.write(out)                                             # then: fs7 model intake out --as jerry/battle/CLOUD

The file it writes is a normal intake file (the starter's skeleton, every part rigid on one
bone) marked `extras.fs7_kit.lit`, so intake keeps its colours instead of lighting them again.
Recipes live in `mod/graphics/source/kit/` (docs/MODELS.md, "The model kit").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import re
import tempfile

import numpy as np

from .. import intake, templates
from . import sculpt as S

LIGHT = np.array([0.35, 0.8, 0.5])          # FF7's battle key light: above, in front (glTF space)


@dataclass
class Group:
    """One colour of a sculpted part: its elements (or explicit (T, 3, 3) triangles, e.g.
    `sculpt.rim`), colour (sRGB), triangle target."""
    name: str
    elements: list
    colour: tuple
    target: int
    step: float | None = None


def shade(pos: np.ndarray, rgb: np.ndarray, group: np.ndarray | None = None, ambient: float = 0.58) -> np.ndarray:
    """Corner colours with FF7's battle shading baked in: smooth normals, a key light."""
    n = intake.smooth_normals(pos, group)
    L = LIGHT / np.linalg.norm(LIGHT)
    k = ambient + (1 - ambient) * np.clip(n @ L, 0, 1)
    rgb = np.asarray(rgb, float)
    if rgb.ndim == 2:
        rgb = rgb[:, None, :]
    return np.clip(rgb * k[..., None], 0, 255)


def _field_bank_uv(scene: intake.Scene, starter: Path, target: intake.Target) -> np.ndarray:
    """Restore native face banks before discarding the export's corner IDs.

    Field exports show one 32px image per material and wrap UV0 into it. UV1
    identifies the original PS1 corner, whose UV selects left/right eye or
    mouth. New Part geometry has no UV1: carry that bank in UV0 instead.
    """
    from ..fieldmodel.gltf import Gltf
    g = Gltf(starter)
    view = intake.target_model(target)
    meshes = {pi: mesh for pi, _, mesh in view.parts()}
    uv = scene.tris.uv.copy()
    for ni in np.unique(scene.tris.node):
        node = g.doc["nodes"][ni]
        offsets = []
        for pr in g.doc["meshes"][node["mesh"]]["primitives"]:
            if pr.get("mode", 4) != 4:
                continue
            attrs = pr["attributes"]
            n = len(g.accessor(attrs["POSITION"]))
            idx = g.accessor(pr["indices"])[:, 0].astype(int) if "indices" in pr else np.arange(n)
            idx = idx[:len(idx) // 3 * 3].reshape(-1, 3)
            if "skin" not in node and np.linalg.det(scene.node_world[ni][:3, :3]) < 0:
                idx = idx[:, [0, 2, 1]]
            shift = np.zeros((n, 2))
            mat = g.doc["materials"][pr["material"]] if "material" in pr else {}
            tm = view.texmaps.get(mat.get("extras", {}).get("fs7_flag"))
            if tm is not None and tm.wrap and tm.image is not None:
                if "TEXCOORD_1" not in attrs:
                    raise ValueError("Native field starter lacks face corner IDs for UV banks")
                for i, (part, pc) in enumerate(g.accessor(attrs["TEXCOORD_1"]).astype(int)):
                    mesh = meshes[part]
                    poly = mesh.polys[pc // 4]
                    original = np.array(mesh.texcoords[poly.uv[pc % 4]])
                    shift[i] = (original // tm.wrap * tm.wrap) / np.array(tm.image.size)
            offsets.append(shift[idx])
        sel = scene.tris.node == ni
        uv[sel] += np.concatenate(offsets)
    return uv


class Kit:
    def __init__(self, asset: str, roles: dict | None = None, log=print, file: str | None = None):
        self.log = log
        self.target = intake.resolve(asset, file)                       # file: a summon's creature (KNIGHT5.LZS)
        self.kind = self.target.kind
        self.ref = intake.load_reference(self.target)
        sc = intake.read_scene(self.ref.starter, refs="only")
        col, _ = intake.corner_colours(sc.tris, sc.materials)
        names = [sc.doc["nodes"][n].get("name", "") for n in sc.tris.node]
        body = np.array([not n.startswith("ref_weapon") for n in names])
        self.pos = sc.tris.pos[body].copy()
        self.orig = col[body].copy()
        self.col = col[body].copy()
        # These triangles already have native joints. A nearest-surface lookup
        # can attach face decals to a neighbouring part (or to a chosen proxy).
        joint_bones = np.array([int(m.group(1)) if (m := re.fullmatch(r"bone(\d+)", n)) else -1
                               for n in sc.skeleton.names])
        joints = sc.tris.joint[body]
        if np.any(joints < 0) or np.any(joints != joints[:, :1]):
            raise ValueError("Native kit surfaces must be rigidly attached to one joint")
        self.bone = joint_bones[joints[:, 0]]
        if np.any(self.bone < 0):
            raise ValueError("Native kit surface has no numbered bone")
        self.uv = (_field_bank_uv(sc, self.ref.starter, self.target) if self.kind == "field"
                   else sc.tris.uv)[body].copy()
        self.texture_col = intake.linear_to_srgb(sc.tris.col[body]) * 255.0
        self.native_material = np.array([
            sc.materials[i].name if i >= 0 and
            (sc.materials[i].image is not None or sc.materials[i].name in ("eye", "mouth")) else ""
            for i in sc.tris.mat[body]], dtype=object)
        self.keep = np.ones(len(self.pos), bool)
        self.added: list[tuple[int, np.ndarray, np.ndarray]] = []      # (bone, tris, corner colours)
        self.added_textured: list[intake.Part] = []
        self.roles = {**intake.ff7_roles(self.ref), **(roles or {})}     # a manual map where FF7's is unusual

    # -- selecting FF7's triangles --------------------------------------------------------------
    def bones(self, *bs: int) -> np.ndarray:
        return np.isin(self.bone, [self.roles[b] if isinstance(b, str) else b for b in bs])

    @property
    def lum(self) -> np.ndarray:
        return self.orig.mean((1, 2))

    def dark(self, below: float = 24) -> np.ndarray:
        return self.lum < below

    def grey(self, tol: float = 0.05, above: float = 25) -> np.ndarray:
        m = self.orig.mean(1)
        ch = m / np.maximum(m.sum(1, keepdims=True), 1)
        return (np.abs(ch[:, 0] - ch[:, 2]) < tol) & (np.abs(ch[:, 1] - ch[:, 2]) < tol) & (self.lum > above)

    def hue(self, r: tuple, g: tuple, b: tuple) -> np.ndarray:
        """Triangles whose colour share (r, g, b each as (min, max) of the sum) is in range."""
        m = self.orig.mean(1)
        ch = m / np.maximum(m.sum(1, keepdims=True), 1)
        return ((ch[:, 0] >= r[0]) & (ch[:, 0] <= r[1]) & (ch[:, 1] >= g[0]) & (ch[:, 1] <= g[1])
                & (ch[:, 2] >= b[0]) & (ch[:, 2] <= b[1]))

    def frame(self, b) -> tuple[np.ndarray, np.ndarray]:
        """A bone's joint and the model's axes (x its left-to-right, y up, z its front)."""
        b = self.roles[b] if isinstance(b, str) else b
        return self.ref.joint(b), np.eye(3)

    def local(self, b) -> np.ndarray:
        """Each triangle's centre relative to bone `b`'s joint (x side, y up, z front)."""
        o, ax = self.frame(b)
        return (self.pos.mean(1) - o) @ ax

    # -- changing them ----------------------------------------------------------------------------
    def paint(self, sel: np.ndarray, colour, floor: float = 0.3, top: float | None = None) -> None:
        """New colour, FF7's light and dark kept: the region's brightest corners (95th
        percentile) get `colour`, darker ones scale down with it (not below `floor`)."""
        sel = sel & (self.native_material == "")
        if not sel.any():
            return
        lum = self.orig[sel].mean(-1, keepdims=True)
        t = top if top is not None else max(float(np.percentile(lum, 95)), 1.0)
        self.col[sel] = np.clip(np.asarray(colour, float) * np.clip(lum / t, floor, 1.15), 0, 255)

    def remove(self, sel: np.ndarray) -> None:
        self.keep &= ~sel

    def slim(self, b, child, k: float, sel: np.ndarray | None = None) -> None:
        """Scale the triangles of bone `b` towards its axis (joint -> child joint) by `k`."""
        b = self.roles[b] if isinstance(b, str) else b
        child = self.roles[child] if isinstance(child, str) else child
        a = self.ref.joint(b)
        d = self.ref.joint(child) - a
        d /= np.linalg.norm(d)
        s = (self.bone == b) if sel is None else (sel & (self.bone == b))
        v = self.pos[s] - a
        along = (v @ d)[..., None] * d
        self.pos[s] = a + along + (v - along) * k

    def squash(self, sel: np.ndarray, height: float, k: float, axis: int = 1) -> None:
        """Pull every corner of `sel` beyond `height` (along `axis`) back towards it by `k`:
        flattens spikes and fur (Barrett's collar) without moving the rest."""
        p = self.pos[sel]
        over = p[..., axis] > height
        p[..., axis] = np.where(over, height + (p[..., axis] - height) * k, p[..., axis])
        self.pos[sel] = p

    def scale(self, sel: np.ndarray, k, about=None) -> None:
        about = self.pos[sel].reshape(-1, 3).mean(0) if about is None else np.asarray(about, float)
        self.pos[sel] = about + (self.pos[sel] - about) * np.asarray(k, float)

    def reduce(self, ratio: float, work: Path | None = None) -> int:
        """Decimate FF7's kept body triangles, bone by bone, to `ratio` of their count (Blender,
        corner colours carried along): for slots whose memory the full FF7 body plus a sculpted
        head would overflow (HICLOUD). Returns the new count."""
        import tempfile
        tmp = Path(work) if work else Path(tempfile.mkdtemp(prefix="fs7-kit-"))
        jobs = []
        for b in sorted(set(self.bone[self.keep].tolist())):
            sel = np.flatnonzero(self.keep & (self.bone == b) & (self.native_material == ""))
            if len(sel) < 12:
                continue
            verts, faces = intake._weld(self.pos[sel])
            jobs.append({"id": int(b), "verts": verts.tolist(), "faces": faces.tolist(),
                         "col": (self.col[sel] / 255.0).tolist(), "uv": None, "target": max(8, int(len(sel) * ratio))})
        try:
            done = intake.decimate(jobs, tmp, lambda *a: None)
        finally:
            if not work:                 # read back above; never leave the job files in $TMPDIR
                import shutil
                shutil.rmtree(tmp, ignore_errors=True)
        for b, d in done.items():
            self.keep &= ~((self.bone == b) & (self.native_material == ""))
            tris = np.array(d["tris"], float).reshape(-1, 3, 3)
            self.added.append((int(b), tris, np.array(d["col"], float).reshape(-1, 3, 3) * 255.0))
        return int(self.keep.sum() + sum(len(t) for _, t, _ in self.added) +
                   sum(len(p.pos) for p in self.added_textured))

    # -- adding sculpted parts ----------------------------------------------------------------
    def sculpt(self, b, groups: list[Group], scale: float = 1.0, offset=(0, 0, 0)) -> dict[str, int]:
        """Sculpt `groups` in bone `b`'s frame (metres, x right, y up, z front, from its joint) and
        add them to it: battle parts shaded like FF7's, field parts lit by the game (smooth normals)."""
        b = self.roles[b] if isinstance(b, str) else b
        o, ax = self.frame(b)
        tris, cols, gid, counts = [], [], [], {}
        for i, g in enumerate(groups):
            t = np.asarray(g.elements, float) if isinstance(g.elements, np.ndarray) else \
                S.mesh(g.elements, g.target, g.step, log=lambda *a: None)   # explicit triangles as they are
            counts[g.name] = len(t)
            tris.append(o + (t * scale + np.asarray(offset, float)) @ ax.T)
            cols.append(np.tile(np.asarray(g.colour, float), (len(t), 1)))
            gid.append(np.full(len(t), i))
        P = np.concatenate(tris)
        C = np.concatenate(cols)
        G = np.concatenate(gid)
        corner = shade(P, C, G) if self.kind != "field" else np.repeat(C[:, None, :], 3, 1)
        self.added.append((b, P, corner))
        return counts

    def add(self, b, tris: np.ndarray, colours: np.ndarray) -> None:
        b = self.roles[b] if isinstance(b, str) else b
        self.added.append((b, np.asarray(tris, float), np.asarray(colours, float)))

    def add_textured(self, b, tris: np.ndarray, uv: np.ndarray, material: str, colour=(255, 255, 255)) -> None:
        """Add explicitly placed native eye/mouth/atlas surfaces to a rebuilt head.

        Coordinates are in glTF world space, UVs normalized. Field UVs include
        native banks: right eye U + 1; mouth V + 5 (32px tiles). Retained k.uv
        already contains those offsets. This does not guess
        facial landmarks or move retained eyes onto an independently sculpted head.
        """
        b = self.roles[b] if isinstance(b, str) else b
        pos, uv = np.asarray(tris, float), np.asarray(uv, float)
        if pos.ndim != 3 or pos.shape[1:] != (3, 3) or uv.shape != (*pos.shape[:2], 2):
            raise ValueError("Textured surfaces require triangles and one UV per corner")
        doc, _ = templates._read_glb(self.ref.starter)
        if material not in {m.get("name") for m in doc.get("materials", [])}:
            raise ValueError(f"Native material {material!r} is absent from this starter")
        col = np.broadcast_to(np.asarray(colour, float), pos.shape).copy()
        self.added_textured.append(intake.Part(b, pos, col, uv, material))

    # -- output --------------------------------------------------------------------------------------
    def triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P = [self.pos[self.keep]] + [t for _, t, _ in self.added]
        colours = np.where((self.native_material != "")[:, None, None], self.texture_col, self.col)
        C = [colours[self.keep]] + [c for _, _, c in self.added]
        B = [self.bone[self.keep]] + [np.full(len(t), b) for b, t, _ in self.added]
        P += [p.pos for p in self.added_textured]
        C += [p.col for p in self.added_textured]
        B += [np.full(len(p.pos), p.bone) for p in self.added_textured]
        return np.concatenate(P), np.concatenate(C), np.concatenate(B)

    def write(self, out: Path, provenance: dict | None = None, weapons_from: Path | None = None) -> dict:
        """The kit file. `weapons_from`: a battle glTF with the same skeleton (the installed
        model) whose weapon meshes and `extras.fs7` to keep, instead of the starter's FF7
        weapons (intake rebuilds weapons from the starter, so authored props come from here)."""
        P, C, B = self.triangles()
        material = "vertex colour" if self.kind == "field" else "ff7_color"
        names = np.concatenate([self.native_material[self.keep]] +
                               [np.full(len(t), "", object) for _, t, _ in self.added] +
                               [np.full(len(p.pos), p.material, object) for p in self.added_textured])
        uv = np.concatenate([self.uv[self.keep]] +
                            [np.zeros((len(t), 3, 2)) for _, t, _ in self.added] +
                            [p.uv for p in self.added_textured])
        parts = []
        for b, name in sorted(set(zip(B.tolist(), names.tolist()))):
            sel = (B == b) & (names == name)
            parts.append(intake.Part(int(b), P[sel], C[sel], uv[sel] if name else None, name or material))
        starter = self.ref.starter
        with tempfile.TemporaryDirectory(prefix="fs7-kit-materials-") as tmp:
            if weapons_from is not None:
                self.ref.starter = _native_materials(Path(weapons_from), starter,
                                                     {n for n in names if n}, Path(tmp) / "starter.glb")
            try:
                info = intake.write_gltf(self.ref, parts, Path(out), None,
                                         {"author": "fs7 modelkit", "source": "FF7's body recoloured + sculpted parts",
                                          **(provenance or {})})
            finally:
                self.ref.starter = starter
        doc, blob = templates._read_glb(Path(out))
        doc.setdefault("extras", {})["fs7_kit"] = {"lit": self.kind != "field"}
        templates._write_glb(Path(out), doc, blob)
        info["triangles"] = int(len(P))
        return info


def _native_materials(donor: Path, starter: Path, wanted: set[str], out: Path) -> Path:
    """A weapon donor may have lost its body textures; restore only missing bindings."""
    from ..fieldmodel.gltf import Gltf, Writer
    g, source = Gltf(donor), Gltf(starter)
    doc = copy.deepcopy(g.doc)
    existing = {m.get("name") for m in doc.get("materials", [])}
    missing = wanted - existing
    if not missing:
        return donor
    w = Writer()
    intake._compact(doc, g.buffer(0), w)
    for mat in source.doc.get("materials", []):
        if mat.get("name") not in missing:
            continue
        m = copy.deepcopy(mat)
        binding = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if binding is not None:
            tex = source.doc["textures"][binding["index"]]
            im = source.doc["images"][tex["source"]]
            images = doc.setdefault("images", [])
            textures = doc.setdefault("textures", [])
            samplers = doc.setdefault("samplers", [])
            sampler = source.doc.get("samplers", [])[tex["sampler"]] if "sampler" in tex else {}
            samplers.append(copy.deepcopy(sampler))
            images.append({"mimeType": im.get("mimeType", "image/png"),
                           "bufferView": w.view(source.image_bytes(tex["source"]))})
            textures.append({"source": len(images)-1, "sampler": len(samplers)-1})
            binding["index"] = len(textures)-1
        doc.setdefault("materials", []).append(m)
        missing.remove(m["name"])
    if missing:
        raise ValueError(f"Starter lacks native materials: {sorted(missing)}")
    for k, v in doc.items():
        if k not in ("buffers", "bufferViews", "accessors"):
            w.doc[k] = v
    w.save(out)
    return out

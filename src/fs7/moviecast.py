"""Movie-grade cast models for the Blender movies (T191, FMV plan B).

The game's cast models are PS1 field models: a few hundred flat polygons in separate rigid
parts. Seen in a movie close-up they read as blocks, and subdividing them only rounds each
part into a balloon. A movie model is one continuous, smooth, high-resolution surface per
colour region, sculpted (fs7.modelkit.sculpt: smooth-unioned primitives, surface nets, no
decimation) around FF7's own field skeleton in its rest pose, and weighted smoothly to its
bones. The glb keeps FF7's skeleton and animations (from the template model, normally the
map's own copy), so the movie can play FF7's motion on it.

    from fs7 import moviecast as mc
    model = mc.Model("field:ANCNT2-02")              # the skeleton (and animations) to build on
    model.part("skin", elements, (242, 192, 156), bones=["bone04"])
    model.write(Path("susan.glb"))
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .modelkit import sculpt as S


def _qmat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _read_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    m = struct.unpack_from("<I", raw, 20 + n)[0]
    return doc, raw[28 + n:28 + n + m]


def srgb_to_linear(c) -> np.ndarray:
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


@dataclass
class Part:
    name: str
    verts: np.ndarray            # (V, 3) model space, rest pose
    faces: np.ndarray            # (F, 3)
    colour: tuple
    bones: list[int]             # skin slots the part may follow


@dataclass
class Model:
    """A movie model on a template glb's skeleton (its rest pose and animations)."""
    template: Path
    doc: dict = field(init=False)
    bin: bytes = field(init=False)
    joints: list[int] = field(init=False)          # node index per skin slot
    world: np.ndarray = field(init=False)          # (J, 4, 4) rest transforms per skin slot
    names: list[str] = field(init=False)
    parts: list[Part] = field(default_factory=list)

    def __post_init__(self):
        self.template = Path(self.template)
        self.doc, self.bin = _read_glb(self.template)
        self._rest()

    def lengths(self, factors: dict) -> None:
        """Lengthen (or shorten) bones: each named node's offset from its parent, in the rest
        pose and in every animation that keys it, times its factor. FF7's field skeletons have
        big-headed proportions; a movie body needs longer limbs and spine. The root's factor
        scales its keyed position (hip height, and the stride with it)."""
        nodes = self.doc["nodes"]
        idx = {n.get("name"): i for i, n in enumerate(nodes)}
        blob = bytearray(self.bin)
        for name, f in factors.items():
            i = idx[name]
            if "translation" in nodes[i]:
                nodes[i]["translation"] = [float(x) * f for x in nodes[i]["translation"]]
            for a in self.doc.get("animations", []):
                for ch in a["channels"]:
                    if ch["target"]["node"] != i or ch["target"]["path"] != "translation":
                        continue
                    acc = self.doc["accessors"][a["samplers"][ch["sampler"]]["output"]]
                    view = self.doc["bufferViews"][acc["bufferView"]]
                    off = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                    n = acc["count"] * 3
                    vals = np.frombuffer(bytes(blob[off:off + 4 * n]), np.float32) * f
                    blob[off:off + 4 * n] = vals.astype(np.float32).tobytes()
                    if "min" in acc:
                        acc["min"] = [x * f for x in acc["min"]]
                        acc["max"] = [x * f for x in acc["max"]]
        self.bin = bytes(blob)
        self._rest()
        # the inverse bind matrices follow the new rest pose
        ibm = np.linalg.inv(self.world).transpose(0, 2, 1).astype(np.float32)
        acc = self.doc["accessors"][self.doc["skins"][0]["inverseBindMatrices"]]
        view = self.doc["bufferViews"][acc["bufferView"]]
        off = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        blob = bytearray(self.bin)
        blob[off:off + ibm.nbytes] = ibm.tobytes()
        self.bin = bytes(blob)

    def _rest(self):
        nodes = self.doc["nodes"]
        world = {}

        def walk(i, parent):
            n = nodes[i]
            m = np.eye(4)
            if "rotation" in n:
                m[:3, :3] = _qmat(n["rotation"])
            if "translation" in n:
                m[:3, 3] = n["translation"]
            if "scale" in n:
                m[:3, :3] = m[:3, :3] @ np.diag(n["scale"])
            world[i] = parent @ m
            for c in n.get("children", []):
                walk(c, world[i])
        for r in self.doc["scenes"][0]["nodes"]:
            walk(r, np.eye(4))
        self.joints = list(self.doc["skins"][0]["joints"])
        self.world = np.array([world[j] for j in self.joints])
        self.names = [nodes[j].get("name", f"joint{k}") for k, j in enumerate(self.joints)]

    # -- the skeleton ------------------------------------------------------------------------
    def slot(self, bone: str | int) -> int:
        return bone if isinstance(bone, int) else self.names.index(bone)

    def joint(self, bone: str | int) -> np.ndarray:
        """A joint's rest position (model space)."""
        return self.world[self.slot(bone)][:3, 3].copy()

    def segments(self) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """(slot, start, end) per bone: from the joint to its child joint (the first, or the
        mean of several), or 0.12 along its own axis for a leaf."""
        nodes = self.doc["nodes"]
        by_node = {j: k for k, j in enumerate(self.joints)}
        out = []
        for k, j in enumerate(self.joints):
            kids = [by_node[c] for c in nodes[j].get("children", []) if c in by_node]
            a = self.world[k][:3, 3]
            ends = [self.world[c][:3, 3] for c in kids if np.linalg.norm(self.world[c][:3, 3] - a) > 1e-4]
            if ends:
                b = np.mean(ends, 0)
            else:
                b = a + self.world[k][:3, 2] * 0.12
            out.append((k, a, b))
        return out

    # -- building --------------------------------------------------------------------------
    def part(self, name: str, elements: list, colour, bones: list, step: float = 0.006) -> int:
        """Sculpt `elements` (model space, rest pose) into one smooth surface of `colour`
        that follows `bones` (names or slots). Returns its triangle count."""
        verts, faces = S.surface(elements, step)
        if not len(faces):
            return 0
        tri = verts[faces]
        vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
        if vol < 0:
            faces = faces[:, [0, 2, 1]]
        used = np.unique(faces)
        remap = np.full(len(verts), -1)
        remap[used] = np.arange(len(used))
        self.parts.append(Part(name, verts[used], remap[faces], tuple(colour), [self.slot(b) for b in bones]))
        return len(faces)

    def weights(self, verts: np.ndarray, bones: list[int], falloff: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
        """Up to four bones per vertex, weighted by inverse distance to each allowed bone's
        segment (power `falloff`)."""
        segs = [s for s in self.segments() if s[0] in bones]
        d = np.empty((len(verts), len(segs)))
        for i, (_, a, b) in enumerate(segs):
            ab = b - a
            t = np.clip(((verts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
            d[:, i] = np.linalg.norm(verts - (a + t[:, None] * ab), axis=1)
        w = 1.0 / np.maximum(d, 1e-3) ** falloff
        order = np.argsort(-w, 1)[:, :4]
        top = np.take_along_axis(w, order, 1)
        if top.shape[1] < 4:
            pad = 4 - top.shape[1]
            top = np.pad(top, ((0, 0), (0, pad)))
            order = np.pad(order, ((0, 0), (0, pad)))
        top /= top.sum(1, keepdims=True)
        slots = np.array([s[0] for s in segs])[order]
        return slots.astype(np.uint16), top.astype(np.float32)

    # -- writing ---------------------------------------------------------------------------
    def write(self, out: Path, provenance: dict | None = None) -> dict:
        """The glb: the template's skeleton, skin and animations; its meshes replaced by the
        movie model (one primitive per part: positions, smooth normals, vertex colour,
        joints, weights)."""
        doc = json.loads(json.dumps(self.doc))
        blob = bytearray(self.bin)
        while len(blob) % 4:
            blob.append(0)

        def add(arr: np.ndarray, target: int | None, comp: int, typ: str, minmax: bool = False) -> int:
            raw = arr.tobytes()
            view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)}
            if target:
                view["target"] = target
            blob.extend(raw)
            while len(blob) % 4:
                blob.append(0)
            doc["bufferViews"].append(view)
            acc = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": comp,
                   "count": len(arr), "type": typ}
            if minmax:
                acc["min"] = arr.min(0).tolist()
                acc["max"] = arr.max(0).tolist()
            doc["accessors"].append(acc)
            return len(doc["accessors"]) - 1

        prims, mats, total = [], [], 0
        doc["materials"] = []
        for p in self.parts:
            v = p.verts.astype(np.float32)
            n = np.zeros_like(v)
            tri = v[p.faces]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            for i in range(3):
                np.add.at(n, p.faces[:, i], fn)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            js, ws = self.weights(p.verts, p.bones)
            doc["materials"].append({"name": p.name, "pbrMetallicRoughness": {
                "baseColorFactor": np.append(srgb_to_linear(p.colour), 1.0).tolist(),
                "metallicFactor": 0.0, "roughnessFactor": 0.6}})
            prims.append({"attributes": {"POSITION": add(v, 34962, 5126, "VEC3", True),
                                         "NORMAL": add(n.astype(np.float32), 34962, 5126, "VEC3"),
                                         "JOINTS_0": add(js, 34962, 5123, "VEC4"),
                                         "WEIGHTS_0": add(ws, 34962, 5126, "VEC4")},
                          "indices": add(p.faces.astype(np.uint32).reshape(-1), 34963, 5125, "SCALAR"),
                          "material": len(doc["materials"]) - 1})
            total += len(p.faces)
        # one mesh, on one node, skinned; the template's mesh nodes go
        mesh_nodes = [i for i, n in enumerate(doc["nodes"]) if "mesh" in n]
        for i in mesh_nodes:
            doc["nodes"][i].pop("mesh")
            doc["nodes"][i].pop("skin", None)
        doc["meshes"] = [{"name": "movie", "primitives": prims}]
        doc["nodes"].append({"name": "movie", "mesh": 0, "skin": 0})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
        doc.pop("textures", None)
        doc.pop("images", None)
        doc.pop("samplers", None)
        doc["buffers"] = [{"byteLength": len(blob)}]
        doc["asset"]["generator"] = "fs7 moviecast"
        doc.setdefault("extras", {})["fs7_moviecast"] = dict(provenance or {}, template=str(self.template.name),
                                                              triangles=total)
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * ((-len(js)) % 4)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + 8 + len(blob)) +
                        struct.pack("<I", len(js)) + b"JSON" + js +
                        struct.pack("<I", len(blob)) + b"BIN\0" + bytes(blob))
        return {"triangles": total, "parts": {p.name: len(p.faces) for p in self.parts}, "path": str(out)}

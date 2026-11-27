"""glTF 2.0 export of PS1 field models (and the reader the importer uses).

What a file holds (one model per file):

* a root node named after the model, with `extras.fs7` = source file, model
  index, character, face (what `fs7 model import` and the build check);
* one joint node per bone (`bone00` …), posed in the model's rest pose
  (frame 0 of its first animation), and a skin over them;
* one mesh per part (`part00` …), skinned with weight 1 to its bone. Every
  polygon corner is its own vertex, carrying
    - COLOR_0: the corner's RGB (stored linear, so Blender shows the game's sRGB)
    - NORMAL: from the field engine's normal table (the corner's 4th byte)
    - TEXCOORD_0: texture coordinates (textured polygons)
    - TEXCOORD_1 "ff7 ids": (part, polygon * 4 + corner)
    - TEXCOORD_2 "ff7 vertex": (vertex index, normal index + 256 * polygon kind)
  Quads are two triangles with the same polygon id. UV maps survive a
  Blender round trip, which is how the importer recovers quads, vertex
  order and normal indices; without them it rebuilds what it can.
* one animation per FF7 animation, 30 frames per second;
* materials: "vertex colour", and one per texture setting with a PNG
  (eyes and mouths from FIELD.TDB, other textures from the BSX's VRAM).
"""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

import numpy as np

from . import rig
from .psx import KINDS
from .scene import View

GLB_MAGIC = 0x46546C67
FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
NEAREST = 9728
COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPES = {FLOAT: np.float32, UBYTE: np.uint8, USHORT: np.uint16, UINT: np.uint32, 5120: np.int8, 5122: np.int16}
FORMAT_VERSION = 1


class Writer:
    def __init__(self):
        self.doc: dict = {"asset": {"version": "2.0", "generator": "fs7 fieldmodel"},
                          "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
                          "accessors": [], "bufferViews": [], "buffers": []}
        self.bin = bytearray()
        self.pngs: list[bytes] = []

    def view(self, data: bytes, target: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        bv = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            bv["target"] = target
        self.bin += data
        self.doc["bufferViews"].append(bv)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, arr: np.ndarray, kind: str, ctype: int = FLOAT, target: int | None = ARRAY_BUFFER,
                 minmax: bool = False, normalized: bool = False) -> int:
        arr = np.ascontiguousarray(arr, dtype=DTYPES[ctype])
        acc = {"bufferView": self.view(arr.tobytes(), target), "componentType": ctype,
               "count": int(arr.shape[0]), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            acc["min"] = [float(x) if ctype == FLOAT else int(x) for x in flat.min(0)]
            acc["max"] = [float(x) if ctype == FLOAT else int(x) for x in flat.max(0)]
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def node(self, **kw) -> int:
        self.doc["nodes"].append({k: v for k, v in kw.items() if v is not None})
        return len(self.doc["nodes"]) - 1

    def image(self, png: bytes, name: str) -> int:
        self.doc.setdefault("images", []).append({"name": name, "mimeType": "image/png"})
        self.pngs.append(png)
        return len(self.doc["images"]) - 1

    def save(self, path: Path) -> None:
        """.glb: one file. .gltf: the buffer (.bin) and images (-NN.png) as files beside it."""
        path = Path(path)
        glb = path.suffix.lower() == ".glb"
        for i, png in enumerate(self.pngs):
            im = self.doc["images"][i]
            if glb:
                im["bufferView"] = self.view(png)
            else:
                im["uri"] = f"{path.stem}-{i:02d}.png"
                (path.parent / im["uri"]).write_bytes(png)
        doc = {k: v for k, v in self.doc.items() if v != []}
        if glb:
            doc["buffers"] = [{"byteLength": len(self.bin)}]
            js = json.dumps(doc, separators=(",", ":")).encode()
            js += b" " * (-len(js) % 4)
            bin_ = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
            total = 12 + 8 + len(js) + 8 + len(bin_)
            path.write_bytes(struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), 0x4E4F534A)
                             + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_)
            return
        doc["buffers"] = [{"byteLength": len(self.bin), "uri": path.with_suffix(".bin").name}]
        path.with_suffix(".bin").write_bytes(bytes(self.bin))
        path.write_text(json.dumps(doc, indent=1))


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def corner_order(n: int) -> list[tuple[int, int, int]]:
    """Triangles of a 3- or 4-corner polygon, wound counter-clockwise for glTF.
    PS1 quads are strips (0 1 2, 1 3 2); the data winds clockwise in its
    y-down frame (outward normal = -(b - a) x (c - a), checked against the
    normal table), so each triangle is reversed."""
    return [(0, 2, 1)] if n == 3 else [(0, 2, 1), (1, 2, 3)]


def export(view: View, path: Path, normals: np.ndarray) -> dict:
    """Write one model as .gltf (with .bin and PNGs beside it) or .glb."""
    w = Writer()
    d = w.doc
    root = w.node(name=view.name, children=[], extras={"fs7": {
        "format": FORMAT_VERSION, "source": view.source, "model": view.index, "character": view.character,
        "face": view.face, "bones": len(view.bones), "parts": len(view.model.parts),
        "animations": view.anim_names}})
    d["scenes"][0]["nodes"].append(root)

    rest = view.rest_pose()
    glob = [rig.to_gltf(m) for m in rig.globals_(view.bones, rest)]
    joints = []
    for i, (length, parent, _) in enumerate(view.bones):
        rot, trans = rest[i]
        loc = rig.to_gltf(rig.local(length, rot, trans))
        joints.append(w.node(name=f"bone{i:02d}", translation=[float(x) for x in loc[:3, 3]],
                             rotation=[float(x) for x in rig.quaternion(loc)]))
    for i, (_, parent, _) in enumerate(view.bones):
        if parent < 0:
            d["nodes"][root]["children"].append(joints[i])
        else:
            d["nodes"][joints[parent]].setdefault("children", []).append(joints[i])
    ibm = np.array([np.linalg.inv(g).T.reshape(-1) for g in glob], dtype=np.float32)
    d["skins"] = [{"name": f"{view.name} skeleton", "joints": joints,
                   "inverseBindMatrices": w.accessor(ibm, "MAT4", target=None)}]

    # materials
    d["materials"].append({"name": "vertex colour", "pbrMetallicRoughness": {"metallicFactor": 0.0,
                                                                             "roughnessFactor": 1.0}})
    material_of: dict[int | None, int] = {None: 0}
    for flag, tm in sorted(view.texmaps.items()):
        mat = {"name": tm.name, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
               "extras": {"fs7_flag": flag}}
        if tm.image is not None:
            d.setdefault("samplers", [{"magFilter": NEAREST, "minFilter": NEAREST}])
            img = w.image(_png(tm.image), tm.name)
            d.setdefault("textures", []).append({"sampler": 0, "source": img})
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(d["textures"]) - 1}
            mat["alphaMode"] = "MASK"
        d["materials"].append(mat)
        material_of[flag] = len(d["materials"]) - 1

    lin = np.array([rig.srgb_to_linear(i / 255) for i in range(256)], dtype=np.float32)
    stats = {"parts": 0, "polygons": 0, "vertices": 0}
    for pi, part, mesh in view.parts():
        g = glob[part.bone]
        verts = np.array([v[:3] for v in mesh.vertices], dtype=np.float64)
        pos_bone = rig.point_to_gltf(verts) if len(verts) else np.zeros((0, 3))
        by_mat: dict[int, dict[str, list]] = {}
        for qi, poly in enumerate(mesh.polys):
            kd = KINDS[poly.kind]
            cols = poly.corner_colors()
            flag = mesh.flags[poly.control & 0xF] if kd.textured else None
            tm = view.texmaps.get(flag) if flag is not None else None
            prim = by_mat.setdefault(material_of.get(flag, 0), {k: [] for k in
                                                                ("p", "n", "c", "t0", "t1", "t2", "j")})
            for tri in corner_order(kd.corners):
                for k in tri:
                    vi = poly.v[k]
                    r, gg, b, ni = cols[k]
                    prim["p"].append(pos_bone[vi])
                    prim["n"].append(normals[ni] if ni < len(normals) else np.zeros(3))
                    prim["c"].append((lin[r], lin[gg], lin[b]))
                    if tm is not None:
                        prim["t0"].append(tm.to_uv(*mesh.texcoords[poly.uv[k]]))
                    else:
                        prim["t0"].append((0.0, 0.0))
                    prim["t1"].append((pi, qi * 4 + k))
                    prim["t2"].append((vi, ni + 256 * poly.kind))
                    prim["j"].append(part.bone)
        prims = []
        for mat, pr in sorted(by_mat.items()):
            n = len(pr["p"])
            p = np.array(pr["p"]) @ g[:3, :3].T + g[:3, 3]
            # the table's normals are outward, in the bone's PS1 frame
            nb = np.array(pr["n"]) @ rig.C
            nb = nb @ g[:3, :3].T
            lens = np.linalg.norm(nb, axis=1)
            nb = np.where(lens[:, None] > 0, nb / np.maximum(lens, 1e-9)[:, None], [0.0, 1.0, 0.0])
            t2 = np.array(pr["t2"], dtype=np.float32)
            attrs = {
                "POSITION": w.accessor(p, "VEC3", minmax=True),
                "NORMAL": w.accessor(nb, "VEC3"),
                "COLOR_0": w.accessor(np.array(pr["c"]), "VEC3"),
                "TEXCOORD_0": w.accessor(np.array(pr["t0"]), "VEC2"),
                "TEXCOORD_1": w.accessor(np.array(pr["t1"]), "VEC2"),
                "TEXCOORD_2": w.accessor(t2, "VEC2"),
                "JOINTS_0": w.accessor(np.array([[j, 0, 0, 0] for j in pr["j"]]), "VEC4", UBYTE),
                "WEIGHTS_0": w.accessor(np.tile([1.0, 0, 0, 0], (n, 1)), "VEC4"),
            }
            idx = w.accessor(np.arange(n), "SCALAR", UINT if n > 65535 else USHORT, ELEMENT_ARRAY_BUFFER)
            prims.append({"attributes": attrs, "indices": idx, "material": mat})
        stats["parts"] += 1
        stats["polygons"] += len(mesh.polys)
        stats["vertices"] += len(mesh.vertices)
        if not prims:
            continue
        d["meshes"].append({"name": f"part{pi:02d}", "primitives": prims,
                            "extras": {"fs7_part": pi, "fs7_bone": part.bone, "fs7_lighting": part.lighting}})
        # skinned mesh nodes are scene roots (their parents' transforms would not apply)
        d["scenes"][0]["nodes"].append(w.node(name=f"part{pi:02d}", mesh=len(d["meshes"]) - 1, skin=0))

    # animations
    for ai, (anim, name) in enumerate(zip(view.animations, view.anim_names)):
        times = np.arange(anim.frames, dtype=np.float32) / rig.FPS
        t_acc = w.accessor(times, "SCALAR", target=None, minmax=True)
        samplers, channels = [], []
        poses = [anim.pose(f) for f in range(anim.frames)]
        for b, (length, _, _) in enumerate(view.bones):
            if b >= len(anim.channels):
                break
            q, t = [], []
            for pose in poses:
                loc = rig.to_gltf(rig.local(length, *pose[b]))
                qq = np.array(rig.quaternion(loc))
                if q and np.dot(q[-1], qq) < 0:
                    qq = -qq
                q.append(qq)
                t.append(loc[:3, 3])
            for path_, data, kind in (("rotation", q, "VEC4"), ("translation", t, "VEC3")):
                samplers.append({"input": t_acc, "output": w.accessor(np.array(data), kind, target=None),
                                 "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": joints[b], "path": path_}})
        d.setdefault("animations", []).append({"name": name, "samplers": samplers, "channels": channels})
    w.save(Path(path))
    stats["animations"] = len(view.animations)
    stats["textures"] = sum(1 for t in view.texmaps.values() if t.image is not None)
    return stats


# -- reading ----------------------------------------------------------------

class Gltf:
    """A parsed .gltf/.glb: the JSON plus accessors as numpy arrays."""

    def __init__(self, path: Path):
        path = Path(path)
        self.path = path
        raw = path.read_bytes()
        self.glb_bin = None
        if raw[:4] == b"glTF":
            _, _, total = struct.unpack_from("<III", raw, 0)
            o = 12
            js = None
            while o < total:
                n, kind = struct.unpack_from("<II", raw, o)
                chunk = raw[o + 8:o + 8 + n]
                if kind == 0x4E4F534A:
                    js = json.loads(chunk)
                elif kind == 0x004E4942:
                    self.glb_bin = chunk
                o += 8 + n
            self.doc = js
        else:
            self.doc = json.loads(raw)
        self._buffers: dict[int, bytes] = {}

    def buffer(self, i: int) -> bytes:
        if i not in self._buffers:
            b = self.doc["buffers"][i]
            uri = b.get("uri")
            if uri is None:
                data = self.glb_bin
            elif uri.startswith("data:"):
                data = base64.b64decode(uri.split(",", 1)[1])
            else:
                data = (self.path.parent / uri).read_bytes()
            self._buffers[i] = data
        return self._buffers[i]

    def view_bytes(self, i: int) -> bytes:
        bv = self.doc["bufferViews"][i]
        o = bv.get("byteOffset", 0)
        return self.buffer(bv["buffer"])[o:o + bv["byteLength"]]

    def accessor(self, i: int) -> np.ndarray:
        acc = self.doc["accessors"][i]
        n = COMPONENTS[acc["type"]]
        dt = np.dtype(DTYPES[acc["componentType"]]).newbyteorder("<")
        count = acc["count"]
        if "bufferView" in acc:
            bv = self.doc["bufferViews"][acc["bufferView"]]
            data = self.view_bytes(acc["bufferView"])
            stride = bv.get("byteStride") or n * dt.itemsize
            o = acc.get("byteOffset", 0)
            arr = np.ndarray((count, n), dtype=dt, buffer=data, offset=o, strides=(stride, dt.itemsize)).copy()
        else:
            arr = np.zeros((count, n), dtype=dt)
        if "sparse" in acc:
            sp = acc["sparse"]
            idt = np.dtype(DTYPES[sp["indices"]["componentType"]]).newbyteorder("<")
            ib = self.view_bytes(sp["indices"]["bufferView"])
            idx = np.frombuffer(ib, dtype=idt, count=sp["count"], offset=sp["indices"].get("byteOffset", 0))
            vb = self.view_bytes(sp["values"]["bufferView"])
            vals = np.frombuffer(vb, dtype=dt, count=sp["count"] * n,
                                 offset=sp["values"].get("byteOffset", 0)).reshape(-1, n)
            arr[idx] = vals
        if acc.get("normalized"):
            arr = arr.astype(np.float64) / float(np.iinfo(dt).max)
        return arr

    def image_bytes(self, i: int) -> bytes:
        im = self.doc["images"][i]
        if "bufferView" in im:
            return self.view_bytes(im["bufferView"])
        uri = im["uri"]
        if uri.startswith("data:"):
            return base64.b64decode(uri.split(",", 1)[1])
        return (self.path.parent / uri).read_bytes()

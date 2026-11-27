"""Rebuild the lighter field models for RAM-constrained maps (T350).

Run after the character's original recipe, e.g.
    uv run python mod/models/field/ram_lod.py mod/models/field/NVMKIN22-04.glb
Use --out DIR to inspect the result beside the original. Already fitted sources are skipped.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np

from fs7 import intake
from fs7.fieldmodel import lod
from fs7.fieldmodel.gltf import ELEMENT_ARRAY_BUFFER, USHORT, Gltf, Writer
from fs7.fieldmodel.psx import KIND, KINDS, Mesh, Poly

# (Untextured body, face-bearing part). The native reducer locks material seams,
# textured vertices, skin behind eye cutouts and the open edges of each joint.
PROFILES = {
    (.55, .90): "CLOUD BALLET",
    (.55, 1): "CID EARITH TIFA",
    (.88, 1): "KETCY VINCENT YUFI",
    (.38, 1): "MTNVL2-04 MTNVL2-08 MTNVL3-04 MTNVL3-08 NVMKIN21-04 NVMKIN21-05 NVMKIN22-04",
    (.73, .90): "KURO_9-09 KURO_9-10 TRNAD_4-09 MTNVL2-05 MTNVL3-05",
    (.38, .62): ("JUNONL1-05 MTNVL2-09 MTNVL3-09 NIVGATE-08 NIVGATE-13 NVMKIN21-06 "
                 "NVMKIN21-07 NVMKIN22-05 NVMKIN22-06"),
}
RATIOS = {name: ratio for ratio, models in PROFILES.items() for name in models.split()}
# The young Jerry rig's cuffs also survive a second, native 40% map reduction.
PROTECTED = {name: {"part16", "part20"} for name in ("MTNVL2-09", "MTNVL3-09")}
SCALE = 100_000  # weld authored glTF positions to 0.00001 units, well below the PS1's precision


def reduce_part(g, writer, mesh, body_ratio, head_ratio):
    materials = g.doc["materials"]
    plain = [p for p in mesh["primitives"] if materials[p["material"]].get("name") == "vertex colour"]
    if len(plain) != 1:
        return
    primitive = plain[0]
    textured = [p for p in mesh["primitives"] if p is not primitive]
    ratio = head_ratio if textured else body_ratio
    indices = g.accessor(primitive["indices"]).astype(int).reshape(-1, 3)
    attributes = {name: g.accessor(i) for name, i in primitive["attributes"].items()}
    if ratio == 1 or len(indices) < 32 or not {"NORMAL", "COLOR_0"} <= attributes.keys():
        return
    joints = np.unique(attributes["JOINTS_0"], axis=0)
    weights = np.unique(attributes["WEIGHTS_0"], axis=0)
    if len(joints) != 1 or len(weights) != 1:
        return

    # The reducer operates on integer positions and corner colours. Keep the original
    # floating-point positions and normal vectors so surviving corners retain their lighting.
    vertices, vertex_indices, originals = [], {}, {}
    normals, normal_indices = [], {}

    def vertex(point):
        key = tuple(np.rint(point * SCALE).astype(np.int64))
        if key not in vertex_indices:
            vertex_indices[key] = len(vertices)
            vertices.append((*key, 0))
            originals[key] = point
        return vertex_indices[key]

    def normal(vector):
        key = tuple(vector)
        if key not in normal_indices:
            normal_indices[key] = len(normals)
            normals.append(vector)
        return normal_indices[key]

    rgb = np.rint(intake.linear_to_srgb(np.clip(attributes["COLOR_0"][:, :3], 0, 1)) * 255).astype(int)
    polys = []
    for tri in indices[:, [0, 2, 1]]:
        verts = tuple(vertex(attributes["POSITION"][i]) for i in tri)
        colours = tuple((*rgb[i], normal(attributes["NORMAL"][i])) for i in tri)
        polys.append(Poly(KIND["g3"], verts, colours))
    for p in textured:
        xyz = g.accessor(p["attributes"]["POSITION"])
        for tri in g.accessor(p["indices"]).astype(int).reshape(-1, 3)[:, [0, 2, 1]]:
            verts = tuple(vertex(xyz[i]) for i in tri)
            polys.append(Poly(KIND["ft3"], verts, ((255, 255, 255, 0),), (0, 0, 0)))
    reduced = lod.decimate(Mesh(vertices, polys, [0], [(0, 0)]), ratio)

    positions, corner_normals, colours, indices_out, corners = [], [], [], [], {}
    for p in reduced.polys:
        if KINDS[p.kind].textured:
            continue  # the original textured primitive stays in the glTF, with its original UVs
        rgba = p.corner_colors()
        triangles = [(0, 2, 1)] if len(p.v) == 3 else [(0, 2, 1), (1, 2, 3)]
        for tri in triangles:
            for j in tri:
                key = (p.v[j], rgba[j])
                if key not in corners:
                    corners[key] = len(positions)
                    xyz = tuple(reduced.vertices[p.v[j]][:3])
                    positions.append(originals[xyz] if xyz in originals else np.array(xyz) / SCALE)
                    corner_normals.append(normals[rgba[j][3]])
                    colours.append(rgba[j][:3])
                indices_out.append(corners[key])
    if len(indices_out) >= indices.size:
        return
    n = len(positions)
    primitive["attributes"] = {
        "POSITION": writer.accessor(np.array(positions), "VEC3", minmax=True),
        "NORMAL": writer.accessor(np.array(corner_normals), "VEC3"),
        "COLOR_0": writer.accessor(intake.srgb_to_linear(np.array(colours) / 255), "VEC3"),
        "JOINTS_0": writer.accessor(np.tile(joints[0], (n, 1)), "VEC4", USHORT),
        "WEIGHTS_0": writer.accessor(np.tile(weights[0], (n, 1)), "VEC4"),
    }
    primitive["indices"] = writer.accessor(np.array(indices_out), "SCALAR", USHORT, ELEMENT_ARRAY_BUFFER)
    return [len(indices), len(indices_out) // 3]


def fit_source(src: Path, dest: Path) -> bool:
    gltf = Gltf(src)
    if "field_ram_lod" in gltf.doc.get("extras", {}):
        return False
    body, head = RATIOS[src.stem]
    writer = Writer()
    writer.doc = copy.deepcopy(gltf.doc)
    writer.bin = bytearray(gltf.glb_bin)
    parts = {}
    for mesh in writer.doc["meshes"]:
        if mesh["name"] in PROTECTED.get(src.stem, ()):
            continue
        counts = reduce_part(gltf, writer, mesh, body, head)
        if counts:
            parts[mesh["name"]] = counts
    if not parts:
        return False
    compact = Writer()
    intake._compact(writer.doc, bytes(writer.bin), compact)
    compact.doc.update({k: v for k, v in writer.doc.items() if k not in ("accessors", "bufferViews", "buffers")})
    compact.doc.setdefault("extras", {})["field_ram_lod"] = {
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "parts": parts,
    }
    dest.parent.mkdir(exist_ok=True, parents=True)
    compact.save(dest)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for source in args.sources:
        if source.stem not in RATIOS:
            parser.error(f"{source.name} has no field RAM profile")
        if fit_source(source, args.out / source.name if args.out else source):
            print(source.name)

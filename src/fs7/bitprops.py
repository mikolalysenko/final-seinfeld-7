"""Replace the props drawn by specific green magic overlays at their native addresses."""

import struct
import tomllib

from PIL import Image

from . import snapkit, summons
from .battlemodel import Mesh


def _morph_targets(data, offset, mesh, poses):
    # HEIST copies and interpolates 130 vertices every tick, regardless of how
    # many the prop uses. The polygon table must start after that entire pool.
    original, mesh_end = Mesh.parse(data, offset)
    capacity = len(original.vertices)
    if len(mesh.vertices) > capacity:
        raise ValueError(
            f"mesh at {offset:#x} exceeds the {capacity}-vertex morph pool"
        )
    mesh.vertices.extend([(0, 0, 0)] * (capacity - len(mesh.vertices)))
    for address, (width, height) in poses.items():
        start = int(address, 0)
        if start < mesh_end or start + capacity * 8 > len(data):
            raise ValueError(f"morph target {address} outside the pose bank")
        for i, (x, y, z) in enumerate(mesh.vertices):
            struct.pack_into(
                "<4h",
                data,
                start + 8 * i,
                round(x * width),
                round(y * height),
                round(z * width),
                0,
            )


def install(disc, mod):
    root = mod / "graphics" / "bits"
    spec = root / "props.toml"
    if not spec.is_file():
        return
    for name, slot in tomllib.loads(spec.read_text()).items():
        path = f"MAGIC/{name}"
        data = bytearray(disc.read(path))
        raw = (root / slot["prop"]).read_bytes()
        mesh, end = Mesh.parse(raw, 0)
        if (
            end != len(raw)
            or not mesh.polys
            or any(max(p.v) >= len(mesh.vertices) for p in mesh.polys)
        ):
            raise ValueError(f"{slot['prop']}: invalid Bit prop")
        if clut := slot.get("clut"):
            with Image.open(root.parent / "patches" / clut["image"]) as sheet:
                palette = sheet.getpalette()
                if palette is None or len(palette) < 48:
                    raise ValueError(
                        f"{path}: expected a 16-colour indexed prop texture"
                    )
                colours = [tuple(palette[i : i + 3]) for i in range(3, 48, 3)]
            summons.recolour(data, clut["at"], [0], [], colours=colours, opaque=True)
        if poses := slot.get("poses"):
            _morph_targets(data, slot["at"], mesh, poses)
        packed = snapkit.put_mesh(data, slot["at"], mesh)
        disc.replace(path, packed, slot["prop"])

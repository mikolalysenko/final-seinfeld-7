"""Install native meshes and opaque artwork in the disc 3 Super Nova sequence.

Each decompressed file starts with a table of little-endian section offsets.
Keep those addresses fixed. The effect streams the sections into fixed buffers.
"""

import struct
import tomllib
from dataclasses import dataclass

from .battlemodel import Mesh
from .tim import Tim


@dataclass
class Effect:
    models: dict[int, bytes]
    solid: list[int]


def replacements(mod):
    root = mod / "graphics" / "supernova"
    spec = root / "meshes.toml"
    if not spec.is_file():
        return {}
    files = tomllib.loads(spec.read_text())
    return {
        "SNOVA/" + name: Effect(
            {int(slot): (root / mesh).read_bytes() for slot, mesh in entry.get("models", {}).items()},
            entry.get("solid", []),
        )
        for name, entry in files.items()
    }


def apply(container, effect):
    data = container.part("decoded")
    (first,) = struct.unpack_from("<I", data)
    offsets = struct.unpack_from(f"<{first // 4}I", data)
    for slot, mesh in effect.models.items():
        start = offsets[slot]
        _, end = Mesh.parse(data, start)
        limit = offsets[slot + 1] if slot + 1 < len(offsets) else len(data)
        _, used = Mesh.parse(mesh, 0)
        if used != len(mesh) or end > limit or len(mesh) > end - start:
            raise ValueError(f"{container.path} section {slot}: replacement exceeds its native mesh slot")
        data[start:end] = mesh.ljust(end - start, b"\0")
    for slot in effect.solid:
        start = offsets[slot]
        tim = Tim.parse(data, start)
        for i, color in enumerate(tim.palette()):
            # STP is FF7's glow. A true black remains black with STP set, zero is transparent.
            if color & 0x7FFF:
                struct.pack_into("<H", data, start + tim.clut_off + 2 * i, color & 0x7FFF)


def frame_bosses(disc, mod):
    """Apply the Bizarro and Safer close-ups to the assembled camera bank, after Snap edits."""
    from . import lzss, snapcode

    spec = mod / "graphics" / "supernova" / "camera.toml"
    if spec.is_file():
        path = "STAGE1/CAMDAT0.LZS"
        bank = lzss.decompress(disc.read(path))
        framed = snapcode.edit_camera(bank, tomllib.loads(spec.read_text())["edit"])
        if framed != bank:
            disc.replace(path, lzss.compress(framed), "Newman boss close-ups")

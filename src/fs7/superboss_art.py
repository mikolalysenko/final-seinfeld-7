"""Rough Mulligan / Final Notice battle-model placeholders (T125).

Palette-blocked recolours of FF7's own Ruby, tentacle and Emerald models, on
their original skeletons and animations: not character art. They are FF7's
meshes, i.e. game data, so they are generated from the base disc into out/
and never committed; and the Weapons keep FF7's look in the build for now
(docs/GAME_DESIGN.md §9.20). Try one in battle:

    uv run python -m fs7.superboss_art            # -> out/<branch>/superbosses/models/
    uv run fs7 battlemodel try ENEMY013 --gltf out/<branch>/superbosses/models/ENEMY013/ENEMY013.glb

Real art arrives through model intake (docs/MODELS.md) into mod/models/battle/.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from . import battlemodel, config
from .disc import Disc

MODELS = ("ENEMY011", "ENEMY012", "ENEMY013")  # Ruby, tentacle, Emerald

# sRGB palettes: intentionally simple, with no logos or final texture work.
RUBY = ("#701827", "#A99C78", "#3F111C")       # Certified red / card beige / dark red
SLOT = ("#A99C78", "#701827", "#25292E")       # return chute / stamp / pen
GOLF = ("#9EA991", "#50713E", "#203C30")       # ivory ball / fairway / deep green
CORE = ("#759D32", "#50713E", "#B4BDA4")       # fused Pet Peeve core


def _rgb(value: str) -> tuple[float, float, float]:
    return tuple(battlemodel.srgb_to_linear(int(value[i:i + 2], 16)) for i in (1, 3, 5))


def _chunks(raw: bytes) -> tuple[dict, bytearray]:
    """Read the JSON and first BIN chunks of a glTF 2 binary."""
    magic, version, _ = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2:
        raise ValueError("not a glTF 2 binary")
    offset = 12
    doc = None
    binary = None
    while offset < len(raw):
        size, kind = struct.unpack_from("<I4s", raw, offset)
        data = raw[offset + 8:offset + 8 + size]
        if kind == b"JSON":
            doc = json.loads(data)
        elif kind == b"BIN\x00" and binary is None:
            binary = bytearray(data)
        offset += 8 + size
    if doc is None or binary is None:
        raise ValueError("glTF needs JSON and BIN chunks")
    return doc, binary


def _view(doc: dict, binary: bytearray, accessor: int) -> tuple[int, int, int, int]:
    acc = doc["accessors"][accessor]
    view = doc["bufferViews"][acc["bufferView"]]
    components = {"VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    if acc["componentType"] != 5126:
        raise ValueError("placeholder recolor expects float accessors")
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride", components * 4)
    return start, stride, components, acc["count"]


def _position(doc: dict, binary: bytearray, accessor: int, index: int) -> tuple[float, float, float]:
    start, stride, _, _ = _view(doc, binary, accessor)
    return struct.unpack_from("<3f", binary, start + stride * index)


def recolor(path: Path) -> None:
    """Palette-block one exported boss glTF without moving any geometry."""
    raw = path.read_bytes()
    doc, binary = _chunks(raw)
    model = path.parent.name.upper()
    for mesh in doc.get("meshes", []):
        name = mesh.get("name", "")
        palette = SLOT if model == "ENEMY012" else GOLF
        if model == "ENEMY011":
            palette = RUBY
        elif model == "ENEMY013" and name == "bone03":
            palette = CORE
        colors = tuple(_rgb(c) for c in palette)
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            if "COLOR_0" not in attrs or "POSITION" not in attrs:
                continue
            start, stride, _, count = _view(doc, binary, attrs["COLOR_0"])
            for i in range(count):
                x, y, z = _position(doc, binary, attrs["POSITION"], i)
                cell = math.floor(x / 220) + 3 * math.floor(y / 260) + 5 * math.floor(z / 220)
                if model == "ENEMY013" and name == "bone03":
                    choice = cell % len(colors)
                else:
                    # Most of the silhouette keeps the base colour; sparse
                    # blocks make the placeholder readable without pretending
                    # to be finished golf dimples, stamp text or machinery.
                    choice = 0 if cell % 5 > 1 else 1 + cell % (len(colors) - 1)
                old = struct.unpack_from("<4f", binary, start + stride * i)
                struct.pack_into("<4f", binary, start + stride * i, *colors[choice], old[3])
    doc.setdefault("asset", {})["comment"] = (
        "PLACEHOLDER: palette-blocked superboss proxy on FF7's original skeleton; "
        "final fused-golf / Certified-Mail art is still to be drawn (T125)."
    )
    doc.setdefault("extras", {})["placeholder"] = True
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    binary += b"\x00" * ((-len(binary)) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total)
                     + struct.pack("<I4s", len(encoded), b"JSON") + encoded
                     + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def default_out() -> Path:
    from .tasks import channel
    return config.OUT / channel() / "superbosses" / "models"


def regenerate(folder: Path, disc_number: int = 1) -> list[Path]:
    """Export and recolor all three placeholders into folder/<NAME>/; returns their glTF paths."""
    disc = Disc.open(config.base_bin(disc_number))
    try:
        out = []
        for name in MODELS:
            path = battlemodel.export(battlemodel.load(disc, name), folder / name, glb=True)
            recolor(path)
            out.append(path)
        return out
    finally:
        disc.close()


def main(argv: list[str] | None = None) -> None:
    import argparse
    p = argparse.ArgumentParser(prog="python -m fs7.superboss_art", description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None, help="folder (default out/<branch>/superbosses/models)")
    a = p.parse_args(argv)
    for path in regenerate(a.out or default_out()):
        print(f"placeholder: {path}")


if __name__ == "__main__":
    main()

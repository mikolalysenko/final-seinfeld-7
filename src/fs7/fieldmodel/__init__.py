"""Field models (the 3D characters on maps) <-> glTF.

* `psx`: FIELD/*.BCX (the 9 party members) and FIELD/*.BSX (each map's
  models, plus extra animations for the party members on it): parse and
  rebuild byte for byte.
* `scene`: what one model is made of (BCX + map extras, FIELD.TDB face
  textures, BSX VRAM textures, the engine's normal table).
* `rig`: bone maths and the PS1 -> glTF coordinate frame.
* `gltf`: the glTF 2.0 writer/reader.

`fs7 model ls|export` (cli.py); the format notes are in docs/FORMATS.md
"Field models".
"""

from __future__ import annotations

from pathlib import Path

from .psx import PARTY_FILES, ModelFile
from .scene import Library, View


def views(lib: Library, name: str) -> list[View]:
    """CLOUD -> the BCX; MD1STIN -> every model of the map; MD1STIN-03 -> one."""
    name = name.upper()
    if name in PARTY_FILES.values():
        return [lib.party(name)]
    field, _, index = name.partition("-")
    if index and not index.isdigit():
        field, index = name, ""
    found = lib.map_views(field)
    if index:
        i = int(index)
        if i >= len(found):
            raise KeyError(f"{field} has {len(found)} models (0-{len(found) - 1})")
        return [found[i]]
    return found


def export(lib: Library, name: str, out: Path, fmt: str = "glb") -> list[tuple[Path, dict]]:
    from . import gltf
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for v in views(lib, name):
        path = out / f"{v.name}.{fmt}"
        done.append((path, gltf.export(v, path, lib.normals)))
    return done

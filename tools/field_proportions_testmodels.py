"""Script-made field test models with other proportions (T145).

FF7's own model with its legs shorter or longer: the knee and ankle joints
(the last two joints of each chain of four or more from the root) moved
along their parent's axis, and the thigh and shin parts stretched to them
(`fieldmodel.proportions.stretched`), as moving joints and the mesh with
them in Blender gives. Optionally tinted, so the mod run is easy to tell
from FF7's.

    uv run python tools/field_proportions_testmodels.py --out DIR CLOUD BALLET MD1_1-02
    uv run fs7 model try CLOUD --gltf DIR/CLOUD-short.glb --map MD1_1

Writes <NAME>-short.glb (legs x0.6) and <NAME>-tall.glb (legs x1.4) per
model, and prints the lengths.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from fs7 import config
from fs7.disc import Disc
from fs7.fieldmodel import Library, gltf, views
from fs7.fieldmodel import proportions as P

VARIANTS = {"short": 0.6, "tall": 1.4}


def leg_bones(bones) -> list[int]:
    """The last two joints of every chain of four or more bones hanging from the root (the legs)."""
    kids: dict[int, list[int]] = {}
    for b, (_, p, _) in enumerate(bones):
        kids.setdefault(p, []).append(b)
    root = kids.get(-1, [0])[0]
    out = []
    for c in kids.get(root, []):
        chain = [c]
        while len(kids.get(chain[-1], [])) == 1:
            chain.append(kids[chain[-1]][0])
        if len(chain) >= 4 and not kids.get(chain[-1]):
            out += [b for b in chain[-2:] if abs(bones[b][0]) >= P.SMALL_BONE]
    return sorted(out)


def tinted(view, rgb: tuple[int, int, int], k: float = 0.35):
    """Every untextured colour blended toward `rgb` (textured polygons, the eyes and mouth, keep theirs)."""
    meshes = list(view.file.meshes)
    for _, part, mesh in view.parts():
        polys = []
        for p in mesh.polys:
            cols = tuple(tuple(int(round(c * (1 - k) + t * k)) for c, t in zip(col[:3], rgb)) + (col[3],)
                         for col in p.colors)
            polys.append(replace(p, colors=cols) if not p.uv else p)
        meshes[part.mesh] = replace(meshes[part.mesh], polys=polys)
    mf = replace(view.file, meshes=meshes)
    return replace(view, file=mf)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="+", help="CLOUD, BALLET, TIFA … or a map model (MD1_1-02)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tint", action="store_true", help="tint the short one blue and the tall one red")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = Disc.open(config.base_bin(1))
    try:
        lib = Library(d)
        for name in args.names:
            [v] = views(lib, name)
            legs = leg_bones(v.bones)
            if not legs:
                print(f"{name}: no legs found", file=sys.stderr)
                return 1
            for variant, k in VARIANTS.items():
                lengths = P.scaled(v, {b: k for b in legs})
                bad = P.length_problems(P.Body.of(v.file, v.model), v.rest_pose(), lengths)
                if bad:
                    print(f"{name} {variant}: {'; '.join(bad)}", file=sys.stderr)
                    return 1
                sv = P.stretched(v, lengths)
                if args.tint:
                    sv = tinted(sv, (60, 90, 255) if variant == "short" else (255, 70, 50))
                path = out / f"{name.upper()}-{variant}.glb"
                gltf.export(sv, path, lib.normals)
                print(f"{path}: " + ", ".join(f"bone{b:02d} {v.bones[b][0]} -> {ln}" for b, ln in lengths.items()))
    finally:
        d.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

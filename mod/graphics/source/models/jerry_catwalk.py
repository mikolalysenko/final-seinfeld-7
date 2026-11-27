"""Fit the standard field Jerry's trouser rise inside his articulated coat.

Apply to the finished field GLB after its gesture and face passes. Coordinates
are glTF bind-space metres, with +Y up and the lapels facing +Z.
"""
import argparse
from pathlib import Path

import numpy as np

from fs7.fieldmodel.gltf import Gltf, Writer


def fit(source: Path, destination: Path) -> None:
    model = Gltf(source)
    writer = Writer()
    writer.doc = model.doc
    writer.bin = bytearray(model.buffer(0))
    extras = writer.doc.setdefault("extras", {})
    if "fs7_catwalk_hem" not in extras:
        parts = {mesh["name"]: mesh["primitives"][0] for mesh in writer.doc["meshes"]}
        def update(index, values):
            accessor = writer.doc["accessors"][index]
            view = writer.doc["bufferViews"][accessor["bufferView"]]
            assert "byteStride" not in view and accessor["componentType"] == 5126
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            data = values.astype("<f4").tobytes()
            writer.bin[start:start + len(data)] = data
            if "min" in accessor:
                accessor.update(min=values.min(0).tolist(), max=values.max(0).tolist())

        for name in ("part01", "part02", "part15", "part19"):
            attrs = parts[name]["attributes"]
            index = attrs["POSITION"]
            positions = model.accessor(index).copy()
            if name == "part01":
                # The short lower jacket follows the pelvis while the upper
                # panels follow the chest. The join lies inside the upper coat.
                top = positions[:, 1] > .85
                positions[top, 1] = .823
                positions[top, 0] *= 1.09
                positions[top, 2] *= 1.04
                positions[~top, 1] = .714
                positions[~top, 0] *= 1.10
                positions[~top, 2] *= 1.13
                # Match the seam's existing baked cloth shading, including
                # its AO variation, without touching any face or sleeve palette.
                color = model.accessor(attrs["COLOR_0"]).copy()
                color *= np.array([.0222, .0152, .0185]) / color.min(0)
                update(attrs["COLOR_0"], color)
            elif name == "part02":
                hem = np.clip((.93 - positions[:, 1]) / .14, 0, 1)
                back = np.clip((.018 - positions[:, 2]) / .13, 0, 1)
                positions[:, 2] -= .019 * hem * back
            else:
                # The old cap sat two rings deep inside the pelvis. Recess the
                # top of each leg under the hem while retaining the knee crease.
                top = positions[:, 1] > .80
                positions[top, 1] -= .119
                center = positions[top].mean(0)
                positions[top, 0] = center[0] + .85 * (positions[top, 0] - center[0])
                positions[top, 2] = center[2] + .80 * (positions[top, 2] - center[2])
            update(index, positions)
        extras["fs7_catwalk_hem"] = {"version": 1, "bones": [1, 2, 15, 19]}
    writer.save(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    fit(args.source, args.destination)

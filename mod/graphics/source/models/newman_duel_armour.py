"""Fit the final duel's postal greatcoat with articulated gunmetal pauldrons and vambraces."""

import numpy as np

import face_pass as fp
import jerry_ff7 as jf
from fs7 import config


def armour(bone):
    # Bone-local +Z follows the upper arm or wrist. The peaked shoulder plate
    # overlaps the sleeve and the second, flared lame covers its lower edge.
    shoulder = bone in (34, 39)
    sign = 1 if bone in (34, 35) else -1
    if shoulder:
        profile = [
            (-0.084, 0.022),
            (-0.058, 0.115),
            (0.016, 0.178),
            (0.097, 0.187),
            (0.110, 0.182),
            (0.119, 0.156),
            (0.150, 0.163),
            (0.173, 0.152),
            (0.177, 0.124),
        ]
    else:
        profile = [
            (0.073, 0.096),
            (0.078, 0.117),
            (0.097, 0.119),
            (0.194, 0.098),
            (0.204, 0.100),
            (0.216, 0.086),
        ]
    metal, silver, shade = (87, 104, 134), (157, 169, 182), (51, 61, 87)
    brass, oxblood = (187, 148, 90), (122, 51, 64)
    rings = []
    angles = np.arange(10) * np.pi / 5
    for i, (z, r) in enumerate(profile):
        outside = np.maximum(0, sign * np.cos(angles))
        crest = outside**3
        rings.append(
            np.column_stack(
                (
                    r * np.cos(angles) * (1.0 + 0.16 * crest),
                    r * 0.91 * np.sin(angles),
                    z + (0.08 * crest if shoulder and i >= 6 else np.zeros_like(crest)),
                )
            )
        )
    tris, cols = [], []
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        for j in range(10):
            k = (j + 1) % 10
            base = (
                brass
                if i in ((3, 6) if shoulder else (1, 4))
                else oxblood
                if shoulder and i == 5
                else silver
                if i == 1
                else shade
                if i == 0
                else metal
            )
            tone = 0.78 + 0.22 * (1 + np.sin(angles[j] + 0.5)) * 0.5
            for tri in [(a[j], a[k], b[k]), (a[j], b[k], b[j])]:
                tris.append(tri)
                cols.append(np.tile(np.array(base) * tone, (3, 1)))
    return jf.facets(tris, cols, [0, 0, 0.08 if shoulder else 0.14])


def install():
    path = config.MOD / "models/battle/ENEMY332/ENEMY332.glb"
    g = fp.Glb(path)
    for bone in (34, 35, 39, 40):
        name = f"bone{bone:02}_mesh"
        mesh = g.doc["meshes"][g.node(name)["mesh"]]
        extra = mesh.setdefault("extras", {})
        count = extra.setdefault("uniform_primitives", len(mesh["primitives"]))
        uniform = mesh["primitives"][:count]
        g.set_soup(name, armour(bone), plain=fp.PLAIN)
        mesh["primitives"] = uniform + mesh["primitives"]
    g.save(path)


if __name__ == "__main__":
    install()

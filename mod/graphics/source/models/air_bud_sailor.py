"""Air Bud's cargo-ship disguise, RED-SAILOR (SHIP_1-10), on its own upright skeleton (T562).

    uv run python mod/graphics/source/models/air_bud_sailor.py [--revision r01] [--out FILE]

docs/AIR_BUD.md: "The sailor disguise (RED-SAILOR) is a retriever on his hind legs in a sailor
suit." FF7's model here is Red XIII standing up in a Shinra sailor's blue uniform; the skeleton is
a person's (pelvis, chest, head, two arms, two legs) plus a three-link tail, and it keeps its
clips. The dog wears the scene's blue uniform and low helmet (lil_jerry_sailor.py's, T156) with
a white sailor collar over the shoulders; the head is Air Bud's (air_bud_field.py's: a broad
skull, square muzzle, black nose, tongue, floppy ears hanging under the helmet), the forearms
end in golden paws, the boots are his hind paws, the tail comes out behind.

The eyes are the engine's: the starter has no face (face 33), so the file binds FIELD.TDB face 4,
Red XIII's, with `face_override` (exceptional_field_faces.bind_face, T156) and carries two quads
on its `eye` material with the same dog's eye picture as RED and RED-CLOSEUP. A plain
`fs7 model intake` rebuilds from the faceless starter and would lose them, so this writes the
installed file itself; surface_finish.py welds it and gives it corner normals.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import air_bud_field as af  # noqa: E402

MODEL = "SHIP_1-10"
BLUE, DARKBLUE, WHITE, BLACK = (35, 63, 125), (20, 37, 79), (222, 222, 214), (28, 29, 32)


def build(out: Path) -> dict:
    from fs7 import intake
    from geometry import feather, loft, oval, taper
    from exceptional_field_faces import bind_face
    ref = intake.load_reference(intake.resolve("lil-jerry/field/RED-SAILOR"))
    B = af.Builder(ref, ref, (0, 0))
    j, emit = B.j, B.emit
    # the uniform: blue trousers and tunic, black belt and gold buckle
    emit(1, loft([[0, -365, 24], [0, -470, 24]], [(122, 88), (104, 82)], [1, 0, 0], [0, 0, 1], 6), BLUE)
    emit(2, loft([[0, -470, 24], [0, -565, 20], [0, -625, 15]], [(104, 82), (140, 100), (118, 86)], [1, 0, 0], [0, 0, 1], 6), BLUE)
    emit(2, loft([[0, -474, 24], [0, -494, 24]], [(117, 101), (117, 101)], [1, 0, 0], [0, 0, 1], 6)[:12], BLACK)
    emit(2, [[[-13, -494, -70], [13, -475, -70], [13, -494, -70]], [[-13, -494, -70], [-13, -475, -70], [13, -475, -70]]], af.TAG)
    # the sailor collar: a white square flap over the shoulders and down the back, a V at the front
    emit(2, [[[-96, -632, 96], [96, -632, 96], [80, -540, 122]], [[-96, -632, 96], [80, -540, 122], [-80, -540, 122]]], WHITE)
    for s in (-1, 1):
        t = np.array([[s * 104, -625, -40], [s * 12, -520, -80], [s * 50, -615, -78]])
        emit(2, [t if s < 0 else t[[0, 2, 1]]], WHITE)
    # the head: Air Bud's rounded golden retriever head, upright; muzzle forward (-z), helmet low over skull
    hx, hy, hz = 0, -705, -20
    emit(3, oval([hx, hy, hz], [176, 166, 176], n=6, rings=4), lambda p, n: af.MUZZLE if p[2] < -60 else af.COAT)
    emit(3, af.rounded_snout([hx, hy + 18, hz - 44], [hx, hy + 20, hz - 162], (46, 40), (34, 28), n=6),
         lambda p, n: af.MOUTH if n[1] > .7 else af.MUZZLE)
    emit(3, oval([hx, hy + 2, hz - 170], [42, 32, 34], n=5, rings=3), af.NOSE)
    emit(3, af.rounded_snout([hx, hy + 60, hz - 54], [hx, hy + 62, hz - 142], (34, 12), (22, 9), n=5),
         lambda p, n: af.TONGUE if n[1] < -.55 else af.MUZZLE)
    for s in (-1, 1):
        emit(3, oval([hx + s * 82, hy + 20, hz + 20], [32, 124, 82], (0, 0, s * 12), n=5, rings=4), af.COAT_DARK)
    emit(3, loft([[0, -757, -8], [0, -830, 3], [0, -876, 12]], [(110, 118), (98, 102), (38, 46)], [1, 0, 0], [0, 0, 1], 6), BLUE)
    emit(3, loft([[0, -755, -70], [0, -773, -70]], [(106, 82), (106, 82)], [1, 0, 0], [0, 0, 1], 4), DARKBLUE)
    # the eyes: quads on the bound face's eye material, on the front of the skull under the brim
    for s in (-1, 1):
        n = np.array([s * .55, -.05, -.83])
        n /= np.linalg.norm(n)
        u = np.array([-s * .83, 0, -.55])
        v = np.array([0, 1.0, 0])
        c = np.array([hx + s * 46, hy - 14, hz - 66]) + n * 4
        w, h = 17, 16
        quad = np.array([c - u * w - v * h, c + u * w - v * h, c + u * w + v * h, c - u * w + v * h])
        uv = np.array([[1, 0], [0, 0], [0, 1], [1, 1]], float)
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        t = quad[faces]
        if np.cross(t[0, 1] - t[0, 0], t[0, 2] - t[0, 0]) @ n < 0:
            faces = faces[:, [0, 2, 1]]
        emit(3, quad[faces], (255, 255, 255), uv[faces], "eye")
    # the arms: blue sleeves, grey-blue shoulder boards, golden forearms and paws
    for upper, elbow, hand, s in ((6, 7, 8, 1), (11, 12, 13, -1)):
        emit(upper, taper(j[upper], j[elbow], [47, 40], 4), BLUE)
        emit(upper, oval(j[upper] + [0, -28, 0], [130, 70, 120], n=4, rings=3), DARKBLUE)
        emit(elbow, taper(j[elbow], j[hand], [30, 26], 4), af.COAT)
        emit(hand, oval(j[hand] + [s * 4, 24, -6], [52, 62, 56], n=4, rings=3), af.COAT)
    # the legs: blue trousers, his hind paws for boots
    for thigh, shin, foot, s in ((15, 16, 17, 1), (19, 20, 21, -1)):
        emit(thigh, taper(j[thigh], j[shin], [66, 44], 4), BLUE)
        emit(shin, taper(j[shin], j[foot], [30, 26], 4), af.COAT)
        emit(foot, oval(j[foot] + [0, 26, -40], [84, 64, 160], n=4, rings=3), af.COAT)
    # the tail: out behind, the plume in two kites
    emit(23, taper(j[23] + [0, -8, -10], j[24], [22, 18], 4), af.COAT)
    emit(24, feather(j[24], j[25], 46, normal=(0, 1, .2)), af.FEATHER)
    emit(25, feather(j[25], j[25] + (j[25] - j[24]) * .7, 40, normal=(0, 1, .2)), af.FEATHER)
    missing = sorted(ref.meshed - B.used)
    if missing:
        raise ValueError(f"no part on bones {missing}: a field model can't lose parts")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bind_face(ref, MODEL, 4, out.with_name(out.stem + "-starter.glb"))
    rep = intake.write_gltf(ref, B.parts, out, None, {"author": "claude-airbud-models", "status": "WIP", "task": "T562", "native_face": 4,
                                                     "recipe": "mod/graphics/source/models/air_bud_sailor.py",
                                                     "source": "original upright golden retriever in the scene's sailor uniform"})
    af.set_eye(out)
    out.with_name(out.stem + "-starter.glb").unlink(missing_ok=True)
    rep["triangles"] = sum(len(p.pos) for p in B.parts)
    return rep


def main() -> None:
    from fs7 import config
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--revision", default="r01")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or config.OUT / f"task-T562/models/air-bud-RED-SAILOR-{a.revision}.glb"
    print(build(out), out)


if __name__ == "__main__":
    main()
